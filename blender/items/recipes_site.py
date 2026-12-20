"""Building sites and street works: hoardings and covered walkways, scaffolding, stacks of material, machines. Pieces that go on in a row are made to tile along x."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import bulge, lump, screw, streaks
from recipes_street import netting

SITE = {"construction": 6}
GALV = Mat("galv", "#a2a5a3", .45, wear=.12, dirt=.5)
STUD = Mat("wood", "#c9a878", .85, wear=0, dirt=.45, var=.12, scale=.8)
PLY = Mat("plywood", "#c2a071", .8, wear=.15, dirt=.5)
BLACK = Mat("rubber", "#1a1a1b", .85, wear=0, dirt=.6)
STEEL = Mat("steel", "#8d9092", .45, wear=.12, dirt=.5)


def wd(k, m=STUD):
    return m.but(tint=m.tint * k.u(.82, 1.12))


def tyre(k, c, r, w, hub="#c9c9c4", axis="x", seg=26):
    """a small trailer or barrow wheel: tyre with tread, steel rim"""
    with k.at(*c, ry=90 if axis == "x" else 0, rx=90 if axis == "y" else 0):
        k.lathe(fillet([(r * .56, -w * .42), (r * .9, -w * .5), (r, -w * .34), (r, w * .34), (r * .9, w * .5), (r * .56, w * .42)], w * .08), Mat("rubber", "#1b1b1c", .85, wear=0, dirt=.75), seg)
        for s in (-1, 1):
            k.lathe([(0, s * w * .2), (r * .2, s * w * .24), (r * .24, s * w * .12), (r * .5, s * w * .16), (r * .57, s * w * .40)][::s], Mat("paint", hub, .4, wear=.4, dirt=.6), max(12, seg - 8))
            for i in range(5):
                a = i * TAU / 5
                screw(k, (r * .33 * math.cos(a), r * .33 * math.sin(a), s * w * .14), (0, 0, s), .008)
        for i in range(22):
            a = i * TAU / 22
            k.box((r * math.cos(a), r * math.sin(a), 0), (.006, .010, w * .62), BLACK, 0, rot=0, detail=True)


def pallet_boards(k):
    """a pallet under something, its top at z = 0.128"""
    m = Mat("wood_grey", k.pick("#8f8474 #857a6a #a08a66"), .92, wear=.1, dirt=.6, var=.09)
    for x in (-.585, 0, .585):
        k.box((x, 0, .065), (.038, 1.0, .09), m, .003, grain=1)
    for z, n in ((.119, 7), (.0095, 3)):
        for i in range(n):
            k.box((k.u(-.006, .006), (i / (n - 1) - .5) * .91, z), (1.21, k.u(.085, .1), .017), wd(k, m), .002, grain=0)


# ------------------------------------------------------------------ round the site
@kind("hoarding", 12, SITE | {"construction": 9}, "site", scale=(1, 1), back=True, budget=6000)
def hoarding(k):
    """a plywood wall round a site, 2.44 m long, tiles along x; the street is at -y. 6 to 10 are bare plywood like 2: 6 new, 7 sprayed on and painted over, 8 old with torn bills, 9 one bill many times, 10 only the
    stencil; 11 painted grey, with tags"""
    H = 2.44
    col, pr = k.each([("#2f4a3c", None), ("#dcd8cc", 0), (None, None), ("#26415f", 1), ("#dcd8cc", 2), ("#1f2224", None), (None, None), (None, None), (None, None), (None, None), (None, None), ("#8d9092", None)])
    for i in range(2):
        m = PLY.but(tint=PLY.tint * (k.u(.85, 1.1) if k.n != 8 else k.u(.55, .7))) if col is None else Mat("wood_paint", col, .7, wear=.4, dirt=.6, fade=.2, scale=1.6)
        k.box(((i - .5) * 1.22, 0, H / 2 + .006), (1.216, .018, H), m, .001, (3, 1, 6), grain=2)
        if col is None:
            k.decal("ink_stencil_0", ((i - .5) * 1.22 + k.u(-.2, .2), -.0095, k.u(1.7, 2.2)), (0, -1, 0), rot=k.pick([0, 90, 180]), tint="#3a4a6a")
        for z in (.1, .7, 1.3, 1.9, 2.4):
            for x in (-.58, -.2, .2, .58):
                screw(k, ((i - .5) * 1.22 + x, -.009, z), (0, -1, 0), .0045)
    for i in range(5):  # studs, rails, braces behind
        k.box((-1.2 + i * .6, .055, H / 2 + .02), (.038, .089, H - .02), wd(k), .002, grain=2)
    for z in (.019, H - .02):
        k.box((0, .055, z), (2.436, .089, .038), wd(k), .002, grain=0)
    for x in (-.6, .6):
        k.beam((x, .1, 1.75), (x, 1.12, .06), .089, .038, wd(k), (1, 0, 0), .002), k.beam((x, .1, .06), (x, 1.2, .06), .089, .038, wd(k), (0, 0, 1), .002)
        k.box((x, 1.15, .06), (.05, .05, .5), wd(k), .003, grain=2, detail=True)
    k.box((0, -.016, .072), (2.438, .016, .146), wd(k), .002, grain=0)  # a kick board
    if pr is not None:
        k.decal(f"hoard_{pr}", (0, -.0095, 1.28), (0, -1, 0), w=2.40, h=1.2 * 2.0 if pr == 2 else 2.0, rough=.45, wear=.25, dirt=.35)
    if k.n in (0, 2, 5):
        for j in range(k.each([5, 0, 3, 0, 0, 7])):
            k.decal(f"poster_{(j * 2 + k.n) % 6}", (-.95 + j * .47 if k.n else -.9 + (j % 3) * .5, -.0098 - .0002 * j, 1.45 if k.n else (1.65, 1.02)[j // 3]), (0, -1, 0), rot=k.u(-3, 3), rough=.8, wear=.45, dirt=.4)
    if k.n == 7:
        k.decal("spray_2", (-.45, -.0096, 1.35), (0, -1, 0), w=1.3, h=.85, tint="#2a2c30"), k.box((.55, -.0098, 1.2), (.95, .0014, .75), Mat("paint", "#a9a294", .8, wear=.1, dirt=.4), .0004), k.decal("spray_4", (.62, -.0111, 1.22), (0, -1, 0), w=.8, h=.5, tint="#7a2f6a")
    if k.n == 8:
        for j in range(4):
            k.decal(f"rip_{j % 3}", (-.85 + j * .55, -.0098 - .0002 * j, 1.35 + .25 * (j % 2)), (0, -1, 0), rot=k.u(-8, 8), rough=.85, wear=.5, dirt=.5)
        k.decal("poster_3", (.15, -.0108, 1.62), (0, -1, 0), rot=2, rough=.8, wear=.7, dirt=.6)
    if k.n == 9:
        for j in range(8):
            k.decal("poster_4", (-.90 + (j % 4) * .475, -.0098, .98 + (j // 4) * .625), (0, -1, 0), rot=k.u(-.8, .8), rough=.8, wear=.4, dirt=.35)
    if k.n == 10:
        with k.at(-.1, -.0092, 1.55, rx=90):
            k.letters("POST NO BILLS", "ArchivoBlack", .11, .0006, Mat("paint", "#1d1f22", .8, wear=.5, dirt=.3), width=1.25)
    if k.n == 11:
        k.decal("spray_0", (-.4, -.0096, 1.2), (0, -1, 0), w=1.1, h=.75, tint="#1d1f22"), k.decal("spray_3", (.6, -.0096, 1.0), (0, -1, 0), w=.8, h=.6, tint="#c8ccd0")
    if k.n == 5:
        k.decal("spray_1", (.4, -.0099, .75), (0, -1, 0), w=1.2, h=.8, tint="#d9d4c8")
    if k.n == 2:
        k.decal("site_1", (.62, -.0097, 1.62), (0, -1, 0), rough=.4), k.decal("site_8", (-.55, -.0097, 1.62), (0, -1, 0), rough=.4)
    for x in np.linspace(-1.1, 1.1, 5):
        k.touch((x, 0, 0), .35, .55, dirt=True)


@kind("covered_walk", 4, SITE, "site", scale=(1, 1), back=True, budget=8000)
def covered_walk(k):
    """a covered walkway over the sidewalk: 2.44 m long, 1.7 m deep, 2.7 m high, tiles along x, open at the kerb (-y) and at both ends"""
    L, D, H = 2.44, 1.7, 2.45
    paint = k.each([None, "#e8e4d8", "#2c4a6a", None])
    p = lambda: wd(k) if paint is None else Mat("wood_paint", paint, .7, wear=.3, dirt=.6)
    for x in (-L / 2 + .05, L / 2 - .69):  # posts carry a beam
        for y in (-D / 2 + .05, D / 2 - .05):
            k.box((x if x < 0 else x + .0, y, H / 2), (.089, .089, H), p(), .003, (1, 1, 4), grain=2)
            k.box((x, y, .02), (.24, .24, .04), wd(k), .004, detail=True)
            if y < 0:
                k.beam((x, y, H - .55), (x + (.45 if x < 0 else -.45), y, H - .03), .089, .038, p(), (0, 1, 0), .002)
    for y in (-D / 2 + .05, D / 2 - .05):
        k.box((0, y, H + .07), (L - .004, .076, .14), p(), .003, (4, 1, 1), grain=0)
    for i in range(6):
        k.box((-L / 2 + .2 + i * .407, 0, H + .185), (.038, D + .1, .09), wd(k), .002, grain=1)
    for i in range(2):
        k.box(((i - .5) * L / 2, 0, H + .24), (L / 2 - .004, D + .16, .019), PLY.but(tint=PLY.tint * k.u(.85, 1.05)), .001, (2, 3, 1), grain=1)
    for i in range(2):  # the wall towards the site
        m = PLY.but(tint=PLY.tint * k.u(.85, 1.1)) if paint is None else Mat("wood_paint", paint, .7, wear=.4, dirt=.6, scale=1.6)
        k.box(((i - .5) * L / 2, D / 2 - .1, H / 2), (L / 2 - .004, .018, H - .02), m, .001, (3, 1, 5), grain=2)
    k.box((0, -D / 2 - .1, H + .42), (L - .004, .019, .5), PLY if paint is None else Mat("wood_paint", paint, .7, wear=.4, dirt=.6), .001, (4, 1, 2), grain=0)  # parapet
    for x in (-L / 2 + .3, L / 2 - .3):
        k.beam((x, -D / 2 - .08, H + .62), (x, -D / 2 + .5, H + .26), .038, .038, wd(k), (1, 0, 0), .002)
    for z in (.5, 1.02):  # rail at the kerb
        k.box((0, -D / 2 + .1, z), (L - .004, .038, .14), p(), .002, (4, 1, 1), grain=0)
    # light in a cage, cable
    for x in (-.5, .7):
        with k.at(x, 0, H + .13):
            k.lathe(fillet([(0, 0), (.05, 0), (.05, -.035), (0, -.035)], .004), Mat("plastic", "#1d1e1f", .5), 14)
            k.lathe([(0, -.13), (.024, -.12), (.034, -.09), (.026, -.05), (.018, -.035)], Mat("ceramic", lin("#fff0cc") * [.47, .39, .27], .3, wear=0, dirt=.15, glow=True), 14)
            for a in range(4):
                b = a * TAU / 4
                k.tube([(.05 * math.cos(b), .05 * math.sin(b), -.03), (.055 * math.cos(b), .055 * math.sin(b), -.11), (0, 0, -.155)], .002, STEEL, 4, detail=True)
    k.tube(spline([(-L / 2, .03, H + .12), (-.5, .02, H + .128), (.1, .03, H + .06), (.7, .02, H + .128), (L / 2, .03, H + .12)], 6), .005, Mat("rubber", "#d9902a", .6, dirt=.4), 5)
    if k.n in (0, 2):
        k.decal("site_7", (.2, -D / 2 - .11, H + .43), (0, -1, 0), w=.62, h=.45, rough=.4)
    else:
        k.decal("site_4", (-.3, -D / 2 - .11, H + .43), (0, -1, 0), w=.62, h=.45, rough=.4)
    if k.n == 1:
        k.decal("hoard_2", (0, D / 2 - .1095, 1.25), (0, -1, 0), w=2.2, h=1.1, rough=.6, wear=.2)
    if k.n == 3:
        for j in range(4):
            k.decal(f"poster_{j}", (-.85 + .55 * j, D / 2 - .1097, 1.4), (0, -1, 0), rot=k.u(-2, 2), rough=.8, wear=.4)
    for x in (-L / 2, 0, L / 2):
        k.touch((x, D / 2 - .1, 0), .5, .6, dirt=True)


@kind("scaffold", 3, SITE, "site", scale=(1, 1), back=True, budget=8000)
def scaffold(k):
    """tube frames and planks, 2.13 m long, 1.1 m deep, two lifts of 1.93 m, tiles along x; back at +y"""
    L, D, h = 2.13, 1.1, 1.93
    fr = Mat("paint", k.each(["#b8862e", "#8d9296", "#a8412e"]), .5, .3, wear=.5, dirt=.6)
    n = k.each([2, 2, 3])
    for f in range(n):
        z = .22 + f * h
        x = -L / 2 + .022
        for y in (-D / 2, D / 2):
            k.tube([(x, y, z), (x, y, z + h)], .0214, fr, 10), k.lathe([(.0214, 0), (.026, .002), (.026, .05), (.0214, .052)], GALV, 10, c=(x, y, z + h - .03), detail=True)
        for q in (.35, 1.0, 1.86):
            k.tube([(x, -D / 2, z + q), (x, D / 2, z + q)], .0214 if q > 1.8 else .016, fr, 8)
        for y in (-D / 2 + .3, D / 2 - .3):
            k.tube([(x, y, z + 1.0), (x, y, z + 1.86)], .016, fr, 7)
        for y in (-D / 2, D / 2):  # crossed braces
            for a, b in ((.35, 1.55), (1.55, .35)):
                k.tube([(-L / 2 + .02, y, z + a), (L / 2 + .02, y, z + b)], .011, GALV, 6)
        for i in range(5):  # planks on the lift, two of them short of the end
            sh = k.u(0, .25) if k.chance(.3) else 0
            k.box((sh / 2, -D / 2 + .13 + i * .21, z + h - .03), (L + .1 - sh, .2, .042), Mat("wood_grey", k.pick("#a8926e #97836a #b59d78"), .9, wear=.12, dirt=.6), .003, (4, 1, 1), grain=0)
        if f:
            for q in (.5, 1.0):
                k.tube([(-L / 2, -D / 2 - .02, z + q), (L / 2, -D / 2 - .02, z + q)], .0214, GALV, 8)
            k.box((0, -D / 2 - .02, z + .06), (L, .02, .15), wd(k), .002, (3, 1, 1), grain=0)
    for y in (-D / 2, D / 2):  # screw jacks on boards
        x = -L / 2 + .022
        k.tube([(x, y, .05), (x, y, .3)], .017, STEEL, 8), k.box((x, y, .045), (.15, .15, .008), STEEL, .001), k.box((x, y, .02), (.26, .24, .04), wd(k), .003, grain=0)
        k.lathe(fillet([(.017, 0), (.034, 0), (.034, .02), (.017, .02)], .002), STEEL, 10, c=(x, y, .16))
    if k.n == 1:  # debris net on the street side
        z0, z1 = .3, .22 + n * h
        m = Mat("canvas", "#2f7a55", .9, wear=0, dirt=.5, cut=True, var=.08)
        k.grid(lambda u, v: np.column_stack([(u - .5) * L, -D / 2 - .035 - .05 * np.sin(u * math.pi * 3 + 1) * np.sin(v * math.pi * 5) ** 2, z0 + v * (z1 - z0)]), 14, 14, m, keep=lambda u, v: ~((u > .7) & (v < .16)))


@kind("site_sign", 9, SITE | {"construction": 6, "street_work": 3}, "site", scale=(1, 1))
def site_sign(k):
    """a printed board on a pair of stakes, on a barricade leg or wired to a piece of fence"""
    if k.n in (0, 3, 7):  # folding legs
        with k.at(0, -.16, 0, rx=-13):
            for x in (-.27, .27):
                k.box((x, .0145, .46), (.045, .02, .92), Mat("plastic", "#e8e4da", .5, wear=.3, dirt=.6), .002, (1, 1, 4), grain=2)
            k.box((0, 0, .70), (.64, .006, .47), Mat("plastic", "#e8e4da", .5, wear=.2, dirt=.5), .002, (4, 1, 3))
            k.decal(f"site_{k.n}", (0, -.0031, .70), (0, -1, 0), w=.62, h=.45, rough=.4, wear=.25, dirt=.45)
        with k.at(0, .30, 0, rx=17):
            for x in (-.25, .25):
                k.box((x, 0, .40), (.045, .02, .80), Mat("plastic", "#e8e4da", .5, wear=.3, dirt=.6), .002, (1, 1, 4), grain=2)
            k.box((0, 0, .25), (.5, .018, .05), Mat("plastic", "#e8e4da", .5, wear=.3, dirt=.6), .002)
        for x in (-.2, .1):
            k.pillow((x, .02, .05), (.32, .22, .1), Mat("canvas", "#c9bda0", .95, wear=0, dirt=.7), .045, (5, 4, 2), noise=.02)
    else:
        H = k.each([0, 1.35, 1.2, 0, 1.5, 1.25, 1.3, 0, 1.4])
        for x in (-.24, .24):
            k.box((x, .022, H / 2 + .1), (.038, .038, H + .3), wd(k), .002, (1, 1, 3), grain=2)
        w, h = (.62, .465) if k.n != 6 else (.9, .675)
        k.box((0, -.003, H + .02), (w, .012, h), PLY, .001, (4, 1, 3), grain=0)
        k.decal(f"site_{k.n}", (0, -.0092, H + .02), (0, -1, 0), w=w * .985, h=h * .985, rough=.4 if k.n != 5 else .15, wear=.25, dirt=.4)
        for x in (-.24, .24):
            for z in (-.15, .15):
                screw(k, (x, -.009, H + .02 + z), (0, -1, 0), .005)
        for x in (-.24, .24):
            k.lathe([(.09, 0), (.06, .02), (0, .035)], Mat("soil", "#5a4632", dirt=0), 9, c=(x, .02, 0), detail=True)


@kind("orange_net", 4, SITE | {"street_work": 5, "tree_bed": 1}, "site", scale=(1, 1))
def orange_net(k):
    """plastic safety net on stakes, 2 m long, sagging, tiles along x"""
    L, H = 2.0, 1.02
    c = k.each(["#f0641a", "#e85a1a", "#f07a2a", "#5fa83a"])
    st = [Mat("steel", "#5a6b4a", .6, wear=.4, dirt=.5), STUD, Mat("rust", "#7a4a30", .8), STUD][k.n]
    sag, lean = k.each([(.05, 0), (.16, 5), (.10, 4), (.30, 9)])
    for x in (-L / 2 + .02, 0.02):
        with k.at(x, 0, 0, rx=k.u(-lean, lean), ry=k.u(-lean, lean)):
            k.box((0, .02, .62), (.035, .035, 1.24), st, .002, (1, 1, 3), grain=2) if k.n % 2 else k.tube([(0, .02, 0), (0, .02, 1.25)], .011, st, 7)
            for z in (.2, .6, .98):
                k.tube(circle(.025, 6, z), .0022, Mat("plastic", "#d9d4c6", .5), 3, closed=True, detail=True)
    m = Mat("plastic", c, .55, wear=0, dirt=.35, var=.04, dust=.2)
    f = lambda x, z: (x, -.01 - .03 * math.sin(x * 9 + k.n) * (z / H), max(.006, z * H * (1 - sag * (1 - (2 * (((x / L + .5) * 2) % 1) - 1) ** 2)) + .02))
    nx, nz = 24, 13
    if k.lod:
        nx, nz = 9, 6
    X, Z = np.linspace(-L / 2, L / 2, nx * 2 + 1), np.linspace(0, 1, nz + 1)
    for z in Z:
        k.tube([f(x, z) for x in X[::2]], .0028 if 0 < z < 1 else .005, m, 3, caps=False, flat=.5, simplify=False)
    for i, x in enumerate(X[::2]):
        k.tube([f(x, z) for z in Z[::2 if nz % 2 == 0 else 1]], .0045, m, 3, caps=False, flat=.35, simplify=False)


@kind("debris_chute", 2, {"construction": 2, "wall_high": 1}, "site", scale=(1, 1), mount=(0, 0), budget=6000)
def debris_chute(k):
    """a chain of plastic barrels down a wall into nothing; 6.5 m"""
    m = Mat("plastic_grain", k.each(["#d9621e", "#d8b42c"]), .5, wear=.4, dirt=.6, fade=.3)
    n = 6 if k.n else 7
    for i in range(n):
        z = 1.1 + i * .82
        with k.at(.02 * math.sin(i * 2.1), -.38, z, k.u(-1.5, 1.5), k.u(-1.5, 1.5)):
            k.lathe([(.205, -.12), (.215, -.12), (.225, .02), (.262, .80), (.275, .82), (.275, .86), (.255, .86), (.215, .02), (.205, -.12)], m, 18)
            k.lathe([(.246, .44), (.252, .45), (.252, .49), (.248, .50)], m, 18, detail=True)
            for s in (-1, 1):
                k.box((s * .275, 0, .78), (.05, .05, .1), STEEL, .004), k.tube(np.array([(s * .29, .0, .74), (s * .27, 0, .3), (s * .26, 0, -.06)]), .006, GALV, 5)
    for z in (2.4, 4.6):
        k.box((0, -.05, z), (.9, .1, .1), wd(k), .004, grain=0)
        for s in (-1, 1):
            k.tube([(s * .32, -.05, z), (s * .28, -.36, z + .02)], .012, GALV, 6)


# ------------------------------------------------------------------ material
@kind("pipe_stack", 5, SITE | {"street_work": 3, "alley": 1}, "site", scale=(.9, 1.1), budget=7000)
def pipe_stack(k):
    """pipes on blocks: PVC, clay sewer, black iron, copper-red conduit, corrugated drain"""
    r, L, rows, m, t = k.each([(.055, 3.0, 4, Mat("plastic", "#d3d0c5", .42, wear=0, dirt=.9, var=.1), .005), (.13, 1.8, 3, Mat("terracotta", "#9c5a3c", .5, wear=.1, dirt=.4, var=.12), .016), (.085, 2.6, 3, Mat("rust", "#4a3f38", .7, .5, wear=.1, dirt=.3), .008),
                               (.028, 3.0, 6, Mat("plastic", "#d8622a", .4, wear=0, dirt=.4, var=.08), .003), (.11, 2.4, 2, Mat("plastic", "#1c1d1f", .5, wear=0, dirt=.6), .008)])
    n0 = k.each([7, 4, 5, 9, 4])
    for x in (-L * .32, L * .32):
        k.box((x, 0, .035), (.09, 2 * r * n0 + .16, .07), wd(k), .003, grain=1)
        for s in (-1, 1):
            k.beam((x, s * (r * n0 + .02), .07), (x, s * (r * n0 + .005), .07 + r * 1.8), .07, .05, wd(k), (1, 0, 0), .003)
    seg = 14 if r > .05 else 9
    for j in range(rows):
        for i in range(n0 - j):
            if j == rows - 1 and k.n not in (0, 3) and k.chance(.35):
                continue
            y, z = (i - (n0 - j - 1) / 2) * 2 * r * 1.01, .07 + r + j * r * 1.75
            dx = k.u(-.05, .05) * (1 + 2 * (j == rows - 1))
            q = m.but(tint=m.tint * k.u(.84, 1.06) * (1, .98, k.u(.9, .98)))
            with k.at(dx, y, z, ry=90, rz=k.u(-.4, .4)):
                if k.n == 4:  # corrugated
                    zz = np.linspace(-L / 2, L / 2, 41)
                    k.lathe([(r - t * 2, L / 2)] + [(r - t * 2, -L / 2)] + [(r - (.009 if a % 2 else 0), z_) for a, z_ in enumerate(zz)] + [(r - t * 2, L / 2)], q, 12)
                else:
                    b = [(r, L / 2 - .12), (r * 1.13, L / 2 - .10), (r * 1.13, L / 2)] if k.n in (0, 1) else [(r, L / 2)]
                    k.lathe([(r - t, L / 2), (r - t, -L / 2), (r, -L / 2)] + b + [(r - t, L / 2)], q, seg)
                k.lathe([(0, L / 2 - .3), (r - t, L / 2 - .3)][::-1], Mat("soil", "#0c0a08", dirt=0, wear=0), seg, detail=True)
                k.lathe([(0, -L / 2 + .3), (r - t, -L / 2 + .3)], Mat("soil", "#0c0a08", dirt=0, wear=0), seg, detail=True)
    if k.n in (0, 3):  # straps round the whole bundle
        q = r * (1.13 if k.n == 0 else 1) + .003
        zt, nt = .07 + r + (rows - 1) * r * 1.75, n0 - rows
        base, top = (n0 - 1) * r * 1.01, nt * r * 1.01
        arc = lambda cx, cz, a0, a1: [(cx + q * math.cos(math.radians(a)), cz + q * math.sin(math.radians(a))) for a in np.linspace(a0, a1, 5)]
        P = arc(-base, .07 + r, 270, 150) + arc(-top, zt, 150, 90) + arc(top, zt, 90, 30) + arc(base, .07 + r, 30, -90)
        for x in (-L * .18, L * .2):
            k.tube([(x, y, z) for y, z in P], .010, Mat("canvas", "#c9a42c", .8, wear=0, dirt=.5), 4, flat=.12, up=(1, 0, 0), closed=True, simplify=False)
            k.box((x, -(base + top) / 2 - q * .9, (.07 + r + zt) / 2 + q * .45), (.035, .02, .05), Mat("steel", "#8d8f8f", .5), .003, detail=True)


@kind("cable_drum", 5, SITE | {"street_work": 4, "alley": 1}, "site", scale=(.9, 1.1), budget=6500)
def cable_drum(k):
    """a wooden cable drum, standing on its flanges or lying as a table"""
    R, W, col, full, lie = k.each([(.55, .55, None, .75, 0), (.8, .7, None, .4, 0), (.42, .45, "#8f2f22", .85, 0), (.45, .6, None, 0, 1), (.62, .6, "#2f5a72", .6, 0)])
    m = Mat("wood_grey", "#a08a66", .9, wear=.15, dirt=.6, var=.12) if col is None else Mat("wood_paint", col, .7, wear=1, dirt=.6, var=.06)
    r0 = R * .42
    with k.at(0, 0, R if not lie else W / 2, rx=90 if not lie else 0, ry=0):
        with k.at(rz=k.u(0, 40)):
            for s in (-1, 1):
                n = 7
                for i in range(n):  # boards of a flange
                    a, b = -R + 2 * R * i / n + .002, -R + 2 * R * (i + 1) / n - .002
                    ys = np.linspace(a, b, 4)
                    x = np.sqrt(np.maximum(R * R - ys ** 2, R * R * .02))
                    k.prism(np.concatenate([np.column_stack([x, ys]), np.column_stack([-x, ys])[::-1]]), s * W / 2 - .022, s * W / 2 + .022, m.but(tint=m.tint * k.u(.8, 1.12)), .003, grain=0)
                for q in (-.45, .45):
                    k.box((q * R, 0, s * (W / 2 + .034)), (.11, 1.65 * R, .024), m.but(tint=m.tint * .92), .003, (1, 4, 1), grain=1)
                k.lathe(fillet([(.03, 0), (.075, 0), (.075, .008), (.03, .008)], .002), STEEL, 14, c=(0, 0, s * W / 2 + (.022 if s > 0 else -.030)))
                for i in range(6):
                    a = i * TAU / 6
                    k.lathe(fillet([(0, 0), (.014, 0), (.014, .01), (0, .012)], .002), Mat("rust", "#6a4a38"), 6, c=(r0 * .8 * math.cos(a), r0 * .8 * math.sin(a), s * (W / 2 + .024) - (.012 if s < 0 else 0)), detail=True)
            k.lathe([(r0, -W / 2), (r0, W / 2)], m, 20)
            if full:
                rc, c = .016 if R > .5 else .011, Mat("rubber", k.pick("#1b1c1e #20211f #c46a1e"), .6, wear=0, dirt=.5)
                R1 = r0 + (R - r0) * full
                q = int((W - .05) / (2 * rc))
                zz = np.linspace(-W / 2 + .025, W / 2 - .025, q * 2 + 1)
                k.lathe([(r0, zz[0])] + [(R1 - (rc if i % 2 == 0 else 0), z) for i, z in enumerate(zz)] + [(r0, zz[-1])], c, 26, sharp=100)
                a = np.linspace(0, 1.4, 10)
                k.tube(np.column_stack([(R1 + rc) * np.cos(a * 1.0), (R1 + rc) * np.sin(a), np.full(10, zz[3])]), rc, c, 7)
            k.decal("ink_stencil_1", (0, R * .62, W / 2 + .0225), (0, 0, 1), w=.24, tint="#2a2a2a", detail=True)
    if not lie:
        for s in (-1, 1):
            k.beam((s * R * .42, -.16, .04), (s * R * .42, .16, .04), .09, .07, wd(k), (0, 0, 1), .004)
    else:
        k.lathe([(.028, 0), (.03, .1), (.028, .11), (.011, .15), (.011, .21), (0, .21)], Mat("ceramic", "#4a2c14", .15, wear=0, dirt=.2), 14, c=(R * .3, .1, W + .034))


@kind("sheet_stack", 5, SITE | {"construction": 6}, "site", scale=(1, 1), budget=5500)
def sheet_stack(k):
    """sheets on runners: plywood, gypsum board, foam, particle board under a wrap"""
    n, t, m, edge = k.each([(14, .018, PLY, None), (18, .0127, Mat("paper", "#cfccc0", .9, wear=0, dirt=.35), "#7d6f5c"), (8, .05, Mat("foam", "#d8a8b8", .9, wear=0, dirt=.35), None), (10, .018, Mat("chipboard", "#b89a68", .9, wear=0, dirt=.4), None), (22, .012, PLY, None)])
    L, W = 2.44, 1.22
    for x in (-.9, 0, .9):
        k.box((x, 0, .045), (.09, 1.2, .09), wd(k), .004, grain=1)
    z = .09
    for i in range(n):
        s = 1 if i < n - 1 else 2.5
        with k.at(k.u(-.012, .012) * s, k.u(-.012, .012) * s, z + t / 2, rz=k.u(-.3, .3) * s):
            k.box((0, 0, 0), (L, W, t - .0012), m.but(tint=m.tint * k.u(.86, 1.08)), .0008, (5, 3, 1) if i == n - 1 else (1, 1, 1), grain=0)
            if k.lod == 0 and k.n in (0, 4) and i % 3 == 0:
                k.box((.4, -W / 2 - .0003, 0), (.22, .001, t * .5), Mat("paint", "#c83a2a" if k.n == 0 else "#3a6ab0", .8, wear=0), 0, detail=True)
        z += t
    if k.n in (1, 3):
        for x in (-.85, .85):
            k.box((x, 0, z + .001), (.016, W + .03, .001), Mat("plastic", "#1f2f4a", .4), 0), k.box((x, -W / 2 - .014, (z + .09) / 2), (.016, .001, z - .09), Mat("plastic", "#1f2f4a", .4), 0)
    if k.n == 2:
        with k.at(.2, .05, z, rz=14):
            k.box((0, 0, .025), (1.1, .6, .049), m, .002)
    if k.n == 0:  # one sheet slid off
        k.beam((-.68, -.92, .02), (-.68, -.48, z - .05), 1.8, .018, PLY, (0, .6, -.5), .001)
    k.decal("ink_stencil_0", (.5, 0, z + .0003), (0, 0, 1), w=.5, tint="#3a4a6a", rot=k.u(-10, 10))


@kind("lumber_stack", 4, SITE | {"construction": 6}, "site", scale=(1, 1), budget=7000)
def lumber_stack(k):
    n, rows, w, h, L = k.each([(9, 6, .089, .038, 2.6), (5, 5, .14, .038, 3.0), (6, 3, .089, .089, 2.4), (7, 4, .184, .038, 3.2)])
    for x in (-L * .3, L * .3):
        k.box((x, 0, .045), (.09, n * w + .06, .09), wd(k), .004, grain=1)
    m = Mat("wood", ["#cda874", "#d0ae7e", "#7d8f5c", "#c69c66"][k.n], .85, wear=0, dirt=.3, var=.1, scale=.8)
    for j in range(rows):
        for i in range(n):
            if j == rows - 1 and k.chance(.4):
                continue
            loose = 3 if j == rows - 1 else 1
            with k.at(k.u(-.02, .02) * loose, (i - (n - 1) / 2) * (w + .0015), .09 + h * (j + .5), rz=k.u(-.25, .25) * loose):
                k.box((0, 0, 0), (L + k.u(-.03, .03), w, h - .001), m.but(tint=m.tint * k.u(.78, 1.14)), .003, (2, 1, 1), grain=0)
    H = .09 + h * (rows - 1)
    for x in (-L * .22, L * .24):
        W = n * w / 2 + .003
        k.tube([(x, -W, .09), (x, -W, H), (x, W, H), (x, W, .09)], .006, Mat("steel", "#5a5e60", .4), 4, flat=.12, up=(1, 0, 0), detail=True)
    for i in range(3):  # an offcut or two on the ground
        k.beam((k.u(-1, 1), -n * w / 2 - .12 - .1 * i, .019), (k.u(-1, 1) * .5 + .4, -n * w / 2 - .16 - .08 * i, .019), .089, .038, wd(k), (0, 0, 1), .003)


@kind("rebar_bundle", 3, SITE | {"street_work": 1}, "site", scale=(.9, 1.1), budget=6000)
def rebar_bundle(k):
    n, L, r = k.each([(34, 3.2, .007), (20, 2.6, .010), (26, 3.0, .006)])
    for x in (-L * .3, L * .3):
        k.box((x, 0, .045), (.09, .5, .09), wd(k), .004, grain=1)
    m = Mat("rust", "#8a5638", .8, .4, wear=0, dirt=.2, var=.14)
    for i in range(n if k.lod == 0 else n // 2):
        a, q = i * 2.39996, math.sqrt(i + .5) * r * 1.6
        y, z = math.cos(a) * q * 1.6, .09 + r + abs(math.sin(a) * q)
        o = k.u(-.12, .12)
        P = [(-L / 2 + o, y, z), (0, y * .8, z), (L / 2 + o, y * 1.25 + k.u(-.02, .02), z - .004)]
        if k.n == 2 and i % 3 == 0:  # hooked bars
            P += [(L / 2 + o + .04, y * 1.25, z + .03), (L / 2 + o + .045, y * 1.25, z + .18)]
        k.tube(P, r, m.but(tint=m.tint * k.u(.8, 1.2)), 6, caps=True)
        k.lathe(fillet([(0, 0), (.014, .002), (.014, .02), (0, .028)], .003), Mat("plastic", "#e8641e", .4, wear=.1), 8, c=(P[0][0] - .004, y, z - .012), detail=True) if i % 2 == 0 and k.n == 1 else None
    for x in (-L * .2, L * .15):
        k.tube([(x, .09 * math.cos(t), .11 + .055 * math.sin(t)) for t in np.linspace(0, TAU, 12, endpoint=False)], .002, STEEL, 4, closed=True, detail=True)


@kind("cement_bags", 4, SITE | {"construction": 6, "street_work": 2}, "site", scale=(1, 1), budget=8000)
def cement_bags(k):
    """sacks on a pallet, some opened"""
    pallet_boards(k)
    rows, cols, tone = k.each([(4, 2, "#c9bda4"), (3, 2, "#d9d4c6"), (5, 2, "#c4b494"), (2, 2, "#cfc6b0")])
    z = .128
    for j in range(rows):
        for a in range(cols):
            for b in range(3):
                if j == rows - 1 and (a + b + k.n) % 3 == 0:
                    continue
                turn = 90 if j % 2 else 0
                x, y = ((a - .5) * .52, (b - 1) * .34) if not turn else ((b - 1) * .34, (a - .5) * .52)
                with k.at(x + k.u(-.012, .012), y + k.u(-.012, .012), z + .055, rz=turn + k.u(-3, 3) + 180 * (b % 2)):
                    m = Mat("paper", tone, .9, wear=0, dirt=.45, var=.06)
                    top = j == rows - 1 or (j == rows - 2 and rows < 5)
                    k.pillow((0, 0, 0), (.50, .33, .118), m, .04, (4, 3, 1) if top else (3, 2, 1), puff=.012, noise=.014)
                    if top:
                        k.decal(f"cement_{k.n % 3}", (0, 0, .055), (0, 0, 1), (1, 0, 0), w=.24, h=.35, reach=.05, rough=.85, wear=0)
        z += .106
    if k.n in (1, 3):  # a loose cover pulled over the top
        sd = k.seed % 99
        m = Mat("film", "#c9d6da", .3, wear=0, dirt=.3, cut=False)
        k.grid(lambda u, v: np.column_stack([(u - .5) * 1.16 * (1 + .04 * np.sin(v * 9)), (v - .5) * 1.12 * (1 + .04 * np.sin(u * 8 + 1)), z + .048 - .5 * np.clip(np.maximum(np.abs(u - .5), np.abs(v - .5)) * 2 - .82, 0, 1) ** 1.1 * 3.0 * z * .5 + (vnoise(np.column_stack([u * 3, v * 3, 0 * u]), .3, sd) - .5) * .05]), 18, 18, m, thick=.002)
    sd = k.seed % 991  # what ran out of one

    def spill(u, v):
        a, q = u * TAU, 1 - v
        e = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        r = .15 * q ** .8 * (1 + .9 * (vnoise(e, .45, sd, 2) - .45))
        return np.column_stack([.44 + r * np.cos(a) * 1.4, -.60 + r * np.sin(a) * .8, .026 * (1 - q ** 1.6) + .010 * vnoise(e * q[:, None], .3, sd, 2) * (q < .99) - .002])
    k.grid(spill, 36, 5, Mat("concrete", "#8d8a80", .98, dirt=.25, wear=0, scale=.6, cut=False), closed_u=True, solid=True, detail=True)


@kind("spoil_heap", 5, SITE | {"street_work": 5}, "site", scale=(.8, 1.25), budget=6000)
def spoil_heap(k):
    """sand, gravel, broken asphalt or earth in a heap, 1.4 to 2.2 m"""
    R, H, c, layer, big = k.each([(.8, .55, "#b9a27a", "soil", 0), (.95, .6, "#8f8a80", "concrete", 26), (.75, .45, "#5a4430", "soil", 10), (.9, .5, "#3a3836", "concrete", 34), (.6, .35, "#a89a84", "soil", 16)])
    sd = k.seed % 997

    def f(u, v):
        a, q = u * TAU, 1 - v
        r = R * q ** .85 * (1 + .22 * (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a]), .7, sd) - .5))
        x, y = r * np.cos(a) * 1.2, r * np.sin(a) * .9
        e = 1 + np.where(v < .02, (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a]), .10, sd + 5) - .35) * .22, 0)
        x, y = x * e, y * e
        h = H * (1 - q ** 1.15) + (vnoise(np.column_stack([x, y, 0 * x]), .22, sd + 1) - .5) * .10 * np.clip(v * 4, 0, 1) + (vnoise(np.column_stack([x, y, 0 * x]), .06, sd + 2) - .5) * .035 * np.clip(v * 6, 0, 1)
        return np.column_stack([x, y, np.maximum(h, -.01)])
    k.grid(f, 44, 16, Mat(layer, c, .98, dirt=.2, wear=0, var=.12, cut=False, scale=.7), solid=True, closed_u=True, sharp=70)
    for i in range(big + 26 if k.lod == 0 else big // 3):  # lumps, most of them at the foot
        a, q = k.u(0, TAU), (k.u(.75, 1.25) if i > big else k.u(.15, 1.1))
        s = k.u(.02, .05) if i > big else k.u(.05, .13) * (1 if k.n != 1 else .5)
        h = max(0, H * (1 - min(1, q) ** 1.15))
        t = Mat(layer if k.n != 3 else "concrete", lin(c) * k.u(.75, 1.25), .95, wear=.1, dirt=.3, var=.1, cut=False)
        with k.at(R * q * math.cos(a) * 1.2, R * q * math.sin(a) * .9, h + s * .2, k.u(-40, 40), k.u(-40, 40), k.u(0, 360)):
            k.box((0, 0, 0), (s, s * k.u(.6, 1), s * k.u(.35, .7)), t, s * .16, taper=k.u(.6, .95), detail=i > big)
    if k.n in (0, 2):  # a shovel stuck in it
        with k.at(.12, 0, H * .72, 12, -14, 40):
            k.tube([(0, 0, .12), (0, 0, 1.05)], .016, Mat("wood", "#b58a55", .7, wear=.3, dirt=.5), 8)
            k.tube(fillet([(0, 0, 1.03), (-.055, 0, 1.08), (-.055, 0, 1.17), (.055, 0, 1.17), (.055, 0, 1.08), (0, 0, 1.03)], .015), .009, Mat("plastic", "#1b1b1b", .5), 7)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .2 * (1 - .75 * np.clip(.35 - v, 0, 1) ** 1.5 * 3), -.02 * np.cos((u - .5) * 3) + .0, v * .29 - .12]), 6, 6, Mat("steel", "#6b6e70", .5, wear=.3, dirt=.6), thick=.003)


@kind("paver_stack", 5, SITE | {"construction": 5, "street_work": 4, "yard": 1}, "site", scale=(1, 1), budget=8000)
def paver_stack(k):
    """bricks, pavers and blocks on pallets"""
    pallet_boards(k)
    a, b, h, m = k.each([((.2, .1, .06), None, 6, Mat("terracotta", "#7f4a38", .95, wear=.12, dirt=.6, var=.16)), ((.3, .3, .05), None, 9, Mat("concrete", "#a39d92", .9, wear=.1, dirt=.35)), ((.4, .2, .19), None, 3, Mat("concrete", "#8f8d87", .95, wear=.12, dirt=.4)), ((.23, .115, .06), None, 5, Mat("terracotta", "#b08a62", .9, wear=.12, dirt=.3, var=.1)), ((.45, .3, .06), None, 7, Mat("concrete", "#8a8f92", .85, wear=.1, dirt=.35))])
    nx, ny = int(1.04 / a[0]), int(.98 / a[1])
    for j in range(h):
        for i in range(nx):
            for q in range(ny):
                edge = i in (0, nx - 1) or q in (0, ny - 1)
                if not edge and j < h - 1:
                    continue  # nobody sees the inside
                if j == h - 1 and (q * 3 + i * 5 + k.n) % 7 < 3:
                    continue
                if k.lod and j < h - 1:
                    continue
                k.box(((i - (nx - 1) / 2) * (a[0] + .003) + k.u(-.003, .003), (q - (ny - 1) / 2) * (a[1] + .003) + k.u(-.003, .003), .128 + a[2] * (j + .5)), (a[0], a[1], a[2] - .001), m.but(tint=(m.tint * k.u(.68, 1.2) if not k.chance(.14) else m.tint * .45 + .22), wear=.1), .003 if k.n != 2 else .004, rot=k.u(0, 90))
    k.box((0, 0, .128 + a[2] * (h - 1) / 2), (nx * a[0] - (.02 if not k.lod else 0), ny * a[1] - (.02 if not k.lod else 0), a[2] * (h - 1) - .004), m.but(tint=m.tint * .8, wear=0), 0)
    for x in (-.25, .3):
        W, z = ny * a[1] / 2 + .008, .130 + a[2] * (h - 1)
        k.tube([(x, -W, .13), (x, -W, z), (x, W, z), (x, W, .13)], .007, Mat("plastic", "#2b4f7a", .4), 4, flat=.1, up=(1, 0, 0), detail=True)


# ------------------------------------------------------------------ tools and machines
@kind("wheelbarrow", 5, SITE | {"construction": 5, "yard": 2, "alley": 1, "tree_bed": 1}, "site", scale=(1, 1), budget=6500)
def wheelbarrow(k):
    tray, load = k.each([("#2f7a4a", "earth"), ("#c8402a", "none"), ("#4a5a66", "concrete"), ("#d8a42a", "bricks"), ("#2b2d2f", "leaves")])
    m = Mat("paint", tray, .45, .1, wear=.8, dirt=.75, fade=.2) if k.n != 4 else Mat("plastic_grain", tray, .5, wear=.3, dirt=.6)
    h = Mat("wood", "#b08a58", .7, wear=.4, dirt=.5) if k.n in (0, 3) else Mat("paint", "#1f2021", .45, .3, wear=.5, dirt=.5)
    tyre(k, (-.62, 0, .19), .19, .095, "#c23b22" if k.n != 1 else "#d8d4c8", "y", 24)
    for s in (-1, 1):
        k.beam((-.70, s * .07, .2), (.86, s * .29, .56), .036, .036, h, (0, 0, 1), .006) if k.n in (0, 3) else k.tube([(-.70, s * .07, .2), (.1, s * .18, .39), (.86, s * .29, .56)], .016, h, 9)
        k.tube([(.70, s * .268, .523), (.88, s * .293, .566)], .021, Mat("rubber", "#1b1b1c", .8, wear=0, dirt=.4), 9)
        k.tube(fillet([(.12, s * .19, .39), (.30, s * .22, .012), (.42, s * .22, .012), (.36, s * .235, .44)], .03), .013, Mat("paint", "#1f2021", .45, .3, wear=.6, dirt=.7), 8)
        k.tube([(-.62, s * .07, .19), (-.30, s * .12, .33)], .008, STEEL, 6), k.tube([(-.62, 0, .19), (-.62, s * .075, .19)], .008, STEEL, 6)
    k.tube([(.33, -.225, .09), (.33, .225, .09)], .010, Mat("paint", "#1f2021", .45, .3, wear=.6, dirt=.7), 7)

    def rim(t, z):  # outline of the tray at height z (0 bottom, 1 rim)
        e = np.array([(-.42 - .16 * z, 0), (-.36 - .13 * z, .20 + .06 * z), (-.05, .24 + .09 * z), (.30 + .10 * z, .21 + .08 * z), (.34 + .14 * z, 0)])
        P = np.concatenate([e, (e * [1, -1])[1:-1][::-1]])
        return fillet(P, .10, 4, closed=True)
    zf = lambda x, z: .40 + .10 * (x + .5) * .35 + z * (.26 + .05 * (x < 0))
    rings = []
    for z in (0, .06, .5, 1.0):
        r = rim(0, z if z else 0)
        s = 1 if z else .82
        rings.append(np.column_stack([r[:, 0] * s, r[:, 1] * s, [zf(x, z) for x in r[:, 0]]]))
    n = len(rings[0])
    k.loft([rings[0], rings[1], rings[2], rings[3]], m, caps=(True, False), sharp=60)
    inner = [np.column_stack([r[:, 0] * .985, r[:, 1] * .98, r[:, 2] + .004]) for r in rings]
    k.loft(inner[::-1], m, caps=(False, True), sharp=60)
    k.tube(rings[3], .009, m, 7, closed=True, up=(0, 0, 1))
    if load != "none":
        sd = k.seed % 99
        lay = {"earth": Mat("soil", "#4a3626", dirt=0, cut=False), "concrete": Mat("concrete", "#8f8d86", .7, wear=0, dirt=.1), "bricks": Mat("terracotta", "#9a4f38", .9, wear=.1, dirt=.3), "leaves": Mat("soil", "#3a2f20", dirt=0, cut=False)}[load]
        e = np.vstack([rings[3], rings[3][:1]])
        t = np.linspace(0, 1, len(e))
        top = .05 if load == "concrete" else .16
        k.grid(lambda u, v: np.column_stack([np.interp(u, t, e[:, 0]) * (1 - v) * .97, np.interp(u, t, e[:, 1]) * (1 - v) * .97, np.interp(u, t, e[:, 2]) * (1 - v) + v * .66 - .045 + top * v ** .7 + (vnoise(np.column_stack([np.cos(u * TAU) * (1 - v), np.sin(u * TAU) * (1 - v), 0 * u]), .35, sd) - .5) * .05]), 24, 6, lay, solid=True, closed_u=True)
        if load == "bricks":
            for i in range(14):
                with k.at(k.u(-.35, .28), k.u(-.17, .17), .72 + .06 * (i % 3), k.u(-25, 25), k.u(-25, 25), k.u(0, 180)):
                    k.box((0, 0, 0), (.2, .1, .06), lay.but(tint=lay.tint * k.u(.8, 1.2)), .003)
        if load == "leaves":
            for i in range(60):
                a, q = i * 2.4, math.sqrt((i + .5) / 60)
                k.decal(f"litter_{i % 4}", (-.04 + .38 * q * math.cos(a), .22 * q * math.sin(a), .80 - .12 * q ** 2), (k.u(-.6, .6), k.u(-.6, .6), 1), rot=k.u(0, 360), w=.075, nu=2, curl=.012, flat=True, detail=i % 2 == 0)
    k.touch((0, 0, .45), .5, .5, dirt=True), k.touch((-.6, 0, .4), .3, .9)


@kind("mixer", 3, SITE | {"construction": 5}, "site", scale=(1, 1), budget=7500)
def mixer(k):
    """a drum mixer on two wheels"""
    c = k.each(["#d8742a", "#c8a22c", "#3f6a8a"])
    m = Mat("paint", c, .45, .1, wear=.7, dirt=.7, fade=.2)
    fr = Mat("paint", "#26282a", .5, .3, wear=.6, dirt=.7)
    crust = Mat("concrete", "#a3a198", .98, wear=0, dirt=0)
    for s in (-1, 1):
        tyre(k, (.30, s * .33, .2), .2, .09, c, "y", 24)
        k.tube(fillet([(.30, s * .26, .2), (.02, s * .24, .82), (-.42, s * .20, .02)], .05), .02, fr, 9)
        k.tube([(-.42, s * .2, .02), (.30, s * .26, .2)], .016, fr, 8)
    k.tube([(.30, -.36, .2), (.30, .36, .2)], .016, fr, 8), k.tube([(-.42, -.2, .03), (-.42, .2, .03)], .02, fr, 8)
    tilt = k.each([38, 62, 20])
    with k.at(.02, 0, .86, ry=tilt):
        P = [(0, -.36), (.2, -.36), (.27, -.30), (.315, -.05), (.315, .06), (.20, .34), (.205, .38)]
        k.lathe(P + [(.188, .38), (.185, .33), (.295, .05), (.295, -.05), (.25, -.28), (0, -.33)], m, 28)
        k.lathe([(.317, -.045), (.332, -.04), (.332, .035), (.317, .04)], Mat("rust", "#4a3a30", .7), 28)
        for i in range(36):
            a = i * TAU / 36
            k.box((.334 * math.cos(a), .334 * math.sin(a), 0), (.012, .012, .07), Mat("rust", "#4a3a30", .7), 0, detail=True)
        for i in range(3):
            a = i * TAU / 3
            k.beam((.24 * math.cos(a), .24 * math.sin(a), -.2), (.15 * math.cos(a + .5), .15 * math.sin(a + .5), .22), .06, .006, fr, (math.cos(a), math.sin(a), 0), 0)
        k.lathe([(.204, .33), (.216, .345), (.214, .385), (.196, .388)], crust, 18, detail=True)
        k.tube([(0, 0, -.36), (0, 0, -.44)], .03, fr, 10)
    k.tube([(.02, -.25, .86), (.02, .25, .86)], .022, fr, 9)
    with k.at(-.1, .30, .62):  # motor under its cover, hand wheel
        k.box((0, .03, 0), (.32, .2, .28), m, .03, (2, 2, 2)), [k.box((x, .132, 0), (.012, .004, .2), fr, 0, detail=True) for x in np.linspace(-.12, .12, 7)]
        k.tube(spline([(.16, .06, -.1), (.3, .1, -.3), (.42, .22, -.6), (.8, .3, -.612)], 6), .006, Mat("rubber", "#d9902a", .6), 5)
    with k.at(.02, -.34, .86, rx=90):
        t = np.linspace(0, TAU, 26, endpoint=False)
        k.tube(np.column_stack([.19 * np.cos(t), .19 * np.sin(t), 0 * t]), .011, fr, 7, closed=True, up=(0, 0, 1))
        for i in range(4):
            k.tube([(0, 0, 0), (.19 * math.cos(i * TAU / 4 + .3), .19 * math.sin(i * TAU / 4 + .3), 0)], .008, fr, 6)
    k.touch((.25, 0, 1.05), .3, .8, dirt=True), k.touch((0, 0, .3), .5, .6, dirt=True)


def trailer(k, L, W, m, z=.42, tongue=.85, jack=True):
    """a small two-wheel chassis along x, tow bar at -x"""
    fr = Mat("paint", "#1f2021", .5, .3, wear=.5, dirt=.7)
    for s in (-1, 1):
        k.box((0, s * W * .36, z - .05), (L, .05, .1), fr, .004, (3, 1, 1), grain=0)
        tyre(k, (L * .08, s * (W / 2 + .11), .29), .29, .17, "#e4e2dc", "y", 28)
        a = np.linspace(.25, math.pi - .25, 12)
        k.grid(lambda u, v, s=s: np.column_stack([L * .08 + .35 * np.cos(.12 + v * (math.pi - .24)), s * (W / 2 + .11) + (u - .5) * .21, .29 + .34 * np.sin(.12 + v * (math.pi - .24))]), 1, 12, m, thick=.004)
        k.box((L / 2 + .02, s * W * .40, z), (.03, .16, .07), Mat("plastic", "#b3150f", .25, wear=0, dirt=.3), .004)
        k.tube([(-L / 2 + .05, s * W * .34, z - .05), (-L / 2 - tongue * .55, 0, z - .05)], .03, fr, 8)
    k.tube([(L * .08, -W / 2 - .1, .29), (L * .08, W / 2 + .1, .29)], .03, fr, 8)
    k.box((-L / 2 - tongue * .62, 0, z - .05), (tongue * .75, .07, .07), fr, .004, grain=0)
    k.lathe(fillet([(0, 0), (.04, 0), (.045, .03), (.03, .06), (0, .07)], .01), STEEL, 12, c=(-L / 2 - tongue, 0, z - .055))
    if jack:
        k.tube([(-L / 2 - tongue * .5, .07, .04), (-L / 2 - tongue * .5, .07, z + .22)], .024, STEEL, 9), k.lathe(fillet([(0, 0), (.09, 0), (.09, .012), (.03, .03), (0, .03)], .004), STEEL, 14, c=(-L / 2 - tongue * .5, .07, .0))
        k.tube([(-L / 2 - tongue * .5, .07, z + .22), (-L / 2 - tongue * .5, .16, z + .23), (-L / 2 - tongue * .5, .16, z + .3)], .007, STEEL, 6)
    for s in (-1, 1):  # chains
        k.tube(spline([(-L / 2 - tongue * .8, s * .03, z - .06), (-L / 2 - tongue * .7, s * .06, z - .24), (-L / 2 - tongue * .45, s * .05, z - .08)], 5), .006, STEEL, 4, detail=True)


@kind("generator", 4, SITE | {"street_work": 4}, "site", scale=(1, 1), budget=7500)
def generator(k):
    """a generator or air compressor under a hood on a trailer"""
    c, L = k.each([("#e6e2d6", 1.9), ("#d8a42a", 1.7), ("#3a6a4a", 2.0), ("#c84a2a", 1.8)])
    m = Mat("paint", c, .4, .05, wear=.4, dirt=.65, fade=.25)
    W, H, z = .95, .86, .44
    trailer(k, L, W, m, z)
    with k.at(0, 0, z):
        prof = fillet([(-W / 2, 0), (W / 2, 0), (W / 2, H * .72), (W / 2 - .12, H), (-W / 2 + .12, H), (-W / 2, H * .72)], .05, 4, closed=True)
        with k.frame([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]):
            k.prism(prof, -L / 2, L / 2, m, .012)
        for s in (-1, 1):  # doors with louvres, latches, seams
            for x in (-L * .24, L * .24):
                k.box((x, s * (W / 2 + .002), H * .38), (L * .44, .012, H * .62), m, .004, (3, 1, 3))
                for i in range(9):
                    with k.at(x + L * .06, s * (W / 2 + .009), H * .18 + i * .044, rx=s * 28):
                        k.box((0, 0, 0), (L * .24, .012, .022), m, .002)
                k.box((x - L * .17, s * (W / 2 + .014), H * .40), (.03, .014, .09), BLACK, .003)
            k.decal("maker_1", (-L * .1, s * (W / 2 + .0085), H * .60), (0, s, 0), w=.3, rough=.3)
            k.decal("mark_3", (L * .33, s * (W / 2 + .009), H * .2), (0, s, 0), w=.16) if k.n % 2 else None
        k.box((L / 2 + .004, 0, H * .40), (.01, W * .74, H * .52), Mat("galv", "#5f6263", .6, wear=.1, dirt=.6), .003, (1, 5, 4))
        for i in range(12):
            k.box((L / 2 + .012, 0, H * .17 + i * .038), (.012, W * .7, .008), Mat("paint", "#1c1d1e", .5), 0, detail=True)
        k.box((-L / 2 - .006, .1, H * .52), (.014, .46, .3), Mat("paint", "#26282a", .4, wear=.2, dirt=.3), .004)  # panel
        for i in range(3):
            with k.at(-L / 2 - .014, -.03 + i * .13, H * .58, ry=-90):
                k.lathe(fillet([(0, 0), (.035, 0), (.035, .01), (.03, .012), (0, .008)], .002), STEEL, 14), k.lathe([(0, .0085), (.028, .0085)], Mat("ceramic", "#e8e6de", .1), 14, detail=True)
        for i in range(4):
            k.box((-L / 2 - .02, -.06 + i * .07, H * .44), (.014, .03, .03), Mat("plastic", ("#c4201a", "#1f8a3f", "#1b1b1b", "#d8a42a")[i], .4), .004, detail=True)
        k.tube([(L * .3, W * .2, H - .01), (L * .3, W * .2, H + .16), (L * .3 + .05, W * .2, H + .2)], .026, Mat("rust", "#6a4a3a", .8), 10)  # exhaust
        k.tube(fillet([(-.1, 0, H - .02), (-.1, 0, H + .05), (.1, 0, H + .05), (.1, 0, H - .02)], .02), .012, STEEL, 8)
    k.tube(spline([(-L / 2 - .01, -.2, z + .3), (-L / 2 - .2, -.3, .3), (-L / 2 - .3, -.55, .02), (-L / 2 + .3, -.9, .014), (L * .2, -.8, .014)], 7), .012, Mat("rubber", "#d9902a" if k.n % 2 else "#1c1d1e", .6, dirt=.5), 6)
    for s in (-1, 1):
        k.touch((0, s * W / 2, z), .7, .5, dirt=True)


@kind("light_tower", 3, SITE | {"street_work": 3}, "site", scale=(1, 1), lit=True, budget=8000)
def light_tower(k):
    """a mast with four lamps on a trailer, 5 m high"""
    c = k.each(["#d8a42a", "#e4e1d8", "#c84a2a"])
    m = Mat("paint", c, .4, .05, wear=.4, dirt=.6, fade=.2)
    L, W, z = 1.5, .85, .44
    trailer(k, L, W, m, z, .8)
    k.box((.1, 0, z + .28), (L * .82, W, .56), m, .03, (3, 2, 2))
    for s in (-1, 1):
        for i in range(7):
            k.box((.25, s * (W / 2 + .004), z + .14 + i * .045), (.5, .01, .018), Mat("paint", "#1c1d1e", .5), .001, detail=i % 2 == 1)
        k.tube([(-L * .3, s * W * .45, z - .05), (-L * .3, s * (W * .45 + .55), z - .05)], .028, STEEL, 8), k.tube([(-L * .3, s * (W * .45 + .52), .03), (-L * .3, s * (W * .45 + .52), z + .2)], .022, STEEL, 8), k.box((-L * .3, s * (W * .45 + .52), .015), (.18, .18, .03), wd(k), .004)
    x0 = -L * .38
    zs = [z, 2.0, 3.4, 4.7]
    for i in range(3):
        w = .10 - .02 * i
        k.box((x0, 0, (zs[i] - .3 * (i > 0) + zs[i + 1]) / 2), (w, w, zs[i + 1] - zs[i] + .3 * (i > 0)), GALV, .004, (1, 1, 4), grain=2)
        k.box((x0, 0, zs[i + 1] - .03), (w + .03, w + .03, .06), Mat("paint", "#1c1d1e", .5), .003, detail=True)
    k.box((x0, 0, 4.72), (.05, 1.15, .05), GALV, .004)
    G = Mat("ceramic", "#dfe6ea", .1, wear=0, dirt=.15, glow=True)
    for y, zz in ((-.42, 4.62), (.42, 4.62), (-.42, 4.98), (.42, 4.98)):
        with k.at(x0 - .06, y, zz, ry=-20):
            k.box((0, 0, 0), (.12, .34, .28), Mat("paint", "#26282a", .5, wear=.3, dirt=.4), .012), k.box((-.063, 0, 0), (.006, .30, .24), G, 0)
            for q in range(6):
                k.box((.07, -.13 + q * .052, 0), (.03, .01, .22), Mat("paint", "#26282a", .5), .001, detail=True)
        k.tube([(x0, y, 4.74), (x0 - .03, y, zz)], .012, STEEL, 6)
    a = np.linspace(0, 1, 60)
    k.tube(np.column_stack([x0 + .10 + .05 * np.cos(a * TAU * 9), .05 * np.sin(a * TAU * 9), 1.1 + 3.4 * a]), .006, BLACK, 4, simplify=False, detail=True)


@kind("work_light", 3, SITE | {"street_work": 3}, "site", scale=(1, 1), lit=True)
def work_light(k):
    """two floodlights on a tripod"""
    y = Mat("paint", k.each(["#e0b020", "#d8501e", "#2b2d2f"]), .45, wear=.5, dirt=.5)
    H = k.each([1.55, 1.8, 1.3])
    for i in range(3):
        a = i * TAU / 3 + .4
        c, s = math.cos(a), math.sin(a)
        k.tube([(c * .06, s * .06, .55), (c * .52, s * .52, .02)], .011, y, 7), k.tube([(c * .02, s * .02, .28), (c * .30, s * .30, .28)], .007, y, 6)
        k.lathe(fillet([(0, 0), (.02, 0), (.02, .03), (0, .035)], .004), BLACK, 9, c=(c * .525, s * .525, 0))
    k.tube([(0, 0, .22), (0, 0, H * .7)], .017, y, 9), k.tube([(0, 0, H * .7), (0, 0, H)], .012, STEEL, 8), k.lathe(fillet([(.012, -.02), (.027, -.02), (.027, .02), (.012, .02)], .004), BLACK, 10, c=(0, 0, H * .7))
    k.box((0, 0, H), (.62, .03, .03), y, .004)
    for s in (-1, 1):
        with k.at(s * .2, -.02, H + .16, rx=k.u(-8, 26), rz=s * k.u(-4, 16)):
            k.box((0, 0, 0), (.27, .09, .2), y, .01, (2, 1, 2)), k.box((0, -.047, 0), (.235, .006, .165), Mat("ceramic", "#dfe6ea", .08, wear=0, dirt=.15, glow=True), 0)
            for i in range(5):
                k.tube([(-.10 + i * .05, -.06, -.095), (-.10 + i * .05, -.06, .095)], .002, STEEL, 4, detail=True)
            for i in range(3):
                k.tube([(-.13, -.06, -.07 + i * .07), (.13, -.06, -.07 + i * .07)], .002, STEEL, 4, detail=True)
            for i in range(8):
                k.box((-.105 + i * .03, .055, 0), (.004, .03, .16), y, 0, detail=True)
        k.tube(fillet([(s * .2 - .15, -.02, H + .16), (s * .2 - .15, 0, H + .01), (s * .2 + .15, 0, H + .01), (s * .2 + .15, -.02, H + .16)], .02), .006, STEEL, 6)
    k.tube(spline([(.05, .03, H), (.03, .05, H * .6), (.05, .06, .25), (.12, .25, .012), (.4, .5, .008), (.75, .42, .008)], 6), .0055, Mat("rubber", "#e0b020" if k.n else "#1c1d1e", .6, dirt=.5), 5)


@kind("tool_chest", 4, SITE | {"construction": 5, "street_work": 2, "alley": 1}, "site", scale=(1, 1))
def tool_chest(k):
    """a steel job box with recessed locks"""
    c, L, D, H = k.each([("#7d5a34", 1.22, .62, .72), ("#8f2f22", 1.5, .76, .8), ("#2b2d2f", .9, .5, .5), ("#c8b03a", 1.22, .62, .72)])
    m = Mat("paint", c, .5, .15, wear=1, dirt=.7, fade=.2)
    for s in (-1, 1):
        k.box((s * L * .36, 0, .05), (.12, D * .96, .1), m, .004, grain=1)
    k.box((0, 0, .1 + H * .39), (L, D, H * .78), m, .008, (5, 3, 3))
    op = k.each([0, 0, 0, 1])
    with k.at(0, D / 2, .1 + H * .78, rx=-62 if op else 0):
        k.box((0, -D / 2 - .008, H * .11), (L + .02, D + .02, H * .22), m, .01, (5, 3, 1))
        k.decal("maker_2", (0, -D - .0182, H * .11), (0, -1, 0), w=.3, rough=.4)
    for x in (-L * .3, L * .3):
        k.box((x, -D / 2 - .002, .1 + H * .66), (.13, .01, .14), Mat("paint", "#16171a", .6, wear=.4, dirt=.4), .003)
        k.box((x, -D / 2 - .012, .1 + H * .66), (.05, .03, .06), Mat("steel", "#a9a59a", .35, wear=.2, dirt=.4), .006), k.tube(fillet([(x - .016, -D / 2 - .012, .1 + H * .69), (x - .016, -D / 2 - .012, .1 + H * .73), (x + .016, -D / 2 - .012, .1 + H * .73), (x + .016, -D / 2 - .012, .1 + H * .69)], .01), .005, STEEL, 6)
    for s in (-1, 1):
        k.tube(fillet([(s * L / 2, -.08, .1 + H * .5), (s * (L / 2 + .035), -.08, .1 + H * .46), (s * (L / 2 + .035), .08, .1 + H * .46), (s * L / 2, .08, .1 + H * .5)], .012), .008, STEEL, 7)
    k.decal("stick_3", (-.05, -D / 2 - .0006, .1 + H * .3), (0, -1, 0), rot=9), k.decal("stick_7", (.12, -D / 2 - .0006, .1 + H * .36), (0, -1, 0), rot=-14)
    if op:
        k.box((0, 0, .1 + H * .79), (L * .96, D * .92, .01), Mat("soil", "#0d0c0b", dirt=0, wear=0), 0)
        for i in range(5):
            k.tube([(-L * .4 + i * .2, -.1, .1 + H * .8), (-L * .4 + i * .2 + k.u(-.1, .1), .2, .1 + H * .8 + .02)], .016, Mat("plastic", k.pick("#e0801e #d8b42c #2b2d2f #c23b22"), .4, wear=.3, dirt=.4), 8)
    k.touch((0, -D / 2, .1 + H * .78), .4, .9), k.touch((0, -D / 2, .1), .7, .6, dirt=True)


@kind("plate_compactor", 3, SITE | {"street_work": 5}, "site", scale=(1, 1), budget=6000)
def plate_compactor(k):
    m = Mat("paint", k.each(["#e0b020", "#c8402a", "#2f6a9a"]), .45, .1, wear=.8, dirt=.8, fade=.2)
    k.loft([np.column_stack([rrect(.62 * a, .46, .05, 3) + [b, 0], np.full(len(rrect(1, 1, .05, 3)), z)]) for a, b, z in ((.82, 0, 0), (1, 0, .05), (1.02, 0, .075), (.98, 0, .075), (.80, 0, .02))], m, sharp=50)
    k.box((0, 0, .15), (.38, .30, .16), m, .02, (2, 2, 1))
    k.box((.02, 0, .29), (.40, .34, .03), Mat("paint", "#26282a", .5, wear=.4, dirt=.6), .004)
    with k.at(.02, .0, .42):  # the engine
        k.box((0, 0, -.02), (.24, .22, .18), Mat("paint", "#d8d6cf", .5, wear=.3, dirt=.6), .02), k.box((-.02, 0, .12), (.26, .2, .09), Mat("paint", "#b8201a" if k.n != 1 else "#26282a", .3, wear=.3, dirt=.4), .025, (2, 2, 1))
        k.lathe(fillet([(0, 0), (.03, 0), (.03, .022), (0, .026)], .005), BLACK, 12, c=(-.05, .03, .165))
        k.box((.05, -.15, .02), (.15, .08, .10), Mat("steel", "#77797a", .55, wear=.1, dirt=.7), .014), k.box((-.02, .15, .0), (.14, .08, .12), BLACK, .012)
        for i in range(6):
            k.box((-.09 + i * .035, -.112, -.02), (.008, .02, .13), Mat("steel", "#8a8c8c", .5), 0, detail=True)
        with k.at(.13, 0, -.01, ry=90):
            k.lathe(fillet([(0, 0), (.085, 0), (.085, .05), (.06, .06), (0, .06)], .008), Mat("paint", "#26282a", .5, wear=.3, dirt=.5), 18)
    for s in (-1, 1):
        k.tube(fillet([(-.16, s * .14, .28), (-.30, s * .17, .55), (-.72, s * .19, .98), (-.80, 0, 1.0)], .06), .014, m, 9)
        k.tube([(-.24, s * .16, .42), (-.24, s * .16, .30)], .02, BLACK, 7, detail=True)
        k.tube(fillet([(.26, s * .13, .28), (.26, s * .13, .60), (.0, s * .13, .60), (-.18, s * .13, .28)], .05), .011, Mat("paint", "#26282a", .5, wear=.5, dirt=.5), 8)
    k.tube([(.26, -.13, .59), (.26, .13, .59)], .011, Mat("paint", "#26282a", .5, wear=.5, dirt=.5), 8)
    k.touch((0, 0, 0), .5, .9, dirt=True), k.touch((0, 0, .1), .4, .8)


@kind("jackhammer", 3, SITE | {"street_work": 5}, "site", scale=(1, 1))
def jackhammer(k):
    """a breaker lying in rubble with its hose"""
    c = k.each(["#d8a42a", "#b8302a", "#4a5a4a"])
    m = Mat("paint", c, .5, .2, wear=1, dirt=.7)
    st = Mat("steel", "#6f7274", .45, wear=.2, dirt=.6)
    with k.at(0, 0, .10, ry=86, rz=k.u(-10, 10)):
        k.lathe(fillet([(0, -.32), (.05, -.32), (.055, -.1), (.065, -.08), (.065, .16), (.05, .2), (.05, .3), (0, .3)], .012), m, 18)
        for z in (-.2, -.13, .02, .1):
            k.lathe([(.056, 0), (.07, .004), (.07, .016), (.056, .02)], m, 18, c=(0, 0, z), detail=True)
        for a in range(4):
            b = a * TAU / 4 + .78
            k.tube([(.062 * math.cos(b), .062 * math.sin(b), -.3), (.062 * math.cos(b), .062 * math.sin(b), .1)], .009, st, 7)
        k.tube([(0, 0, .3), (0, 0, .62), (0, 0, .70)], [.019, .017, .004], st, 8), k.lathe(fillet([(.02, 0), (.034, .0), (.034, .02), (.02, .02)], .003), st, 12, c=(0, 0, .34))
        k.tube(spline([(0, .27, -.33), (0, .12, -.36), (0, 0, -.35), (0, -.12, -.36), (0, -.27, -.33)], 5), .018, m, 9)
        for s in (-1, 1):
            k.tube([(0, s * .14, -.357), (0, s * .285, -.325)], .023, Mat("rubber", "#1b1b1c", .8, dirt=.5), 9)
    k.tube(spline([(-.36, .06, .11), (-.62, .12, .06), (-.9, -.1, .02), (-.7, -.5, .017), (-.1, -.55, .017), (.3, -.3, .03), (.0, -.12, .03), (-.4, -.3, .045), (-.5, .4, .017), (.1, .55, .017)], 7), .015, Mat("rubber", k.pick("#a8281e #1c1d1e #c8a22c"), .7, wear=.1, dirt=.6), 7)
    for i in range(22 if k.lod == 0 else 5):
        a, q = k.u(0, TAU), k.u(.1, .5)
        s = k.u(.03, .12)
        with k.at(.45 + q * math.cos(a), q * math.sin(a) * .8, s * .2, k.u(-20, 20), k.u(-20, 20), k.u(0, 360)):
            k.box((0, 0, 0), (s, s * k.u(.6, 1), s * k.u(.4, .7)), Mat("concrete", k.pick("#9a968c #55524e #8a867c"), .95, wear=.1, dirt=.3), s * .15, taper=k.u(.6, .95))


@kind("extension_ladder", 4, {"construction": 4, "alley": 2, "yard": 1, "driveway": 1}, "site", scale=(1, 1), back=True)
def extension_ladder(k):
    """leaning against what is behind it (+y), 3.4 to 4.4 m, or lying along a wall"""
    H, lean, c = k.each([(3.9, 15, "#c9ccca"), (4.4, 14, "#d8621e"), (3.2, 90, "#c9ccca"), (3.4, 17, "#d8b42c")])
    m = Mat("galv" if k.n in (0, 2) else "plastic", c, .4, wear=.2, dirt=.4)
    al = Mat("steel", "#b4b7b7", .4, wear=.15, dirt=.4)
    fly = .8 if lean < 90 else .25

    def rails(L, w, y, foot):
        for s in (-1, 1):
            k.box((s * w / 2, y, L / 2), (.026, .068, L), m, .003, (1, 1, 5), grain=2)
        for i in range(int((L - .12) / .305) + 1):
            k.tube([(-w / 2, y, .14 + i * .305), (w / 2, y, .14 + i * .305)], .015, al, 7)
        if foot:
            for s in (-1, 1):
                k.box((s * w / 2, y - .01, .015), (.05, .11, .03), BLACK, .006)
    with k.at(0, -math.tan(math.radians(lean)) * H * .5 if lean < 80 else 0, .02 if lean < 80 else .22, rx=-lean if lean < 80 else 0, ry=90 if lean > 80 else 0, rz=0):
        L = H / math.cos(math.radians(lean)) if lean < 80 else H
        L1 = L - fly
        with k.at(0, 0, -L / 2 if lean > 80 else 0):
            rails(L1, .42, 0, True)
            with k.at(0, -.072, fly):
                rails(L1, .37, 0, False)
            for s in (-1, 1):
                k.box((s * .2, -.04, L1 - .08), (.05, .06, .09), al, .004), k.box((s * .185, -.07, fly + .24), (.03, .07, .12), al, .004)
            k.tube(spline([(.03, -.10, fly + .3), (.05, -.11, 1.2), (.02, -.10, .5), (.06, -.05, .2)], 5), .005, Mat("canvas", "#d9cfae", .9, dirt=.5), 5)
            k.decal("stick_9", (.21 + .0132, 0, 1.4), (1, 0, 0), w=.05, h=.12, detail=True)


@kind("tarp_heap", 5, SITE | {"alley": 3, "encampment": 4, "yard": 1}, "site", scale=(.9, 1.15), budget=6500)
def tarp_heap(k):
    """something under a tarpaulin, weighed down with bricks"""
    c = k.each(["#2a5f9a", "#8a7a55", "#2f4a34", "#b8bcc0", "#7a5a34"])
    sd = k.seed % 9999
    boxes = k.each([[(.0, .0, .9, .6, .55), (.5, .15, .5, .5, .35)], [(-.2, 0, .7, .7, .8), (.45, .1, .5, .6, .5)], [(0, 0, 1.3, .7, .45)], [(-.35, 0, .5, .6, .9), (.25, -.05, .7, .6, .6), (.75, .1, .3, .4, .3)], [(0, 0, 1.0, .8, .35), (.1, .1, .5, .4, .75)]])
    n = 46
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    X, Y = u.ravel() * 1.35, v.ravel() * 1.05
    P = np.column_stack([X, Y, 1.02 + .02 * np.sin(X * 5) + 0 * X])
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (i * (n + 1) + j).ravel()
    F = np.stack([a, a + 1, a + n + 2, a + n + 1], -1)
    col = []
    for x, y, w, d, h in boxes:
        V = np.array([(x + sx * w / 2, y + sy * d / 2, z) for z in (0, h) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        col.append((V, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]))
    Q = k.cloth("tarp", P, F, collide=col, frames=70, mass=.25, tension=20, bend=.6, thickness=.012)
    m = Mat("film" if k.n in (0, 3) else "canvas", c, .45 if k.n in (0, 3) else .85, wear=0, dirt=.5, var=.06, fade=.25, cut=False, dust=.6)
    uv = np.column_stack([X, Y])
    k.soft(Q, F, m, uv[F].reshape(-1, 2), target=5200)
    for q in range(5):
        t = q * TAU / 5 + .4
        x, y = 1.12 * math.cos(t), .86 * math.sin(t)
        d = np.hypot(Q[:, 0] - x, Q[:, 1] - y)
        z = Q[d < .1, 2].max() if (d < .1).any() else 0
        if z < .12:
            with k.at(x, y, z + .034, k.u(-4, 4), k.u(-4, 4), k.u(0, 180)):
                k.box((0, 0, 0), (.2, .1, .062), Mat("terracotta", "#9a4f38", .9, wear=.4, dirt=.5), .003)


@kind("mini_digger", 3, SITE | {"construction": 3, "street_work": 2}, "site", scale=(1, 1), budget=8000)
def mini_digger(k):
    """a 1.7 t excavator, parked with its bucket on the ground; along x, the bucket at -x"""
    c = k.each(["#e0a81e", "#d8611e", "#d9d6cc"])
    m = Mat("paint", c, .4, .05, wear=.55, dirt=.7, fade=.15)
    dk = Mat("paint", "#232527", .5, .2, wear=.5, dirt=.6)
    rb = Mat("rubber", "#1a1a1b", .9, wear=0, dirt=.8)
    for s in (-1, 1):  # tracks
        q = fillet([(-.72, .02), (.72, .02), (.82, .2), (.72, .36), (-.72, .36), (-.82, .2)], .12, 4, closed=True)
        with k.at(0, s * .42, 0, rx=90):
            k.prism(q, -.115, .115, rb, .012, holes=[q * .82 + [0, .034]])
            for i in range(34):  # lugs
                t = i / 34
                P = np.vstack([q, q[:1]])
                l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                p = np.array([np.interp(t * l[-1], l, P[:, 0]), np.interp(t * l[-1], l, P[:, 1])])
                e = np.array([np.interp((t * l[-1] + .01) % l[-1], l, P[:, 0]), np.interp((t * l[-1] + .01) % l[-1], l, P[:, 1])]) - p
                with k.at(p[0], p[1], 0, rz=math.degrees(math.atan2(e[1], e[0]))):
                    k.box((0, 0, 0), (.035, .03, .22), rb, 0, detail=True)
            k.box((0, .2, 0), (1.15, .16, .13), dk, .01)
            for x, r in ((-.66, .13), (.66, .13)):
                k.lathe(fillet([(0, -.1), (r, -.1), (r, .1), (0, .1)], .015), dk, 16, c=(x, .19, 0))
            for x in (-.33, 0, .33):
                k.lathe(fillet([(0, -.1), (.065, -.1), (.065, .1), (0, .1)], .01), dk, 10, c=(x, .1, 0))
    k.box((0, 0, .32), (.8, .62, .16), dk, .01)
    k.beam((-.9, 0, .08), (-.9, 0, .33), 1.05, .03, dk, (1, 0, 0), .004)  # dozer blade
    for s in (-1, 1):
        k.beam((-.88, s * .25, .2), (-.2, s * .25, .3), .05, .05, dk, (0, 0, 1), .004)
    k.lathe(fillet([(0, .40), (.3, .40), (.3, .47), (0, .47)], .01), dk, 22)
    turn = k.each([0, 18, -12])
    with k.at(0, 0, .47, rz=turn):
        k.prism(fillet([(-.5, -.48), (.38, -.48), (.66, -.3), (.66, .3), (.38, .48), (-.5, .48)], .1, 4, closed=True), 0, .16, m, .02)
        k.prism(fillet([(.05, -.47), (.38, -.47), (.65, -.29), (.65, .29), (.38, .47), (.05, .47)], .1, 4, closed=True), .16, .58, m, .03)  # engine hood
        for i in range(6):
            k.box((.655, 0, .24 + i * .05), (.012, .4, .02), dk, .001, detail=True)
        k.decal("maker_3", (.25, -.471, .42), (0, -1, 0), w=.22, rough=.3)
        k.box((-.02, 0, .30), (.42, .44, .12), Mat("leather", "#1c1c1e", .6, wear=.3, dirt=.4), .03, (2, 2, 1)), k.box((.16, 0, .58), (.09, .42, .5), Mat("leather", "#1c1c1e", .6, wear=.3, dirt=.4), .03, (1, 2, 2))  # seat
        for s in (-1, 1):
            k.tube([(-.06, s * .29, .3), (-.08, s * .29, .52)], .012, dk, 7), k.lathe(fillet([(0, 0), (.018, 0), (.02, .05), (0, .07)], .008), BLACK, 9, c=(-.08, s * .29, .51))
            k.tube(fillet([(-.42, s * .42, .16), (-.38, s * .42, 1.5), (.42, s * .42, 1.52), (.46, s * .42, .55)], .08), .025, dk, 9)  # canopy posts
        k.prism(fillet([(-.52, -.47), (.5, -.47), (.5, .47), (-.52, .47)], .08, 4, closed=True), 1.52, 1.57, m, .012)
        # boom, stick, bucket in the plane y = 0
        S, E, T = np.array([-.52, 0, .16]), np.array([-1.35, 0, 1.45]), np.array([-1.95, 0, .42])
        k.box((-.55, 0, .1), (.16, .22, .26), dk, .02)
        knee = np.array([-.82, 0, 1.05])
        for a, b, w in ((S, knee, .17), (knee, E, .14), (E + [.16, 0, .12], T, .12)):
            k.beam(a, b, .10, w, m, np.cross(b - a, (0, 1, 0)), .008)
        for p, r in ((S, .06), (E, .055), (T, .045)):
            with k.at(*p, rx=90):
                k.lathe(fillet([(0, -.08), (r, -.08), (r, .08), (0, .08)], .006), dk, 12)
        for a, b in ((S + [-.02, 0, -.1], knee + [-.12, 0, -.12]), (knee + [.02, 0, .14], E + [.18, 0, .22]), (E + [-.12, 0, -.04], T + [-.04, 0, .28])):  # rams
            j = a + (b - a) * .55
            k.tube([a, j], .032, dk, 9), k.tube([j, b], .017, Mat("steel", "#c9cccc", .15, wear=0, dirt=.2), 8)
        with k.at(*T, ry=k.each([8, -6, 20])):
            q = np.array([(.10, .02), (.02, .06), (-.16, .02), (-.27, -.12), (-.26, -.26), (-.14, -.36), (.02, -.37), (.0, -.33), (-.12, -.32), (-.22, -.24), (-.23, -.12), (-.13, -.01), (.0, .02)])
            with k.at(rx=90):
                k.prism(q, -.20, .20, dk, .004)
                for s in (-1, 1):
                    k.prism(np.array([(.10, .02), (.02, .06), (-.16, .02), (-.27, -.12), (-.26, -.26), (-.14, -.36), (.03, -.37)]), s * .20 - .008, s * .20 + .008, dk, .002)
            for y in np.linspace(-.17, .17, 5):
                k.beam((.0, y, -.352), (.12, y, -.36), .045, .025, STEEL, (0, 0, 1), .004)
        for s in (-1, 1):  # hoses along the boom
            k.tube(spline([S + [.05, s * .07, .15], knee + [.1, s * .07, .05], knee + [-.1, s * .07, .16], E + [.06, s * .07, .1], E + [-.12, s * .06, -.3]], 5), .010, BLACK, 5)
    k.touch((0, 0, .2), 1.0, .7, dirt=True)


@kind("arrow_board", 2, {"street_work": 4}, "roadwork", scale=(1, 1), lit=True, budget=7500)
def arrow_board(k):
    """a trailer with an arrow of lamps, faces -y"""
    m = Mat("paint", k.each(["#e07a1e", "#e0b020"]), .45, wear=.4, dirt=.6, fade=.2)
    with k.at(0, .1, 0, rz=0):
        trailer(k, 1.3, .8, m, .42, .7)
        k.box((.1, 0, .62), (.9, .5, .32), m, .02, (2, 2, 1)), k.box((.1, 0, .80), (1.0, .55, .02), Mat("ceramic", "#10131c", .1, wear=0, dirt=.35, dust=.6), .003)
        for x in (-.55, .55):
            k.box((x, -.1, 1.35), (.06, .06, 1.5), GALV, .004, (1, 1, 3), grain=2)
    W, H, z = 2.1, 1.05, 2.05
    k.box((0, -.04, z), (W, .06, H), Mat("paint", "#17181a", .6, wear=.4, dirt=.5), .006, (5, 1, 3))
    for s in (-1, 1):
        k.box((0, -.05, z + s * (H / 2 + .008)), (W + .05, .1, .02), GALV, .002, grain=0), k.box((s * (W / 2 + .012), -.05, z), (.025, .1, H), GALV, .002, grain=2)
    amber, off = Mat("ceramic", "#ff9a1e", .2, wear=0, dirt=.1, glow=True), Mat("ceramic", "#6a4a1e", .2, wear=0, dirt=.2)
    d = 1 if k.n == 0 else -1
    on = [(d * x, 0) for x in (-.46, -.2, .06, .32)] + [(d * .72, 0), (d * .55, .17), (d * .55, -.17), (d * .38, .34), (d * .38, -.34)]
    rest = [(-d * .72, 0), (-d * .55, .17), (-d * .55, -.17), (-d * .38, .34), (-d * .38, -.34)]
    for l, t in ((on, amber), (rest, off)):
        for x, y in l:
            with k.at(x, -.07, z + y, rx=90):
                k.lathe(fillet([(.062, 0), (.066, 0), (.066, .035), (.062, .035)], .002), Mat("plastic", "#101113", .5), 14, a0=0, a1=180), k.lathe([(.056, .002), (.05, .012), (0, .02)], t, 14)
