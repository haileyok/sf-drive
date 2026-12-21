"""The tenth set, second part: tents, trees in boxes, sacks, tanks, straw and cages; what a crew drinks and where it hangs its vests."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bush, crumple, lump
from recipes_backdoor import printed
from recipes_corner import BLACK
from recipes_crew import CEMENT, DARK, ORANGE, RUSTY, YELLOW, brush, dunnage, hose
from recipes_goods import words
from recipes_site import GALV, STEEL, STUD, pallet_boards, trailer, wd
from recipes_works import plat

IRON = Mat("steel", "#4a4540", .62, .6, wear=.25, dirt=.6)
SITE = {"construction": 4, "street_work": 4}


# ------------------------------------------------------------------ over a hole in the road
@kind("splice_tent", 4, {"street_work": 5}, "roadwork", scale=(1, 1), budget=5500, coarse=620)
def splice_tent(k):
    """who joins cables sits dry: a tent over an open manhole, its door rolled up; blue and white, orange, yellow with a skirt, a big umbrella"""
    n = k.n
    c, c2 = k.each([("#e8e6de", "#2f5f9a"), ("#d8641c", "#e6e2d6"), ("#e0b024", "#e0b024"), ("#d8641c", "#e8e6de")])
    if n == 3:
        k.lathe(fillet([(0, 0), (.21, 0), (.21, .05), (.05, .07), (.05, .22), (0, .22)], .01), CEMENT, 20, c=(.55, .4, 0)), k.tube([(.55, .4, .1), (.42, .3, 2.25)], .018, STEEL, 9)
        R, N = 1.15, 8
        for i in range(N):
            m = Mat("canvas", c if i % 2 else c2, .7, wear=.1, dirt=.35)
            a0, a1 = i / N * TAU, (i + 1) / N * TAU

            def f(u, v, a0=a0, a1=a1):
                a = a0 + (a1 - a0) * u
                r = v * R * (np.cos(np.pi / N) / np.cos(a - (a0 + a1) / 2)) * (1 - .05 * np.sin(u * np.pi) * v)
                return np.column_stack([.42 + r * np.cos(a), .3 + r * np.sin(a), 2.26 - .42 * v ** 1.8 - .02 * np.sin(u * np.pi) * v])
            k.grid(f, 5, 7, m, thick=.002)
            k.tube([(.42 + .02 * math.cos(a0), .3 + .02 * math.sin(a0), 2.20), (.42 + R * math.cos(a0), .3 + R * math.sin(a0), 1.83)], .004, STEEL, 4, detail=True)
        k.lathe([(0, .0), (.02, 0), (.012, .05), (0, .06)], STEEL, 8, c=(.42, .3, 2.25))
    else:
        W, D, H, top = 1.55, 1.45, 1.55, k.each([2.05, 1.95, 1.9])
        wall, roof = Mat("canvas", c, .65, wear=0, dirt=.22, dust=.1), Mat("canvas", c2, .6, wear=0, dirt=.15, dust=.1)
        sag = lambda u, v, s: .035 * np.sin(u * np.pi) * np.sin(v * np.pi) + .012 * np.sin(v * 9 + s) * np.sin(u * 7 + s)  # noqa: E731
        for i, (x, y, r, w, d) in enumerate(((0, D / 2, 180, W, 1), (-W / 2, 0, -90, D, 1), (W / 2, 0, 90, D, 1))):
            with k.at(x, y, 0, rz=r):
                k.grid(lambda u, v, w=w, i=i: ((u - .5) * w, sag(u, v, i), .02 + v * (H - .02)), 12, 10, wall, thick=.002)
                if i != 0:
                    k.grid(lambda u, v, w=w: ((u - .5) * w * .5, sag(u * .5 + .25, v * .3 + .5, i) - .006, H * .52 + v * .42), 6, 4, Mat("film", "#c9d6d8", .12, wear=0, dirt=.3), thick=.001)
        for s in (-1, 1):      # the open front: two strips beside the door and a roll above it
            k.grid(lambda u, v, s=s: (s * (W / 2 - .26 * u), -D / 2 + .02 * np.sin(u * 5 + v * 3), .02 + v * (H - .02)), 4, 8, wall, thick=.002)
        with k.at(0, -D / 2 + .05, H - .19, ry=90):
            with k.warp(lump(.018, .18, 3)):
                k.lathe(fillet([(0, -W * .33), (.055, -W * .33), (.055, W * .33), (0, W * .33)], .02), wall, 14)
        for x in (-.3, .3):
            k.tube([(x, -D / 2 + .03, H - .12), (x, -D / 2 - .012, H - .19), (x, -D / 2 + .05, H - .25)], .008, BLACK, 4, flat=.2, up=(1, 0, 0), detail=True)
        apex = np.array([0, 0, top])
        C = [np.array(p) for p in ((-W / 2 - .04, -D / 2 - .04, H), (W / 2 + .04, -D / 2 - .04, H), (W / 2 + .04, D / 2 + .04, H), (-W / 2 - .04, D / 2 + .04, H))]
        for i in range(4):
            a, b = C[i], C[(i + 1) % 4]
            k.grid(lambda u, v, a=a, b=b: (a * (1 - u[:, None]) + b * u[:, None]) * (1 - v[:, None]) + apex * v[:, None] - np.column_stack([0 * u, 0 * u, .07 * np.sin(v * np.pi) * (.4 + .6 * np.sin(u * np.pi))]), 8, 6, roof, thick=.002)
            o = (a + b) / 2 * [1, 1, 0]
            o = o / np.linalg.norm(o)
            k.grid(lambda u, v, a=a, b=b, o=o: a * (1 - u[:, None]) + b * u[:, None] + o * .004 - np.column_stack([0 * u, 0 * u, v * (.13 + .02 * np.sin(u * 20))]), 12, 2, roof, thick=.0015)
        for x in (-W / 2, W / 2):
            for y in (-D / 2, D / 2):
                k.tube([(x * .985, y * .985, .0), (x * .985, y * .985, H + .01)], .014, GALV, 7)
        if n == 2:
            words(k, "FIBER CREW", "ArchivoBlack", .11, "#1d1e20", .0, -D / 2 - .058, H - .085, .8)
        else:
            words(k, "HALYARD LINE", "ArchivoBlack", .085, "#f0ede4" if n == 0 else "#d8641c", .0, -D / 2 - .058, H - .085, .8)
    # the hole, its lid beside it, a rail round it with a ladder
    k.lathe([(.36, .0), (.46, .0), (.46, .03), (.36, .03)], IRON, 26), k.lathe([(0, .004), (.36, .004)], Mat("soil", "#050505", dirt=0, wear=0), 26)
    with k.at(-1.22 if n != 3 else -.95, -.25 if n != 3 else -.55, .0, rz=20):
        k.lathe(fillet([(0, 0), (.375, 0), (.375, .035), (0, .036)], .006), IRON, 26)
    for s in (-1, 1):
        k.box((s * .16 + .02, .28, .55), (.03, .05, 1.5), ORANGE, .003, grain=2)
    for i in range(4):
        k.tube([(-.14, .28, .15 + .3 * i), (.18, .28, .15 + .3 * i)], .012, STEEL, 6)
    k.box((.52, -.45, .16), (.42, .26, .30), Mat("plastic", "#26292c", .5, wear=.3, dirt=.5), .02), k.box((.52, -.45, .32), (.44, .28, .035), Mat("plastic", "#d8a81e", .5, wear=.3, dirt=.4), .012)
    with k.at(.50, .0, .0):
        k.lathe(fillet([(0, 0), (.14, 0), (.15, .32), (0, .32)], .01), Mat("plastic", "#e8e6df", .4, wear=0, dirt=.4), 18)
    hose(k, [(.02, .0, .02), (.10, -.30, .30), (.30, -.42, .36), (.46, -.45, .35)], .014, BLACK, 7)


@kind("vent_blower", 3, {"street_work": 4}, "roadwork", scale=(1, 1), budget=6500, coarse=560)
def vent_blower(k):
    """fresh air for whoever is down there: a drum with a fan and a yellow duct like a worm that goes into the hole"""
    n = k.n
    m = k.each([YELLOW, ORANGE, Mat("paint", "#2f62a0", .45, wear=.5, dirt=.6)])
    duct = Mat("film", k.each(["#e0a818", "#e0a818", "#d86a1c"]), .45, wear=0, dirt=.45)
    P = k.each([[(.25, 0, .24), (.55, 0, .26), (.95, .12, .22), (1.45, .10, .20), (1.85, -.10, .24), (2.15, -.12, .10), (2.22, -.12, -.02)],
                [(.25, 0, .24), (.60, .0, .22), (.95, -.35, .20), (.85, -.85, .20), (.35, -1.05, .20), (-.15, -.95, .20)],
                [(.25, 0, .24), (.50, 0, .30), (.72, .06, .52), (.98, .10, .60), (1.22, .10, .38), (1.32, .10, .02)]])
    S = spline(P, 8)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
    N = int(L[-1] / (.045 if not k.lod else .16))
    t = np.linspace(0, L[-1], N)
    Q = np.column_stack([np.interp(t, L, S[:, i]) for i in range(3)])
    Q[:, 2] = np.maximum(Q[:, 2], .185) if n == 1 else Q[:, 2]
    k.tube(Q, .185 * (1 + (.045 * np.where(np.arange(N) % 2, 1, -1) if not k.lod else 0) * 1) * np.linspace(1, .98, N), duct, 18, caps=False, simplify=False, sharp=80)
    with k.at(0, 0, .26, ry=90):
        k.lathe([(.18, -.22), (.215, -.24), (.225, -.22), (.225, .22), (.215, .24), (.18, .22), (.18, -.22)], m, 26)
        k.lathe([(0, .0), (.18, .0)], Mat("soil", "#0a0a0a", dirt=0, wear=0), 20)
        for r in (.05, .09, .13, .17):
            k.tube(circle(r, 20, -.225), .0025, STEEL, 4, closed=True)
        for a in range(4):
            k.tube([(.19 * math.cos(a * math.pi / 4), .19 * math.sin(a * math.pi / 4), -.226), (-.19 * math.cos(a * math.pi / 4), -.19 * math.sin(a * math.pi / 4), -.226)], .0035, STEEL, 4)
    for x in (-.15, .15):
        k.tube(fillet([(x, -.20, .012), (x, -.17, .10), (x, .17, .10), (x, .20, .012)], .02), .012, DARK, 7)
    k.box((0, 0, .53), (.16, .12, .10), DARK, .01), k.tube(fillet([(-.12, 0, .48), (-.12, 0, .62), (.12, 0, .62), (.12, 0, .48)], .03), .010, DARK, 7)
    hose(k, [(0, .06, .52), (0, .22, .4), (-.10, .34, .03), (-.4, .42, .010), (-.8, .30, .010)], .007, ORANGE, 6)
    if n != 1:
        e = Q[-1]
        k.lathe([(.36, .0), (.46, .0), (.46, .03), (.36, .03)], IRON, 26, c=(e[0], e[1], 0)), k.lathe([(0, .004), (.36, .004)], Mat("soil", "#050505", dirt=0, wear=0), 26, c=(e[0], e[1], 0))
        with k.at(e[0] + .15, e[1] + .85, 0):
            k.lathe(fillet([(0, 0), (.375, 0), (.375, .035), (0, .036)], .006), IRON, 26)


# ------------------------------------------------------------------ waiting to be put up
@kind("pole_stored", 4, {"street_work": 4}, "roadwork", scale=(1, 1), budget=5500, coarse=560)
def pole_stored(k):
    """posts that lie on blocks and wait: a lamp post with its arm, a post for signals with its heads in bags, a wooden pole with a tag, short bollards on a pallet"""
    n = k.n
    if n < 3:
        for x in (-1.9, 1.7):
            k.box((x, 0, .05), (.09, .9, .10), wd(k), .003, grain=1)
            for s in (-1, 1):
                k.box((x, s * .24, .13), (.09, .07, .06), wd(k), .003)
    if n == 0:
        m = Mat("paint", "#b9bcb8", .45, .3, wear=.15, dirt=.35)
        with k.at(0, 0, .20, ry=90):
            k.lathe([(0, -3.0), (.105, -3.0), (.075, 3.0), (0, 3.0)], m, 18), k.lathe(fillet([(.0, -3.03), (.19, -3.03), (.19, -3.0), (.0, -3.0)], .004), m, 4, a0=45, a1=405)
            k.lathe([(.108, -2.6), (.112, -2.6), (.112, -2.3), (.108, -2.3)], Mat("cardboard", "#b08a5a", .85, wear=0, dirt=.3), 18)
        hose(k, [(-2.2, -.34, .13), (-1.0, -.35, .13), (.2, -.30, .14), (.75, -.36, .30)], .034, m, 10)      # its arm
        k.box((1.05, -.37, .30), (.62, .24, .10), m.but(tint=lin("#8f9290")), .04, (3, 2, 1)), k.box((1.10, -.37, .245), (.42, .18, .012), Mat("ceramic", "#e4e4dc", .2, wear=0, dirt=.1), .003)
        for x in (-1.2, .6):
            k.tube([(x, -.40, .10), (x, -.30, .19), (x, 0, .30), (x, .12, .20), (x, .10, .08)], .010, Mat("canvas", "#d8641c", .8, wear=0, dirt=.3), 4, flat=.2, up=(1, 0, 0))
        k.box((-.2, -.105, .22), (.16, .003, .11), Mat("paper", "#ece9df", .8, wear=0, dirt=.2), 0), brush(k, "POLE 17", .035, "#1b1b1b", -.2, -.1075, .22, .13)
    elif n == 1:
        m = Mat("paint", "#3f6a4a", .4, wear=.25, dirt=.35)
        with k.at(0, 0, .20, ry=90):
            k.lathe([(0, -2.2), (.085, -2.2), (.065, 2.2), (0, 2.2)], m, 16), k.lathe(fillet([(0, -2.24), (.17, -2.24), (.17, -2.18), (.09, -2.10), (0, -2.10)], .01), m, 20)
        sack = Mat("film", "#1b1c1e", .4, wear=0, dirt=.35)
        for i, x in enumerate((-.5, .55)):
            with k.at(x, -.42, .17, rz=k.u(-6, 6), rx=0):
                with k.warp(lump(.022, .16, 3 + i)):
                    k.pillow((0, 0, 0), (1.08, .36, .32), sack, .07, (9, 4, 3), .02)
                k.tube(np.column_stack([np.full(13, -.2), .19 * np.cos(np.linspace(0, TAU, 13)), .17 * np.sin(np.linspace(0, TAU, 13))]), .008, Mat("plastic", "#d8b02a", .5), 4, closed=True, flat=.4)
        k.box((1.45, -.42, .02), (.40, .42, .03), wd(k), .004)
        k.box((1.45, -.42, .28), (.36, .34, .48), Mat("steel", "#a9acab", .4, wear=.1, dirt=.35), .008), k.box((1.45, -.594, .28), (.30, .006, .42), Mat("steel", "#b5b8b7", .35, wear=.1, dirt=.3), .003)
    elif n == 2:
        m = Mat("wood_grey", "#6e5a44", .9, wear=.15, dirt=.5, var=.1)
        with k.at(0, 0, .245, ry=90):
            with k.warp(lump(.008, .5, 3)):
                k.lathe([(0, -3.4), (.150, -3.4), (.150, -3.39), (.115, 3.4), (0, 3.4)], m, 18)
            k.lathe([(0, -3.405), (.148, -3.405)][::-1], Mat("wood", "#a8875c", .8, wear=0, dirt=.3), 18)
        k.box((-1.0, -.139, .26), (.07, .003, .10), Mat("steel", "#b9bcbd", .4), .001), words(k, "45-3", "ArchivoBlack", .026, "#1b1b1b", -1.0, -.1412, .262, .06, True)
        for s in (0, .10):
            k.box((-.3, -.34 - s, .17), (2.4, .09, .11), wd(k, Mat("wood_grey", "#7d6a50", .9, wear=.2, dirt=.5)), .005, (4, 1, 1), grain=0)
    else:
        plat(k)
        m = Mat("paint", "#26352c", .35, wear=.1, dirt=.3)
        prof = [(0, 0), (.10, 0), (.10, .04), (.072, .07), (.060, .12), (.056, .70), (.066, .73), (.066, .76), (.05, .79), (.05, .82), (.062, .86), (.055, .92), (.02, .95), (0, .955)]
        for i in range(3):
            for j in range(4):
                if i == 2 and j > 1:
                    continue
                with k.at(-.48 + i * .28, -.36 + j * .24, .135, rz=k.u(0, 60)):
                    k.lathe(fillet(prof, .004), m, 14)
        k.box((.36, 0, .30), (.36, .60, .34), Mat("cardboard", "#a98556", .8, wear=0, dirt=.3), .006)


@kind("boxed_tree", 5, {"street_work": 4, "construction": 1, "sidewalk_home": .4}, "garden", scale=(.92, 1.1), budget=8000, coarse=950, grown=True)
def boxed_tree(k):
    """a young street tree in the box it grew in, tied to a pole of bamboo: round crown, narrow, olive, two in one box, one still wrapped"""
    n = k.n
    B, H, R = k.each([(.58, 2.7, .52), (.50, 3.0, .34), (.66, 2.3, .55), (.58, 2.5, .42), (.50, 2.6, .20)])
    m = Mat("wood", "#a08058", .9, wear=.15, dirt=.6, var=.14)
    h = B * .82
    for r in range(4):
        with k.at(rz=90 * r):
            for i in range(4):
                k.box((0, -B / 2 * (.90 + .10 * (i + .5) / 4) - .008, .05 + (i + .5) * h / 4), (B * (.92 + .08 * i / 3) + .016 * (r % 2), .016, h / 4 - .008), wd(k, m), .002, (4, 1, 1), grain=0)
            for s in (-1, 1):
                k.box((s * B * .42, -B / 2 * .97 - .020, .05 + h / 2), (.05, .014, h), wd(k, m), .002, (1, 1, 3), grain=2)
    for z in (.05 + h * .22, .05 + h * .80):
        q = B * (.90 + .10 * (z - .05) / h) + .062
        k.tube([(-q / 2, -q / 2, z), (q / 2, -q / 2, z), (q / 2, q / 2, z), (-q / 2, q / 2, z)], .010, GALV, 4, closed=True, flat=.1, up=(0, 0, 1))
    for y in (-.18, .18):
        k.box((0, y, .025), (B, .07, .05), wd(k, m), .003, grain=0)
    sd = k.seed % 97
    k.grid(lambda u, v: ((u - .5) * B * .95, (v - .5) * B * .95, .05 + h - .05 + .03 * vnoise(np.column_stack([u * B, v * B, 0 * u]), .08, sd, 2)), 9, 9, Mat("soil", "#4a3626", .98, wear=0, dirt=0, cut=False))
    bark, cane = Mat("wood_grey", k.each(["#6e6456", "#7a6e60", "#8f8a7e", "#5f4a3a", "#7a6e60"]), .92, wear=0, dirt=.2), Mat("wood_finish", "#b8a05a", .6, wear=0, dirt=.3)
    lab, tone = k.each([(("twig_broad_0", "twig_broad_1"), "#9dba6e"), (("serrate_0", "serrate_1"), "#8fae6a"), (("twig_olive_0", "twig_olive_1"), "#c0c8ac"), (("twig_box_0", "twig_box_1", "twig_box_2"), "#93ab70"), (("serrate_0", "serrate_1"), "#a08a4a")])
    for x in ((0,) if n != 3 else (-.10, .12)):
        zc = H - R * (1.0 if n != 1 else 2.0)
        b = np.array([k.u(-.03, .03), k.u(-.03, .03)])
        k.tube([(x, 0, h), (x + b[0], b[1], (h + zc) / 2), (x * 1.6, 0, zc), (x * 1.8 + b[0], 0, zc + R * .8)], [.020, .017, .013, .004], bark, 8)
        for i in range(6 if n != 4 else 0):
            a = i * 2.4
            k.tube([(x * 1.6, 0, zc - R * .3 + .10 * i), (x * 1.6 + R * .35 * math.cos(a), R * .35 * math.sin(a), zc + .11 * i), (x * 1.6 + R * .7 * math.cos(a), R * .7 * math.sin(a), zc + .06 + .14 * i)], [.008, .006, .003], bark, 5, detail=True)
        k.tube([(x + .06, .03, h - .02), (x + .05, .02, zc + R * .3)], .011, cane, 7)
        for z in (zc - .15, (h + zc) / 2, zc - .75):
            k.tube([(x - .03 + b[0], -.03, z), (x + .07, -.01, z + .01), (x + .07, .05, z), (x - .02, .035, z - .01)], .005, Mat("plastic", "#3a7a4a", .5, wear=0), 4, closed=True, flat=.4, detail=True)
        if n == 4:      # its crown is still rolled up in net
            with k.warp(lump(.03, .2, 5)):
                k.lathe(fillet([(0, zc - .35), (.10, zc - .30), (.17, zc), (.15, zc + .5), (.05, zc + .78), (0, zc + .80)], .03), Mat("canvas", "#a8996e", .85, wear=0, dirt=.3), 16)
            for z in (zc - .15, zc + .15, zc + .45):
                k.tube(circle(.17 - .03 * (z > zc + .3), 14, z), .006, Mat("straw", "#d9d4c4", .9), 4, closed=True)
            bush(k, (0, 0, zc + .75), .16, lab, 26, .16, (1, 1, 1.2), tone, -.4, .3, .2, .8, None)
        else:
            bush(k, (x * 1.9, 0, zc + (.05 if n != 1 else R)), R * (1 if n != 3 else .8), lab, k.each([330, 330, 420, 230, 0]), k.each([.155, .125, .13, .10, .1]), (1, 1, 1.05 if n != 1 else 2.2), tone, -.85, .30, .3, .4, None, .55)
    k.box((B * .2, -B / 2 - .035, .05 + h * .62), (.10, .002, .15), Mat("plastic", "#e6d23a", .5, wear=0, dirt=.1), 0), words(k, k.each(["LOPHO", "GINKGO", "OLEA", "MAYTEN", "PRUNUS"]), "Oswald", .026, "#1b1b1b", B * .2, -B / 2 - .0372, .05 + h * .64, .085, True)


@kind("bulk_bag", 6, SITE | {"construction": 5, "driveway": .5, "kerb_bulk": .3}, "building material", scale=(.96, 1.04), budget=6500, coarse=620)
def bulk_bag(k):
    """a sack that takes a ton: sand, gravel, bark, split logs, rubble, one empty and sunk in"""
    n = k.n
    W, H = .90, k.each([.80, .72, .82, .80, .62, .40])
    m = Mat("canvas", k.each(["#d3cfc2", "#cbc7ba", "#d6d2c6", "#c6c1b2", "#bcc3c6", "#d0ccbf"]), .8, wear=0, dirt=.9, dust=.55)
    fill = k.each(["#c2a878", "#8f8a80", "#5a3c26", "#b48a54", "#8a7a70", None])
    sd = k.seed % 97
    sq = lambda a, p=5.0: (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (-1 / p)  # noqa: E731

    def skin(a, z):      # radius at an angle and a height
        q = np.clip(z / H, 0, 1)
        belly = 1 + (.085 if n < 5 else .05) * np.sin(np.clip(q, 0, 1) * np.pi) ** .8 - .05 * (1 - q) ** 6
        fold = .010 * np.sin(a * 17 + 3 * q + sd) * np.abs(np.sin(2 * a)) ** 2 * (1 - q * .4) + (.03 * np.sin(q * 22 + a * 3) * q if n == 5 else 0)
        return W / 2 * sq(a) * belly + fold + .012 * (vnoise(np.column_stack([np.cos(a), np.sin(a), q * 2]), .5, sd, 2) - .5)
    k.grid(lambda u, v: (skin(u * TAU, v * H) * np.cos(u * TAU), skin(u * TAU, v * H) * np.sin(u * TAU), v * H + .02 * np.sin(u * TAU * 2 + sd) * v), 56, 14, m, thick=.004, closed_u=True, sharp=70)
    k.grid(lambda u, v: (skin(u * TAU, 0 * u) * v * np.cos(u * TAU), skin(u * TAU, 0 * u) * v * np.sin(u * TAU), .003 + 0 * v), 20, 1, m, closed_u=True)
    for a in (45, 135, 225, 315):      # the loops
        t = math.radians(a)
        for d in (-.10, .10):
            e = np.array([math.cos(t + d), math.sin(t + d)]) * skin(np.array([t + d]), np.array([H]))[0]
            k.tube([(*(e * 1.012), H * .45), (*(e * 1.012), H * .98)], .022, m.but(tint=lin("#3a5f8a" if n % 2 else "#d8d5c8")), 4, flat=.12, up=(*(e / np.linalg.norm(e)), 0), simplify=False)
        r = skin(np.array([t]), np.array([H]))[0] * 1.0
        p, w = np.array([math.cos(t) * r, math.sin(t) * r]), np.array([-math.sin(t), math.cos(t)]) * .07
        lie = n in (3, 5) or a in (135,)
        o = np.array([math.cos(t), math.sin(t)])
        top = [(*(p - w), H * .96), (*(p - w * .9 + o * (.10 if lie else .0)), H + (.03 if lie else .16)), (*(p + o * (.17 if lie else -.02)), H - .06 if lie else H + .23), (*(p + w * .9 + o * (.10 if lie else .0)), H + (.03 if lie else .16)), (*(p + w), H * .96)]
        k.tube(spline(top, 5), .022, m.but(tint=lin("#3a5f8a" if n % 2 else "#d8d5c8")), 4, flat=.12, up=(*o, .01), simplify=False)
    f = lambda x, y: H * .80 + .17 * np.exp(-((x - .04) ** 2 + (y + .02) ** 2) / .07) + .02 * vnoise(np.column_stack([x, y, 0 * x]), .07, sd, 2)  # noqa: E731
    if fill:
        s = Mat("soil" if n in (0, 2) else "concrete", fill, .97, wear=0, dirt=.1, var=.12, cut=False)
        k.grid(lambda u, v: (lambda x, y: (x, y, f(x, y)))((u - .5) * W * .97 * (1 - .06 * (np.abs(v - .5) > .45)), (v - .5) * W * .97 * (1 - .06 * (np.abs(u - .5) > .45))), 14, 14, s)
        g = np.random.default_rng((k.seed, 1))
        N = k.each([0, 130, 210, 26, 46, 0]) if not k.lod else k.each([0, 40, 36, 14, 18, 0])
        for i in range(N):
            x, y = g.uniform(-1, 1, 2) * (.41 if n in (1, 2) else .33)
            z = f(np.array([x]), np.array([y]))[0]
            with k.at(x, y, z + .004, *g.uniform(0, 360, 3)) if n != 3 else k.at(x, y, z + .03 + .06 * (i % 3), g.uniform(-14, 14), g.uniform(60, 120), g.uniform(0, 360)):
                if n == 1:
                    k.box((0, 0, 0), g.uniform(.016, .042, 3), s.but(tint=s.tint * g.uniform(.7, 1.35)), .003, taper=g.uniform(.6, .95), detail=True)
                elif n == 2:
                    k.box((0, 0, 0), (g.uniform(.03, .09), g.uniform(.012, .03), .007), s.but(tint=s.tint * g.uniform(.6, 1.6)), 0, detail=True)
                elif n == 3:
                    w = g.uniform(.05, .08)
                    k.prism([(0, 0), (w * 1.5, -w * .4), (w * 1.7, w * .3), (w * 1.1, w)], -.17, .17, Mat("wood", "#c29a64", .85, wear=0, dirt=.15, var=.15).but(tint=lin("#c29a64") * g.uniform(.75, 1.15)), .002, grain=2)
                else:
                    b = g.uniform(.05, .13)
                    q = [CEMENT, Mat("terracotta", "#9a4a34", .9, wear=.2, dirt=.4), Mat("wood_grey", "#9a8a72", .9), Mat("chipboard", "#d8d4c8", .9, wear=0)][i % 4]
                    k.box((0, 0, 0), (b, b * g.uniform(.5, .9), b * g.uniform(.25, .6)), q, .004, taper=g.uniform(.7, 1))
    if n in (0, 3, 5):
        printed(k, k.each(["SHARP SAND", "", "", "FIREWOOD", "", "RETURN BAG"]), "ArchivoBlack", .085, "#3a5f8a", 0, -W * .62, H * .50, .56)


@kind("mortar_tub", 4, {"construction": 5, "street_work": 2, "driveway": .3}, "site", scale=(1, 1), budget=6500, coarse=560)
def mortar_tub(k):
    """where it is mixed by hand: a black tub with a hoe in it, a drill with its paddle in a pail, a wheel tub with a trowel and a hawk, rinsed tools on a board"""
    n = k.n
    wet = Mat("concrete", "#8f8b82", .55, wear=0, dirt=.05)
    tub = Mat("plastic", "#1d1e20", .5, wear=0, dirt=.75, dust=.6)

    def pail(x, y, c="#e07a1c", full=False, h=.36):
        with k.at(x, y, 0):
            k.lathe(fillet([(0, 0), (.132, 0), (.150, h - .01), (.156, h - .01), (.156, h), (.143, h), (.126, .012), (0, .012)], .003), Mat("plastic", c, .45, wear=0, dirt=.7, dust=.6), 22)
            k.tube([(.158 * math.cos(t), -.158 * math.sin(t) * .55, h - .04 - .13 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], .003, STEEL, 5)
            if full:
                k.grid(lambda u, v: (.138 * v * np.cos(u * TAU), .138 * v * np.sin(u * TAU), h * .74 + .012 * vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u]), .3, 4, 2)), 18, 4, wet, closed_u=True)
    if n in (0, 2):
        q = lambda s, z, W=.92, D=.60: np.column_stack([rrect(W * s, D * s, .09, 4), np.full(20, z)])  # noqa: E731
        k.loft([q(.84, 0), q(.86, .004), q(1, .26), q(1.05, .26), q(1.05, .275), q(.985, .275), q(.85, .015)], tub, (True, True), sharp=45)
        k.grid(lambda u, v: ((u - .5) * .82, (v - .5) * .50, .13 + .05 * np.sin(u * 4 + 1) * np.cos(v * 3) + .03 * vnoise(np.column_stack([u, v, 0 * u]), .2, 5, 2)), 14, 10, wet)
        g = np.random.default_rng((k.seed, 1))
        for i in range(24):      # what has dried on the rim
            x, y = (g.choice([-1, 1]) * .463, g.uniform(-.28, .28)) if i % 2 else (g.uniform(-.44, .44), g.choice([-1, 1]) * .303)
            with k.at(x, y, .272):
                k.lathe([(g.uniform(.012, .026), 0), (.010, .006), (0, .007)], CEMENT, 6)
        if n == 0:
            with k.at(.20, .0, .15, ry=-52, rz=16):
                k.tube([(0, 0, 0), (0, 0, 1.45)], .015, Mat("wood", "#b58a55", .7, wear=.3, dirt=.6), 8), k.prism([(-.09, -.02), (.09, -.02), (.09, .16), (-.09, .16)], -.002, .002, Mat("steel", "#77797a", .5, wear=.2, dirt=.8), 0, [circle(.022, 10, 0, -.04, .07)[::-1, :2], circle(.022, 10, 0, .04, .07)[::-1, :2]]) if not k.lod else k.box((0, 0, 0), (.18, .18, .006), STEEL, 0)
            pail(-.72, .05, "#e8e6df"), pail(-.68, -.36, "#3a6a92", True)
        else:
            with k.at(.12, -.16, .285, rz=20):
                k.prism([(0, -.055), (.24, 0), (0, .055)], -.0015, .0015, Mat("steel", "#a9acad", .3, wear=.1, dirt=.4), 0), k.tube([(0, 0, 0), (-.03, 0, .035), (-.06, 0, .035)], .005, STEEL, 5), k.tube([(-.06, 0, .035), (-.18, 0, .035)], .014, Mat("wood", "#a8743c", .6, wear=.3, dirt=.4), 8)
            with k.at(-.76, -.10, .0, rx=0):
                k.box((0, 0, .16), (.33, .33, .012), Mat("steel", "#a9acad", .35, wear=.2, dirt=.6), .002), k.tube([(0, 0, .16), (0, 0, .05)], .018, Mat("wood", "#a8743c", .6), 8), k.box((0, 0, .025), (.40, .22, .05), wd(k), .003), k.lathe([(.11, .166), (.09, .20), (.03, .215), (0, .215)], wet, 14)
    elif n == 1:
        pail(0, 0, "#e07a1c", True, .38), pail(.40, .12, "#e8e6df"), pail(-.36, .20, "#e8e6df", True)
        with k.at(.0, .0, .30, ry=9, rx=-6):
            k.tube([(0, 0, -.05), (0, 0, .52)], .007, STEEL, 7)
            for a in range(3):
                t = np.linspace(0, 1, 7)
                k.tube(np.column_stack([.05 * np.sin(t * math.pi) * np.cos(a * TAU / 3 + t * 2), .05 * np.sin(t * math.pi) * np.sin(a * TAU / 3 + t * 2), -.10 + .14 * t]), .004, STEEL, 4)
            k.lathe(fillet([(0, .50), (.022, .50), (.03, .56), (.045, .60), (.045, .78), (0, .80)], .008), Mat("plastic", "#2f7a6a", .45, wear=.3, dirt=.6), 16)
            k.tube(fillet([(0, .04, .66), (0, .20, .66), (0, .20, .52), (0, .12, .50)], .03), .016, BLACK, 8), k.tube([(0, -.04, .70), (0, -.17, .72)], .015, BLACK, 8)
            hose(k, [(0, .16, .52), (.05, .30, .30), (.0, .45, -.28), (-.4, .55, -.29)], .006, BLACK, 5)
        for i in range(2):
            with k.at(.12, .58 + .02 * i, .075 + .13 * i, rz=4 * i):
                k.pillow((0, 0, 0), (.62, .40, .13), Mat("paper", "#cdbfa4", .85, wear=0, dirt=.4), .05, (8, 6, 2), .012, .010)
                words(k, "STONEFLOUR", "ArchivoBlack", .055, "#a3301f", 0, -.203, 0, .44)
    else:
        k.box((0, 0, .02), (1.2, .5, .019), Mat("plywood", "#a08864", .8, wear=.2, dirt=.8), .002), k.box((-.4, 0, .005), (.09, .5, .012), wd(k), .001), k.box((.4, 0, .005), (.09, .5, .012), wd(k), .001)
        z = .031
        for i in range(3):
            with k.at(-.42 + .22 * i, -.08 + .05 * (i % 2), z, rz=70 + 12 * i):
                w = [.05, .035, .065][i]
                k.prism([(0, -w), (.20, 0), (0, w)] if i < 2 else [(0, -w), (.30, -w), (.30, w), (0, w)], 0, .002, Mat("steel", "#a9acad", .3, wear=.1, dirt=.5), 0), k.tube([(.02, 0, .002), (-.01, 0, .035), (-.05, 0, .03)], .005, STEEL, 5), k.tube([(-.05, 0, .03), (-.17, 0, .028)], .014, Mat("wood", "#a8743c", .6, wear=.3, dirt=.5), 8)
        k.box((.32, .05, z + .03), (.36, .055, .024), Mat("plastic", "#d8b02a", .5, wear=.3, dirt=.5), .003), k.box((.32, .05, z + .048), (.05, .03, .012), Mat("ceramic", "#b8d85a", .1, wear=0), .003, detail=True)
        with k.at(.30, -.14, z, rz=15):
            k.pillow((0, 0, .022), (.13, .09, .044), Mat("foam", "#c9843a", .95, wear=0, dirt=.5), .015, (4, 3, 2))
        pail(.86, .05, "#3a6a92"), hose(k, [(.86, .05, .28), (.98, -.10, .40), (1.10, -.30, .06), (.80, -.55, .014), (.2, -.50, .014), (-.4, -.62, .014)], .011, Mat("rubber", "#2f7a4a", .5, wear=0, dirt=.4), 7)


# ------------------------------------------------------------------ tanks and weights
@kind("fuel_cube", 3, {"construction": 3, "street_work": 1, "loading_dock": 1}, "yard goods", scale=(1, 1), budget=5000, coarse=520)
def fuel_cube(k):
    """a tank for diesel with its pump, a yellow bund with drums in it, a white tank for water on a frame"""
    n = k.n
    if n == 0:
        m = Mat("paint", "#d9d6cb", .4, wear=.35, dirt=.6, fade=.2)
        k.box((0, 0, .56), (1.15, 1.0, .88), m, .03, (4, 4, 4)), k.box((0, 0, 1.02), (1.17, 1.02, .04), m, .012)
        for s in (-1, 1):
            k.box((s * .36, 0, .06), (.20, 1.0, .12), DARK, .004), k.tube(fillet([(s * .5, -.2, 1.02), (s * .5, -.2, 1.12), (s * .5, .2, 1.12), (s * .5, .2, 1.02)], .03), .014, m, 7)
        for z in (.30, .82):
            k.box((0, 0, z), (1.17, 1.02, .05), m, .008)
        k.box((-.28, -.54, .74), (.30, .16, .36), Mat("paint", "#c23a2a", .4, wear=.3, dirt=.5), .02), k.box((-.28, -.623, .80), (.18, .004, .10), Mat("ceramic", "#10161a", .1), .001)
        hose(k, [(-.12, -.56, .66), (.0, -.66, .40), (.20, -.62, .34), (.36, -.58, .60), (.30, -.57, .78)], .015, BLACK, 7)
        k.box((.30, -.56, .80), (.05, .06, .16), Mat("plastic", "#1f7a4a", .4), .012)
        words(k, "DIESEL", "ArchivoBlack", .13, "#b8281c", .16, -.5012, .52, .56), k.box((.32, -.5015, .32), (.20, .002, .20), Mat("paint", "#f0ede4", .5, wear=.1), 0)
        with k.at(.32, -.5030, .32, ry=45):
            k.box((0, 0, 0), (.13, .0012, .13), Mat("paint", "#c23a2a", .5), 0)
    elif n == 1:
        b = Mat("plastic", "#dba61e", .5, wear=.1, dirt=.65)
        q = lambda s, z: np.column_stack([rrect(1.32 * s, 1.32 * s, .05, 3), np.full(16, z)])  # noqa: E731
        k.loft([q(1, 0), q(1, .28), q(.93, .28), q(.93, .20)], b, (True, True), sharp=40)
        for i, (x, y) in enumerate(((-.30, -.30), (.30, -.30), (-.30, .30))):
            m = Mat("paint", ["#2f5a86", "#8a2f26", "#2f5a86"][i], .45, wear=.5, dirt=.6, fade=.2)
            with k.at(x, y, .205, rz=k.u(0, 360)):
                k.lathe(fillet([(0, .02), (.275, .02), (.285, 0), (.290, .02), (.285, .30), (.294, .31), (.294, .32), (.285, .33), (.285, .58), (.294, .59), (.294, .60), (.285, .61), (.285, .86), (.292, .88), (.280, .88), (.276, .86), (0, .86)], .004), m, 26)
                k.lathe([(0, 0), (.03, 0), (.03, .016), (0, .018)], STEEL, 10, c=(.18, 0, .86))
        with k.at(.32, .32, .205):
            k.lathe(fillet([(0, 0), (.13, 0), (.14, .33), (.145, .33), (.145, .35), (0, .352)], .004), Mat("plastic", "#e8e6df", .4, wear=0, dirt=.4), 20), words(k, "SPILL KIT", "ArchivoBlack", .035, "#c23a2a", 0, -.141, .20, .18)
        with k.at(-.30, -.30, 1.07):
            k.tube([(0, 0, 0), (0, 0, .20)], .018, STEEL, 8), k.tube(fillet([(0, 0, .18), (.0, -.12, .20), (0, -.16, .10)], .03), .012, STEEL, 7), k.tube([(0, 0, .16), (.24, .03, .26)], .009, STEEL, 6)
    else:
        w = Mat("plastic", "#e3e3da", .5, wear=0, dirt=.6)
        with k.at(0, 0, .36):
            k.lathe(fillet([(0, 0), (.56, 0), (.56, .30), (.575, .32), (.575, .36), (.56, .38), (.56, .68), (.575, .70), (.575, .74), (.56, .76), (.56, .98), (.40, 1.12), (.20, 1.16), (.20, 1.20), (0, 1.20)], .02), w, 34)
        for x in (-.45, .45):
            k.box((x, 0, .30), (.09, 1.1, .10), GALV, .004)
            for y in (-.45, .45):
                k.box((x, y, .125), (.09, .09, .25), GALV, .004)
        k.tube([(0, -.55, .42), (0, -.66, .42), (0, -.68, .34)], .024, STEEL, 9), k.box((0, -.64, .47), (.10, .02, .02), Mat("paint", "#2f5a86", .4), .003)
        hose(k, [(0, -.68, .33), (.02, -.70, .12), (.2, -.80, .016), (.7, -.70, .014), (1.0, -.95, .014)], .013, Mat("rubber", "#2f7a4a", .5, wear=0, dirt=.4), 7)
        printed(k, "NON-POTABLE", "ArchivoBlack", .07, "#2f5a86", 0, -.64, .90, .46, off=.007)


@kind("crane_weights", 3, {"construction": 2}, "site", scale=(1, 1), budget=2600, coarse=360)
def crane_weights(k):
    """weights of concrete: slabs for a tower crane with their eyes, blocks like toy bricks with knobs, one block with a post for a fence and a chain"""
    n = k.n
    c = Mat("concrete", k.each(["#b3afa4", "#a3a097", "#aaa69b"]), .92, wear=.4, dirt=.6)
    if n == 0:
        for i in range(3):
            with k.at(k.u(-.03, .03), k.u(-.02, .02), .10 + i * .315, rz=k.u(-1, 1)):
                k.box((0, 0, .15), (2.4, 1.1, .30), c.but(tint=c.tint * k.u(.88, 1.08)), .012, (5, 3, 1))
                for x in (-.8, .8):
                    k.tube(fillet([(x - .07, 0, .28), (x - .07, 0, .37), (x + .07, 0, .37), (x + .07, 0, .28)], .04), .011, RUSTY, 6) if i == 2 else None
                words(k, ["2.9 t", "2.9 t", "2.9 t"][i], "ArchivoBlack", .12, "#c23a2a", -.75, -.5512, .14, .30)
        dunnage(k, (-.8, .8), 1.1, .10)
    else:
        def block(x, y, z, L=1.5):
            with k.at(x + k.u(-.015, .015), y + k.u(-.015, .015), z):
                k.box((0, 0, .30), (L, .75, .60), c.but(tint=c.tint * k.u(.85, 1.1)), .018, (4, 2, 2))
                for i in range(2 if L > 1 else 1):
                    k.lathe(fillet([(.17, .60), (.13, .70), (0, .70)], .012), c, 4, c=((i - .5) * .75 if L > 1 else 0, 0, 0), a0=45, a1=405)
                k.tube(fillet([(-.05, 0, .69), (-.05, 0, .76), (.05, 0, .76), (.05, 0, .69)], .03), .010, RUSTY, 6)
        if n == 1:
            block(-.76, 0, 0), block(.76, 0, 0), block(-.02, 0, .60), block(1.15, 0, .60, .74) if k.lod else block(1.15, 0, .60, .74)
        else:
            block(0, 0, 0), k.tube([(.45, 0, .6), (.45, 0, 2.3)], .030, GALV, 10)
            P = np.array([(-.40 + .85 * t, -.05 * math.sin(t * 3), 1.4 - .62 * t * (1.6 - t * .6) + (.1 if t == 0 else 0)) for t in np.linspace(0, 1, 5)])
            hose(k, [(.45, -.03, 1.6), (.40, -.10, 1.0), (.25, -.40, .5), (.0, -.42, .10), (-.35, -.62, .016)], .012, STEEL, 5)
            k.box((-.35, -.376, .32), (.40, .003, .16), Mat("paint", "#dba61e", .5, wear=.7, dirt=.4), 0)


@kind("rebar_cage", 3, {"construction": 4}, "building material", scale=(1, 1), budget=8000, coarse=620)
def rebar_cage(k):
    """steel tied before it goes into the form: a square cage for a column, a round one for a pile, mats of wire leaned together"""
    n = k.n
    m = Mat("rust", "#7a5238", .85, .35, wear=.1, dirt=.3)
    if n < 2:
        L, z = (3.6, .10) if n == 0 else (3.8, .10)
        dunnage(k, (-L * .3, L * .3), .8, .10)
        if n == 0:
            b = .23
            for i in range(3):
                for a, c in ((i, 0), (i, 2), (0, 1), (2, 1)):
                    if (a, c) in ((0, 1), (2, 1)) and i:
                        continue
                    y, w = (a - 1) * b, (c - 1) * b
                    k.tube([(-L / 2 + k.u(-.05, .05), y, z + b + .02 + w), (L / 2 + k.u(-.05, .05), y, z + b + .02 + w)], .0125, m, 5)
            for x in np.linspace(-L / 2 + .12, L / 2 - .15, 22 if not k.lod else 9):
                e = b + .017
                k.tube([(x, -e, z + .02 + b - e), (x, e, z + .02 + b - e), (x, e, z + .02 + b + e), (x, -e, z + .02 + b + e)], .006, m, 4, closed=True, simplify=False)
        else:
            R = .30
            for i in range(12):
                a = i / 12 * TAU
                k.tube([(-L / 2, R * math.cos(a), z + R + .02 + R * math.sin(a)), (L / 2, R * math.cos(a), z + R + .02 + R * math.sin(a))], .0125, m, 5)
            t = np.linspace(0, 1, 26 * 14 if not k.lod else 9 * 9)
            q = t * TAU * (26 if not k.lod else 9)
            k.tube(np.column_stack([-L / 2 + .08 + t * (L - .16), (R + .017) * np.cos(q), z + R + .02 + (R + .017) * np.sin(q)]), .006, m, 3, simplify=False)
        for x in (-.9, 1.1):      # wheels of plastic that keep it off the form
            for s in (-1, 1):
                with k.at(x, s * (.26 if n == 0 else .32), z + (.25 if n == 0 else .32), ry=90):
                    k.tube(circle(.045, 12), .007, Mat("plastic", "#d8641c", .5, wear=0), 5, closed=True)
        k.box((-L * .36, -.34, z + .22), (.09, .002, .13), Mat("plastic", "#e6d23a", .5, wear=0), 0), words(k, ["C-14", "P-07"][n], "ArchivoBlack", .032, "#1b1b1b", -L * .36, -.3415, z + .23, .075, True)
    else:
        for i in range(3):
            with k.at(.08 * i, .10 * i, .01, rx=-(14 + 2 * i), rz=k.u(-2, 2)):
                W, H, p = 2.3, 1.75, .152
                for x in np.arange(-W / 2, W / 2 + .01, p if not k.lod else p * 2):
                    k.tube([(x, 0, 0), (x, 0, H)], .0036 if not k.lod else .006, m, 3, caps=False)
                for z in np.arange(.08, H, p if not k.lod else p * 2):
                    k.tube([(-W / 2 - .04, .005, z), (W / 2 + .04, .005, z)], .0036 if not k.lod else .006, m, 3, caps=False)
        for x in (-.8, .8):
            k.beam((x, .85, .02), (x, .36, 1.35), .09, .04, wd(k), (1, 0, 0), .003)
        k.box((0, .37, 1.33), (2.0, .04, .09), wd(k), .003, grain=0)


# ------------------------------------------------------------------ keeping the dirt out of the bay
def wattle(k, P, r=.10, seed=0):
    """a sausage of straw in a net of plastic"""
    S = spline(P, 6)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
    N = max(8, int(L[-1] / (.05 if not k.lod else .2)))
    t = np.linspace(0, L[-1], N)
    Q = np.column_stack([np.interp(t, L, S[:, i]) for i in range(3)])
    m = Mat("straw", "#b89a5c", .92, wear=0, dirt=.45, var=.16, scale=.7)
    R = r * (1 + .08 * (vnoise(np.column_stack([t, 0 * t, 0 * t]), .22, seed, 2) - .5))
    R[0], R[-1] = r * .55, r * .55
    with k.warp(lump(.010, .05, seed)):
        k.tube(Q, R, m, 14, simplify=False, sharp=80)
    if not k.lod:
        g = np.random.default_rng((k.seed, seed))
        T = np.gradient(Q, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        U = np.cross(T, [0, 0, 1.0])
        for s in (-1, 1):      # the net
            for j in range(4):
                a = s * t * 9 + j * TAU / 4
                k.tube(Q + (r + .004) * (U * np.cos(a)[:, None] + np.array([0, 0, 1.0]) * np.sin(a)[:, None]), .0016, Mat("plastic", "#3a6a4a", .6, wear=0), 3, caps=False, simplify=False)
        for i in range(90):      # straws that stick out
            j = int(g.integers(1, N - 1))
            a = g.uniform(-.3, math.pi + .3)
            d = U[j] * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
            e = d * .5 + T[j] * g.choice([-1, 1]) + g.normal(0, .3, 3)
            p = Q[j] + d * r * .95
            k.tube([p, p + e / np.linalg.norm(e) * g.uniform(.03, .08)], .0012, m.but(tint=m.tint * g.uniform(.8, 1.4)), 3, caps=False, detail=True)
    return Q


@kind("drain_wattle", 5, {"street_work": 2}, "roadwork", scale=(1, 1), budget=8000, coarse=560)
def drain_wattle(k):
    """what keeps the mud of a site out of the drain, the kerb is at +y: a roll of straw bent round it, bags of gravel in a bow, a black sock, straw along the gutter, a yellow boom"""
    n = k.n
    if n == 0:
        wattle(k, [(-.95, -.02, .09), (-.72, -.28, .09), (-.35, -.52, .09), (.25, -.54, .09), (.68, -.30, .09), (.93, -.02, .09)], .10, 3)
        for x, y in ((-.55, -.30), (.02, -.45), (.52, -.32)):
            k.box((x, y, .16), (.026, .026, .34), wd(k), .002, grain=2)
    elif n in (1, 2):
        c = Mat("canvas", "#bfb9a6", .9, wear=0, dirt=.95, dust=.6) if n == 1 else None
        if n == 1:
            for i in range(6):
                a = math.pi + math.pi * (i + .35) / 5.7
                with k.at(.72 * math.cos(a), -.05 + .60 * math.sin(a), .062, rz=math.degrees(a) + 90 + k.u(-9, 9)):
                    with k.warp(lump(.012, .12, i)):
                        k.pillow((0, 0, 0), (.34, .22, .125), c.but(tint=c.tint * k.u(.6, 1.0)), .045, (6, 4, 2), .02)
                    k.tube([(.155, 0, .01), (.18, .01, .008), (.215, .02, .0)], [.030, .016, .040], c, 8, flat=.5)
            with k.at(.12, -.55, .175, rz=12):
                k.pillow((0, 0, 0), (.42, .22, .115), c, .05, (6, 4, 2), .016)
        else:
            m = Mat("canvas", "#26282a", .85, wear=0, dirt=.75, dust=.6)
            P = spline([(-1.05, .0, .085), (-.75, -.30, .085), (-.2, -.46, .085), (.4, -.42, .085), (.85, -.18, .085), (1.02, .02, .085)], 8)
            with k.warp(lump(.02, .14, 5)):
                k.tube(P, .095, m, 14, simplify=False, flat=.86)
            for p in (P[0], P[-1]):
                k.lathe([(0, -.02), (.05, 0), (.03, .03), (0, .04)], m, 8, c=tuple(p))
    elif n == 3:
        wattle(k, [(-1.5, -.13, .105), (-.7, -.10, .105), (.2, -.14, .105), (1.45, -.11, .105)], .112, 8)
        for x in (-1.0, .1, 1.1):
            k.box((x, -.13, .20), (.028, .028, .36), wd(k), .002, grain=2)
    else:
        m = Mat("film", "#dba61e", .5, wear=0, dirt=.6)
        for i in range(2):
            P = spline([(-.9 + .1 * i, .0 - .20 * i, .07), (-.45, -.30 - .20 * i, .07), (.3, -.34 - .22 * i, .07), (.85, -.05 - .22 * i, .07)], 8)
            with k.warp(lump(.014, .1, 4 + i)):
                k.tube(P, .075, m, 12, simplify=False, flat=.9)
            for j in (6, 14, 20):
                if j < len(P):
                    d = P[j] - P[j - 1]
                    with k.at(*P[j], rz=math.degrees(math.atan2(d[1], d[0])), ry=90):
                        k.tube(circle(.078, 12), .007, DARK, 4, closed=True)


@kind("washout_pit", 3, {"construction": 3, "street_work": 1}, "site", scale=(1, 1), budget=6500, coarse=560)
def washout_pit(k):
    """where the concrete truck rinses its chute: bales of straw round a sheet of plastic, a steel bin, a pit of boards with grey water in it"""
    n = k.n
    grey = Mat("concrete", "#96938a", .5, wear=0, dirt=.1)
    if n == 0:
        m = Mat("straw", "#b89c62", .92, wear=0, dirt=.4, var=.18, scale=.7)
        for i, (x, y, r) in enumerate(((-.48, -.78, 0), (.50, -.78, 0), (-.48, .78, 0), (.50, .78, 0), (-1.0, 0, 90), (1.0, 0, 90))):
            with k.at(x + k.u(-.02, .02), y + k.u(-.02, .02), .19, rz=r + k.u(-4, 4)):
                with k.warp(lump(.024, .07, i)):
                    k.pillow((0, 0, 0), (.93, .44, .36), m.but(tint=m.tint * k.u(.85, 1.12)), .05, (12, 6, 5), .0)
                for z in (-.14, .14):
                    k.tube([(-.47, z, -.18), (-.47, z, .18), (.47, z, .18), (.47, z, -.18)], .003, Mat("plastic", "#c9742c", .6), 3, closed=True)
        w = Mat("film", "#23262a", .25, wear=0, dirt=.5)
        f = lambda u, v: np.maximum(np.abs(u - .5) * 2, np.abs(v - .5) * 2)  # noqa: E731
        k.grid(lambda u, v: ((u - .5) * 2.35, (v - .5) * 1.95, np.where(f(u, v) > .62, np.where(f(u, v) > .93, .33, .395), .03 + .36 * np.clip((f(u, v) - .42) / .2, 0, 1)) + .02 * vnoise(np.column_stack([u * 2.3, v * 1.9, 0 * u]), .15, 4, 2)), 26, 22, w, thick=.0015)
        k.grid(lambda u, v: (.62 * v ** .8 * np.cos(u * TAU), .42 * v ** .8 * np.sin(u * TAU), .17 + .06 * (1 - v) * vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u]), .5, 6, 3)), 22, 6, grey, closed_u=True)
    elif n == 1:
        m = Mat("paint", "#4a5a52", .55, wear=.8, dirt=.75)
        W, D, H = 1.8, 1.3, .62
        for s in (-1, 1):
            k.box((0, s * D / 2, .10 + H / 2), (W, .03, H), m, .003, (5, 1, 3)), k.box((s * W / 2, 0, .10 + H / 2), (.03, D, H), m, .003, (1, 4, 3))
            k.box((0, s * (D / 2 + .02), .10 + H - .03), (W + .08, .05, .05), m, .004), k.box((s * (W / 2 + .02), 0, .10 + H - .03), (.05, D + .08, .05), m, .004)
            k.box((s * .5, 0, .05), (.16, D, .10), DARK, .003)
        k.grid(lambda u, v: ((u - .5) * (W - .03), (v - .5) * (D - .03), .10 + H * .70 + .10 * np.exp(-((u - .7) ** 2 + (v - .5) ** 2) / .03) + .02 * vnoise(np.column_stack([u, v, 0 * u]), .12, 4, 2)), 20, 14, grey)
        words(k, "WASHOUT", "ArchivoBlack", .16, "#e6e2d6", -.1, -D / 2 - .0165, .42, .95)
        g = np.random.default_rng((k.seed, 1))
        for i in range(16):      # runs down its side
            x = g.uniform(-.8, .85)
            k.tube([(x, -D / 2 - .05, .10 + H), (x, -D / 2 - .020, .10 + H - .06), (x + g.uniform(-.01, .01), -D / 2 - .018, .10 + H - g.uniform(.12, .5))], .012, CEMENT, 4, flat=.4)
    else:
        for s in (-1, 1):
            k.box((0, s * .75, .14), (1.8, .038, .28), wd(k), .003, (6, 1, 1), grain=0), k.box((s * .9, 0, .14), (.038, 1.5, .28), wd(k), .003, (1, 5, 1), grain=1)
            for x in (-.6, .6):
                k.box((x, s * .79, .20), (.04, .036, .42), wd(k), .002, grain=2)
        w = Mat("film", "#dfe3e0", .3, wear=0, dirt=.5)
        k.grid(lambda u, v: ((u - .5) * 2.1, (v - .5) * 1.8, np.where(np.maximum(np.abs(u - .5) * 2.1 / .9, np.abs(v - .5) * 1.8 / .75) > 1.02, .285 - .5 * np.clip(np.maximum(np.abs(u - .5) * 2.1 - .92, np.abs(v - .5) * 1.8 - .77), 0, 1), np.where(np.maximum(np.abs(u - .5) * 2.1 / .9, np.abs(v - .5) * 1.8 / .75) > .9, .28, .02)) + .012 * vnoise(np.column_stack([u * 2, v * 1.8, 0 * u]), .1, 4, 2)), 30, 26, w, thick=.0012)
        k.grid(lambda u, v: ((u - .5) * 1.62, (v - .5) * 1.34, .15 + .004 * np.sin(u * 9)), 4, 4, Mat("ceramic", "#8d8f8a", .08, wear=0, dirt=.1))


# ------------------------------------------------------------------ on the road
FONT = dict(A="7C1211127C", B="7F49494936", C="3E41414122", D="7F4141221C", E="7F49494941", F="7F09090901", G="3E41415132", H="7F0808087F", I="00417F4100", J="2040413F01", K="7F08142241", L="7F40404040", M="7F020C027F",
            N="7F0408107F", O="3E4141413E", P="7F09090906", Q="3E4151215E", R="7F09192946", S="2649494932", T="01017F0101", U="3F4040403F", V="1F2040201F", W="3F4038403F", X="6314081463", Y="0304780403", Z="6159494D43")
FONT |= {str(i): v for i, v in enumerate(("3E5149453E", "00427F4000", "7249494946", "2141494D33", "1814127F10", "2745454539", "3C4A494931", "4121110907", "3649494936", "464949291E"))} | {" ": "0000000000", "-": "0808080808", "!": "00005F0000"}


@kind("message_board", 6, {"street_work": 3}, "roadwork", scale=(1, 1), lit=True, budget=8300, coarse=900)
def message_board(k):
    """a trailer with a board that says it in three lines of lamps; faces -y"""
    n = k.n
    m = Mat("paint", k.each(["#d8781e", "#d8a820", "#d8781e", "#e4e1d6", "#d8a820", "#d8781e"]), .45, wear=.4, dirt=.6, fade=.2)
    with k.at(0, .1, 0):
        trailer(k, 1.5, .9, m, .42, .7)
        k.box((.05, 0, .62), (1.1, .55, .34), m, .02, (2, 2, 1)), k.box((.05, 0, .82), (1.3, .66, .03), Mat("ceramic", "#10131c", .1, wear=0, dirt=.35, dust=.6), .003)
        k.box((0, -.02, 1.15), (.10, .10, .75), GALV, .004, (1, 1, 3), grain=2)
        for s in (-1, 1):
            k.tube([(s * .72, -.38, .40), (s * .78, -.55, .02)], .018, STEEL, 7), k.box((s * .78, -.55, .008), (.14, .14, .014), STEEL, .002)
    W, H, z = 2.25, 1.32, 2.12
    k.box((0, -.02, z), (W, .12, H), Mat("paint", "#17181a", .6, wear=.3, dirt=.4), .01, (5, 1, 3)), k.box((0, -.0835, z), (W - .10, .003, H - .10), Mat("ceramic", "#0a0b0c", .15, wear=0, dirt=.2), 0)
    text = k.each([("LANE", "CLOSED", "AHEAD"), ("EXPECT", "DELAYS", "TO FRI"), ("EVENT", "SATURDAY", "NO PARK"), ("SLOW", "WORKERS", "PRESENT"), ("ROAD", "WORK", "9PM-5AM"), ("DETOUR", "2 BLOCKS", "LEFT")])
    a = Mat("ceramic", "#ffa928", .2, wear=0, dirt=.05, glow=True)
    d = .0425
    for r, w in enumerate(text):
        z0 = z + .40 - r * .40 + 3 * d
        if k.lod:
            words(k, w, "RobotoCondensed", .33, "#ffa928", 0, -.0865, z0 - 3 * d, len(w) * 6 * d * .93, glow=True)
            continue
        V, F = [], []
        for i, ch in enumerate(w):
            for c in range(5):
                b = int(FONT[ch][2 * c:2 * c + 2], 16)
                for y in range(7):
                    if b >> y & 1:
                        x0, y0, q, e = (i * 6 + c - (len(w) * 6 - 2) / 2) * d, z0 - y * d, d * .34, len(V)
                        V += [(x0 - q, -.0862, y0 - q), (x0 + q, -.0862, y0 - q), (x0 + q, -.0862, y0 + q), (x0 - q, -.0862, y0 + q)]
                        F.append([e, e + 1, e + 2, e + 3])
        k.add(np.array(V), F, a, solid=False)
    k.box((W / 2 - .22, -.075, z - H / 2 - .05), (.30, .02, .07), m, .003), words(k, "RENTAL 41", "Oswald", .04, "#1b1b1b", W / 2 - .22, -.0865, z - H / 2 - .05, .22, True)


@kind("wood_mats", 3, {"construction": 3, "street_work": 1}, "building material", scale=(1, 1), budget=4200, coarse=420)
def wood_mats(k):
    """mats of heavy timber for a crane to stand on, bolted; a pile, two with mud on them, plates of black plastic"""
    n = k.n
    m = Mat("wood_grey", "#8a7454", .92, wear=.3, dirt=.7, var=.15)
    if n < 2:
        for j in range(4 if n == 0 else 2):
            with k.at(k.u(-.06, .06), k.u(-.05, .05), j * .172, rz=k.u(-1.5, 1.5) + (90 if n == 1 and j == 1 else 0)):
                for i in range(4):
                    k.box((k.u(-.01, .01), (i - 1.5) * .305, .085), (2.9 if n == 0 else 2.2, .30, .168), wd(k, m), .010, (8, 2, 1), grain=0)
                for x in (-.9, 0, .9):
                    for s in (-1, 1):
                        k.lathe([(0, 0), (.03, 0), (.03, .012), (0, .014)], RUSTY, 6, c=(x, s * .33, .169), detail=True)
                for x in (-1.0, 1.0):
                    k.tube([(x - .05, -.61, .10), (x - .05, -.68, .06), (x + .05, -.68, .06), (x + .05, -.61, .10)], .012, STEEL, 6)
    else:
        p = Mat("plastic_grain", "#26282a", .6, wear=0, dirt=.7, dust=.6)
        for j in range(9):
            with k.at(k.u(-.03, .03), k.u(-.03, .03), .016 * j + .001, rz=k.u(-1.5, 1.5)):
                k.box((0, 0, .007), (2.4, 1.2, .0135), p.but(tint=p.tint * k.u(.85, 1.3)), .002, (4, 3, 1))
                if j == 8:
                    for x in np.linspace(-1.1, 1.1, 12):
                        for s in (-1, 1):
                            with k.at(x, s * .28, .0142, rz=45 * s):
                                k.box((0, 0, 0), (.20, .022, .008), p, .002, detail=True)
        k.box((.3, .1, .16), (.9, .06, .035), wd(k), .003, grain=0)


@kind("kerb_stones", 5, {"street_work": 4, "construction": 1}, "building material", scale=(1, 1), budget=5000, coarse=460)
def kerb_stones(k):
    """granite kerbs on battens, broken ones thrown together, slabs of slate on edge, setts in a heap, drain covers of iron in a pile"""
    n = k.n
    g = np.random.default_rng((k.seed, 1))
    gr = Mat("concrete", "#a4a29c", .85, wear=.35, dirt=.4, var=.12)
    speck = lambda V, m=gr: m.tint * (.82 + .4 * vnoise(V, .02, 3, 2))[:, None]  # noqa: E731
    if n == 0:
        for j in range(3):
            for x in (-.6, .6):
                k.box((x, 0, .025 + j * .235), (.07, .82, .045), wd(k), .003, grain=1)
            for i in range(4 - (j == 2)):
                with k.at(g.uniform(-.05, .05), (i - 1.5) * .20 + g.uniform(-.01, .01), .048 + j * .235 + .093, rz=g.uniform(-.8, .8)):
                    k.box((0, 0, 0), (1.8 + g.uniform(-.2, .1), .15, .186), gr.but(tint=gr.tint * g.uniform(.85, 1.12)), .008, (6, 1, 1), grain=0)
    elif n == 1:
        for i in range(9):
            L = g.uniform(.35, .95)
            with k.at(g.uniform(-.45, .45), g.uniform(-.35, .35), .085 + .13 * (i // 4), g.uniform(-12, 12), g.uniform(-14, 14), g.uniform(0, 180)):
                with k.warp(lump(.02, .15, i)):
                    k.box((0, 0, 0), (L, .16, .17), [gr, CEMENT][i % 2].but(tint=gr.tint * g.uniform(.8, 1.1)), .008, (5, 2, 2), grain=0)
    elif n == 2:
        s = Mat("concrete", "#6e7478", .6, wear=.2, dirt=.3, var=.12)
        for x in (-.5, .5):
            k.box((x, 0, .045), (.09, .95, .09), wd(k), .003, grain=1)
            k.beam((x, .30, .09), (x, .12, 1.05), .09, .045, wd(k), (1, 0, 0), .003)
        for i in range(9):
            w, h = [(1.3, .9), (1.2, .9), (1.4, .8)][i % 3]
            with k.at(g.uniform(-.04, .04), .22 - .034 * i, .092, rx=-10.5):
                k.box((0, 0, h / 2), (w, .028, h), s.but(tint=s.tint * g.uniform(.75, 1.25)), .003, grain=0)
    elif n == 3:
        N = 90 if not k.lod else 40
        for i in range(N):
            q = 1 - i / N
            a, r = g.uniform(0, TAU), .62 * math.sqrt(g.uniform(0, 1)) * (.35 + .75 * q)
            z = max(.05, .42 * (1 - (r / .68) ** 1.4) * g.uniform(.75, 1.0)) if i > N * .35 else .05
            with k.at(r * math.cos(a) * 1.15, r * math.sin(a), z, *(g.uniform(-35, 35, 2) if z > .06 else (0, 0)), g.uniform(0, 180)):
                k.box((0, 0, 0), g.uniform(.085, .115, 3), gr.but(tint=lin(["#8d8b86", "#77787a", "#9a958a", "#6d6a66"][i % 4]) * g.uniform(.85, 1.15)), .010 if not k.lod else 0)
    else:
        iron = Mat("rust", "#5a4a40", .7, .5, wear=.3, dirt=.4)
        for x in (-.2, .2):
            k.box((x, 0, .03), (.07, .7, .06), wd(k), .003, grain=1)
        for i in range(5):
            with k.at(g.uniform(-.03, .03), g.uniform(-.03, .03), .061 + i * .040, rz=g.uniform(0, 60)):
                k.lathe(fillet([(0, 0), (.31, 0), (.31, .037), (0, .037)], .004), iron.but(tint=iron.tint * g.uniform(.8, 1.2)), 28)
                if i == 4:
                    for r in (.08, .16, .24):
                        k.tube(circle(r, 24, .038), .006, iron, 4, closed=True, flat=.6)
                    for a in range(8):
                        k.box((.27 * math.cos(a * TAU / 8), .27 * math.sin(a * TAU / 8), .038), (.035, .035, .006), iron, .001, detail=True)
        for i in range(3):
            with k.at(.62, -.05, .02 + .055 * i, rz=k.u(-5, 5)):
                k.box((0, 0, .026), (.45, .62, .05), iron, .004)
                for j in range(7):
                    k.box((-.165 + .055 * j, 0, .0525), (.028, .52, .002), Mat("soil", "#070707", dirt=0, wear=0), 0) if i == 2 else None


@kind("asphalt_heap", 3, {"street_work": 4}, "roadwork", scale=(.9, 1.1), budget=7500, coarse=620)
def asphalt_heap(k):
    """hot mix for a patch: the black heap with a rake and a lute, bags of cold mix with a tamper, a can that tars seams on its little wheels"""
    n = k.n
    black = Mat("concrete", "#262524", .8, wear=0, dirt=.1, var=.1, cut=False, scale=.8)
    wood = Mat("wood", "#b58a55", .7, wear=.3, dirt=.6)
    g = np.random.default_rng((k.seed, 1))
    if n == 0:
        sd = k.seed % 97

        def f(u, v):
            a, q = u * TAU, 1 - v
            r = q ** .8 * (1 + .25 * (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a]), .7, sd) - .5))
            x, y = r * np.cos(a) * 1.05, r * np.sin(a) * .72
            return np.column_stack([x, y, np.maximum(.42 * (1 - q ** 1.3) + (vnoise(np.column_stack([x, y, 0 * x]), .07, sd + 2, 3) - .5) * .05 * np.clip(v * 5, 0, 1), -.005)])
        k.grid(f, 46, 16, black, solid=True, closed_u=True, sharp=80)
        for i in range(150 if not k.lod else 20):
            a, q = g.uniform(0, TAU), g.uniform(.80, 1.25)
            s = g.uniform(.010, .030)
            with k.at(1.05 * q * math.cos(a), .72 * q * math.sin(a), max(.004, .42 * (1 - min(1, q) ** 1.3)), *g.uniform(0, 360, 3)):
                k.box((0, 0, 0), (s, s * .8, s * .7), black.but(tint=black.tint * g.uniform(.7, 1.6)), s * .2, detail=True)
        with k.at(.25, -.10, .36, rx=62, rz=30):
            k.tube([(0, 0, .02), (0, 0, 1.6)], .015, wood, 8), k.box((0, .02, 0), (.62, .012, .10), STEEL, .002), k.tube([(-.10, 0, .02), (0, 0, .18), (.10, 0, .02)], .006, STEEL, 5)
        with k.at(-.30, .05, .33, rx=68, rz=-46):
            k.tube([(0, 0, .02), (0, 0, 1.55)], .015, wood, 8), k.box((0, 0, 0), (.40, .02, .03), STEEL, .002)
            for i in range(12):
                k.box((-.187 + .034 * i, .035, 0), (.007, .07, .007), STEEL, 0)
    elif n == 1:
        for i, (x, y, z, r) in enumerate(((-.32, 0, 0, 3), (.30, .03, 0, -4), (-.02, .0, .13, 84), (-.34, .02, .26, 6), (.27, .02, .26, 2))):
            with k.at(x, y, z + .068, rz=r):
                k.pillow((0, 0, 0), (.58, .38, .13), Mat("film", "#24272a", .4, wear=0, dirt=.5), .05, (8, 5, 2), .014, .008)
                k.box((0, -.02, .083), (.40, .24, .003), Mat("film", "#d8a81e", .4, wear=0, dirt=.3), 0)
                with k.at(0, -.02, .0862, rx=-90):
                    words(k, "COLD PATCH", "ArchivoBlack", .055, "#1b1b1b", 0, 0, 0, .34)
        with k.at(.72, -.05, 0, rx=4, ry=5):
            k.box((0, 0, .010), (.25, .25, .02), STEEL, .003), k.tube([(0, 0, .02), (0, 0, 1.15)], .016, wood, 8), k.lathe([(.03, .02), (.03, .08), (.018, .10)], STEEL, 10)
        k.grid(lambda u, v: (-.05 + .34 * v ** .7 * np.cos(u * TAU) * (1 + .2 * np.sin(u * 19)), -.62 + .22 * v ** .7 * np.sin(u * TAU) * (1 + .2 * np.cos(u * 14)), .006 + .022 * (1 - v) * vnoise(np.column_stack([u * 9, v * 9, 0 * u]), .8, 3, 2)), 26, 5, black, closed_u=True)
    else:
        m = Mat("paint", "#c23a2a", .45, wear=.6, dirt=.7)
        for s in (-1, 1):
            with k.at(.12, s * .24, .13, rx=90):
                k.lathe(fillet([(0, -.025), (.13, -.025), (.13, .025), (0, .025)], .008), BLACK, 20), k.lathe([(0, .028), (.06, .028), (.06, .024)][::-1], STEEL, 14), k.lathe([(.06, -.024), (.06, -.028), (0, -.028)][::-1], STEEL, 14)
        k.tube([(.12, -.24, .13), (.12, .24, .13)], .010, STEEL, 6)
        with k.at(0, 0, .16):
            k.lathe(fillet([(0, 0), (.17, 0), (.17, .42), (.14, .47), (0, .48)], .012), m, 24), k.lathe(fillet([(0, .48), (.07, .48), (.07, .50), (0, .51)], .005), DARK, 14)
            for i in range(9):
                t = g.uniform(0, TAU)
                k.tube([(.172 * math.cos(t), .172 * math.sin(t), .43), (.173 * math.cos(t), .173 * math.sin(t), .43 - g.uniform(.08, .3))], .010, black, 5, flat=.4)
        with k.at(-.20, 0, .10):
            k.lathe(fillet([(0, 0), (.10, 0), (.11, .05), (.11, .32), (.07, .40), (.03, .42), (0, .42)], .015), Mat("paint", "#d9d6cc", .45, wear=.4, dirt=.6), 18), k.lathe([(.03, .42), (.06, .42), (.06, .48), (.03, .48)], Mat("paint", "#d9d6cc", .45, wear=.4), 12)
        for s in (-1, 1):
            k.tube(fillet([(.05, s * .19, .20), (-.12, s * .19, .62), (-.42, s * .19, .98)], .05), .012, DARK, 7)
        k.tube([(-.42, -.19, .98), (-.42, .19, .98)], .013, BLACK, 7), k.tube([(.17, 0, .22), (.30, 0, .18), (.32, 0, .03)], .012, STEEL, 7), hose(k, [(-.17, 0, .56), (-.1, -.1, .66), (.05, -.14, .5), (.10, -.12, .24)], .006, Mat("rubber", "#a8301f", .5), 5)
        k.box((.95, 0, .0025), (1.2, .035, .002), black, 0)


@kind("grade_stakes", 4, {"construction": 5, "street_work": 2}, "site", scale=(1, 1), budget=2600, coarse=300)
def grade_stakes(k):
    """what surveyors hammer in: laths with ribbons and numbers, a string between them; a nail in the asphalt with a ribbon has its own ring of paint"""
    n = k.n
    g = np.random.default_rng((k.seed, 1))
    pink, X = [("#e0408a", 3), ("#d8641c", 4), ("#4a8ac8", 2), ("#e0408a", 5)][n]
    P = [((i - (X - 1) / 2) * k.each([.9, .7, 1.1, .5]) + g.uniform(-.05, .05), g.uniform(-.06, .06)) for i in range(X)]
    for i, (x, y) in enumerate(P):
        H = g.uniform(.85, 1.15)
        with k.at(x, y, 0, g.uniform(-4, 4), g.uniform(-4, 4), g.uniform(-14, 14)):
            k.prism([(-.018, -.0), (.018, -.0), (.018, H), (0, H + .02), (-.018, H)], -.0045, .0045, wd(k), 0, grain=1) if k.lod > 1 else k.box((0, 0, H / 2), (.037, .009, H), wd(k), .001, (1, 1, 3), grain=2)
            k.box((0, 0, H - .06), (.039, .011, .12), Mat("paint", pink, .7, wear=.1, dirt=.1), 0)
            with k.at(-.004, -.0052, H * .58, ry=90):
                words(k, ["CUT 2.4", "BM 41.07", "C/L", "FILL 0.8", "ROW"][(i + n) % 5], "PermanentMarker", .024, "#1b1b1b", 0, 0, -.008, .20, True, deep=.0004)
            rib = Mat("film", pink, .5, wear=0, dirt=.05)
            for s in (-1, 1):
                L = g.uniform(.14, .30)
                k.grid(lambda u, v, s=s, L=L: (s * (.004 + .05 * np.sin(v * 2.2)) + .008 * np.sin(v * 9 + s), -.008 - .02 * v + .010 * np.sin(v * 7), H - .14 - L * v + (u - .5) * .024 * (1 - v * .3)), 1, 9, rib, thick=.0004)
            k.tube([(-.021, -.007, H - .14), (.021, -.007, H - .14), (.021, .007, H - .14), (-.021, .007, H - .14)], .010, rib, 4, closed=True, flat=.3, up=(0, 0, 1))
    if n in (1, 3):
        Z = [(x, y, .55) for x, y in P]
        k.tube(Z, .0014, Mat("canvas", "#e6e23a", .7, wear=0), 3)


@kind("tool_barrel", 4, {"street_work": 3, "construction": 2}, "site", scale=(1, 1), budget=6500, coarse=520)
def tool_barrel(k):
    """shovels, rakes, brooms and bars that stand in a drum; look 1 a rack on wheels, look 2 leaned at a barricade of two buckets, look 3 thrown on the ground"""
    n = k.n
    g = np.random.default_rng((k.seed, 1))
    ash, fibre = Mat("wood", "#b58a55", .7, wear=.4, dirt=.6), Mat("plastic", "#d8a81e", .45, wear=.3, dirt=.5)
    blade = Mat("steel", "#77797a", .5, wear=.3, dirt=.75)

    def tool(t, L=1.4):      # its handle's end at the origin, it goes up
        k.tube([(0, 0, 0), (0, 0, L)], .0155, fibre if t in (1, 4) else ash, 7)
        if t in (0, 1):      # shovel: round, square
            w, h = (.22, .30) if t == 0 else (.25, .30)
            k.grid(lambda u, v: ((u - .5) * w * (np.sqrt(np.clip(1 - (np.clip(v - .45, 0, 1) / .56) ** 2, 0, 1)) * .97 + .03 if t == 0 else 1), .035 * (2 * u - 1) ** 2 - .02 - .03 * v, L + .02 + h * v), 6, 7, blade, thick=.002)
            k.tube([(0, 0, L - .12), (0, -.006, L + .05)], [.019, .022], blade, 8)
        elif t == 2:
            k.box((0, 0, L), (.42, .02, .022), blade, .002)
            for i in range(13):
                k.box((-.198 + .033 * i, -.035, L), (.007, .06, .006), blade, 0)
        elif t == 3:
            k.box((0, 0, L + .01), (.46, .06, .035), ash, .004), k.box((0, 0, L + .07), (.44, .055, .09), Mat("straw", "#8a4a26", .9, wear=0, dirt=.3), .008, (9, 2, 2))
        else:
            k.tube([(0, 0, 0), (0, 0, L + .15)], .013, blade, 6)
    if n == 0:
        m = Mat("paint", "#2f5a86", .5, wear=.8, dirt=.7)
        k.lathe(fillet([(0, .012), (.275, .012), (.285, 0), (.290, .02), (.285, .30), (.294, .315), (.285, .33), (.285, .58), (.294, .595), (.285, .61), (.285, .87), (.292, .88), (.275, .88), (.275, .03), (0, .03)], .004), m, 26)
        for i, t in enumerate((0, 1, 2, 3, 0, 4, 1)):
            a = i * TAU / 7 + .3
            with k.at(.16 * math.cos(a + 2.6), .16 * math.sin(a + 2.6), .03, rz=math.degrees(a), rx=0):
                with k.at(0, 0, 0, ry=g.uniform(6, 12), rz=0):
                    with k.at(rz=g.uniform(0, 360)):
                        tool(t, g.uniform(1.25, 1.45))
    elif n == 1:
        for s in (-1, 1):
            with k.at(.0, s * .36, .12, rx=90):
                k.lathe(fillet([(0, -.025), (.12, -.025), (.12, .025), (0, .025)], .008), BLACK, 18), k.lathe([(0, .027), (.05, .027), (.05, .024)][::-1], STEEL, 12), k.lathe([(.05, -.024), (.05, -.027), (0, -.027)][::-1], STEEL, 12)
        for x in (-.22, .22):
            k.tube(fillet([(x, -.32, .10), (x, -.32, .85), (x, .32, .85), (x, .32, .10)], .05), .015, ORANGE, 8)
        for z in (.12, .85):
            for y in (-.32, 0, .32):
                k.tube([(-.22, y, z), (.22, y, z)], .012, ORANGE, 6)
        k.box((0, 0, .11), (.46, .64, .012), STEEL, .001)
        for i, t in enumerate((0, 0, 1, 2, 3, 1)):
            with k.at((-.12, .10)[i % 2], -.25 + .10 * i, .12, rx=g.uniform(-3, 3), ry=g.uniform(-3, 3), rz=g.uniform(-20, 20)):
                tool(t, g.uniform(1.3, 1.45))
    elif n == 2:
        k.box((0, .22, .72), (1.7, .04, .19), Mat("paint", "#e8e5da", .5, wear=.6, dirt=.6), .003, (5, 1, 1))
        for i in range(5):
            with k.at(-.68 + .34 * i, .198, .72, ry=0):
                k.prism([(-.10, -.095), (0.02, -.095), (.12, .095), (0, .095)], 0, .002, Mat("paint", "#d8641c", .5, wear=.5, dirt=.5), 0) if k.lod > 5 else k.box((0, 0, 0), (.13, .003, .188), Mat("paint", "#d8641c", .5, wear=.6, dirt=.5), 0)
        for x in (-.7, .7):
            for s in (-1, 1):
                k.beam((x, .22 + s * .30, 0), (x, .22 + s * .02, .85), .05, .04, wd(k), (1, 0, 0), .003)
        for i, t in enumerate((0, 1, 2, 3)):
            with k.at(-.5 + .32 * i, -.18 - .04 * (i % 2), .005, rx=-(24 + 2 * (i % 2)), rz=g.uniform(-6, 6)):
                tool(t, 1.35)
    else:
        for i, (t, x, y, r) in enumerate(((0, .70, -.12, 84), (1, .62, .10, 97), (3, -.75, .24, -88), (4, .72, .32, 92), (2, -.70, -.30, -80))):
            with k.at(x, y, .02 + (.035 if i in (2, 4) else 0), rz=r):
                with k.at(rx=-90 if t not in (0, 1) else -88.5):
                    with k.at(rz=180 if t == 2 else 0):
                        tool(t, 1.35)


def helmet(k, c, brim=.03):
    """a hard hat, its front to -y, standing on its rim"""
    m = Mat("plastic", c, .3, wear=.25, dirt=.4)
    k.lathe([(.128, 0), (.130, .012), (.128, .055), (.108, .105), (.066, .137), (0, .148)], m, 22, sy=1.18, sharp=60)
    k.grid(lambda u, v: ((.128 + v * (.012 + brim * np.clip(-np.sin(u * TAU), 0, 1) ** .7)) * np.cos(u * TAU), 1.18 * (.128 + v * (.012 + brim * np.clip(-np.sin(u * TAU), 0, 1) ** .7)) * np.sin(u * TAU), .010 - .012 * v * np.clip(-np.sin(u * TAU), 0, 1)), 26, 2, m, closed_u=True, thick=.003)
    for x in (-.035, 0, .035):
        k.tube([(x, -.135, .055), (x, -.09, .118), (x, 0, .146 - abs(x) * .16), (x, .09, .118), (x, .135, .055)], .007, m, 5, flat=.7, detail=True)
    k.box((0, -.1475, .045), (.05, .004, .03), Mat("paper", "#f0ede4", .6, wear=.2, dirt=.2), .001, detail=True)


@kind("crew_break", 6, {"street_work": 3, "construction": 4}, "site", scale=(1, 1), budget=7500, coarse=520)
def crew_break(k):
    """noon: the orange jug with its cups on an upturned crate, hats in a row on a plank, a vest over a trestle, a radio with a lunch box, coolers and coats, hats on a stake each"""
    n = k.n
    hi = Mat("canvas", k.each(["#d8e23a", "#e8641c", "#d8e23a", "#e8641c", "#d8e23a", "#d8e23a"]), .8, wear=0, dirt=.35)
    band = Mat("film", "#c9cdd0", .3, wear=0, dirt=.2)

    def jug(c="#e0641c"):
        k.lathe(fillet([(0, 0), (.15, 0), (.165, .05), (.17, .36), (.16, .38), (0, .385)], .012), Mat("plastic", c, .4, wear=.2, dirt=.4), 26), k.lathe(fillet([(0, .385), (.172, .385), (.172, .425), (.15, .45), (0, .455)], .012), Mat("plastic", "#e8e6df", .4, wear=.2, dirt=.4), 26)
        k.box((0, -.178, .06), (.035, .04, .035), Mat("plastic", "#e8e6df", .4), .006), k.tube([(0, -.197, .05), (0, -.197, .02)], .010, Mat("plastic", "#c23a2a", .4), 7)
        for s in (-1, 1):
            k.box((s * .185, 0, .31), (.03, .10, .03), Mat("plastic", "#e8e6df", .4), .008)
        words(k, "DRINK WATER", "ArchivoBlack", .035, "#f0ede4", 0, -.170, .23, .20)

    def vest(W=.52, H=.62):
        """hangs over a bar along x at the origin: a front half at -y, the back half at +y"""
        for s in (-1, 1):
            f = lambda u, v, s=s: ((u - .5) * W * (1 + .12 * v) + .008 * np.sin(v * 9 + u * 5), s * (.018 + .05 * v + .016 * np.sin(u * 14 + s) * v), .010 - H * v + .012 * np.sin(u * 8) * v)  # noqa: E731
            k.grid(f, 14, 9, hi, thick=.002, keep=(lambda u, v: ~((np.abs(u - .5) < .10) & (v < .35))) if s < 0 else None)
            for v0 in (.52, .74):
                k.grid(lambda u, v, f=f, v0=v0, s=s: np.column_stack(f(u, v0 + v * .08)) + [0, s * .0028, 0], 14, 1, band, thick=.0006)
            for u0 in (.22, .72):
                k.grid(lambda u, v, f=f, u0=u0, s=s: np.column_stack(f(u0 + u * .08, v * .98)) + [0, s * .0024, 0], 1, 9, band, thick=.0006)
    crate = lambda c="#3a5f7a": (k.box((0, 0, .14), (.36, .33, .28), Mat("plastic", c, .55, wear=.1, dirt=.5), .012), [k.box((0, -.166, z), (.28, .002, .035), Mat("plastic", "#14181c", .7, wear=0), 0, detail=True) for z in (.09, .15, .21)])  # noqa: E731
    if n == 0:
        crate()
        with k.at(0, 0, .28):
            jug()
        with k.at(.42, .05, 0):
            helmet(k, "#e8e6df")
        with k.at(-.40, -.08, 0, rz=40):
            helmet(k, "#dba61e")
        for i in range(3):
            with k.at(.24 + .09 * i, -.24 + .05 * i, .032 if i else 0, rx=90 if i else 0, rz=50 * i):
                k.lathe([(0, 0), (.026, 0), (.034, .085), (.031, .085), (.024, .004), (0, .004)], Mat("paper", "#ece9df", .7, wear=0, dirt=.2), 14)
    elif n == 1:
        for x in (-.75, .75):
            with k.at(x, 0, 0):
                k.lathe(fillet([(0, 0), (.150, 0), (.132, .36), (0, .362)], .004), Mat("plastic", "#e07a1c" if x < 0 else "#e8e6df", .45, wear=0, dirt=.6), 20)
        k.box((0, 0, .38), (2.0, .24, .038), wd(k), .003, (5, 1, 1), grain=0)
        for i, c in enumerate(("#dba61e", "#e8e6df", "#e8e6df", "#2f62a0")):
            with k.at(-.62 + .36 * i, k.u(-.02, .02), .40, rz=k.u(-35, 35)):
                helmet(k, c)
        k.box((.74, 0, .49), (.26, .17, .17), Mat("plastic", "#c23a2a", .4, wear=.3, dirt=.4), .02), k.box((.74, 0, .555), (.265, .175, .012), Mat("plastic", "#e8e6df", .4), .004), k.tube(fillet([(.67, 0, .575), (.67, 0, .61), (.81, 0, .61), (.81, 0, .575)], .02), .008, Mat("plastic", "#e8e6df", .4), 6)
    elif n == 2:
        for x in (-.45, .45):
            for s in (-1, 1):
                k.beam((x + .06 * (1 if x > 0 else -1), s * .26, 0), (x, s * .025, .74), .085, .036, wd(k), (1, 0, 0), .003)
        k.box((0, 0, .755), (1.25, .085, .04), wd(k), .003, grain=0)
        with k.at(-.15, 0, .782):
            vest()
        with k.at(.36, 0, .777, rz=-25):
            helmet(k, "#e8e6df")
        k.box((.12, .06, .02), (.30, .12, .03), Mat("leather", "#b08a4a", .8, wear=.3, dirt=.5), .012, (3, 2, 1)), k.box((.20, -.10, .02), (.28, .12, .03), Mat("leather", "#b08a4a", .8, wear=.3, dirt=.5), .012, (3, 2, 1))
    elif n == 3:
        y = Mat("plastic", "#dba61e", .45, wear=.4, dirt=.5)
        k.box((0, 0, .17), (.40, .22, .24), Mat("plastic", "#1d1f21", .5, wear=.2, dirt=.5), .03, (2, 1, 1))
        for x in (-.20, .20):
            for q in (.055, .285):
                k.tube([(x, -.13, q), (x, .13, q)], .024, y, 8)
            for s in (-1, 1):
                k.tube([(x, s * .13, .055), (x, s * .13, .285)], .020, y, 8)
        for x in (-.11, .11):
            with k.at(x, -.112, .15, rx=90):
                k.lathe([(0, 0), (.07, 0), (.07, .008), (.05, .004), (0, .010)], Mat("plastic", "#2c2f32", .6), 18)
        k.box((0, -.112, .245), (.12, .006, .04), Mat("ceramic", "#7a9a5a", .1, wear=0), .002), k.tube([(-.16, .08, .29), (-.30, .10, .78)], .003, STEEL, 5)
        k.tube(fillet([(-.20, 0, .29), (-.20, 0, .36), (.20, 0, .36), (.20, 0, .29)], .03), .014, y, 7)
        with k.at(.48, .02, 0, rz=12):
            k.box((0, 0, .11), (.30, .20, .20), Mat("plastic", "#4a5f7a", .4, wear=.2, dirt=.4), .02), k.box((0, 0, .20), (.305, .205, .012), Mat("plastic", "#e8e6df", .4), .003)
            k.tube([(-.06, -.03, .22), (-.06, -.03, .40)], .038, Mat("steel", "#2f6a4a", .3, wear=.3, dirt=.3), 16), k.lathe([(.034, .40), (.036, .40), (.034, .455), (0, .457)], STEEL, 16, c=(-.06, -.03, 0))
            crumple(k, (.09, .02, .225), .035, "#e0d3b4")
        with k.at(-.46, .0, 0, rz=25):
            helmet(k, "#c23a2a")
    elif n == 4:
        for i, (x, c, w) in enumerate(((-.36, "#c23a2a", .56), (.30, "#3a5f8a", .46))):
            with k.at(x, 0, 0, rz=k.u(-8, 8)):
                k.box((0, 0, .15), (w, .32, .28), Mat("plastic", c, .45, wear=.15, dirt=.4), .025, (2, 1, 1)), k.box((0, 0, .315), (w + .02, .34, .05), Mat("plastic", "#e8e6df", .4, wear=.2, dirt=.4), .018), k.tube(fillet([(-w / 2 - .02, 0, .27), (-w / 2 - .03, 0, .37), (w / 2 + .03, 0, .37), (w / 2 + .02, 0, .27)], .04), .010, Mat("plastic", "#e8e6df", .4), 6)
        with k.at(.32, .02, .385, rz=8):      # a vest folded over the lid
            with k.warp(lump(.02, .12, 3)):
                k.pillow((0, 0, 0), (.36, .30, .05), hi, .022, (7, 6, 1), .006)
            k.box((.05, 0, .0305), (.045, .29, .002), band, 0), k.box((-.09, 0, .0305), (.045, .29, .002), band, 0)
        with k.at(-.40, .0, .342, rz=-30):
            helmet(k, "#e8e6df")
        with k.at(.72, -.05, 0):
            jug("#dba61e")
    else:
        for i, (x, c) in enumerate(((-.30, "#dba61e"), (.30, "#e8e6df"))):
            k.tube([(x, 0, 0), (x + .01, 0, 1.30)], .017, wd(k), 7)
            with k.at(x + .01, 0, 1.20, rx=k.u(-8, 8), rz=k.u(-20, 20)):
                helmet(k, c)
        with k.at(-.30, 0, 1.12, rz=0):
            k.box((0, 0, 0), (.40, .03, .03), wd(k), .002, grain=0), vest(.44, .60)
