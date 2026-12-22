"""The ninth set, first part: what fills the windows of small shops, one or two things for each name on a sign: hardware, herbs, buttons, glass, pots, paper, toys, remedies, keys, thread, wool.
Fronts look at the street (-y); a sill hides what is lower than half a metre, so everything stands on something. Which shop has what: SHOWS in pipeline/items_windows.py."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from recipes_corner import KRAFT, PINE, ROPE
from recipes_fauna import ball, flesh
from recipes_goods import BLACK, BRASS, CHROME, OAK, PALE, WHITE, disc, tag, words

WIN = {"shop_window": 0}
WALNUT = Mat("wood_finish", "#5a3822", .4, wear=.12, dirt=.12)
glaze = lambda c, r=.14: Mat("ceramic", c, r, wear=0, dirt=.05, var=.04)  # noqa: E731
paint = lambda c, r=.4: Mat("paint", c, r, wear=.12, dirt=.12)  # noqa: E731
felt = lambda c: Mat("fleece", c, .95, wear=0, dirt=.05)  # noqa: E731


def table(k, w, d, h, m=OAK, leg=.045, top=.030, shelf=None):
    k.box((0, 0, h - top / 2), (w, d, top), m, .004, grain=0)
    k.box((0, 0, h - top - .035), (w - .08, d - .08, .06), m, .002, grain=0)
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * (w / 2 - leg * .9), t * (d / 2 - leg * .9), (h - top) / 2), (leg, leg, h - top), m, .003, grain=2)
    if shelf:
        k.box((0, 0, shelf), (w - leg, d - leg, .02), m, .002, grain=0)


def skirt(k, w, d, h, m, low=.03, seed=0):
    """a cloth that hangs to the floor all round a table"""
    def f(u, v):
        q = np.vstack([rrect(w, d, .05, 4), rrect(w, d, .05, 4)[:1]])
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        a = u * L[-1]
        p = np.column_stack([np.interp(a, L, q[:, 0]), np.interp(a, L, q[:, 1])])
        r = 1 + v * (.05 + .045 * np.sin(a * 31 + seed + np.sin(a * 5)))
        return np.column_stack([p * r[:, None], h - (h - low) * v])
    k.grid(f, 84 if k.lod == 0 else 24, 5, m, closed_u=True, sharp=70), k.pillow((0, 0, h), (w, d, .012), m, .005, (4, 3, 1))


def ring(k, r, z, t, m, seg=24, c=(0, 0)):
    k.tube(np.array(circle(r, seg if k.lod == 0 else 10, z, *c)), t, m, 5, closed=True, up=(0, 0, 1))


# ------------------------------------------------------------------ remedies and herbs
@kind("show_globes", 3, WIN, "window", scale=(.95, 1.05), budget=5000)
def show_globes(k):
    """the glass globes of a pharmacy, filled with coloured water: two on a slab, three on brass steps, a tall one beside a mortar"""
    n = k.n

    def globe(x, y, z, r, c, tall=1.0):
        pale = glaze("#59686a", .03)      # empty glass: dark, and it shines
        with k.at(x, y, z):
            k.lathe([(0, 0), (r * .62, 0), (r * .60, r * .10), (r * .22, r * .24), (r * .15, r * .5), (r * .28, r * .62)], pale, 22)
            P = [(r * math.sin(a) * (1 if a < 1.6 else .94), r * 1.55 * tall - r * tall * math.cos(a)) for a in np.linspace(.28, 2.55, 13)]
            k.lathe(P[:10], glaze(c, .04), 26, sharp=180), k.lathe([(P[9][0], P[9][1]), *P[9:], (r * .30, P[-1][1] + r * .35), (r * .40, P[-1][1] + r * .42), (r * .30, P[-1][1] + r * .46)], pale, 26, sharp=60)
            t = P[-1][1] + r * .46
            k.lathe([(r * .30, t), (r * .34, t + r * .10), (r * .12, t + r * .20), (r * .20, t + r * .40), (0, t + r * .62)], pale, 16)
    if n == 0:
        table(k, .78, .38, .62, WALNUT), k.box((0, 0, .632), (.72, .33, .022), Mat("ceramic", "#d9d5ca", .2, wear=0, dirt=.05), .003)
        globe(-.19, 0, .643, .125, "#a8202a"), globe(.19, 0, .643, .125, "#1f7a4a")
    elif n == 1:
        for i, (x, h, c) in enumerate(((-.27, .52, "#2a52a8"), (0, .74, "#c8641a"), (.27, .52, "#7a2a8a"))):
            k.lathe(fillet([(0, 0), (.13, 0), (.13, .02), (.02, .035), (.02, h - .03), (.12, h - .012), (.12, h), (0, h)], .006), BRASS, 24, c=(x, 0, 0)), globe(x, 0, h, .108, c, 1.15)
    else:
        table(k, .70, .40, .58, OAK), globe(-.12, .02, .58, .15, "#c9a01e", 1.25)
        k.lathe(fillet([(0, .58), (.05, .58), (.05, .60), (.035, .62), (.085, .72), (.080, .72), (.05, .65), (0, .645)], .004), WHITE, 24, c=(.20, -.04, 0)), k.tube([(.20, -.04, .66), (.275, -.06, .80)], [.022, .013], WHITE, 10)
        for i in range(3):
            k.lathe(fillet([(0, .58), (.036, .58), (.036, .68), (.026, .69), (.026, .70), (0, .70)], .004), glaze("#4a2a16", .12), 14, c=(.10 + .085 * i, .12, 0)), k.lathe([(0, .70), (.03, .70), (.03, .725), (0, .73)], BLACK, 12, c=(.10 + .085 * i, .12, 0))


@kind("herb_rail", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=1900, own=True, grown=True)
def herb_rail(k):
    """bundles that dry head down on a rail: herbs, lavender, seed heads; jars or crates below"""
    n = k.n
    W, H = 1.05, 1.62
    for s in (-1, 1):
        k.tube([(s * W / 2, 0, .02), (s * W / 2, 0, H)], .016, OAK, 8), k.box((s * W / 2, 0, .02), (.05, .42, .04), OAK, .006)
    k.tube([(-W / 2 - .05, 0, H - .04), (W / 2 + .05, 0, H - .04)], .013, OAK, 8), k.box((0, 0, .16), (W, .035, .05), OAK, .003, grain=0)
    sorts = [("#6d7a4a", "#8a9560", .020, 0), ("#7f8a72", "#7a68a8", .009, 1), ("#a08a52", "#c9b070", .013, 1), ("#8a9a88", "#a3b2a2", .026, 0), ("#7a6a42", "#b8503a", .015, 1), ("#5f7040", "#d9c9a0", .012, 1)]
    for i in range(7):
        x = -W / 2 + .11 + i * (W - .22) / 6
        st, lf, w, head = sorts[(i * 2 + n * 3 + i // 3) % 6]
        z, L = H - .06, k.u(.40, .60)
        k.tube([(x, 0, z + .05), (x, 0, z - .06)], .003, ROPE, 4), ring(k, .017, z - .07, .004, ROPE, 9, (x, 0))
        for j in range((15, 7, 3)[k.lod]):
            a, r = j * 2.4, .010 + .085 * math.sqrt((j + .5) / (15, 7, 3)[k.lod])
            tip = np.array([x + r * math.cos(a) * 1.1, r * math.sin(a), z - .07 - L * k.u(.82, 1)])
            mid = np.array([x + .30 * (tip[0] - x), .30 * tip[1], z - .07 - .35 * L])
            k.tube([(x + .3 * r * math.cos(a), .3 * r * math.sin(a), z), mid, tip], .0016, Mat("blade", st, .8, wear=0), 3, caps=False)
            for q in range((9, 4, 2)[k.lod]):
                t = (q + .5) / (9, 4, 2)[k.lod]
                p, b = mid + (tip - mid) * t, q * 2.1 + j
                l = w * (3.2 if not head else 1.6) * (1.1 - .5 * t)
                d = np.array([math.cos(b), math.sin(b), -.7])
                e = np.cross(d, [0, 0, 1])
                e = e / np.linalg.norm(e) * w * .55
                P = np.array([p, p + d * l * .5 + e, p + d * l, p + d * l * .5 - e])
                k.add(P, [[0, 1, 2, 3]], Mat("blade", lin(lf) * k.u(.75, 1.2), .85, wear=0, cut=False), uv=np.array([[0, 0], [1, .5], [1, 1], [0, .5]]) * .02, solid=False)
    if n == 0:
        for i in range(4):
            k.lathe(fillet([(0, .185), (.06, .185), (.06, .34), (.045, .36), (.045, .375), (0, .375)], .006), glaze(["#6d7a4a", "#a08a52", "#8a4a3a", "#7a7060"][i], .08), 18, c=(-.36 + .24 * i, 0, 0)), k.lathe([(0, .375), (.052, .375), (.052, .40), (0, .405)], PALE, 16, c=(-.36 + .24 * i, 0, 0))
    else:
        for s in (-1, 1):
            k.box((s * .25, 0, .30), (.42, .30, .012), PALE, .002)
            for y in (-.15, .15):
                k.box((s * .25, y, .36), (.44, .012, .12), PALE, .002, grain=0)
            for x in (-.215, .215):
                k.box((s * .25 + x, 0, .36), (.012, .30, .12), PALE, .002, grain=1)
            k.pillow((s * .25, 0, .36), (.40, .28, .11), Mat("straw", ["#8a7a4a", "#7d8a5a"][(s > 0) ^ (n == 2)], .95, wear=0), .03, (7, 5, 2), noise=.03)
        k.box((0, 0, .235), (W, .30, .02), OAK, .003, grain=0)


# ------------------------------------------------------------------ glass
@kind("stained_glass", 4, WIN, "window", scale=(.95, 1.05), budget=7000)
def stained_glass(k):
    """a panel of coloured glass in lead on an easel: a sun over hills, a rose, diamonds with a border, a boat"""
    n = k.n
    lead = Mat("steel", "#4a4c4e", .5, wear=.1, dirt=.2)
    W, H = [(.66, .86), (.72, .72), (.56, .92), (.80, .64)][n]
    z0 = .62
    for s in (-1, 1):
        k.beam((s * .30, -.03, 0), (s * .10, .10, z0 + H + .16), .035, .022, OAK, (0, 1, 0))
    k.beam((0, .52, 0), (0, .12, z0 + H + .10), .03, .02, OAK, (0, 1, 0)), k.box((0, -.015, z0 - .02), (W * .9, .085, .03), OAK, .004, grain=0)
    cell = lambda P, c, up=0.0: (k.prism(np.asarray(P), up, up + .004, glaze(lin(c) * k.u(.75, 1.2), .07), 0), k.tube(np.column_stack([np.asarray(P), np.full(len(P), up + .004)]), .0036, lead, 4, closed=True, up=(0, 0, 1), simplify=False))  # noqa: E731
    with k.at(0, -.024, z0, rx=85.4):
        if n == 1:
            c0 = np.array([0, H / 2])
            for i, (r0, r1, m) in enumerate(((0, .07, 1), (.07, .17, 8), (.17, .255, 16), (.255, .335, 16))):
                for j in range(m):
                    a = np.linspace(j, j + 1, 5 if m > 1 else 18) / m * TAU + (.2 if i == 2 else 0)
                    o = np.column_stack([np.cos(a), np.sin(a)]) * r1 * (1 if m == 1 else 1 + .06 * np.sin(np.linspace(0, math.pi, len(a))))[..., None] if m > 1 else np.column_stack([np.cos(a), np.sin(a)]) * r1
                    P = o[:-1] if m == 1 else np.vstack([o, (np.column_stack([np.cos(a), np.sin(a)]) * r0)[::-1]])
                    cell(P + c0, [["#d9a41e"], ["#a8242a", "#c8502a"], ["#1f4a8a", "#2f7a8a"], ["#2a6a3a", "#d9c04a"]][i][j % 2 if m > 1 else 0])
            k.tube(np.column_stack([np.array(circle(.352, 40))[:, :2] + c0, np.full(40, .002)]), .012, WALNUT, 6, closed=True, up=(0, 0, 1))
        else:
            for s in (-1, 1):
                k.box((s * (W / 2 + .012), H / 2, .002), (.026, H + .05, .024), WALNUT, .003, grain=1), k.box((0, H / 2 + s * (H / 2 + .012), .002), (W, .026, .024), WALNUT, .003, grain=0)
            if n == 2:
                b = .07
                for i in range(6):
                    for s in (-1, 1):
                        cell([(s * (W / 2 - b), i * H / 6), (s * W / 2, i * H / 6), (s * W / 2, (i + 1) * H / 6), (s * (W / 2 - b), (i + 1) * H / 6)][::s], ["#1f6a4a", "#c8a02a"][i % 2])
                q, r = (W - 2 * b) / 4, H / 8
                for i in range(-1, 9):
                    for j in range(5):
                        x, y = -W / 2 + b + q * (j + .5 * (i % 2)), r * (i + .5) + r * .5
                        P = [(np.clip(x + dx, -W / 2 + b, W / 2 - b), np.clip(y + dy, 0, H)) for dx, dy in ((0, -r), (q / 2, 0), (0, r), (-q / 2, 0))]
                        A = np.array(P)
                        if np.ptp(A[:, 0]) > .02 and np.ptp(A[:, 1]) > .02:
                            cell([p for i_, p in enumerate(P) if p != P[i_ - 1]], ["#d8d2b4", "#cbd6c0", "#8a2a30", "#d8d2b4", "#c9b46a"][(i * 2 + j) % 5])
            else:
                f = [lambda x: 0 * x, lambda x: .12 * H + .03 * np.sin(x * 7), lambda x: .26 * H + .05 * np.sin(x * 5 + 2), lambda x: .40 * H + .04 * np.sin(x * 6 + 4), lambda x: .62 * H + .015 * np.sin(x * 4), lambda x: .82 * H + .02 * np.sin(x * 5 + 1), lambda x: H + 0 * x]
                C = [["#1f5a34", "#2f7a3e"], ["#4a8a3a", "#6a9a3a"], ["#2a6a6a", "#3a8a7a"], ["#e0a03a", "#e8b85a"], ["#d8703a", "#e08a4a"], ["#7a9ac0", "#8fb0d0"]] if n == 0 else [["#123a5a", "#1a4a6a"], ["#1f5a7a", "#2a6a8a"], ["#3a8a9a", "#2a7a8a"], ["#a8c8d0", "#b8d2d8"], ["#c8dade", "#d8e0dc"], ["#e0d8b8", "#d8c89a"]]
                for i in range(6):
                    m = [4, 3, 5, 4, 3, 4][i]
                    for j in range(m):
                        x = np.linspace(j, j + 1, 5) / m * W - W / 2
                        cell(np.vstack([np.column_stack([x, f[i](x)]), np.column_stack([x, f[i + 1](x)])[::-1]]), C[i][j % 2])
                if n == 0:
                    a = np.linspace(0, TAU, 20, endpoint=False)
                    cell(np.column_stack([.10 * np.cos(a) + .06, .10 * np.sin(a) + H * .70]), "#f0c02a", .003)
                else:
                    cell([(-.17, .24 * H), (.15, .24 * H), (.20, .33 * H), (-.21, .33 * H)], "#7a2a1e", .003), cell([(.01, .36 * H), (.01, .90 * H), (-.19, .36 * H)], "#e8e2d0", .003), cell([(.03, .36 * H), (.17, .36 * H), (.03, .80 * H)], "#c8402a", .003)


# ------------------------------------------------------------------ kitchens
def pan(k, r, h, m, handle=.18, inner=None):
    """hangs or stands with its bottom at z = 0"""
    k.lathe(fillet([(0, 0), (r * .92, 0), (r, h), (r - .004, h), (r * .90, .006), (0, .006)], .008), m, 26, sharp=50)
    if inner:
        k.lathe([(r * .90, .0068), (0, .0068)], inner, 20)
    if handle:
        k.tube([(r - .005, 0, h * .75), (r + handle * .4, 0, h * .95), (r + handle, 0, h * 1.02)], [.010, .008, .009], BLACK if m.layer != "steel" else BRASS, 7, flat=.6), ring(k, .011, h * 1.02, .003, BRASS, 10, (r + handle + .008, 0))


@kind("pot_rack", 3, WIN, "window", scale=(1, 1), budget=7000, coarse=800)
def pot_rack(k):
    """copper pans on hooks under a rail; enamel on three steps; black iron, the small in the large"""
    n = k.n
    cu, tin = Mat("steel", "#b8683a", .22, wear=.1, dirt=.12), Mat("steel", "#c2c4c4", .35, wear=.1, dirt=.1)
    if n == 0:
        W, H = 1.10, 1.58
        for s in (-1, 1):
            k.tube([(s * W / 2, 0, .015), (s * W / 2, 0, H)], .013, BLACK, 8), k.tube([(s * W / 2, -.18, .012), (s * W / 2, .18, .012)], .012, BLACK, 7)
        for z in (H - .02, .30):
            k.tube([(-W / 2, 0, z), (W / 2, 0, z)], .011, BLACK, 8)
        for i, (r, h) in enumerate(((.115, .06), (.13, .05), (.095, .08), (.14, .045), (.08, .06))):
            x, a = -.42 + .21 * i, .12 + r
            k.tube([(x, 0, H + .004), (x + .012, 0, H - .01), (x, 0, H - .05), (x + .012, 0, H - .075)], .003, CHROME, 5)
            with k.at(x + .008, .01 + .03 * (i % 2), H - .085 - .19 - r, rx=90, rz=0), k.at(rz=90):
                pan(k, r, h, cu, .18, tin)
        k.box((0, 0, .315), (W, .34, .02), OAK, .003, grain=0)
        for x, r, h in ((-.30, .15, .17), (.06, .12, .14), (.36, .10, .10)):
            with k.at(x, 0, .325):
                k.lathe(fillet([(0, 0), (r, 0), (r, h), (0, h)], .008), cu, 28), k.lathe([(r + .004, h), (r * .6, h + .022), (0, h + .03)], cu, 26), k.lathe([(0, h + .03), (.012, h + .032), (.018, h + .05), (0, h + .056)], BRASS, 12)
                for s in (-1, 1):
                    k.tube([(s * r, -.03, h * .72), (s * (r + .035), -.02, h * .74), (s * (r + .035), .02, h * .74), (s * r, .03, h * .72)], .006, BRASS, 6)
    elif n == 1:
        for i in range(3):
            k.box((0, .22 - .22 * i, .87 - .19 * i), (1.0, .24, .022), PALE, .003, grain=0)
            for s in (-1, 1):
                k.box((s * .47, .22 - .22 * i, (.86 - .19 * i) / 2), (.03, .22, .86 - .19 * i), PALE, .002, grain=2)
        for i in range(3):
            for j in range(3):
                c = ["#c8362a", "#e0a02a", "#2a5a8a", "#e6e0d0", "#3a7a5a", "#e08a3a", "#7ab0b8", "#c8362a", "#3a3f44"][i * 3 + j]
                r, h = [(.115, .13), (.13, .09), (.10, .15)][(i + j) % 3]
                with k.at(-.32 + .32 * j, .22 - .22 * i - .01, .882 - .19 * i):
                    e = glaze(c, .15)
                    k.lathe(fillet([(0, 0), (r * .9, 0), (r, h), (0, h)], .012), e, 26), k.lathe(fillet([(r + .005, h + .001), (r * .8, h + .022), (0, h + .036)], .01), e, 26), ring(k, r + .002, h + .002, .0035, tin), ball(k, (0, 0, h + .05), .014, BLACK, 10)
                    for s in (-1, 1):
                        k.tube([(s * r * .96, -.035, h * .8), (s * (r + .032), -.025, h * .84), (s * (r + .032), .025, h * .84), (s * r * .96, .035, h * .8)], .008, e, 6)
    else:
        table(k, .95, .44, .60, OAK)
        ir = Mat("paint", "#1c1d1f", .55, .2, wear=.1, dirt=.1)
        z = .60
        for i, r in enumerate((.17, .15, .13, .11, .09)):
            with k.at(-.22, .02, z, rz=-60 + 14 * i):
                pan(k, r, .045, ir, 0), k.beam((r - .01, 0, .034), (r + .15, 0, .044), .026, .012, ir)
            z += .017
        with k.at(.22, .04, .60):
            k.lathe(fillet([(0, 0), (.13, 0), (.145, .13), (0, .13)], .015), ir, 28), k.lathe([(.15, .131), (.12, .146), (0, .160)], ir, 28), k.tube([(-.03, 0, .158), (-.02, 0, .185), (.02, 0, .185), (.03, 0, .158)], .006, ir, 6), k.tube([(-.146, 0, .10), (-.13, 0, .25), (0, 0, .32), (.13, 0, .25), (.146, 0, .10)], .004, CHROME, 6)
        tag(k, "cast iron", "from 28", .02, -.215, .66, .12)


@kind("crockery", 6, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def crockery(k):
    """plates and bowls in stacks, mugs, a teapot and a jug on a table or a crate, all from one kiln"""
    n = k.n
    a, b, rim = k.each([("#9fb8a4", "#8aa890", "#6d7a5a"), ("#e6e6e0", "#e6e6e0", "#2a4a8a"), ("#c9b99a", "#d8cbb0", "#6a4a32"), ("#d9552a", "#2a8a9a", "#e0b02a"), ("#3a3f44", "#5a6066", "#a8683a"), ("#e8d8cc", "#c98a7a", "#c98a7a")])
    A, B, R = glaze(a), glaze(b), glaze(rim)
    table(k, .98, .46, .56, [OAK, WALNUT, PALE, PALE, OAK, WALNUT][n])
    near = k.lod == 0

    def stack(x, y, r, m, bowl, q):
        for i in range(m):
            z = .56 + i * (.024 if bowl else .010)
            top = i == m - 1
            g = [A, B][(i // (3 if n == 3 else 99)) % 2] if n == 3 else q
            P = [(r * .5, z), (r * .92, z + (.055 if bowl else .012)), (r, z + (.065 if bowl else .018))]
            k.lathe(P + ([(r * .97, z + (.067 if bowl else .020)), (r * .86, z + (.055 if bowl else .013)), (r * .45, z + .010), (0, z + .008)] if top else []), g, 26 if near else 12, c=(x, y, 0), sharp=60)
            if top or i % 2 == 0:
                ring(k, r, z + (.066 if bowl else .019), .0016, R, 26, (x, y))
    stack(-.34, .04, .135, 11, False, A), stack(-.05, .08, .095, 9, False, B), stack(.20, .09, .080, 5, True, A), stack(.38, .06, .070, 4, True, B)
    for i in range(4):      # mugs
        with k.at(-.12 + .125 * i, -.12 - .012 * (i % 2), .56, rz=k.u(-60, 60)):
            q = [A, B][i % 2]
            k.lathe(fillet([(0, 0), (.036, 0), (.041, .085), (.038, .085), (.034, .008), (0, .008)], .004), q, 20 if near else 9), ring(k, .0395, .085, .002, R, 16)
            k.tube([(.040, 0, .070), (.062, 0, .068), (.066, 0, .045), (.058, 0, .022), (.038, 0, .018)], .0045, q, 6)
    with k.at(-.33, -.13, .56, rz=k.u(-20, 20)):      # the pot
        k.lathe([(0, 0), (.050, 0), (.085, .045), (.082, .085), (.050, .118), (.045, .120)], A, 24, sharp=180), k.lathe([(.047, .120), (.030, .134), (0, .138)], A, 20), ball(k, (0, 0, .146), .011, R, 10)
        k.tube([(.074, 0, .045), (.115, 0, .070), (.140, 0, .112)], [.020, .013, .009], A, 9), k.tube([(-.074, 0, .100), (-.125, 0, .108), (-.130, 0, .065), (-.080, 0, .035)], .007, A if n != 0 else OAK, 7)


# ------------------------------------------------------------------ paper
PAPERS = ["#c8402c", "#23407a", "#d8a83a", "#e6dfd0", "#2f7a5a", "#d88a9a", "#1f2226", "#8ab0c0", "#a8683a", "#e07a3a"]


def rolled(k, a, b, r, i):
    """a roll of paper from a to b: a colour with bands or spots of another"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    c, e = PAPERS[i % 10], PAPERS[(i * 3 + 4) % 10]
    k.tube([a, b], r, Mat("paper", c, .7, wear=0, dirt=.05), 14, simplify=False), k.tube([b - d * .0005, b + d * .001], r * .45, KRAFT, 10)
    if i % 3 != 2:
        for t in np.linspace(.06, .94, 9 if i % 3 else 5):
            k.tube([a + d * (t - .012), a + d * (t + .012 * (1 + i % 2))], r * 1.012, Mat("paper", e, .7, wear=0, dirt=.05), 14, caps=False)


@kind("wrapping_rolls", 4, WIN, "window", scale=(1, 1), budget=6500, coarse=700)
def wrapping_rolls(k):
    """papers for presents: upright in a crate, on rods with their ends hanging down, ribbons on a tower, in a basket"""
    n = k.n
    if n in (0, 3):
        if n == 0:
            for z in (.30, .42, .54):
                for y in (-.17, .17):
                    k.box((0, y, z), (.62, .014, .09), PALE, .002, grain=0)
                for x in (-.31, .31):
                    k.box((x, 0, z), (.014, .354, .09), PALE, .002, grain=1)
            k.box((0, 0, .25), (.62, .34, .016), PALE, .002)
            for s in (-1, 1):
                for t in (-1, 1):
                    k.box((s * .29, t * .15, .29), (.03, .03, .58), PALE, .002, grain=2)
        else:
            for i in range(10):
                k.tube(np.array(circle(.19 + .006 * i, 26, .10 + .045 * i)), .023, Mat("straw", "#b8935a", .9, wear=0, dirt=.15), 6, closed=True, up=(0, 0, 1), flat=1.2)
            k.lathe([(0, .10), (.18, .10)], PALE, 18), k.lathe([(0, 0), (.15, 0), (.17, .08), (0, .08)], WALNUT, 18)
        for i in range(14):
            x, y = (-.24 + .08 * (i % 7), (-.09 + .16 * (i // 7))) if n == 0 else (.13 * math.sqrt((i + .5) / 14) * 1.2 * math.cos(i * 2.4), .13 * math.sqrt((i + .5) / 14) * 1.2 * math.sin(i * 2.4))
            h = k.u(.68, .84)
            rolled(k, (x * .92, y * .9, .28), (x * 1.12 + k.u(-.02, .02), y * 1.15 + k.u(-.02, .02), .30 + h), k.u(.018, .026), i + n)
    elif n == 1:
        for s in (-1, 1):
            k.box((s * .42, 0, .80), (.03, .26, 1.60), PALE, .003, grain=2), k.box((s * .42, 0, .02), (.05, .44, .04), PALE, .004)
        for i in range(5):
            z, r = 1.48 - .24 * i, k.u(.040, .055)
            rolled(k, (-.39, 0, z), (.39, 0, z), r, i * 2 + 1), k.tube([(-.42, 0, z), (.42, 0, z)], .009, OAK, 7)
            c, L = PAPERS[(i * 2 + 1) % 10], k.u(.12, .19)
            k.grid(lambda u, v, z=z, r=r, L=L: np.column_stack([(u - .5) * .775, -r - .002 - .02 * v * v, z - L * v]), 6, 4, Mat("paper", c, .7, wear=0, dirt=.05), thick=.0008)
    else:
        k.lathe(fillet([(0, 0), (.20, 0), (.20, .03), (.02, .04), (.02, 1.45), (0, 1.47)], .006), BRASS, 24)
        for j in range(5):
            z = .56 + .19 * j
            k.lathe([(0, z - .012), (.185 - .012 * j, z - .012), (.185 - .012 * j, z), (0, z)], PALE, 26)
            for i in range(9 - j % 2):
                a = i * TAU / (9 - j % 2) + j * .4
                with k.at(*((.135 - .010 * j) * np.array([math.cos(a), math.sin(a)])), z):
                    w = [.05, .035, .065][(i + j) % 3]
                    k.lathe([(0, 0), (.042, 0), (.042, .003), (.036, .004), (.036, w), (.042, w + .001), (.042, w + .004), (0, w + .004)], glaze(PAPERS[(i * 3 + j) % 10], .3), 12, least=7)
                    if i % 3 == 0:
                        k.tube([(.036, 0, w * .5), (.050, .01, w * .3), (.052, .02, -.06)], .008, glaze(PAPERS[(i * 3 + j) % 10], .3), 4, flat=.12, up=(0, 0, 1))


@kind("paper_birds", 3, WIN, "window", scale=(1, 1), budget=5500, coarse=700)
def paper_birds(k):
    """cranes folded from paper on a bare branch, on threads under a hoop; and a heron as tall as a child, folded from one sheet"""
    n = k.n
    g = np.random.default_rng(n + 5)
    sheet = lambda c: Mat("paper", c, .75, wear=0, dirt=.03, cut=False)  # noqa: E731

    def tri(P, c):
        P = np.asarray(P, float)
        for i in range(len(P) // 3):
            k.add(P[i * 3:i * 3 + 3], [[0, 1, 2]], sheet(lin(c) * k.u(.86, 1.08)), solid=False), k.add(P[i * 3:i * 3 + 3][::-1], [[0, 1, 2]], sheet(lin(c) * k.u(.80, 1.0)), solid=False)

    def crane(p, s, rz, c, flap=.55):
        with k.at(*p, rz=rz, s_=s):
            b, t = (0, 0, -.25), (0, 0, .18)
            for q in (-1, 1):
                w = (q * 1.0, .02, .18 + flap)
                tri([(.0, -.30, .02), b, w, (0, .30, .02), w, b, (0, -.30, .02), w, (0, .30, .02)], c)
            tri([(0, -.30, .02), b, (0, -.85, .62), (0, .30, .02), (0, .85, .60), b, (0, -.85, .62), (0, -.74, .50), (0, -1.05, .46)], c), tri([(-.06, 0, -.02), (.06, 0, -.02), t], c)
    if n == 0:
        k.lathe(fillet([(0, .02), (.07, .02), (.10, .20), (.045, .42), (.055, .46), (.045, .46), (0, .40)], .01), glaze("#2a3a4a", .2), 26, c=(0, 0, .30)), table(k, .46, .40, .32, WALNUT)
        tips = []
        for i in range(5):
            a, L = i * 1.3 + .4, g.uniform(.55, .80)
            P = spline([(0, 0, .70), (.10 * math.cos(a), .06 * math.sin(a), .92), (.30 * math.cos(a), .16 * math.sin(a), .80 + .62 * L), (.42 * math.cos(a + .2), .22 * math.sin(a), .86 + L)], 5)
            k.tube(P, np.linspace(.010, .003, len(P)), Mat("wood_grey", "#5a4a3a", .9, wear=0), 6)
            for j in (6, 10, 14):
                q = P[min(j, len(P) - 1)]
                e = q + np.array([.12 * math.cos(a + (j - 9) * .5), .08 * math.sin(a + j), .06])
                k.tube([q, e], [.004, .002], Mat("wood_grey", "#5a4a3a", .9, wear=0), 4), tips.append(e)
            tips.append(P[-1])
        for i, p in enumerate(tips):
            L = g.uniform(.04, .14)
            k.tube([p, p - [0, 0, L]], .0008, ROPE, 3, caps=False), crane(p - [0, 0, L + .015], .060, g.uniform(0, 360), PAPERS[[0, 3, 1, 3, 2, 5, 7, 3][i % 8]], .35)
    elif n == 1:
        k.lathe(fillet([(0, 0), (.17, 0), (.17, .02), (.012, .035), (.012, 1.60), (0, 1.61)], .005), BLACK, 22), k.tube([(0, 0, 1.58), (0, 0, 1.60)], .02, BRASS, 8)
        ring(k, .30, 1.56, .008, OAK, 34)
        for a in (0, TAU / 4):
            k.tube([(.30 * math.cos(a), .30 * math.sin(a), 1.56), (-.30 * math.cos(a), -.30 * math.sin(a), 1.56)], .005, OAK, 5)
        for i in range(11):
            a, r = i * TAU / 11, .30 if i % 2 else .20
            x, y, L = r * math.cos(a), r * math.sin(a), g.uniform(.55, .95)
            k.tube([(x, y, 1.56), (x, y, 1.56 - L)], .0008, ROPE, 3, caps=False)
            for j in range(4):
                crane((x, y, 1.56 - L * (j + 1) / 4), .062, g.uniform(0, 360), PAPERS[(i + j * (1 + i % 3)) % 10], .25)
    else:
        c = "#e9e6dc"
        k.box((0, 0, .27), (.44, .44, .54), paint("#2a4a4a"), .006)
        with k.at(0, 0, .54):
            for s in (-1, 1):
                k.tube([(s * .05, .02, 0), (s * .045, .05, .28), (s * .03, .02, .52)], .007, BLACK, 5), k.box((s * .05, -.02, .004), (.05, .12, .006), BLACK, .001)
            T, B, F, U = (0, .34, .50), (0, .02, .46), (0, -.20, .72), (0, .10, .76)      # tail, belly, breast, back
            for s in (-1, 1):
                W = (s * .13, .06, .60)
                tri([T, B, W, B, F, W, F, U, W, U, T, W], c), tri([(s * .135, -.06, .66), (s * .150, .10, .58), (s * .05, .42, .44), (s * .135, -.06, .66), (s * .05, .42, .44), (s * .10, .10, .72)], "#a8b4bc")
                N = [(0, -.20, .72), (0, -.10, .92), (0, -.24, 1.06), (0, -.20, 1.16)]
                for a, b, w0, w1 in zip(N, N[1:], (.05, .035, .028), (.035, .028, .035)):
                    a, b = np.array(a), np.array(b)
                    tri([a + [0, -w0, 0], b + [0, -w1, 0], a + [s * w0 * .7, 0, 0], b + [0, -w1, 0], b + [s * w1 * .7, 0, 0], a + [s * w0 * .7, 0, 0], a + [s * w0 * .7, 0, 0], b + [s * w1 * .7, 0, 0], a + [0, w0, 0], b + [s * w1 * .7, 0, 0], b + [0, w1, 0], a + [0, w0, 0]], c)
                tri([(0, -.235, 1.16), (s * .025, -.20, 1.165), (0, -.20, 1.21), (0, -.235, 1.16), (0, -.20, 1.21), (0, -.27, 1.18), (s * .025, -.20, 1.165), (0, -.14, 1.17), (0, -.20, 1.21)], c)
                tri([(0, -.255, 1.185), (s * .012, -.25, 1.165), (0, -.45, 1.15)], "#d8a02a"), tri([(s * .012, -.18, 1.195), (s * .006, -.02, 1.22), (0, -.16, 1.215)], "#2a3a4a")


# ------------------------------------------------------------------ toys
def beast(k, sort, c, s):
    """a stuffed animal that sits, its seat at z = 0, looking to -y"""
    m, pale, near = felt(c), felt(lin(c) * .45 + lin("#efe6d6") * .55), k.lod == 0
    q = 13 if near else 6
    with k.at(s_=s):
        with k.at(0, .01, .115, rx=-6):
            k.lathe([(.0, -.115), (.075, -.10), (.098, -.03), (.085, .05), (.05, .10), (0, .115)], m, q, sharp=180)
        ball(k, (0, -.040, .100), .068, pale, q, sy=.92, sz=1.05)
        h = .285
        ball(k, (0, -.012, h), .078, m, q, sy=.94, sz=.92)
        if sort == "duck":
            ball(k, (0, -.09, h - .015), .030, felt("#e08a2a"), 10, sz=.45)
        elif sort == "elephant":
            k.tube(spline([(0, -.070, h - .01), (0, -.115, h - .05), (0, -.120, h - .11), (0, -.150, h - .13)], 3), [.030, .028, .026, .024, .023, .021, .020, .020, .019, .018][:len(spline([(0, 0, 0)] * 4, 3))], m, 9)
        else:
            ball(k, (0, -.080, h - .022), .036, pale, 11, sy=.8, sz=.8), ball(k, (0, -.108, h - .010), .011, BLACK, 7)
        for t in (-1, 1):
            ball(k, (t * .029, -.078, h + .018), .0085, glaze("#0d0c0c", .05), 7)
            if sort == "rabbit":
                ball(k, (t * .040, .012, h + .130), .024, m, 9, sy=.55, sz=3.6), ball(k, (t * .040, .002, h + .130), .015, pale, 8, sy=.45, sz=4.4)
            elif sort == "elephant":
                ball(k, (t * .112, .018, h + .002), .062, m, 13, sy=.20, sz=1.15), ball(k, (t * .114, .010, h + .002), .046, pale, 12, sy=.20, sz=1.15)
            elif sort != "duck":
                ball(k, (t * .058, .0, h + .062), .028, m, 10, sy=.5), ball(k, (t * .058, -.012, h + .062), .018, pale, 8, sy=.3)
            k.tube([(t * .070, -.01, .185), (t * .115, -.045, .135), (t * .105, -.085, .095)], [.028, .027, .030], m, 9), k.tube([(t * .050, -.03, .035), (t * .080, -.110, .034), (t * .088, -.150, .040)], [.036, .034, .036], m, 9), ball(k, (t * .090, -.175, .044), .030, pale, 9, sy=.45)
        if sort == "bear":      # a bow
            for t in (-1, 1):
                k.pillow((t * .028, -.066, .205), (.045, .014, .032), glaze(["#a8242a", "#23407a", "#d8a83a"][k.n % 3], .5), .006, (2, 1, 2))


@kind("plush_pile", 5, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def plush_pile(k):
    """bears, rabbits, an elephant, ducks on a bench or a pile of boxes"""
    n = k.n
    S = [[("bear", "#9a6a3c", 1.5, -.02, .06, 0), ("bear", "#c9a878", 1.0, -.31, -.02, 12), ("rabbit", "#d8cfc0", 1.0, .30, 0, -14)], [("rabbit", "#b8b0a8", 1.3, -.18, .04, 8), ("rabbit", "#e6dccc", 1.0, .16, .02, -10), ("rabbit", "#c89a8a", .8, .38, -.04, -22)],
         [("elephant", "#8a94a0", 1.45, .10, .05, -8), ("bear", "#5a3a26", .9, -.30, 0, 16), ("duck", "#e8c23a", .8, .40, -.05, -15)], [("bear", "#e6dfd0", 1.1, -.30, .02, 10), ("bear", "#6a4a34", 1.3, .03, .06, 0), ("bear", "#b0522a", .9, .34, -.02, -16)],
         [("duck", "#e8c23a", 1.2, -.24, .03, 10), ("elephant", "#c8a0a8", 1.0, .08, .03, 0), ("rabbit", "#7a8a9a", 1.0, .36, 0, -16)]][n]
    if n % 2 == 0:
        table(k, 1.02, .42, .50, PALE)
    else:
        for i, (x, w, h, c) in enumerate(((-.27, .48, .50, "#c8402c"), (.25, .52, .50, "#2a6a8a"))):
            k.box((x, 0, h / 2), (w, .42, h), Mat("paper", c, .6, wear=0, dirt=.05), .003), k.box((x, -.2105, h / 2), (.05, .002, h), Mat("canvas", "#ece6d8", .5, wear=0), 0), k.box((x, 0, h + .001), (.05, .42, .002), Mat("canvas", "#ece6d8", .5, wear=0), 0)
    for sort, c, s, x, y, rz in S:
        with k.at(x, y, .50, rz=rz):
            beast(k, sort, c, s)


@kind("train_set", 3, WIN, "window", scale=(1, 1), budget=7500, coarse=800)
def train_set(k):
    """a wooden railway on a low table: a loop with a train, a bridge, trees and houses"""
    n = k.n
    k.box((0, 0, .57), (1.12, .74, .03), paint(k.each(["#6a9a6a", "#7ab0c0", "#c9b48a"]), .7), .005)
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * .51, t * .32, .28), (.05, .05, .56), PALE, .004, grain=2)
        k.box((0, s * .37, .592), (1.12, .02, .05), PALE, .003, grain=0), k.box((s * .56, 0, .592), (.02, .76, .05), PALE, .003, grain=1)
    Q = np.array([((.36 + (.07 if n == 1 else 0) * math.sin(2 * a)) * math.cos(a) * 1.18, (.25 + .03 * math.sin(3 * a) * (n == 2)) * math.sin(a), .586 + (.09 * max(0, math.sin(a)) ** 3 if n != 1 else 0)) for a in np.linspace(0, TAU, 40, endpoint=False)])
    k.tube(Q + [0, 0, .006], .024, PALE, 4, closed=True, up=(0, 0, 1), flat=.5, simplify=False)
    d = np.roll(Q, -1, 0) - np.roll(Q, 1, 0)
    e = np.cross(d, [0, 0, 1])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    for s in (-1, 1):
        k.tube(Q + e * s * .010 + [0, 0, .0125], .0028, WALNUT, 3, closed=True, up=(0, 0, 1), simplify=False)
    if n != 1:
        for i in (7, 13):
            k.box(Q[i] * [1, 1, 0] + [0, 0, .586 + (Q[i][2] - .586) / 2], (.03, .06, max(.01, Q[i][2] - .586)), paint("#c8402c"), .003)
    cs = [["#a8242a", "#d8a83a", "#2a6a8a", "#3a7a4a"], ["#23407a", "#c8402c", "#d8a83a", "#e6dfd0"], ["#1f2226", "#8a5a34", "#8a5a34", "#a8242a"]][n]
    for j in range(5):
        i = 27 + j * 2
        a = math.degrees(math.atan2(d[i % 40][1], d[i % 40][0]))
        with k.at(*(Q[i % 40] + [0, 0, .018]), rz=a):
            c = paint(cs[j % 4])
            for t in (-1, 1):
                for s in (-1, 1):
                    with k.at(t * .022, s * .017, .010, rx=90):
                        k.lathe([(0, -.004), (.010, -.004), (.010, .004), (0, .004)], WALNUT, 9)
            k.box((0, 0, .018), (.078, .030, .012), PALE, .002)
            if j == 0:      # the engine is behind: the loop runs that way
                k.tube([(-.035, 0, .038), (.020, 0, .038)], .013, c, 11), k.box((.026, 0, .044), (.024, .032, .044), c, .003), k.box((.026, 0, .068), (.032, .038, .005), PALE, .001), k.lathe([(0, .045), (.004, .045), (.007, .068), (0, .068)], BLACK, 8, c=(-.024, 0, 0))
            else:
                k.box((0, 0, .036 if j % 2 else .030), (.070, .032, .026 if j % 2 else .014), c, .003)
                if j % 2 == 0:
                    for q in range(3):
                        k.tube([(-.030, -.009 + .009 * q, .042), (.030, -.009 + .009 * q, .042)], .005, PALE, 6)
    for x, y, h in ((-.47, .28, .11), (-.38, .31, .08), (.46, -.28, .10), (.02, .04, .10), (-.08, -.05, .075), (.48, .28, .12)):
        k.lathe([(.006, .586), (.006, .61), (.030, .61), (0, .61 + h)], paint(["#2f6a3a", "#4a8a3a"][int(x * 100) % 2]), 9, c=(x, y, 0))
    for x, y, c in ((.13, .06, "#e6dfd0"), (.22, -.02, "#d8a83a"), (-.20, .03, "#a8c0c8")):
        k.box((x, y, .610), (.06, .05, .048), paint(c), .002), k.loft([[(x - .036, y - .030, .634), (x + .036, y - .030, .634), (x + .036, y + .030, .634), (x - .036, y + .030, .634)], [(x - .036, y - .001, .664), (x + .036, y - .001, .664), (x + .036, y + .001, .664), (x - .036, y + .001, .664)]], paint("#a8402c"))


@kind("block_tower", 3, WIN, "window", scale=(1, 1), budget=5500, coarse=700)
def block_tower(k):
    """a castle of wooden blocks; rings on a stick, beads on wires and a stack of cups; a run for marbles"""
    n = k.n
    C = ["#c8402c", "#d8a83a", "#2a6a8a", "#3a7a4a", "#c9a878", "#d8c4a0", "#d8c4a0"]
    table(k, .92, .46, .50, PALE)
    g = np.random.default_rng(n + 2)
    m = lambda i: paint(C[i % 7], .5) if i % 7 < 4 else Mat("wood", C[i % 7], .6, wear=.05, dirt=.05)  # noqa: E731
    if n == 0:
        u, z = .055, .50
        lay = [[(x, 0, 1, 1) for x in range(-6, 7) if x not in (-1, 0, 1)], [(x, 0, 1, 1) for x in (-6, -5, -3, -2, 2, 3, 5, 6)], [(-5.5, 0, 2, 1), (-2.5, 0, 2, 1), (2.5, 0, 2, 1), (5.5, 0, 2, 1), (0, 0, 3.4, 1)], [(-5.5, 0, 1, 1), (-1.5, 0, 1, 1), (1.5, 0, 1, 1), (5.5, 0, 1, 1), (0, 0, 1, 1)], [(-5.5, 0, 1, 1), (5.5, 0, 1, 1), (0, 0, 4, 1)], [(0, 0, 1, 1)], [(0, 0, 1, 1)]]
        for j, row in enumerate(lay):
            for i, (x, y, w, _) in enumerate(row):
                k.box((x * u + g.uniform(-.002, .002), .03 + g.uniform(-.003, .003), z + u * (j + .5)), (w * u - .002, u, u - .001), m(i * 3 + j * 2), .003)
        for x, j in ((-5.5, 5), (5.5, 5), (0, 7)):
            k.lathe([(0, z + u * j), (.034, z + u * j), (0, z + u * j + .07)], paint("#a8242a"), 20, c=(x * u, .03, 0))
        for i in range(5):
            k.box((-.32 + .16 * i, -.14 - .03 * (i % 2), z + .027), (.054, .054, .054), m(i + 1), .003, rot=0) if i % 2 else k.lathe(fillet([(0, z), (.026, z), (.026, z + .07), (0, z + .07)], .003), m(i), 18, c=(-.32 + .16 * i, -.14, 0))
    elif n == 1:
        k.lathe(fillet([(0, .50), (.10, .50), (.10, .52), (.012, .53), (.012, .83), (0, .84)], .004), PALE, 26, c=(-.28, 0, 0))
        for i in range(7):
            r = .088 - .008 * i
            k.lathe([(r - .032, .530 + .037 * i), (r - .010, .530 + .037 * i), (r, .5485 + .037 * i), (r - .010, .567 + .037 * i), (r - .032, .567 + .037 * i)], paint(["#a8242a", "#d8702a", "#d8b03a", "#3a7a4a", "#2a6a8a", "#2a3a7a", "#7a3a7a"][i]), 24, c=(-.28, 0, 0), sharp=180)
        k.box((.06, .04, .515), (.32, .20, .03), PALE, .004)
        for j, (c, P) in enumerate((("#c8402c", [(-.08, -.03, .53), (-.08, -.03, .74), (.02, .02, .80), (.06, .06, .66), (.18, .08, .72), (.19, .08, .53)]), ("#2a6a8a", [(-.06, .09, .53), (-.04, .09, .68), (.05, .03, .62), (.12, -.02, .84), (.18, -.02, .70), (.18, -.02, .53)]))):
            P = spline(P, 8)
            k.tube(P, .0035, paint(c), 6)
            for i in range(6):
                q = P[3 + i * 2 + 12 * (i > 3)]
                ball(k, q, .014, paint(C[(i + j) % 4]), 10)
        for i in range(6):
            r = .052 - .0055 * i
            k.lathe([(0, .50 + .052 * i), (r * .9, .50 + .052 * i), (r, .55 + .052 * i), (r * .9, .55 + .052 * i)], glaze(["#7ab0b8", "#d88a9a", "#d8b03a", "#8ab07a", "#a890c0", "#e0a07a"][i], .3), 20, c=(.34, -.02, 0))
    else:
        for i in range(5):
            z0, z1, s = 1.16 - .125 * i, 1.10 - .125 * i, -1 if i % 2 else 1
            for y in (-.022, .022):
                k.beam((-s * .27, y, z0), (s * .27, y, z1), .012, .034, m(i), (0, 1, 0))
            k.beam((-s * .27, 0, z0 - .012), (s * .27, 0, z1 - .012), .044, .006, PALE)
            ball(k, (s * (-.18 + .09 * i), 0, z0 - (.06 * (.09 * i + .09) / .54) + .008), .013, glaze(["#c8402c", "#2a6a8a", "#d8b03a", "#3a8a5a", "#8a3a7a"][i], .05), 10)
        for s in (-1, 1):
            k.box((s * .29, 0, .85), (.03, .06, .70), PALE, .004, grain=2)
        k.box((0, 0, .515), (.70, .22, .03), PALE, .004, grain=0), k.lathe([(.05, .53), (.07, .56), (.066, .56), (.046, .535), (0, .535)], paint("#2a6a8a"), 22, c=(.0, -.05, 0))


@kind("dolls_house", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def dolls_house(k):
    """a house with its front taken off: two floors and an attic, papers on the walls, beds and tables the size of a thumb"""
    n = k.n
    W, D, F = .72, .30, .245
    wall, roof = [("#e6dcc8", "#7a3a2e"), ("#8fb0b8", "#4a5058"), ("#d8a0a0", "#5a4a44"), ("#d8c46a", "#3a5a4a")][n]
    P = [["#b8c4a8", "#d8b0a0", "#a8b8cc", "#e0d0a0", "#c8a8b8"], ["#d8c8a0", "#a0b8a8", "#c88a7a", "#b0a8c8", "#e0d8c8"]][n % 2]
    table(k, .84, .40, .46, OAK if n % 2 else WALNUT)
    with k.at(0, 0, .46):
        M = paint(wall, .5)
        k.box((0, 0, .012), (W + .04, D + .04, .024), M, .002), k.box((0, D / 2, F + .02), (W, .010, 2 * F + .02), M, .001)
        for s in (-1, 1):
            k.box((s * W / 2, 0, F + .02), (.012, D, 2 * F + .02), M, .001)
            for j in range(2):
                k.box((s * (W / 2 + .007), 0, .13 + F * j), (.004, .10, .11), paint("#ece8dc"), .001), k.box((s * (W / 2 + .010), 0, .13 + F * j), (.003, .082, .092), glaze("#22303a", .06), 0)
        for j in (1, 2):
            k.box((0, 0, .024 + F * j), (W, D, .010), PALE, .001, grain=0)
        k.box((-.05, 0, .024 + F / 2), (.008, D, F), M, 0), k.box((.10, 0, .024 + F * 1.5), (.008, D, F), M, 0)
        rooms = [(-W / 2 + .006, -.054, 0), (-.046, W / 2 - .006, 0), (-W / 2 + .006, .096, 1), (.104, W / 2 - .006, 1)]
        for i, (a, b, j) in enumerate(rooms):
            z = .029 + F * j
            k.box(((a + b) / 2, D / 2 - .0060, z + F / 2 - .006), (b - a, .002, F - .012), Mat("paper", P[i], .9, wear=0, dirt=0), 0)
            for q in range(int((b - a) / .022)):
                k.box((a + .012 + q * .022, D / 2 - .0072, z + F / 2 - .006), (.004, .0008, F - .012), Mat("paper", lin(P[i]) * 1.25, .9, wear=0, dirt=0), 0, detail=True)
            k.box(((a + b) / 2, .02, z + .001), ((b - a) * .7, D * .55, .002), Mat("rug", ["#a8402c", "#2a4a6a", "#7a8a5a", "#c89a4a"][i], 1, wear=0, dirt=0, cut=False), 0)
        # below: the kitchen and the room with the table; above: the bed and the bath
        k.box((-.27, .09, .075), (.12, .08, .09), paint("#d9d4c8"), .003), k.box((-.27, .048, .072), (.07, .002, .05), BLACK, 0), k.box((-.14, .10, .10), (.07, .07, .14), paint("#7ab0a8"), .008)
        k.lathe([(0, .092), (.055, .092), (.055, .098), (0, .098)], WALNUT, 18, c=(.13, .01, 0)), k.tube([(.13, .01, .03), (.13, .01, .092)], .006, WALNUT, 7)
        for t in (-1, 1):
            k.box((.13 + t * .075, .01, .052), (.032, .032, .006), WALNUT, .001), k.box((.13 + t * .092, .01, .078), (.005, .032, .05), WALNUT, .001)
            for e in (-1, 1):
                k.box((.13 + t * .075 + e * .012, .01, .040), (.004, .030, .024), WALNUT, 0)
        k.lathe([(0, .098), (.010, .098), (.014, .112), (0, .112)], glaze("#2a5a8a"), 10, c=(.13, .01, 0)), ball(k, (.13, .01, .120), .012, felt("#c8402c"), 7)
        z = .034 + F
        k.box((-.22, .05, z + .030), (.13, .17, .030), WALNUT, .003), k.pillow((-.22, .04, z + .050), (.125, .15, .022), felt(["#c8d0d8", "#d8a83a", "#a8b88a", "#d88a7a"][n]), .008, (4, 5, 1), noise=.004), k.pillow((-.22, .115, z + .062), (.09, .035, .016), WHITE, .006, (3, 2, 1)), k.box((-.22, .140, z + .055), (.13, .008, .09), WALNUT, .003)
        k.box((-.02, .11, z + .05), (.09, .05, .10), OAK, .002), k.loft([np.column_stack([rrect(.15 * s, .07 * s, .03, 3, .24, .06), np.full(16, z + h)]) for s, h in ((.8, .006), (1, .05), (1.02, .055), (.92, .055), (.75, .015))], WHITE, sharp=50)
        # the roof, its front open too
        h = .024 + 2 * F + .005
        for s in (-1, 1):
            k.loft([[(s * (W / 2 + .04), y, h - .022), (s * (W / 2 + .04), y, h - .010), (0, y, h + .272), (0, y, h + .256)] for y in (-D / 2 - .03, D / 2 + .03)], paint(roof, .7), sharp=30)
        k.add([(-W / 2, D / 2 - .01, h), (W / 2, D / 2 - .01, h), (0, D / 2 - .01, h + .25)], [[0, 1, 2]], Mat("paper", P[4], .9, wear=0, dirt=0), solid=False)
        k.box((.20, .05, h + .19), (.055, .055, .16), Mat("terracotta", "#9a5a40", .9, wear=0), .003), k.box((-.05, .06, h + .035), (.10, .07, .06), Mat("leather", "#6a4a30", .6, wear=.1), .006), ball(k, (.10, .03, h + .028), .024, paint("#c8402c"), 10)
        for i in range(3):
            k.box((-W / 2 + .05 + .30 * i, -D / 2 - .03, .012), (.04, .02, .03), paint("#3a7a4a"), .008)


@kind("rocking_horse", 3, WIN, "window", scale=(1, 1), budget=7000, coarse=700)
def rocking_horse(k):
    """a horse of painted wood on rockers: a grey with spots, a bay on a frame, one of plain planks"""
    n = k.n
    if n < 2:
        base, dark = [(lin("#c9cbc8"), lin("#6a7078")), (lin("#7a4424"), lin("#1f1612"))][n]
        z0 = .20
        J = [((-.0, -.20, z0 + .50), (0, .20, z0 + .50), .125, .135), ((0, -.24, z0 + .56), (0, -.40, z0 + .80), .095, .062), ((0, -.40, z0 + .82), (0, -.56, z0 + .72), .062, .036), ((0, -.40, z0 + .82), (0, -.46, z0 + .79), .066, .055)]
        for s in (-1, 1):
            J += [((s * .070, -.22, z0 + .44), (s * .115, -.40, z0 + .24), .055, .034), ((s * .115, -.40, z0 + .24), (s * .125, -.46, z0 + .02), .034, .026), ((s * .075, .20, z0 + .44), (s * .120, .30, z0 + .26), .070, .036), ((s * .120, .30, z0 + .26), (s * .125, .44, z0 + .02), .034, .026)]

        def coat(V):
            g = vnoise(V, .035, 5, 1)
            low = np.clip((z0 + .22 - V[:, 2]) * 9, 0, 1)[:, None] * .8
            spots = (np.clip((g - .64) * 14, 0, 1) * (V[:, 1] > -.25))[:, None] * (.75 if n == 0 else 0)
            w = np.clip(low + spots, 0, 1)
            return base * (1 - w) + dark * w
        flesh(k, J, Mat("paint", "#ffffff", .35, wear=.1, dirt=.1), coat, cell=.025, melt=.03, seed=n)
        for s in (-1, 1):
            k.lathe([(0, 0), (.016, .02), (0, .065)], Mat("paint", base * .8, .4), 8, c=(s * .034, -.40, z0 + .865)), ball(k, (s * .052, -.475, z0 + .80), .010, glaze("#0c0b0a", .05), 8)
            R = np.array([(s * .13, 1.35 * math.sin(a), 1.35 * (1 - math.cos(a)) + .02) for a in np.linspace(-.42, .42, 13)])
            k.tube(R, .022, paint(["#2f5a3a", "#8a2a2a"][n]), 4, simplify=False, flat=1.8), k.box((s * .127, -.46, .175), (.05, .09, .10), WALNUT, .005) if n else k.box((s * .127, -.46, .20), (.04, .06, .06), WALNUT, .005), k.box((s * .127, .44, .17), (.045, .08, .12), WALNUT, .005)
            k.tube([(s * .145, -.02, z0 + .42), (s * .150, -.03, z0 + .28)], .006, Mat("leather", "#3a2416", .6), 5), ring(k, .022, z0 + .26, .004, CHROME, 10, (s * .15, -.03))
        for y in (-.30, .28):
            k.tube([(-.13, y, .085), (.13, y, .085)], .014, WALNUT, 7)
        M = Mat("canvas", ["#e8e4da", "#17120f"][n], .9, wear=0)
        for i in range(24):      # mane and tail
            t = i / 23
            p = np.array([0, -.27 - .15 * t, z0 + .68 + .21 * t])
            s = 1 if i % 2 else -1
            k.tube([p, p + [s * .055, .03, -.02], p + [s * .085, .045, -.11 - .03 * math.sin(i)]], [.011, .010, .003], M, 5)
        for i in range(12):
            a = i * 2.4
            k.tube(spline([(0, .33, z0 + .54), (.02 * math.cos(a), .43, z0 + .53), (.04 * math.cos(a), .50 + .02 * math.sin(a), z0 + .34), (.03 * math.cos(a), .49 + .03 * math.sin(a), z0 + .16)], 3), [.012, .013, .013, .013, .012, .012, .010, .008, .006, .003], M, 5)
        k.pillow((0, .02, z0 + .635), (.23, .30, .05), Mat("leather", "#7a2a22", .5, wear=.1), .024, (7, 7, 2), puff=.01)
        for y, z in ((-.12, .67), (.16, .665)):
            k.pillow((0, y, z0 + z), (.17, .05, .05), Mat("leather", "#5a1f1a", .5, wear=.1), .022, (5, 2, 2))
        k.tube(spline([(-.045, -.505, z0 + .765), (-.085, -.40, z0 + .66), (-.080, -.29, z0 + .64), (0, -.215, z0 + .70), (.080, -.29, z0 + .64), (.085, -.40, z0 + .66), (.045, -.505, z0 + .765)], 4), .005, Mat("leather", "#3a2416", .6), 5)
        k.tube([(0, -.505, z0 + .80), (.05, -.50, z0 + .76), (0, -.50, z0 + .705), (-.05, -.50, z0 + .76)], .005, Mat("leather", "#3a2416", .6), 5, closed=True, up=(0, 1, 0))
    else:
        for s in (-1, 1):
            R = np.array([(s * .14, 1.25 * math.sin(b), 1.25 * (1 - math.cos(b)) + .022) for b in np.linspace(-.42, .42, 12)])
            k.tube(R, .022, PALE, 4, simplify=False, flat=1.8), k.beam((s * .14, -.30, .08), (s * .10, -.18, .46), .06, .025, PALE, (1, 0, 0)), k.beam((s * .14, .30, .08), (s * .10, .20, .46), .06, .025, PALE, (1, 0, 0))
        k.box((0, .02, .47), (.24, .52, .035), PALE, .008, grain=1), k.box((0, .27, .60), (.24, .025, .24), PALE, .01, grain=0)
        H = [(-.14, .40), (-.02, .42), (.0, .62), (.10, .78), (.06, .90), (-.06, .97), (-.12, .94), (-.30, .82), (-.33, .74), (-.28, .70), (-.18, .74), (-.15, .62)]
        with k.frame(np.array([[0, 0, 1., -.016], [1, 0, 0, -.22], [0, 1, 0, 0], [0, 0, 0, 1]])):
            k.prism(fillet(H, .02, closed=True), 0, .032, PALE, .005)
        for s in (-1, 1):
            ball(k, (s * .018, -.36, .87), .011, BLACK, 8)
        k.tube([(-.16, -.20, .68), (.16, -.20, .68)], .014, paint("#c8402c"), 9)
        for i in range(22):
            t, e = i / 21, 1 if i % 2 else -1
            p = np.array([0, -.150 + .055 * t, .955 - .30 * t])
            k.tube(spline([p, p + [e * .022, .035, .012], p + [e * .042, .040, -.045], p + [e * .046, .030, -.115]], 3), .0085, Mat("canvas", "#c89a5a", .95, wear=0), 5)


# ------------------------------------------------------------------ keys, nails, rope
@kind("key_board", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=700)
def key_board(k):
    """a board of blank keys on hooks; padlocks in rows; a key as long as an arm with small ones round it"""
    n = k.n
    W, H, z0 = .84, .92, .58
    for s in (-1, 1):
        k.beam((s * .30, .02, 0), (s * .30, .08, z0 + H), .04, .025, OAK, (0, 1, 0)), k.beam((s * .30, .36, 0), (s * .30, .10, z0 + H * .7), .035, .022, OAK, (0, 1, 0))
    with k.at(0, .012, z0, rx=-2.3):
        k.box((0, 0, H / 2), (W, .018, H), paint(["#e0dccf", "#2a3a4a", "#1f4a3a"][n], .6), .003)
        for s in (-1, 1):
            k.box((s * W / 2, -.004, H / 2), (.022, .034, H + .02), WALNUT, .003, grain=2), k.box((0, -.004, H / 2 + s * H / 2), (W + .022, .034, .022), WALNUT, .003, grain=0)
        words(k, ["KEYS CUT WHILE YOU WAIT", "LOCKS", "LOCKED OUT?"][n], "ArchivoBlack", .044, ["#a8242a", "#e0c46a", "#e6dfc8"][n], 0, -.0100, H - .055, [.70, .22, .42][n])
        Y = [Mat("steel", "#c9a24a", .25, wear=.1, dirt=.1), Mat("steel", "#c4c7c8", .25, wear=.1, dirt=.1), Mat("steel", "#3a62a8", .3, wear=.1, dirt=.1), Mat("steel", "#a8323a", .3, wear=.1, dirt=.1), Mat("steel", "#c9a24a", .25, wear=.1, dirt=.1)]

        def key(x, z, m, s=1.0, i=0):
            with k.at(x, -.016 - .003 * (i % 3), z, rx=90, rz=0):
                k.prism([(q[0] * s, q[1] * s) for q in ([(.0118 * math.cos(a), .0118 * math.sin(a) - .014) for a in np.linspace(.35, TAU - .35, 9) + math.pi / 2 + math.pi] if i % 2 else [(-.011, -.004), (.011, -.004), (.011, -.024), (.004, -.028), (-.004, -.028), (-.011, -.024)])], 0, .0022 * s, m, 0)
                k.box((0, -.041 * s, .0011 * s), (.0062 * s, .034 * s, .002 * s), m, 0)
        if n in (0, 2):
            for j in range(8 if n == 0 else 3):
                for i in range(16 if n == 0 else 12):
                    x, z = -W / 2 + .055 + i * (W - .11) / (15 if n == 0 else 11), H - .115 - j * .100 - (.50 if n == 2 else 0)
                    k.box((x, -.017, z), (.003, .018, .003), CHROME, 0)
                    if (i * 7 + j * 5) % 11 != 3:
                        key(x, z + .004, Y[(j + i // 5) % 5], 1.25, i // 3 + j)
        if n == 2:
            g = Mat("paint", "#c9a02a", .3, .5, wear=.1)
            with k.at(0, -.03, H * .66, rx=90):
                k.tube(np.array(circle(.085, 26, 0, -.24, 0)), .018, g, 8, closed=True, up=(0, 0, 1)), k.tube([(-.155, 0, 0), (.30, 0, 0)], .018, g, 10)
                for x, h in ((.20, .09), (.25, .07), (.29, .10)):
                    k.box((x, -h / 2, 0), (.022, h, .02), g, .002)
        if n == 1:
            for j in range(4):
                for i in range(7 - j % 2):
                    x, z, s = -.34 + .113 * i + .056 * (j % 2), H - .20 - .19 * j, [1.0, 1.25, .8][(i + j) % 3]
                    b = [Y[0], Mat("steel", "#8a8e90", .4, wear=.2), paint("#23262a"), paint("#a8242a")][(i * 3 + j) % 4]
                    k.box((x, -.020, z + .06 * s), (.004, .024, .004), CHROME, 0), k.box((x, -.026, z), (.050 * s, .020 * s, .042 * s), b, .004), k.tube([(x - .016 * s, -.026, z + .018 * s), (x - .016 * s, -.026, z + .045 * s), (x, -.026, z + .060 * s), (x + .016 * s, -.026, z + .045 * s), (x + .016 * s, -.026, z + .018 * s)], .0038 * s, CHROME, 6)
                    k.box((x, -.0365 - .003 * (s > 1), z - .006), (.005, .001, .012), BLACK, 0)


@kind("iron_safe", 4, WIN, "window", scale=(1, 1), budget=5000, coarse=600)
def iron_safe(k):
    """an old safe on wheels, black with gold lines, a dial and a handle; one grey, one green with its door open, a small one on another"""
    n = k.n
    gold = Mat("paint", "#c9a24a", .3, .4, wear=.15, dirt=.1)

    def safe(W, D, H, c, open_=0, name="", feet=True):
        m, z0 = Mat("paint", c, .35, .2, wear=.3, dirt=.25), .09 if feet else 0
        t = .07
        for s in (-1, 1):
            k.box((s * (W / 2 - t / 2), 0, z0 + H / 2), (t, D, H), m, .010), k.box((0, 0, z0 + H / 2 + s * (H / 2 - t / 2)), (W - 2 * t + .01, D, t), m, .006)
        k.box((0, D / 2 - .03, z0 + H / 2), (W - .02, .06, H - .02), m, .004)
        if feet:
            for s in (-1, 1):
                for y in (-1, 1):
                    with k.at(s * (W / 2 - .07), y * (D / 2 - .07), .045, ry=90):
                        k.lathe(fillet([(0, -.022), (.045, -.022), (.045, .022), (0, .022)], .005), BLACK, 16)
                    k.box((s * (W / 2 - .07), y * (D / 2 - .07), .078), (.07, .07, .035), BLACK, .004)
        w, h = W - 2 * t + .03, H - 2 * t + .03
        if open_:
            for j in (.30, .62):
                k.box((0, .02, z0 + t + (H - 2 * t) * j), (W - 2 * t, D - .12, .012), Mat("wood_finish", "#6a3a22", .5), .002)
            for i in range(4):
                k.box((-.12 + .08 * i, -.02, z0 + t + (H - 2 * t) * .30 + .06), (.055, .18, .10), Mat("leather", ["#7a2a22", "#2a3a2a", "#4a3a2a", "#8a6a3a"][i], .6), .003)
            k.box((0, .05, z0 + t + .06), (.24, .16, .10), Mat("wood_finish", "#7a4a2a", .4), .004)
        with k.at(-w / 2, -D / 2 - .004, z0 + H / 2, rz=-open_), k.at(w / 2, 0, 0):
            k.box((0, 0, 0), (w, .06, h), m, .008)
            if open_:
                k.box((0, .034, 0), (w - .09, .02, h - .09), Mat("steel", "#8a8e90", .4, wear=.2, dirt=.2), .004)
            y = -.0315
            for a, b in ((.030, .004), (.042, .0015)):
                for s in (-1, 1):
                    k.box((0, y, s * (h / 2 - a)), (w - 2 * a, .0012, b), gold, 0), k.box((s * (w / 2 - a), y, 0), (b, .0012, h - 2 * a), gold, 0)
            disc(k, .044, CHROME, (.0, y - .012, h * .14), 28, .006), disc(k, .030, BLACK, (0, y - .020, h * .14), 24, .010)
            for i in range(20):
                a = i * TAU / 20
                k.box((.039 * math.cos(a), y - .0165, h * .14 + .039 * math.sin(a)), (.0016, .001, .0016 + .004 * (i % 5 == 0)), BLACK, 0, detail=True)
            hub = (.0, y - .03, -h * .12)
            k.tube([(0, y, -h * .12), hub], .012, CHROME, 10)
            for i in range(3):
                a = i * TAU / 3 + .5
                k.tube([hub, (.075 * math.cos(a), y - .035, -h * .12 + .075 * math.sin(a))], [.009, .006], CHROME, 7), ball(k, (.078 * math.cos(a), y - .035, -h * .12 + .078 * math.sin(a)), .012, CHROME, 9)
            words(k, name, "Oswald", .046, "#c9a24a", 0, y - .0005, h * .33, w * .74)
            for s in (-1, 1):
                k.tube([(-w / 2 - .012, -.01, s * h * .33 - .05), (-w / 2 - .012, -.01, s * h * .33 + .05)], .015, m, 9)
    if n == 0:
        safe(.62, .56, .88, "#1b1c1e", 0, "HOLLISTER & VANE")
    elif n == 1:
        safe(.56, .50, .74, "#6a7072", 0, "BULWARK No. 4")
    elif n == 2:
        safe(.62, .52, .86, "#24382c", 75, "GOLDEN GATEKEEPER")
    else:
        safe(.60, .52, .56, "#3a2a22", 0, "HOLLISTER & VANE")
        with k.at(.03, .0, .65, rz=4):
            safe(.40, .36, .38, "#7a7f80", 0, "BULWARK", False)


@kind("nail_bins", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=800)
def nail_bins(k):
    """nails, screws and hinges by the pound: tilted bins on a stand with scoops and a scale; drawers; hooks and hinges on a card"""
    n = k.n
    g = np.random.default_rng(n + 3)
    tin, col = Mat("galv", "#9a9ea0", .5, wear=.2, dirt=.25), ["#8a8e90", "#b89a4a", "#5a4a3a", "#a8703a", "#c4c7c8", "#3a3c3e"]
    if n < 2:
        for s in (-1, 1):
            k.box((s * .49, .0, .55), (.03, .46, 1.10), OAK if n else paint("#a8322a"), .003, grain=2)
        for j in range(4):
            z = .34 + .21 * j
            with k.at(0, .10 - .07 * (3 - j) * .6, z, rx=24):
                k.box((0, 0, 0), (.94, .24, .008), tin, .001), k.box((0, -.12, .035), (.94, .006, .08), tin, .001)
                for i in range(6):
                    x = -.47 + .94 * i / 5
                    k.box((x, 0, .05), (.005, .24, .10), tin, .001)
                    if i == 5:
                        continue
                    x += .094
                    c = Mat("steel", col[(i + j * 2) % 6], .4, wear=.2, dirt=.2)
                    k.pillow((x, .0, .028), (.176, .22, .05), c.but(tint=c.tint * .45), .02, (5, 5, 1), noise=.012)
                    L = [.05, .034, .07][(i + j) % 3]
                    for q in range(24 if k.lod == 0 else 5):
                        a, p = g.uniform(0, TAU), np.array([x + g.uniform(-.065, .065), g.uniform(-.09, .09), .055 + g.uniform(0, .008)])
                        d = np.array([math.cos(a), math.sin(a), g.uniform(-.25, .25)]) * L / 2
                        k.tube([p - d, p + d], [.0032, .0022], c, 3, simplify=False)
                    k.box((x, -.1240, .038), (.09, .002, .035), Mat("paper", "#ece6d4", .8, wear=0, dirt=.15), 0), k.box((x, -.1254, .040), (.06, .0006, .006), BLACK, 0, detail=True)
        with k.at(.30, .02, 1.02, rx=10, rz=30):
            k.lathe([(.05, 0), (.055, .12), (.052, .12), (.047, .003), (0, .003)], tin, 14, a0=0, a1=200), k.tube([(0, .02, 0), (0, .02, -.10)], .010, PALE, 7)
        k.box((0, .08, 1.11), (1.01, .30, .02), OAK if n else paint("#a8322a"), .003, grain=0)
        if n == 0:      # a scale
            k.box((-.22, .06, 1.17), (.20, .16, .10), paint("#3a5a4a"), .01), k.lathe([(0, 1.235), (.10, 1.24), (.14, 1.265), (.137, 1.265), (.09, 1.246), (0, 1.243)], CHROME, 26, c=(-.22, .06, 0)), disc(k, .040, WHITE, (-.22, -.021, 1.17), 22), k.box((-.215, -.0225, 1.185), (.002, .001, .03), Mat("paint", "#a8242a", .5), 0)
        else:
            for i in range(3):
                k.lathe(fillet([(0, 1.12), (.055, 1.12), (.055, 1.24), (.050, 1.24), (.048, 1.13), (0, 1.13)], .004), tin, 18, c=(-.28 + .20 * i, .07, 0))
                for q in range(9):
                    k.tube([(-.28 + .20 * i + .02 * math.cos(q * 2.4), .07 + .02 * math.sin(q * 2.4), 1.13), (-.28 + .20 * i + .05 * math.cos(q * 2.4), .07 + .05 * math.sin(q * 2.4), 1.30 + .02 * (q % 3))], .003, Mat("steel", col[(i * 2) % 6], .4), 4)
    else:
        W, H = .90, 1.06
        k.box((0, .05, .44 + H / 2), (W, .30, H), OAK, .005, grain=0), k.box((0, .05, .22), (W - .06, .26, .44), WALNUT, .004), k.box((0, .04, .44 + H + .01), (W + .05, .35, .025), WALNUT, .005, grain=0)
        for j in range(9):
            for i in range(6):
                x, z = -W / 2 + .078 + i * .149, .44 + .062 + j * .117
                k.box((x, -.104, z), (.138, .012, .106), Mat("wood", lin("#a8804c") * g.uniform(.85, 1.12), .5, wear=.15, dirt=.2), .003, grain=0)
                k.box((x, -.1125, z + .022), (.055, .004, .026), BRASS, .001), k.box((x, -.1150, z + .022), (.045, .001, .018), Mat("paper", "#e8e0c8", .9, wear=0, dirt=.2), 0), k.tube([(x - .018, -.110, z - .018), (x - .012, -.124, z - .024), (x + .012, -.124, z - .024), (x + .018, -.110, z - .018)], .0035, BRASS, 5)
        for i, c in enumerate((2, 0, 1)):
            k.lathe(fillet([(0, 1.525), (.045, 1.525), (.045, 1.60), (.040, 1.60), (.038, 1.54), (0, 1.54)], .003), glaze(["#7a4a2a", "#2a4a5a", "#c9b48a"][i], .2), 16, c=(-.28 + .25 * i, .05, 0))


@kind("rope_reels", 3, WIN, "window", scale=(1, 1), budget=6500, coarse=700)
def rope_reels(k):
    """rope, cord and chain by the foot: reels on two rods, coils on a post, one reel of each beside the other"""
    n = k.n
    cs = ["#d8c8a0", "#c8402c", "#2a5a8a", "#e6e2d6", "#d8902a", "#3a7a4a", "#1f2226", "#b8b0a0"]

    def reel(x, y, z, r, w, c, chain=False):
        with k.at(x, y, z, ry=90):
            k.lathe([(0, -w / 2 - .008), (r, -w / 2 - .008), (r, -w / 2), (r * .35, -w / 2)], PALE, 24, sharp=40), k.lathe([(r * .35, w / 2), (r, w / 2), (r, w / 2 + .008), (0, w / 2 + .008)], PALE, 24, sharp=40)
            t = .012 if chain else .009
            for i in range(int(w / (2 * t))):
                k.tube(np.array(circle(r * .80 + .004 * (i % 2), 22, -w / 2 + t * (2 * i + 1))), t, Mat("galv", "#a8acae", .4, wear=.1) if chain else Mat("canvas", c, .8, wear=0, dirt=.05), 5, closed=True, up=(0, 0, 1))
    if n == 0:
        for s in (-1, 1):
            k.box((s * .47, 0, .68), (.03, .30, 1.36), OAK, .003, grain=2), k.box((s * .47, 0, .02), (.05, .42, .04), OAK, .004)
        for j in range(3):
            z = .50 + .36 * j
            k.tube([(-.47, 0, z), (.47, 0, z)], .012, CHROME, 8)
            for i in range(4):
                c = cs[(i + j * 3) % 8]
                reel(-.335 + .223 * i, 0, z, .145, .17, c, (i + j * 4) % 7 == 6)
                k.tube(spline([(-.335 + .223 * i + .05, -.118, z), (-.335 + .223 * i + .05, -.125, z - .10), (-.335 + .223 * i + .045, -.122, z - .20)], 4), .008, Mat("canvas", c, .8, wear=0), 5)
        k.box((0, 0, 1.37), (.97, .32, .02), OAK, .003, grain=0)
    elif n == 1:
        k.lathe(fillet([(0, 0), (.22, 0), (.22, .04), (.03, .05), (.03, 1.52), (0, 1.54)], .008), OAK, 22)
        for j in range(4):
            for i in range(3):
                a, z = i * TAU / 3 + j * .9 - 1.57, 1.42 - .27 * j
                x, y = math.cos(a), math.sin(a)
                k.tube([(x * .03, y * .03, z), (x * .14, y * .14, z + .02)], .007, BLACK, 6)
                with k.at(x * .105, y * .105, z - .115, rz=math.degrees(a)):
                    for q in range(5):
                        e = np.array([(.012 * (q - 2) + .004 * math.sin(3 * b + q), (.075 + .006 * (q % 2)) * math.cos(b), .115 * math.sin(b)) for b in np.linspace(0, TAU, 18, endpoint=False)])
                        k.tube(e, .0075, Mat("canvas", cs[(i + j * 3) % 8], .8, wear=0, dirt=.05), 5, closed=True, up=(1, 0, 0))
                    k.tube(np.array(circle(.030, 9))[:, [2, 0, 1]] * [1, 1, .6] + [0, 0, .06], .006, Mat("canvas", cs[(i + j * 3) % 8], .8, wear=0), 5, closed=True, up=(0, 0, 1))
    else:
        table(k, 1.02, .46, .42, OAK)
        for i, (x, r, w) in enumerate(((-.34, .20, .22), (0, .16, .26), (.33, .22, .20))):
            reel(x, .02, .42 + r, r, w, cs[[0, 1, 6][i]], i == 2)
        for i in range(4):
            with k.at(-.36 + .22 * i, -.17, .42):
                for q in range(4):
                    k.tube(np.array(circle(.048 - .002 * q, 16, .007 + .012 * q)), .0065, Mat("canvas", cs[(i * 2 + 2) % 8], .8, wear=0), 5, closed=True, up=(0, 0, 1))


# ------------------------------------------------------------------ thread, wool, buttons
SILK = ["#a8242a", "#c8502a", "#d88a2a", "#d8b83a", "#a8b04a", "#5a8a3a", "#2a7a5a", "#2a7a8a", "#2a5a9a", "#3a3a8a", "#6a3a8a", "#a83a7a", "#d88aa0", "#e6dfd0", "#8a8a86", "#1f2023"]


@kind("thread_wall", 3, WIN, "window", scale=(1, 1), budget=8300, coarse=700)
def thread_wall(k):
    """spools in the order of the rainbow: on pegs on a slanting board, on a turning tower, cones on a shelf"""
    n = k.n

    def spool(c, r=.018, h=.045, cone=False):
        k.lathe([(0, 0), (r * 1.1, 0), (r * 1.1, .004), (r, .006), (r * (.55 if cone else 1), h - .006), (r * (.6 if cone else 1.1), h - .004), (r * (.6 if cone else 1.1), h), (0, h)] if not cone else [(0, 0), (r, 0), (r * .98, .01), (r * .45, h), (0, h)], Mat("canvas", c, .55, wear=0, dirt=0), 9 if k.lod == 0 else 5, sharp=60, least=5)
    if n == 0:
        for s in (-1, 1):
            k.beam((s * .43, -.10, 0), (s * .43, .16, 1.50), .035, .03, OAK, (0, 1, 0)), k.beam((s * .43, .40, 0), (s * .43, .14, 1.30), .03, .022, OAK, (0, 1, 0))
        with k.at(0, -.005, .56, rx=-9.8):
            k.box((0, 0, .46), (.92, .014, .96), PALE, .003, grain=0)
            for j in range(10):
                for i in range(16):
                    c = lin(SILK[i]) * (.45 + .10 * j) + lin("#ffffff") * max(0, j - 6) * .07
                    with k.at(-.42 + .056 * i, -.012, .05 + .092 * j, rx=78):
                        spool(np.clip(c, 0, .85))
    elif n == 1:
        k.lathe(fillet([(0, 0), (.22, 0), (.22, .03), (.06, .05), (.06, .46), (.20, .47), (.20, .49), (0, .49)], .006), WALNUT, 26), k.lathe([(0, .49), (.10, .49), (.10, 1.50), (0, 1.52)], PALE, 8)
        for j in range(11):
            for i in range(16):
                a = i * TAU / 16
                with k.at(.105 * math.cos(a), .105 * math.sin(a), .56 + .088 * j, rz=math.degrees(a), ry=70):
                    spool(np.clip(lin(SILK[(i + j // 4) % 16]) * (.6 + .08 * j), 0, .85))
    else:
        for j in range(4):
            z = .40 + .27 * j
            k.box((0, 0, z), (1.0, .24, .02), WALNUT, .003, grain=0)
            for i in range(9):
                with k.at(-.44 + .11 * i, (-.02 if (i + j) % 2 else .02), z + .01):
                    spool(lin(SILK[(i * 2 + j * 5) % 16]) * k.u(.8, 1.2), .040, k.u(.15, .18), True)
        for s in (-1, 1):
            k.box((s * .49, 0, .72), (.02, .24, 1.44), WALNUT, .003, grain=2)
        k.box((0, 0, 1.44), (1.02, .26, .02), WALNUT, .003, grain=0), k.box((0, 0, .20), (.96, .20, .38), WALNUT, .003)


@kind("wool_basket", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def wool_basket(k):
    """balls of wool in a basket or a bowl, needles stuck in, the piece that somebody is knitting over the edge"""
    n = k.n
    C = [["#a8503a", "#c98a5a", "#8a9a7a", "#d8c8a8"], ["#3a5a7a", "#6a8aa0", "#c8d0d0", "#23324a"], ["#c8708a", "#d8a0a8", "#8a4a6a", "#e6dccc"], ["#d8a83a", "#5a7a4a", "#a8402c", "#e0d8c4"]][n]

    def wool(p, r, c):
        m = Mat("canvas", c, .95, wear=0, dirt=.03, scale=.5)
        ball(k, p, r, m.but(tint=m.tint * .7), 12 if k.lod == 0 else 7)
        for i in range(12 if k.lod == 0 else 0):      # wound: bands of parallel threads that cross
            a, t = i // 4 * 1.05 + n + p[0] * 9, (i % 4 - 1.5) * .28
            u, v = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a) * .5, math.cos(a) * .5, .866])
            w = np.cross(u, v)
            b = np.linspace(0, TAU, 14, endpoint=False)
            k.tube(np.asarray(p) + w * r * t + (np.outer(np.cos(b), u) + np.outer(np.sin(b), v)) * r * 1.02 * math.sqrt(1 - t * t), r * .085, m, 4, closed=True, up=w)
    table(k, .62, .42, .48, [PALE, WALNUT, PALE, OAK][n])
    if n % 2 == 0:
        for i in range(9):
            k.tube(np.array([(x * (1 + .012 * math.sin(j * 5 + i * 3.14)), y * (1 + .012 * math.sin(j * 5 + i * 3.14)), z) for j, (x, y, z) in enumerate(circle(.165 + .005 * i, 30, .49 + .020 * i))]), .0115, Mat("straw", "#b8935a", .9, wear=0, dirt=.1), 5, closed=True, up=(0, 0, 1))
        k.tube([(-.20, 0, .66), (-.17, 0, .84), (0, 0, .92), (.17, 0, .84), (.20, 0, .66)], .012, Mat("straw", "#a8834a", .9, wear=0, dirt=.1), 7)
        z = .60
    else:
        k.lathe([(0, .48), (.08, .48), (.09, .50), (.21, .62), (.205, .62), (.08, .515), (0, .51)], Mat("wood", "#8a5a34", .4, wear=.05), 30, sharp=60)
        z = .57
    for i in range(7):
        a, r = i * 2.4, .105 * (i > 0)
        wool((r * math.cos(a), r * math.sin(a), z + (.05 if i else .12) + .012 * (i % 3)), .062 + .008 * (i % 2), C[i % 4])
    wool((.25, -.13, .535), .055, C[1])
    k.tube(spline([(.20, -.16, .50), (.10, -.19, .4835), (-.05, -.16, .4835), (-.16, -.19, .4835)], 6), .0028, Mat("canvas", C[1], .95, wear=0), 4)
    for s in (-1, 1):
        k.tube([(s * .03, -.02, z + .08), (s * .13, -.09, z + .36)], .0035, PALE if n != 1 else CHROME, 6), ball(k, (s * .13, -.09, z + .362), .009, paint("#a8242a"), 8)

    def knit(u, v):      # over the edge
        return np.column_stack([-.10 + (u - .5) * .15, -.13 - .11 * np.sin(np.clip(v * 1.7, 0, 1) * math.pi / 2) - .012 * v, z + .10 - .30 * np.clip(v - .28, 0, 1) - .02 * v + .008 * np.sin(u * 30)])
    k.grid(knit, 14, 8, Mat("canvas", C[2], .95, wear=0, scale=.5), thick=.007, tint=lambda u, v: np.where((v * 8).astype(int)[:, None] % 3 == 0, lin(C[3]), lin(C[2])))


@kind("button_jars", 3, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def button_jars(k):
    """buttons: in jars by colour, sewn on cards, in a tray with a hundred holes"""
    n = k.n
    g = np.random.default_rng(n)
    table(k, .90, .42, .50, [WALNUT, PALE, OAK][n])

    def button(c, r, m=None):
        k.lathe([(0, .0035), (r * .85, .0042), (r, 0)], glaze(c, .2), 7, sharp=60, least=5)
    if n == 0:
        for i in range(8):
            c, r, h = SILK[(i * 5 + 2) % 16], [.062, .052, .070][i % 3], [.17, .22, .14][i % 3]
            x, y = -.34 + .226 * (i % 4) + .05 * (i // 4), .08 - .17 * (i // 4)
            k.lathe([(0, .50), (r, .50), (r, .50 + h * .8)], glaze(lin(c) * .7, .06), 20, c=(x, y, 0)), k.lathe([(r, .50 + h * .8), (r * .96, .50 + h * .92), (r * .75, .50 + h), (r * .75, .50 + h + .01)], glaze("#5a686a", .03), 20, c=(x, y, 0)), k.lathe(fillet([(0, .51 + h), (r * .82, .51 + h), (r * .82, .53 + h), (0, .535 + h)], .003), Mat("steel", "#b8babb", .3) if i % 2 else PALE, 18, c=(x, y, 0))
            for j in range(26 if k.lod == 0 else 0):      # those that lie against the glass
                a = -math.pi / 2 + g.uniform(-1.5, 1.5)
                with k.at(x + (r + .0006) * math.cos(a), y + (r + .0006) * math.sin(a), .515 + h * .76 * g.uniform(0, 1), rz=math.degrees(a) + 90, rx=90):
                    k.lathe([(0, .0012), (.009, .0012), (.010, 0)], glaze(np.clip(lin(c) * g.uniform(.5, 1.9) + .02, 0, .9), .15), 7, least=5)
    elif n == 1:
        for i in range(6):
            with k.at(-.33 + .30 * (i % 3) + .06 * (i // 3), .10 - .17 * (i // 3), .50, rx=-14, rz=g.uniform(-4, 4)):
                k.box((0, 0, .085), (.19, .003, .17), Mat("paper", ["#ece4d0", "#23407a", "#e6dfd0"][i % 3], .8, wear=0, dirt=.05), 0)
                words(k, ["Pearl", "CORONET", "Woodland"][i % 3], "Oswald", .016, "#e6dfd0" if i % 3 == 1 else "#7a2a22", 0, -.002, .155, .09)
                for a in range(6):
                    for b in range(5):
                        with k.at(-.075 + .030 * a, -.0025, .022 + .026 * b, rx=90):
                            button(SILK[(i * 5 + 3 + b // 3) % 16], .010)
        for s in (-1, 1):
            k.lathe([(0, .50), (.055, .50), (.065, .55), (.06, .55), (.05, .51), (0, .508)], WHITE, 18, c=(s * .38, -.13, 0))
    else:
        k.box((0, .02, .512), (.80, .34, .02), WALNUT, .003)
        with k.at(0, .02, .53, rx=-0):
            for i in range(13):
                k.box((-.39 + .065 * i, 0, .008), (.005, .33, .024), WALNUT, 0)
            for j in range(6):
                k.box((0, -.165 + .066 * j, .008), (.78, .005, .024), WALNUT, 0)
            for i in range(12):
                for j in range(5):
                    for q in range(4 if k.lod == 0 else 1):
                        with k.at(-.3575 + .065 * i + g.uniform(-.018, .018), -.132 + .066 * j + g.uniform(-.018, .018), -.006 + .004 * q, g.uniform(-25, 25), g.uniform(-25, 25)):
                            button(lin(SILK[(i + j * 3) % 16]) * (.7 + .12 * j), .012 + .002 * (j % 3))
        for i in range(5):
            k.lathe([(0, .50), (.035, .50), (.035, .57), (0, .57)], glaze(SILK[i * 3], .1), 14, c=(-.34 + .17 * i, .185, 0)), k.lathe([(0, .57), (.037, .57), (.037, .585), (0, .585)], BRASS, 14, c=(-.34 + .17 * i, .185, 0))
