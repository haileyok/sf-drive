"""Behind the houses and on the lawns: sheds, a playhouse, a trampoline, hoops, firewood, boards for the ocean; along the water: pots for crabs, rope, bollards, rings."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, spline, vnoise
from itemparts import bulge, lump, paper_cup, book
from recipes_block import boards, corrugated
from recipes_street import netting

BLACK = Mat("plastic_grain", "#1b1b1d", .5, wear=.4, dirt=.4)
IRON = Mat("paint", "#1e1f20", .5, wear=.6, dirt=.45)
CORD = Mat("rubber", "#1a1a1b", .6, dirt=.4)
GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)


def slope(k, m, L, x0, z0, x1, z1, t=.02, y=0.0):
    """one side of a roof: a slab from (x0, z0) to (x1, z1) seen along y, L long in y"""
    k.beam((x0, y, z0), (x1, y, z1), L, t, m, up=(z0 - z1, 0, x1 - x0) if x1 > x0 else (z1 - z0, 0, x0 - x1), bev=.003)


def shingles(k, L, x0, z0, x1, z1, rows, tint, y=0.0):
    """rows of roofing, each a little over the one below; from the ridge (x1, z1) down to (x0, z0)"""
    a, b = np.array([x0, z0], float), np.array([x1, z1], float)
    for i in range(rows):
        p, q = a + (b - a) * i / rows, a + (b - a) * (i + 1.12) / rows
        n = np.array([-(b - a)[1], (b - a)[0]])
        n = n / np.hypot(*n) * (1 if n[1] > 0 else -1)
        p, q = p + n * .012, q + n * .004
        k.beam((p[0], y, p[1]), (q[0], y, q[1]), L, .007, Mat("rubber", lin(tint) * k.u(.82, 1.15), .9, wear=.3, dirt=.5, var=.1), up=(n[0], 0, n[1]), bev=.0)


@kind("garden_shed", 6, {"yard": 0}, "shed", scale=(1, 1), budget=5000, coarse=600)
def garden_shed(k):
    """0 grey boards, 1 cedar, 2 white metal, 3 resin, 4 red with white edges, 5 a lean-to of old sheets"""
    W, D, H, T = k.each([(2.4, 1.8, 1.95, 2.5), (1.9, 1.5, 1.9, 2.35), (2.4, 1.8, 1.8, 2.05), (2.0, 1.4, 1.9, 2.25), (2.4, 2.0, 1.95, 2.75), (2.2, 1.2, 1.75, 2.15)])
    m = k.each([Mat("wood_grey", "#8b8377", .9, wear=.4, dirt=.6, var=.08), Mat("wood", "#9c6b40", .8, wear=.4, dirt=.45, var=.12), Mat("paint", "#dcdcd4", .5, wear=.6, dirt=.6), Mat("plastic_grain", "#a49a86", .7, wear=.2, dirt=.5), Mat("wood_paint", "#8c3026", .6, wear=.8, dirt=.45), Mat("rust", "#8d8f8c", .7, .5, wear=.4, dirt=.6)])
    edge = k.each([m.but(tint="#6f675c"), m, Mat("paint", "#3f6a52", .5, wear=.6, dirt=.5), m.but(tint="#5f5648"), Mat("wood_paint", "#e4e0d4", .5, wear=.7, dirt=.5), Mat("wood_grey", "#7d7264", .9)])
    k.box((0, 0, .05), (W + .06, D + .06, .1), Mat("wood", "#6b5a42", .9, dirt=.8), .004, (4, 3, 1))
    pent = k.n == 5
    # gable walls in x-z: the ridge runs along y ... the door is in the front gable or the long side
    if not pent:
        for s in (-1, 1):  # front and back
            pts = [(-W / 2, .1), (W / 2, .1), (W / 2, H), (0, T), (-W / 2, H)]
            V = np.array([[x, s * D / 2 + t * .02 * -s, z] for t in (0, 1) for x, z in pts])
            k.add(V, [[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]] + [[i, (i + 1) % 5, (i + 1) % 5 + 5, i + 5] for i in range(5)], m, grain=2, sharp=30)
            k.box((s * W / 2, 0, (H + .1) / 2), (.02, D, H - .1), m, .002, (1, 3, 3), grain=2)
        if k.n in (0, 4):  # grooves
            for x in np.arange(-W / 2 + .2, W / 2 - .1, .2):
                k.box((x, -D / 2 - .011, (H + .05) / 2), (.008, .003, H - .15), m.but(tint=m.tint * .45), 0, detail=True)
            for y in np.arange(-D / 2 + .2, D / 2 - .1, .2):
                for s in (-1, 1):
                    k.box((s * (W / 2 + .011), y, (H + .05) / 2), (.003, .008, H - .15), m.but(tint=m.tint * .45), 0, detail=True)
        elif k.n == 1:  # clapboards
            for s in (-1, 1):
                for i in range(12):
                    z = .12 + i * (H - .12) / 12
                    k.beam((s * (W / 2 + .012), -D / 2, z + .07), (s * (W / 2 + .012), D / 2, z + .07), .016, .152, m.but(tint=m.tint * k.u(.85, 1.15)), (0, 0, 1), .003)
                for i in range(12 if s < 0 else 0):
                    z = .12 + i * (H - .12) / 12
                    k.box((0, -D / 2 - .012, z + .07), (W, .016, .152), m.but(tint=m.tint * k.u(.85, 1.15)), .003, (3, 1, 1), grain=0)
        elif k.n == 2:
            for s in (-1, 1):
                for y in np.arange(-D / 2 + .1, D / 2, .16):
                    k.box((s * (W / 2 + .013), y, H / 2 + .05), (.012, .07, H - .1), m, .005)
                for x in np.arange(-W / 2 + .1, W / 2, .16):
                    k.box((x, s * (D / 2 + .012), H / 2 + .05), (.07, .012, H - .1), m, .005)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * (W / 2 + .006), y * (D / 2 + .006), H / 2 + .05), (.07, .07, H - .08), edge, .004, (1, 1, 4), grain=2)
        rise = (T - H) / (W / 2)
        o = .12
        for s in (-1, 1):
            if k.n in (0, 1, 4):
                slope(k, m.but(tint="#8a7a62"), D + .24, s * (W / 2 + o), H - o * rise, 0, T, .018)
                shingles(k, D + .26, s * (W / 2 + o + .01), H - (o + .01) * rise + .012, 0, T + .014, 7, k.each(["#4a4844", "#5b4a3a", "#4a4844", "#4a4844", "#3a3a3c"]))
            else:
                slope(k, edge if k.n == 2 else m.but(tint="#5f5648"), D + .16, s * (W / 2 + .08), H - .08 * rise, 0, T, .025)
                for y in np.linspace(-D / 2, D / 2, 7):
                    slope(k, edge if k.n == 2 else m.but(tint="#5f5648"), .05, s * (W / 2 + .08), H - .08 * rise + .012, 0, T + .012, .02, y)
            for y in (-1, 1):  # the boards at the gable
                k.beam((s * (W / 2 + o), y * (D / 2 + .115), H - o * rise - .03), (0, y * (D / 2 + .115), T - .03), .02, .10, edge, (-s * rise, 0, 1), .003)
        k.beam((0, -D / 2 - .13, T + .02), (0, D / 2 + .13, T + .02), .16, .012, edge.but(tint="#4a4844") if k.n != 2 else edge, bev=.004)
    else:
        for s in (-1, 1):
            pts = [(-D / 2, .1), (D / 2, .1), (D / 2, T), (-D / 2, H)]
            V = np.array([[s * W / 2 - t * s * .02, y, z] for t in (0, 1) for y, z in pts])
            k.add(V, [[0, 1, 2, 3], [7, 6, 5, 4]] + [[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)], Mat("plywood", "#8d7a5c", .9, wear=.6, dirt=.7), grain=2, sharp=30)
        for y, h in ((-D / 2, H), (D / 2, T)):
            n = 88
            k.grid(lambda u, v: np.column_stack([(u - .5) * W, y - .01 + .010 * np.sin(u * n / 4 * TAU), .1 + v * (h - .1)]), n, 2, m, thick=.002, sharp=80)
        corrugated(k, m, -W / 2 - .1, W / 2 + .1, -D / 2 - .2, D / 2 + .1, H - .05, T + .05, .09, .010)
    # the door
    dw, dh, dy = (.95 if k.n not in (2,) else 1.3), 1.72, -D / 2 - .03
    dx = 0 if k.n != 5 else -.4
    leafs = 2 if k.n in (0, 2, 4) else 1
    dm = m.but(tint=m.tint * (.9 if k.n != 4 else 1.0)) if k.n != 5 else Mat("wood_grey", "#8d8374", .9, wear=.4, dirt=.6)
    for i in range(leafs):
        w = dw / leafs
        x = dx + (i - (leafs - 1) / 2) * w
        k.box((x, dy, .12 + dh / 2), (w - .008, .026, dh), dm, .003, (1, 1, 4), grain=2)
        e = edge if k.n in (4, 1, 3) else dm
        for z in (.18, .12 + dh * .55, dh + .06):
            k.box((x, dy - .018, z), (w - .02, .014, .09), e, .002, grain=0)
        for q in (-1, 1):
            k.box((x + q * (w / 2 - .055), dy - .018, .12 + dh / 2), (.09, .013, dh - .02), e, .002, (1, 1, 3), grain=2)
        if k.n in (0, 4):
            k.beam((x - (w / 2 - .1) * (1 - 2 * i), dy - .018, .25), (x + (w / 2 - .1) * (1 - 2 * i), dy - .018, 1.0), .012, .08, e, (1, 0, 0), .002)
        for z in (.35, 1.55):
            k.box((x + (-1 if i == 0 else 1) * (w / 2 - .06), dy - .028, z), (.16, .006, .035), IRON, .001, detail=True)
    k.box((dx + (dw / 2 - .07 if leafs == 1 else .02), dy - .03, 1.02), (.03, .02, .14), IRON, .004), k.box((dx + (dw / 2 - .07 if leafs == 1 else -.04), dy - .034, .93), (.045, .02, .05), Mat("steel", "#b59a4a", .4, wear=.4), .006)
    if k.n in (1, 3, 4):  # a small window in the side
        g = Mat("ceramic", "#28323a", .06, wear=0, dirt=.35, var=.03)
        for s in (1,):
            k.box((s * (W / 2 + .02), .1, 1.35), (.02, .55, .5), g, .002)
            for y in (-.18, .1, .38):
                k.box((s * (W / 2 + .034), y, 1.35), (.016, .035, .54), edge, .002, grain=2)
            for z in (1.1, 1.35, 1.6):
                k.box((s * (W / 2 + .034), .1, z), (.017, .6, .035), edge, .002, grain=1)
    if k.n in (0, 5):  # what always leans there
        for i, (x, a) in enumerate(((W / 2 - .15, 3), (W / 2 - .28, -4))):
            k.tube([(x, -D / 2 - .24, .02), (x + .03 * i, -D / 2 - .05, 1.45)], .014, Mat("wood", "#a8875a", .8, dirt=.4), 7)
            with k.at(x, -D / 2 - .24, .0, rx=-8, rz=a):
                k.box((0, 0, .12), (.2, .012, .24), Mat("rust", "#6d5a4a", .7, .5, wear=.4, dirt=.6), .003) if i == 0 else [k.tube([((j - 4) * .04, 0, .02), ((j - 4) * .02, .01, .22)], .003, Mat("galv", "#8a8c8a", .6), 4) for j in range(9)]


@kind("playhouse", 3, {"yard": 0, "playground": 1}, "children", scale=(1, 1), budget=5000, coarse=600)
def playhouse(k):
    """0 cedar with a porch, 1 plastic in loud colours, 2 on stilts with a slide"""
    if k.n == 1:
        a, b, c = Mat("plastic", "#d8c4a0", .5, wear=.3, dirt=.45, fade=.3), Mat("plastic", "#b8382c", .45, wear=.3, dirt=.45, fade=.4), Mat("plastic", "#3f7a4a", .45, wear=.3, dirt=.45, fade=.3)
        W, D, H = 1.15, 1.0, 1.0
        for s in (-1, 1):
            for x, w in ((-W * .39, W * .22), (W * .39, W * .22)):
                k.box((x, s * D / 2, H / 2), (w, .05, H), a, .016, (1, 1, 3))
            k.box((0, s * D / 2, H - .1), (W * .58, .048, .2), a, .014)
            if s > 0:
                k.box((0, s * D / 2, .22), (W * .58, .048, .44), a, .014, (2, 1, 1))
            for y, w in ((-D * .38, D * .22), (D * .38, D * .22)):
                k.box((s * W / 2, y, H / 2), (.05, w, H), a, .016, (1, 1, 3))
            k.box((s * W / 2, 0, .22), (.048, D * .6, .44), a, .014), k.box((s * W / 2, 0, H - .1), (.048, D * .6, .2), a, .014)
            k.beam((s * (W / 2 + .1), 0, H - .03), (0, 0, H + .42), D + .24, .05, b, (-.45 * s, 0, W / 2), .02)
            V = np.array([[x, s * D / 2 + t, z] for t in (-.02, .02) for x, z in ((-W / 2, H - .02), (W / 2, H - .02), (0, H + .40))])
            k.add(V, [[0, 1, 2], [5, 4, 3], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], a, sharp=30)
        with k.at(-W * .28, -D / 2 - .01, 0, rz=-62):  # the half door stands open
            k.box((W * .28, 0, .3), (W * .55, .035, .56), c, .02, (2, 1, 2))
        for s in (-1, 1):
            k.box((s * (W / 2 + .035), 0, .5), (.09, D * .55, .07), c, .015)
        k.box((0, D / 2 - .1, .02), (W, .1, .04), c, .01)
        return
    m = Mat("wood", "#a87a4c", .8, wear=.4, dirt=.45, var=.12) if k.n == 0 else Mat("wood_finish", "#8f6238", .6, wear=.5, dirt=.4, var=.1)
    W, D, z0, H = (1.5, 1.2, .1, 1.25) if k.n == 0 else (1.25, 1.2, 1.25, 1.2)
    if k.n == 2:
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * W / 2, y * D / 2, 1.25), (.09, .09, 2.5), m, .004, (1, 1, 4), grain=2)
        boards(k, m, (-W / 2, -D / 2 - .03), (W / 2, -D / 2 - .03), z0, z0 + .55, 4), boards(k, m, (-W / 2, D / 2 + .03), (W / 2, D / 2 + .03), z0, z0 + .55, 4), boards(k, m, (-W / 2 - .03, -D / 2), (-W / 2 - .03, D / 2), z0, z0 + .55, 4)
        for i in range(8):
            k.box(((i - 3.5) * W / 8, 0, z0 - .02), (W / 8 - .008, D, .03), m.but(tint=m.tint * k.u(.85, 1.1)), .002, grain=1)
        c = Mat("canvas", "#3f7a4a", .9, wear=0, dirt=.35, cut=True)
        for s in (-1, 1):
            k.grid(lambda u, v: np.column_stack([s * (W / 2 + .1) * (1 - v), (u - .5) * (D + .2), 2.42 + .42 * v - .03 * np.sin(v * math.pi)]), 6, 5, c)
        sl = Mat("plastic", "#d8a02c", .35, wear=.3, dirt=.35, fade=.3)
        k.grid(lambda u, v: np.column_stack([W / 2 + .03 + 2.1 * v, (np.interp(u, [0, .12, .2, .8, .88, 1], [-.5, -.46, -.4, .4, .46, .5])) * .52, np.interp(u, [0, .08, .2, .8, .92, 1], [.13, .13, 0, 0, .13, .13]) + 1.25 - 1.18 * (v * 1.12 - .12 * v ** 6) ** 1.02 * np.where(v > .85, 1 - (v - .85) * .35, 1)]), 10, 14, sl, thick=.008, sharp=70)
        for i in range(5):
            k.tube([(-W / 2 - .06 - .5 * (1 - i / 5), -.22, .2 + i * .24), (-W / 2 - .06 - .5 * (1 - i / 5), .22, .2 + i * .24)], .018, m, 7)
        for y in (-.24, .24):
            k.beam((-W / 2 - .66, y, 0), (-W / 2 - .02, y, 1.35), .07, .035, m, (0, 1, 0))
        return
    k.box((0, .0, .05), (W + .1, D + .5, .1), m.but(tint=m.tint * .8), .004, (3, 3, 1), grain=0)
    for s in (-1, 1):
        boards(k, m, (s * W / 2, -D / 2 + .2), (s * W / 2, D / 2 + .2), z0, H, 9, .018, .006)
    boards(k, m, (-W / 2, D / 2 + .2), (W / 2, D / 2 + .2), z0, H, 9, .018, .006)
    for a, b, h0, h1 in ((-W / 2, -.28, z0, H), (.28, W / 2, z0, H)):
        boards(k, m, (a, -D / 2 + .2), (b, -D / 2 + .2), h0, h1, 9, .018, .006)
    for s in (-1, 1):
        pts = [(-W / 2, H), (W / 2, H), (0, H + .55)]
        V = np.array([[x, s * D / 2 + .2 + t, z] for t in (-.01, .01) for x, z in pts])
        k.add(V, [[0, 1, 2], [5, 4, 3], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], m, grain=0, sharp=30)
        slope(k, m, D + .7, s * (W / 2 + .14), H - .10, 0, H + .57, .016, -.03)
        shingles(k, D + .72, s * (W / 2 + .15), H - .095, 0, H + .585, 6, "#6f4a30", -.03)
        k.box((s * (W / 2 - .05), -D / 2 - .18, H / 2 + .02), (.06, .06, H), m, .003, (1, 1, 3), grain=2)
    w = Mat("wood_paint", "#e4e0d4", .5, wear=.7, dirt=.4)
    for z in (z0 + .02, H - .05):
        k.box((0, -D / 2 + .185, z), (.62, .02, .05), w, .002, grain=0)
    for x in (-.3, .3):
        k.box((x, -D / 2 + .185, H / 2 + .05), (.05, .02, H - .1), w, .002, grain=2)
    k.box((W / 2 + .012, .25, .8), (.012, .4, .38), Mat("ceramic", "#28323a", .06, wear=0, dirt=.3), .002)
    for y in (.05, .25, .45):
        k.box((W / 2 + .022, y, .8), (.014, .03, .42), w, .002, grain=2)
    for z in (.61, .8, .99):
        k.box((W / 2 + .022, .25, z), (.015, .44, .03), w, .002, grain=1)


@kind("trampoline", 3, {"yard": 0}, "children", scale=(1, 1), budget=5000, coarse=700)
def trampoline(k):
    """0 with a net, 1 without, 2 small"""
    R, H = k.each([(1.5, .78), (1.8, .82), (1.1, .6)])
    n = 40 if k.lod == 0 else 18
    k.tube(circle(R, n, H), .02, GALV, 7, closed=True, up=(0, 0, 1), simplify=False)
    k.grid(lambda u, v: np.column_stack([v * R * .86 * np.cos(u * TAU), v * R * .86 * np.sin(u * TAU), H - .01 - .05 * (1 - v ** 2)]), 30, 4, Mat("canvas", "#17181a", .8, wear=.1, dirt=.35, cut=True), closed_u=True)
    pad = Mat("plastic", k.each(["#2456a8", "#2f6b46", "#c23a2c"]), .5, wear=.5, dirt=.4, fade=.35)
    k.grid(lambda u, v: np.column_stack([(R * .86 + (R * 1.03 - R * .86) * v) * np.cos(u * TAU), (R * .86 + (R * 1.03 - R * .86) * v) * np.sin(u * TAU), H + .022 + .012 * np.sin(v * math.pi) + .004 * np.sin(u * 90)]), 48, 3, pad, closed_u=True, thick=.012)
    legs = 4 if k.n != 2 else 3
    for i in range(legs):
        a = i / legs * TAU + .3
        P = [np.array([R * math.cos(a + s * .30), R * math.sin(a + s * .30), 0]) for s in (-1, 1)]
        k.tube(fillet([P[0] + [0, 0, H], P[0] + [0, 0, .02], P[1] + [0, 0, .02], P[1] + [0, 0, H]], .08, 4), .019, GALV, 7)
    if k.n != 1:
        T = H + (1.75 if k.n == 0 else 1.2)
        np_ = 8 if k.n == 0 else 6
        for i in range(np_):
            a = i / np_ * TAU + .3
            p = np.array([math.cos(a), math.sin(a), 0])
            k.tube(fillet([p * (R + .05) + [0, 0, .2], p * (R + .05) + [0, 0, T - .1], p * (R - .06) + [0, 0, T + .02]], .06, 3), .021, Mat("foam", "#2456a8" if k.n == 0 else "#d8a02c", .8, wear=.3, dirt=.4), 8)
            b = (i + 1) / np_ * TAU + .3
            q = np.array([math.cos(b), math.sin(b), 0])
            netting(k, (p * (R - .05) + [0, 0, H + .02], q * (R - .05) + [0, 0, H + .02], q * (R - .06) + [0, 0, T], p * (R - .06) + [0, 0, T]), "wiremesh", Mat(label="wiremesh", tint="#26282a", rough=.8, metal=0, wear=0, dirt=.2))
            k.tube([p * (R - .06) + [0, 0, T], q * (R - .06) + [0, 0, T]], .006, CORD, 4)


@kind("basketball_hoop", 4, {"driveway": 1, "yard": 0}, "sport", scale=(1, 1), budget=4500, coarse=500)
def basketball_hoop(k):
    """on a base that is filled with water or sand; it looks to the front"""
    H = k.each([3.05, 2.4, 3.05, 2.75])
    p = Mat("paint", k.each(["#2a2b2d", "#24375a", "#c9cbca", "#2a2b2d"]), .45, wear=.6, dirt=.45)
    b = Mat("plastic_grain", k.each(["#1d1e20", "#24375a", "#3a3c3e", "#5a2420"]), .55, wear=.4, dirt=.5)
    with k.warp(bulge((1.1, .75, .18), .01, 3)):
        k.box((0, .52, .1), (1.05 if k.n != 1 else .85, .7, .19), b, .06, (4, 3, 1), taper=.82)
    for x in (-1, 1):
        with k.at(x * .3, .12, .06, ry=90):
            k.lathe(fillet([(0, -.03), (.055, -.03), (.055, .03), (0, .03)], .008), BLACK, 14)
    top = H + .1
    k.tube([(0, .5, .1), (0, .5, top - .25)], .04, p, 12)
    for s in (-1, 1):
        k.tube([(s * .2, .82, .16), (s * .02, .52, .9)], .012, p, 6), k.tube([(s * .05, .5, top - .3), (s * .10, -.06, H + .12)], .016, p, 7), k.tube([(s * .05, .5, top - .75), (s * .10, -.06, H + .45)], .016, p, 7)
    w, h = (1.1, .74) if k.n != 1 else (.8, .56)
    bd = Mat("plastic", k.each(["#dfe2e2", "#eceae2", "#cfd4d6", "#26282b"]), .25, wear=.3, dirt=.4)
    zc = H + h * .5 - .07
    k.box((0, -.09, zc), (w, .025, h), bd, .008, (4, 1, 3))
    red = Mat("paint", k.each(["#b8322a", "#24375a", "#1d1e20", "#e8e6df"]), .4, wear=.5, dirt=.3)
    for a in ((0, zc + h / 2 - .02, w - .02, .035), (0, zc - h / 2 + .02, w - .02, .035), (0, H + .47, .56, .04), (0, H + .06, .56, .04)):
        k.box((a[0], -.104, a[1]), (a[2], .003, a[3]), red, 0)
    for x, z, l in ((-w / 2 + .02, zc, h - .04), (w / 2 - .02, zc, h - .04), (-.26, H + .265, .41), (.26, H + .265, .41)):
        k.box((x, -.104, z), (.035, .003, l), red, 0)
    r = Mat("paint", "#c4501c", .4, wear=.5, dirt=.3)
    R = .229
    k.tube(circle(R, 26, H, 0, -.12 - .15 - R), .009, r, 7, closed=True, up=(0, 0, 1), simplify=False), k.box((0, -.13, H - .02), (.16, .05, .12), r, .004), k.box((0, -.19, H - .008), (.12, .16, .008), r, .002)
    if k.n != 3:  # the net: strands that cross
        nt = Mat("straw", "#e2dfd4", .9, wear=0, dirt=.35)
        N = 12
        f = lambda a, t: (R * (1 - .42 * t ** .8) * math.cos(a), -.27 - R + R * (1 - .42 * t ** .8) * math.sin(a), H - .01 - .42 * t)  # noqa: E731
        for i in range(N):
            for s in (-1, 1):
                k.tube([f((i + s * q * .5) / N * TAU, q / 4) for q in range(5)], .0035, nt, 4, caps=False, simplify=False)


@kind("firewood", 4, {"yard": 2, "driveway": 1}, "garden", scale=(1, 1), budget=6000, coarse=700)
def firewood(k):
    """split logs: 0 a long stack, 1 in an iron ring, 2 under a tin roof, 3 a small heap"""
    bark, cut_ = ["#6b5a48", "#5a4a3c", "#7d6a54"], ["#c9a878", "#b8935f", "#d4b88c", "#a88457"]

    def log(x, z, r, L, y=0.0):
        n = k.pick([3, 4, 4, 5])
        a0 = k.u(0, TAU)
        pts = [(r * k.u(.8, 1.05) * math.cos(a0 + i / n * TAU), r * k.u(.8, 1.05) * math.sin(a0 + i / n * TAU)) for i in range(n)]
        d = k.u(-.03, .03)
        V = np.array([[x + p, y + d + s * L / 2, z + q] for s in (-1, 1) for p, q in pts])
        t = lin(k.pick(cut_)) * k.u(.75, 1.1)
        k.add(V, [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)], Mat("wood", lin(k.pick(bark)) if k.chance(.45) else t * .8, .95, wear=.2, dirt=.4), grain=1, sharp=30, solid=False)
        for s in (0, 1):
            k.add(V[s * n:s * n + n], [list(range(n))[::(-1 if s else 1)]], Mat("wood", t, .95, wear=.1, dirt=.35), sharp=10, solid=False)
    if k.n == 1:
        R = .55
        for y in (-.14, .14):
            k.tube([(R * math.cos(a), y, R + .06 + R * math.sin(a)) for a in np.linspace(0, TAU, 36, endpoint=False)], .014, IRON, 7, closed=True, up=(0, 1, 0), simplify=False)
        for a in np.linspace(0, TAU, 8, endpoint=False):
            k.tube([(R * math.cos(a), -.14, R + .06 + R * math.sin(a)), (R * math.cos(a), .14, R + .06 + R * math.sin(a))], .008, IRON, 5)
        for x in (-.25, .25):
            k.box((x, 0, .03), (.05, .4, .06), IRON, .004)
        s = .098
        for j in range(12):
            for i in range(12):
                x, z = (i - 5.5 + (j % 2) * .5) * s, R + .06 + (j - 5.5) * s * .88
                if math.hypot(x, z - R - .06) < R - .06 and z < R + .36:
                    log(x, z, .054, .38)
        return
    W, H, L = k.each([(1.9, 1.05, .4), 0, (1.5, 1.2, .4), (.8, .36, .4)])
    s = .11
    z0 = .1 if k.n != 3 else .05
    if k.n != 3:
        for y in (-.13, .13):
            k.box((0, y, .05), (W + .1, .09, .07), Mat("wood", "#8d7350", .9, dirt=.7), .004, (3, 1, 1), grain=0)
    for j in range(int(H / (s * .86))):
        for i in range(int(W / s) - (j % 2)):
            x = (i - (int(W / s) - 1 - (j % 2)) / 2) * s
            if k.n == 3 and abs(x) > W / 2 * (1 - j / (H / (s * .86)) * .8):
                continue
            log(x + k.u(-.008, .008), z0 + .05 + j * s * .86 + k.u(-.006, .006) + (.03 * math.sin(x * 4) * j / 9 if k.n == 0 else 0), .06, L)
    if k.n == 0:
        for x in (-1, 1):
            k.tube([(x * (W / 2 + .06), 0, 0), (x * (W / 2 + .10), 0, H + .22)], .02, GALV, 7)
    if k.n == 2:
        t = Mat("wood", "#9a7a50", .85, wear=.4, dirt=.5)
        for x in (-1, 1):
            for y, h in ((-.2, 1.5), (.2, 1.68)):
                k.box((x * (W / 2 + .06), y, h / 2), (.07, .06, h), t, .004, (1, 1, 3), grain=2)
        corrugated(k, Mat("galv", "#9da09c", .5, wear=.4, dirt=.55), -W / 2 - .2, W / 2 + .2, -.38, .36, 1.44, 1.76, .09, .009)


def board_shape(k, L, W, m, nose=.35, tail=.45, rocker=.10, stripe=None, fins=True, T=.062, tint=None):
    """a surfboard on its tail: along z, the deck to -y"""
    t = np.unique(np.concatenate([np.linspace(0, 1, 15), [.528, .532, .656, .664, .708, .712]])) if not k.lod else np.linspace(0, 1, 7)
    w = W / 2 * np.clip(np.sin(np.pi * np.clip(t, 0, 1)) ** .5, 0, 1) * np.where(t < .5, 1 - (1 - tail) * (1 - 2 * t) ** 2.2 * .55, 1 - (1 - nose) * (2 * t - 1) ** 2.4 * .75)
    w = np.maximum(w, .012)
    w[0] = W * .16
    th = T * np.clip(np.sin(np.pi * np.clip(t, .03, .97)) ** .45, .15, 1)
    y = rocker * ((2 * t - 1) ** 2 * np.where(t > .5, 1, .55))
    n = 14 if not k.lod else 8
    rings = [[(w[i] * math.cos(a), -y[i] - th[i] / 2 * math.sin(a) * (1 if math.sin(a) > 0 else .8), t[i] * L) for a in np.arange(n) / n * TAU] for i in range(len(t))]
    k.loft(rings, m, sharp=70, **({"tint": tint} if tint else {}))
    if fins:
        for x in ((0,) if fins == 1 else (-.09, 0, .09)):
            k.loft([[(x - .004, .02, .12 * L * .9 + .10), (x + .004, .02, .12 * L * .9 + .10), (x + .004, .02, .12 * L * .9 - .02), (x - .004, .02, .12 * L * .9 - .02)], [(x - .0015, .14, .12 * L * .9 + .0), (x + .0015, .14, .12 * L * .9 + .0), (x + .0015, .14, .12 * L * .9 - .05), (x - .0015, .14, .12 * L * .9 - .05)]], BLACK, detail=True)


@kind("surfboards", 6, {"yard": 1, "stoop": 1, "driveway": 1, "sidewalk_home": 1}, "sport", back=True, scale=(1, 1), budget=3500, coarse=400)
def surfboards(k):
    """leaning on a wall: long ones, a fish, a foam one, two together"""
    def paint(a, b, how):
        a, b = lin(a), lin(b)
        def f(P):  # noqa: E306
            if how == "band":
                on = np.abs(P[:, 2] / P[:, 2].max() - .62) < .09
            elif how == "nose":
                on = P[:, 2] > P[:, 2].max() * .66
            elif how == "string":
                on = np.abs(P[:, 0]) < .03
            else:
                on = np.abs(np.abs(P[:, 0]) - .11) < .03
            return np.where(on[:, None], b, a)
        return f
    gl = lambda r=.12: Mat("ceramic", "#ffffff", r, wear=.1, dirt=.25, var=.02)  # noqa: E731
    S = k.each([[(0, 2.75, .57, "#ece6d4", "#c4502e", "band", .75, 1)], [(-.3, 1.75, .53, "#e9e7e0", "#3f8a9a", "nose", .5, 3), (.34, 2.1, .5, "#e8dfc4", "#e8dfc4", "string", .3, 3)], [(0, 2.4, .56, "#2f7f8c", "#e9e4d4", "string", .7, 0)], [(-.05, 2.95, .58, "#d9a83a", "#8a3a22", "string", .8, 1), (.52, 1.9, .5, "#f0eee8", "#26282b", "nose", .3, 3)],
                [(0, 1.8, .55, "#f0eee8", "#d8412c", "band", .45, 3)], [(-.35, 2.7, .57, "#a8c4b4", "#ece6d4", "nose", .75, 1), (.25, 2.75, .56, "#ece6d4", "#2f4f7a", "string", .75, 1), (.8, 1.7, .5, "#e8772a", "#e8772a", "band", .4, 0)]])
    for i, (x, L, W, a, b, how, nose, fins) in enumerate(S):
        with k.at(x, -.42 - .03 * i, .0, rx=-math.degrees(math.asin(.36 / L)) - 1, rz=k.u(-5, 5), ry=k.u(-2, 2)):
            board_shape(k, L, W, gl() if k.n != 2 else Mat("foam", "#ffffff", .7, wear=.2, dirt=.3), nose, .45, .10, fins=fins, tint=paint(a, b, how))


@kind("kayak", 4, {"yard": 1, "waterfront": 2, "driveway": 1}, "sport", scale=(1, 1), budget=4000, coarse=450)
def kayak(k):
    """0 on trestles, 1 on the ground with its paddle, 2 upside down, 3 two on a rack"""
    def hull(m, L=3.3, W=.7, H=.32):
        t = np.linspace(0, 1, 17 if not k.lod else 9)
        w, up = W / 2 * np.sin(np.pi * np.clip(t, .015, .985)) ** .72, .16 * (2 * t - 1) ** 4
        n = 16 if not k.lod else 10
        rings = [[((t[i] - .5) * L, w[i] * math.cos(a), H * .55 + up[i] + (H * .42 * math.sin(a) if math.sin(a) > 0 else H * .52 * math.sin(a)) * (.35 + .65 * w[i] / (W / 2))) for a in np.arange(n) / n * TAU] for i in range(len(t))]
        k.loft(rings, m, sharp=80)
        z = H * .97
        k.tube(np.column_stack([.42 * np.cos(np.linspace(0, TAU, 20, endpoint=False)) - .1, .22 * np.sin(np.linspace(0, TAU, 20, endpoint=False)), np.full(20, z)]), .018, BLACK, 6, closed=True, up=(0, 0, 1))
        k.grid(lambda u, v: np.column_stack([-.1 + .41 * v * np.cos(u * TAU), .21 * v * np.sin(u * TAU), z + .010 + 0 * u]), 16, 1, Mat("soil", "#101011", .95, wear=0, dirt=0), closed_u=True)
        k.tube([(L * .3, -.10, z + .05), (L * .22, .12, z + .01)], .004, CORD, 4, detail=True), k.tube([(L * .3, .10, z + .05), (L * .22, -.12, z + .01)], .004, CORD, 4, detail=True)
        for s in (-1, 1):
            k.tube([(s * L * .47, 0, H * .72 + .10), (s * L * .485, 0, H * .72 + .16), (s * L * .5, 0, H * .72 + .10)], .008, BLACK, 5)
    c = k.each(["#d8412c", "#e0a62c", "#2f7f6a", "#2f6fa8"])
    m = Mat("plastic", c, .4, wear=.5, dirt=.4, fade=.3)
    wood = Mat("wood", "#9a7a50", .85, wear=.4, dirt=.5)
    if k.n == 0:
        for x in (-.9, .9):
            k.box((x, 0, .56), (.09, .8, .05), wood, .004, grain=1)
            for y in (-1, 1):
                for q in (-1, 1):
                    k.beam((x + q * .02, y * .32, .55), (x + q * .2, y * .40, 0), .07, .035, wood, (1, 0, 0))
        with k.at(0, 0, .585):
            hull(m)
    elif k.n == 1:
        with k.at(0, 0, 0, rx=5):
            hull(m)
        P = [(-1.1, -.55, .03), (1.0, -.52, .035)]
        k.tube(P, .015, BLACK, 8)
        for (x, y, z), s in zip(P, (-1, 1)):
            k.box((x + s * .2, y, z), (.42, .16, .008), Mat("plastic", "#e8e6df", .4, wear=.4, dirt=.4), .004, (2, 1, 1))
    elif k.n == 2:
        with k.at(0, 0, .37, rx=180):
            hull(m)
    else:
        for x in (-.8, .8):
            for y in (-1, 1):
                k.box((x, y * .42, .72), (.07, .07, 1.44), wood, .004, (1, 1, 3), grain=2)
            for z in (.22, .84):
                k.box((x, 0, z), (.05, .84, .07), wood, .004, grain=1)
        with k.at(0, 0, .26):
            hull(m)
        with k.at(.1, 0, .88):
            hull(m.but(tint="#d8702c"))


@kind("hot_tub", 3, {"yard": 0}, "garden", scale=(1, 1), budget=4000, coarse=350)
def hot_tub(k):
    """0 square with its lid on, 1 round of redwood, 2 square, the lid folded back"""
    if k.n == 1:
        m = Mat("wood", "#8a4f30", .8, wear=.3, dirt=.45, var=.12)
        R, H, n = .95, .95, 40
        for i in range(n if not k.lod else n // 2):
            a, q = (i + .5) / (n if not k.lod else n // 2) * TAU, R * TAU / (n if not k.lod else n // 2)
            with k.at(R * math.cos(a), R * math.sin(a), H / 2, rz=math.degrees(a)):
                k.box((0, 0, 0), (.035, q - .003, H), m.but(tint=m.tint * k.u(.8, 1.15)), .003, grain=2)
        for z in (.15, .5, .82):
            k.lathe([(R + .017, z), (R + .021, z), (R + .021, z + .025), (R + .017, z + .025)], IRON, 40)
        k.lathe(fillet([(0, H + .09), (R + .02, H + .06), (R + .05, H + .04), (R + .05, H - .02)][::-1], .02), Mat("leather", "#5a4636", .55, wear=.4, dirt=.45), 32)
        k.box((0, -R - .25, .2), (.7, .32, .03), m, .004, (2, 1, 1), grain=0), k.box((0, -R - .10, .42), (.7, .28, .03), m, .004, (2, 1, 1), grain=0)
        for x in (-.33, .33):
            k.box((x, -R - .2, .2), (.03, .4, .4), m, .003, grain=2)
        return
    S, H = 2.0, .85
    m = Mat("wood_finish", "#6d4a30", .55, wear=.4, dirt=.4, var=.06) if k.n == 0 else Mat("plastic_grain", "#5a5b5a", .6, wear=.2, dirt=.4)
    for s in (-1, 1):
        boards(k, m, (-S / 2 + .05, s * S / 2), (S / 2 - .05, s * S / 2), .04, H - .05, 6, .03, .004, .05), boards(k, m, (s * S / 2, -S / 2 + .05), (s * S / 2, S / 2 - .05), .04, H - .05, 6, .03, .004, .05)
        for t in (-1, 1):
            k.box((s * S / 2, t * S / 2, H / 2), (.10, .10, H), m.but(tint=m.tint * .7), .02, grain=2)
    sh = Mat("ceramic", "#d6d8d4", .2, wear=.1, dirt=.3)
    k.box((0, 0, H + .01), (S + .1, S + .1, .06), sh, .025, (3, 3, 1))
    lid = Mat("leather", k.each(["#6a4a34", 0, "#4a4d50"]), .55, wear=.4, dirt=.45)
    if k.n == 0:
        for s in (-1, 1):
            k.beam((s * .005, 0, H + .15), (s * (S / 2 + .05), 0, H + .09), S + .1, .09, lid, (0, 0, 1), .012)
        k.box((0, 0, H + .197), (.10, S + .1, .012), lid, .004, (1, 4, 1))
        for x in (-.7, .7):
            k.box((x, -S / 2 - .055, H - .02), (.04, .012, .22), lid.but(tint="#1c1c1d"), .002)
    else:
        k.box((0, 0, H + .042), (S - .3, S - .3, .004), Mat("ceramic", "#3f8fa0", .03, wear=0, dirt=0, var=.05), 0, (3, 3, 1))
        for s in (0, 1):
            k.beam((-S / 2 - .10 - .11 * s, 0, .15), (-S / 2 - .10 - .11 * s, 0, 1.13), .09, S + .06, lid, (0, 1, 0), .012)
        k.lathe([(0, 0), (.1, 0), (.1, .02), (0, .02)], BLACK, 12, c=(.6, -.9, H + .04))
        with k.at(.72, .9, H + .045):
            k.pillow((0, 0, .03), (.34, .25, .06), Mat("fleece", "#e4e2da", .95, dirt=.2), .02, (3, 2, 1), .006, .006)


@kind("swing_set", 3, {"yard": 0, "playground": 2}, "children", scale=(1, 1), budget=3500, coarse=600)
def swing_set(k):
    """0 of wood, 1 of painted tube, 2 a porch swing on its own frame"""
    W, H = k.each([(2.8, 2.2), (2.6, 2.05), (1.8, 1.75)])
    m = Mat("wood", "#a87a4c", .85, wear=.4, dirt=.5, var=.1) if k.n != 1 else Mat("paint", "#3f7a9a", .4, wear=1, dirt=.45)
    r = .045
    for s in (-1, 1):
        for y in (-1, 1):
            a, b = (s * (W / 2 + .12), y * .85 * (1 if k.n < 2 else .7), 0), (s * W / 2, 0, H)
            k.beam(a, b, .09, .09, m, (1, 0, 0), .004) if k.n != 1 else k.tube([a, b], .026, m, 9)
        z = .8
        q = .85 * (1 if k.n < 2 else .7) * (1 - z / H)
        k.beam((s * (W / 2 + .07), -q, z), (s * (W / 2 + .07), q, z), .09, .04, m, (1, 0, 0), .003) if k.n != 1 else k.tube([(s * (W / 2 + .07), -q, z), (s * (W / 2 + .07), q, z)], .02, m, 8)
    k.box((0, 0, H + .03), (W + .35, .09, .14), m, .005, (4, 1, 1), grain=0) if k.n != 1 else k.tube([(-W / 2 - .05, 0, H), (W / 2 + .05, 0, H)], .03, m, 10)
    ch = Mat("steel", "#8d8f8e", .45, wear=.4, dirt=.4)
    if k.n < 2:
        for i, x in enumerate((-.65, .65)):
            y, z = (k.u(-.12, .12), .42 + .02 * i)
            for s in (-1, 1):
                k.tube([(x + s * .24, 0, H - .03), (x + s * .22, y, z + .02)], .006, ch if k.n else Mat("straw", "#c9b98a", .9), 4, simplify=False)
            k.grid(lambda u, v: np.column_stack([x + (u - .5) * .46, y + (v - .5) * .15, z - .05 * np.sin(u * math.pi)]), 8, 2, Mat("rubber", "#1f3f7a" if i else "#1d1d1e", .7, wear=.5, dirt=.4), thick=.012)
    else:
        with k.at(0, 0, 0, rx=4):
            for i in range(5):
                k.box((0, -.2 + i * .1, .46), (1.3, .088, .022), m.but(tint=m.tint * k.u(.88, 1.12)), .003, (3, 1, 1), grain=0)
            for i in range(4):
                k.box((0, .25 + .02 * i, .58 + i * .11), (1.3, .02, .09), m.but(tint=m.tint * k.u(.88, 1.12)), .003, (3, 1, 1), grain=0)
            for s in (-1, 1):
                k.box((s * .62, .02, .68), (.06, .5, .03), m, .003, grain=1), k.box((s * .62, -.2, .57), (.05, .05, .22), m, .003, grain=2)
        for s in (-1, 1):
            for y in (-.2, .26):
                k.tube([(s * .66, 0, H - .03), (s * .66, y, .70)], .005, ch, 4)
        k.pillow((-.2, .02, .55), (.42, .4, .11), Mat("canvas", "#3f6f7a", .9, wear=.1, dirt=.3), .045, (4, 4, 1), .02, .01)


@kind("greenhouse", 3, {"yard": 0}, "shed", scale=(1, 1), budget=4000, coarse=500)
def greenhouse(k):
    """panes that have gone milky, so nothing needs to be seen through"""
    W, D, H, T = k.each([(1.9, 1.9, 1.35, 1.95), (1.5, 2.4, 1.2, 1.9), (1.4, .7, 1.4, 1.65)])
    g = Mat("plastic", k.each(["#c3cec6", "#b9c9c4", "#d2d6cc"]), .18, wear=.05, dirt=.4, var=.05)
    f = Mat("steel", "#b9bcbb", .4, wear=.2, dirt=.4) if k.n != 2 else Mat("wood", "#a87a4c", .8, wear=.4, dirt=.4)
    if k.n == 2:
        f = f.but(tint="#a87a4c")
    sw = .03
    for s in (-1, 1):
        k.box((s * W / 2, 0, H / 2), (.008, D, H), g, .001, (1, 3, 3)), k.box((0, s * D / 2, H / 2), (W, .008, H), g, .001, (3, 1, 3))
        k.beam((s * W / 2, 0, H), (0, 0, T), D, .008, g, (-s * (T - H), 0, W / 2), .001)
        V = np.array([[x, s * D / 2 + t, z] for t in (-.004, .004) for x, z in ((-W / 2, H), (W / 2, H), (0, T))])
        k.add(V, [[0, 1, 2], [5, 4, 3], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], g, sharp=30)
        n = 5 if k.n != 2 else 3
        for y in np.linspace(-D / 2, D / 2, n):
            k.box((s * (W / 2 + .004), y, H / 2), (sw, sw, H), f, .002, grain=2), k.beam((s * W / 2, y, H + .006), (0, y, T + .006), sw, sw, f, (-s * (T - H), 0, W / 2), .002)
        for x in np.linspace(-W / 2, W / 2, 4):
            h = H + (T - H) * (1 - abs(x) / (W / 2))
            k.box((x, s * (D / 2 + .004), h / 2), (sw, sw, h), f, .002, grain=2)
        for z in (.05, H * .55, H):
            k.box((s * (W / 2 + .004), 0, z), (sw, D + .02, sw), f, .002, grain=1), k.box((0, s * (D / 2 + .004), z), (W + .02, sw, sw), f, .002, grain=0)
    k.beam((0, -D / 2 - .01, T + .012), (0, D / 2 + .01, T + .012), .05, .03, f, bev=.003)
    k.box((-W / 4, -D / 2 - .014, .95), (.025, .03, .12), BLACK, .004)


@kind("chicken_coop", 2, {"yard": 0}, "garden", scale=(1, 1), budget=5000, coarse=500)
def chicken_coop(k):
    """a small house on legs with a run of wire"""
    m = Mat("wood_paint", k.each(["#8c3026", "#5f7f86"]), .6, wear=.8, dirt=.5, var=.06)
    w = Mat("wood_paint", "#e4e0d4", .5, wear=.8, dirt=.5)
    k.box((-.7, 0, .85), (.8, .8, .7), m, .004, (2, 2, 2), grain=2)
    for x in (-1.08, -.32, .32, 1.2):
        for y in (-.38, .38):
            h = .5 if x < -.3 else .95
            k.box((x, y, h / 2 if x > -.3 else .6), (.05, .05, h if x > -.3 else 1.2), w, .003, grain=2)
    for s in (-1, 1):
        k.beam((-.7, s * .5, 1.13), (-.7, 0, 1.5), .95, .02, Mat("rubber", "#4a4844", .9, wear=.3, dirt=.5), (0, s * .37, .5), .003)
    V = np.array([[x, y, z] for x in (-1.1, -.3) for y, z in ((-.4, 1.2), (.4, 1.2), (0, 1.48))])
    k.add(V, [[0, 1, 2], [5, 4, 3], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], m, grain=0, sharp=30)
    for z in (.04, .93):
        for y in (-.38, .38):
            k.box((.42, y, z), (1.56, .045, .045), w, .003, (3, 1, 1), grain=0)
        k.box((1.2, 0, z), (.045, .8, .045), w, .003, grain=1)
    q = lambda a, b, c, d: netting(k, (a, b, c, d), "wiremesh")  # noqa: E731
    for y in (-.38, .38):
        q((-1.1, y, .05), (1.2, y, .05), (1.2, y, .5), (-1.1, y, .5)), q((-.3, y, .5), (1.2, y, .5), (1.2, y, .92), (-.3, y, .92))
    q((1.2, -.38, .05), (1.2, .38, .05), (1.2, .38, .92), (1.2, -.38, .92)), q((-.3, -.38, .955), (1.2, -.38, .955), (1.2, .38, .955), (-.3, .38, .955))
    k.box((-.7, -.408, .86), (.3, .014, .36), w, .002, grain=2), k.box((-.7, -.418, .86), (.24, .01, .3), m, .002, grain=2)
    k.beam((-.28, 0, .52), (.42, 0, .04), .2, .02, Mat("wood", "#9a7a50", .9, dirt=.6), (0, 0, 1))
    for i in range(6):
        t = (i + .5) / 6
        k.box((-.28 + .7 * t, 0, .52 - .48 * t + .02), (.02, .2, .015), Mat("wood", "#8a6a44", .9), .001, detail=True)


# ------------------------------------------------------------------ on the lawn
@kind("picnic_blanket", 6, {"park": 5}, "leisure", budget=5000, coarse=500)
def picnic_blanket(k):
    """what people have left on the grass while they are at the water"""
    W, D = k.each([(1.7, 1.4), (1.9, 1.5), (1.5, 1.5), (2.0, 1.6), (1.8, 1.3), (1.5, 1.2)])
    sd = k.n + 3
    c = k.each([("#a8322c", "#ece6da"), ("#2f4f7a", "#d8d2c2"), ("#c98a3c", "#8a3a2c"), ("#3f6a5a", "#cfc8a8"), ("#d8c9a8", "#4a3a5a"), ("#4a4d50", "#9aa0a2")])
    a, b = lin(c[0]), lin(c[1])

    def z(x, y):
        P = np.column_stack([x, y, 0 * x])
        e = np.clip(np.maximum(np.abs(x) / (W / 2), np.abs(y) / (D / 2)) * 5 - 4, 0, 1)
        return .012 + .035 * np.clip(vnoise(P, .5, sd, 2) - .35, 0, 1) + e * .03 * vnoise(P, .16, sd + 4, 1)

    def f(u, v):
        x, y = (u - .5) * W, (v - .5) * D
        x, y = x + .05 * np.sin(y * 3 + sd), y + .04 * np.sin(x * 2.6 + sd)
        fold = np.clip((x + y) - (W + D) * .37, 0, 1) if k.n in (1, 4) else 0 * x  # a corner turned over
        zz = z(x, y)
        return np.column_stack([x - 1.6 * fold, y - 1.6 * fold, zz + np.minimum(fold * 2, .03)])

    def col(u, v):
        x, y = u * W, v * D
        if k.n in (0, 3):
            s = ((x / .16).astype(int) % 2 + (y / .16).astype(int) % 2) / 2
        elif k.n in (1, 5):
            s = ((y / .11).astype(int) % 4 == 0).astype(float)
        else:
            s = (np.abs((x / .25) % 1 - .5) + np.abs((y / .25) % 1 - .5) < .4).astype(float)
        return a * (1 - s)[:, None] + b * s[:, None]
    n = (int(W / .08), int(D / .08)) if not k.lod else (int(W / .16), int(D / .16))
    i, j = (q.ravel() for q in np.meshgrid(np.arange(n[0]), np.arange(n[1])))  # every little square has its own corners: woven colours don't run into each other
    uu, vv = (np.stack([(q + c) / m for c in cs], 1).ravel() for q, m, cs in ((i, n[0], (0, 1, 1, 0)), (j, n[1], (0, 0, 1, 1))))
    tint = np.repeat(col((i + .5) / n[0], (j + .5) / n[1]), 4, 0)
    P = f(uu, vv)
    k.add(P, np.arange(len(P)).reshape(-1, 4), Mat("fleece", "#ffffff", .95, wear=0, dirt=.25, cut=True), np.column_stack([uu * W, vv * D]), sharp=180, solid=False, tint=lambda _: tint)
    lay = lambda x, y: float(z(np.array([x]), np.array([y]))[0])  # noqa: E731
    wk = Mat("wicker", "#a87a44", .8, wear=.3, dirt=.3)
    if k.n in (0, 2, 4):  # a basket
        with k.at(.35, .25, lay(.35, .25) - .01, rz=20):
            k.lathe(fillet([(0, .006), (.17, .006), (.18, 0), (.215, .2), (.225, .205), (.22, .215), (.20, .21), (.165, .02), (0, .02)], .005), wk, 26, sy=.72)
            k.tube([(.21 * math.cos(t), 0, .2 + .24 * math.sin(t)) for t in np.linspace(0, math.pi, 13)], .009, wk, 6)
            k.pillow((0, 0, .18), (.28, .2, .09), Mat("canvas", "#ece6da", .9, dirt=.2), .03, (4, 3, 1), .01, .02)
    if k.n in (1, 3, 5):  # a cool box or a bag
        with k.at(-.45, .3, lay(-.45, .3), rz=-15):
            if k.n == 3:
                k.box((0, 0, .15), (.42, .28, .3), Mat("plastic", "#b8322a", .4, wear=.4, dirt=.3), .02, (2, 2, 2)), k.box((0, 0, .32), (.44, .3, .05), Mat("plastic", "#e8e6df", .4, wear=.3, dirt=.3), .015)
            else:
                with k.warp(bulge((.4, .2, .3), .02, 5)):
                    k.box((0, 0, .15), (.38, .18, .3), Mat("canvas", "#d8cfb8" if k.n == 1 else "#2f3f33", .9, wear=.1, dirt=.3), .03, (4, 3, 4))
                for s in (-1, 1):
                    k.tube(spline([(-.1, s * .08, .29), (-.08, s * .09, .42), (.08, s * .09, .42), (.1, s * .08, .29)], 5), .009, Mat("canvas", "#d8cfb8" if k.n == 1 else "#2f3f33", .9), 5)
    book(k, 3 + k.n, .15, .22, .022, -.1, -.3, lay(-.1, -.3) + .003, k.u(0, 90))
    for i in range(2 + k.n % 2):
        with k.at(.15 + .17 * i, -.38 + .1 * i, lay(.2, -.35)):
            paper_cup(k, f"cup_{(k.n + i) % 4}")
    for s in (0, 1):  # shoes beside it
        with k.at(-W / 2 - .13 - s * .12, -.2 + s * .03, 0, rz=80 + s * 14):
            sm = Mat("rubber", k.each(["#8a5a3c", "#26282b", "#c9b48a", "#2f4f7a", "#d8a03a", "#e4e2da"]), .7, wear=.3, dirt=.4)
            k.grid(lambda u, v: np.column_stack([(v - .5) * .26, (u - .5) * (.075 + .02 * np.sin(v * 4)), .012 + .006 * v]), 3, 6, sm, thick=.018)
            k.tube([(.05, -.045, .015), (.02, 0, .045), (.05, .045, .015)], .007, sm, 5)


# ------------------------------------------------------------------ at the water
@kind("crab_pots", 5, {"waterfront": 5}, "harbour", scale=(1, 1), budget=8000, coarse=900)
def crab_pots(k):
    """steel rings with net, stacked on the pier out of season; a float and its line in each"""
    fr, R, H = Mat("rust", "#4a4440", .75, .4, wear=.3, dirt=.5), .50, .30
    net = Mat(label="wiremesh", tint="#5a5f58", rough=.6, metal=.4, wear=0, dirt=.3)

    def potx(x, y, z, a, tilt=0, c="#d8702c"):
        with k.at(x, y, z, rx=tilt, rz=a):
            for zz in (.018, H - .018):
                k.tube(circle(R, 22 if not k.lod else 12, zz), .017, Mat("rubber", "#26282a", .8, wear=.3, dirt=.5), 6, closed=True, up=(0, 0, 1), simplify=False)
            for i in range(8):
                t = i / 8 * TAU
                k.tube([(R * math.cos(t), R * math.sin(t), .018), (R * math.cos(t), R * math.sin(t), H - .018)], .010, fr, 5)
                t2 = (i + 1) / 8 * TAU
                p, q = np.array([math.cos(t), math.sin(t), 0]) * R * .985, np.array([math.cos(t2), math.sin(t2), 0]) * R * .985
                netting(k, (p + [0, 0, .02], q + [0, 0, .02], q + [0, 0, H - .02], p + [0, 0, H - .02]), "wiremesh", net)
            for zz in (.018, H - .018):
                netting(k, ((-R * .7, -R * .7, zz), (R * .7, -R * .7, zz), (R * .7, R * .7, zz), (-R * .7, R * .7, zz)), "wiremesh", net)
                for s in (-1, 1):
                    k.tube([(-R * .98, s * .12, zz), (R * .98, s * .12, zz)], .006, fr, 4, detail=True)
            k.lathe(fillet([(0, -.09), (.05, -.08), (.062, 0), (.05, .08), (0, .09)], .02), Mat("foam", c, .7, wear=.4, dirt=.4), 12, c=(k.u(-.15, .15), k.u(-.15, .15), .12), sharp=100)
            P = [(.2 + (.12 + .004 * i) * math.cos(i * .7), -.1 + (.12 + .004 * i) * math.sin(i * .7), .035 + i * .0022) for i in range(26)]
            k.tube(P, .006, Mat("straw", "#c9a83a", .9, wear=0, dirt=.3), 4, simplify=False)
    cs = ["#d8702c", "#e4e2da", "#c23a2c", "#d8c02c"]
    if k.n == 0:
        for i in range(5):
            potx(k.u(-.03, .03), k.u(-.03, .03), i * H, k.u(0, 45), 0, cs[0])
    elif k.n == 1:
        for x, n in ((-.52, 4), (.54, 6)):
            for i in range(n):
                potx(x + k.u(-.03, .03), k.u(-.03, .03), i * H, k.u(0, 45), 0, cs[1])
    elif k.n == 2:
        for i in range(3):
            potx(k.u(-.03, .03), k.u(-.03, .03), i * H, k.u(0, 45), 0, cs[2])
        with k.at(.86, .1, .5, ry=-72):
            potx(0, 0, -.15, 0, 0, cs[2])
    elif k.n == 3:
        potx(0, 0, 0, 0, 0, cs[3]), potx(1.12, .15, 0, 30, 0, cs[3])
    else:
        for j, (x, y, n) in enumerate(((-.53, .0, 5), (.53, .02, 5), (.0, .93, 6), (1.05, .95, 3))):
            for i in range(n):
                potx(x + k.u(-.03, .03), y + k.u(-.03, .03), i * H, k.u(0, 45), 0, cs[j % 4])


@kind("rope_coil", 4, {"waterfront": 4}, "harbour", budget=5000, coarse=500)
def rope_coil(k):
    """hawsers laid down in rings"""
    r, R, n, c = k.each([(.026, .42, 5, "#cfc4a4"), (.034, .5, 4, "#4f7f9a"), (.02, .34, 7, "#d8772c"), (.03, .46, 6, "#8a7f6c")])
    m = Mat("straw", c, .95, wear=.1, dirt=.5, var=.08, scale=.5)
    P, sd = [], k.n
    per = 22 if not k.lod else 12
    for lay in range(3 if k.n != 2 else 4):
        for i in range(per * n):
            t = i / (per * n)
            q = R - (n - .5) * r * 2.05 * (t if lay % 2 == 0 else 1 - t)
            a = (i + lay * per * n) / per * TAU
            P.append((q * (1 + .035 * math.sin(a * 2 + sd)) * math.cos(a), q * math.sin(a), r + lay * r * 1.86 + .006 * math.sin(a * 3 + lay)))
    e = np.array(P[-1])
    P += [tuple(e + [.10, .08, .004]), tuple(e + [.22, .1, -.02])]
    for i in range(0, len(P) - 1, per):  # turn by turn: one long tube would run out of texture
        k.tube(P[i:i + per + 1], r, m, 7 if not k.lod else 4, caps=False, simplify=False)
    k.tube(spline([P[0], (R + .12, .12, r), (R + .32, .06, r), (R + .5, .2, r)], 6), r, m, 7)


@kind("dock_bollard", 5, {"waterfront": 5}, "harbour", scale=(1, 1), budget=4000, coarse=350)
def dock_bollard(k):
    """0 a mushroom, 1 a pair of posts, 2 a horned cleat, 3 an old cannon-like post, 4 of timber"""
    c = k.each(["#1f2123", "#c9a02c", "#1f2123", "#3a3f42", "#5a4a3a"])
    m = Mat("paint", c, .55, wear=1, dirt=.6, var=.05)
    if k.n == 0:
        k.lathe(fillet([(0, 0), (.30, 0), (.30, .035), (.18, .06), (.13, .14), (.12, .3), (.17, .38), (.235, .42), (.235, .46), (.15, .51), (0, .53)], .02), m, 28)
        for i in range(6):
            k.lathe([(0, .05), (.022, .05), (.02, .066), (0, .068)], m, 6, c=(.24 * math.cos(i * TAU / 6), .24 * math.sin(i * TAU / 6), -.012), detail=True)
    elif k.n == 1:
        k.box((0, 0, .025), (.95, .36, .05), m, .008, (3, 1, 1))
        for x in (-.28, .28):
            k.lathe(fillet([(0, .05), (.115, .05), (.105, .08), (.10, .42), (.13, .44), (.13, .48), (.09, .5), (0, .505)], .012), m, 22, c=(x, 0, 0))
        k.tube(spline([(-.28 + .12 * math.cos(a), .12 * math.sin(a), .12 + a * .012) for a in np.linspace(0, TAU * 3, 28)] + [(-.1, -.25, .1), (.1, -.5, .02), (.45, -.62, .02)], 2), .02, Mat("straw", "#b8ab8a", .95, dirt=.5), 6, simplify=False)
    elif k.n == 2:
        k.box((0, 0, .015), (.34, .16, .03), m, .006)
        for x in (-.08, .08):
            k.lathe([(.05, .03), (.036, .06), (.036, .13), (0, .13)], m, 12, c=(x, 0, 0))
        k.tube([(-.36, 0, .19), (-.2, 0, .155), (0, 0, .15), (.2, 0, .155), (.36, 0, .19)], [.018, .03, .036, .03, .018], m, 10)
    elif k.n == 3:
        k.lathe(fillet([(0, 0), (.17, 0), (.17, .05), (.145, .08), (.125, .5), (.15, .53), (.15, .57), (.12, .60), (.10, .66), (.05, .72), (0, .73)], .012), Mat("rust", "#4a3f3a", .8, .4, wear=.3, dirt=.5), 24)
    else:
        w = Mat("wood_grey", c, .95, wear=.4, dirt=.6, var=.1)
        for i, (x, y, h) in enumerate(((0, 0, .95), (.29, .04, .84), (.13, .25, .9))):
            with k.warp(lump(.012, .3, i)):
                k.lathe(fillet([(0, 0), (.15, 0), (.145, h - .03), (.12, h), (0, h + .005)], .015), w.but(tint=w.tint * k.u(.85, 1.1)), 16, c=(x, y, 0))
        for z in (.45, .52, .59):
            k.tube([(.14 + .33 * math.cos(a), .09 + .30 * math.sin(a), z + .012 * math.sin(a * 2)) for a in np.linspace(0, TAU, 24, endpoint=False)], .012, Mat("rust", "#5a4a40", .8, .5, dirt=.4), 5, closed=True, up=(0, 0, 1))


@kind("life_ring", 3, {"waterfront": 3}, "harbour", scale=(1, 1), budget=3500, coarse=350)
def life_ring(k):
    """a ring on its post at the edge"""
    p = [Mat("wood", "#8f7550", .85, wear=.4, dirt=.5), Mat("paint", "#e4e4de", .5, wear=.7, dirt=.5), GALV][k.n]
    k.box((0, .05, .85), (.09, .09, 1.7), p, .005, (1, 1, 4), grain=2) if k.n != 2 else k.tube([(0, .05, 0), (0, .05, 1.75)], .03, p, 12)
    k.box((0, .0, 1.33), (.72, .02, .82), Mat("wood_paint", ("#e8e6dc", "#c4322a", "#e8a02c")[k.n], .5, wear=.8, dirt=.45), .003, (3, 1, 3))
    a, b = lin(("#d8522c", "#e9e7df", "#d8522c")[k.n]), lin("#e9e7df" if k.n != 1 else "#c4322a")
    n = 32 if not k.lod else 16
    c = lambda P: np.where((np.abs((np.arctan2(P[:, 0], P[:, 2] - 1.33) / TAU * 4) % 1 - .5) < .14)[:, None], b, a)  # noqa: E731
    k.tube([(.28 * math.sin(t), -.07, 1.33 + .28 * math.cos(t)) for t in np.arange(n) / n * TAU], .058, Mat("plastic", "#ffffff", .5, wear=.3, dirt=.4), 10, closed=True, up=(0, 1, 0), simplify=False, tint=c)
    k.tube([(.35 * math.sin(t) * (1 + .03 * math.cos(4 * t)), -.09 - .02 * math.cos(4 * t), 1.33 + .35 * math.cos(t) * (1 + .03 * math.cos(4 * t))) for t in np.arange(n) / n * TAU], .006, Mat("straw", "#e2dfd4", .9, dirt=.3), 5, closed=True, up=(0, 1, 0), simplify=False)
    k.tube([(0, -.02, 1.60), (0, -.14, 1.60), (0, -.15, 1.64)], .01, IRON, 6)
    for i in range(4):
        k.tube([(.26 + .05 * math.cos(t), -.03 - .006 * i, 1.0 + .10 * math.sin(t)) for t in np.linspace(0, TAU, 12, endpoint=False)], .006, Mat("straw", "#d8772c", .9, dirt=.3), 4, closed=True, up=(0, 1, 0), detail=i > 1)


@kind("float_heap", 4, {"waterfront": 3}, "harbour", budget=5000, coarse=500)
def float_heap(k):
    """floats and fenders tied together"""
    C = k.each([["#d8522c", "#e4e2da"], ["#d8c02c", "#2f6fa8", "#e4e2da"], ["#e4e2da", "#26282b"], ["#c4322a", "#e8a02c"]])
    n = k.each([11, 14, 5, 9])
    for i in range(n):
        a, q = i * 2.39996, .15 * math.sqrt(i)
        c = Mat("foam" if k.n != 2 else "plastic", k.pick(C), .65, wear=.5, dirt=.45)
        if k.n == 2:  # long fenders
            with k.at((i - 2) * .27, 0, .11 if i % 2 else .115, rx=84 + k.u(-4, 4), rz=k.u(-8, 8)):
                k.lathe(fillet([(0, -.36), (.03, -.36), (.03, -.31), (.09, -.26), (.105, -.18), (.105, .18), (.09, .26), (.03, .31), (.03, .36), (0, .36)], .015), c, 16, sharp=80)
        else:
            z = .085 + (.13 if i < n * .35 and i > 0 else 0) + (.05 if i == 0 else 0)
            with k.at(q * math.cos(a), q * math.sin(a), z, k.u(-80, 80), k.u(-80, 80), k.u(0, 360)):
                k.lathe(fillet([(.012, -.13), (.05, -.125), (.082, -.05), (.082, .05), (.05, .125), (.012, .13)], .02), c, 14, sharp=100, least=6)
                k.lathe([(.083, -.02), (.0845, -.018), (.0845, .018), (.083, .02)], Mat("paint", "#26282b", .6, wear=.5), 14, detail=True)
    P = [(.5 * math.cos(t) * (1 + .15 * math.sin(3 * t)), .45 * math.sin(t) * (1 + .1 * math.cos(5 * t)), .012 + .06 * max(0, math.sin(2 * t))) for t in np.linspace(0, TAU * .93, 40)]
    k.tube(P, .008, Mat("straw", "#4f8f7a", .9, dirt=.4), 5, simplify=False)
