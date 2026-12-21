"""Playgrounds and playing fields: towers with slides, swings, spring animals, domes, nets, goals, stands, the wire fences around them, tables for chess and ping-pong."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, spline
from itemparts import lump
from recipes_block import boards
from recipes_street import netting

GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)
IRON = Mat("paint", "#1e1f20", .5, wear=.6, dirt=.45)
STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)
CHAIN = Mat("galv", "#8d9090", .55, wear=0, dirt=.4)
RUBBER = Mat("rubber", "#1d1d1e", .85, wear=.4, dirt=.7)
WOOD = Mat("wood", "#8a7152", .85, wear=.5, dirt=.5, var=.1)
CONCRETE = Mat("concrete", "#a09c94", .9, wear=.3, dirt=.6)
NET = Mat(label="wiremesh", tint="#26282a", rough=.8, metal=0, wear=0, dirt=.2)


def pc(c, rough=.38, wear=.4, fade=.2):
    """powder-coated steel of a playground: shiny once, rubbed through where hands go"""
    return Mat("paint", c, rough, wear=wear, dirt=.4, fade=fade)


def hdpe(c, fade=.25):
    return Mat("plastic_grain", c, .5, wear=.35, dirt=.4, fade=fade)


def rail(k, m, pts, r=.019, seg=9, bend=.06):
    k.tube(fillet(pts, bend, 4) if len(pts) > 2 else pts, r, m, seg)


def bars(k, m, a, b, z0, z1, n, r=.011):
    """upright bars between two rails from a to b (x, y)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for z in (z0, z1):
        k.tube([(*a, z), (*b, z)], r * 1.5, m, 8)
    for i in range(1, n + 1):
        p = a + (b - a) * i / (n + 1)
        k.tube([(*p, z0), (*p, z1)], r, m, 6)


def deck(k, m, x, y, z, w=1.12, d=1.12):
    """a platform of sheet steel with holes, dipped in rubbery plastic"""
    k.box((x, y, z - .025), (w, d, .05), m, .01, (4, 4, 1))
    for i in range(6):
        for j in range(6):
            k.box((x + (i - 2.5) * w / 6.4, y + (j - 2.5) * d / 6.4, z + .0012), (.055, .055, .002), Mat("rubber", "#15171a", .9, wear=0, dirt=.6), 0, detail=True)


def chute(k, m, p, d, z, L, w=.46, side=.17, t=.02):
    """a slide of one piece from p (x, y) at height z in the direction d (degrees), L long over the ground"""
    U = np.array([0, .06, .13, .2, .8, .87, .94, 1])
    X = np.array([-.5, -.5, -.47, -.40, .40, .47, .5, .5]) * w
    H = np.array([side - .02, side, side - .01, .0, .0, side - .01, side, side - .02])
    f = lambda v: z - (z - .24) * np.clip(1.09 * v - .09 * v ** 9, 0, 1) * np.where(v < .1, (v / .1) ** .6, 1)  # noqa: E731
    with k.at(*p, 0, rz=d):
        n = 16 if not k.lod else 6
        k.grid(lambda u, v: np.column_stack([L * v, np.interp(u, U, X), np.interp(u, U, H) + f(v)]), 14 if not k.lod else 5, n, m, thick=t, sharp=70)
        for s in (-1, 1):
            k.tube([(L * .72, s * w * .36, 0), (L * .72, s * w * .36, f(np.array([.72]))[0] - .02)], .02, GALV, 7)


def tube_slide(k, m, p, d, z, turn=250, R=.38, big=.95):
    """a closed slide that winds down: a tube with a mouth"""
    n = 26 if not k.lod else 10
    a = np.radians(np.linspace(0, turn, n))
    P = np.stack([.55 + big * np.sin(a), big * (1 - np.cos(a)), z + .36 - (z - .14) * np.linspace(0, 1, n) ** .97], -1)
    P = np.vstack([[0, 0, z + .38], P, P[-1] + (P[-1] - P[-2]) * 1.2 * [1, 1, .1]])
    with k.at(*p, 0, rz=d):
        k.tube(P, R, m, 18 if not k.lod else 9, caps=False, simplify=False)
        k.tube(P, R - .02, m.but(tint=m.tint * .55), 18 if not k.lod else 9, caps=False, simplify=False)
        for i in range(2, len(P) - 2, 5 if not k.lod else 3):  # flanges where the parts are bolted together
            t = P[i + 1] - P[i - 1]
            t = t / np.linalg.norm(t)
            k.tube([P[i] - t * .018, P[i] + t * .018], R + .028, m.but(tint=m.tint * .85), 18, caps=False, simplify=False)
        k.tube([(P[n // 2][0], P[n // 2][1], 0), (P[n // 2][0], P[n // 2][1], P[n // 2][2] - R)], .038, GALV, 9)


def roof(k, m, x, y, z, w, kind_="hip", h=.6):
    if kind_ == "hip":
        V = [(x - w / 2, y - w / 2, z), (x + w / 2, y - w / 2, z), (x + w / 2, y + w / 2, z), (x - w / 2, y + w / 2, z), (x - .06, y, z + h), (x + .06, y, z + h)]
        for a, b, c, d in ((0, 1, 5, 4), (2, 3, 4, 5)):
            q = np.array([V[a], V[b], V[c], V[d]])
            k.grid(lambda u, v, q=q: (q[0] * (1 - u)[:, None] + q[1] * u[:, None]) * (1 - v)[:, None] + (q[3] * (1 - u)[:, None] + q[2] * u[:, None]) * v[:, None] + np.column_stack([0 * u, 0 * u, -.05 * np.sin(v * math.pi)]), 5, 5, m, thick=.02, sharp=60)
        for a, b, c in ((1, 2, 5), (3, 0, 4)):
            q = np.array([V[a], V[b], V[c]])
            k.grid(lambda u, v, q=q: (q[0] * (1 - u)[:, None] + q[1] * u[:, None]) * (1 - v)[:, None] + q[2] * v[:, None] + np.column_stack([0 * u, 0 * u, -.05 * np.sin(v * math.pi)]), 5, 5, m, thick=.02, sharp=60)
    else:  # a sheet bent over, like a leaf
        k.grid(lambda u, v: np.column_stack([x + (u - .5) * w * 1.1, y + (v - .5) * w * 1.15, z + h * (1 - (2 * v - 1) ** 2) + .04 * np.cos(u * TAU)]), 6, 10, m, thick=.02, sharp=60)


# ------------------------------------------------------------------ playgrounds
@kind("play_tower", 5, {"playground": 0}, "playground", scale=(1, 1), budget=14000, coarse=1500)
def play_tower(k):
    """0 blue and yellow with a straight slide, 1 two towers in green with a bridge and a tube, 2 for the small ones, 3 timber with a net, 4 grey and orange, new"""
    post, d1, a, b, c = k.each([("#2a4f8c", "#3a3d42", "#d9a21c", "#b23127", "#2a4f8c"), ("#3b5a3c", "#4b3b2c", "#8a6a3e", "#c08a2c", "#3b5a3c"), ("#b23127", "#2f3a57", "#2f6da8", "#d9a21c", "#4c8a4a"), ("#5b5f60", "#44484a", "#7a5a38", "#4a6a4a", "#8a7152"), ("#5f6669", "#3c4043", "#d0621f", "#d8d5cb", "#8f9a9c")])
    P, D, A, B, C = pc(post), Mat("rubber", d1, .6, wear=.5, dirt=.55), hdpe(a), hdpe(b), hdpe(c)
    if k.n == 3:
        P = Mat("wood", "#8c6d47", .85, wear=.5, dirt=.45, var=.1)
    S = 1.2
    z = [1.5, 1.8, .9, 1.65, 1.8][k.n]
    towers = [(0, 0, z)] + ([(S + 2.2, 0, 1.2)] if k.n in (1, 4) else [(S, 0, .55)] if k.n == 2 else [])

    def posts(x, y, h, w=.045):
        for i in (-1, 1):
            for j in (-1, 1):
                if k.n == 3:
                    k.box((x + i * S / 2, y + j * S / 2, h / 2), (.1, .1, h), P, .008, (1, 1, 5), grain=2)
                else:
                    k.lathe(fillet([(0, 0), (w, 0), (w, h - .02), (w * .8, h), (0, h + .015)], .008), P, 14, c=(x + i * S / 2, y + j * S / 2, 0))
                    for q in (.95, z + .1) if not k.lod else ():
                        k.lathe([(w, q - .03), (w + .012, q - .025), (w + .012, q + .025), (w, q + .03)], GALV, 14, c=(x + i * S / 2, y + j * S / 2, 0), detail=True)
    for i, (x, y, h) in enumerate(towers):
        top = h + (2.05 if k.n != 2 else 1.5)
        posts(x, y, top + .1)
        deck(k, D, x, y, h, S - .08, S - .08)
        if k.n in (0, 1) or k.n == 2 and i == 0:
            roof(k, A if i == 0 else B, x, y, top - .05, S + .5, "hip", .62)
        elif k.n == 4 and i == 0:
            roof(k, A, x, y, top - .05, S + .5, "leaf", .34)
        elif k.n == 3:
            roof(k, Mat("wood_grey", "#8b7d68", .9, wear=.4, dirt=.6), x, y, top - .05, S + .5, "hip", .7)
    H = S / 2
    # the front: a straight slide or the steps
    if k.n in (0, 2, 3):
        chute(k, hdpe(k.each(["#d9a21c", "#000", "#2f6da8", "#4a6a4a", "#000"])) if k.n != 3 else Mat("steel", "#c3c6c6", .22, wear=.2, dirt=.3), (H + .02 if k.n != 2 else S * 1.5 + .02, 0) if k.n != 2 else (S * 1.5 + .02, 0), 0, z if k.n != 2 else .55, 2.55 if k.n != 2 else 1.25)
    else:
        tube_slide(k, B, (S + 2.2 + H, 0), 0, 1.2, 200, .36, .8)
        chute(k, hdpe("#4c7f4a" if k.n == 1 else "#d0621f"), (0, -H - .02), -90, z, 2.7)
    # up: steps, a ladder, a wall with holds
    if k.n in (0, 1, 4):
        n = 6
        for i in range(n):  # steps of the ramp on the left
            q = (i + .5) / n
            k.box((-H - 1.25 * (1 - q), 0, z * q), (.26, .78, .045), D, .008, (1, 3, 1))
        for s in (-1, 1):
            k.beam((-H - 1.3, s * .42, .03), (-H + .02, s * .42, z - .02), .02, .16, P, (0, 0, 1), .004)
            rail(k, P, [(-H - 1.25, s * .42, .1), (-H - 1.25, s * .42, .85), (-H, s * .42, z + .85)], .017)
    if k.n == 2:
        for i in range(3):
            k.box((-H - .15 - .25 * (2 - i), 0, .3 * (i + 1) - .12), (.27, .8, .05), D, .01, (1, 3, 1))
        for s in (-1, 1):
            k.box((-H - .4, s * .42, .42), (.78, .03, .85), A, .015, (3, 1, 3))
    if k.n == 3:  # a net to climb
        R = Mat("canvas", "#3a3c40", .9, wear=0, dirt=.4)
        for i in range(6):
            y = (i - 2.5) * .2
            k.tube([(-H - 1.3, y * 1.1, .02), (-H, y, z)], .011, R, 6)
        for i in range(1, 8):
            q = i / 8
            k.tube([(-H - 1.3 * (1 - q), -.55, z * q), (-H - 1.3 * (1 - q), .55, z * q)], .011, R, 6)
        for s in (-1, 1):
            k.box((-H - 1.3, s * .6, .3), (.1, .1, .6), P, .006, grain=2)
        k.box((-H - 1.3, 0, .06), (.1, 1.25, .1), P, .006, grain=1)
    else:  # a wall with holds behind
        n = 5
        with k.at(0, H + .03, 0, rx=-6):
            k.box((0, .10, z / 2), (S - .16, .035, z - .06), C, .012, (4, 1, 5))
            for i in range(9):
                x, q = k.u(-.42, .42), (i + .5) / 9 * (z - .3) + .1
                with k.at(x, .125, q, rx=-90, rz=k.u(0, 360)):
                    k.lathe(fillet([(0, .055), (.03, .05), (.055, .012), (.06, 0)], .01, 3), Mat("rubber", k.pick(["#c23b2b", "#d9a21c", "#2f6da8", "#4c8a4a"]), .7, wear=.4, dirt=.4), 9, sy=k.u(.6, 1))
    # walls of the platform
    for i, (x, y, h) in enumerate(towers):
        open_ = {(0, 0): {"l", "b"} | ({"r"} if k.n in (0, 3) else {"f", "r"} if k.n in (1, 4) else {"r"}), (0, 1): {"l", "r"}}[0, i]
        for side, p, q in (("f", (x - H, y - H), (x + H, y - H)), ("b", (x - H, y + H), (x + H, y + H)), ("l", (x - H, y - H), (x - H, y + H)), ("r", (x + H, y - H), (x + H, y + H))):
            if side in open_ and not (side == "b"):
                rail(k, P, [(*p, h + 1.0), (*q, h + 1.0)], .016)
                continue
            if side == "b" or i == 1 and side == "f" and k.n != 2:
                bars(k, P, p, q, h + .08, h + .95, 8)
            else:  # a panel with round windows
                e = np.array(q) - p
                deg = math.degrees(math.atan2(e[1], e[0]))
                with k.at((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, h + .52, rz=deg):
                    with k.at(rx=90):
                        w = S / 2 - .06
                        hole = [circle(.13, 18 if not k.lod else 8)[:, :2] + [s * .27, .1] for s in (-1, 1)]
                        k.prism(fillet([(-w, -.42), (w, -.42), (w, .42), (-w, .42)], .06, 4, closed=True), -.01, .01, A if k.n != 3 else P, .003, holes=hole)
    if k.n in (1, 4):  # the bridge between the towers: boards on chains
        x0, x1, z0, z1 = H, S + 2.2 - H, z, 1.2
        n = 11
        g = lambda t: z0 + (z1 - z0) * t - .22 * math.sin(math.pi * t)  # noqa: E731
        for i in range(n):
            t = (i + .5) / n
            k.box((x0 + (x1 - x0) * t, 0, g(t)), ((x1 - x0) / n - .025, S - .25, .04), D if k.n == 1 else hdpe("#8f9a9c"), .008, (1, 4, 1))
        for s in (-1, 1):
            for dz, r in ((0, .012), (.45, .010), (.88, .016)):
                k.tube([(x0 + (x1 - x0) * t, s * (S / 2 - .1), g(t) + dz) for t in np.linspace(0, 1, 9)], r, P if dz > .8 else CHAIN, 6)
            for i in range(1, n):
                t = i / n
                k.tube([(x0 + (x1 - x0) * t, s * (S / 2 - .1), g(t)), (x0 + (x1 - x0) * t, s * (S / 2 - .1), g(t) + .88)], .006, CHAIN, 5)


@kind("park_swing", 3, {"playground": 0}, "playground", scale=(1, 1), budget=5000, coarse=600)
def park_swing(k):
    """heavy frames of steel tube: 0 two bays, belts and buckets, 1 one bay with belts, 2 one bay for the smallest"""
    bays, H, W = k.each([(2, 2.6, 2.7), (1, 2.6, 2.7), (1, 2.1, 2.3)])
    m = pc(k.each(["#2a4f8c", "#b23127", "#4c8a4a"]))
    L = bays * W
    k.tube([(-L / 2 - .1, 0, H), (L / 2 + .1, 0, H)], .042, m, 12)
    for i in range(bays + 1):
        x = -L / 2 + i * W
        for s in (-1, 1):
            k.tube([(x, 0, H - .02), (x + (0 if 0 < i < bays else (.16 if i else -.16)), s * .95, 0)], .034, m, 11)
        k.box((x, 0, H - .02), (.12, .13, .12), GALV, .02)
    for i in range(bays * 2):
        x = -L / 2 + W * (.27 + .46 * (i % 2)) + W * (i // 2)
        baby = k.n == 2 or k.n == 0 and i >= 2
        z = .5 if not baby else .62
        lean = k.u(-3, 3)
        with k.at(x, 0, H - .05, rx=lean):
            zz = z - H + .05
            if not baby:
                k.grid(lambda u, v: np.column_stack([(u - .5) * .44, (v - .5) * .15, zz - .09 * np.sin(u * math.pi) ** .8 + .06]), 10, 2, RUBBER, thick=.011, sharp=60)
            else:
                k.grid(lambda u, v: np.column_stack([(.13 + .02 * v) * np.cos(u * TAU), (.11 + .02 * v) * np.sin(u * TAU), zz + .24 * v]), 16, 3, RUBBER, closed_u=True, thick=.014)
                k.box((0, 0, zz + .02), (.20, .05, .03), RUBBER, .01), k.box((0, 0, zz), (.06, .2, .025), RUBBER, .01)
            top = zz + (.05 if not baby else .24)
            for s in (-1, 1):
                e = s * (.21 if not baby else .14)
                k.tube([(e, 0, top), (s * .24, 0, 0)], .0075, CHAIN, 5)
                k.tube([(e, 0, top + .15), (e + s * .005, 0, top + 1.0)], .013, Mat("rubber", "#1f4f8a", .7, wear=.3, dirt=.4), 6) if k.n == 2 else None
                k.box((s * .24, 0, .01), (.03, .05, .06), GALV, .006)
    for i in range(bays * 2):  # the mats under them, worn hollow
        x = -L / 2 + W * (.27 + .46 * (i % 2)) + W * (i // 2)
        k.box((x, 0, .006), (.7, 1.1, .012), RUBBER.but(tint="#2a2b2c"), .004, (3, 4, 1))


def _spring(k, m, z0, z1, R=.085, r=.014, turns=5):
    n = turns * (12 if not k.lod else 6)
    t = np.linspace(0, 1, n)
    k.tube(np.stack([R * np.cos(t * turns * TAU), R * np.sin(t * turns * TAU), z0 + (z1 - z0) * t], -1), r, m, 7, simplify=False)
    for z in (z0, z1):
        k.lathe(fillet([(0, z - .012), (R + .035, z - .012), (R + .035, z + .012), (0, z + .012)], .004), GALV, 14)


@kind("spring_rider", 6, {"playground": 0}, "playground", scale=(1, 1), budget=3600, coarse=420)
def spring_rider(k):
    """cut out of plastic boards on a spring: 0 horse, 1 fish, 2 motorbike, 3 duck, 4 snail, 5 cable car"""
    shapes = [
        [(-.42, .02), (-.30, -.10), (.26, -.10), (.40, .02), (.44, .22), (.34, .16), (.24, .20), (-.10, .20), (-.20, .34), (-.24, .52), (-.32, .62), (-.36, .54), (-.52, .46), (-.54, .38), (-.44, .36), (-.42, .30)],
        [(-.50, .14), (-.34, .34), (-.05, .40), (.18, .30), (.30, .20), (.50, .40), (.46, .14), (.50, -.10), (.30, .06), (.14, -.06), (-.14, -.10), (-.38, .0)],
        [(-.50, .06), (-.46, -.08), (-.26, -.10), (-.18, .0), (.16, .0), (.24, -.10), (.46, -.08), (.50, .08), (.44, .20), (.30, .26), (.02, .22), (-.12, .34), (-.26, .46), (-.34, .44), (-.30, .32), (-.40, .22)],
        [(-.24, -.06), (.24, -.08), (.44, .10), (.50, .32), (.34, .24), (.02, .20), (-.12, .28), (-.14, .44), (-.24, .54), (-.38, .50), (-.44, .42), (-.58, .36), (-.42, .32), (-.40, .16)],
        [(-.52, -.06), (.46, -.10), (.36, .0), (.38, .22), (.26, .40), (.04, .46), (-.16, .36), (-.22, .18), (-.30, .12), (-.36, .26), (-.40, .44), (-.46, .44), (-.45, .28), (-.54, .26), (-.58, .12)],
        [(-.52, -.10), (.52, -.10), (.54, .02), (.50, .06), (.50, .36), (.56, .40), (.52, .48), (-.52, .48), (-.56, .40), (-.50, .36), (-.50, .06), (-.54, .02)],
    ]
    a, b = k.each([("#b23127", "#e2d7bd"), ("#2f6da8", "#d9a21c"), ("#2b2d30", "#c23b2b"), ("#d9a21c", "#c2571f"), ("#4c8a4a", "#8a6a3e"), ("#7a2f26", "#d8c07a")])
    q = spline(shapes[k.n], 4, closed=True) if k.n != 5 else fillet(shapes[5], .03, 3, closed=True)
    A, B = hdpe(a), hdpe(b)
    z = .50
    k.box((0, 0, .02), (.42, .42, .04), CONCRETE, .006)
    _spring(k, pc("#1f2123"), .055, .40)
    k.box((0, 0, .425), (.34, .22, .03), GALV, .004)
    for s in (-1, 1):
        with k.at(0, s * .10, z, rx=90):
            k.prism(q, -.011, .011, A, .004)
    q2 = np.array(q)
    c = q2.mean(0)
    for s in (-1, 1):  # a second colour, smaller, on the outside
        with k.at(0, s * .1165, z, rx=90):
            k.prism(c + (q2 - c) * [.62, .5], -.0055, .0055, B, .002, detail=False)
            for e in ((-.2, -.02), (.2, -.02)):
                k.lathe(fillet([(0, -.012), (.014, -.012), (.014, .012), (0, .012)], .003), STEEL, 9, c=(*e, 0), detail=True)
    k.box((.08, 0, z + (.21 if k.n != 5 else .30)), (.30, .20, .03), B, .012, (3, 2, 1))  # the seat
    if k.n == 5:
        k.box((0, 0, z + .50), (1.06, .30, .035), B, .012, (4, 2, 1))
    hx = [-.22, -.22, -.24, -.2, -.24, -.3][k.n]
    hz = z + [.42, .36, .40, .42, .30, .34][k.n]
    k.tube([(hx, -.24, hz), (hx, .24, hz)], .013, pc("#1f2123"), 8)
    for s in (-1, 1):
        k.tube([(hx, s * .15, hz), (hx, s * .25, hz)], .018, RUBBER, 8)
        k.box((-.06, s * .17, z - .04), (.12, .13, .02), B, .006)


@kind("climbing_dome", 2, {"playground": 0}, "playground", scale=(1, 1), budget=6000, coarse=900)
def climbing_dome(k):
    """0 a half ball of steel tubes, 1 taller, of rope over arches"""
    R, m = 1.65, pc(k.each(["#b23127", "#5f6669"]))
    rows = [(0, 12), (.33, 12), (.62, 12), (.85, 6), (1, 1)]
    P = []
    for j, (h, n) in enumerate(rows):
        a = h * math.pi / 2 * .97
        P.append([np.array([R * math.cos(a) * math.cos((i + .5 * (j % 2)) / n * TAU), R * math.cos(a) * math.sin((i + .5 * (j % 2)) / n * TAU), R * math.sin(a) * (1 if k.n == 0 else 1.2) + .02]) for i in range(n)])
    E = []
    for j, ring in enumerate(P):
        n = len(ring)
        if n > 1 and j:
            E += [(ring[i], ring[(i + 1) % n]) for i in range(n)]
        if j + 1 < len(P):
            up = P[j + 1]
            for p in ring:
                E += [(p, q) for q in sorted(up, key=lambda q: np.linalg.norm(q - p))[:2 if len(up) > 1 else 1]]
    for p, q in E:
        k.tube([p, q], .0135 if k.n == 0 else .010, m if k.n == 0 else Mat("canvas", "#a03227", .9, wear=.1, dirt=.4), 7, caps=False)
    for ring in P[1:-1]:
        for p in ring:
            with k.at(*p):
                k.lathe(fillet([(0, -.026), (.026, -.018), (.026, .018), (0, .026)], .01), GALV if k.n == 0 else Mat("plastic", "#1d1e20", .5, wear=.3, dirt=.4), 9)
    if k.n == 1:
        for i in range(3):
            a = i / 3 * math.pi
            k.tube([(R * 1.06 * math.cos(t) * math.cos(a), R * 1.06 * math.cos(t) * math.sin(a), R * 1.27 * math.sin(t)) for t in np.linspace(0, math.pi, 21)], .034, m, 11)


@kind("rope_pyramid", 2, {"playground": 0}, "playground", scale=(1, 1), budget=7000, coarse=1000)
def rope_pyramid(k):
    """a mast with a net of ropes around it"""
    H, R, n = k.each([(4.2, 2.6, 8), (3.4, 2.2, 6)])
    rope, m = Mat("canvas", k.each(["#8f2a22", "#23262b"]), .9, wear=.1, dirt=.4), pc(k.each(["#5f6669", "#d9a21c"]))
    k.lathe(fillet([(0, 0), (.07, 0), (.07, H), (.05, H + .06), (0, H + .08)], .02), m, 14)
    c = [np.array([math.cos(i / n * TAU), math.sin(i / n * TAU), 0]) for i in range(n)]
    top = np.array([0, 0, H - .1])
    for i, d in enumerate(c):
        a = d * R + [0, 0, .12]
        k.tube([d * (R + .1), a, top], .011, rope, 6)
        k.lathe(fillet([(0, 0), (.09, 0), (.08, .05), (.03, .1), (0, .1)], .012), GALV, 10, c=tuple(d * (R + .1)))
        k.tube([top * [1, 1, .62], a + (top - a) * .28], .009, rope, 5)
        k.tube([top * [1, 1, .33], a + (top - a) * .10], .009, rope, 5)
        for q in range(1, 9):
            t = q / 9
            b = c[(i + 1) % n] * R + [0, 0, .12]
            p0, p1 = a + (top - a) * t, b + (top - b) * t
            k.tube([p0, (p0 + p1) / 2 - [0, 0, .03 * (1 - t)], p1], .009, rope, 5)
        for t, h in ((.10, .33), (.28, .62)):
            for q in (.35, .7):
                f = lambda d_, q=q, t=t, h=h: (lambda a_: a_ + (top - a_) * t + (top * [1, 1, h] - (a_ + (top - a_) * t)) * q)(d_ * R + [0, 0, .12])  # noqa: E731
                k.tube([f(d), f(c[(i + 1) % n])], .008, rope, 5)


@kind("seesaw", 2, {"playground": 0}, "playground", scale=(1, 1), budget=2500, coarse=320)
def seesaw(k):
    m, s = pc(k.each(["#2a4f8c", "#4c8a4a"])), hdpe(k.each(["#d9a21c", "#c23b2b"]))
    for y in (-.2, .2):
        k.tube(fillet([(-.32, y, 0), (-.05, y, .56), (.05, y, .56), (.32, y, 0)], .05, 3), .022, m, 9)
    k.tube([(0, -.24, .55), (0, .24, .55)], .026, GALV, 9)
    with k.at(0, 0, .58, ry=k.each([9, -7])):
        k.tube([(-1.45, 0, 0), (1.45, 0, 0)], .042, m, 11)
        for e in (-1, 1):
            k.box((e * 1.28, 0, .06), (.34, .25, .035), s, .014, (3, 2, 1))
            rail(k, m, [(e * 1.02, -.15, .02), (e * 1.02, -.15, .24), (e * 1.02, .15, .24), (e * 1.02, .15, .02)], .014, 8, .05)
            k.lathe(fillet([(0, -.12), (.07, -.12), (.07, -.05), (0, -.03)], .015), RUBBER, 12, c=(e * 1.38, 0, 0))


@kind("spinner", 3, {"playground": 0}, "playground", scale=(1, 1), budget=3600, coarse=420)
def spinner(k):
    """what turns: 0 a round deck with rails, 1 a bowl to sit in, 2 a pole to stand on"""
    m, a = pc(k.each(["#b23127", "#d0621f", "#2a4f8c"])), hdpe(k.each(["#2f6da8", "#4c8a4a", "#d9a21c"]))
    if k.n == 0:
        R = 1.05
        k.lathe(fillet([(0, .08), (R - .05, .08), (R, .11), (R, .15), (R - .03, .17), (0, .17)], .012), Mat("steel", "#8f9394", .45, wear=.4, dirt=.5), 36)
        k.lathe([(0, 0), (.2, 0), (.2, .09), (0, .09)], GALV, 16)
        for i in range(5):
            with k.at(rz=i * 72):
                rail(k, m, [(R - .12, -.18, .16), (R - .12, -.18, .82), (R - .12, .18, .82), (R - .12, .18, .16)], .017, 9, .08)
        for i in range(6):
            with k.at(rz=i * 60):
                k.box((.55, 0, .1715), (.7, .03, .002), RUBBER, 0, detail=True)
    elif k.n == 1:
        with k.at(0, 0, .28, rx=14, ry=9):
            k.lathe(fillet([(0, 0), (.25, .01), (.42, .12), (.46, .30), (.44, .31), (.39, .14), (.23, .035), (0, .025)], .02, 3), a, 30)
        k.lathe(fillet([(0, 0), (.09, 0), (.07, .06), (.05, .30), (0, .30)], .01), GALV, 14)
    else:
        k.lathe(fillet([(0, .06), (.3, .06), (.31, .09), (.3, .11), (0, .12)], .01), a, 26), k.lathe([(0, 0), (.06, 0), (.06, .07), (0, .07)], GALV, 12)
        k.tube(fillet([(0, 0, .1), (0, 0, 1.55), (.18, 0, 1.75), (.18, 0, 1.95)], .1, 4), .024, m, 10)
        k.tube([(-.24, 0, 1.18), (.24, 0, 1.18)], .015, m, 8)


@kind("monkey_bars", 3, {"playground": 0}, "playground", scale=(1, 1), budget=4500, coarse=480)
def monkey_bars(k):
    """0 a ladder overhead, 1 rings, 2 an arch"""
    m, H, L = pc(k.each(["#4c8a4a", "#2a4f8c", "#d0621f"])), k.each([2.15, 2.25, 2.0]), 2.9
    f = lambda t: H + (.35 * math.sin(math.pi * t) if k.n == 2 else 0)  # noqa: E731
    for s in (-1, 1):
        for x in (-1, 1):
            k.tube([(x * L / 2, s * .42, 0), (x * L / 2, s * .42, H + .02)], .034, m, 11)
            for j in range(4):
                if s > 0:
                    k.tube([(x * L / 2, -.42, .35 + j * .36), (x * L / 2, .42, .35 + j * .36)], .015, m, 8)
        k.tube([(-L / 2 + L * t, s * .42, f(t)) for t in np.linspace(0, 1, 9)], .026, m, 10)
    n = 9
    for i in range(1, n):
        x = -L / 2 + L * i / n
        if k.n != 1:
            k.tube([(x, -.42, f(i / n)), (x, .42, f(i / n))], .0145, STEEL if k.n else m, 8)
        elif i % 2:
            k.tube([(x, -.42, H), (x, .42, H)], .018, m, 8), k.tube([(x, 0, H), (x + k.u(-.03, .03), 0, H - .3)], .006, CHAIN, 5)
            k.tube([(x + .085 * math.sin(t), .0, H - .39 + .085 * math.cos(t)) for t in np.linspace(0, TAU, 18, endpoint=False)], .012, hdpe("#d9a21c"), 7, closed=True, up=(0, 1, 0))


@kind("balance_posts", 3, {"playground": 0}, "playground", scale=(1, 1), budget=3000, coarse=380)
def balance_posts(k):
    """0 stumps to hop on, 1 a beam, 2 pods on poles"""
    if k.n == 0:
        for i in range(7):
            r, h, x, y = k.u(.13, .19), k.u(.18, .5), (i - 3) * .52 + k.u(-.06, .06), .3 * math.sin(i * 1.3) + k.u(-.08, .08)
            with k.warp(lump(.012, .12, i)):
                k.lathe(fillet([(0, 0), (r * 1.04, 0), (r, h - .015), (r - .015, h), (0, h)], .01), Mat("wood", "#7d6548", .95, wear=.5, dirt=.6, var=.12), 16, c=(x, y, 0))
            k.lathe([(0, h + .001), (r * .93, h + .001)][::-1], Mat("wood", "#a58a62", .9, wear=.6, dirt=.5), 16, c=(x, y, 0))
    elif k.n == 1:
        with k.at(0, 0, 0, rz=4):
            k.box((0, 0, .32), (2.9, .14, .14), WOOD, .012, (7, 1, 1), grain=0)
            for x in (-1.2, 0, 1.2):
                k.box((x, 0, .13), (.14, .3, .25), WOOD.but(tint="#6b5539"), .01, grain=2)
    else:
        for i in range(5):
            h, x, y = .18 + .11 * i, (i - 2) * .62, .22 * (-1) ** i
            k.lathe([(.035, 0), (.035, h)], GALV, 10, c=(x, y, 0))
            k.lathe(fillet([(0, h - .02), (.16, h - .02), (.185, h + .01), (.17, h + .035), (0, h + .05)], .012, 3), hdpe(["#c23b2b", "#d9a21c", "#4c8a4a", "#2f6da8", "#d0621f"][i]), 22, c=(x, y, 0))


@kind("sand_box", 2, {"playground": 0}, "playground", scale=(1, 1), budget=4500, coarse=600)
def sand_box(k):
    """sand between timbers, with what was left in it"""
    W, D = k.each([(3.0, 2.4), (2.4, 2.4)])
    m = k.each([WOOD, Mat("wood_grey", "#8b8377", .9, wear=.4, dirt=.6, var=.08)])
    for s in (-1, 1):
        k.box((0, s * (D / 2 - .07), .12), (W, .14, .24), m, .012, (6, 1, 1), grain=0), k.box((s * (W / 2 - .07), 0, .12), (.14, D - .28, .24), m, .012, (1, 5, 1), grain=1)
    r = np.random.default_rng(5 + k.n)
    A = [(r.uniform(-W / 2, W / 2), r.uniform(-D / 2, D / 2), r.uniform(.2, .42), r.uniform(-.05, .09)) for _ in range(16)]
    hill = lambda x, y: .14 + sum(h * np.exp(-((x - a) ** 2 + (y - b) ** 2) / s ** 2) for a, b, s, h in A)  # noqa: E731
    f = lambda u, v: np.column_stack([(u - .5) * (W - .26), (v - .5) * (D - .26), hill((u - .5) * (W - .26), (v - .5) * (D - .26))])  # noqa: E731
    k.grid(f, 26, 22, Mat("concrete", "#c9b48c", 1, wear=0, dirt=.12, var=.05), sharp=80)
    for i in range(3):
        x, y = k.u(-W / 2 + .4, W / 2 - .4), k.u(-D / 2 + .4, D / 2 - .4)
        c = hdpe(k.pick(["#c23b2b", "#2f6da8", "#d9a21c", "#4c8a4a"]))
        with k.at(x, y, hill(x, y) - .01, rx=k.u(-14, 14), ry=k.u(-14, 14), rz=k.u(0, 360)):
            if i == 0:
                k.lathe(fillet([(0, 0), (.055, 0), (.075, .13), (.08, .135), (.07, .13), (.05, .01), (0, .01)], .004), c, 16)
                k.tube([(.076 * math.cos(t), .076 * math.sin(t) * .3 - .02, .13 + .07 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], .003, c, 5)
            elif i == 1:
                k.box((0, 0, .02), (.07, .09, .012), c, .005), k.tube([(0, .05, .022), (0, .17, .03)], .007, c, 6)
            else:
                k.box((0, 0, .06), (.2, .09, .05), c, .015), k.box((.05, 0, .11), (.07, .085, .06), c, .012)
                for a in (-.06, .06):
                    for b in (-1, 1):
                        with k.at(a, b * .05, .035, rx=90):
                            k.lathe(fillet([(0, -.012), (.034, -.012), (.034, .012), (0, .012)], .005), RUBBER, 12)


@kind("play_panel", 3, {"playground": 0}, "playground", scale=(1, 1), budget=3800, coarse=420)
def play_panel(k):
    """a board to play at: 0 a wheel and gears, 1 a shop counter, 2 drums"""
    a, b, c = k.each([("#2f6da8", "#d9a21c", "#c23b2b"), ("#4c8a4a", "#e2d7bd", "#c2571f"), ("#d9a21c", "#2f6da8", "#4c8a4a")])
    A, B, C = hdpe(a), hdpe(b), hdpe(c)
    for s in (-1, 1):
        k.lathe(fillet([(0, 0), (.045, 0), (.045, 1.32), (0, 1.35)], .012), pc("#5f6669"), 12, c=(s * .62, 0, 0))
    if k.n == 2:
        for i, (x, r, h) in enumerate(((-.36, .17, .62), (0, .14, .74), (.34, .19, .54))):
            k.lathe(fillet([(0, 0), (r * .8, 0), (r, h - .02), (r - .01, h), (0, h + .012)], .01), [A, B, C][i], 24, c=(x, -.1, 0))
        k.tube([(-.62, 0, 1.2), (.62, 0, 1.2)], .02, pc("#5f6669"), 9)
        for i in range(6):
            k.tube([(-.42 + i * .17, 0, 1.18), (-.42 + i * .17, 0, .95 - .03 * i)], .016, STEEL, 9)
        return
    with k.at(0, 0, .74, rx=90):
        hole = [circle(.15, 20)[:, :2] + [.3, .18]] if k.n == 0 else [np.array([(-.4, .0), (.4, .0), (.4, .34), (-.4, .34)])]
        k.prism(fillet([(-.57, -.5), (.57, -.5), (.57, .5), (-.57, .5)], .07, 4, closed=True), -.011, .011, A, .004, holes=hole)
    if k.n == 0:
        for (x, z, r, n), m in zip(((-.3, .92, .16, 10), (-.08, .74, .12, 8), (-.34, .62, .13, 8)), (B, C, B)):
            q = [((r if i % 2 < 1 else r * .84) * math.cos(t / (2 * n) * TAU + .2), (r if i % 2 < 1 else r * .84) * math.sin(t / (2 * n) * TAU + .2)) for i, t in enumerate(range(2 * n))]
            with k.at(x, -.02, z, rx=90):
                k.prism(q, -.008, .008, m, .003), k.lathe(fillet([(0, -.0), (.02, 0), (.02, .02), (0, .024)], .004), STEEL, 10)
        k.tube([(.3 + .13 * math.cos(t), -.05, .5 + .13 * math.sin(t)) for t in np.linspace(0, TAU, 24, endpoint=False)], .014, C, 8, closed=True, up=(0, 1, 0))
        for i in range(3):
            t = i / 3 * TAU + .4
            k.tube([(.3, -.05, .5), (.3 + .13 * math.cos(t), -.05, .5 + .13 * math.sin(t))], .010, C, 7)
    else:
        k.box((0, -.13, .72), (1.0, .28, .03), B, .012, (4, 2, 1))
        k.grid(lambda u, v: np.column_stack([(u - .5) * 1.2, -.02 - .3 * v, 1.26 - .14 * v ** 1.5]), 12, 4, C, thick=.014)


# ------------------------------------------------------------------ playing fields
@kind("court_hoop", 4, {"playground": 0}, "sport", scale=(1, 1), budget=4500, coarse=520)
def court_hoop(k):
    """a basket on a bent post set in the ground; the origin is under the board, the court lies towards the front"""
    k.centre = (0, 0)
    H = 3.05
    m = k.each([GALV, pc("#1f2b3f"), GALV, IRON])
    back = 1.2
    k.tube(fillet([(0, back, 0), (0, back, H - .1), (0, .1, H + .38)], .7, 7), .057, m, 13)
    k.lathe(fillet([(0, 0), (.13, 0), (.13, .015), (.06, .03), (.06, .05)], .006), m, 14, c=(0, back, 0))
    for s in (-1, 1):
        k.tube([(0, back, H - .55), (s * .30, .05, H + .15)], .014, m, 7), k.tube([(0, .45, H + .25), (s * .30, .05, H + .75)], .014, m, 7)
    kind_ = k.n
    w, h = 1.37, .89
    red = Mat("paint", k.each(["#b8322a", "#e6e3da", "#24375a", "#b8322a"]), .45, wear=.6, dirt=.3)
    if kind_ == 1:  # a fan of cast aluminium
        q = np.array([(-.44, -.1), (.44, -.1), (.68, .25), (.68, .52), (.40, .80), (-.40, .80), (-.68, .52), (-.68, .25)])
        with k.at(0, .02, H, rx=90):
            k.prism(fillet(q, .12, 4, closed=True), -.02, .02, Mat("paint", "#d7d6cf", .5, wear=.6, dirt=.45), .008)
        for i in range(5):
            k.box(((i - 2) * .24, -.004, H + .33), (.02, .012, .7), Mat("paint", "#d7d6cf", .5, wear=.6, dirt=.45), .004)
    elif kind_ == 2:  # steel with holes
        k.box((0, .02, H + h / 2 - .1), (w, .03, h), GALV, .008, (5, 1, 4))
        for i in range(17):
            for j in range(10):
                k.box(((i - 8) * .078, .0035, H + .0 + (j - .5) * .085 - .04), (.03, .002, .03), Mat("rubber", "#17181a", .95, wear=0, dirt=0), 0, detail=True)
    else:
        k.box((0, .02, H + h / 2 - .1), (w, .035, h), Mat("paint", "#dfddd5", .45, wear=.5, dirt=.45), .008, (5, 1, 4))
    if kind_ != 1:
        for x0, z0, ww, hh in ((0, H - .1 + .025, w - .02, .05), (0, H + h - .1 - .025, w - .02, .05), (-w / 2 + .03, H + h / 2 - .1, .05, h - .1), (w / 2 - .03, H + h / 2 - .1, .05, h - .1)):
            k.box((x0, .0005, z0), (ww, .004, hh), red, 0)
    for x0, z0, ww, hh in ((0, H + .46, .60, .05), (0, H + .03, .60, .05), (-.275, H + .245, .05, .38), (.275, H + .245, .05, .38)):
        k.box((x0, .0005 if kind_ != 1 else -.001, z0), (ww, .004, hh), red, 0)
    r, R = Mat("paint", "#c4501c", .4, wear=.55, dirt=.3), .229
    yc = -.15 - R
    k.tube(circle(R, 28, H, 0, yc), .009, r, 7, closed=True, up=(0, 0, 1), simplify=False)
    k.tube(circle(R, 28, H - .03, 0, yc), .008, r, 6, closed=True, up=(0, 0, 1), simplify=False) if kind_ in (0, 2) else None
    k.box((0, -.01, H - .02), (.18, .03, .14), r, .004), k.box((0, -.08, H - .006), (.13, .15, .009), r, .002)
    if kind_ in (0, 1, 3):
        N = 12
        f = lambda a, t: (R * (1 - .42 * t ** .8) * math.cos(a), yc + R * (1 - .42 * t ** .8) * math.sin(a), H - .01 - .42 * t)  # noqa: E731
        chain = kind_ != 1
        for i in range(N):
            for s in (-1, 1):
                k.tube([f((i + s * q * .5) / N * TAU, q / 4) for q in range(5)], .0035 if not chain else .0045, Mat("straw", "#e2dfd4", .9, wear=0, dirt=.35) if not chain else CHAIN, 4, caps=False, simplify=False)


@kind("tennis_net", 3, {"playground": 0}, "sport", scale=(1, 1), budget=3000, coarse=700)
def tennis_net(k):
    """12.8 m of net between two posts, held down in the middle: 0 green posts, 1 black, 2 a low one for pickleball on feet, 6.1 m"""
    if k.n < 2:
        L, h0, h1, m = 12.8, 1.07, .914, pc(k.each(["#2e4a3a", "#232527", "#000"]))
    else:
        L, h0, h1, m = 6.7, .914, .86, pc("#2b2d30")
    n = 16
    f = lambda t: h1 + (h0 - h1) * (2 * abs(t - .5)) ** 1.6  # noqa: E731
    for i in range(n):
        a, b = i / n, (i + 1) / n
        xa, xb = (a - .5) * L, (b - .5) * L
        netting(k, ((xa, 0, .03), (xb, 0, .03), (xb, 0, f(b) - .05), (xa, 0, f(a) - .05)), "wiremesh", NET)
    k.grid(lambda u, v: np.column_stack([(u - .5) * L, .006 * np.sin(v * TAU), h1 + (h0 - h1) * np.abs(2 * u - 1) ** 1.6 - .03 + .032 * np.cos(v * TAU)]), n, 6, Mat("canvas", "#dedbd0", .9, wear=.1, dirt=.35), uv01=False)
    if k.n < 2:
        k.grid(lambda u, v: np.column_stack([(v - .5) * .05, 0 * u - .004, .01 + (h1 - .05) * u]), 5, 1, Mat("canvas", "#dedbd0", .9, wear=.1, dirt=.35, cut=True))
    for s in (-1, 1):
        x = s * (L / 2 + .05)
        k.lathe(fillet([(0, 0), (.045, 0), (.045, h0 + .02), (.04, h0 + .05), (0, h0 + .06)], .01), m, 14, c=(x, 0, 0))
        if k.n < 2:
            k.lathe(fillet([(0, 0), (.09, 0), (.09, .012), (.05, .02)], .004), m, 14, c=(x, 0, 0))
        else:
            k.tube([(x, -.36, .03), (x, .36, .03)], .022, m, 9)
            for e in (-.36, .36):
                k.lathe(fillet([(0, -.02), (.028, -.02), (.028, .02), (0, .02)], .006), RUBBER, 10, c=(x, e, .03))
    if k.n < 2:  # the winch
        k.box((L / 2 + .05, -.06, .7), (.07, .06, .1), GALV, .008), k.tube([(L / 2 + .05, -.09, .7), (L / 2 + .05, -.13, .7), (L / 2 + .05, -.13, .58)], .009, GALV, 7)


@kind("soccer_goal", 4, {"playground": 0}, "sport", scale=(1, 1), budget=4000, coarse=700)
def soccer_goal(k):
    """0 a full one, 1 for the young, 2 a small folding one, 3 steel without a net, for a yard"""
    W, H, D = k.each([(7.32, 2.44, 2.0), (4.9, 1.98, 1.6), (1.85, 1.22, .9), (3.0, 2.0, 1.1)])
    m = k.each([Mat("paint", "#e6e4dd", .4, wear=.4, dirt=.45), Mat("paint", "#e6e4dd", .4, wear=.4, dirt=.45), pc("#d0621f"), GALV])
    r = k.each([.055, .05, .018, .04])
    rail(k, m, [(-W / 2, 0, 0), (-W / 2, 0, H), (W / 2, 0, H), (W / 2, 0, 0)], r, 12, .03)
    for s in (-1, 1):
        x = s * W / 2
        rail(k, m, [(x, 0, H - .02), (x, D * .45, H - .02), (x, D, .03), (x, 0, .03)] if k.n != 2 else [(x, 0, H), (x, D, .02), (x, 0, .02)], r * .55, 9, .05)
    k.tube([(-W / 2, D, .03), (W / 2, D, .03)], r * .55, m, 9)
    if k.n == 3:
        return
    net = Mat(label="wiremesh", tint="#d9d7cd" if k.n != 2 else "#26282a", rough=.9, metal=0, wear=0, dirt=.25)
    n = max(2, int(W / 1.2))
    e = D * .45 if k.n != 2 else .02
    for i in range(n):
        a, b = -W / 2 + W * i / n, -W / 2 + W * (i + 1) / n
        netting(k, ((a, D, .04), (b, D, .04), (b, e, H - .03), (a, e, H - .03)), "wiremesh", net)
        if k.n != 2:
            netting(k, ((a, e, H - .03), (b, e, H - .03), (b, .02, H - .03), (a, .02, H - .03)), "wiremesh", net)
    for s in (-1, 1):
        x = s * W / 2
        netting(k, ((x, .02, .04), (x, D, .04), (x, e, H - .03), (x, .02, H - .03)), "wiremesh", net)
    if k.n < 2:
        for s in (-1, 1):
            k.grid(lambda u, v: np.column_stack([s * W * .3 + (u - .5) * .55, D - .08 + (v - .5) * .3, .05 + .09 * np.sin(u * math.pi) ** .5 * np.sin(v * math.pi) ** .5]), 8, 5, Mat("canvas", "#a8824a", .9, wear=.2, dirt=.5))


@kind("backstop", 2, {"playground": 0}, "sport", scale=(1, 1), budget=6500, coarse=900)
def backstop(k):
    """the high fence behind home plate: three fields, the middle one across; the batter stands at the origin's front"""
    H, m = k.each([(5.0, GALV), (4.2, pc("#2e4a3a"))])
    P = [(-4.6, -3.0), (-2.6, .6), (2.6, .6), (4.6, -3.0)]
    lab = Mat(label="chainlink", tint="#c9cbc9" if k.n == 0 else "#3f5a4a", rough=.5, metal=.6, wear=0, dirt=.3)
    for i, (a, b) in enumerate(zip(P, P[1:])):
        a, b = np.array(a), np.array(b)
        n = 2 if i != 1 else 3
        for j in range(n):
            p, q = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            netting(k, ((*p, .05), (*q, .05), (*q, H), (*p, H)), "chainlink", lab)
            k.tube([(*p, 0), (*p, H + .04)], .036, m, 11)
            k.tube([(*p, H), (*q, H)], .022, m, 9), k.tube([(*p, H * .5), (*q, H * .5)], .022, m, 9), k.tube([(*p, .07), (*q, .07)], .018, m, 8)
        if i == 1:
            boards(k, WOOD.but(tint="#4a5f4c"), (a[0], a[1] - .06), (b[0], b[1] - .06), .02, .95, 5, .04, .006)
            for j in range(3):  # the hood
                p, q = a + (b - a) * j / 3, a + (b - a) * (j + 1) / 3
                netting(k, ((*p, H), (*q, H), (q[0], q[1] - 1.4, H + .7), (p[0], p[1] - 1.4, H + .7)), "chainlink", lab)
                k.tube([(*p, H), (p[0], p[1] - 1.4, H + .7)], .022, m, 9)
            k.tube([(*b, H), (b[0], b[1] - 1.4, H + .7)], .022, m, 9), k.tube([(a[0], a[1] - 1.4, H + .7), (b[0], b[1] - 1.4, H + .7)], .022, m, 9)
    k.tube([(*P[-1], 0), (*P[-1], H + .04)], .036, m, 11)


@kind("bleachers", 4, {"playground": 0}, "sport", scale=(1, 1), budget=6000, coarse=600)
def bleachers(k):
    """rows of aluminium planks on frames, 0 four rows, 1 three, 2 a team's bench, 3 old wood on concrete"""
    rows, L = k.each([(4, 4.6), (3, 6.4), (1, 4.6), (3, 4.6)])
    al = Mat("galv", "#b9bcbb", .42, wear=.2, dirt=.45) if k.n != 3 else Mat("wood_grey", "#867b6b", .9, wear=.5, dirt=.6, var=.1)
    fr = k.each([GALV, GALV, pc("#2e4a3a"), CONCRETE])
    for r in range(rows):
        y, z = r * .62, .43 + r * .2
        for e in (-.07, .07) if k.n == 3 else (0,):
            k.box((0, y + e, z), (L, .24 if k.n != 3 else .12, .04), al, .006, (8, 1, 1), grain=0)
        if r and k.n != 3:
            k.box((0, y - .30, z - .30), (L, .24, .035), al, .006, (8, 1, 1), grain=0)
    n = max(2, int(L / 1.6))
    for i in range(n + 1):
        x = -L / 2 + .25 + (L - .5) * i / n
        if k.n == 3:
            for r in range(rows):
                k.box((x, r * .62, (.41 + r * .2) / 2), (.2, .3, .41 + r * .2), CONCRETE, .015, (1, 1, 2))
            continue
        for r in range(rows):
            k.tube([(x, r * .62, 0), (x, r * .62, .41 + r * .2)], .022, fr, 8)
        if rows > 1:
            k.tube([(x, -.1, .03), (x, (rows - 1) * .62 + .15, .03)], .022, fr, 8), k.tube([(x, 0, .1), (x, (rows - 1) * .62, .30 + (rows - 1) * .2)], .018, fr, 8)
        else:
            k.box((x, 0, .015), (.10, .42, .03), fr, .004)
    if k.n == 2:
        for i in range(n + 1):
            x = -L / 2 + .25 + (L - .5) * i / n
            k.tube([(x, .1, .4), (x, .17, .86)], .018, fr, 8)
        k.box((0, .155, .78), (L, .025, .18), al, .006, (8, 1, 1), grain=0)
    if k.n == 0:
        y, z = 3 * .62 + .2, 1.03
        for x in np.linspace(-L / 2, L / 2, 4):
            k.tube([(x, y, .4), (x, y, z + .95)], .019, GALV, 8)
        for q in (.45, .95):
            k.tube([(-L / 2, y, z + q), (L / 2, y, z + q)], .017, GALV, 8)


@kind("court_fence", 6, {"playground": 0}, "sport", scale=(1, 1), budget=2200, coarse=260)
def court_fence(k):
    """3 m of wire fence, continues along x (post at the left end): 0 to 2 galvanised, 3.05 m high (1 with a gate, 2 mended), 3 green and 3.05 m, 4 green with a wind screen, 5 only 1.2 m high"""
    k.centre = (0, 0)
    W, H = 3.0, 3.05 if k.n != 5 else 1.2
    m = GALV if k.n in (0, 1, 2, 5) else pc("#28402f", .5)
    lab = Mat(label="chainlink", tint="#c6c9c7" if k.n in (0, 1, 2, 5) else "#33503c", rough=.5, metal=.6, wear=0, dirt=.3)
    k.lathe(fillet([(0, 0), (.03, 0), (.03, H + .02), (.036, H + .03), (.03, H + .07), (0, H + .08)], .008), m, 11, c=(-W / 2, 0, 0))
    k.lathe(fillet([(0, 0), (.09, 0), (.07, .035), (0, .04)], .01), CONCRETE, 12, c=(-W / 2, 0, 0))
    k.tube([(-W / 2, 0, H), (W / 2, 0, H)], .021, m, 9)
    if k.n != 1:
        k.tube([(-W / 2, 0, .06), (W / 2, 0, .06)], .004 if k.n != 4 else .021, CHAIN if k.n != 4 else m, 5)
        if H > 2:
            k.tube([(-W / 2, 0, H / 2), (W / 2, 0, H / 2)], .021, m, 9)
        netting(k, ((-W / 2, -.026, .04), (W / 2, -.026, .04), (W / 2, -.026, H), (-W / 2, -.026, H)), "chainlink", lab)
    else:  # a gate stands ajar
        k.tube([(-.55, 0, 0), (-.55, 0, H)], .03, m, 10), k.tube([(.6, 0, 0), (.6, 0, H)], .03, m, 10), k.tube([(-.55, 0, 2.12), (.6, 0, 2.12)], .021, m, 9)
        for a, b, z in ((-W / 2, -.55, .04), (.6, W / 2, .04), (-.55, .6, 2.14)):
            netting(k, ((a, -.026, z), (b, -.026, z), (b, -.026, H), (a, -.026, H)), "chainlink", lab)
        with k.at(-.53, 0, 0, rz=-38):
            rail(k, m, [(.03, 0, .08), (.03, 0, 2.06), (1.06, 0, 2.06), (1.06, 0, .08), (.03, 0, .08)], .019, 9, .06)
            netting(k, ((.04, -.02, .1), (1.05, -.02, .1), (1.05, -.02, 2.04), (.04, -.02, 2.04)), "chainlink", lab)
            k.box((1.04, -.03, 1.0), (.06, .03, .14), GALV, .006)
    if k.n == 2:  # a patch where somebody climbed through
        netting(k, ((-.3, -.033, .1), (.5, -.034, .05), (.55, -.034, .8), (-.25, -.033, .85)), "chainlink", lab)
    if k.n == 4:
        c = Mat("canvas", "#1f3a2b", .9, wear=.1, dirt=.35, cut=True)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .1), -.045 - .02 * np.sin(u * 7) * np.sin(v * math.pi), .28 + 1.95 * v + .02 * np.sin(u * math.pi * 6) * (2 * v - 1) ** 2]), 14, 6, c)
        for x in np.linspace(-W / 2 + .08, W / 2 - .08, 7):
            for z in (.29, 2.22):
                k.box((x, -.05, z), (.018, .008, .018), STEEL, .001, detail=True)


@kind("chess_table", 3, {"playground": 0, "park": 1}, "seating", scale=(1, 1), budget=4000, coarse=420)
def chess_table(k):
    """a table with a board let into it and its stools: 0 concrete, 1 steel, 2 granite"""
    m = k.each([CONCRETE, pc("#2e4a3a"), Mat("concrete", "#6f6a66", .45, wear=.1, dirt=.4)])
    k.lathe(fillet([(0, 0), (.22, 0), (.20, .04), (.11, .12), (.10, .62), (.18, .70), (0, .70)], .02), m, 20)
    if k.n == 1:
        k.lathe(fillet([(0, .70), (.46, .70), (.47, .72), (.46, .74), (0, .74)], .008), m, 30)
    else:
        k.box((0, 0, .74), (.86, .86, .08), m, .015, (3, 3, 1))
    top = .741 if k.n == 1 else .7805
    a, b = Mat("ceramic", "#d9d4c4", .35, wear=.2, dirt=.4), Mat("ceramic", ["#5a2f28", "#25272a", "#2b2c2e"][k.n], .35, wear=.2, dirt=.4)
    s = .054
    for i in range(8):
        for j in range(8):
            k.box(((i - 3.5) * s, (j - 3.5) * s, top + .001), (s - .001, s - .001, .004), a if (i + j) % 2 else b, 0)
    for i in range(4 if k.n != 1 else 2):
        with k.at(rz=i * (90 if k.n != 1 else 180)):
            k.lathe(fillet([(0, 0), (.13, 0), (.10, .05), (.08, .1), (.08, .38), (.17, .42), (.175, .47), (0, .47)], .015), m, 18, c=(0, -.82, 0))


@kind("pingpong_table", 3, {"playground": 0, "park": 1}, "sport", scale=(1, 1), budget=3500, coarse=360)
def pingpong_table(k):
    """for outdoors: 0 concrete with a steel net, 1 blue on a frame, 2 green, folded away"""
    c = k.each(["#8b8f8c", "#27517f", "#2f5a44"])
    top, line = Mat("paint", c, .55, wear=.4, dirt=.45), Mat("paint", "#dcdad2", .5, wear=.6, dirt=.3)
    if k.n == 2:
        for s in (-1, 1):
            with k.at(0, s * .16, .16, rx=90 - s * 5):
                k.box((0, .70, 0), (1.525, 1.36, .025), top, .004, (4, 4, 1))
                for x, w in ((-.75, .02), (0, .006), (.75, .02)):
                    k.box((x, .70, -s * .0135), (w, 1.34, .002), line, 0)
        for x in (-.6, .6):
            k.tube([(x, -.34, .08), (x, .34, .08)], .02, IRON, 8), k.tube([(x, 0, .08), (x, 0, .75)], .02, IRON, 8)
            for y in (-.34, .34):
                with k.at(x, y, .05, rx=90, rz=90):
                    k.lathe(fillet([(0, -.015), (.05, -.015), (.05, .015), (0, .015)], .005), RUBBER, 14)
        return
    L, W, H = 2.74, 1.525, .76
    k.box((0, 0, H - .03), (L, W, .06 if k.n == 0 else .03), CONCRETE.but(tint="#8f9490") if k.n == 0 else top, .012 if k.n == 0 else .004, (6, 4, 1))
    z = H + (.0012 if k.n == 0 else -.0138)
    for a in ((0, W / 2 - .01, L, .02), (0, -W / 2 + .01, L, .02), (0, 0, L, .004), (L / 2 - .01, 0, .02, W), (-L / 2 + .01, 0, .02, W)):
        k.box((a[0], a[1], z), (a[2] - .004, a[3] - .004 if a[3] > .01 else a[3], .002), line, 0)
    if k.n == 0:
        for x in (-.85, .85):
            k.box((x, 0, (H - .06) / 2), (.16, 1.0, H - .06), CONCRETE, .02, (1, 3, 3))
        k.box((0, 0, H + .08), (.012, W + .1, .15), GALV, .003, (1, 5, 1))
    else:
        for x in (-1.0, 1.0):
            for y in (-.55, .55):
                k.tube([(x, y, 0), (x, y, H - .04)], .022, IRON, 8)
            k.tube([(x, -.55, .2), (x, .55, .2)], .016, IRON, 7)
        k.box((0, 0, H - .06), (2.4, 1.2, .04), IRON, .006)
        netting(k, ((0, -W / 2 - .08, H + .0), (0, W / 2 + .08, H), (0, W / 2 + .08, H + .15), (0, -W / 2 - .08, H + .15)), "wiremesh", NET)
        for s in (-1, 1):
            k.box((0, s * (W / 2 + .06), H + .05), (.03, .05, .2), IRON, .005)


@kind("fitness_bar", 4, {"playground": 0, "park": 1}, "sport", scale=(1, 1), budget=3000, coarse=360)
def fitness_bar(k):
    """0 chin-up bars of three heights, 1 parallel bars, 2 a bench for sit-ups, 3 steps"""
    m = pc(k.each(["#5f6669", "#2e4a3a", "#2a4f8c", "#5f6669"]))
    if k.n == 0:
        xs, hs = (-1.35, -.45, .45, 1.35), (1.7, 2.05, 2.35)
        for i, x in enumerate(xs):
            h = max(hs[max(0, i - 1)], hs[min(2, i)])
            k.lathe(fillet([(0, 0), (.045, 0), (.045, h + .06), (0, h + .1)], .015), m, 13, c=(x, 0, 0))
        for i, h in enumerate(hs):
            k.tube([(xs[i], 0, h), (xs[i + 1], 0, h)], .0165, STEEL, 10)
    elif k.n == 1:
        for s in (-1, 1):
            rail(k, m, [(-1.0, s * .28, 0), (-1.0, s * .28, 1.25), (1.0, s * .28, 1.25), (1.0, s * .28, 0)], .024, 11, .12)
    elif k.n == 2:
        with k.at(0, 0, .5, ry=12):
            for y in (-.12, 0, .12):
                k.box((0, y, 0), (1.45, .11, .035), WOOD, .008, (4, 1, 1), grain=0)
        k.tube([(-.6, 0, 0), (-.6, 0, .60)], .04, m, 11), k.tube([(.55, 0, 0), (.55, 0, .37)], .04, m, 11), k.tube([(.76, 0, .25), (.76, 0, .56)], .03, m, 9)
        k.tube([(.76, -.22, .55), (.76, .22, .55)], .03, RUBBER, 9)
    else:
        for i, h in enumerate((.3, .45, .6)):
            k.box(((i - 1) * .72, 0, h - .03), (.6, .42, .06), WOOD, .01, (2, 2, 1), grain=0)
            for x in (-.22, .22):
                k.tube([((i - 1) * .72 + x, 0, 0), ((i - 1) * .72 + x, 0, h - .06)], .028, m, 9)
