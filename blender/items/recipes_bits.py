"""Small signs of what happens in the street, and the carts of supermarkets."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin
from recipes_street import netting

CHROME = Mat("steel", "#b0b3b4", .32, wear=.3, dirt=.45)
GALV = Mat("galv", "#a2a5a3", .45, wear=.3, dirt=.5)


@kind("car_glass", 5, {}, "litter", scale=(.9, 1.1), budget=3000, coarse=110)
def car_glass(k):
    """what is left of a side window: small cubes of glass, most of them in one heap; 3 dark privacy glass, 4 swept against the kerb"""
    g = np.random.default_rng(k.n + 5)
    n = k.each([230, 150, 240, 190, 210])
    c = lin(k.each(["#a8cdc4", "#9cc4bc", "#b4d0c6", "#3a4442", "#a8cdc4"]))
    if k.lod:
        n //= 5
    for part, share, sx, sy in ((0, .6, .16, .11), (1, .4, .42, .24)):
        m = int(n * share)
        s = (g.uniform(.004, .0085, (m, 3)) * (1 if not k.lod else 1.9)) * [1.2, 1, .8]
        p = g.normal(0, 1, (m, 2)) * [sx, sy * (.35 if k.n == 4 else 1)]
        a = g.uniform(0, TAU, m)
        C, S = np.cos(a), np.sin(a)
        q = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 2), (1, -1, 2), (1, 1, 2), (-1, 1, 2)], float)
        lift = np.where(g.random(m) < (.3 if part == 0 else 0), g.uniform(.006, .014, m), 0)
        L = q[None] * s[:, None]
        V = np.stack([L[..., 0] * C[:, None] - L[..., 1] * S[:, None] + p[:, :1], L[..., 0] * S[:, None] + L[..., 1] * C[:, None] + p[:, 1:], L[..., 2] + lift[:, None]], -1)
        F = np.array([(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        k.add(V.reshape(-1, 3), (F[None] + np.arange(m)[:, None, None] * 8).reshape(-1, 4), Mat("ceramic", c * [1.0, .85][part], .06, wear=0, dirt=.05, var=.25), sharp=20)


def cart(k, x, pl, near):
    """a cart that stands in a row of others, pushed in from +x; near: this one is seen whole"""
    A = lambda a, y, z: np.array([x + a, y, z])  # noqa: E731
    zb, zt = .50, .98
    b = [A(-.44, -.17, zb + .06), A(.34, -.22, zb), A(.34, .22, zb), A(-.44, .17, zb + .06)]
    t = [A(-.56, -.20, zt - .10), A(.42, -.29, zt), A(.42, .29, zt), A(-.56, .20, zt - .10)]
    net = Mat(label="wiremesh", rough=.35, metal=.85, wear=0, dirt=.35)
    netting(k, [b[0], b[1], t[1], t[0]], "wiremesh", net), netting(k, [b[2], b[3], t[3], t[2]], "wiremesh", net)
    if near:
        netting(k, [b[3], b[0], t[0], t[3]], "wiremesh", net), netting(k, [b[3], b[2], b[1], b[0]], "wiremesh", net)
    k.tube(fillet([t[1], t[0], t[3], t[2]], [0, .04, .04, 0]), .0055, CHROME, 6), k.tube([*b, b[0]], .004, CHROME, 4, detail=not near)
    for p, q in zip(b, t):
        k.tube([p, q], .0035, CHROME, 4, detail=True)
    for s in (-1, 1):
        k.tube(fillet([A(.42, s * .285, zt), A(.52, s * .285, zt + .05), A(.53, s * .27, zt + .05)], .02), .009, CHROME, 6)
        k.tube([A(.42, s * .28, zt - .02), A(.44, s * .27, .52), A(.42, s * .26, .17), A(-.44, s * .13, .17), A(-.5, s * .12, .2)], .0115, CHROME, 6)
        for a, y in ((.40, .255), (-.42, .135)):
            k.box(A(a + .01, s * y, .11), (.022, .036, .10), GALV, .002)
            with k.at(*A(a + .02, s * y, .060), rx=90):
                k.lathe([(0, -.013), (.056, -.013), (.060, -.008), (.060, .008), (.056, .013), (0, .013)], Mat("rubber", "#55575a", .7, dirt=.8), 12)
    k.tube([A(.53, -.28, zt + .05), A(.53, .28, zt + .05)], .013, pl, 8)
    k.box(A(.31, 0, zt - .25), (.1, .36, .004), pl, .001, detail=not near)


def nested(k, x0, n, pl, turn=0):
    for i in range(n):
        with k.at(0, k.u(-.012, .012), 0, rz=k.u(-1.2, 1.2) + turn):
            cart(k, x0 + i * .235, pl, i in (0, n - 1))


@kind("cart_row", 4, {}, "carts", scale=(1, 1), budget=15000, coarse=900)
def cart_row(k):
    """carts pushed into each other, along x, the handles at +x"""
    n = k.each([8, 5, 11, 3])
    pl = Mat("plastic", k.each(["#c4261d", "#1f5fa8", "#2a7a4a", "#c4261d"]), .45, wear=.7, dirt=.4)
    nested(k, -(n - 1) * .235 / 2, n, pl)


@kind("cart_corral", 4, {}, "carts", scale=(1, 1), budget=16000, coarse=1000)
def cart_corral(k):
    """the pen on a bay of a supermarket's lot where carts are left; along x, open at +x"""
    L, W = 4.6, 1.55
    m = [GALV, Mat("paint", "#c9a21c", .45, wear=.5, dirt=.4), GALV, Mat("paint", "#2a6a4a", .45, wear=.5, dirt=.4)][k.n]
    for s in (-1, 1):
        for z in (.45, .86):
            k.tube([(L / 2, s * W / 2, z), (-L / 2, s * W / 2, z)], .024, m, 9)
        for x in (-L / 2, -L / 6, L / 6, L / 2):
            k.tube([(x, s * W / 2, 0), (x, s * W / 2, .885)], .026, m, 9), k.box((x, s * W / 2, .006), (.14, .14, .012), m, .002)
    for z in (.45, .86):
        k.tube([(-L / 2, -W / 2, z), (-L / 2, W / 2, z)], .024, m, 9)
    k.tube([(-L / 2, 0, 0), (-L / 2, 0, 2.35)], .026, m, 9)
    c = pl = Mat("plastic", k.each(["#c4261d", "#1f5fa8", "#2a7a4a", "#c4261d"]), .45, wear=.5, dirt=.3)
    k.box((-L / 2, 0, 2.02), (.03, .62, .62), c.but(layer="paint"), .006)
    for s in (90, -90):
        with k.at(-L / 2, 0, 0, rz=s):
            with k.at(0, -.0156, 2.12, rx=90):
                k.letters("CARTS", "ArchivoBlack", .11, .002, Mat("paint", "#f3efe4", .4, wear=.2, dirt=.2), width=.5)
            with k.at(0, -.0156, 1.92, rx=90):
                k.letters("thank you", "Inter", .055, .002, Mat("paint", "#f3efe4", .4, wear=.2, dirt=.2), detail=True)
    a, b = k.each([(6, 3), (4, 0), (8, 2), (2, 5)])
    if a:
        with k.at(0, -.36, 0):
            nested(k, -1.65, a, pl)
    if b:
        with k.at(0, .36, 0):
            nested(k, -1.65, b, pl)
    if k.n in (1, 3):  # one that was only pushed towards it
        with k.at(1.4, .25, 0, rz=38):
            cart(k, 0, pl, True)
