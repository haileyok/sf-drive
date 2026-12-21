"""Plants that people train up the fronts of their houses: over the garage door, and as a narrow column where a front has no more bare wall than that."""
import math

import numpy as np
from itemkit import Mat, kind, lin, spline, vnoise
from recipes_flora import blooms, double, unit
from recipes_front import foliage, sprig

OLD, WIRE = Mat("wood_grey", "#7a6652", .95, wear=0, dirt=.2), Mat("galv", "#8a8c8c", .5, wear=.3, dirt=.3)


def grow(k, sp, W, H, f, flowers, depth=.16):
    """leaves of one sort where f says, and its flowers: `flowers` of them (bracts, stars, grapes ...)"""
    flat = sp in ("fig", "ivy")
    pts = foliage(k, sp if sp != "coral" else "bougainvillea", W, H, f, depth if not flat else .05)
    g, far = np.random.default_rng((k.seed, 1)), (1, 2.2, 3.2)[k.lod]

    def spot(i, m=7, off=.05, more=.16, dx=.12):
        u, v, d = pts[(i * m) % len(pts)]
        return np.array([(u - .5) * W + g.uniform(-dx, dx), -off - more * max(0, min(1, d)) * g.uniform(.3, 1), v * H + g.uniform(-dx, dx)])
    if sp in ("bougainvillea", "coral"):
        for i in range(flowers // (1, 6, 14)[k.lod]):
            sprig(k, "bract_0" if sp == "bougainvillea" else "bract_1", spot(i), (g.uniform(-.8, .8), -g.uniform(.3, 1), g.uniform(-.9, .7)), g.uniform(.11, .19) * far, unit(np.array([0, -1, .6]) + g.normal(0, .3, 3)), .35, .2, np.clip(g.uniform(.65, 1.15) * np.ones(3), 0, 1.2), 2 if k.lod < 2 else 1, rough=.7)
    elif sp == "wisteria":
        for i in range(flowers if not k.lod else flowers // 2):
            p = spot(i, 5, .08, .14, .1)
            l, m = g.uniform(.20, .40), min(26, 1000 // flowers)
            t, q = np.linspace(0, 1, m), np.arange(m) * 2.39996
            o = np.column_stack([np.cos(q), np.sin(q), 0 * q])
            blooms(k, p - [0, 0, 1] * (l * t)[:, None] + o * (.042 * (1.08 - t) ** .7)[:, None], o + [0, 0, -.3], .022, 3, ("#a894e4", "#c0b0f0", "#8c78d0"), cup=.3, wide=1.1, seed=20 + i, share=.35)
    elif sp == "rose":
        c = ("#e8a8b4", "#f0c4c8", "#d8808e") if k.n % 2 else ("#f0e4cc", "#f4d8b8", "#f0ece0")
        for i in range(flowers if not k.lod else flowers // 2):
            double(k, spot(i, 7, .12, .12), (g.uniform(-.6, .6), -1, g.uniform(-.3, .6)), g.uniform(.026, .042) * (1 if not k.lod else 1.4), c, ((1, 7, 78), (.7, 5, 46)), w=.42, seed=30 + i)
    elif not flat:
        r, c, cup, wide, eye = {"jasmine": (.012, ("#f4f2ea", "#ece8e0"), .05, .7, "#e8e0b0"), "trumpet": (.034, ("#d8381c", "#e8562c"), .5, .8, "#f0a83a"), "potato": (.0170, ("#f0eef2", "#e4e0ec"), .05, .8, "#e8c83a")}[sp]
        P, N = [], []
        for i in range(flowers // 4):
            p = spot(i, 7, .10, .17)
            for _ in range(4):
                P.append(p + g.normal(0, .03, 3) * [1, .5, 1]), N.append((g.uniform(-.6, .6), -1, g.uniform(-.3, .6)))
        blooms(k, np.array(P), unit(np.array(N)), r, 5, c, cup=cup, wide=wide, seed=5, share=.35, eye=eye, eye_r=.22)


def stems(k, P, m, r, spread=.035):
    """old stems wound round each other along P, from the ground up"""
    g = np.random.default_rng((k.seed, 9))
    P = spline(P, 7)
    s = np.linspace(0, 1, len(P))
    for i in range(m):
        a = g.uniform(0, 6.28) + s * g.uniform(4, 9)
        Q = P + np.column_stack([np.cos(a), 0 * a, .3 * np.sin(a)]) * spread * (1 - .4 * s)[:, None] + np.column_stack([0 * a, -.012 * (1 + np.sin(a)), 0 * a])
        k.tube(Q, r * g.uniform(.6, 1.1) * (1 - .65 * s), OLD, 7 if i == 0 else 5)


HEAD, DOOR = 2.25, 1.32                                                                    # of the garage door: how high, half its width; fixtures.ts lays the plant over real ones by these


@kind("garage_vine", 8, {"garage_top": 5}, "flowers", scale=(1, 1), budget=8300, coarse=1200, grown=True, mount=(0, 0))
def garage_vine(k):
    """grown up one side of a garage door and along above it: bougainvillea, wisteria, star jasmine up both sides, red trumpet vine, potato vine, a climbing rose, coral bougainvillea, creeping fig shorn round the opening. Even looks climb on the left as one looks at the house, odd ones on the right"""
    sp, F, th, both = k.each([("bougainvillea", 520, .42, 0), ("wisteria", 34, .34, 0), ("jasmine", 260, .30, 1), ("trumpet", 84, .38, 0), ("potato", 210, .40, 0), ("rose", 44, .34, 0), ("coral", 470, .36, 0), ("fig", 0, .44, 1)])
    s = -1 if k.n % 2 == 0 else 1
    W, H, x0, sd = 3.5, 3.15, s * (DOOR + .17), k.seed % 977

    def f(u, v):
        x, z = (u - .5) * W, v * H
        e = (vnoise(np.array([[x * 1.7, z * 1.7, 0]]), .5, sd)[0] - .5) * 1.1
        t = (x * -s + DOOR) / (2 * DOOR)                                                   # 0 above the stem, 1 at the far end
        if sp == "fig":                                                                    # shorn: straight along the opening
            if z < HEAD + .03 and abs(x) < DOOR + .03:
                return 0
            return min(1, 1.2 * (1 - max(0, z - HEAD - .28) / .42) + e * .5) * min(1, max(0, (DOOR + .34 + e * .1 - abs(x)) * 6))
        h = th * (1 - .45 * max(0, t) ** 2) if not both else th
        c = HEAD + .07 + h * .85 + .05 * math.sin(x * 3 + sd)
        over = 1 - abs(z - c) / h + e * .55 if both or t < 1.05 + e * .2 else 0
        up = (1 - abs(x - x0) / .20 + e * .5) * min(1, max(0, (z - .75) * 1.3)) if z < c else 0
        if both and z < c:
            up = max(up, (1 - abs(x + x0) / .20 + e * .5) * min(1, max(0, (z - .95) * 1.3)))
        if z < HEAD - .16 - e * .12 and abs(x) < DOOR + .02:                               # some hangs down before the door, but one still drives in
            return 0
        return max(over, up)
    if sp != "fig":
        for q in (s, -s) if both else (s,):
            x = q * (DOOR + .17)
            stems(k, [(x, -.05, 0), (x + .02 * q, -.045, .8), (x - .02 * q, -.04, 1.6), (x, -.04, HEAD), (x - q * .35, -.05, HEAD + .30), (x - q * 1.2, -.05, HEAD + .36), (x - q * (2.4 if not both else 1.45), -.05, HEAD + .33)], 3 if sp != "jasmine" else 2, .030 if sp in ("bougainvillea", "wisteria", "coral") else .017)
        for z in (HEAD + .20, HEAD + .52):                                                 # wires that hold it
            k.tube([(-DOOR - .1, -.03, z), (DOOR + .1, -.03, z)], .002, WIRE, 3, detail=True)
    grow(k, sp, W, H, f, F)


@kind("vine_column", 8, {"wall_climb": 6}, "flowers", scale=(1, 1), budget=8300, coarse=1100, grown=True, mount=(0, 0))
def vine_column(k):
    """a climber in a narrow strip of wall beside a door or between two windows: bougainvillea to the first floor, jasmine on wires, creeping fig up to the eaves, ivy, a climbing rose, coral bougainvillea, wisteria that only opens at the top, potato vine"""
    sp, W, H, F, low = k.each([("bougainvillea", 1.15, 4.3, 430, 1.4), ("jasmine", .72, 3.1, 260, .35), ("fig", .95, 4.9, 0, -1), ("ivy", .85, 3.7, 0, -1), ("rose", .95, 2.8, 40, .5),
                                     ("coral", .90, 3.3, 360, .9), ("wisteria", 1.25, 4.2, 30, 2.3), ("potato", .85, 2.5, 170, .4)])
    sd = k.seed % 971

    def f(u, v):
        z = v * H
        e = (vnoise(np.array([[u * W * 1.8, z * 1.6, 0]]), .5, sd)[0] - .5) * 1.2
        w = .92 if low < 0 else .55 + .45 * min(1, max(0, (z - low) / 1.1))                # wider where it gets the sun
        if low < 0:                                                                        # no strip with plumb sides
            a, b = vnoise(np.array([[0, z * .8, 5], [0, z * .7, 31]]), .5, sd)[:2]
            w, u = w * (.52 + .62 * a), u - .34 * (b - .5)
        top = min(1, (H - z) / (.5 if low >= 0 else .9))
        return (1 - abs(u - .5) * 2 / w + e * .6) * min(1, max(0, (z - low) * 1.5)) * (.35 + .65 * top) if z > low else 0
    if sp == "jasmine":
        for x in (-.26, 0, .26):
            k.tube([(x, -.03, .06), (x, -.03, H - .1)], .0022, WIRE, 4)
    if low >= 0:
        stems(k, [(0, -.05, 0), (.03, -.045, H * .22), (-.03, -.04, H * .45), (.02, -.04, H * .7), (0, -.04, H * .88)], 3 if sp in ("wisteria", "bougainvillea") else 2, .034 if sp == "wisteria" else .026 if low > .8 else .014, .04 if low > .8 else .02)
        if sp in ("bougainvillea", "wisteria", "coral", "rose"):
            for i in range(3):
                q, z = k.r.choice([-1, 1]), H * k.u(.4, .7)
                k.tube(spline([(0, -.045, z), (q * W * .2, -.05, z + .25), (q * W * .4, -.05, z + .4 + k.u(0, .3))], 5), .007, OLD, 5, detail=True)
    grow(k, sp, W, H, f, F)
