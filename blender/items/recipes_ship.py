"""What lies on the bay: ships at anchor, ferries, sails, and the boats of the harbours at their docks. All of it is seen from far away (pipeline/items_over.py, data/items/tall.json); y = 0 is the water."""
import math

import numpy as np
from itemkit import Mat, kind, lin
from itemkit import fillet as rounded

WHITE = Mat("paint", "#e2e0d8", .35, wear=.08, dirt=.2)
DARK = Mat("ceramic", "#10161a", .08, wear=0, dirt=.1)
BLACK = Mat("paint", "#1a1b1d", .5, wear=.2, dirt=.3)
ALU = Mat("galv", "#b9bcbd", .4, wear=.1, dirt=.2)
ROPE = Mat("steel", "#8d9294", .4, wear=0)


FAR = [False]


def fillet(pts, r, n=2, closed=False):
    return pts if FAR[0] else rounded(pts, r, n, closed=closed)


def hull(k, L, B, up, down, m, bottom, full=.35, stern=.85, sheer=.0, rake=.12, n=11, stripe=None):
    """a hull along y, bow at -y: B wide, `up` above and `down` below the water; full: how early it reaches its width, stern: width of the transom, sheer: how much the bow stands higher"""
    FAR[0] = tiny = k.lod == 2 and L < 20                                                      # a boat far away: one skin, no bottom paint
    if k.lod == 2:
        n = 4 if tiny else 5
    ts = np.linspace(0, 1, n) ** 1.25                                                 # 0 the bow, 1 the stern
    b = lambda t: B / 2 * min(1, (max(t, .004) / full) ** .62) * (1 - (1 - stern) * max(0, (t - .55) / .45) ** 2)  # noqa: E731
    top = lambda t: up * (1 + sheer * (1 - t) ** 2)  # noqa: E731
    y = lambda t, z: -L / 2 + L * t + rake * L * max(0, 1 - t / .3) * (1 - (z + down) / (up * (1 + sheer) + down))  # noqa: E731

    def skin(lo, hi, mat):
        V, F = [], []
        zs = (0, 1) if tiny else (0, .5, 1)
        for t in ts:
            for q in zs:
                z = lo + (hi(t) - lo) * q
                w = b(t) * (.72 + .28 * np.clip((z + down) / (up + down), 0, 1) ** .5 if t < .5 else .9 + .1 * np.clip((z + down) / (up + down), 0, 1))
                V += [(-w, y(t, z), z), (w, y(t, z), z)]
        m_ = len(zs) * 2
        for i in range(len(ts) - 1):
            for q in range(len(zs) - 1):
                a = i * m_ + q * 2
                F += [[a, a + m_, a + m_ + 2, a + 2][::-1], [a + 1, a + 3, a + m_ + 3, a + m_ + 1][::-1]]
        e = (len(ts) - 1) * m_
        for q in range(len(zs) - 1):
            F += [[e + q * 2, e + q * 2 + 1, e + q * 2 + 3, e + q * 2 + 2], [q * 2 + 1, q * 2, q * 2 + 2, q * 2 + 3]]
        V = np.array(V)
        F = [f if np.dot(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]), V[f].mean(0) - [0, 0, 0]) > 0 else f[::-1] for f in F]
        k.add(V, F, mat, sharp=40, solid=False)
    if not tiny:
        skin(-down, lambda t: .12 * up, bottom)
    skin(-down if tiny else .12 * up, top, m)
    V = [(s * b(t) * .995, y(t, top(t)), top(t) - .02) for t in ts for s in (-1, 1)]    # deck
    return b, top, y, V, [[i * 2, i * 2 + 2, i * 2 + 3, i * 2 + 1] for i in range(len(ts) - 1)]


def deck(k, V, F, m, down=0.0):
    V = np.array(V) - [0, 0, down]
    F = [f if np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])[2] > 0 else f[::-1] for f in F]
    k.add(V, F, m, solid=False)


@kind("container_ship", 4, {}, "skyline", scale=(1, 1), budget=16000, coarse=6000, lit=True, own=2)
def container_ship(k):
    """at anchor in the bay, bow at -y: 0 blue, full, 1 dark green, 2 rust red, half empty, 3 black, small"""
    k.ground, k.centre = False, (0, 0)
    L, B, up = k.each([(262, 37, 13.0), (232, 32, 11.5), (216, 32, 15.0), (168, 27, 9.0)])
    c, name = k.each([("#24507f", "TIDEWAY"), ("#22473a", "GREYLAG"), ("#7a2e22", "KORVO LINE"), ("#26282c", "HALCYON")])
    m, red = Mat("paint", c, .6, wear=.12, dirt=.45, fade=.2), Mat("paint", "#7a2a20", .7, wear=.2, dirt=.4)
    b, top, y, V, F = hull(k, L, B, up, 2.5, m, red, full=.20, stern=.86, sheer=.34, rake=.05, n=15)
    deck(k, V, F, Mat("paint", "#7a3a2c", .7, dirt=.4), .3)
    if k.lod < 2:
        for s in (-1, 1):
            with k.at(s * (b(.45) * 1.004 + .06), 0, up * .56, rz=90 * s):
                with k.at(rx=90):
                    k.letters(name, "ArchivoBlack", up * .34, .05, Mat("paint", "#e6e2d8", .6, wear=.1, dirt=.3), width=L * .3)
    # the house aft
    yh, w = L * .30, B * .94
    for i in range(7):
        z = top(.8) + i * 2.9
        d, ww = 13 - i * .5, w * (1 if i < 5 else .82) if i != 6 else B * 1.02
        k.box((0, yh, z + 1.45), (ww, d, 2.9), WHITE, 0)
        if i:
            for s in (-1, 1):
                k.box((0, yh + s * (d / 2 + .03), z + 1.75), (ww * .9, .08, .95 if i < 6 else 1.5), DARK if i in (1, 3, 5) or k.lod else Mat("ceramic", lin("#ffe7bd") * .5, .1, wear=0, dirt=0, glow=True), 0)
    z = top(.8) + 20.3
    k.box((0, yh + 11, top(.85) + 11), (8, 9, 22), Mat("paint", c, .5, wear=.1, dirt=.3), 0), k.box((0, yh + 11, top(.85) + 22.4), (6, 7, 1.4), BLACK, 0)
    k.tube([(0, yh, z), (0, yh, z + 11)], .28, WHITE, 6, least=4), k.box((0, yh, z + 6), (6, .3, .3), WHITE, 0), k.tube([(0, -L * .46, top(.05)), (0, -L * .46, top(.05) + 13)], .25, WHITE, 6, least=4)
    k.lathe([(0, 0), (.5, 0), (.5, .8), (0, .9)], Mat("ceramic", lin("#fff4d8"), .3, wear=0, dirt=0, glow=True), 6, c=(0, -L * .46, top(.05) + 13), least=4), k.lathe([(0, 0), (.5, 0), (.5, .8), (0, .9)], Mat("ceramic", lin("#fff4d8"), .3, wear=0, dirt=0, glow=True), 6, c=(0, yh, z + 11), least=4)
    # boxes: whole blocks inside, single ones where one sees them
    cols = "#8a3a2a #24507f #3a6a4a #b8b4aa #c8622a #6a6e70 #7a2e2a #2f6a8a #d8a83a #8a3a2a #2a4a6a".split()
    bays = [q for q in np.arange(-L * .39, L * .40, 13.6) if abs(q - yh - 4) > 17.5]
    across, tall = int(B * .96 / 2.5), k.each([6, 5, 4, 4])
    for i, q in enumerate(bays):
        t = (q + L / 2) / L
        a = min(across, int(2 * b(max(t - .03, .02)) * .97 / 2.5))
        h = max(1, tall - int(k.r.integers(0, 2)) - (2 if i < 1 else 0)) if k.n != 2 or i % 3 else int(k.r.integers(0, 2))
        z0 = top(t) + .6
        if h == 0 or a < 3:
            continue
        for j in range(h):
            for s in (-1, 1):
                if k.lod < 2 or j % 2 == 0:
                    n = 1 if k.lod < 2 else min(2, h - j)
                    k.box((s * (a - 1) * 1.25, q, z0 + 1.3 * n + j * 2.6), (2.44, 12.19, 2.56 * n), Mat("paint", k.pick(cols), .6, wear=.1, dirt=.35), 0)
        step = 1 if k.lod == 0 else 2 if k.lod == 1 else 4
        for e in range(0, a - 2, step):
            n = min(step, a - 2 - e)
            hh = h - (1 if k.chance(.25) and h > 1 else 0)
            k.box(((e + (n - 1) / 2 - (a - 3) / 2) * 2.5, q, z0 + hh * 1.3), (2.44 * n + .06 * (n - 1), 12.19, hh * 2.6), Mat("paint", k.pick(cols), .6, wear=.1, dirt=.35), 0)
    if k.n in (2, 3):  # cranes of its own
        for q in (-L * .24, L * .02):
            k.tube([(B * .40, q, top(.4)), (B * .40, q, top(.4) + 24)], 1.2, Mat("paint", "#c9c4b4", .5, dirt=.3), 10, least=5), k.beam((B * .40, q, top(.4) + 22), (B * .38, q + 26, top(.4) + 26), 1.3, 1.3, Mat("paint", "#c9c4b4", .5, dirt=.3), bev=0)


@kind("ferry", 3, {}, "skyline", scale=(1, 1), budget=12000, coarse=3600, lit=True, own=2)
def ferry(k):
    """a commuter ferry with two hulls, 41 m, bow at -y: 0 blue and white, 1 white and green, 2 white and orange"""
    k.ground, k.centre = False, (0, 0)
    a, s_ = k.each([("#1f4f86", "#e0a83a"), ("#2a6a58", "#d9d4c4"), ("#d8662a", "#26364a")])
    m, st = Mat("paint", a, .35, wear=.06, dirt=.2), Mat("paint", s_, .4, wear=.05, dirt=.2)
    L, B = 41.0, 10.4
    for s in (-1, 1):
        with k.at(s * 3.6, 0, 0):
            _, _, _, V, F = hull(k, L, 3.2, 2.4, .8, m, BLACK, full=.35, stern=.95, sheer=.35, rake=.07, n=9)
            deck(k, V, F, ALU)
    k.box((0, 2.5, 2.9), (B, L - 9, 1.0), WHITE, 0), k.box((0, 2.5, 2.35), (B + .06, L - 9, .3), st, 0)
    lit = Mat("ceramic", lin("#fff0cf") * .42, .08, wear=0, dirt=0, glow=True)
    for f, (y0, y1, w) in enumerate(((-13.5, 17.5, B), (-9.5, 15.0, B - .8))):
        z, d = 3.4 + f * 2.6, y1 - y0
        k.prism(fillet([(-w / 2, y1), (-w / 2, y0 + 3.5), (-w * .28, y0), (w * .28, y0), (w / 2, y0 + 3.5), (w / 2, y1)][::-1], .5, 3, closed=True), z, z + 2.6, WHITE, 0)
        n = int((d - 4.5) / 1.9)
        for s in (-1, 1):
            if k.lod < 2:
                for i in range(n):
                    k.box((s * (w / 2 + .02), y0 + 4.6 + i * 1.9, z + 1.55), (.05, 1.55, 1.05), lit if (i * 7 + f) % 5 else DARK, 0)
            else:
                k.box((s * (w / 2 + .02), y0 + 3.6 + d * .42, z + 1.55), (.05, d * .82, 1.0), lit, 0)
            k.beam((s * w * .285, y0 + .12, z + 1.6), (s * (w / 2 - .06), y0 + 3.2, z + 1.6), .08, 1.0, DARK, bev=0)
        k.box((0, y0 - .01, z + 1.6), (w * .5, .08, 1.05), DARK, 0), k.box((0, y0 + d / 2, z + 2.65), (w + .5, d + .8, .12), WHITE, 0)
        for s in (-1, 1):  # rail aft
            if not k.lod:
                for q in range(5):
                    k.tube([(s * w / 2, y1 + .4, z + .3 + q * .25), (s * w / 2, y1 + 1.4, z + .3 + q * .25)], .02, ALU, 4)
    z = 8.6  # the bridge
    k.prism(fillet([(-3.0, -1), (-3.0, -6), (-1.8, -8.2), (1.8, -8.2), (3.0, -6), (3.0, -1)][::-1], .4, 3, closed=True), z, z + 2.5, WHITE, 0), k.prism(fillet([(-3.05, -2.2), (-3.05, -6), (-1.83, -8.25), (1.83, -8.25), (3.05, -6), (3.05, -2.2)][::-1], .4, 3, closed=True), z + 1.0, z + 2.0, DARK, 0)
    k.box((0, 3.5, z + .45), (B - 1.2, 11, .08), ALU, 0)
    for s in (-1, 1):
        k.box((s * 3.9, 13.5, z + .8), (1.1, 2.4, 2.4), m, .1)
        if k.lod < 2:
            for q in range(7):
                k.box((s * 1.6, -1 + q * 2.0, z + .3), (2.4, .5, .45), Mat("plastic", a, .5), 0)
            k.tube([(s * (B / 2 - .5), -7, z + 1.1), (s * (B / 2 - .5), 15, z + 1.1)], .03, ALU, 4, least=3)
    k.tube([(0, -3, z + 2.5), (0, -2.2, z + 7.2)], .16, WHITE, 6, least=4), k.box((0, -2.6, z + 5), (3.2, .15, .15), WHITE, 0), k.lathe([(0, 0), (.55, 0), (.55, .25), (0, .3)], WHITE, 12, c=(0, -3.6, z + 2.6))
    k.lathe([(0, 0), (.16, 0), (.16, .3), (0, .35)], Mat("ceramic", lin("#fff4d8"), .3, wear=0, dirt=0, glow=True), 6, c=(0, -2.2, z + 7.2), least=4)
    if k.lod < 2:
        for s in (-1, 1):
            with k.at(s * (B / 2 + .02), 4, 2.92, rz=90 * s):
                with k.at(rx=90):
                    k.letters(k.each(["GOLDEN HOUR", "PELICAN", "MARIGOLD"]), "ArchivoBlack", .6, .02, m, width=9)


def rig(k, H, y, boom, m, furled=None):
    k.tube([(0, y, .9), (0, y, H)], .075, m, 7 if not k.lod else 4, least=3)
    k.tube([(0, y, 2.1), (0, y + boom, 2.05)], .055, m, 6 if not k.lod else 4, least=3)
    if k.lod < 2:
        for s in (-1, 1):
            k.tube([(0, y, H * .98), (s * .9, y, H * .55), (s * 1.35, y + .15, 1.0)], .012 if not k.lod else .02, ROPE, 3), k.tube([(-.85, y, H * .55), (.85, y, H * .55)], .025, m, 4, least=3)
    if furled:
        k.tube([(0, y + .1, 2.28), (0, y + boom * .5, 2.26), (0, y + boom * .96, 2.16)], [.17, .14, .08], furled, 8 if not k.lod else 4, sharp=100, least=4)


@kind("sailboat", 7, {}, "skyline", scale=(.9, 1.15), budget=5000, coarse=900, own=2)
def sailboat(k):
    """under sail, leaning: bow at -y"""
    k.ground, k.centre = False, (0, 0)
    L, B, H = k.each([(11.5, 3.5, 15.5), (9.2, 3.0, 12.5), (13.4, 4.0, 18), (8.0, 2.7, 11), (12.2, 3.7, 16.5), (10.5, 3.3, 14), (15.5, 4.4, 21)])
    c, sail = k.each([("#e4e2da", "#efece2"), ("#22405f", "#f1eee4"), ("#e4e2da", "#e6e0cf"), ("#8a2f28", "#f1eee4"), ("#26282c", "#d9d4c4"), ("#e4e2da", "#f1eee4"), ("#1f3a34", "#efe6d0")])
    side = 1 if k.n % 2 else -1
    with k.at(0, 0, 0, ry=side * k.each([13, 9, 16, 7, 11, 18, 12])):
        _, top, _, V, F = hull(k, L, B, 1.05, .5, Mat("paint", c, .25, wear=.05, dirt=.15), Mat("paint", "#7a2a20" if k.n % 2 else "#1d2a3a", .6), full=.55, stern=.75, sheer=.28, rake=.10, n=9)
        deck(k, V, F, Mat("paint", "#d8d2c2", .5, dirt=.2))
        k.prism(fillet([(-B * .24, L * .10), (-B * .20, -L * .20), (0, -L * .27), (B * .20, -L * .20), (B * .24, L * .10)], .2, 2, closed=True), 1.0, 1.5, WHITE, .03), k.box((0, L * .27, 1.12), (B * .5, L * .26, .28), Mat("wood", "#a8794a", .6), .02)
        y = -L * .10
        boom = L * .40
        rig(k, H, y, boom, ALU)
        cl = Mat("canvas", sail, .8, wear=0, dirt=.05, fade=0)
        n = 7 if not k.lod else 4 if k.lod == 1 else 2

        def main(u, v):  # u along the boom, v up; it bellies to the lee side
            w = boom * .94 * (1 - v) ** .82
            return np.column_stack([-side * (.55 * np.sin(u * math.pi * .9) * (1 - v * .7) + u * 1.1 * (1 - v * .4)) * (.9 + 0 * v), y + .1 + u * w, 2.3 + v * (H - 2.6)])

        def jib(u, v):
            a, b, t = np.array([0, -L * .47, 1.5]), np.array([-side * .9, y + .3, 1.7]), np.array([0, y - .05, H * .86])
            p = a[None] * ((1 - v) * (1 - u))[:, None] + b[None] * ((1 - v) * u)[:, None] + t[None] * v[:, None]
            return p + np.column_stack([-side * .55 * np.sin(u * math.pi) * (1 - v), 0 * u, 0 * u])
        k.grid(main, n, n + 2, cl, thick=.01), k.grid(jib, n, n + 2, cl, thick=.01)


@kind("moored_sail", 7, {}, "skyline", scale=(.95, 1.05), budget=4000, coarse=620, own=2)
def moored_sail(k):
    """a sailing boat at its dock, the sail under a cover; bow at -y"""
    k.ground, k.centre = False, (0, 0)
    L, B, H = k.each([(9.5, 3.1, 13), (11, 3.5, 15), (8, 2.6, 10.5), (12.5, 3.8, 17), (10, 3.2, 13.8), (9, 2.9, 12), (11.6, 3.5, 15.6)])
    c, cov = k.each([("#e4e2da", "#24508a"), ("#e4e2da", "#1f3a34"), ("#22405f", "#c9c2ae"), ("#e4e2da", "#8a2f28"), ("#d9d2bc", "#24508a"), ("#8a2f28", "#26282c"), ("#26364a", "#24508a")])
    _, _, _, V, F = hull(k, L, B, 1.0, .5, Mat("paint", c, .25, wear=.08, dirt=.25), Mat("paint", "#1d2a3a", .6), full=.55, stern=.75, sheer=.28, rake=.10, n=8)
    deck(k, V, F, Mat("paint", "#d8d2c2", .5, dirt=.3))
    k.prism(fillet([(-B * .26, L * .12), (-B * .22, -L * .18), (0, -L * .25), (B * .22, -L * .18), (B * .26, L * .12)], .2, 2, closed=True), .95, 1.5, WHITE, .03)
    if k.lod < 2:
        for s in (-1, 1):
            k.box((s * B * .245, -L * .02, 1.27), (.03, L * .17, .16), DARK, 0)
            for q in range(5):
                k.tube([(s * B * (.33 + .1 * min(q, 2) / 2), -L * .36 + q * L * .18, 1.1), (s * B * (.33 + .1 * min(q, 2) / 2), -L * .36 + q * L * .18, 1.7)], .013, ALU, 4, detail=True)
    k.box((0, L * .28, 1.08), (B * .5, L * .26, .3), Mat("wood", "#a8794a", .7, dirt=.3), .02)
    if k.n % 3 == 0:  # a hood over the way down
        k.prism(fillet([(-B * .26, L * .02), (-B * .26, L * .12), (B * .26, L * .12), (B * .26, L * .02)], .1, 2, closed=True), 1.5, 2.0, Mat("canvas", cov, .9, wear=0, dirt=.3), .06)
    rig(k, H, -L * .10, L * .38, ALU, Mat("canvas", cov, .9, wear=0, dirt=.3, fade=.2))
    k.tube([(0, -L * .48, 1.3), (0, -L * .11, H * .96)], .05 if k.n % 2 else .015, Mat("canvas", cov, .9, wear=0) if k.n % 2 else ROPE, 5, least=3), k.tube([(0, L * .47, 1.0), (0, -L * .09, H * .99)], .012 if not k.lod else .02, ROPE, 3)


@kind("motor_yacht", 7, {}, "skyline", scale=(.95, 1.05), budget=4500, coarse=620, own=2)
def motor_yacht(k):
    """a motor boat at its dock: 0-3 yachts with a cabin, 4 an old trawler, 5 an open boat with a console, 6 one under a blue cover; bow at -y"""
    k.ground, k.centre = False, (0, 0)
    L, B, up = k.each([(12, 3.9, 1.5), (9.5, 3.2, 1.25), (15, 4.5, 1.8), (10.5, 3.5, 1.35), (11.5, 3.9, 1.7), (7.5, 2.6, .95), (8.5, 2.9, 1.1)])
    c = k.each(["#e6e4dc", "#e6e4dc", "#e6e4dc", "#1f3350", "#2a4a40", "#d9d6cc", "#e6e4dc"])
    _, top, _, V, F = hull(k, L, B, up, .5, Mat("paint", c, .22, wear=.06, dirt=.2), Mat("paint", "#1c2430", .6), full=.45, stern=.95, sheer=.35, rake=.12, n=8)
    deck(k, V, F, Mat("paint", "#dedacd", .5, dirt=.25))
    cab = lambda y0, y1, w, z0, z1, rk=.9: k.prism(fillet([(-w / 2, y1), (-w / 2, y0 + rk), (-w * .3, y0), (w * .3, y0), (w / 2, y0 + rk), (w / 2, y1)], .15, 2, closed=True), z0, z1, WHITE, .05 if k.lod == 0 else 0)  # noqa: E731
    glass = lambda y0, y1, w, z0, z1, rk=.9: k.prism(fillet([(-w / 2 - .02, y1), (-w / 2 - .02, y0 + rk), (-w * .3 - .01, y0 - .02), (w * .3 + .01, y0 - .02), (w / 2 + .02, y0 + rk), (w / 2 + .02, y1)], .15, 2, closed=True), z0, z1, DARK, 0)  # noqa: E731
    if k.n < 4:
        z = up + .05
        cab(-L * .26, L * .22, B * .78, z, z + 1.35), glass(-L * .24, L * .16, B * .78, z + .60, z + 1.12)
        k.box((0, L * .02, z + 1.4), (B * .84, L * .52, .07), WHITE, .01)
        if k.n in (0, 2):  # upper bridge
            cab(-L * .10, L * .14, B * .6, z + 1.42, z + 2.0, .6), k.box((0, -L * .10, z + 2.2), (B * .54, .05, .42), DARK, 0), k.box((0, L * .05, z + 3.35), (B * .7, L * .2, .06), Mat("canvas", "#24508a", .9, wear=0) if k.n == 0 else WHITE, .01)
            for s in (-1, 1):
                k.tube([(s * B * .3, L * .10, z + 1.9), (s * B * .3, L * .10, z + 3.35)], .025, ALU, 5, least=3), k.tube([(s * B * .3, -L * .04, z + 1.9), (s * B * .3, -L * .04, z + 3.35)], .025, ALU, 5, least=3)
        k.box((0, L * .34, up - .1), (B * .7, L * .18, .3), Mat("wood", "#a8794a", .7, dirt=.3), .02)
    elif k.n == 4:
        z = up + .05
        cab(-L * .12, L * .26, B * .66, z, z + 1.1, .4), cab(-L * .14, L * .02, B * .56, z + 1.1, z + 2.5, .4), glass(-L * .14, L * .0, B * .56, z + 1.65, z + 2.2, .4), k.box((0, -L * .06, z + 2.55), (B * .66, L * .22, .08), WHITE, .01)
        k.tube([(0, L * .05, z + 1.1), (0, L * .05, z + 5.2)], .07, Mat("wood", "#a8794a", .7), 6, least=4), k.tube([(0, L * .05, z + 1.9), (0, L * .34, z + 3.4)], .05, Mat("wood", "#a8794a", .7), 6, least=4)
    elif k.n == 5:
        k.box((0, L * .04, up + .55), (.8, .7, 1.1), WHITE, .05), k.box((0, L * .01, up + 1.3), (.76, .04, .45), DARK, 0), k.box((0, L * .16, up + .3), (1.0, .5, .5), Mat("leather", "#d9d2c0", .6), .05), k.box((0, L * .08, up + 2.05), (1.7, 1.9, .06), Mat("canvas", "#24508a", .9, wear=0), .01)
        for s in (-1, 1):
            for q in (-.8, .8):
                k.tube([(s * .75, L * .08 + q, up), (s * .75, L * .08 + q, up + 2.05)], .02, ALU, 5, least=3)
        k.box((0, L * .49, up + .1), (.45, .4, 1.0), BLACK, .06)
    else:
        k.prism(fillet([(-B * .44, L * .44), (-B * .44, -L * .12), (0, -L * .36), (B * .44, -L * .12), (B * .44, L * .44)], .3, 2, closed=True), up - .05, up + .5, Mat("canvas", "#24508a", .9, wear=0, dirt=.3, fade=.3), .15 if not k.lod else 0), k.prism(fillet([(-B * .3, L * .3), (-B * .3, -L * .05), (0, -L * .2), (B * .3, -L * .05), (B * .3, L * .3)], .3, 2, closed=True), up + .45, up + 1.05, Mat("canvas", "#24508a", .9, wear=0, dirt=.3, fade=.3), .2 if not k.lod else 0)
    if k.lod < 2:  # rail at the bow, fenders
        P = [(s * B * w, y * L, top(.1) + .55) for s, w, y in ((-1, .46, -.02), (-1, .43, -.18), (-1, .30, -.33), (-1, .05, -.44), (1, .05, -.44), (1, .30, -.33), (1, .43, -.18), (1, .46, -.02))]
        k.tube(P, .016, ALU, 5, least=3)
        for p in P[1:-1]:
            k.tube([p, (p[0], p[1] + .02, up)], .012, ALU, 4, detail=True)
        for s in (-1, 1):
            for q in (-.05, .22):
                k.lathe([(0, 0), (.10, .05), (.10, .5), (0, .56)], Mat("plastic", "#d9d6cc", .5, dirt=.4), 8, c=(s * (B / 2 + .06), q * L, up * .25))


@kind("float_dock", 4, {}, "skyline", scale=(1, 1), budget=2200, coarse=260, own=2)
def float_dock(k):
    """a piece of floating dock along x: 0 a walk of 24 by 2.4 m, 1 the same with boxes and posts for water and power, 2 a finger of 12 by 1.1 m, 3 a pile with its collar"""
    k.ground, k.centre = False, (0, 0)
    wood, con = Mat("wood_grey", "#8d8272", .9, wear=.3, dirt=.5), Mat("concrete", "#a8a49a", .9, dirt=.6)
    if k.n == 3:
        k.lathe([(0, -1.0), (.17, -1.0), (.17, 3.4), (.20, 3.4), (.0, 3.75)], Mat("concrete", "#b0aca2", .9, dirt=.6), 12, least=5), k.lathe([(.19, .5), (.26, .5), (.26, .66), (.19, .66)], BLACK, 12, least=5)
        return
    W, D = (24.0, 2.4) if k.n < 2 else (12.0, 1.1)
    parts = 1 if k.lod == 2 else 4 if k.n < 2 else 3                                  # floats, with a gap between them
    w = W / parts
    for i in range(parts):
        x, z = (i + .5) * w - W / 2, .02 * ((i * 7 + k.n) % 3 - 1) if parts > 1 else 0
        k.box((x, 0, .26 + z), (w - (.05 if parts > 1 else 0), D, .46), con, 0), k.box((x, 0, .52 + z), (w - (.05 if parts > 1 else 0), D * .96, .05), wood, 0, grain=1)
        if k.lod < 2:
            for s in (-1, 1):
                k.box((x, s * (D / 2 + .03), .42 + z), (w - .08, .06, .18), wood, 0, grain=0)
                if k.lod == 0:
                    for q in (-1, 1):
                        k.box((x + q * w * .3, s * (D / 2 - .1), .58 + z), (.24, .05, .06), ALU, .01)
    if k.n == 1:
        for x in (-9.2, 2.8) if k.lod < 2 else ():
            k.box((x, .9, .85), (1.1, .5, .6), WHITE, .03 if not k.lod else 0), k.box((x + 2.8, .95, 1.05), (.16, .16, 1.0), WHITE, .01)


GANG = (30.0, 35.0, 34.5, 35.5, 20.5)                                                 # from the float to the quay, as pipeline/items_over.py finds it
RISE = (3.2, 3.85, 3.75, 3.95, 2.6)                                                   # the quay above the water


@kind("ferry_gate", 5, {}, "skyline", scale=(1, 1), budget=9000, coarse=4500, lit=True, own=2)
def ferry_gate(k):
    """where the ferries come in: a float of 41 by 13 m with a roof and seats, tied to piles, and a bridge to the quay (at -x); the looks differ in the length of the bridge"""
    k.ground, k.centre = False, (0, 0)
    G, R = GANG[k.n], RISE[k.n]
    steel, conc, white = Mat("paint", "#3d4a52", .5, wear=.2, dirt=.4), Mat("concrete", "#b3afa4", .9, dirt=.4), Mat("paint", "#dcdbd4", .4, wear=.05, dirt=.25)
    rub, post = Mat("rubber", "#17181a", .8), Mat("galv", "#a9adae", .45, wear=.1, dirt=.25)
    L, W, D = 40.6, 12.9, 1.35                                                       # the deck lies 1.35 m above the water
    k.box((0, 0, .32), (L, W, 1.7), steel, .05 if not k.lod else 0), k.box((0, 0, D - .06), (L - .1, W - .1, .14), conc, 0)
    for s in (-1, 1):
        k.box((0, s * (W / 2 + .02), .95), (L, .08, .12), white, 0)
        if k.lod < 2:
            for i in range(9):  # fenders
                k.box((-L / 2 + 2.4 + i * 4.47, s * (W / 2 + .14), .55), (.42, .28, 1.3), rub, .04 if not k.lod else 0)
        for x in (-L * .36, L * .36):  # piles that hold it
            k.lathe([(0, -1.5), (.42, -1.5), (.42, 5.4), (.36, 5.5), (0, 5.9)], Mat("steel", "#5d5048", .8, wear=.3, dirt=.5), 14 if not k.lod else 8, c=(x, s * (W / 2 + .75), 0), least=5), k.box((x, s * (W / 2 + .4), D - .1), (1.5, 1.6, .22), steel, 0)
    # rail along the edges, open where people go on board
    runs = [(-L / 2 + .3, -8.0), (-5.0, 5.0), (8.0, L / 2 - .3)]
    for s in (-1, 1):
        for a, b in runs:
            y = s * (W / 2 - .25)
            k.tube([(a, y, D + 1.1), (b, y, D + 1.1)], .03, post, 6 if not k.lod else 4, least=3)
            if k.lod < 2:
                k.tube([(a, y, D + .15), (b, y, D + .15)], .02, post, 4, least=3)
                m = max(2, round((b - a) / (1.5 if not k.lod else 2.5)) + 1)
                for x in np.linspace(a, b, m):
                    k.box((x, y, D + .55), (.05, .05, 1.1), post, 0)
                if not k.lod:
                    for z in (.38, .6, .82):
                        k.tube([(a, y, D + z), (b, y, D + z)], .008, post, 4, least=3)
                else:
                    k.tube([(a, y, D + .6), (b, y, D + .6)], .02, post, 3, least=3)
    k.tube([(L / 2 - .3, -W / 2 + .25, D + 1.1), (L / 2 - .3, W / 2 - .25, D + 1.1)], .03, post, 6 if not k.lod else 4, least=3)
    # the roof: a thin white wing on slanted posts, lamps under it
    x0, x1, z = -11.5, 15.5, D + 3.5
    n = 9 if not k.lod else 6 if k.lod == 1 else 3
    wing = lambda u, v: np.column_stack([x0 + (x1 - x0) * u, (v - .5) * 7.6, z + .55 * np.abs(v - .5) * 2 + .12 * np.sin(u * math.pi)])  # noqa: E731
    k.grid(wing, 3, n, white, thick=.14)
    for x in np.linspace(x0 + 2.2, x1 - 2.2, 4):
        for s in (-1, 1):
            k.beam((x, s * .35, D), (x, s * 2.3, z + .3), .16, .16, post, bev=0) if k.lod < 2 else None
    lit = Mat("ceramic", lin("#fff1d6") * .55, .3, wear=0, dirt=0, glow=True)
    if k.lod < 2:
        for i in range(8):
            k.box((x0 + 1.9 + i * 3.32, 0, z - .06), (1.5, .14, .05), lit, 0)
        for i in range(5):  # seats
            x = -8.6 + i * 4.6
            k.box((x, 0, D + .45), (2.6, .5, .07), Mat("wood", "#9a6d43", .7, dirt=.2), .01)
            for q in (-1, 1):
                k.box((x + q * 1.0, 0, D + .21), (.08, .42, .42), post, 0)
        with k.at(x0 - .4, 0, z - .15, rz=-90):
            k.box((0, 0, 0), (3.1, .12, .72), Mat("paint", "#1d3b57", .5), .01 if not k.lod else 0)
            with k.at(0, -.07, 0, rx=90):
                k.letters("GATE " + "BEFGA"[k.n], "ArchivoBlack", .46, .01, Mat("paint", "#efece2", .5), width=2.7)
        for x in (-8.0, 5.0):  # steps of the ramps on both sides
            for s in (-1, 1):
                k.box((x + 1.5, s * (W / 2 - 1.1), D + .32), (2.7, 2.0, .10), post, 0), k.box((x + 1.5, s * (W / 2 - .15), D + .5), (2.7, .1, .25), Mat("paint", "#d9b13a", .5), 0)
        for s in (-1, 1):
            k.lathe([(0, 0), (.05, 0), (.05, 4.6), (0, 4.62)], post, 8, c=(17.8, s * 5.3, D), least=5), k.box((17.8, s * 5.0, D + 4.6), (.22, .7, .1), lit, 0)
    # the bridge up to the quay
    a, b = np.array([-L / 2 + 8.2, 0, D + .22]), np.array([-L / 2 - G - .6, 0, R + .06])
    m = max(4, round(np.hypot(*(b - a)[[0, 2]]) / 2.4))
    m = m if not k.lod else m // 2 if k.lod == 1 else 2
    k.beam(a, b, 2.6, .16, post, bev=0)
    P = [a + (b - a) * i / m for i in range(m + 1)]
    for s in (-1, 1):
        o, up = np.array([0, s * 1.36, 0]), np.array([0, 0, 1.35])
        k.beam(a + o, b + o, .12, .24, white, bev=0), k.beam(a + o + up, b + o + up, .12, .12, white, bev=0)
        if k.lod < 2:
            for i, p in enumerate(P):
                k.beam(p + o, p + o + up, .08, .08, white, bev=0)
                if i < m:
                    k.beam(p + o + (up if i % 2 else 0), P[i + 1] + o + (0 if i % 2 else up), .07, .07, white, bev=0)
    q = [p + [0, 0, 2.75] for p in P]
    for s in (-1, 1):
        k.beam(q[0] + [0, s * .72, 0], q[-1] + [0, s * .72, 0], 1.5, .06, white, bev=0)
        if k.lod < 2:
            for p in P[::2 if not k.lod else 3]:
                k.beam(p + [0, s * 1.4, 1.35], p + [0, s * 1.4, 2.72], .08, .08, white, bev=0)
