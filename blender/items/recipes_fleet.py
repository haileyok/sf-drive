"""Old ships that never leave their pier, and the boats that work in the harbour: a steam ferry that is offices now, a paddle boat for dinners, tugs, the fire brigade's boat, the pilots', boats for crabs.
Bow at -y, y = 0 is the water; put down by pipeline/items_over.py. All names on them are invented."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin
from recipes_ship import ALU, BLACK, DARK, ROPE, WHITE, deck, hull

LIT = Mat("ceramic", lin("#fff0cf") * .42, .08, wear=0, dirt=0, glow=True)
CREAM = Mat("paint", "#e4dfcf", .45, wear=.12, dirt=.35)
WOOD = Mat("wood", "#a07a4e", .65, wear=.2, dirt=.3)
STEEL = Mat("galv", "#9da2a4", .45, wear=.2, dirt=.4)
RUBBER = Mat("rubber", "#17181a", .85, wear=.1, dirt=.4)
RED = Mat("paint", "#a8261e", .4, wear=.1, dirt=.35)


def lens(L, B, blunt=.5, n=18, y0=0.0):
    """the outline of a deck that is pointed at both ends"""
    t = np.linspace(0, 1, n)
    b = B / 2 * np.sin(np.pi * np.clip(t, .012, .988)) ** blunt
    y = -L / 2 + L * t + y0
    return [(a, c) for a, c in zip(b, y)] + [(-a, c) for a, c in zip(b[::-1], y[::-1])]


def rail(k, P, z, h=1.0, rows=3, m=WHITE, step=1.6, closed=True, r=.022):
    """posts and bars along the edge of a deck; only a hand rail from afar"""
    P = [np.array([p[0], p[1], z]) for p in P]
    if closed:
        P = P + [P[0]]
    k.tube([p + [0, 0, h] for p in P], r * 1.3 if k.lod < 2 else .05, m, 5, least=3)
    if k.lod == 2:
        return
    for i in range(rows if not k.lod else 1):
        k.tube([p + [0, 0, h * (i + .4) / rows] for p in P], r * .55, m, 4, least=3, detail=k.lod == 0 and i % 2 == 1)
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, round(np.linalg.norm(b - a) / (step if not k.lod else step * 3.2)))
        for i in range(n):
            q = a + (b - a) * i / n
            k.box(tuple(q + [0, 0, h / 2]), (.035, .035, h), m, 0)


def panes(k, x, y0, y1, z, h, w=.9, gap=.5, m=None, lit=5, t=.06):
    """a row of windows in a long wall at x"""
    n = max(1, int((y1 - y0 + gap) / (w + gap)))
    if k.lod == 2:
        k.box((x, (y0 + y1) / 2, z), (t, y1 - y0, h * .8), m or DARK, 0)
        return
    p = (y1 - y0 + gap) / n
    for i in range(n):
        y = y0 + p * i + w / 2
        k.box((x, y, z), (t, w, h), LIT if (i * 7 + int(z * 3)) % lit == 0 else m or DARK, 0)
        if not k.lod:
            s = 1 if x > 0 else -1
            k.box((x - s * .012, y, z), (t, w + .14, h + .14), CREAM, 0), k.box((x + s * t * .55, y, z), (.02, .045, h), CREAM, 0, detail=True)


def tyres(k, x, ys, z, r=.38):
    for y in ys:
        for s in (-1, 1):
            with k.at(s * x, y, z, ry=90):
                k.lathe([(r * .55, -.12), (r, -.12), (r * 1.05, 0), (r, .12), (r * .55, .12)], RUBBER, 14 if not k.lod else 7, least=5)
            k.tube([(s * x, y, z + r), (s * (x - .1), y, z + r + .9)], .015, ROPE, 3)


# ------------------------------------------------------------------ old ships
@kind("old_ferry", 1, {}, "skyline", scale=(1, 1), budget=17500, coarse=5200, lit=True, own=2)
def old_ferry(k):
    """a double-ended steam ferry of a hundred years ago, 76 m: two white decks over a black hull, a wheelhouse at both ends, one tall stack; lamps on in its rooms"""
    k.ground, k.centre = False, (0, 0)
    L, B = 76.0, 17.6
    blk, buff = Mat("paint", "#22262a", .55, wear=.25, dirt=.5), Mat("paint", "#c08a3e", .5, wear=.15, dirt=.4)
    n = 22 if not k.lod else 14 if k.lod == 1 else 10
    P = lens(L, B, .42, n)
    k.prism([(a * .86, b * .97) for a, b in P], -1.2, 1.5, blk, 0), k.prism([(a * .90, b * .985) for a, b in P], .0, .35, Mat("paint", "#7a2a20", .7, wear=.2, dirt=.4), 0)
    k.prism(P, 1.5, 2.1, blk, .06 if not k.lod else 0), k.prism([(a * 1.004, b * 1.001) for a, b in P], 1.80, 1.95, buff, 0)
    # main deck: a long house with round ends, open bows for wagons
    H = lens(L - 9, B - .6, .34, n)
    k.prism(H, 2.1, 6.0, CREAM, .04 if not k.lod else 0), k.prism(lens(L - 5, B + .7, .40, n), 6.0, 6.22, CREAM, .03 if not k.lod else 0)
    for s in (-1, 1):
        panes(k, s * (B / 2 - .28), -20.5, 20.5, 4.35, 1.5, 1.15, .75)
        with k.at(0, s * (L / 2 - 4.62), 0):    # the wide doors at both ends
            k.box((0, 0, 3.75), (5.4, .5, 3.1), DARK, 0)
            for x in (-1.8, 0, 1.8):
                k.box((x, s * .27, 3.75), (.14, .10, 3.1), CREAM, 0)
            k.box((0, s * .28, 5.4), (6.0, .10, .24), CREAM, 0)
    # cabin deck, promenade round it
    H2 = lens(L - 17, B - 4.4, .30, n)
    k.prism(H2, 6.22, 9.3, CREAM, .04 if not k.lod else 0), k.prism(lens(L - 9, B - .4, .38, n), 9.3, 9.5, CREAM, .03 if not k.lod else 0)
    for s in (-1, 1):
        panes(k, s * (B / 2 - 2.18), -17.5, 17.5, 7.95, 1.35, .85, .55, lit=4)
    E = lens(L - 5.6, B + .3, .40, 13 if not k.lod else 9)
    rail(k, E, 6.22, 1.05, 3, WHITE, 1.7)
    posts = lens(L - 9.8, B - .9, .38, 24 if not k.lod else 12)
    if k.lod < 2:
        for a, b in posts:
            k.box((a, b, 7.75), (.13, .13, 3.1), WHITE, 0)
        rail(k, lens(L - 10, B - .9, .38, 11), 9.5, .95, 2, WHITE, 2.4) if not k.lod else k.tube([(*q, 10.45) for q in lens(L - 10, B - .9, .38, 11)], .04, WHITE, 3, closed=True, least=3)
    # texas: skylights, boats, benches, two wheelhouses, the stack
    k.box((0, 0, 10.15), (4.2, 32, 1.3), CREAM, .04 if not k.lod else 0), k.box((0, 0, 10.9), (4.8, 32.6, .16), Mat("paint", "#5a5e5e", .7, dirt=.4), 0)
    for s in (-1, 1):
        panes(k, s * 2.13, -14.5, 14.5, 10.3, .7, 1.2, 1.1, lit=7)
        with k.at(0, s * (L / 2 - 14.5), 9.5):  # a wheelhouse with windows all round
            q = [(2.1 * math.cos(a), 2.1 * math.sin(a)) for a in np.linspace(0, TAU, 9)[:-1] + TAU / 16]
            k.prism(q, 0, 1.3, CREAM, 0), k.prism([(a * .97, b * .97) for a, b in q], 1.3, 2.35, DARK, 0), k.prism([(a * 1.16, b * 1.16) for a, b in q], 2.35, 2.52, CREAM, .03 if not k.lod else 0), k.lathe([(0, 2.52), (2.2, 2.52), (.3, 3.1), (0, 3.15)], Mat("paint", "#5a5e5e", .7, dirt=.4), 8, a0=22.5, a1=382.5)
            if not k.lod:
                for a, b in q:
                    k.box((a * .985, b * .985, 1.82), (.10, .10, 1.06), CREAM, 0)
            k.lathe([(0, 3.1), (.12, 3.1), (.12, 3.4), (0, 3.6)], buff, 8, least=4), k.tube([(0, s * 1.2, 2.5), (0, s * 1.2, 8.0)], .06, WHITE, 5, least=3)
            k.lathe([(0, -.5), (.35, 0), (0, .5)], LIT, 8, c=(0, s * 2.6, 2.9), least=4)
        for y in (-19, -8, 8, 19):               # life boats under their davits
            with k.at(s * (B / 2 - 2.1), y, 10.2):
                k.loft([np.column_stack([w * np.cos(a), np.full(9, q), .55 * np.minimum(np.sin(a), .05) * 1.5 + .35]) for q, w in ((-3.1, .12), (-2.3, .72), (0, .95), (2.3, .72), (3.1, .12)) for a in [np.linspace(0, TAU, 10)[:-1]]], WHITE, sharp=70)
                k.pillow((0, 0, .45), (1.7, 5.4, .35), Mat("canvas", "#b9b19a", .9, dirt=.4), .15, (4, 6, 2)) if k.lod < 2 else None
                for e in (-2.0, 2.0) if k.lod < 2 else ():
                    k.tube([(-s * .9, e, -.7), (-s * .9, e, 1.7), (-s * .5, e, 2.1), (0, e, 2.0)], .055, WHITE, 6, least=4), k.tube([(0, e, 2.0), (0, e, .5)], .02, ROPE, 3)
    k.lathe(fillet([(0, 9.5), (1.35, 9.5), (1.35, 9.8), (1.15, 10.0), (1.10, 18.2), (1.22, 18.3), (1.22, 18.7), (1.0, 18.7), (1.0, 17.8), (0, 17.8)], .05), Mat("paint", "#1d1e20", .55, wear=.2, dirt=.5), 22 if not k.lod else 10, c=(0, 2.0, 0)), k.lathe([(1.12, 14.8), (1.14, 14.8), (1.14, 16.6), (1.12, 16.6)], buff, 22 if not k.lod else 10, c=(0, 2.0, 0))
    k.tube([(.0, 3.6, 10), (0, 3.6, 17.4)], .14, STEEL, 7, least=4)
    k.tube([(0, .7, 10), (0, .7, 15.0)], .10, buff, 7, least=4)
    if k.lod < 2:
        for s in (-1, 1):
            for e in (-9, 9):
                k.tube([(s * 1.0, 2.0, 18.0), (s * 6.8, 2.0 + e, 9.6)], .018, ROPE, 3)
            with k.at(s * (B / 2 - .22), 0, 5.62, rz=90 * s):
                with k.at(rx=90):
                    k.letters("GOLDEN HOUR", "Rye" if not k.lod else "BarlowCondensed-Bold", .52, .003, Mat("paint", "#2f3a44", .5), width=7.5)
        for i in range(7 if not k.lod else 0):   # benches along the promenade
            for s in (-1, 1):
                k.box((s * (B / 2 - 1.75), -15 + i * 5, 6.62), (.42, 1.9, .06), WOOD, 0), k.box((s * (B / 2 - 1.98), -15 + i * 5, 6.95), (.05, 1.9, .45), WOOD, 0), k.box((s * (B / 2 - 1.75), -15 + i * 5, 6.42), (.36, 1.5, .38), CREAM, 0)
    # the gangway from the pier
    k.beam((B / 2 - .5, 6, 2.6), (B / 2 + 5.4, 6, 2.9), 1.8, .16, STEEL, (0, 0, 1), 0)
    for e in (-.85, .85):
        k.tube([(B / 2 - .3, 6 + e, 3.7), (B / 2 + 5.4, 6 + e, 4.0)], .035, WHITE, 5, least=3)


@kind("paddle_boat", 1, {}, "skyline", scale=(1, 1), budget=18000, coarse=5400, lit=True, own=2)
def paddle_boat(k):
    """a dinner boat that looks like one of a big river, 80 m: three white decks with lace and arches, two crowned stacks, a red wheel behind"""
    k.ground, k.centre = False, (0, 0)
    L, B = 71.0, 17.0
    gold, blue = Mat("paint", "#c9a24a", .4, wear=.1, dirt=.2), Mat("paint", "#26364a", .45, wear=.12, dirt=.35)
    W = Mat("paint", "#e8e5dc", .4, wear=.08, dirt=.25)
    n = 14 if not k.lod else 9 if k.lod == 1 else 7

    def plan(l0, l1, b, sharp=.55):              # a bow at -y, square behind
        t = np.linspace(0, 1, n)
        y = l0 + (l1 - l0) * np.concatenate([.34 * t ** 1.4, [1.0]])
        w = b / 2 * np.concatenate([np.clip(t, .06, 1) ** sharp, [1.0]])
        return [(a, c) for a, c in zip(w, y)] + [(-a, c) for a, c in zip(w[::-1], y[::-1])]
    y0, y1 = -L / 2, L / 2
    k.prism(plan(y0, y1, B * .95), -1.2, 1.55, blue, 0), k.prism(plan(y0, y1, B), 1.55, 2.0, W, .05 if not k.lod else 0), k.prism(plan(y0, y1, B + .06), 1.62, 1.76, gold, 0)
    z = 2.0
    top = []
    for f, (a, b, w, h) in enumerate(((y0 + 13, y1 - 1.0, B - 3.0, 3.5), (y0 + 15, y1 - 2.0, B - 3.4, 3.2), (y0 + 24, y1 - 12, B - 7.0, 2.9))):
        k.prism(plan(a, b, w, .22), z, z + h, W, .04 if not k.lod else 0)
        for s in (-1, 1):
            panes(k, s * (w / 2 + .01), a + (b - a) * .345, b - 1.2, z + h * .52, h * .56, 1.5 if f < 2 else 1.1, .55, lit=3)
        z += h
        r0, r1 = (y0 + (3.5, 8.0, 21.5)[f], y1 - (0, 1.0, 11)[f])
        D = plan(r0, r1, B - (0.2, .8, 5.5)[f], .5)
        k.prism(D, z, z + .20, W, .03 if not k.lod else 0), top.append((D, z + .20, h))
        k.prism([(p * 1.004, q * 1.002) for p, q in D], z + .04, z + .16, gold if f == 1 else W, 0) if k.lod < 2 else None
    # posts with brackets, a lace of small arches under each deck, rails on them
    for f, (D, zt, h) in enumerate(top):
        side = [np.array(p) for p in D[:n + 1]]
        rail(k, [(p[0] * .985, p[1]) for p in D], zt, 1.0, 3, W, 1.5) if f < 2 or k.lod < 2 else None
        if k.lod == 2:
            continue
        a, b = side[-2], side[-1]
        L_ = float(np.linalg.norm(b - a))
        m = round(L_ / (2.35 if not k.lod else 4.7))
        for s in (-1, 1):
            for i in range(m + 1):
                p = a + (b - a) * i / m
                x, y = s * (p[0] - .10), p[1]
                k.box((x, y, zt - .2 - h / 2), (.12, .12, h), W, 0)
                if not k.lod and i < m:          # an arch between two posts
                    st = L_ / m
                    arc = [(y + st / 2 - (st / 2 - .05) * math.cos(t), zt - .75 + .50 * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
                    with k.at(x, 0, 0, rz=90):   # a sheet cut out as an arch, with a round hole on both sides of its top
                        with k.at(rx=90):
                            k.prism([*arc, (y + st - .02, zt - .20), (y + .02, zt - .20)], -.012, .012, W, 0)
    zt = z + .20
    # the pilot's house, stacks with crowns, whistles, lamps
    py = y0 + 27
    k.box((0, py, zt + 1.3), (4.2, 3.8, 2.6), W, .05 if not k.lod else 0), k.box((0, py, zt + 1.7), (4.26, 3.3, 1.1), DARK, 0), k.box((0, py, zt + 1.7), (3.7, 3.86, 1.1), DARK, 0), k.prism([(a * 2.7, b * 2.5 + py) for a, b in circle(1, 8, a0=TAU / 16)[:, :2]] if k.lod < 2 else [(-2.6, py - 2.4), (2.6, py - 2.4), (2.6, py + 2.4), (-2.6, py + 2.4)], zt + 2.6, zt + 2.8, W, 0)
    k.lathe([(0, 2.8), (2.4, 2.8), (1.4, 3.3), (.5, 3.7), (.12, 4.2), (0, 4.9)], gold, 12, c=(0, py, zt), least=6)
    for s in (-1, 1):
        x, y = s * 3.1, py + 6.5
        k.lathe(fillet([(0, 0), (.80, 0), (.80, .5), (.62, .7), (.60, 7.6), (.74, 7.8), (.74, 8.1), (.52, 8.1), (.52, 7.4), (0, 7.4)], .03), Mat("paint", "#1d1e20", .5, wear=.15, dirt=.4), 18 if not k.lod else 9, c=(x, y, zt - .1))
        for i in range(12 if not k.lod else 6 if k.lod == 1 else 0):     # the crown: leaves bent outwards
            a = i * TAU / (12 if not k.lod else 6)
            o = np.array([x, y, zt + 8.0])
            d = np.array([math.cos(a), math.sin(a), 0])
            k.beam(o + d * .70, o + d * 1.05 + [0, 0, .85], .36 if not k.lod else .7, .04, gold, d, 0)
        k.tube([(s * 1.2, py + 11, zt), (s * 1.2, py + 11, zt + 3.4)], .12, gold, 7, least=4)
        for q in (y0 + 6.5, y1 - 2.5):           # flag staffs
            k.tube([(s * 5.5, q, top[0][1]), (s * 5.5, q, top[0][1] + 6.5 - 3 * (q > 0))], .05, W, 5, least=3)
    k.box((0, py + 21, zt + .8), (5.5, 14, 1.6), W, .04 if not k.lod else 0)
    for s in (-1, 1):
        panes(k, s * 2.76, py + 15, py + 27, zt + .95, .7, 1.2, .8, lit=3)
    # the wheel behind: two rims, arms, red boards
    c, R, w = np.array([0, y1 + 4.4, 2.3]), 4.1, 11.0
    red = Mat("paint", "#a8261e", .5, wear=.2, dirt=.35)
    N = 14 if k.lod < 2 else 8
    for i in range(N):
        a = i * TAU / N
        d = np.array([0, math.cos(a), math.sin(a)])
        k.beam(c + d * R * .80 - [w / 2, 0, 0], c + d * R * .80 + [w / 2, 0, 0], .06, 1.3, red, d, 0)
        for x in (-w / 2, 0, w / 2) if not k.lod else (-w / 2, w / 2) if k.lod == 1 else ():
            k.beam(c + [x, 0, 0], c + d * R + [x, 0, 0], .10, .16, red, (1, 0, 0), 0)
    for x in (-w / 2, 0, w / 2) if k.lod < 2 else ():
        k.tube([c + [x, R * .97 * math.cos(a), R * .97 * math.sin(a)] for a in np.linspace(0, TAU, N * 2 + 1)[:-1]], .07, red, 4, closed=True, least=3)
        k.tube([c + [x, R * .60 * math.cos(a), R * .60 * math.sin(a)] for a in np.linspace(0, TAU, N + 1)[:-1]], .06, red, 4, closed=True, least=3)
    k.tube([c - [w / 2 + 1.0, 0, 0], c + [w / 2 + 1.0, 0, 0]], .22, STEEL, 9, least=5)
    for s in (-1, 1):
        k.beam((s * (w / 2 + .75), y1 - 3, 2.3), (s * (w / 2 + .75), y1 + 5.0, 2.3), .35, .55, W, (0, 0, 1), 0)
        k.beam((s * (w / 2 + .75), y1 - 1, 6.0), (s * (w / 2 + .75), y1 + 4.4, 2.6), .16, .22, W, (0, 0, 1), 0)
    if k.lod < 2:
        for s in (-1, 1):
            with k.at(s * (B / 2 - .37), 4, top[1][1] + .52, rz=90 * s):
                with k.at(rx=90):
                    k.box((0, 0, -.02), (12.6, .95, .04), blue, 0), k.letters("SILVER SPOON", "Rye" if not k.lod else "BarlowCondensed-Bold", .62, .003, gold, z=.021, width=11.4)
        if not k.lod:                            # a string of lamps from the bow to the stern
            Q = [np.array([0, y0 + 2, 6.5]), np.array([0, py, zt + 5.0]), np.array([0, py + 6.5, zt + 8.9]), np.array([0, y1 - 1, 9.6])]
            for a, b in zip(Q[:-1], Q[1:]):
                m = int(np.linalg.norm(b - a) / 1.5)
                pts = [a + (b - a) * t - [0, 0, 1.0 * math.sin(math.pi * t)] for t in np.linspace(0, 1, m + 1)]
                k.tube(pts, .012, BLACK, 3)
                for p in pts[1:-1]:
                    k.lathe([(0, -.16), (.07, -.08), (0, 0)], LIT, 5, c=tuple(p), detail=True)


# ------------------------------------------------------------------ boats at work
@kind("harbour_boat", 7, {}, "skyline", scale=(1, 1), budget=10500, coarse=2600, lit=True, own=2)
def harbour_boat(k):
    """0 a tug, black and red, 1 a tug, green and buff, 2 the fire brigade's: red and white, monitors on the roof, 3 the pilots', dark blue, 4 a boat for crabs, blue, pots heaped behind, 5 one white and green, nets on a drum, 6 an old wooden one with a mast"""
    k.ground, k.centre = False, (0, 0)
    n = k.n
    L, B, up = ((27, 9.2, 2.1), (22, 7.8, 1.8), (26, 7.0, 1.9), (19, 5.4, 1.6), (13.5, 4.5, 1.45), (15.5, 5.0, 1.55), (11.0, 3.7, 1.2))[n]
    hc, bot = (("#22252a", "#7a2a20"), ("#2a4a3c", "#5a2a22"), ("#a8231d", "#22252a"), ("#22324a", "#7a2a20"), ("#2f5f86", "#7a2a20"), ("#e2e0d8", "#2a5a4a"), ("#d8d2bc", "#3a5a6a"))[n]
    m = Mat("paint", hc, .45, wear=.22 if n not in (2, 3) else .06, dirt=.45)
    b, top, y, V, F = hull(k, L, B, up, .7, m, Mat("paint", bot, .7, wear=.2, dirt=.4), full=(.32, .32, .42, .42, .40, .40, .45)[n], stern=(.88, .86, .92, .95, .88, .90, .70)[n], sheer=(.75, .75, .45, .4, .65, .65, .55)[n], rake=.10, n=11)
    dk = Mat("paint", ("#6a3a30", "#5a5e58", "#7a7e80", "#5e6468", "#8a8f90", "#7f8684", "#9a8a6a")[n], .75, wear=.25, dirt=.5)
    deck(k, V, F, dk, .32)
    # a rubbing strake, and what keeps it from the piles
    ts = np.linspace(.02, 1, 12 if k.lod < 2 else 6)
    if k.lod < 2:
        for s in (-1, 1):
            k.tube([(s * (b(t) + .03), y(t, top(t)), top(t) - .10) for t in ts], .10 if n < 3 else .06, RUBBER if n < 4 else WOOD, 6, least=4)
    if n < 2:
        tyres(k, B / 2 + .10, np.arange(-L * .16, L * .42, 1.5 if not k.lod else 3.0), up * .55) if k.lod < 2 else None
        if k.lod < 2:                            # a thick beard at the bow
            k.tube([(s * b(t), y(t, top(t)) - .12, top(t) + .05) for s, t in ((-1, .10), (-1, .05), (-1, .015), (1, .015), (1, .05), (1, .10))], .34, RUBBER, 9, least=5)
    c2, roof = (("#d8d2bc", "#a8261e"), ("#c9a86a", "#2a4a3c"), ("#e6e4dc", "#a8231d"), ("#e6e4dc", "#d9782c"), ("#e4e2da", "#2f5f86"), ("#e4e2da", "#2a5a4a"), ("#e2dcc4", "#3a5a6a"))[n]
    hs, rf = Mat("paint", c2, .4, wear=.12, dirt=.35), Mat("paint", roof, .45, wear=.12, dirt=.35)

    def house(ya, yb, w, z0, z1, rk=.5, win=None, front=True):
        P = [(-w / 2, yb), (-w / 2, ya + rk), (-w * .34, ya), (w * .34, ya), (w / 2, ya + rk), (w / 2, yb)][::-1]
        k.prism(fillet(P, .15, 2, closed=True) if k.lod < 2 else P, z0, z1, hs, .04 if not k.lod else 0)
        if win:
            zc, h = win
            for s in (-1, 1):
                panes(k, s * (w / 2 + .01), ya + rk + .15, yb - .3, zc, h, .85, .30, lit=4, t=.05)
            if front:
                N = 3 if k.lod < 2 else 1
                for i in range(N):
                    k.box(((i - (N - 1) / 2) * w * .66 / N, ya - .01, zc), (w * .66 / N - .10, .05, h), DARK, 0)
                for s in (-1, 1):
                    k.beam((s * w * .355, ya + .06, zc), (s * (w / 2 - .03), ya + rk - .06, zc), .05, h, DARK, (0, 0, 1), 0)
    z = up - .30
    mast = Mat("paint", c2, .5, wear=.1, dirt=.3)
    if n < 2:                                    # deck house, wheelhouse over it, two stacks, winches, the long towing deck
        ya, yb = -L * .24, L * .16
        house(ya, yb, B * .62, z, z + 2.7, .8, (z + 1.65, .7)), k.box((0, (ya + yb) / 2, z + 2.76), (B * .70, yb - ya + .9, .12), rf, 0)
        house(ya + .8, ya + L * .19, B * .46, z + 2.8, z + 5.3, .7, (z + 4.35, .95)), k.box((0, ya + L * .10 + .4, z + 5.36), (B * .52, L * .20, .12), rf, 0)
        for s in (-1, 1):
            k.lathe(fillet([(0, 0), (.42, 0), (.38, 2.9), (.44, 3.0), (.44, 3.2), (.3, 3.2), (.3, 2.8), (0, 2.8)], .02), rf if n == 0 else hs, 14 if not k.lod else 7, c=(s * B * .20, yb - 1.1, z + 2.8), least=5), k.lathe([(.405, 1.7), (.42, 1.7), (.415, 2.3), (.40, 2.3)], BLACK, 14 if not k.lod else 7, c=(s * B * .20, yb - 1.1, z + 2.8), least=5)
        k.tube([(0, ya + L * .15, z + 5.4), (0, ya + L * .17, z + 10.2)], .09, mast, 7, least=4), k.box((0, ya + L * .16, z + 8.2), (2.6, .10, .10), mast, 0), k.box((0, ya + L * .155, z + 7.2), (1.5, .16, .14), WHITE, 0)
        with k.at(0, L * .24, z + .75, ry=90):   # the winch and its rope
            k.lathe([(0, -.95), (.62, -.95), (.62, -.85), (.34, -.85), (.34, .85), (.62, .85), (.62, .95), (0, .95)], STEEL, 18 if not k.lod else 8, least=6)
            if not k.lod:
                for i in range(13):
                    k.tube([(.38 * math.cos(a), .38 * math.sin(a), -.78 + i * .13) for a in np.linspace(0, TAU, 13)[:-1]], .055, ROPE, 4, closed=True, detail=i % 2 == 1)
        for s in (-1, 1):
            k.box((s * .95, L * .24, z + .5), (.14, 1.2, 1.0), STEEL, 0)
        k.tube([(-B * .30, L * .36, z), (-B * .30, L * .36, z + 1.5), (B * .30, L * .36, z + 1.5), (B * .30, L * .36, z)], .11, STEEL, 8, least=4)
        for yy in (-L * .36, L * .44):
            for s in (-1, 1):
                k.lathe([(0, 0), (.16, 0), (.16, .55), (.22, .6), (.22, .7), (0, .7)], BLACK, 10, c=(s * .5, yy, z + (.45 if yy < 0 else 0)), least=5)
    elif n == 2:                                 # monitors
        house(-L * .26, L * .20, B * .66, z, z + 2.5, 1.2, (z + 1.55, .7)), k.box((0, -L * .03, z + 2.56), (B * .72, L * .48, .12), rf, 0)
        house(-L * .19, L * .04, B * .54, z + 2.62, z + 5.0, 1.0, (z + 4.05, .95)), k.box((0, -L * .075, z + 5.06), (B * .60, L * .25, .12), hs, 0)
        for x, yy, zz in ((0, -L * .36, z + .6), (-1.3, L * .10, z + 2.6), (1.3, L * .10, z + 2.6), (0, -L * .05, z + 5.1), (0, L * .30, z)):
            k.lathe([(0, 0), (.24, 0), (.20, .5), (.20, .75), (0, .75)], STEEL, 10, c=(x, yy, zz), least=5), k.tube([(x, yy + .25, zz + .85), (x, yy - .4, zz + 1.10), (x, yy - 1.25, zz + 1.42)], [.13, .10, .075], RED, 9, least=5), k.lathe([(.10, 0), (.13, .12), (.09, .12), (0, .05)], STEEL, 9, c=(x, yy - 1.3, zz + 1.40), least=4)
        k.tube([(0, L * .02, z + 5.1), (0, L * .04, z + 9.6)], .09, mast, 7, least=4), k.box((0, L * .03, z + 7.9), (2.4, .10, .10), mast, 0), k.box((0, L * .028, z + 7.0), (1.4, .16, .14), WHITE, 0)
        for s in (-1, 1):
            k.box((s * .75, -L * .07, z + 5.25), (.7, .3, .2), Mat("plastic", "#a81c18", .2, wear=0), .03 if not k.lod else 0)
            k.box((s * (B / 2 - .9), L * .32, z + .35), (.9, 2.6, .7), hs, .03 if not k.lod else 0)
        if k.lod < 2:
            for s in (-1, 1):
                with k.at(s * (B / 2 + .04), L * .16, up * .52, rz=90 * s):
                    with k.at(rx=90):
                        k.letters("FIRE", "ArchivoBlack", .50, .03, Mat("paint", "#f0ede4", .4), y=.0, width=2.4)
    elif n == 3:
        house(-L * .22, L * .14, B * .62, z, z + 2.6, 1.3, (z + 1.75, .85)), k.box((0, -L * .03, z + 2.66), (B * .68, L * .39, .12), rf, 0)
        k.tube([(0, L * .08, z + 2.7), (0, L * .10, z + 6.4)], .07, mast, 7, least=4), k.box((0, L * .09, z + 4.9), (1.8, .08, .08), mast, 0), k.box((0, L * .085, z + 4.2), (1.2, .15, .12), WHITE, 0)
        rail(k, [(s * b(t) * .92, y(t, up)) for s, T in ((-1, np.linspace(.78, .03, 7)), (1, np.linspace(.03, .78, 7))) for t in T], up + .12, .95, 2, Mat("paint", "#d9782c", .5), 1.6, closed=False)
        if k.lod < 2:
            for s in (-1, 1):
                with k.at(s * (B / 2 + .02), L * .20, up * .62, rz=90 * s):
                    with k.at(rx=90):
                        k.letters("PILOT", "ArchivoBlack", .62, .03, Mat("paint", "#f0ede4", .4), width=3.2)
    else:                                        # boats for fish
        ya, yb = (-L * .24, L * .02) if n == 4 else (-L * .30, -L * .04) if n == 5 else (L * .02, L * .24)
        w = B * (.58 if n != 6 else .52)
        house(ya, yb, w, z, z + 2.25 + .2 * (n == 5), .5, (z + 1.58, .72)), k.box((0, (ya + yb) / 2 + .1, z + 2.32 + .2 * (n == 5)), (w + .4, yb - ya + .7, .09), rf, .02 if not k.lod else 0)
        my = yb + .3 if n != 6 else -L * .10
        H = z + (6.5, 7.5, 6.8)[n - 4]
        k.tube([(0, my, z), (0, my, H)], .09, WOOD if n == 6 else mast, 8, least=4)
        k.tube([(0, my + .1, z + 2.6), (0, my + L * .30, z + 4.6 + .6 * (n == 5))], .065, WOOD if n == 6 else mast, 7, least=4)
        if k.lod < 2:
            k.tube([(0, my, H - .15), (0, my + L * .30, z + 4.6 + .6 * (n == 5))], .012, ROPE, 3), k.tube([(0, my, H - .1), (0, -L * .47, top(.02) + .1)], .012, ROPE, 3)
            for s in (-1, 1):
                k.tube([(0, my, H - .2), (s * B * .45, my + .5, up - .1)], .012, ROPE, 3)
                k.tube([(s * B * .20, my, z + 2.5), (s * B * .24, my + .2, H + .6)], .045, mast, 6, least=3, detail=True) if n == 5 else None
        k.box((0, my, H - .9), (.9, .14, .12), WHITE, 0), k.lathe([(0, 0), (.09, 0), (.09, .2), (0, .25)], LIT, 7, c=(0, my, H), least=4)
        wire, rope = Mat("steel", "#3a3f42", .6, wear=.1, dirt=.4), Mat("canvas", "#c87a2a", .9, wear=0, dirt=.3)
        if n in (4, 6):                          # pots for crabs: rings of iron with net on them, in heaps
            r, h = .46, .24
            spots = [(x, yy) for yy in np.arange((yb if n == 4 else -L * .30) + .85, (L * .43 if n == 4 else -L * .02), 1.05) for x in np.arange(-(2 if n == 4 else 1), 3 if n == 4 else 2) * (.92 if n == 4 else .85)]
            for i, (x, yy) in enumerate(spots):
                hi = (4 if n == 4 else 3) - (i * 7 % 5 == 0) - (i * 5 % 7 == 0)
                if abs(x) + r > b(min(.95, (yy + L / 2) / L)) - .15:
                    continue
                for j in range(hi):
                    zz = z + .04 + j * (h + .055)
                    x, yy = x + .02 * math.sin(i * 7 + j * 3), yy + .02 * math.cos(i * 5 + j * 4)
                    if k.lod:                    # a whole heap at once
                        if j == 0:
                            Q = [(0, 0), (r, 0), (r, h * hi), (0, h * hi)] if k.lod == 2 else [(0, 0)] + [q for e in range(hi) for q in ((r, e * (h + .055)), (r * .9, e * (h + .055) + h * .5), (r, e * (h + .055) + h))] + [(0, hi * (h + .055) - .05)]
                            k.lathe(Q, wire if k.lod == 2 else Mat("coir", "#6a5c40", .95, wear=0, dirt=.5), 7, c=(x, yy, zz), least=5)
                        continue
                    k.lathe([(0, .01), (r * .95, .01), (r * .90, h * .5), (r * .95, h - .01), (0, h - .03)], Mat("coir", ("#8a7650", "#7a6a4c", "#96825a")[(i + j) % 3], .95, wear=0, dirt=.4), 10, c=(x, yy, zz), least=5)
                    for q in (.02, h):
                        k.tube([(x + r * math.cos(a), yy + r * math.sin(a), zz + q) for a in np.linspace(0, TAU, 13)[:-1]], .020, wire, 4, closed=True, least=3)
                    for a in np.arange(6) * TAU / 6 + i:
                        k.box((x + r * math.cos(a), yy + r * math.sin(a), zz + h / 2), (.03, .03, h), wire, 0, detail=True)
            for i in range(9 if n == 4 else 5):  # their floats, hung on the rail
                s = (-1, 1)[i % 2]
                k.lathe([(0, -.20), (.09, -.13), (.11, 0), (.09, .13), (0, .20)], Mat("plastic", ("#d9502a", "#e6e2d4", "#d9b32c")[i % 3], .5, wear=.1, dirt=.3), 9, c=(s * (b(.7) - .02), L * (.08 + .035 * i) if n == 4 else -L * .02 + i * .4, up - .18), least=5)
        else:                                    # a drum with a net, an arch over the stern
            with k.at(0, L * .30, z + 1.0, ry=90):
                k.lathe([(0, -1.35), (.85, -1.35), (.85, -1.25), (.35, -1.25), (.62, -.9), (.70, 0), (.62, .9), (.35, 1.25), (.85, 1.25), (.85, 1.35), (0, 1.35)], Mat("canvas", "#2f6a5a", .95, wear=.1, dirt=.4), 18 if not k.lod else 8, least=6)
            k.tube([(-B * .34, L * .40, z), (-B * .34, L * .41, z + 3.4), (B * .34, L * .41, z + 3.4), (B * .34, L * .40, z)], .09, STEEL, 8, least=4)
            for s in (-1, 1):
                k.box((s * 1.5, L * .30, z + .5), (.10, .7, 1.0), STEEL, 0), k.box((s * B * .34, L * .425, z + 2.4), (.12, 1.1, .8), WOOD, 0)
            k.box((0, L * .12, z + .25), (1.5, 1.4, .5), Mat("plastic", "#d8d6cc", .5, wear=.1, dirt=.4), .04 if not k.lod else 0)
        if k.lod < 2:
            nm = ("DOROTHEA", "LAST CAST", "MARIA D.")[n - 4]
            for s in (-1, 1):
                t = .16
                q = np.array([s * b(t) * .97, y(t, top(t) * .7), top(t) * .68])
                e = np.array([s * b(t + .1) * .985, y(t + .1, top(t + .1) * .7), top(t + .1) * .68])
                a = math.degrees(math.atan2(*(e - q)[:2]))
                with k.at(*((q + e) / 2 + [s * .06, 0, 0]), rz=(90 - a) if s > 0 else (-90 - a)):
                    with k.at(rx=90):
                        k.letters(nm, "BarlowCondensed-Bold", .22, .012, Mat("paint", "#f0ede4" if n == 4 else "#24303a", .4), width=1.25)
