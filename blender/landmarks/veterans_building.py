"""War Memorial Veterans Building, 1932, Van Ness Avenue: the twin of the Opera House, whose front it repeats stone for stone. Its doors stand level with the pavement, the long sides have two rows of
arches, and instead of the fly tower a low lantern sits on the metal roof.

  tools/b.sh veterans_building.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, levels, attic and roofs from the lidar of 2023 (the heights are those of the Opera House to the decimetre, so its foot lies as high too); arches of the sides from two photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from opera_house import *  # noqa
import opera_house as O
import classic
import lkit

S = Site("veterans_building", -436.873, 137.366, math.degrees(1.4089), 19.25, "lidar 2023; front = Van Ness Avenue", lots=(254,))
DY = 9.7                                # the front stands so much nearer to the middle than that of the Opera House
UP = [(0, -40.7), (22.85, -40.7), (22.85, -39.1), (24.5, -39.1), (24.5, -37.7), (28.1, -37.7), (28.1, -35.9), (30.3, -33.7), (34.3, -33.7), (35.6, -32.4), (35.6, -19.4), (34.3, -18.1),
      (30.2, -18.1), (28.1, -16.0), (27.2, -16.0), (27.2, 40.5), (26.5, 40.5), (26.5, 43.9), (22.2, 43.9), (22.2, 44.75), (0, 44.75)]
O.UP = UP
CLOTHS = {-1.5: ("#c79a3a", "THEATRE"), -.5: ("#1f5b4c", "GALLERY"), .5: ("#254f86", "LIBRARY"), 1.5: ("#c79a3a", "MUSEUM")}


def low_arch(B, g, c, ul, ur, z0, zs, h):
    """arched window of the ground floor in the rustic wall"""
    f = B.fine
    m = A()
    with B.paint(ST, .03):
        g.rect(ul, ur, -1.5, z0, m)
        g.arch(c - h, c + h, z0, zs, m, .5, (HALL.mat(), HALL.front((c - h, c + h), (z0, zs + h), str(g.a), z0)), ul, ur, ZB + .05, n=10 if f else 6)
        B.wedges(g, c, h, zs, .62, 11, m, 0, .06, .08, 1.15, .02)
    with B.paint(BLUE, 0):
        t, e = TIN(), -.5
        for u in (-.36, .36):
            g.slab(c + u * h - .03, c + u * h + .03, z0, zs + h * math.sqrt(1 - u * u) - .02, e, e + .07, t, "FLR" if f else "F")
        for z in (z0, (z0 + zs) / 2, zs - .03):
            g.slab(c - h, c + h, z, z + .07, e, e + .075, t, "FTB" if f else "F")
        if f:
            rim(B, g, [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 10)[1:-1] + [(c + h, zs), (c + h, z0)], [(0, e + .09), (-.08, e + .08), (-.08, e)], t)
    with B.paint(ST2, .03):
        g.slab(c - h - .2, c + h + .2, z0 - .2, z0, 0, .18, m, "FLRTB" if f else "F")


def side(B, north):
    f = B.fine
    m = A()
    G = grow(UP, .22)
    foot = 3.5 if north else 2.35        # the street climbs along McAllister
    for i, ((a, b), (p, q)) in enumerate(zip(zip(UP, UP[1:]), zip(G, G[1:]))):
        if i == 0:
            continue
        w, g = Wall(B, a, b, uo=i * 1.3), Wall(B, p, q, uo=i * 1.3)
        L, K = w.L, g.L
        holes, low_, arches, lowa = [], [], [], []
        if i == 9:
            arches = [(L / 2, 1.75, 14.6)]
            O.entrance(B, g, K / 2, 0, K, 0, 2)
            lowa = [(K / 2, 1.37, 5.72)]
        elif i == 14:
            n = 9
            arches = [(L * (k + .5) / n, 1.45, 14.6) for k in range(n)]
            lowa = [(K * (k + .5) / n, .95, 5.0 if not north else 5.4) for k in range(n)]
            for (c, h, zs), k in zip(lowa, range(n)):
                low_arch(B, g, c, K * k / n, K * (k + 1) / n, foot, zs, h)
        elif i in (7, 11):
            holes = [(L / 2 - .55, L / 2 + .55, 11.4, 13.0), (L / 2 - .55, L / 2 + .55, 15.2, 16.8)]
            low_ = [(K / 2 - .6, K / 2 + .6, 4.0, 5.9)]
        elif i == 19:
            us = [2.6 + 4.2 * k for k in range(5)]
            holes = [(u - .7, u + .7, z, z + 2.1) for u in us for z in (10.8, 14.6)]
            low_ = [(u - .8, u + .8, 3.7, 6.3) for u in us[:4]] + [(us[4] - 1.5, us[4] + 1.5, 1.2, 5.0)]
        with B.paint(ST, .03):
            if not lowa:
                B.opening(g, (0, K), (-1.5, ZB + .05), low_, m, 0, .5)
            elif i == 9:
                g.rect(0, K, -1.5, ZF - .3, m)
            blocks(B, g, 0, K, ZP, ZB - .12, 11, lowa, low_ + [(c - h, c + h, foot, zs) for c, h, zs in lowa if i == 14], vert=0 if K < 3 else 1.75)
            x = 0
            for h in sorted([(h[0], h[1]) for h in low_ if h[2] < ZP] + [(c - h, c + h) for c, h, zs in lowa if i == 14 and foot < ZP]) + [(K, K)]:
                g.slab(x, h[0], -1.5, ZP, 0, .14, m, "FT" if K > 3 else "FTLR")
                x = h[1]
            if i == 14 and foot < ZP:
                for c, h, zs in lowa:
                    g.slab(c - h, c + h, -1.5, foot - .2, 0, .14, m, "FT")
        for h in low_:
            if h[2] < ZP:
                B.window(g, h[0], h[1], h[2], h[3], -.48, HALL.front(h[:2], h[2:4], str(w.a), h[2]), TIN(), BRONZE, (.5,), (.7,), .10, .08, HALL.mat(), .08)
            else:
                B.window(g, h[0], h[1], h[2], h[3], -.48, RM(), TIN(), BLUE, (.5,), (.62,), .08, .07, None, .05)
                with B.paint(ST2, .03):
                    g.slab(h[0] - .15, h[1] + .15, h[2] - .2, h[2], 0, .2, m, "FLRTB" if f else "F")
                    g.slab(h[0] - .1, h[1] + .1, h[3], h[3] + .55, .06, .12, m, "FLRTB" if f else "F")
        if arches:
            e = [0] + [(a_[0] + b_[0]) / 2 for a_, b_ in zip(arches, arches[1:])] + [L]
            for (c, h, zs), p_, q_ in zip(arches, e, e[1:]):
                tall(B, w, c, p_, q_, 10.45, zs, h, ZE + .05)
                with B.paint(ST, .03):
                    w.rect(p_, q_, ZB, 10.45, m)
            if i == 9:
                with B.paint(ST2, .03):
                    for s in (-1, 1):
                        for u in (3.1, 5.1):
                            w.slab(L / 2 + s * u - .46, L / 2 + s * u + .46, ZC, ZE - .55, 0, .20, m, "FLR")
                            w.slab(L / 2 + s * u - .54, L / 2 + s * u + .54, ZC - .35, ZC, 0, .30, m, "FLRT")
                            w.slab(L / 2 + s * u - .54, L / 2 + s * u + .54, ZE - .55, ZE - .25, 0, .28, m, "FLRTB" if f else "FLR")
                    w.slab(L / 2 - 2.6, L / 2 + 2.6, ZB, ZB + .35, 0, 1.0, m, "FLRTB")
                    B.balustrade(w, L / 2 - 2.6, L / 2 + 2.6, ZB + .35, .95, m, n=12 if f else 6, r=.10, d=.8, posts=(.3, .3), seg=5)
                    for s in (-1, 1):
                        bracket(B, w, L / 2 + s * 2.2, 7.2, ZB, .5, m, .95)
        elif i > 1:          # beside the outermost column the loggia is open
            with B.paint(ST, .03):
                B.opening(w, (0, L), (ZB, ZE + .05), holes, m, 0, .4)
            for h in holes:
                B.window(w, h[0], h[1], h[2], h[3], -.38, RM(w=.9), TIN(), BLUE, (.5,), (.5,), .07, .07, None, .05)
                with B.paint(ST2, .03):
                    B.surround(w, *h, m, .2, .07, .14, two=False)
        if i == 9:
            for s in (-1, 1):
                wall_lamp(B, g, K / 2 + s * 2.6, 4.75, .06)
        if i == 14:
            for k in range(1, 9, 2):
                wall_lamp(B, g, K * k / 9, 4.8, .06)


def roofs(B, F=None):
    """right half"""
    m = F or M.metal
    g = F or A()
    t = raw("#747b76")
    z0 = 24.05
    with B.paint(t, .02):
        slope(B, [(0, -38.6), (22.9, -38.6), (24.6, -36.9), (25.7, -36.9), (25.7, 38.0)], [(0, -34.3), (20.6, -34.3), (21.6, -33.3), (21.6, -33.3), (21.6, 38.0)], z0, 29.5, m)
        I = [(0, -34.3), (20.6, -34.3), (21.6, -33.3), (21.6, 38.0), (0, 38.0)]
        slope(B, I[:4], [(0, -26.0), (13.0, -26.0), (13.5, -25.5), (13.5, 33.0)], 29.5, 30.9, m)
        slope(B, [(25.7, 38.0), (25.3, 43.3), (0, 43.3)], [(21.6, 38.0), (21.4, 38.2), (0, 38.2)], z0, 29.4, m)
        slope(B, [(21.4, 38.2), (0, 38.2)], [(13.5, 33.0), (0, 33.0)], 29.4, 30.9, m)
        B.flat([[(0, -26.0), (13.0, -26.0), (13.5, -25.5), (13.5, 33.0), (0, 33.0)]], 30.9, m)
        E = [(25.7, -32.3), (33.2, -32.3), (34.2, -31.3), (34.2, -20.5), (33.2, -19.5), (25.7, -19.5)]
        T = [(21.6, -28.1), (28.0, -28.1), (28.3, -27.8), (28.3, -24.0), (28.0, -23.7), (21.6, -23.7)]
        slope(B, E, T, z0, 29.9, m)
        B.flat([T], 29.9, m)
        slope(B, [(0, -6.2), (12.2, -6.2), (12.2, 20.4), (0, 20.4)], [(0, 1.2), (4.2, 1.2), (4.2, 13.2), (0, 13.2)], 31.35, 34.0, m)
        B.flat([[(0, 1.2), (4.2, 1.2), (4.2, 13.2), (0, 13.2)]], 34.0, m)
    with B.paint(ST3, .02):
        B.band([(0, -6.2), (12.2, -6.2), (12.2, 20.4), (0, 20.4)], [(0, 30.8), (0, 31.3), (.1, 31.36), (-.1, 31.4)], g, closed=False)
        B.flat([[(0, -40.3), (22.4, -40.3), (22.4, -38.7), (0, -38.7)]], 21.60, g)


def cloths(B):
    """banners on poles that lean out over the doors"""
    f = B.fine
    for k, (tint, txt) in CLOTHS.items():
        x = P * k
        y0, z0 = -41.7, 9.62
        E = lambda d: (x, y0 - d, z0 + d * .42)
        with B.paint(raw("#4b4a44"), 0):
            B.tube([E(-.7), E(2.5)], .045, IRON(), 6 if f else 3)
            if f:
                B.sphere(E(2.56), .08, IRON(), 6, 4)
        w = Wall(B, (x, y0 - 1.25), (x, y0 - 2.35))
        n, m = (4, 10) if f else (1, 1)
        W_, H_ = 1.1, 3.5
        top = lambda i: z0 + .42 * (1.25 + W_ * i / n) - .06
        V = lambda i, j: w.P(W_ * i / n, top(i) - H_ * j / m - (.0 if j == 0 else .15 * (i / n - .5) * j / m), .05 * math.sin(j * .55 + k) * j / m + .02 * math.sin(i * 1.9 + j * .4))
        with B.paint(raw(tint), 0):
            B.raw([V(i, j) for j in range(m + 1) for i in range(n + 1)], [[(j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1, j * (n + 1) + i] for j in range(m) for i in range(n)],
                  [[(i / 4, (j + 1) / 4), ((i + 1) / 4, (j + 1) / 4), ((i + 1) / 4, j / 4), (i / 4, j / 4)] for j in range(m) for i in range(n)], CLOTH())
        if f:
            with B.paint(raw("#e6dfcc"), 0):
                for q, uo in ((w, 0), (Wall(B, (x, y0 - 2.35), (x, y0 - 1.25)), 1)):
                    s = 2.9 / len(txt)
                    for i, ch in enumerate(txt):
                        letters(B, q, ch, W_ / 2 - .13, z0 + .42 * 1.6 - .55 - s * (i + 1), .30, .075, .078, CLOTH(), CLOTH(), width=.26, back=False, serif=False)


def once(B, F=None):
    if not F:
        with B.paint(raw("#8b857a"), .02):
            for x, y, dx, dy, z in ((-7.2, 23.2, 1.6, 2.2, 33.4), (4.6, 23.4, 1.4, 2.0, 33.2), (-15.0, -18.5, 1.2, 1.2, 31.6)):
                B.box((x, y, (30.4 + z) / 2), (dx, dy, z - 30.4), M.stucco, faces="xXyYZ")
    with B.paint(raw("#d8d4c8"), 0):
        B.cyl((0, -39.2, 21), (0, -39.2, 34.5), .11, .05, F or plain("lm_enamel", "#ffffff", .16, 0), 8 if B.fine and not F else 4)
    if B.fine and not F:
        from flood_building import flag_
        flag_(B, (0, -39.2), 31.4, 34.0)
        with B.paint(raw("#d8d4c8"), 0):
            B.sphere((0, -39.2, 34.6), .15, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)


def build(B):
    f = B.fine
    with B.put(y=DY):
        O.front(B, own=False)
        balusters_(B)
    if f:
        # the lot was a little larger than the house: half a metre without ground along its foot
        from shapely.geometry import Polygon
        p = Polygon([(x, y) for x, y in UP] + [(-x, y) for x, y in UP[::-1]]).buffer(0)
        classic.open_ground(B, S.name, classic.ground_gaps(S.name, p.buffer(7).difference(p.buffer(-2))), step=6)
        w = Wall(B, (-23.1, -50.65 + DY), (23.1, -50.65 + DY))
        dk = plain("lm_letters", "#ffffff", .4, .2)
        with B.paint(raw("#4a4840"), 0):
            for k, s in ((-1.5, "VETERANS BUILDING"), (-.5, "WAR MEMORIAL"), (.5, "HERBST THEATRE")):
                n = len(s) * .135
                letters(B, w, s, 23.1 + P * k - n / 2, 2.30, .17, .162, .166, dk, dk, width=n, back=False, serif=True)
    with B.paint(ST3, .04):     # thresholds
        B.box((0, -40.3, 1.05), (45, 1.24, 1.02), M.granite, faces="yZ")
    cloths(B)
    note("front")
    for s in (False, True):
        with B.put(flip=s):
            side(B, not s)
    note("sides")
    both(B, bands)
    both(B, roofs)
    once(B)
    note("roofs")


def far(B):
    F = far_mat()

    def half(B):
        B.band(UP, [(.25, -1.5), (.25, 8.8), (.4, 9.2), (0, 9.4), (0, 19.7), (.8, 20.0), (.8, 20.4), (-.12, 20.5), (-.05, 21.5), (-1.25, 21.6), (-1.25, 23.7), (-.9, 24.2), (-1.9, 24.3)], F, closed=False)
        roofs(B, F)
    both(B, half)
    once(B, F)


def night():
    L = []
    for i in range(-3, 4):
        L.append(dict(at=(P * i, -39.5, ZB + .5), to=(P * i, -38.7, 18), area=(4.4, .3), lm=5200, color="#ffb868"))
        L.append(dict(at=(P * i, -41.2, 8.4), to=(P * i, -41.7, 1), area=(2.2, .4), lm=700, color="#ffe0b0"))
    lamp = lambda x, y, dx, dy: L.append(dict(at=(x, y, 5.3), to=(x + dx, y + dy, 5.0), cd=260, cone=176, blend=.6, size=.3, color="#ffe6c0"))
    for i in range(8):
        lamp(P * (i - 3.5) if 0 < i < 7 else (-22.1 if i == 0 else 22.1), -41.85, 0, 1.5)
    for s in (-1, 1):
        for y in (-28.5, -23.3):
            lamp(s * 36.75, y, -s * 1.8, 0)
        for k in range(1, 9, 2):
            lamp(s * 28.6, -16 + 56.5 * k / 9, -s * 1.7, 0)
        for k in range(9):
            y = -16 + 56.5 * (k + .5) / 9
            L.append(dict(at=(s * 28.1, y, 9.6), to=(s * 27.1, y, 17), cd=900, cone=100, blend=1.0, size=.1, color="#fff0dc"))
        L.append(dict(at=(s * 36.3, -25.9, 9.6), to=(s * 35.5, -25.9, 18), cd=1800, cone=110, blend=1.0, size=.1, color="#fff0dc"))
    return dict(lamps=L)


V = [(-70, 20, 110, (0, 0, 20), 50), (-22, 5, 90, (0, -38, 9), 60), (90, 60, 120, (0, 0, 20), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((14, -82, 3.1), (0, -38, 13), 62, 0), ((5.4, -46.5, 3.1), (-1.6, -40, 5.2), 82, 0), ((-62, -62, 3.1), (-26, -20, 12), 64, 0), ((-46, 0, 3.1), (-27, 6, 11), 80, 0), ((95, -90, 90), (0, 0, 20), 46, 0),
        ((14, -82, 3.1), (0, -38, 13), 62, 1), ((5.4, -46.5, 3.1), (-1.6, -40, 5.2), 82, 1), ((-90, 80, 70), (0, 0, 20), 50, 0), ((46, 10, 4.2), (27, 14, 9), 80, 0), ((-44, -58, 3.1), (-22, -38, 14), 40, 0), ((-13, -48, 14), (-9, -39, 14), 80, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(x, y) for x, y in UP] + [(-x, y) for x, y in UP[::-1]], extrude=2.2, reach=6.3, far_size=1024, size=(900, 700), mid=85, to=420, wear=wear)
