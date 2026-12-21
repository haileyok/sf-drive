"""Buses and big machines that stand in the parking lane or on a site: school buses, open double-deckers, the plain coaches of those who work down south, a library, a surgery and showers on wheels, small cars for
visitors, a digger, a crane, a pump and a paver. All names on them are invented.
Along x, the nose at -x; the street side is the front (-y), the kerb with the doors behind. Origin: on the road, the middle of the length. items_wheels.py finds the places."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect
from recipes_goods import words
from recipes_trucks import AMBER, FRAME, RED, RUB, WHITE, beacon, cab, cabover, coat, hooded, mirrors, running, seam, slab
from recipes_walk import art
from recipes_wheels import ALU, BLACK, arch
from recipes_works import CHROME, GALV, GLASS, STEEL, TYRE, lamp, road_wheel, side_words

DARK = Mat("paint", "#0b0c0d", .95, wear=0, dirt=.2)
PLATE = Mat("paper", "#e6e3d6", .5, wear=.1, dirt=.4)
SEATS = Mat("plastic", "#1c2225", .2, wear=0, dirt=.05)


def wheels(k, xs, R, W, w=.27, rim="#c9cccc", front=1, dual=True):
    """axles under a closed body: xs from the nose; the first `front` of them steer. Dark tubs between the wheels, so that nobody looks through"""
    for i, x in enumerate(xs):
        for s in (-1, 1):
            road_wheel(k, (x, s * (W - .03 - w / 2), R), R, w, rim, side=-s, nuts=10, dish=.5 if i < front else -.35)
            if dual and i >= front:
                with k.at(x, s * (W - .05 - w * 1.68), R, rx=90):
                    k.lathe([(R * .6, -w * .43), (R * .95, -w * .48), (R, -w * .36), (R, w * .36), (R * .95, w * .48), (R * .6, w * .43)], TYRE, 16, least=8)
        k.tube([(x, -W + .3, R), (x, W - .3, R)], .06, FRAME, 7)
        k.box((x, 0, R * 1.35), (R * 2.5, 2 * W - (.72 if i < front else 1.25), R * 1.2), DARK, 0)


def hoop(x, R, r, z0):
    """the edge of the sheet over a wheel, from the lower edge at z0 round to it again"""
    if z0 >= R:
        t = math.asin(min(.95, (z0 - R) / r))
        return [(x + r * math.cos(a), R + r * math.sin(a)) for a in np.linspace(math.pi - t, t, 11)]
    return [(x - r, z0), *arch(x, R, r, 11), (x + r, z0)]


def pressed(k, P, W, m, r=.09, b=.05):
    """cab() for long sides: the corners are rounder than the rims, so that the rim never folds over itself in a corner"""
    P = np.asarray(P, float)
    a, c = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    t = (a * c).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1), 1e-9)
    if k.lod < 2:
        P = np.array(fillet(P, np.where(t < .88, r, 0), 3 if not k.lod else 1, closed=True))
    slab(k, P, -W, W, m, b, steps=3)


def shell(k, x0, x1, W, z0, zr, H, m, axles=(), R=.48, rake=0.0, rear=0.0, roof=None, sq=.52, gap=1.26):
    """a bus: flat sides with an arch over every wheel up to zr, above them a roof that is round to its sides and its ends; rake: how far the front leans back on its way up"""
    P = [(x0 + .02, z0)]
    for x in axles:
        P += hoop(x, R, R * gap, z0)
    P += [(x1 - .02, z0), (x1, z0 + .1), (x1 - rear, zr), (x0 + rake, zr)]
    if rake:
        P += [(x0 + .06, z0 + (zr - z0) * .42)]
    P += [(x0, z0 + (zr - z0) * .30), (x0, z0 + .1)]
    pressed(k, P, W, m)
    for x in axles:
        for s in (-1, 1):
            k.tube([(a, s * (W + .004), b) for a, b in hoop(x, R, R * gap, z0 + .01)], .018, BLACK, 5)
    A = np.linspace(0, math.pi, 17)
    a, b, h = x0 + rake, x1 - rear, H - zr
    st = [(a - .004, .06, .42), (a + .04, .025, .72), (a + .13, .005, .93), (a + .30, 0, 1), (b - .30, 0, 1), (b - .13, .005, .93), (b - .04, .025, .72), (b + .004, .06, .42)]
    k.loft([np.column_stack([np.full(17, x), (W - .008 - i) * np.sign(np.cos(A)) * np.abs(np.cos(A)) ** sq, zr - .02 + (h + .02) * f * np.abs(np.sin(A)) ** sq]) for x, i, f in st], roof or m, sharp=50)
    return a, b


def windows(k, a, b, z0, z1, W, n, post, side=(-1, 1), sash=0.0, seats=.8, gap=.06, m=GLASS):
    """a row of windows on the sides: one sheet of glass, what one makes out behind it (the backs of seats), rubber round it, posts and sashes on it"""
    for s in side:
        y = s * W
        slab(k, rrect(b - a, z1 - z0, .05, 2, (a + b) / 2, (z0 + z1) / 2), *sorted((y + s * .001, y + s * .007)), m)
        for x in np.arange(a + seats * .6, b - .25, seats) if seats else ():
            h = (z1 - z0) * .46
            slab(k, [(x - .10, z0 + .012), (x + .17, z0 + .012), (x + .20, z0 + h * .9), (x + .15, z0 + h), (x - .02, z0 + h), (x - .07, z0 + h * .88)], *sorted((y + s * .007, y + s * .0076)), SEATS, detail=True)
        for i in range(1, n):
            k.box((a + (b - a) * i / n, y + s * .008, (z0 + z1) / 2), (gap, .010, z1 - z0 + .004), post, .002)
        if sash:
            for i in range(n):
                k.box((a + (b - a) * (i + .5) / n, y + s * .009, z0 + (z1 - z0) * sash), ((b - a) / n - gap, .010, .022), ALU, .001, detail=True)
        for p, q in (((a, z0), (b, z0)), ((a, z1), (b, z1)), ((a, z0), (a, z1)), ((b, z0), (b, z1))):
            k.beam((p[0], y + s * .006, p[1]), (q[0], y + s * .006, q[1]), .022, .012, BLACK, up=(0, 1, 0), bev=0)


def door(k, x, y, w, z0, z1, m, leaves=2, s=1, low=.35):
    """a door with folding leaves on the side y: a frame of rubber, tall panes"""
    k.box((x, y + s * .003, (z0 + z1) / 2), (w + .06, .010, z1 - z0 + .05), BLACK, .003)
    q = w / leaves
    for i in range(leaves):
        c = x - w / 2 + q * (i + .5)
        k.box((c, y + s * .010, (z0 + z1) / 2), (q - .022, .016, z1 - z0), m, .008), k.box((c, y + s * .020, (z0 + low + z1) / 2 - .02), (q - .15, .006, z1 - z0 - low - .14), GLASS, .02)
        k.tube([(c + (q * .36 if i % 2 == 0 else -q * .36), y + s * .045, z0 + .7), (c + (q * .36 if i % 2 == 0 else -q * .36), y + s * .045, z0 + 1.2)], .010, CHROME, 6, detail=True)


def glass_front(k, x, W, z0, z1, rake, wipers=True, split=True, m=GLASS, r=.10):
    """the big pane of a flat nose: it lies on a front that leans back by `rake` between z0 and z1"""
    p, q = np.array([x, 0, z0]), np.array([x + rake, 0, z1])
    d = (q - p) / np.linalg.norm(q - p)
    n = np.array([-d[2], 0, d[0]])
    L = np.linalg.norm(q - p)
    k.beam(p + n * .004, q + n * .004, 2 * W, .014, m, (1, 0, 0), .006)
    if split:
        k.beam(p + n * .013, q + n * .013, .035, .008, BLACK, (1, 0, 0), .002)
    for y in (-W * .55, W * .45) if wipers else ():
        a = p + n * .022 + d * .03
        k.beam(a + [0, y + .1, 0], a + [0, y - .30, 0] + d * L * .42, .016, .012, BLACK, (1, 0, 0), 0), k.beam(a + [0, y - .02, 0] + d * L * .20, a + [0, y - .34, 0] + d * L * .52, .022, .010, BLACK, (1, 0, 0), 0, detail=True)


def head(k, x, y, z, w=.34, h=.16, n=2):
    """head lamps in a dark frame"""
    k.box((x, y, z), (.05, w, h), BLACK, .02)
    for i in range(n):
        with k.at(x - .026, y + (i - (n - 1) / 2) * w / n * .92, z, ry=-90):
            r = min(w / n, h) * .42
            k.lathe([(r, 0), (r, .008), (r * .8, .010), (0, .004)], CHROME, 14), k.lathe([(r * .82, .008), (r * .6, .018), (0, .022)], WHITE, 12)


# ------------------------------------------------------------------ to school
@kind("school_bus", 4, {}, "trucks", scale=(1, 1), budget=18000, coarse=1700)
def school_bus(k):
    """yellow, three black rails: 0 long, its engine before it, 1 a short one, 2 a long one with a flat nose, 3 an old one that somebody lives in: green and cream, a stove, bicycles, plants on the roof"""
    n = k.n
    L = (10.7, 7.0, 11.2, 9.3)[n]
    c = ("#dd9b1d", "#e0a024", "#d9951a", "#5f8a7c")[n]
    m = coat(c, .05 if n != 3 else .25, .35 if n != 3 else .55)
    top = m if n in (1, 2) else coat("#e6e3d6" if n == 0 else "#ddd2b4", .05, .5)
    rail = Mat("paint", "#17181a", .45, .1, wear=.15, dirt=.4) if n != 3 else Mat("paint", "#d8cfae", .5, wear=.3, dirt=.4)
    W, R, z0, zr, H = 1.20, .49, .56, 2.62, 3.08
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    flat = n == 2
    hood = 0 if flat else 1.42
    ax = 2.05 if flat else .98
    rear = X(L - (3.0 if n != 1 else 1.75))
    wheels(k, (X(ax), rear), R, W, rim="#e4e2da" if n != 3 else "#c9a03a")
    b0, b1 = X(hood), X(L)
    a, b = shell(k, b0, b1, W, z0, zr, H, m, (X(ax), rear) if flat else (rear,), R, rake=.26 if flat else .20, roof=top)
    for q in np.linspace(a + 1.1, b - 1.1, 6 if n != 1 else 3):       # the seams of the roof
        A = np.linspace(.25, math.pi - .25, 13)
        k.tube([(q, W * np.sign(math.cos(t)) * abs(math.cos(t)) ** .52, zr + (H - zr) * abs(math.sin(t)) ** .52 + .001) for t in A], .012, top, 4, detail=True)
    if not flat:                                 # bonnet, wings, lamps
        hz = 1.72
        P = [(X(.05), .66), (X(hood + .06), .66), (X(hood + .06), hz + .05), (X(.62), hz - .02), (X(.20), hz - .10), (X(.06), hz - .24)]
        slab(k, P, -W * .70, W * .70, m, .07, steps=3)
        for s in (-1, 1):
            P = [(X(.14), .52)] + [(X(ax) - R * 1.22, .52), *arch(X(ax), R, R * 1.22, 11), (X(ax) + R * 1.22, .52)][1:-1] + [(X(hood + .10), .60), (X(hood + .10), 1.02), (X(ax + .40), 1.24), (X(.42), 1.26), (X(.16), 1.12)]
            slab(k, P, *sorted((s * W * .64, s * W * .975)), m, .05, steps=2)
            head(k, X(.115), s * W * .80, .92, .30, .20, 1), k.box((X(.10), s * W * .80, 1.09), (.05, .16, .07), AMBER, .012)
            k.tube([(X(.45), s * W * .82, 1.25), (X(.30), s * W * .88, 1.62), (X(.24), s * W * .90, 1.70)], .012, BLACK, 6), k.lathe([(0, -.03), (.10, -.02), (.125, 0), (.10, .03), (0, .045)], BLACK, 14, c=(X(.24), s * W * .90, 1.80), sy=.8)
        k.box((X(.045), 0, 1.10), (.05, W * 1.05, .52), Mat("paint", "#22262a", .5, wear=.1, dirt=.3), .03)
        for i in range(6):
            k.box((X(.018), 0, .90 + i * .08), (.012, W * .92, .022), CHROME if n != 3 else rail, .003)
        k.beam((X(.7), -.02, hz + .012), (X(1.3), -.02, hz + .050), .02, .02, BLACK, bev=0, detail=True)
        glass_front(k, b0 + .078, W * .90, 1.86, 2.60, .125)
    else:
        glass_front(k, b0 + .070, W * .93, 1.62, 2.60, .185)
        for s in (-1, 1):
            head(k, b0 - .010, s * .86, .98, .42, .19, 2), k.box((b0 - .014, s * .86, 1.14), (.03, .22, .07), AMBER, .012)
        for i in range(5):
            k.box((b0 - .006, 0, .90 + i * .07), (.02, .95, .026), rail, .003)
        words_front(k, "214", b0 - .004, 1.36, .13, "#17181a", .5)
    k.box((X(-.02), 0, .62), (.13, 2 * W - .04, .26), rail if n != 3 else CHROME, .03), k.box((X(-.090), .25, .62), (.006, .30, .15), PLATE, 0)
    k.box((b1 + .05, 0, .64), (.13, 2 * W - .04, .24), rail if n != 3 else CHROME, .03)
    mirrors(k, b0 + .22, W, 1.86, .40)
    # the sides: rails, windows, the door
    fw = b0 + (.62 if not flat else .55)
    we = b1 - .45
    nw = int(round((we - fw - 1.0) / .72))
    ds = b0 + (.85 if not flat else .92)          # the door is on the side of the kerb
    windows(k, fw + .08, fw + .72, 1.98, 2.55, W, 1, m, side=(-1,), sash=.55, seats=0)
    windows(k, fw + 1.0, we, 1.98, 2.55, W, nw, m, sash=.55, seats=.72, gap=.085)
    for s in (-1, 1):
        for z in (.98, 1.42, 1.88):
            u = fw + .95 if s > 0 else b0 + .20
            if z == .98:                         # broken by the arches
                e = [(u if not flat else X(ax) + R * 1.34, rear - R * 1.34), (rear + R * 1.34, b1 - .06)]
                if u >= rear - R * 1.4:
                    e = e[1:]
            else:
                e = [(u, b1 - .05)]
            for p, q in e:
                k.box(((p + q) / 2, s * (W + .010), z), (q - p, .030, .055), rail, .008)
    if flat:                                     # before the first wheel only the skirt
        k.box((b0 + .5, -W - .010, 1.42), (.5, .02, .05), rail, .006)
    door(k, ds - .10 if not flat else ds - .22, W, .72, .66, 2.50, m if n != 3 else rail)
    k.box((b0 + .62, W + .03, .44), (.70, .16, .05), GALV, .008)
    # the face above the pane and the tail
    if n != 3:
        for x, s in ((a - .006, -1), (b + .006, 1)):
            for y in (-.92, -.66, .66, .92):
                k.box((x, y, 2.80), (.03, .23, .21), DARK, .02)
                with k.at(x + s * .015, y, 2.80, ry=90 * s):
                    k.lathe([(.085, 0), (.085, .018), (.06, .03), (0, .036)], RED if abs(y) > .8 else AMBER, 14)
        words_front(k, "SCHOOL BUS", a - .028, 2.80, .145, "#17181a", 1.0, m), words_back(k, "SCHOOL BUS", b + .028, 2.80, .145, "#17181a", 1.0, m)
        side_words(k, L, 1.65, W + .001, ("OUTER FOG SCHOOL DISTRICT", "LITTLE HILLS PRESCHOOL", "EUCALYPTUS UNIFIED SCHOOLS")[n], "BarlowCondensed-Bold", .16, "#17181a", (4.4, 2.6, 4.6)[n], (b0 + b1) / 2 + .35)
        side_words(k, L, 1.20, W + .001, ("214", "7", "88")[n], "BarlowCondensed-Bold", .17, "#17181a", .5, b1 - .75)
        words_back(k, ("214", "7", "88")[n], b1 + .004, 1.20, .17, "#17181a", .5)
        # the sign that swings out, folded
        o = [(.225 * math.cos(math.pi / 8 + i * math.pi / 4), .225 * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
        with k.at(b0 + .72, -W - .050, 1.64, rx=90):
            k.prism(o, 0, .012, Mat("paint", "#e8e6de", .4), 0), k.prism([(u * .93, v * .93) for u, v in o], .012, .014, Mat("paint", "#b3201c", .4), 0)
            k.letters("STOP", "BarlowCondensed-Bold", .13, .0015, Mat("paint", "#f0eee6", .4), z=.0145, width=.33)
        k.box((b0 + .97, -W - .03, 1.64), (.08, .06, .34), BLACK, .01)
        k.tube([(X(-.10), W - .12, .78), (X(-.10), -.55, .78), (X(-.10), -.55, .70)], .012, m, 6)          # the arm that keeps children off the bumper
        beacon(k, b1 - 1.6, 0, H, WHITE, .05)
    # tail: a door in the middle, panes, lamps
    k.box((b1 + .006, 0, 1.72), (.012, .92, 1.62), m, .008), k.box((b1 + .014, 0, 2.18), (.008, .70, .50), GLASS, .02), k.box((b1 + .014, 0, 1.38), (.008, .70, .32), GLASS, .02), k.box((b1 + .03, .34, 1.70), (.03, .06, .20), rail, .008)
    for p, q in (((-.47, .90), (-.47, 2.55)), ((-.47, 2.55), (.47, 2.55)), ((.47, 2.55), (.47, .90))):
        k.beam((b1 + .008, *p), (b1 + .008, *q), .014, .006, DARK, up=(1, 0, 0), bev=0, detail=True)
    for s in (-1, 1):
        k.box((b1 + .010, s * .82, 2.22), (.010, .46, .52), GLASS, .02)
        for z, mm, r in ((1.62, RED, .085), (1.40, AMBER, .07), (1.22, WHITE, .05)):
            with k.at(b1 + .004, s * 1.00, z, ry=90):
                k.lathe([(r + .012, 0), (r + .012, .012), (r, .014), (r * .8, .026), (0, .032)], mm, 14)
    for q in (.32, .68) if n != 1 else (.5,):
        k.box((a + (b - a) * q, 0, H + .012), (.62, .62, .06), Mat("plastic", "#d8d6cc", .5, wear=.1, dirt=.5), .02)
    if n == 3:                                   # lived in
        g = Mat("wood", "#a9835a", .8, wear=.3, dirt=.3)
        cur = [Mat("rug", q, .95, wear=0) for q in ("#a8604a", "#c9a65a", "#6a7a8a", "#b98a6a")]
        for s in (-1, 1):
            for i in range(nw):
                if (i * 3 + (s > 0)) % 4:
                    xx = fw + 1.0 + (we - fw - 1.0) * (i + .5) / nw
                    for e in (-1, 1):
                        k.box((xx + e * .19, s * (W + .0085), 2.27), (.20, .002, .52), cur[(i + (s > 0)) % 4], 0)
        x0, x1 = a + 2.2, b - .5                 # a deck on the roof
        for i in range(11):
            k.box(((x0 + x1) / 2, (i - 5) * .16, H + .09), (x1 - x0, .145, .025), g, .003)
        for x in np.linspace(x0 + .1, x1 - .1, 4):
            k.box((x, 0, H + .045), (.07, 1.8, .07), FRAME, .004)
        for s in (-1, 1):
            k.tube([(x0, s * .88, H + .55), (x1, s * .88, H + .55)], .014, STEEL, 6)
            for x in np.linspace(x0, x1, 5):
                k.tube([(x, s * .88, H + .06), (x, s * .88, H + .55)], .013, STEEL, 6)
        k.tube([(x0 - .6, .55, H - .12), (x0 - .6, .55, H + .75)], .065, STEEL, 10), k.lathe([(0, .95), (.12, .82), (.10, .80), (0, .84)], STEEL, 12, c=(x0 - .6, .55, H - .02))
        for i, (x, y) in enumerate(((x0 + .4, -.5), (x0 + .45, .45), (x1 - .5, .5))):
            k.lathe([(0, 0), (.15, 0), (.19, .28), (.17, .28), (.15, .22), (0, .22)], Mat("ceramic", ("#a85a3a", "#8a9a9a", "#a85a3a")[i], .8, wear=.1), 14, c=(x, y, H + .105))
            for j in range(26):
                t, r, h = k.u(0, TAU), k.u(.1, .34), k.u(.2, .55)
                k.tube([(x, y, H + .33), (x + r * .5 * math.cos(t), y + r * .5 * math.sin(t), H + .35 + h), (x + r * math.cos(t), y + r * math.sin(t), H + .30 + h * .8)], (.012, .016, .002), Mat("plastic", ("#4f6a38", "#6f7a3a", "#3f5a34")[j % 3], .7, wear=0, dirt=.2), 3, detail=j > 14)
        for i, (cc, z) in enumerate((("#8a2f28", 1.05), ("#2f4a63", 1.05))):    # two bicycles on a rack behind
            xx = b1 + .22 + i * .2
            for y in (-.52, .52):
                with k.at(xx, y + i * .08, z + .30, ry=90):
                    k.tube([(.33 * math.cos(t), .33 * math.sin(t), 0) for t in np.linspace(0, TAU, 25)[:-1]], .018, TYRE, 6, closed=True)
                    for j in range(9):
                        t = j * TAU / 9
                        k.beam((0, 0, 0), (.32 * math.cos(t), .32 * math.sin(t), 0), .003, .003, STEEL, bev=0, detail=True)
            f = Mat("paint", cc, .35, wear=.2, dirt=.3)
            y0 = i * .08
            for p, q in (((-.52, .30), (-.18, .30)), ((-.18, .30), (.38, .74)), ((-.18, .30), (-.30, .78)), ((-.30, .72), (.36, .78)), ((-.52, .30), (-.29, .70)), ((.52, .30), (.36, .84))):
                k.tube([(xx, p[0] + y0, z + p[1]), (xx, q[0] + y0, z + q[1])], .015, f, 6)
            k.pillow((xx, -.31 + y0, z + .84), (.13, .24, .05), BLACK, .02, (2, 3, 1)), k.tube([(xx - .22, .38 + y0, z + .93), (xx, .36 + y0, z + .92), (xx + .10, .38 + y0, z + .93)], .012, STEEL, 6)
        for y in (-.35, .35):
            k.tube([(b1, y, .70), (b1 + .55, y, .70), (b1 + .55, y, 1.75)], .022, FRAME, 7)
        side_words(k, L, 1.66, W + .001, "SLOW BOAT", "Shrikhand", .26, "#e9dfc0", 1.9, (b0 + b1) / 2 + .2)


def words_front(k, t, x, z, size, col, width, back=None):
    """on a face that looks to -x"""
    if back:
        k.box((x + .010, 0, z), (.018, width + .12, size + .10), back, .004)
    with k.at(rz=-90):
        words(k, t, "BarlowCondensed-Bold", size, col, 0, x - .001, z, width, deep=.002)


def words_back(k, t, x, z, size, col, width, back=None, font="BarlowCondensed-Bold"):
    if back:
        k.box((x - .010, 0, z), (.018, width + .12, size + .10), back, .004)
    with k.at(rz=90):
        words(k, t, font, size, col, 0, -x - .001, z, width, deep=.002)


# ------------------------------------------------------------------ for visitors
TOUR = [("#a8231d", "#e9dfc6", "FOG HOPPER", "Shrikhand", "hop on - hop off - hold your hat", "#f3ead0"), ("#e6e1d2", "#2f6a5a", "SEVEN HILLS & A BRIDGE", "Righteous", "the whole city in two hours", "#1f4a40"), ("#24506a", "#d9a23a", "LOOK UP TOURS", "Bungee", "windy side: left", "#f0c65a")]


@kind("tour_bus", 3, {}, "trucks", scale=(1, 1), budget=18500, coarse=1800)
def tour_bus(k):
    """two decks, the upper one open: rows of seats, a low screen in front, stairs at the tail: 0 red, 1 cream and green with a canvas over the front half, 2 blue with a row of flags"""
    n = k.n
    c, band, name, font, line, ink = TOUR[n]
    m, t = coat(c, .06, .35), coat(band, .06, .35)
    L, W, R, z0, zd, H = 10.6, 1.24, .50, .40, 2.42, 3.32
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    ax, rr = X(2.35), X(L - 3.1)
    wheels(k, (ax, rr), R, W, rim="#d5d4cd")
    P = [(X(.02), z0), *[q for x in (ax, rr) for q in ((x - R * 1.26, z0), *arch(x, R, R * 1.26, 11), (x + R * 1.26, z0))], (X(L), z0 + .05), (X(L), zd + .02), (X(.20), zd + .02), (X(.05), 1.35), (X(0), .95), (X(0), z0 + .1)]
    pressed(k, P, W, m)
    for x in (ax, rr):
        for s in (-1, 1):
            k.tube([(x - R * 1.26, s * (W + .003), z0 + .01), *[(a, s * (W + .004), b) for a, b in arch(x, R, R * 1.26, 11)], (x + R * 1.26, s * (W + .003), z0 + .01)], .018, BLACK, 5)
    # the upper deck: a wall all round, a rail on it, floor inside
    wall = .62
    for s in (-1, 1):
        slab(k, [(X(.20), zd), (X(L - .02), zd), (X(L - .02), zd + wall + .30), (X(L - 1.6), zd + wall + .30), (X(L - 2.0), zd + wall), (X(1.1), zd + wall), (X(.36), zd + wall + .30), (X(.26), zd + wall + .28)], *sorted((s * (W - .055), s * W)), m, .015)
        k.tube([(X(1.15), s * (W - .03), zd + wall + .16), (X(L - 2.1), s * (W - .03), zd + wall + .16)], .018, CHROME, 7)
        for x in np.linspace(X(1.15), X(L - 2.1), 6):
            k.tube([(x, s * (W - .03), zd + wall - .02), (x, s * (W - .03), zd + wall + .16)], .015, CHROME, 6)
        k.box(((X(.3) + X(L)) / 2, s * (W + .004), zd + .05), (L - .5, .012, .10), t, .003)
    k.box((X(.30), 0, zd + .40), (.06, 2 * W - .08, .82), m, .015), k.box((X(L - .04), 0, zd + .44), (.06, 2 * W - .08, .92), m, .015)
    p, q = np.array([X(.24), 0, zd + .80]), np.array([X(.42), 0, zd + 1.24])
    k.beam(p, q, 2 * W - .16, .012, Mat("plastic", "#33454c", .05, wear=0, dirt=.2), (1, 0, 0), .003), k.tube([(X(.42), -W + .08, zd + 1.25), (X(.42), W - .08, zd + 1.25)], .016, CHROME, 7)
    k.box((X(L / 2), 0, zd + .035), (L - .5, 2 * W - .12, .03), RUB, 0)
    seat = [Mat("plastic", q, .45, wear=.15, dirt=.35) for q in ({0: "#2f3a44", 1: "#3a6a5a", 2: "#c98a2c"}[n], {0: "#a8231d", 1: "#e0d6bc", 2: "#24506a"}[n])]
    for i, x in enumerate(np.arange(X(.95), X(L - 2.2), .80)):
        for y in (-.86, -.42, .42, .86):
            k.box((x + .06, y, zd + .46), (.42, .41, .055), seat[0], .02), k.beam((x + .24, y, zd + .46), (x + .33, y, zd + .98), .41, .045, seat[0], (1, 0, 0), .02)
        for s in (-1, 1):
            k.tube([(x + .29, s * .24, zd + .80), (x + .34, s * .24, zd + 1.02), (x + .34, s * 1.04, zd + 1.02), (x + .29, s * 1.04, zd + .80)], .013, CHROME, 6, detail=i % 2 == 1), k.box((x + .08, s * .64, zd + .24), (.06, .62, .40), FRAME, .004)
    # the stairs' hood
    k.box((X(L - .95), -.62, zd + .62), (1.5, 1.05, .06), m, .02), k.box((X(L - 1.65), -.62, zd + .34), (.05, 1.05, .56), m, .01)
    glass_front(k, X(.052), W * .93, 1.38, zd - .10, .135)
    k.box((X(.175), 0, zd + .30), (.05, 1.7, .30), BLACK, .02), words_front(k, ("ALL SIGHTS", "THE LOOP", "BRIDGE & BAY")[n], X(.148), zd + .30, .17, "#f0c85a", 1.4)
    for s in (-1, 1):
        head(k, X(-.004), s * .92, .82, .36, .20, 2), k.box((X(-.004), s * .92, .98), (.03, .30, .07), AMBER, .012)
        k.tube([(X(.10), s * (W - .1), 2.25), (X(-.20), s * (W + .10), 2.22), (X(-.22), s * (W + .10), 1.98)], .018, BLACK, 7), k.box((X(-.22), s * (W + .10), 1.82), (.09, .20, .36), BLACK, .03)
        k.box((X(L) + .012, s * 1.04, 1.30), (.02, .13, .42), RED, .01), k.box((X(L) + .012, s * 1.04, 1.02), (.02, .13, .12), AMBER, .01)
    k.box((X(-.03), 0, .54), (.12, 2 * W, .24), t, .03), k.box((X(-.094), 0, .54), (.006, .30, .15), PLATE, 0), k.box((X(L + .04), 0, .56), (.12, 2 * W, .22), t, .03)
    door(k, X(1.10), W, 1.05, .46, 2.28, m), door(k, X(5.35), W, 1.05, .46, 2.28, m)
    windows(k, X(.55), X(1.55), 1.40, 2.26, W, 1, m, side=(-1,), seats=0)
    windows(k, X(1.95), X(4.65), 1.40, 2.26, W, 2, BLACK, side=(1,), seats=.85, gap=.04), windows(k, X(6.05), X(9.6), 1.40, 2.26, W, 3, BLACK, side=(1,), seats=.85, gap=.04)
    windows(k, X(1.75), X(9.6), 1.40, 2.26, W, 6, BLACK, side=(-1,), seats=.85, gap=.04)
    k.box((X(L) + .008, 0, 1.92), (.010, 1.7, .62), GLASS, .03)
    for i in range(6):
        k.box((X(L) + .008, 0, .86 + i * .07), (.016, 1.3, .03), BLACK, .003)
    words_back(k, name, X(L) - .008, zd + .52, .20 if n != 1 else .16, ink, 1.9, font=font)
    side_words(k, L, zd + .36, W + .001, name, font, .36 if n != 1 else .30, ink, (3.6, 5.0, 4.2)[n], X(4.6))
    words(k, line, "BarlowCondensed-Bold", .15, ink, X(4.95), -W - .001, 1.16, 3.2, deep=.003)
    words(k, "tickets on board - 415 555 01" + ("36", "81", "57")[n], "BarlowCondensed-Medium", .09, ink, X(4.6), -W - .001, .86, 2.0, deep=.003), words_kerb(k, "415 555 01" + ("36", "81", "57")[n], "BarlowCondensed-Bold", .17, ink, X(3.9), W + .001, 1.02, 1.3)
    for s in (0, 180):
        with k.at(rz=s):
            art(k, ("hills", "sun", "hills")[n], X(L - 1.0) * (1 if s == 0 else -1), 1.02, .72, lambda a, b: -W - .004, *(("#e9dfc6", "#e3a83c", "#7a1814"), ("#2f6a5a", "#d9a23a", "#8fb09a"), ("#d9a23a", "#e9dfc6", "#16364a"))[n])
    if n == 1:                                   # a canvas on hoops
        A = np.linspace(0, math.pi, 13)
        f = lambda t: (W - .04) * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .55  # noqa: E731
        g = lambda t: zd + 1.32 + .62 * np.abs(np.sin(t)) ** .55  # noqa: E731
        for x in np.linspace(X(1.0), X(5.0), 5):
            k.tube([(x, -W + .04, zd + .5), *[(x, float(f(q)), float(g(q))) for q in A[::-1]], (x, W - .04, zd + .5)], .016, CHROME, 6)
        k.grid(lambda u, v: np.column_stack([X(.95) + 4.1 * u, f(math.pi * v), g(math.pi * v) + .02 - .035 * np.abs(np.sin(u * math.pi * 4)) * np.sin(math.pi * v)]), 16, 14, Mat("canvas", "#2f6a5a", .9, wear=.1, dirt=.4), thick=.006)
    if n == 2:
        for i, x in enumerate(np.linspace(X(1.6), X(8.2), 9)):
            k.tube([(x, -W + .03, zd + wall), (x, -W + .03, zd + wall + .75)], .007, CHROME, 5)
            cc = ("#a8231d", "#e6e1d2", "#d9a23a")[i % 3]
            k.grid(lambda u, v: np.column_stack([x + .32 * u * (1 - .1 * v), -W + .03 + .035 * np.sin(u * 5 + i), zd + wall + .74 - .24 * v * (1 - .7 * u) - .06 * u]), 5, 3, Mat("canvas", cc, .85, wear=.05), thick=.003)


# ------------------------------------------------------------------ to work and back
@kind("shuttle_coach", 4, {}, "trucks", scale=(1, 1), budget=17500, coarse=1600)
def shuttle_coach(k):
    """the coaches that wait at the kerb in the morning: high, plain, dark panes in one row: 0 white, 1 silver, 2 dark blue, 3 a small one with its engine before it"""
    n = k.n
    c = ("#e6e6e1", "#a9adae", "#23303f", "#e2e1da")[n]
    m = coat(c, .02, .28, .24) if n != 1 else Mat("paint", c, .25, .55, wear=.02, dirt=.3)
    if n == 3:
        L, W, R, z0, zr, H = 7.6, 1.16, .40, .48, 2.55, 2.92
    else:
        L, W, R, z0, zr, H = 12.4, 1.27, .52, .36, 3.10, 3.50
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    dark = Mat("plastic", "#20282c", .06, wear=0, dirt=.15)
    if n == 3:
        rr = X(L - 2.1)
        xc = hooded(k, xf, W * .90, R, m, H=2.22, hood=1.0, L=2.35, z0=.50, ax=.95, bumper=BLACK, stack=False, marks=0, low=.22)
        wheels(k, (X(.95), rr), R, W * .93, .24)
        a, b = shell(k, xc - .55, X(L), W, z0, zr, H, m, (rr,), R)
        slab(k, [(xc - 1.10, 2.14), (xc - .5, 2.14), (xc - .5, H - .06), (xc - .72, H - .12), (xc - 1.0, 2.36)], -W + .12, W - .12, m, .06, steps=2)
        door(k, xc - .02, W, .82, .56, 2.40, m)
        windows(k, xc + .55, X(L - .35), 1.45, 2.42, W, 4, BLACK, side=(1,), seats=.8, gap=.03, m=dark), windows(k, xc - .35, X(L - .35), 1.45, 2.42, W, 5, BLACK, side=(-1,), seats=.8, gap=.03, m=dark)
        side_words(k, L, 1.12, W + .001, "LANTERN HOTELS", "Oswald", .15, "#2f4a63", 1.9, X(L - 1.75) - .9), side_words(k, L, .92, W + .001, "guests' shuttle", "Lobster", .13, "#a8733a", 1.0, X(L - 1.75) - .9)
        k.box((X(L) + .008, 0, 1.95), (.010, 1.5, .80), dark, .03)
        zl = 1.0
    else:
        ax, r1, r2 = X(2.75), X(L - 3.75), X(L - 2.45)
        wheels(k, (ax, r1, r2), R, W, rim="#c4c7c8")
        a, b = shell(k, xf, X(L), W, z0, zr, H, m, (ax, r1, r2), R, rake=.42, rear=.06, gap=1.2)
        glass_front(k, X(.10), W * .95, 1.42, 3.16, .325, split=False, m=dark)
        k.box((X(.33), 0, 2.86), (.03, 1.1, .20), BLACK, .01), words_front(k, ("4 SOUTH", "SPECIAL", "17 PENINSULA")[n], X(.312) - .02, 2.86, .12, "#f0a83a", .8)
        windows(k, X(1.55), X(L - .55), 1.72, 2.96, W, 7, BLACK, side=(-1,), seats=.86, gap=.025, m=dark), windows(k, X(1.75), X(L - .55), 1.72, 2.96, W, 7, BLACK, side=(1,), seats=.86, gap=.025, m=dark)
        windows(k, X(.72), X(1.42), 1.50, 2.70, W, 1, BLACK, side=(-1,), seats=0, m=dark)
        door(k, X(1.10), W, .86, .44, 2.72, dark, leaves=1)
        for s in (-1, 1):                        # flaps of the hold
            e = np.linspace(ax + R * 1.35, r1 - R * 1.35, 5)
            for p, q in zip(e[:-1], e[1:]):
                seam(k, [(p + .02, .46), (p + .02, 1.36), (q - .02, 1.36), (q - .02, .46), (p + .02, .46)], W)
                k.box(((p + q) / 2, s * (W + .010), .62), (.14, .02, .05), BLACK, .006, detail=True)
            k.box(((X(.5) + X(L)) / 2, s * (W + .003), 1.52), (L - .7, .008, .05 if n else .09), Mat("paint", ("#8f979a", "#5a6064", "#c9cdd0")[n], .3, .3, wear=0), 0)
            head(k, X(.018), s * .90, .84, .52, .20, 2), k.box((X(.02), s * 1.18, .90), (.06, .10, .16), AMBER, .015)
            k.tube([(X(.38), s * (W - .12), 3.02), (X(-.10), s * (W + .02), 2.98), (X(-.22), s * (W + .04), 2.72)], .028, m, 8), k.box((X(-.22), s * (W + .04), 2.42), (.12, .24, .58), m, .045), k.box((X(-.158), s * (W + .04), 2.42), (.004, .19, .50), Mat("steel", "#c3cbd0", .05, wear=0, dirt=.1), 0)
            for i in range(5):                   # the engine's louvres
                k.box((X(L - 1.0), s * (W + .004), .74 + i * .09), (.95, .012, .035), BLACK, .003)
        k.box((X(.030), 0, .84), (.03, 1.1, .22), BLACK, .02), k.box((X(-.02), 0, .50), (.10, 2 * W - .06, .22), m, .04), k.box((X(-.074), 0, .50), (.006, .30, .15), PLATE, 0)
        k.box((X(L) - .030, 0, 2.35), (.012, 1.9, .80), dark, .04)
        for i in range(8):
            k.box((X(L) + .004, 0, .72 + i * .075), (.014, 1.5, .035), BLACK, .003)
        side_words(k, L, 1.44, W + .001, ("Gray Heron Coaches", "PIER ROAD CHARTER", "Night Heron Lines")[n], ("BarlowCondensed-Medium", "BarlowCondensed-Bold", "BarlowCondensed-Medium")[n], .085, ("#4a5256", "#24282c", "#c9cdd0")[n], 1.05, X(L - .95))
        for q in (.22, .62):                     # hatches, coolers
            k.box((a + (b - a) * q, 0, H + .02), (.70, .72, .07), m, .025)
        k.box((a + (b - a) * .80, 0, H + .06), (1.7, 1.5, .16), m, .06)
        zl = 1.15
    for s in (-1, 1):
        k.box((X(L) + .006, s * (W - .13), zl + .12), (.03, .13, .52), RED, .015), k.box((X(L) + .006, s * (W - .13), zl - .22), (.03, .13, .13), AMBER, .012), k.box((X(L) - .02, s * (W - .22), zr + .02), (.03, .16, .06), RED, .01)
    k.box((X(L) + .03, 0, .50), (.12, 2 * W - .06, .22), m, .04), k.box((X(L) + .094, 0, .52), (.006, .30, .15), PLATE, 0)


# ------------------------------------------------------------------ that come to you
SERVE = [("#2f6a72", "THE TURNING PAGE", "Lobster", "a library on wheels", "#f1e6c8", "#d9a23a"), ("#e6e8e4", "OPEN DOOR CLINIC", "Righteous", "walk in - no papers - no bill", "#2a6a66", "#d9782c"), ("#c9dde0", "THE SUDSY HOUND", "Chango", "baths & haircuts at your door", "#24506a", "#c8605a"),
         ("#eae8e0", "GIVE A PINT", "Anton", "donors' bus - biscuits after", "#a8231d", "#a8231d"), ("#e2ddcc", "WARM WATER", "AbrilFatface", "showers for anyone, Tuesdays and Fridays", "#2f5a7a", "#5f9ab0")]


@kind("service_bus", 5, {}, "trucks", scale=(1, 1), budget=17500, coarse=1700)
def service_bus(k):
    """a high van whose side towards the kerb is open for people: 0 books behind a raised flap, 1 a doctor's, an awning out, 2 dogs are washed in it, 3 one where blood is given, 4 showers: three doors and steps"""
    n = k.n
    c, name, font, line, ink, acc = SERVE[n]
    m, t = coat(c, .03, .3), coat(acc, .03, .3)
    small = n == 2
    L, W, R, z0, H = (6.3, 1.06, .37, .46, 2.75) if small else (9.4, 1.24, .46, .52, 3.12)
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    rr = X(L - (1.45 if small else 2.35))
    if small:
        xc = hooded(k, xf, W * .95, R, m, H=2.08, hood=.85, L=2.1, z0=.46, ax=.88, bumper=BLACK, stack=False, marks=0, low=.22)
        wheels(k, (X(.88), rr), R, W * .96, .23, dual=False)
        x0 = xc - .30
        slab(k, [(x0 - .75, 2.02), (x0 + .1, 2.02), (x0 + .1, H - .08), (x0 - .1, H - .10), (x0 - .55, 2.35)], -W + .1, W - .1, m, .07, steps=2)
    else:
        xc = cabover(k, xf, W * .97, R, m, H=2.60, L=1.85, z0=.52, ax=1.05, bumper=t, marks=5)
        wheels(k, (X(1.05), rr), R, W, .26)
        x0 = xc + .02
    x1, hole = X(L), None
    shell(k, x0, x1, W, z0, H - .24, H, m, (rr,), R, sq=.38)
    for s in (-1, 1):
        k.box(((x0 + x1) / 2, s * (W + .003), z0 + .62), (x1 - x0 - .1, .008, .16), t, 0) if n != 3 and (n != 1 or s < 0) else None
        k.box((x1 + .008, s * (W - .14), 1.35), (.02, .12, .34), RED, .01), k.box((x1 + .008, s * (W - .14), 1.10), (.02, .12, .10), AMBER, .01)
        seam(k, [(x0 + .12, z0 + .1), (x0 + .12, z0 + .55), (x0 + 1.0, z0 + .55), (x0 + 1.0, z0 + .1)], W)
    k.box((x1 + .04, 0, .56), (.12, 2 * W - .04, .18), FRAME, .02), k.box((x1 + .006, 0, 1.75), (.012, 1.1, 1.75), m, .008), k.box((x1 + .014, 0, 2.18), (.008, .8, .46), GLASS, .02), k.box((x1 + .03, .40, 1.60), (.03, .06, .20), CHROME, .008)
    k.box((x1 + .104, .4, .56), (.006, .30, .15), PLATE, 0)
    mid, B = (x0 + x1) / 2, x1 - x0
    # the street side is a large picture
    words(k, name, font, (.46, .42, .36, .62, .46)[n], ink, mid + (.0 if small else .3), -W - .001, 2.05 if not small else 1.90, B - (.5 if small else 1.7), deep=.003)
    words(k, line, "BarlowCondensed-Bold", .15, ink, mid + (.0 if small else .3), -W - .001, 1.58 if not small else 1.52, (B - .8) * (.62 if not small else 1), deep=.002)
    if n in (0, 4):
        art(k, "hills" if n == 0 else "sun", x0 + .85, 1.90, 1.1, lambda a, b: -W - .002, *(("#d9a23a", "#f1e6c8", "#1f4a50") if n == 0 else ("#5f9ab0", "#d9a23a", "#2f5a7a")))
    if n == 3:                                   # a drop
        o = [(.0, .42)] + [(.27 * math.cos(q), -.08 + .27 * math.sin(q)) for q in np.linspace(math.radians(20), math.radians(-200), 17)]
        with k.at(x0 + .75, -W - .001, 1.98, rx=90):
            k.prism(o, 0, .004, t, 0)
        k.box((mid, -W - .003, z0 + .62), (B - .1, .008, .30), t, 0)
        k.box((mid, W + .003, z0 + .62), (B - .1, .008, .30), t, 0)
    if n == 1:
        for w, h in ((.62, .20), (.20, .62)):
            k.box((x0 + .75, -W - .004, 1.92), (w, .006, h), t, 0)
    # the side of the kerb
    y = W
    if n == 0:                                   # a hole with shelves, the flap above it
        a, b, z2, z3 = x0 + 1.75, x1 - .55, 1.18, 2.52
        k.box(((a + b) / 2, y + .002, (z2 + z3) / 2), (b - a, .010, z3 - z2), DARK, 0)
        wd = Mat("wood", "#a98252", .7, wear=.15, dirt=.2)
        for i in range(4):
            k.box(((a + b) / 2, y + .055, z2 + .02 + i * .335), (b - a, .11, .022), wd, .003)
        for x in np.linspace(a, b, 5):
            k.box((x, y + .055, (z2 + z3) / 2), (.025, .11, z3 - z2), wd, .003)
        for i in range(4):
            x = a + .03
            while x < b - .08:
                w, h = k.u(.022, .055), k.u(.19, .29)
                if min(abs(x + w / 2 - q) for q in np.linspace(a, b, 5)) > .045 and k.chance(.94):
                    cc = k.pick(("#8a2f28", "#2f4a63", "#c9a65a", "#e2dac4", "#3a5a40", "#6a4a6a", "#c86a3c", "#d8d2c0", "#24282c"))
                    k.box((x + w / 2, y + .060, z2 + .035 + i * .335 + h / 2), (w * .94, .085, h), Mat("paper", cc, .7, wear=.1, dirt=.1), 0, detail=(int(x * 100) + i) % 3 == 0)
                x += w
        k.beam((((a + b) / 2), y + .02, z3 + .03), ((a + b) / 2, y + 1.10, z3 + .28), b - a, .035, m, (0, 0, 1), .006)
        for x in (a + .1, b - .1):
            k.tube([(x, y + .03, z3 - .35), (x, y + .75, z3 + .17)], .012, CHROME, 6)
        door(k, x0 + .85, y, .85, .74, 2.60, m, leaves=1)
        words_kerb(k, "take one, bring it back", "Lobster", .16, ink, x0 + 2.75, y, .94, 2.0)
    elif n == 1:                                 # an awning on two legs, two chairs, a board
        door(k, x0 + 2.6, y, .85, .74, 2.60, m, leaves=1)
        windows(k, x0 + .5, x0 + 1.7, 1.55, 2.35, W, 2, BLACK, side=(1,), seats=0), windows(k, x0 + 3.8, x1 - .8, 1.55, 2.35, W, 2, BLACK, side=(1,), seats=0)
        a, b = x0 + 1.0, x1 - 1.6
        k.grid(lambda u, v: np.column_stack([a + (b - a) * u, y + .06 + 2.0 * v, 2.78 - .42 * v - .05 * np.sin(math.pi * v) - .02 * np.sin(u * 9) * v]), 12, 6, Mat("canvas", acc, .9, wear=.05, dirt=.3), thick=.005)
        k.tube([(a, y + .08, 2.80), (b, y + .08, 2.80)], .055, ALU, 10), k.tube([(a, y + 2.06, 2.36), (b, y + 2.06, 2.36)], .025, ALU, 8)
        for x in (a + .05, b - .05):
            k.tube([(x, y + 2.06, 2.36), (x, y + 2.06, .15)], .018, ALU, 7), k.box((x, y + 2.06, .16), (.12, .12, .02), ALU, .003)      # they stand on the walk
        words_kerb(k, "OPEN DOOR", font, .26, ink, x0 + 4.75, y, 1.18, 1.6)
        k.box((x0 + 2.6, y + .30, .30), (.85, .55, .05), GALV, .006), k.box((x0 + 2.6, y + .18, .48), (.85, .30, .05), GALV, .006)
    elif n == 2:
        door(k, x0 + 1.15, y, .9, .60, 2.35, m, leaves=1)
        words_kerb(k, "THE SUDSY", font, .30, ink, x1 - 1.25, y, 2.0, 1.9), words_kerb(k, "HOUND", font, .34, acc, x1 - 1.25, y, 1.58, 1.5)
        for s in (-1, 1):                        # bubbles, none over another
            got = []
            for i in range(60):
                r, x, z = k.u(.03, .13), k.u(x0 + .3, x1 - .3), k.u(z0 + .84, 1.36) if i % 3 else k.u(2.24, 2.46)
                if s > 0 and x < x0 + 1.15 + .5 + r or abs(x - rr) < .6 and z < 1.3 or any(math.hypot(x - a, z - b) < r + c + .02 for a, b, c in got) or len(got) > 21:
                    continue
                got.append((x, z, r))
                with k.at(x, s * (W + .002), z, rx=-90 * s):
                    k.prism(circle(r, 16)[:, :2], 0, .002, Mat("paint", ("#e9f1f0", "#8fb8c4", "#f4f6f2")[i % 3], .3, wear=0), 0, detail=r < .06)
        with k.at(x1 + .003, 0, 0):              # a paw on the door behind
            for y, z, r, f in ((-.02, 1.36, .13, .8), (-.17, 1.50, .055, 1.3), (-.075, 1.58, .06, 1.3), (.045, 1.58, .06, 1.3), (.14, 1.50, .055, 1.3)):
                with k.at(.010, y, z, ry=90):
                    k.prism([(a * f, b) for a, b in circle(r, 16)[:, :2]], 0, .003, t, 0)
        k.box((mid + .4, 0, H + .08), (.8, .8, .22), Mat("plastic", "#e6e6e0", .5, wear=.05, dirt=.4), .07)
    elif n == 3:
        door(k, x0 + 1.1, y, .85, .74, 2.60, m, leaves=1), door(k, x1 - .9, y, .85, .74, 2.60, m, leaves=1)
        words_kerb(k, "GIVE A PINT", font, .55, ink, mid + .15, y, 2.0, 3.0), words_kerb(k, "it takes less time than parking", "BarlowCondensed-Bold", .15, ink, mid + .15, y, 1.52, 2.6)
        for x in (x0 + 1.1, x1 - .9):
            k.box((x, y + .30, .30), (.85, .55, .05), GALV, .006), k.box((x, y + .18, .48), (.85, .30, .05), GALV, .006)
            for e in (-.42, .42):
                k.tube([(x + e, y + .55, .15), (x + e, y + .55, 1.15), (x + e, y + .03, 1.42)], .014, CHROME, 6)
    else:
        for i in range(3):
            x = x0 + 1.15 + i * 1.95
            door(k, x, y, .78, .74, 2.62, Mat("paint", acc, .35, wear=.05, dirt=.2), leaves=1, low=1.35)
            words_kerb(k, str(i + 1), font, .22, "#f1e6c8", x - .0, y + .021, 1.42, None)
            for j in range(3):
                k.box((x, y + .16 + .24 * j, .62 - .155 * j), (.80, .26, .04), GALV, .004)
            for e in (-.42, .42):
                k.tube([(x + e, y + .72, .15), (x + e, y + .72, 1.05), (x + e, y + .04, 1.55)], .014, CHROME, 6), k.beam((x + e, y + .05, .64), (x + e, y + .78, .19), .03, .10, GALV, (1, 0, 0), .003)
            k.box((x + .72, y + .06, 1.55), (.34, .10, .34), CHROME, .02) if i < 2 else None
        for x in (x0 + .5, x0 + 2.4, x0 + 4.4):
            k.box((x, 0, H + .07), (.7, 1.4, .14), Mat("plastic", "#e6e6e0", .5, wear=.05, dirt=.4), .04)


def words_kerb(k, t, font, size, col, x, y, z, width):
    """on the side of the kerb (+y)"""
    with k.at(rz=180):
        words(k, t, font, size, col, -x, -y - .001, z, width, deep=.003)


# ------------------------------------------------------------------ small cars for visitors
@kind("scoot_car", 5, {}, "trucks", scale=(1, 1), budget=8000, coarse=850)
def scoot_car(k):
    """two seats, three wheels, no roof, a voice that tells the way: 0 yellow, 1 red, 2 light blue, 3 yellow and scraped, 4 green with a roof of canvas"""
    n = k.n
    c = ("#dfb12a", "#b02a20", "#7fb0c0", "#d9ab2c", "#4a7a4a")[n]
    m = coat(c, .05 if n != 3 else .35, .3, .25)
    L, W = 2.45, .60
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    for s in (-1, 1):
        road_wheel(k, (X(.46), s * (W - .06), .20), .20, .15, "#c9cccc", side=-s, nuts=4, dish=.3)
        k.tube([(X(.46), s * .2, .22), (X(.46), s * (W - .12), .22)], .02, STEEL, 6)
        with k.at(X(.46), s * (W - .06), .20):    # a guard over the wheel
            k.grid(lambda u, v: np.column_stack([-.25 * np.cos(math.pi * (.08 + .84 * u)), s * (-.10 + .20 * v), .25 * np.sin(math.pi * (.08 + .84 * u)) + .02 * np.sin(math.pi * v)]), 10, 4, m, thick=.008)
    road_wheel(k, (X(2.05), 0, .22), .22, .17, "#c9cccc", nuts=4, dish=.2)
    # the tub: rings along the length, low nose, cockpit cut into it, round tail
    st = [(.0, .16, .30, .42), (.10, .30, .24, .52), (.35, .38, .20, .60), (.70, .42, .18, .68), (.95, .54, .18, .74), (1.6, .56, .18, .70), (1.85, .52, .24, .78), (2.15, .42, .34, .80), (2.38, .26, .44, .74), (2.45, .12, .50, .66)]
    A = np.linspace(0, TAU, 21)[:-1]
    ex = lambda q: np.sign(q) * np.abs(q) ** .62  # noqa: E731
    k.loft([np.column_stack([np.full(20, X(x)), w * ex(np.cos(A)), (lo + hi) / 2 + (hi - lo) / 2 * ex(np.sin(A))]) for x, w, lo, hi in st], m, sharp=50)
    k.pillow((X(1.28), 0, .705), (.78, .96, .05), DARK, .02, (4, 4, 1))
    for s in (-1, 1):
        k.pillow((X(1.38), s * .24, .74), (.40, .40, .10), BLACK, .04, (4, 4, 1)), k.pillow((X(1.62), s * .24, .95), (.10, .40, .44), BLACK, .04, (2, 4, 4))
        head(k, X(.17), s * .20, .50, .13, .13, 1), lamp(k, (X(2.40), s * .18, .66), (.09, .07), "#a81c18")
        k.tube([(X(.92), s * .50, .74), (X(1.02), s * .50, 1.02)], .010, CHROME, 6), k.tube([(X(.98), s * .50, .92), (X(.90), s * .66, .96)], .008, BLACK, 5), k.box((X(.89), s * .69, .98), (.03, .11, .08), BLACK, .012)
    p, q = np.array([X(.86), 0, .72]), np.array([X(1.03), 0, 1.06])
    k.beam(p, q, 1.02, .008, Mat("plastic", "#2c383d", .05, wear=.05, dirt=.12), (1, 0, 0), .003), k.tube([(X(1.03), -.51, 1.06), (X(1.03), .51, 1.06)], .011, CHROME, 6)
    k.tube([(X(1.02), -.40, .92), (X(1.08), -.24, .92), (X(1.02), -.08, .92)], .014, BLACK, 7), k.tube([(X(.92), -.24, .74), (X(1.06), -.24, .92)], .016, STEEL, 7), k.box((X(.96), .10, .90), (.03, .16, .10), BLACK, .01)
    for s in (-1, 1):                            # the hoop behind the heads
        k.tube([(X(1.74), s * .42, .74), (X(1.76), s * .42, 1.12), (X(1.76), s * .36, 1.18)], .018, CHROME, 7)
    k.tube([(X(1.76), -.36, 1.18), (X(1.76), .36, 1.18)], .018, CHROME, 7)
    k.tube([(X(2.2), .22, .78), (X(2.26), .22, 1.65)], .005, CHROME, 4), k.grid(lambda u, v: np.column_stack([X(2.26) + .22 * u, .22 + .02 * np.sin(u * 5), 1.63 - .15 * v - .02 * u]), 4, 2, Mat("canvas", "#d9782c", .85), thick=.003)
    k.box((X(2.47), 0, .54), (.01, .20, .10), PLATE, 0), k.pillow((X(.66), .04, .69), (.26, .30, .03), Mat("paper", "#e6e3d6", .7), .01, (2, 2, 1)) if n == 1 else None
    with k.at(X(.55), 0, .675, ry=-5, rz=-90):
        k.letters(str(k.each((12, 7, 31, 4, 22))), "Bungee", .16, .002, Mat("paint", "#24282c", .4), width=.24)
    for s in (0, 180):
        with k.at(rz=s):
            words(k, "PUTTER", "Shrikhand", .13, "#24282c" if n in (0, 3) else "#f1e6c8", X(1.28) * (1 if s == 0 else -1), -.563, .46, .62, deep=.002)
    if n == 4:
        k.grid(lambda u, v: np.column_stack([X(.95) + .95 * u, (v - .5) * 1.12, 1.62 + .07 * np.sin(math.pi * v) + .03 * np.sin(math.pi * u)]), 6, 6, Mat("canvas", "#e2d6b4", .9, wear=.05, dirt=.3), thick=.006)
        for x in (.98, 1.86):
            for s in (-1, 1):
                k.tube([(X(x), s * .50, .74 if x > 1.5 else 1.02), (X(x), s * .54, 1.62)], .011, CHROME, 6)


# ------------------------------------------------------------------ builders' big machines
YELLOW, ORANGE = "#d9a526", "#c9641f"


def ram(k, a, b, r=.045, f=.55):
    """a cylinder and its bright rod"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k.tube([a, a + (b - a) * f], r, FRAME, 9), k.tube([a + (b - a) * f, b], r * .55, CHROME, 8)
    for p in (a, b):
        k.tube([p - [0, r * 1.3, 0], p + [0, r * 1.3, 0]], r * .9, STEEL, 8)


@kind("backhoe", 3, {}, "trucks", scale=(1, 1), budget=16000, coarse=1500)
def backhoe(k):
    """a loader's shovel in front, a digging arm folded behind: 0 yellow, 1 an orange one of the city, 2 old, yellow, the shovel full of gravel"""
    n = k.n
    m = coat((YELLOW, ORANGE, "#c99a2c")[n], (.12, .10, .40)[n], (.45, .35, .7)[n], .4)
    R1, R2, W = .44, .72, 1.02
    L = 6.6
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    f, r = X(1.75), X(3.95)
    for s in (-1, 1):
        for x, R, w in ((f, R1, .30), (r, R2, .42)):
            road_wheel(k, (x, s * (W - w / 2 + .06), R), R, w, "#e0ddd0", side=-s, nuts=8, dish=.45)
            for i in range(int(18 * R / .72)):       # lugs
                a = i * TAU / int(18 * R / .72)
                with k.at(x, s * (W - w / 2 + .06), R, ry=math.degrees(a)):
                    with k.at(0, 0, R, rz=32 * (1 if i % 2 else -1)):
                        k.box((0, (w * .22) * (1 if i % 2 else -1), .008), (.05, w * .56, .035), TYRE, .004, detail=True)
        k.tube([(f, 0, R1), (f, s * (W - .3), R1)], .07, FRAME, 8)
    slab(k, [(X(1.05), .62), (X(4.5), .55), (X(4.7), .75), (X(4.7), 1.05), (X(2.9), 1.05), (X(2.75), 1.62), (X(1.35), 1.52), (X(1.10), 1.36)], -.36, .36, m, .03)
    k.box((X(1.09), 0, 1.0), (.05, .62, .56), BLACK, .02)
    for i in range(5):
        k.box((X(1.06), 0, .80 + i * .10), (.02, .56, .03), FRAME, .003)
    for s in (-1, 1):
        for i in range(4):
            k.box((X(1.9), s * .362, 1.05 + i * .09), (.9, .008, .035), DARK, 0)
        k.beam((r - .62, s * .80, 1.44), (r + .62, s * .80, 1.44), .44, .035, m, (0, 0, 1), .01), k.beam((r - .62, s * .80, 1.44), (r - .92, s * .80, 1.16), .44, .035, m, (0, 0, 1), .01)
        for z, xx in ((.48, X(3.0)), (.78, X(3.0))):
            k.box((xx, s * .72, z), (.30, .34, .03), GALV, .003)
    # cabin: posts, roof, panes, a seat and a wheel
    q0, q1, zt = X(2.85), X(4.42), 2.68
    for s in (-1, 1):
        for x, xx in ((q0, q0 + .12), (q1, q1 - .04), ((q0 + q1) / 2 + .12, (q0 + q1) / 2 + .12)):
            k.beam((x, s * .72, 1.05), (xx, s * .70, zt), .07, .07, BLACK, (0, 1, 0), .008)
        k.box(((q0 + q1) / 2, s * .73, 1.93), (q1 - q0 - .12, .006, 1.50), Mat("plastic", "#31424a", .05, wear=0, dirt=.35), 0)
        k.box((q0 + .14, s * .62, zt + .02), (.16, .14, .10), WHITE, .02), k.box((q1 - .02, s * .62, zt + .02), (.10, .14, .10), WHITE, .02)
        k.tube([(q0 + .1, s * .72, 1.9), (q0 - .15, s * 1.0, 1.95)], .012, BLACK, 6), k.box((q0 - .16, s * 1.02, 2.0), (.04, .18, .26), BLACK, .02)
    k.box(((q0 + q1) / 2, 0, 1.12), (q1 - q0, 1.42, .16), m, .02), k.box(((q0 + q1) / 2 + .04, 0, zt + .06), (q1 - q0 + .30, 1.58, .11), m, .045)
    k.box((q0 + .06, 0, 1.93), (.008, 1.36, 1.50), Mat("plastic", "#31424a", .05, wear=0, dirt=.35), 0), k.box((q1 - .02, 0, 2.0), (.008, 1.36, 1.36), Mat("plastic", "#31424a", .05, wear=0, dirt=.35), 0)
    beacon(k, q1 - .35, .4, zt + .12), k.tube([(X(2.35), .24, 1.55), (X(2.35), .24, 2.35), (X(2.42), .24, 2.42)], .035, FRAME, 9)
    # the shovel in front, down on the ground
    b = Mat("paint", lin((YELLOW, ORANGE, "#b98a2c")[n]) * .85, .5, .2, wear=.7, dirt=.7)
    U = [(X(.95), .10), (X(.02), .03), (X(.02), .055), (X(.88), .16), (X(.98), .32), (X(.90), .78), (X(.72), .95), (X(.74), .98), (X(.96), .82), (X(1.06), .34), (X(1.02), .16)]
    slab(k, U, -1.12, 1.12, b, .004)
    for s in (-1, 1):
        slab(k, [(X(.05), .05), (X(.92), .14), (X(1.0), .32), (X(.92), .80), (X(.74), .95), (X(.50), .62)], *sorted((s * 1.10, s * 1.13)), b, .004)
        k.beam((X(.98), s * .60, .45), (X(1.72), s * .60, 1.02), .10, .16, m, (0, 1, 0), .012), k.beam((X(1.70), s * .60, 1.00), (X(2.92), s * .60, 1.46), .10, .18, m, (0, 1, 0), .012)
        ram(k, (X(2.65), s * .60, .82), (X(1.75), s * .60, .98), .045), ram(k, (X(2.05), s * .60, 1.42), (X(1.02), s * .60, .78), .035)
    for i in range(8):
        k.beam((X(.10), -1.0 + i * 2.0 / 7, .045), (X(-.10), -1.0 + i * 2.0 / 7, .03), .06, .025, STEEL, (0, 0, 1), .004)
    if n == 2:
        g = Mat("concrete", "#9a948a", .95, wear=0, dirt=.4)
        k.grid(lambda u, v: np.column_stack([X(.10) + .82 * u, (v - .5) * 2.16, .08 + (.62 * np.sin(math.pi * np.clip(u * .75 + .1, 0, 1)) * (1 - np.abs(2 * v - 1) ** 5))]), 10, 16, g)
        for i in range(60):
            u, v = k.u(.15, .9), k.u(.08, .92)
            k.lathe([(0, -.03), (.035, -.01), (.03, .02), (0, .03)], Mat("concrete", ("#a8a298", "#7f7a70", "#b5afa2")[i % 3], .95), 5, c=(X(.10) + .82 * u, (v - .5) * 2.16, .10 + .62 * math.sin(math.pi * (u * .75 + .1)) * (1 - abs(2 * v - 1) ** 5)), sharp=70, detail=i > 25)
    # the arm behind, folded up, two feet
    ox = X(4.95)
    k.box((X(4.78), 0, .85), (.16, 1.7, .5), m, .02), k.box((ox - .02, 0, .85), (.28, .34, .62), m, .03)
    e1, e2, e3 = np.array([ox + .10, 0, 1.0]), np.array([ox + .30, 0, 2.95]), np.array([ox + 1.05, 0, 1.45])
    mid = (e1 + e2) / 2 + [.20, 0, .1]
    k.beam(e1, mid, .22, .30, m, (0, 1, 0), .015), k.beam(mid, e2, .20, .24, m, (0, 1, 0), .015)
    k.beam(e2 + [-.08, 0, .22], e3, .17, .22, m, (0, 1, 0), .015)
    ram(k, e1 + [.18, 0, .25], mid + [.18, 0, .25], .055), ram(k, mid + [.05, 0, .45], e2 + [.02, 0, .32], .05), ram(k, e2 + [.35, 0, -.25], e3 + [.12, 0, .22], .04)
    d = [(0, 0), (.34, .10), (.46, -.22), (.32, -.58), (.0, -.66), (-.26, -.50), (-.30, -.44), (-.02, -.56), (.24, -.48), (.36, -.22), (.26, .02), (.0, -.06)]
    slab(k, [(e3[0] + u, e3[2] + v) for u, v in d], -.30, .30, b, .006)
    for s in (-1, 1):
        slab(k, [(e3[0] + u, e3[2] + v) for u, v in [(0, 0), (.34, .10), (.46, -.22), (.32, -.58), (.0, -.66), (-.26, -.50), (-.10, -.2)]], *sorted((s * .28, s * .31)), b, .004)
        k.beam((X(4.82), s * .78, .95), (X(5.10), s * 1.02, .10), .12, .12, m, (1, 0, 0), .012), k.box((X(5.12), s * 1.04, .06), (.36, .28, .05), STEEL, .008)
        ram(k, (X(4.90), s * .70, 1.05), (X(5.08), s * .98, .25), .035)
    for i in range(4):
        k.beam((e3[0] - .24, -.24 + i * .16, e3[2] - .50), (e3[0] - .42, -.24 + i * .16, e3[2] - .36), .06, .03, STEEL, (0, 0, 1), .004)
    for y in (-.05, .05):                        # hoses
        k.tube([e1 + [.16, y, .3], mid + [.24, y, 0], e2 + [.12, y, -.2], e2 + [.4, y, -.3]], .012, BLACK, 5, detail=True)
    side_words(k, L, 1.38, .362, ("GRUB & HAUL", "CITY STREETS 31", "M. OXALIS")[n], "BarlowCondensed-Bold", .13, "#24282c", .85, X(2.05))
    if n == 1:
        for s in (-1, 1):
            k.box((X(3.6), s * .735, 1.12), (1.2, .006, .10), Mat("plastic", "#e6e6e0", .3), 0)


@kind("mobile_crane", 3, {}, "trucks", scale=(1, 1), budget=18500, coarse=1800)
def mobile_crane(k):
    """a crane on its own wheels, the arm laid down over the cab: 0 yellow, four axles, 1 white and red, three axles, 2 a small blue one with its feet out on timber"""
    n = k.n
    c, c2 = ((YELLOW, "#24282c"), ("#e4e2da", "#a8231d"), ("#2f5a86", "#d9d6ca"))[n]
    m, t = coat(c, .10, .4), coat(c2, .10, .4)
    L, W, R = (10.6, 9.4, 7.8)[n], 1.24, .58
    ax = ((1.5, 3.1, 6.6, 8.2), (1.45, 5.2, 6.8), (1.35, 5.0))[n]
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    wheels(k, tuple(X(x) for x in ax), R, W, .32, "#c9a03a" if n == 2 else "#d5d4cd", front=len(ax), dual=False)
    # the carrier: a low deck, guards, a flat wide cab in front
    k.box((X(L / 2 + .3), 0, 1.0), (L - .9, 1.0, .5), FRAME, .02)
    groups = {0: ((1.5, 3.1), (6.6, 8.2)), 1: ((1.45,), (5.2, 6.8)), 2: ((1.35,), (5.0,))}[n]
    k.box((X((L + 2.2) / 2), 0, 1.36), (L - 2.2, 2 * W, .10), m, .015)
    for s in (-1, 1):
        for g in groups:
            a, b = X(g[0]) - R * 1.35, X(g[-1]) + R * 1.35
            slab(k, [(a, 1.05), (a + .16, 1.36), (b - .16, 1.36), (b, 1.05), (b - .04, 1.03), (b - .20, 1.30), (a + .20, 1.30), (a + .04, 1.03)], *sorted((s * (W - .36), s * W)), m, .006)
        k.box((X((ax[len(groups[0]) - 1] + ax[len(groups[0])]) / 2), s * (W - .16), .92), (ax[len(groups[0])] - ax[len(groups[0]) - 1] - 2 * R - .45, .30, .62), m if n != 1 else t, .04)
        for i in range(3):
            k.box((X((ax[len(groups[0]) - 1] + ax[len(groups[0])]) / 2 - .3 + .3 * i), s * (W + .001), .92), (.20, .012, .40), STEEL if i % 2 else m, .004, detail=True)
    cab(k, [(X(.02), .55), (X(.70), .55), (X(.85), 1.05), (X(1.2), 1.30), (X(2.15), 1.30), (X(2.15), 1.62), (X(1.95), 2.42), (X(.42), 2.42), (X(.06), 1.55), (X(0), 1.35)], W, m if n != 1 else m, .06)
    glass_front(k, X(.075), W * .92, 1.58, 2.34, .30, split=False)
    for s in (-1, 1):
        slab(k, [(X(.32), 1.58), (X(1.35), 1.58), (X(1.35), 2.30), (X(.60), 2.30)], *sorted((s * (W + .001), s * (W + .006))), GLASS), slab(k, [(X(1.45), 1.58), (X(2.02), 1.58), (X(1.90), 2.30), (X(1.45), 2.30)], *sorted((s * (W + .001), s * (W + .006))), GLASS)
        head(k, X(-.004), s * .92, .92, .40, .18, 2), k.box((X(0), s * 1.18, .92), (.05, .08, .16), AMBER, .012)
        k.box((X(1.02), s * (W + .014), 1.45), (.16, .022, .035), BLACK, .006)
    seam(k, [(X(.28), 1.25), (X(.28), 1.52), (X(.56), 2.35), (X(1.40), 2.35), (X(1.40), 1.36), (X(1.22), 1.34)], W), mirrors(k, X(.36), W, 1.62)
    k.box((X(-.03), 0, .60), (.14, 2 * W, .26), t, .03), k.box((X(-.104), .3, .60), (.006, .30, .15), PLATE, 0)
    for i in range(8):                           # slanted stripes on the bumper
        k.beam((X(-.102), -1.1 + i * .30, .49), (X(-.102), -1.0 + i * .30, .71), .10, .004, Mat("plastic", "#e6e6e0", .3), (1, 0, 0), 0) if abs(-1.05 + i * .3 - .3) > .22 else None
    # the upper works: a turntable, counterweight, winch, the driver's own cabin beside the arm
    tx = X((ax[-2] + ax[-1]) / 2 - .5 if n != 2 else 4.3)
    k.lathe([(0, 1.40), (.72, 1.40), (.72, 1.56), (0, 1.56)], FRAME, 28, c=(tx, 0, 0))
    k.box((tx + .4, .0, 1.72), (2.2, 1.5, .34), m, .03)
    cw = X(L - .55) if n != 2 else X(L - .9)
    k.box((cw, 0, 1.92), (.70, 2.3, .82), t, .05), k.box((cw + .352, 0, 1.92), (.004, 1.9, .16), Mat("plastic", "#a81c18", .3), 0)
    with k.at(tx + 1.15, 0, 2.12, rx=90):
        k.lathe([(0, -.42), (.30, -.42), (.30, -.38), (.20, -.38), (.20, .38), (.30, .38), (.30, .42), (0, .42)], STEEL, 20)
        for i in range(12):
            k.tube([((.21) * math.cos(a), .21 * math.sin(a), -.35 + i * .062) for a in np.linspace(0, TAU, 15)[:-1]], .014, STEEL, 4, closed=True, detail=True)
    cy = -.86
    slab(k, [(tx - 1.05, 1.62), (tx + .30, 1.62), (tx + .38, 2.62), (tx - .55, 2.62), (tx - 1.05, 2.05)], cy - .36, cy + .36, m, .04, steps=2)
    slab(k, [(tx - .88, 2.0), (tx + .12, 2.0), (tx + .16, 2.52), (tx - .48, 2.52)], cy - .368, cy - .361, GLASS)
    p, q = np.array([tx - 1.03, cy, 2.09]), np.array([tx - .58, cy, 2.59])
    k.beam(p, q, .60, .012, GLASS, (1, 0, 0), .003)
    # the arm in its parts, a little up towards the nose
    p0, p1 = np.array([tx + .95, .12, 2.42]), np.array([X(-.55 if n != 2 else -.25), .12, 2.86])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    LL = np.linalg.norm(p1 - p0)
    for i, (a, b, s) in enumerate(((0, .86, 1.0), (.84, .90, .88), (.88, .94, .77), (.92, 1.0, .66))):
        up = np.array([-d[2], 0, d[0]]) * (-1 if d[0] < 0 else 1)
        k.beam(p0 + d * LL * a, p0 + d * LL * b, .52 * s, .62 * s, m if i % 2 == 0 else t, up=(0, 0, 1), bev=.03)
        k.beam(p0 + d * LL * (b - .012), p0 + d * LL * b, .56 * s, .66 * s, FRAME, up=(0, 0, 1), bev=.01)
    ram(k, (tx - .55, .12, 1.85), p0 + d * LL * .42 + [0, 0, -.30], .10, .6)
    hx = p1 + d * .12
    with k.at(*(hx + [0, 0, .02]), rx=90):
        k.lathe([(0, -.16), (.20, -.16), (.17, -.12), (.17, .12), (.20, .16), (0, .16)], STEEL, 18)
    for y in (-.05, .05):
        k.tube([p0 + [.1, y, .42], p1 + [0, y, .26], hx + [-.18, y, .02], hx + [-.18, y, -1.0]], .008, STEEL, 4)
    h0 = hx + [-.18, 0, -1.15]
    k.box(h0, (.16, .22, .34), Mat("paint", YELLOW, .4, wear=.3), .03), k.tube([h0 + [0, 0, -.16], h0 + [0, 0, -.28], h0 + [.09, 0, -.36], h0 + [.08, 0, -.47], h0 + [-.02, 0, -.51], h0 + [-.10, 0, -.44]], .028, STEEL, 8)
    k.tube([h0 + [0, 0, -.45], (X(-.04), .12, .72)], .006, STEEL, 4)           # the hook is tied to the bumper
    # feet
    for x in ((X(ax[len(groups[0]) - 1] + 1.05), X(L - .5)) if n != 2 else (X(2.55), X(6.5))):
        for s in (-1, 1):
            out = 2.15 if n == 2 else W - .05
            k.box((x, s * (W - .30), .98), (.26, .6, .22), t, .02)
            if n == 2:
                k.box((x, s * (W + out) / 2, .98), (.18, out - W + .3, .15), STEEL, .01)
            zf = .16 if n == 2 else .62
            k.tube([(x, s * out, 1.12), (x, s * out, zf)], .06 if n == 2 else .075, CHROME if n == 2 else FRAME, 10), k.lathe([(0, zf - .05), (.20, zf - .05), (.20, zf - .02), (.08, zf + .04), (0, zf + .04)], STEEL, 16, c=(x, s * out, 0))
            if n == 2:
                for i in range(3):
                    k.box((x - .26 + i * .26, s * out, .055), (.24, .75, .11), Mat("wood_grey", ("#8a7452", "#7a6a50", "#927c5a")[i], .9, wear=.4, dirt=.5), .006)
    for s in (-1, 1):
        k.box((X(L) + .004, s * 1.05, 1.18), (.03, .20, .12), RED, .01), k.box((X(L) + .004, s * .82, 1.18), (.03, .12, .12), AMBER, .01)
    k.box((X(L - .06), 0, 1.0), (.12, 2 * W - .1, .30), t, .02), beacon(k, X(1.2), .7, 2.42), beacon(k, cw, .9, 2.33)
    nm = ("TALL ORDER CRANES", "HOIST & SONS", "UPLIFT RIGGING")[n]
    e = LL * .42
    with k.at(*(p0 + d * e), ry=-math.degrees(math.atan2(d[2], -d[0])) * -1):
        for s in (0, 180):
            with k.at(rz=s):
                words(k, nm, ("Oswald", "AlfaSlabOne", "Righteous")[n], .27, "#24282c" if n < 2 else "#f1e6c8", 0, -.262, 0, 3.3 if n != 2 else 2.4, deep=.002)
    words_back(k, ("60 T", "40 T", "20 T")[n], cw + .350, 2.16, .16, "#f1e6c8" if n != 2 else "#24282c", .5)


@kind("pump_truck", 3, {}, "trucks", scale=(1, 1), budget=18500, coarse=1800)
def pump_truck(k):
    """pumps concrete over houses: a pipe on an arm that folds up along the back: 0 white and green, 1 red, its hopper open and dirty, 2 yellow and grey"""
    n = k.n
    c, c2 = (("#e4e3dc", "#3a7a4a"), ("#a82a20", "#e0ddd2"), ("#d9a526", "#5a6064"))[n]
    m, t = coat(c, .06, .4), coat(c2, .10, .5)
    L, W, R, z = 9.6, 1.18, .50, 1.05
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    running(k, X(.4), X(L - .7), X(1.0), (X(6.2), X(7.5)), R, W, z, "#d5d4cd")
    cabover(k, xf, W, R, m, H=2.75, L=1.95, z0=.62, ax=1.05, bumper=t)
    k.box((X(5.5), 0, 1.12), (6.8, 2.1, .12), t, .015)
    # tower, four arms one over the other
    tx = X(2.75)
    k.lathe(fillet([(0, 1.18), (.55, 1.18), (.55, 1.40), (.30, 1.52), (.30, 2.55), (0, 2.55)], .02), t, 22, c=(tx, 0, 0))
    a = [np.array([tx, 0, 2.75]), np.array([X(9.3), 0, 3.35]), np.array([X(3.4), 0, 3.72]), np.array([X(8.4), 0, 3.02]), np.array([X(4.3), 0, 2.45])]
    offs = (0, .34, -.30, .0)
    for i in range(4):
        p, q = a[i] + [0, offs[i], 0], a[i + 1] + [0, offs[i], 0]
        ww, hh = ((.32, .42), (.26, .34), (.22, .28), (.18, .22))[i]
        k.beam(p, q, ww, hh, m if n else t, up=(0, 0, 1), bev=.02)
        d = (q - p) / np.linalg.norm(q - p)
        sd = ww / 2 + .085
        for s in (1,) if i % 2 else (-1,):       # the pipe, clamped along it
            k.tube([p + [0, s * sd, .05], q + [0, s * sd, .05]], .067, Mat("steel", "#8a8f90", .5, .4, wear=.3, dirt=.5), 10)
            for f in np.linspace(.06, .94, 5):
                c0 = p + (q - p) * f + [0, s * sd, .05]
                k.beam(c0 - d * .05, c0 + d * .05, .17, .17, FRAME, up=(0, 0, 1), bev=.01)
        k.tube([q - [0, ww / 2 + .10, 0], q + [0, ww / 2 + .10, 0]], .16 - .02 * i, FRAME, 16)
        ram(k, p + d * .5 + [0, 0, -hh * .8], p + d * 2.1 + [0, 0, -hh * .75], .075 - .012 * i)
    e = a[4] + [-.1, 0, 0]                       # the hose at its end hangs down and is tied up
    k.tube([e, e + [-.30, 0, -.05], e + [-.42, 0, -.45], e + [-.10, .10, -.85], e + [1.2, .2, -.95], e + [2.4, .2, -.90]], .075, RUB, 9)
    k.box((X(5.1), 0, 3.0), (.10, .9, .10), FRAME, .01), k.box((X(5.1), .40, 2.1), (.10, .10, 1.9), FRAME, .01), k.box((X(5.1), -.40, 2.1), (.10, .10, 1.9), FRAME, .01)
    # water tank, tool chests, the pump's two cylinders, the hopper behind
    for s in (-1, 1):
        k.box((X(4.55), s * .88, 1.48), (1.5, .42, .60), m, .05), k.box((X(6.6), s * .92, 1.40), (1.7, .34, .42), t, .03)
        for e2 in (-.36, .36):
            seam(k, [(X(4.55) + e2 - .32, 1.24), (X(4.55) + e2 - .32, 1.72), (X(4.55) + e2 + .32, 1.72), (X(4.55) + e2 + .32, 1.24)], 1.09)
            k.box((X(4.55) + e2, s * 1.098, 1.48), (.10, .02, .05), CHROME, .004)
        k.tube([(X(5.5), s * .22, 1.36), (X(8.7), s * .22, 1.18)], .13, STEEL, 12)
        for x in (X(3.35), X(8.25)):             # feet, folded in
            k.box((x, s * (W - .16), 1.05), (.30, .32, .42), t, .02), k.tube([(x, s * (W - .02), 1.62), (x, s * (W - .02), .62)], .075, FRAME, 10), k.lathe([(0, .56), (.20, .56), (.20, .60), (.07, .66), (0, .66)], STEEL, 14, c=(x, s * (W - .02), 0))
        k.beam((X(3.45), s * (W - .06), 1.18), (X(4.9), s * (W - .06), 1.06), .14, .22, t, (0, 0, 1), .015)
        k.box((X(L - .22), s * .52, .64), (.06, 1.02, .10), FRAME, .008), lamp(k, (X(L - .19) + .004, s * .82, .64), (.22, .085), "#a81c18")
    hp = Mat("paint", lin(c2) * .9, .6, .1, wear=.4, dirt=.8)
    cz = Mat("concrete", "#a09b90", .95, wear=0, dirt=.3)
    x0, x1 = X(8.55), X(L)
    for s in (-1, 1):
        slab(k, [(x0 + .15, .72), (x1 - .25, .72), (x1, 1.42), (x0, 1.42)], *sorted((s * .78, s * .82)), hp, .004)
    k.beam((x0 + .15, 0, .72), (x0, 0, 1.42), 1.6, .04, hp, (1, 0, 0), .004), k.beam((x1 - .25, 0, .72), (x1, 0, 1.42), 1.6, .04, hp, (1, 0, 0), .004), k.box(((x0 + x1) / 2 - .05, 0, .74), (.75, 1.6, .04), hp, .004)
    k.grid(lambda u, v: np.column_stack([x0 + .05 + (x1 - x0 - .1) * u, (v - .5) * 1.54, 1.14 + .06 * np.sin(5 * u + 7 * v) - .10 * np.sin(math.pi * u)]), 8, 10, cz)
    for i in range(9):
        k.box(((x0 + x1) / 2, -.72 + i * .18, 1.40), (x1 - x0 - .04, .014, .03), STEEL, 0)
    for i in range(14):                          # splashes
        s, x = (-1, 1)[i % 2], k.u(x0 + .1, x1 - .15)
        k.lathe([(0, 0), (.05 * k.u(.5, 1.4), 0), (0, .02)], cz, 7, c=(x, s * .82, k.u(.85, 1.35)), sharp=80, detail=True)
    k.tube([(x0 + .02, .55, 1.0), (X(7.9), .55, 1.35), (X(3.3), .55, 1.35), (tx + .1, .42, 1.6), (tx + .0, .42, 2.55), (tx, .30, 2.8)], .067, Mat("steel", "#8a8f90", .5, .4, wear=.3, dirt=.5), 10)
    beacon(k, X(.9), .6, 2.75), beacon(k, X(.9), -.6, 2.75)
    p, q = a[0] + [0, 0, 0], a[1]
    d = (q - p) / np.linalg.norm(q - p)
    with k.at(*(p + (q - p) * .55), ry=-math.degrees(math.atan2(d[2], d[0]))):
        with k.at(rz=180):                       # the pipe runs along the other side
            words(k, ("POUR DECISIONS", "THE LONG ARM", "SLUMP & CO.")[n], ("Righteous", "Anton", "Oswald")[n], .24, "#f1e6c8" if n < 2 else "#24282c", 0, -.163, 0, 2.6, deep=.002)
    words(k, ("POUR DECISIONS", "THE LONG ARM", "SLUMP & CO.")[n], ("Righteous", "Anton", "Oswald")[n], .19, ("#f1e6c8", "#a82a20", "#f1e6c8")[n], X(6.6), -1.091, 1.40, 1.45, deep=.002)
    side_words(k, L, 1.44, W, ("POUR DECISIONS", "THE LONG ARM", "SLUMP & CO.")[n], "BarlowCondensed-Bold", .11, ("#3a7a4a", "#f1e6c8", "#24282c")[n], .9, X(.72))


@kind("asphalt_paver", 2, {}, "trucks", scale=(1, 1), budget=16000, coarse=1500)
def asphalt_paver(k):
    """lays a road: a wide hopper in front, a stand under a roof, the plank that smooths it behind: 0 orange, 1 yellow, tar all over it"""
    n = k.n
    m = coat((ORANGE, YELLOW)[n], (.12, .35)[n], (.5, .8)[n], .42)
    L, W = 6.0, 1.22
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    tar = Mat("rubber", "#1d1c1b", .8, wear=.1, dirt=.3)
    for s in (-1, 1):                            # tracks
        P = np.array(fillet([(X(1.5), .02), (X(4.5), .02), (X(4.75), .36), (X(4.45), .68), (X(1.55), .68), (X(1.25), .36)], .22, 5, closed=True))
        slab(k, P, *sorted((s * (W - .36), s * (W - .02))), TYRE, .01), slab(k, [(X(3.0) + (x - X(3.0)) * .90, .35 + (z - .35) * .74) for x, z in P], *sorted((s * (W - .30), s * (W - .005))), FRAME, .01)
        for i in range(15):
            k.box((X(1.62) + i * .2, s * (W - .19), .012), (.09, .35, .024), TYRE, 0, detail=True), k.box((X(1.62) + i * .2, s * (W - .19), .69), (.09, .35, .024), TYRE, 0, detail=True)
        for x in (1.62, 2.2, 2.8, 3.4, 4.0, 4.40):
            with k.at(X(x), s * (W - .005), .33, rx=90):
                k.lathe([(0, -.02), (.17 if x in (1.62, 4.40) else .11, -.02), (.17 if x in (1.62, 4.40) else .11, .02), (0, .03)], STEEL, 14)
    k.box((X(3.2), 0, .98), (3.4, 2.3, .62), m, .05), k.box((X(2.75), 0, 1.45), (1.3, 1.9, .50), m, .06)
    for i in range(6):
        k.box((X(2.75), -.955, 1.30 + i * .06), (1.0, .012, .025), DARK, 0), k.box((X(2.75), .955, 1.30 + i * .06), (1.0, .012, .025), DARK, 0)
    # the hopper, its wings half up, black stuff in it
    for s in (-1, 1):
        slab(k, [(X(.15), .42), (X(1.55), .42), (X(1.55), 1.30), (X(.15), 1.02)], *sorted((s * 1.48, s * 1.52)), m, .008)
        k.beam((X(.85), s * .55, .40), (X(.85), s * 1.50, .62), 1.4, .04, m, (0, 0, 1), .004)
        k.tube([(X(.02), s * .55, .34), (X(.02), s * .95, .34)], .10, STEEL, 12)
    k.box((X(1.58), 0, .90), (.05, 3.0, .80), m, .006), k.box((X(.1), 0, .34), (.10, 1.9, .16), FRAME, .01)
    def f(u, v):
        return np.column_stack([X(.16) + 1.38 * u, (v - .5) * 2.9, .50 + .46 * np.sin(math.pi * np.clip(u * .7 + .28, 0, 1)) * (1 - .55 * np.abs(2 * v - 1) ** 2) + .03 * np.sin(17 * u + 23 * v) + .02 * np.sin(41 * v - 9 * u)])
    k.grid(f, 14, 22, tar, sharp=70)
    for i in range(50):
        u, v = k.u(.05, .95), k.u(.06, .94)
        k.lathe([(0, -.02), (.028, -.01), (.024, .015), (0, .022)], tar, 5, c=tuple(f(np.array([u]), np.array([v]))[0]), sharp=70, detail=i > 20)
    # stand: two seats, a desk, a roof on four posts
    k.box((X(4.05), 0, 1.32), (1.2, 2.3, .06), GALV, .004)
    for s in (-1, 1):
        k.box((X(4.2), s * .78, 1.62), (.42, .46, .10), BLACK, .03), k.box((X(4.40), s * .78, 1.92), (.10, .46, .52), BLACK, .03), k.tube([(X(4.2), s * .78, 1.34), (X(4.2), s * .78, 1.60)], .05, FRAME, 8)
        for x in (X(3.35), X(4.65)):
            k.tube([(x, s * 1.05, 1.0), (x, s * 1.05, 3.02)], .032, m, 8)
        k.tube([(X(3.35), s * 1.10, 1.95), (X(4.65), s * 1.10, 1.95)], .018, STEEL, 7)
    k.box((X(3.55), 0, 1.92), (.30, 1.5, .12), m, .03), k.tube([(X(3.62) + .0, -.55 + .17 * math.cos(q), 2.10 + .15 * math.sin(q)) for q in np.linspace(0, TAU, 17)[:-1]], .013, BLACK, 6, closed=True), k.box((X(3.55), .35, 2.02), (.10, .40, .16), BLACK, .02)
    k.box((X(4.0), 0, 3.05), (1.75, 2.45, .09), m, .04), beacon(k, X(3.5), .8, 3.10), k.tube([(X(2.4), .55, 1.70), (X(2.4), .55, 2.45), (X(2.48), .55, 2.55)], .05, FRAME, 10)
    # arms and the plank
    for s in (-1, 1):
        k.beam((X(2.2), s * 1.32, .78), (X(5.35), s * 1.32, .52), .08, .16, m, (0, 1, 0), .012), ram(k, (X(4.5), s * 1.05, 1.30), (X(5.2), s * 1.25, .60), .045)
        k.box((X(5.55), s * 1.62, .32), (.62, .05, .50), m, .006), k.tube([(X(5.4), s * 1.45, .55), (X(5.4), s * 1.45, 1.15)], .02, STEEL, 7), k.box((X(5.4), s * 1.45, 1.20), (.18, .26, .18), BLACK, .03)
        k.box((X(5.9), s * .78, .40), (.32, 1.5, .03), GALV, .004)
    k.box((X(5.50), 0, .28), (.55, 3.2, .34), Mat("paint", lin((ORANGE, YELLOW)[n]) * .7, .6, .1, wear=.4, dirt=.9), .02), k.box((X(5.5), 0, .07), (.62, 3.24, .10), STEEL, .01)
    with k.at(X(5.0), 0, .32, rx=90):            # the screw that spreads it
        k.tube([(0, 0, -1.5), (0, 0, 1.5)], .04, STEEL, 8), k.tube([(.15 * math.cos(q * 2.6), .15 * math.sin(q * 2.6), -1.5 + q * .125) for q in np.arange(0, 24, .30)], .022, tar, 4, simplify=False)
    side_words(k, L, 1.04, 1.152, ("FLAT WORLD PAVING", "HOT MIX & DAUGHTERS")[n], ("Oswald", "AlfaSlabOne")[n], .16, "#24282c", 1.7, X(2.75))
    if n == 1:
        for i in range(40):
            s = (-1, 1)[i % 2]
            k.box((X(k.u(1.7, 4.8)), s * 1.152, k.u(.75, 1.25)), (k.u(.02, .10), .004, k.u(.02, .08)), tar, 0, detail=i > 14)
