"""What stands at one address and not at the next: cinemas with their marquees and tall signs, canopies of hotels, luggage trolleys, notice boards of churches, pay phones, stands to repair bicycles, flags of cloth at car washes.
pipeline/items_poi.py puts them where the city's data has such a place. Every name is invented."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import screw
from recipes_goods import BLACK, BRASS, CHROME, OAK, words

IRON = Mat("paint", "#1d1e1f", .45, .3, wear=.4, dirt=.4)
HOUSES = ("ORIOLE", "MARIGOLD", "PALOMINE", "LUNARIA", "PELICAN", "ASTERLING")      # look i of marquee and theatre_blade belong together
FACE = ("Limelight", "Shrikhand", "Righteous", "Monoton", "Lobster", "BebasNeue")
PAINT = ("#7a1c1f", "#c98a1f", "#1f4a5c", "#2b2350", "#1f5a48", "#a8281e")
TUBE = ("#ff5a3c", "#ffc44a", "#5ad0ff", "#d07aff", "#6affb0", "#ff4a6a")
FILMS = (("THE LAST FERRY", "7:15   9:40"), ("FOG SEASON", "A DOG NAMED TUESDAY"), ("MIDNIGHT ORGAN RECITAL", "FRI  SAT  11:30"), ("THE BORROWED COAT", "HELD OVER  4TH WEEK"), ("NINE HILLS", "THE QUIET MACHINE"), ("SILENT FILM NIGHT", "WITH LIVE PIANO"),
         ("OPEN MIC MONDAYS", "TWO DRINKS ONE JOKE"), ("CLOSED FOR REPAIRS", "THANKS FOR 58 YEARS"), ("SALT  A MUSICAL", "TUE TO SUN  8 PM"), ("THE LOW TIDES", "SOLD OUT  SEE YOU IN MAY"))


def bulbs(k, P, r=.021, seg=7):
    """lamps along a line; the coarse form has a strip of light instead"""
    w = Mat("ceramic", "#ffe6b0", .3, wear=0, dirt=0, glow=True)
    if k.lod:
        return k.tube(P, r * .7, w, 3)
    for p in P:
        with k.at(*p):
            k.lathe([(0, -r), (r * .75, -r * .6), (r, 0), (r * .75, r * .6), (0, r)], w, seg, least=5)


def spaced(a, b, step):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.linalg.norm(b - a) / step))
    return [a + (b - a) * (i + .5) / n for i in range(n)]


@kind("marquee", 10, {}, "theatre", scale=(1, 1), lit=True, mount=(3.25, 3.6), budget=8000, coarse=1300)
def marquee(k):
    """the canopy of a theatre over the walk, origin on the wall at its lower edge: 0 to 5 old ones with the name on top, 6 and 7 plain boxes, 8 and 9 thin roofs of steel with letters standing on them"""
    n, old = k.n, k.n < 6
    W, D, H = k.each([5.6, 6.4, 5.2, 6.0, 5.4, 6.2, 5.0, 4.6, 5.6, 5.0]), k.each([2.3, 2.1, 2.4, 2.2, 2.3, 2.1, 1.7, 1.6, 2.0, 1.9]), k.each([1.15, 1.2, 1.1, 1.2, 1.1, 1.15, 1.0, .95, .34, .34])
    c = PAINT[n % 6] if old else k.each(["", "", "", "", "", "", "#23262a", "#6a2a22", "#2b2d30", "#3f5a5c"])
    paint = Mat("paint", c, .35, .1, wear=.25, dirt=.35, fade=.15)
    trim = Mat("steel", "#c9b27a" if n % 2 else "#c4c7c8", .28, wear=.15, dirt=.25)
    board = Mat("plastic", "#f4efe0", .45, wear=0, dirt=.12, glow=True)
    # the outline from above; every other old one comes to a point
    cut = W * .24 if n in (1, 3, 4) else 0
    P = [(-W / 2, 0), (-W / 2 + cut * .35, -D + cut * .55), (-W / 2 + cut * 1.3, -D), (W / 2 - cut * 1.3, -D), (W / 2 - cut * .35, -D + cut * .55), (W / 2, 0)] if cut else [(-W / 2, 0), (-W / 2, -D), (W / 2, -D), (W / 2, 0)]
    P = [np.array(p) for p in P]
    grow = lambda e: [p + (np.sign(p[0]) * e, -e if p[1] < 0 else 0) for p in P]  # noqa: E731
    k.prism(grow(0), .10, H - .10, paint, .004)
    k.prism(grow(.05), 0, .10, trim, .012), k.prism(grow(.05), H - .10, H, trim, .012)
    k.prism([p * .96 for p in P], -.004, .001, Mat("paint", "#e9dfc6", .5, wear=.1, dirt=.3), 0)
    if old:      # rows of lamps under it
        for i in range(4):
            y = -D * (.16 + .23 * i)
            half = W * .44 - (cut * .8 * max(0, (-y / D - .55) / .45) if cut else 0)
            bulbs(k, spaced((-half, y, -.022), (half, y, -.022), .42), .030, 6)
    else:
        for i in range(3):
            k.box((W * .3 * (i - 1), -D * .5, -.008), (W * .2, .14, .016), Mat("ceramic", "#fff3da", .4, wear=0, dirt=0, glow=True), .002)
    if n < 8:
        a, b = FILMS[(n * 3 + 1) % len(FILMS)]
        sides = [(P[i], P[i + 1]) for i in range(len(P) - 1)]
        for q, (s, e) in enumerate(sides):
            L, mid, ang = np.linalg.norm(e - s), (s + e) / 2, math.degrees(math.atan2(*(e - s)[::-1]))
            if L < .8:
                continue
            main = abs(ang) < 5
            with k.at(mid[0], mid[1], 0, rz=ang):      # x runs along the side, the outside is -y
                h = H - .34
                k.box((0, -.012, H / 2), (L - .16, .024, h), board, .002)
                for z in np.linspace(H / 2 - h / 2, H / 2 + h / 2, 4):      # the rails that hold the letters
                    k.box((0, -.027, z), (L - .16, .006, .012), trim, 0, detail=main)
                for z, t in ((H / 2 + h * .23, a), (H / 2 - h * .25, b)):
                    if main or not cut:
                        words(k, t, "BebasNeue", h * .33, "#1a1a1c" if (t == a or n % 3) else "#a8201c", 0, -.034, z, min(L - .4, len(t) * h * .175), deep=.002)
                if old:
                    for z in (.05, H - .05):
                        bulbs(k, spaced((-L / 2, -.062, z), (L / 2, -.062, z), .21 if main else .3), .020, 5)
    if old:      # the name stands on the front edge, with a tube of light round it
        name, f = HOUSES[n], FACE[n]
        s, w = k.each([.52, .56, .54, .52, .56, .62]), min(W * .62, len(HOUSES[n]) * .46)
        with k.at(0, -D + .12, H + .42):
            Q = [(-w / 2 - .28, -.42), (-w / 2 - .28, .22), (-w / 2 - .1, .40), (-w * .2, .46), (0, .62), (w * .2, .46), (w / 2 + .1, .40), (w / 2 + .28, .22), (w / 2 + .28, -.42)] if n % 2 == 0 else [(-w / 2 - .3, -.42), (-w / 2 - .2, .36), (w / 2 + .2, .36), (w / 2 + .3, -.42)]
            with k.at(rx=90):
                k.prism(Q, -.05, .05, paint, .008)
                k.letters(name.title() if f in ("Lobster", "Shrikhand") else name, f, s * .82, .05, Mat("paint", "#f6e7c0", .35, wear=.05, dirt=.1, glow=True), z=.075, width=w, y=-.02)
            k.tube([(x * .975, -.075, z * .95) for x, z in Q[1:-1]], .012, Mat("ceramic", TUBE[n], .3, wear=0, dirt=0, glow=True), 5)
            for x in (-w * .36, w * .36):
                k.tube([(x, .05, .1), (x, .75, -.40)], .018, IRON, 5)
    elif n >= 8:
        t = k.each(["THE UNDERSTUDY", "Studio Nine"][:1] * 9 + ["Studio Nine"])
        with k.at(0, -D + .10, H, rx=90):
            k.letters(t, "ArchivoBlack" if n == 8 else "Syne", .46, .06, Mat("plastic", "#f4efe2", .4, wear=0, dirt=.1, glow=True), y=.25, z=.03, width=W * .74)
        k.box((0, -D + .10, H + .01), (W * .78, .05, .02), IRON, .002)
    for s in (-1, 1):      # it hangs from the wall
        if n not in (1, 3, 4):
            k.tube([(s * W * .38, -D * .82, H), (s * W * .38, -.02, H + 1.25)], .016, IRON, 6), k.box((s * W * .38, -.012, H + 1.25), (.16, .024, .22), IRON, .004)


@kind("theatre_blade", 6, {}, "theatre", scale=(1, 1), lit=True, mount=(5.0, 5.6), budget=8000, coarse=1100)
def theatre_blade(k):
    """the tall sign of a cinema, square to the wall, letters one under the other, origin at its lower end on the wall"""
    n = k.n
    name, col = HOUSES[n], PAINT[n]
    s = .58
    H, W, T, off = len(name) * s * 1.02 + .7, .92, .30, .28
    paint, trim = Mat("paint", col, .35, .1, wear=.3, dirt=.4, fade=.2), Mat("steel", "#c9b27a" if n % 2 else "#c4c7c8", .3, wear=.2, dirt=.3)
    # outline in (out from the wall, up)
    Q = {0: [(0, .3), (W * .5, 0), (W, .3), (W, H), (W * .5, H + .55), (0, H)], 1: [(0, 0), (W * .8, 0), (W, .25), (W, H - .2), (W * 1.25, H + .15), (W * .8, H + .5), (0, H + .5)], 2: [(0, .15), (W, 0), (W, H), (W * .75, H + .35), (W * .5, H + .6), (W * .25, H + .35), (0, H)]}[n % 3]
    with k.at(0, -off, 0, rz=0):
        side = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])      # (out, up) -> (-y, z)
        with k.frame(side):
            k.prism(Q, -T / 2, T / 2, paint, .008)
        for t in (-1, 1):
            with k.at(rz=90 * t):      # the face that looks along +x or -x: its x runs along the wall's depth
                x0 = -W / 2 * t
                q = [(-t * a, b) for a, b in Q]
                k.tube([(a * 1.0, -T / 2 - .012, b) for a, b in [*q, q[0]]], .020, trim, 4)
                inner = [((a + t * W / 2) * .84 - t * W / 2, -T / 2 - .030, (b - H / 2) * .965 + H / 2) for a, b in q]
                bulbs(k, [p for a, b in zip(inner, [*inner[1:], inner[0]]) for p in spaced(a, b, .24)], .020, 5) if n % 2 == 0 else k.tube([*inner, inner[0]], .013, Mat("ceramic", TUBE[n], .3, wear=0, dirt=0, glow=True), 5)
                for i, c in enumerate(name):
                    words(k, c, ("Righteous", "BebasNeue", "ArchivoBlack")[n % 3], s * .80, "#f8ecc8", x0, -T / 2 - .004, H - .42 - i * s * 1.02, W * .5, glow=True, deep=.003)
    for z in (.7, H - .5):
        k.box((0, -off / 2, z), (.07, off + .1, .07), IRON, .003), k.box((0, -.012, z), (.20, .024, .30), IRON, .004)
    for t in (-1, 1):
        k.tube([(0, -off - W * .7, H * .8), (t * 1.1, -.01, H * .95)], .008, IRON, 4)


@kind("hotel_canopy", 9, {}, "hotel", scale=(1, 1), budget=8000, coarse=1100)
def hotel_canopy(k):
    """a roof of cloth from the door of a hotel or a good old apartment house to the kerb, on two posts; origin on the ground at the wall. Half round, with a gable, or flat with a curved front"""
    n = k.n
    c, name, num = k.each([("#6a1a22", "HOTEL LINNET", "840"), ("#1c2c4a", "The Bellwether", "1155"), ("#1f3d30", "THE ALDERMERE", "2090"), ("#1b1c1e", "HOTEL CORVO", "415"), ("#7a5a2a", "The Marchand", "777"), ("#23415c", "1360", "1360"), ("#5a1f2c", "2200", "2200"), ("#e8e0cc", "The Wrenfield", "901"), ("#2f2f33", "Pension Alcott", "560")])
    W, D, H, R = k.each([1.9, 2.2, 1.8]), k.each([2.7, 2.5, 2.9]), 2.45, .62
    cloth = Mat("canvas", c, .8, wear=0, dirt=.3, fade=.2, dust=.3, scale=1.4)
    dark = lin(c) @ (.2126, .7152, .0722) < .3
    ink = "#e9d9a8" if dark else "#5a1f2c"
    post = BRASS if n % 3 != 2 else IRON
    shape = n % 3
    a = np.linspace(math.pi, 0, 17)
    prof = np.column_stack([np.cos(a) * W / 2, H + np.sin(a) * R]) if shape == 0 else np.array([(-W / 2, H), (-W / 4, H + R * .5), (0, H + R), (W / 4, H + R * .5), (W / 2, H)]) if shape == 1 else np.array([(-W / 2, H), (-W * .47, H + .22), (-W * .36, H + .34), (0, H + .40), (W * .36, H + .34), (W * .47, H + .22), (W / 2, H)])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    d /= d[-1]

    def roof(u, v):
        x, z = np.interp(u, d, prof[:, 0]), np.interp(u, d, prof[:, 1])
        return np.column_stack([x, -.02 - v * D, z - .018 * np.sin(v * math.pi * 3) ** 2 * (z - H + .05) / R])
    k.grid(roof, 20 if shape == 0 else 12, 12, cloth, thick=.004)
    k.prism([(x, z) for x, z in prof], 0, .004, cloth, 0) if False else None
    with k.at(0, -D - .02, 0, rx=90):      # the front, closed
        k.prism(prof[::-1], 0, .005, cloth, 0)
    # what hangs down all round
    drop = .26
    for s, e in (((-W / 2, -.02), (-W / 2, -.02 - D)), ((-W / 2, -.03 - D), (W / 2, -.03 - D)), ((W / 2, -.02 - D), (W / 2, -.02))):
        s, e = np.array(s), np.array(e)
        L = np.linalg.norm(e - s)
        m = max(4, int(L / .22))
        k.grid(lambda u, v, s=s, e=e, m=m, L=L: np.column_stack([*(s + (e - s) * u[:, None]).T, H - v * (drop - .05 * np.abs(np.cos(u * m * math.pi)) ** 3)]), m * 4, 2, cloth, thick=.003)
        ang = math.degrees(math.atan2(*(e - s)[::-1]))
        with k.at(*(s + e) / 2, 0, rz=ang):
            k.tube([(-L / 2, -.006, H - .01), (L / 2, -.006, H - .01)], .007, Mat("canvas", ink, .8, wear=0, dirt=.2), 4)
            if abs(ang) < 5:
                words(k, num if num != name else "ENTRANCE", "DMSerifDisplay", .12, ink, 0, -.012, H - .12, deep=.0015)
            else:
                words(k, name, "DMSerifDisplay" if n % 2 else "Limelight", .12, ink, 0, -.012, H - .12, min(L * .7, len(name) * .11), deep=.0015)
    if shape != 2:
        words(k, name if len(name) < 16 else num, "DMSerifDisplay" if n % 2 else "Limelight", .17 if len(name) > 6 else .26, ink, 0, -D - .032, H + .17 if shape else H + .24, W * (.52 if shape else .7) if len(name) > 6 else W * .4, deep=.002)
    for s in (-1, 1):
        x, y = s * (W / 2 - .05), -D + .06
        k.lathe(fillet([(0, 0), (.075, 0), (.075, .02), (.04, .05), (.027, .09), (.027, H + .02), (0, H + .02)], .006), post, 14, c=(x, y, 0)), k.lathe(fillet([(.027, 1.1), (.040, 1.12), (.040, 1.16), (.027, 1.18)], .006), post, 14, c=(x, y, 0))
        k.tube([(x, y, H - .02), (x, -.02, H - .02)], .016, post, 6), k.box((x, -.012, H - .02), (.10, .024, .10), post, .003)
        k.tube([(x, y, H - .35), (x, y + .30, H - .03)], .010, post, 5)
    k.tube([(-W / 2 + .05, -D + .06, H - .02), (W / 2 - .05, -D + .06, H - .02)], .016, post, 6)
    if n % 2 == 0:      # a runner
        k.grid(lambda u, v: np.column_stack([(u - .5) * 1.2, -.05 - v * (D - .1), .012 + .003 * np.sin(v * 17 + u * 5)]), 4, 10, Mat("fleece", "#6a1a22" if n % 4 else "#2b2d30", .95, wear=.1, dirt=.4), thick=.010)


@kind("luggage_cart", 4, {}, "hotel", scale=(1, 1), budget=8000, coarse=900)
def luggage_cart(k):
    """the trolley of a hotel's porter: 0 empty, 1 with suitcases, 2 with bags and a coat on the rail, 3 steel instead of brass, with boxes"""
    m = BRASS if k.n < 3 else CHROME
    L, W, z = 1.08, .58, .24
    k.box((0, 0, z - .03), (L, W, .05), Mat("steel", "#8c7440" if k.n < 3 else "#a9adaf", .35, wear=.2, dirt=.2), .008), k.box((0, 0, z), (L - .05, W - .05, .012), Mat("fleece", "#6a1a22" if k.n != 2 else "#23315a", .95, wear=.1, dirt=.2), .004)
    k.tube([(x, y, z - .03) for x, y in rrect(L + .03, W + .03, .08, 4)], .020, Mat("rubber", "#2a2a2b", .8), 7, closed=True)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (sx * (L / 2 - .12), sy * (W / 2 - .08))
            with k.at(*c, .075, rz=k.u(-40, 40)):
                with k.at(ry=90):
                    k.lathe(fillet([(0, -.018), (.075, -.018), (.075, .018), (0, .018)], .008), Mat("rubber", "#3a3a3c", .8), 18)
                for q in (-1, 1):
                    k.box((q * .028, 0, .035), (.005, .05, .11), CHROME, .001)
                k.box((0, 0, .095), (.07, .07, .012), CHROME, .002)
    for y in (-1, 1):      # two arches that cross over
        k.tube(spline([(-L / 2 + .06, y * (W / 2 - .06), z), (-L / 2 + .06, y * (W / 2 - .06), 1.15), (-L * .33, y * .16, 1.62), (0, 0, 1.80), (L * .33, -y * .16, 1.62), (L / 2 - .06, -y * (W / 2 - .06), 1.15), (L / 2 - .06, -y * (W / 2 - .06), z)], 6), .016, m, 9)
    k.tube([(-L * .30, 0, 1.60), (L * .30, 0, 1.60)], .012, m, 8), k.lathe(fillet([(0, 1.80), (.03, 1.82), (.022, 1.86), (.012, 1.88), (0, 1.89)], .004), m, 12)
    leather = ("#5a3420", "#26282b", "#7a2f2a", "#33455a", "#8a7a5a", "#1f4a44")
    if k.n in (1, 3):
        for i, (x, y, w, d, h, r) in enumerate(((-.24, .05, .30, .46, .62, 3), (.12, -.02, .26, .44, .52, -4), (.38, .06, .20, .36, .40, 6))):
            q = Mat("canvas" if i % 2 else "plastic_grain", leather[(i * 2 + k.n) % 6], .6, wear=.15, dirt=.2) if k.n == 1 else Mat("cardboard", "#b08d60", .8, wear=.2)
            with k.at(x, y, z + .006, rz=r):
                k.box((0, 0, h / 2), (w, d, h), q, .03 if k.n == 1 else .003, (2, 2, 3))
                if k.n == 1:
                    k.tube([(0, -.07, h), (0, -.07, h + .05), (0, .07, h + .05), (0, .07, h)], .010, BLACK, 6), k.tube([(w * .51, y_, .02) for y_ in (-d * .3, -d * .3)] and [(w * .505, -d * .3, .05), (w * .505, -d * .3, h - .05)], .004, CHROME, 4), k.tube([(-w * .3, d * .505, h * .1), (-w * .3, d * .505, h * .9)], .005, q.but(tint=q.tint * .5), 4)
                else:
                    k.box((0, 0, h + .0008), (w, .05, .001), Mat("plastic", "#c9ae7a", .3, wear=0), 0)
    if k.n in (1, 2):
        for i, (x, y) in enumerate(((-.18, -.05), (.22, .04))):
            q = Mat("leather" if i else "canvas", leather[(i * 3 + k.n + 1) % 6], .55, wear=.15, dirt=.15)
            zz = z + (.006 if k.n == 2 else .63 if i == 0 else .53)
            with k.at(x, y, zz, rz=k.u(-14, 14)):
                k.pillow((0, 0, .13), (.46 if k.n == 2 else .24, .26, .26), q, .07, (8, 6, 4), .02, .012)
                k.tube(spline([(-.09, 0, .25), (-.07, 0, .36), (.07, 0, .36), (.09, 0, .25)], 5), .009, q.but(tint=q.tint * .6), 6)
    if k.n == 2:      # a coat on its hanger
        a = np.linspace(0, TAU, 20, endpoint=False)
        rings = [np.column_stack([.02 + x0 + w * np.sin(a) * (1 + .10 * np.sin(5 * a) * t), d * np.cos(a) * (1 + .3 * np.sin(4 * a + 1) * t), np.full(20, zz)]) for t, (x0, w, d, zz) in enumerate(((0, .03, .03, 1.52), (0, .20, .05, 1.45), (0, .215, .075, 1.25), (.0, .20, .085, 1.0), (.01, .22, .10, .72)))]
        with k.at(rz=90):
            k.loft([r * (1, 1, 1) for r in rings], Mat("fleece", "#8a6a44", .95, wear=0, dirt=.1), sharp=80), k.tube([(.02, 0, 1.52), (.02, 0, 1.58), (.02, .015, 1.61)], .003, CHROME, 5)


@kind("church_board", 7, {}, "church", scale=(1, 1), budget=6500, coarse=520)
def church_board(k):
    """the notice board before a church, a temple or a hall: a glass case with letters pushed into felt on two posts, one of brick, one of wood with a little roof"""
    n = k.n
    name, lines = k.each([("Harbor Light Chapel", ("SUNDAY  10 AM", "SOUP KITCHEN THURSDAY 5 PM", "ALL ARE WELCOME")), ("St. Alban of the Hill", ("MASS  8  10  12:15", "EN ESPANOL  1:30 PM", "BINGO FRIDAYS")), ("First Church of the Avenues", ("THIS WEEK", "PATIENCE  A SERMON", "IN SEVEN PARTS")), ("Lotus Lane Temple", ("SITTING  6 AM DAILY", "TEA AFTER  BRING A CUP", "PLEASE LEAVE SHOES")),
                         ("Seventh Hill Fellowship", ("CHOIR NEEDS TENORS", "SUNDAY 9 AND 11", "PANCAKES AFTER")), ("Congregation Beth Oren", ("FRIDAY 6:30 PM", "STUDY WEDNESDAYS", "COME AS YOU ARE")), ("Neighborhood Hall", ("RUMMAGE SALE SAT", "DANCE CLASS TUE", "ROOM TO RENT  ASK INSIDE"))])
    W, H, z0 = k.each([1.5, 1.35, 1.6]), .95, k.each([.75, .62, .80])
    f = k.each([OAK.but(tint="#6a4526", wear=.3, dirt=.4), IRON, Mat("paint", "#e9e4d6", .5, wear=.35, dirt=.5, fade=.1), Mat("wood_grey", "#7a6a58", .8, wear=.3, dirt=.5)])
    if n in (1, 4):      # on a low wall of brick
        for r in range(int((z0 - .08) / .075)):
            m = 7
            for i in range(m + r % 2):
                x = (i - (m - 1 + r % 2) / 2) * (W + .2) / m
                w = (W + .2) / m - .010
                if r % 2 and i in (0, m):
                    x, w = x - math.copysign(w / 4 + .002, x), w / 2
                k.box((x, 0, .0375 + r * .075), (w, .24, .065), Mat("terracotta", k.pick(["#8a4632", "#7d3f2f", "#94523a", "#6f3a2e"]), .85, wear=.15, dirt=.5), .003, detail=False)
        k.box((0, 0, int((z0 - .08) / .075) * .0375 + .002), (W + .17, .22, int((z0 - .08) / .075) * .075), Mat("concrete", "#a39d92", .9), 0), k.box((0, 0, z0 - .03), (W + .30, .32, .07), Mat("concrete", "#c4beb2", .8, wear=.2, dirt=.5), .008)
    else:
        for s in (-1, 1):
            k.box((s * (W / 2 + .05), 0, (z0 + H + .28) / 2), (.09, .09, z0 + H + .28), f, .005, (1, 1, 5), grain=2), k.lathe(fillet([(0, 0), (.045, 0), (.05, .03), (.035, .07), (0, .09)], .006), f, 10, c=(s * (W / 2 + .05), 0, z0 + H + .28))
    zc = z0 + H / 2
    k.box((0, .03, zc), (W, .02, H), f.but(tint=f.tint * .7), .003)
    for z in (z0 + .02, z0 + H - .02):
        k.box((0, 0, z), (W, .12, .05), f, .004, grain=0)
    for s in (-1, 1):
        k.box((s * (W / 2 - .025), 0, zc), (.05, .12, H - .08), f, .004, grain=2)
    felt = Mat("fleece", k.each(["#1d1f22", "#7a1f26", "#1f3d30", "#23315a"]), .98, wear=0, dirt=.05)
    k.box((0, .015, zc), (W - .1, .008, H - .1), felt, 0)
    for r in range(18 if not k.lod else 0):
        k.box((0, .0095, z0 + .08 + r * (H - .16) / 17), (W - .1, .003, .004), felt.but(tint=felt.tint * .6), 0, detail=True)
    for i, t in enumerate(lines):
        words(k, t, "RobotoCondensed", .085 if i else .10, "#f2efe6", 0, .006, z0 + H * (.70 - i * .235), min(W - .26, len(t) * .062), deep=.002)
    # its name over the case
    with k.at(0, -.01, z0 + H + .17):
        k.box((0, .012, 0), (W + (.0 if n not in (1, 4) else .06), .035, .24), f, .006, grain=0), words(k, name, "DMSerifDisplay", .105, "#e9d9a8" if f.tint @ (.3, .6, .1) < .35 else "#23315a", 0, -.0085, 0, min(W - .1, len(name) * .068), deep=.002)
    if n in (2, 3, 6):      # a little roof
        for s in (-1, 1):
            with k.at(0, s * .11, z0 + H + .40, rx=s * -32):
                k.box((0, 0, 0), (W + .36, .27, .025), Mat("wood_grey", "#6a5a48", .85, wear=.2, dirt=.5), .003, (4, 1, 1), grain=0)
        for s in (-1, 1):
            k.box((s * (W / 2 + .05), 0, z0 + H + .335), (.05, .32, .05), f, .003)
    if n in (0, 5):      # a lamp for the evening
        k.tube(spline([(0, .05, z0 + H + .29), (0, .04, z0 + H + .48), (0, -.12, z0 + H + .54), (0, -.22, z0 + H + .48)], 5), .010, IRON, 7), k.lathe(fillet([(.018, .0), (.06, -.03), (.10, -.09), (.095, -.09), (.05, -.03), (0, -.015)], .004), IRON, 16, c=(0, -.23, z0 + H + .50))


@kind("pay_phone", 5, {}, "post", scale=(1, 1), budget=7000, coarse=700)
def pay_phone(k):
    """what is left of the pay phones: 0 a working one in half a booth, 1 without its handset, 2 only the shell with stickers, 3 a pair back to back, 4 an old one with a door frame of steel"""
    n = k.n
    shell = Mat("steel", k.each(["#a9adaf", "#8f9496", "#77797a", "#a9adaf", "#5f6a6e"]), .4, wear=.3, dirt=.5)
    blue = Mat("plastic", k.each(["#23508a", "#2a5f8f", "#1f3d6a", "#8a2a22", "#23508a"]), .45, wear=.3, dirt=.4, fade=.3)

    def one():
        k.box((0, .13, 1.22), (.50, .02, .78), shell, .004)      # the back
        for s in (-1, 1):
            with k.at(s * .25, 0, 0, rz=90, rx=0):
                k.prism([(-.24, .86), (.14, .86), (.14, 1.62), (-.10, 1.62), (-.24, 1.50)], -.008, .008, shell, .002) if False else None
            pts = np.array([(-.24, .86), (.14, .86), (.14, 1.62), (-.12, 1.62), (-.24, 1.48)])
            side = np.array([[0, 0, 1, s * .25], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
            with k.frame(side):
                k.prism(pts, -.008, .008, blue if n != 4 else shell, .002)
        k.box((0, -.01, 1.66), (.54, .34, .12), blue, .012), k.box((0, .01, .87), (.49, .28, .015), shell, .003)
        words(k, "PHONE", "ArchivoBlack", .065, "#f1eee4", 0, -.1825, 1.66, .34, deep=.001)
        if n == 2:      # holes and cables where it was
            for x, z in ((-.1, 1.4), (.12, 1.36), (-.12, 1.1), (.1, 1.08)):
                k.lathe([(.012, 0), (.012, .002), (0, .002)], BLACK, 8, c=(x, .118, z)) if False else k.box((x, .1185, z), (.022, .002, .022), BLACK, 0)
            k.tube(spline([(0, .115, 1.25), (.03, .05, 1.16), (-.02, .03, 1.05), (.05, .06, .98)], 5), .004, Mat("rubber", "#1c1c1d", .7), 5), k.tube(spline([(.01, .115, 1.25), (-.04, .06, 1.18), (-.06, .04, 1.08)], 5), .003, Mat("rubber", "#a8321e", .7), 5)
        else:
            k.box((0, .07, 1.24), (.20, .10, .52), CHROME, .008), k.box((0, .018, 1.40), (.17, .006, .15), Mat("steel", "#8b8f91", .35, wear=.3), .002), k.box((0, .017, 1.13), (.15, .004, .16), Mat("steel", "#7a7e80", .4, wear=.3), .002)
            for i in range(12):
                k.box(((i % 3 - 1) * .032, .013, 1.435 - (i // 3) * .030), (.022, .006, .020), Mat("plastic", "#c9cbc8" if i != 9 else "#a8281e", .4, wear=.4), .002, detail=True)
            k.box((.055, .014, 1.50), (.03, .004, .006), BLACK, 0), k.box((-.05, .012, 1.075), (.05, .01, .04), Mat("steel", "#5a5d5f", .4), .002)
            k.box((-.14, .06, 1.34), (.045, .06, .10), CHROME, .006)      # the cradle
            if n != 1:
                k.tube(spline([(-.145, -.01, 1.24), (-.145, .0, 1.33), (-.145, -.01, 1.42)], 4), .016, BLACK, 9), k.lathe(fillet([(0, 0), (.028, 0), (.028, .025), (0, .03)], .005), BLACK, 14, c=(-.145, .0, 1.415)), k.lathe(fillet([(0, 0), (.028, 0), (.028, .025), (0, .03)], .005), BLACK, 14, c=(-.145, .0, 1.215))
            end = (-.145, -.01, 1.22) if n != 1 else (-.10, -.12, .74)
            k.tube(spline([(-.08, .02, 1.02), (-.02, -.06, .84), (.0, -.07, .70), (-.10, -.05, .80), end], 6) if n != 1 else spline([(-.08, .02, 1.02), (-.04, -.06, .90), (-.09, -.11, .80), end], 6), .0065, Mat("steel", "#9a9d9e", .35, wear=.2), 6)
        for i in range(3 + n):      # stickers
            q = [(.10 * math.sin(i * 2.4 + n), .1185, 1.0 + .12 * i), (-.18 + .07 * i, -.184, 1.63)][i % 5 == 4]
            with k.at(*q, ry=k.u(-25, 25)):
                k.box((0, 0, 0), (k.u(.04, .08), .001, k.u(.03, .06)), Mat("paper", k.pick(["#e9e4d8", "#d8502c", "#23282c", "#e8b52a", "#3f8f6a", "#c8688c"]), .6, wear=.3), 0)
    k.box((0, .22 if n != 3 else 0, .45), (.10, .10, .90), shell, .006, (1, 1, 4)), k.box((0, .22 if n != 3 else 0, .008), (.26, .26, .016), shell, .003)
    with k.at(0, .10 if n != 3 else -.16, 0):
        one()
        k.box((0, .15, .92), (.16, .10, .16), shell, .004)
    if n == 3:
        with k.at(0, .16, 0, rz=180):
            one()


@kind("repair_stand", 3, {}, "cabinet", scale=(1, 1), budget=6500, coarse=620)
def repair_stand(k):
    """where one can mend a bicycle: a post with arms to hang it on, tools on cables, a pump beside it"""
    c = Mat("paint", k.each(["#1f7a5a", "#d8622c", "#2a5f8f"]), .4, .1, wear=.4, dirt=.4, fade=.15)
    k.box((0, 0, .62), (.20, .14, 1.24), c, .012, (1, 1, 5)), k.box((0, 0, .010), (.34, .28, .020), c, .004)
    for s in (-1, 1):
        for t in (-1, 1):
            screw(k, (s * .13, t * .10, .020), (0, 0, 1), .010)
    for s in (-1, 1):      # arms with rubber
        k.tube([(s * .07, -.03, 1.20), (s * .10, -.36, 1.27)], .019, c, 9), k.tube([(s * .083, -.16, 1.228), (s * .10, -.36, 1.27)], .026, Mat("rubber", "#1c1c1d", .8), 9)
    words(k, "FIX IT HERE", "ArchivoBlack", .030, "#f3f0e6", 0, -.0712, 1.06, .16, deep=.0006)
    k.box((0, -.072, .86), (.14, .002, .18), Mat("paper", "#ece7da", .5, wear=.3, dirt=.2), 0)
    for i in range(9 if not k.lod else 0):
        k.box((-.02 + .02 * (i % 3 == 0), -.0735, .93 - i * .017), (.09 - .02 * (i % 3), .0004, .005), Mat("paint", "#3a3a3c", .8, wear=0), 0, detail=True)
    for i in range(6):      # the tools hang at the back
        x = -.075 + i * .030
        z = .50 + .05 * (i % 2)
        k.tube(spline([(x, .072, 1.02), (x + .02, .10, .86), (x, .095, z + .17)], 5), .0022, CHROME, 4)
        k.tube([(x, .092, z + .17), (x, .092, z + .06)], .008, Mat("rubber", "#1c1c1d" if i % 2 else "#a8281e", .7), 6), k.tube([(x, .092, z + .06), (x, .092, z - .06)], .0035, CHROME, 5)
    x = .42      # the pump
    k.lathe(fillet([(0, 0), (.10, 0), (.10, .02), (.035, .04), (.030, .06), (.030, .92), (.022, .96), (0, .96)], .005), c, 16, c=(x, 0, 0)), k.tube([(x, 0, .96), (x, 0, 1.10)], .009, CHROME, 7), k.tube([(x - .13, 0, 1.10), (x + .13, 0, 1.10)], .016, Mat("rubber", "#1c1c1d", .7), 8)
    k.tube(spline([(x, -.03, .16), (x + .06, -.12, .10), (x + .14, -.10, .30), (x + .09, -.04, .60), (x + .045, -.02, .74)], 6), .008, Mat("rubber", "#1c1c1d", .7), 6), k.lathe([(0, .0), (.035, .0), (.035, .02), (0, .02)], CHROME, 14, c=(x, -.05, .22)) if False else None
    k.box((x, -.036, .50), (.05, .016, .05), CHROME, .004)


@kind("feather_flag", 9, {}, "sign", scale=(.95, 1.05), budget=4200, coarse=520)
def feather_flag(k):
    """a tall flag of cloth on a bent rod that shouts at people in cars"""
    n = k.n
    t, c, ink, two = k.each([("CAR WASH", "#1f6fb0", "#f8f4e6", "#f0c22a"), ("OPEN", "#c8281e", "#f8f4e6", "#f8f4e6"), ("SMOG CHECK", "#f0c22a", "#1b1c1e", "#c8281e"), ("NOW LEASING", "#1f5a5c", "#f8f4e6", "#e8a52a"), ("SALE", "#d8501c", "#f8f4e6", "#1b1c1e"), ("TIRES", "#1b1c1e", "#f0c22a", "#f0c22a"), ("GYM", "#23262a", "#f8f4e6", "#c8281e"), ("COFFEE", "#5a3420", "#f3e6c8", "#c98d2a"), ("TOURS", "#2f8a5a", "#f8f4e6", "#f0c22a")])
    H, W = k.each([3.4, 3.0, 3.6]), .74
    cloth = Mat("canvas", c, .7, wear=0, dirt=.2, fade=.25, dust=.1, scale=.7)
    rod = spline([(0, 0, .12), (0, 0, H * .62), (.04, 0, H * .84), (.22, 0, H * .97), (.52, 0, H)], 9)
    k.tube(rod, np.interp(np.linspace(0, 1, len(rod)), [0, 1], [.013, .005]), Mat("plastic", "#1d1e20", .4, wear=.1), 7)
    z = np.array([p[2] for p in rod])
    x = np.array([p[0] for p in rod])
    lo = .55
    sway = k.u(-.1, .1)

    def sheet(u, v):      # v up, u away from the rod
        zz = lo + v * (H - .02 - lo)
        x0 = np.interp(zz, z, x)
        w = np.where(v < .85, W - .10 * (1 - v) ** 3, 0) + np.where(v >= .85, (W - x0), 0)
        w = np.maximum(.02, np.minimum(w, W - x0))
        wave = .05 * u * np.sin(v * 9 + n) + .035 * u ** 2 * np.sin(v * 17 + 2 * u + n) + sway * u ** 2 * (1 - v)
        return np.column_stack([x0 + .012 + u * w, wave, zz - .05 * u * (1 - v) * np.sin(3 + n)])
    k.grid(sheet, 8, 34, cloth, thick=.002)

    def on(P):      # letters lie on the moving cloth
        zz = P[:, 2]
        v = np.clip((zz - lo) / (H - .02 - lo), 0, 1)
        u = np.clip((P[:, 0] - .012) / W, 0, 1)
        return np.column_stack([P[:, 0], P[:, 1] + .05 * u * np.sin(v * 9 + n) + .035 * u ** 2 * np.sin(v * 17 + 2 * u + n) + sway * u ** 2 * (1 - v), zz])
    L = min(H - 1.35, len(t) * .30)
    zc = lo + .32 + L / 2
    with k.warp(on):
        for s in (-1, 1):
            with k.at(W * .47, s * .008, zc, rz=0 if s < 0 else 180, ry=90 if s < 0 else -90):
                words(k, t, "ArchivoBlack", .30, ink, 0, 0, 0, L, deep=.001)
            for q in range(3):
                k.box((W * .47, s * .006, zc + L / 2 + .16 + q * .09), (W * (.55 - .13 * q), .001, .045), Mat("canvas", two, .7, wear=0, dirt=.1), 0)
    if n % 3 == 1:      # a cross of steel with a ring of water on it
        for a in (45, 135):
            with k.at(rz=a):
                k.box((0, 0, .012), (.86, .035, .008), Mat("steel", "#8b8f91", .4, wear=.3, dirt=.4), .001)
        k.tube([(q[0] * .26, q[1] * .26, .055 + .008 * math.sin(3 * i)) for i, q in enumerate(circle(1, 22))], .045, Mat("rubber", "#1d1e20", .55, wear=.1), 8, closed=True)
    else:
        k.box((0, 0, .055), (.42, .42, .11), Mat("plastic_grain", "#1d1e20", .6, wear=.3, dirt=.5), .03) if n % 3 else k.lathe(fillet([(0, 0), (.24, 0), (.24, .05), (.06, .10), (.03, .16), (0, .16)], .012), Mat("concrete", "#8f8c84", .9, wear=.2, dirt=.4), 20)
    k.tube([(0, 0, .05), (0, 0, .30)], .019, Mat("steel", "#8b8f91", .4, wear=.3), 8)


# ------------------------------------------------------------------ paper on poles, chalk on the walk
@kind("pole_flyers", 12, {}, "paper", scale=(1, 1), budget=4500, coarse=360, far=False)
def pole_flyers(k):
    """what is stapled round a pole of wood, about 30 cm thick: origin = its middle on the ground. Fresh sheets, layers of old ones, what is left after rain, a lost cat, tape"""
    n, R = k.n, .153
    many, rain = k.each([5, 11, 3, 15, 1, 8, 2, 12, 4, 18, 6, 9]), k.each([.0, .3, .7, .4, 0, .5, .1, .6, .9, .5, .2, .8])
    st = Mat("steel", "#8f8a84", .5, wear=.2, dirt=.4)
    names = [f"flyer_{i}" for i in range(5)] + [f"poster_{i}" for i in range(6)] + ["tempsign_0", "fixit"]
    plain = "#e9e4d6 #d9cfa8 #e8d24a #c8e0a0 #f0b8c0 #a8cfe0 #e59a4a".split()
    face = k.u(-20, 20)
    for i in range(many):
        big = k.chance(.3)
        w, h = (.279, .432) if big else (.216, .279)
        a0, z = math.radians(face + (0 if many < 3 else k.u(-70, 70) if k.chance(.75) else k.u(-180, 180))), k.u(1.15, 1.75) if many > 2 else 1.5
        r, s, wet = R + .0010 * i, k.u(0, 99), k.r.random() < rain
        lab = names[(n * 5 + i * 3) % len(names)] if k.chance(.62) else None
        m = Mat(label=lab, rough=.85, wear=0, dirt=.3 + .5 * wet, fade=.35 * wet, tint="#d9cfb6" if wet else "#ffffff") if lab else Mat("paper", plain[int(k.r.integers(7))], .9, wear=0, dirt=.3 + .5 * wet, fade=.3 * wet)
        tilt = k.u(-.05, .05)
        cut = (lambda u, v, s=s: vnoise(np.column_stack([u * .3, v * .4, 0 * u + s]), .07, 3) > .47 - .25 * np.abs(v - .5)) if wet else None

        def sheet(u, v, r=r, w=w, h=h, a0=a0, z=z, s=s, tilt=tilt, wet=wet):
            a = a0 + (u - .5) * w / R + tilt * (v - .5)
            q = r + .0008 + (.012 if wet else .005) * np.clip(np.abs(v - .5) * 2 - .75, 0, 1) * (1 + np.sin(s + 5 * u)) + .010 * np.clip(np.abs(u - .5) * 2 - .8, 0, 1) * (np.sin(s * 3 + v * 4) > .2)
            return q * np.sin(a), -q * np.cos(a), z + (v - .5) * h
        k.grid(sheet, 10, 8 if not wet else 12, m, keep=cut)
        if not lab and not wet and not k.lod:      # written by hand
            t = [("LOST CAT", "answers to Biscuit"), ("ROOM", "quiet  no smoking"), ("PIANO", "lessons  all ages"), ("MOVING", "all must go"), ("BAND", "needs a drummer")][(n + i) % 5]
            with k.warp(lambda P, a0=a0, r=r: np.column_stack([(r + .0035 - P[:, 1]) * np.sin(a0 + P[:, 0] / R), -(r + .0035 - P[:, 1]) * np.cos(a0 + P[:, 0] / R), P[:, 2]])):
                words(k, t[0], "PermanentMarker", h * .16, "#1b1b1d", 0, 0, z + h * .26, w * .8, deep=.0004), words(k, t[1], "CaveatBrush", h * .09, "#1b1b1d", 0, 0, z + h * .08, w * .8, deep=.0004)
                for q in range(3):
                    k.box((0, 0, z - h * (.08 + .1 * q)), (w * (.7 - .1 * q), .0004, h * .025), Mat("paint", "#5a5a5c", .9, wear=0), 0)
        for u, v in ((-.42, .44), (.42, .44), (-.42, -.44), (.42, -.44)):
            a = a0 + u * w / R
            with k.at((r + .003) * math.sin(a), -(r + .003) * math.cos(a), z + v * h, rz=math.degrees(a), ry=k.u(-40, 40)):
                k.box((0, 0, 0), (.012, .002, .0016), st, 0, detail=True)
    for i in range(24 if not k.lod else 0):      # staples of all that hung here before
        a, z = k.u(-2.2, 2.2), k.u(1.0, 1.95)
        with k.at((R + .001) * math.sin(a), -(R + .001) * math.cos(a), z, rz=math.degrees(a), ry=k.u(0, 90)):
            k.box((0, 0, 0), (.011, .002, .0016), st, 0, detail=True)
    if n % 4 == 1:      # tape all the way round
        z = k.u(1.3, 1.6)
        t = np.linspace(0, 1, 25)
        k.grid(lambda u, v, z=z: ((R + .021) * np.sin(u * TAU), -(R + .021) * np.cos(u * TAU), z + (v - .5) * .05 + .01 * np.sin(u * TAU)), 24, 1, Mat("film", "#b8b4a0", .25, wear=0, dirt=.2))


CHALK = ["#e6e2da", "#e8a8b8", "#a8cfe6", "#f0dc8c", "#b4dba4", "#c8b0dc", "#f0b890"]


@kind("chalk_art", 12, {}, "paper", scale=(.95, 1.1), budget=5200, coarse=700, far=False, own=False)
def chalk_art(k):
    """what children draw on the walk: hopscotch, a house with a sun, a rainbow, hearts, a cat, a dinosaur, games lost and won, a birthday, a snail, flowers, a road for toy cars, a fish"""
    n = k.n
    ground = lin("#8d8880")

    def line(P, c, w=.026, closed=False):
        """a stroke of chalk: three thin bands beside each other that come and go"""
        P = np.array(P, float)
        if closed:
            P = np.vstack([P, P[:1]])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        m = max(3, int(d[-1] / (.055 if not k.lod else .2)))
        s = np.linspace(0, d[-1], m + 1)
        Q = np.column_stack([np.interp(s, d, P[:, i]) for i in (0, 1)]) + (vnoise(np.column_stack([s, 0 * s, 0 * s + k.u(0, 99)]), .3, 1)[:, None] - .5) * .015
        T = np.gradient(Q, axis=0)
        N = np.column_stack([-T[:, 1], T[:, 0]]) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        col = Mat("paper", lin(CHALK[c % 7]) * .62 + ground * .38, .97, wear=0, dirt=0, var=.15, cut=False)
        for b in range(3 if not k.lod else 1):
            o, g = (b - 1) * w * .38, k.u(0, 99)
            half = w * (.17 if not k.lod else .4) * (.55 + .9 * vnoise(np.column_stack([s, 0 * s + b, 0 * s + g]), .06, 2))
            V = np.vstack([np.column_stack([Q + N * (o - half)[:, None] if hasattr(o, "__len__") else Q + N * (o - half[:, None]), np.full(m + 1, .0022 + .0002 * b)]), np.column_stack([Q + N * (o + half[:, None]), np.full(m + 1, .0022 + .0002 * b)])])
            F = [(i, i + 1, m + 2 + i, m + 1 + i) for i in range(m) if k.lod or vnoise(np.array([[s[i], b, g]]), .09, 7)[0] > .30]
            if F:
                k.add(V, F, col, solid=False)

    ring = lambda x, y, r, ry=None, a0=0, a1=TAU, m=22: [(x + r * math.cos(a), y + (ry or r) * math.sin(a)) for a in np.linspace(a0, a1, m)]  # noqa: E731

    def text(t, x, y, s, c, w=None):
        with k.at(x, y, .0022):
            k.letters(t, "GochiHand", s, .001, Mat("paper", lin(CHALK[c % 7]) * .66 + ground * .34, .97, wear=0, dirt=0), width=w)

    def flower(x, y, r, c):
        for a in np.arange(5) / 5 * TAU:
            line(ring(x + r * math.cos(a), y + r * math.sin(a), r * .62, m=10), c, .02)
        line(ring(x, y, r * .4, m=9), 3, .03), line([(x, y - r * 1.5), (x + .04, y - r * 3.2)], 4), line(ring(x + .13, y - r * 2.6, .10, .04, m=9), 4, .02)

    def heart(x, y, r, c):
        a = np.linspace(0, TAU, 26)
        line(np.column_stack([x + r * np.sin(a) ** 3, y + r * (.81 * np.cos(a) - .31 * np.cos(2 * a) - .12 * np.cos(3 * a) - .06 * np.cos(4 * a))]), c)
    if n == 0:
        y, c = -1.55, 0
        for i, cols in enumerate(((1,), (2,), (3, 4), (5,), (6, 7), (8,), (9, 10))):
            for j, t in enumerate(cols):
                x = (j - (len(cols) - 1) / 2) * .46
                line([(x - .22, y), (x + .22, y), (x + .22, y + .43), (x - .22, y + .43)], i, closed=True), text(str(t), x, y + .21, .19, i + 2)
            y += .455
        line(ring(0, y, .34, .30, 0, math.pi, 14), 1)
    elif n == 1:
        line([(-.5, -.5), (.3, -.5), (.3, .15), (-.5, .15)], 2, closed=True), line([(-.58, .15), (-.1, .55), (.38, .15)], 1), line([(-.2, -.5), (-.2, -.12), (.03, -.12), (.03, -.5)], 6), line([(-.42, -.1), (-.27, -.1), (-.27, .04), (-.42, .04)], 3, closed=True)
        line(ring(.75, .55, .17), 3, .035)
        for a in np.arange(9) / 9 * TAU:
            line([(.75 + .23 * math.cos(a), .55 + .23 * math.sin(a)), (.75 + .34 * math.cos(a), .55 + .34 * math.sin(a))], 3)
        flower(.65, -.12, .07, 1), flower(-.85, -.10, .08, 5), line([(-1.1, -.52), (1.1, -.5)], 4, .04)
    elif n == 2:
        for i, c in enumerate((1, 6, 3, 4, 2, 5)):
            line(ring(0, -.4, 1.0 - .085 * i, .85 - .085 * i, 0, math.pi, 26), c, .06)
        for s in (-1, 1):
            for x, y, r in ((s * .78, -.45, .16), (s * .60, -.50, .13), (s * .95, -.50, .13)):
                line(ring(x, y, r, .11), 0, .03)
    elif n == 3:
        for x, y, r, c in ((0, .1, .42, 1), (-.72, .35, .17, 5), (.70, .40, .20, 6), (-.62, -.38, .14, 2), (.62, -.32, .16, 1)):
            heart(x, y, r, c)
        text("mom", 0, .12, .20, 0)
    elif n == 4:
        line(ring(0, .25, .30, .26), 6), line([(-.26, .40), (-.24, .68), (-.06, .50)], 6), line([(.26, .40), (.24, .68), (.06, .50)], 6), line(ring(0, -.32, .38, .34), 6)
        for s in (-1, 1):
            line(ring(s * .11, .30, .035, m=8), 4), line([(s * .06, .18), (s * .38, .24)], 0, .014), line([(s * .06, .15), (s * .38, .13)], 0, .014), line([(s * .15, -.62), (s * .15, -.70), (s * .02, -.70)], 6)
        line([(-.04, .20), (.04, .20), (0, .16)], 1, closed=True), line(spline([(.36, -.45), (.62, -.40), (.70, -.10), (.58, .05)], 6)[:, :2] if hasattr(spline([(0, 0), (1, 1), (2, 0)], 3), "shape") else [(.36, -.45), (.62, -.40), (.70, -.10), (.58, .05)], 6)
        text("Mr. Pickles", 0, -.92, .17, 2)
    elif n == 5:      # a dinosaur with plates
        body = [(-1.1, -.15), (-.75, .02), (-.35, .22), (.05, .26), (.35, .20), (.55, .38), (.78, .52), (1.02, .46), (1.05, .34), (.80, .30), (.68, .12), (.52, -.08), (.46, -.45), (.32, -.45), (.28, -.18), (-.20, -.18), (-.24, -.45), (-.38, -.45), (-.42, -.12), (-.75, -.12)]
        line(body, 4, .035, True), line(ring(.86, .43, .02, m=7), 0)
        for x, y in ((-.62, .10), (-.38, .23), (-.12, .28), (.14, .28), (.36, .24)):
            line([(x - .10, y), (x, y + .17), (x + .10, y)], 6)
        text("RAAAR", 1.0, .78, .20, 1), line([(-1.2, -.5), (1.1, -.48)], 3)
    elif n == 6:
        for q, (x, y) in enumerate(((-.7, .1), (.1, .3), (.8, -.1))):
            for i in (-1, 1):
                line([(x + i * .11, y - .33), (x + i * .11, y + .33)], 0), line([(x - .33, y + i * .11), (x + .33, y + i * .11)], 0)
            for i, c in enumerate(("XOXOXXO O", "XX OO X O", "OXOXXOXOX")[q]):
                u, v = x + (i % 3 - 1) * .22, y + (1 - i // 3) * .22
                if c == "X":
                    line([(u - .07, v - .07), (u + .07, v + .07)], 1), line([(u + .07, v - .07), (u - .07, v + .07)], 1)
                elif c == "O":
                    line(ring(u, v, .075, m=12), 2)
    elif n == 7:
        text("HAPPY", 0, .42, .28, 1), text("BIRTHDAY", 0, .08, .28, 2), text("MILO!", 0, -.28, .30, 3)
        for x, y, c in ((-1.05, .3, 1), (1.05, .35, 4), (-1.2, -.1, 5), (1.22, 0, 6)):
            line(ring(x, y, .13, .16), c), line([(x, y - .16), (x + .04, y - .35), (x - .02, y - .52)], 0, .014)
    elif n == 8:
        a = np.linspace(0, 3.2 * TAU, 60)
        line(np.column_stack([.1 + (.05 + .032 * a) * np.cos(a) * .7, .1 + (.05 + .032 * a) * np.sin(a) * .7]), 5, .035), line([(-.75, -.38), (.70, -.40), (.92, -.22), (.95, .05), (.78, .02), (.70, -.18), (.45, -.22)], 4, .035), line([(.82, .05), (.76, .24)], 4), line([(.93, .06), (.99, .25)], 4)
        for x, y in ((-.95, .45), (.75, .62), (-.70, .75)):
            line([(x + .13 * (1 if i % 2 == 0 else .45) * math.sin(i * TAU / 10), y + .13 * (1 if i % 2 == 0 else .45) * math.cos(i * TAU / 10)) for i in range(10)], 3, closed=True)
    elif n == 9:
        for i, x in enumerate((-1.0, -.6, -.2, .2, .6, 1.0)):
            flower(x, .28 + .1 * math.sin(i * 2.3), .085, (1, 5, 6, 2, 3, 1)[i])
        text("be kind", 0, -.34, .30, 0)
    elif n == 10:      # a road for toy cars
        P = [(-1.5, -.3), (-1.0, -.35), (-.6, .0), (-.2, .4), (.3, .35), (.5, -.1), (.9, -.4), (1.4, -.2)]
        P = np.array(P)
        s = np.linspace(0, 7, 60)
        Q = np.column_stack([np.interp(s, range(8), P[:, i]) for i in (0, 1)])
        Q = np.column_stack([np.convolve(np.pad(Q[:, i], 6, "edge"), np.ones(13) / 13, "valid") for i in (0, 1)])
        T = np.gradient(Q, axis=0)
        N = np.column_stack([-T[:, 1], T[:, 0]]) / np.linalg.norm(T, axis=1, keepdims=True)
        line(Q + N * .13, 0), line(Q - N * .13, 0)
        for i in range(2, 58, 6):
            line(Q[i:i + 4], 3, .018)
        line([(-.95, .15), (-.65, .15), (-.65, .4), (-.95, .4)], 1, closed=True), text("SHOP", -.8, .27, .09, 2), text("STOP", .92, .12, .11, 1), line(ring(.92, .12, .16, m=9), 1)
    else:
        line([(-.75, 0), *ring(0, 0, .62, .34, math.pi, 0, 14), (.62, 0), *ring(0, 0, .62, .34, 0, -math.pi, 14)], 2, .035), line([(-.60, 0), (-.95, .28), (-.90, 0), (-.95, -.28)], 2, .035, True), line(ring(.38, .10, .05, m=9), 0), line(ring(.58, -.08, .10, .06, 2.2, 4.4, 7), 1)
        for x in (-.3, -.1, .1):
            line(ring(x, 0, .12, .16, -1.2, 1.2, 8), 6)
        for i, (x, y) in enumerate(((.80, .25), (.92, .42), (.84, .60))):
            line(ring(x, y, .04 + .02 * i, m=9), 2, .016)


@kind("lemonade_stand", 4, {}, "stall", scale=(1, 1), budget=7500, coarse=700)
def lemonade_stand(k):
    """business on a residential street: 0 a table of crates, 1 a real little stall with a striped roof, 2 a folding table with cookies, 3 what grew too much in the garden, for nothing"""
    n = k.n
    top = .62
    if n == 1:
        for s in (-1, 1):
            k.box((s * .48, .16, .86), (.035, .035, 1.72), OAK.but(tint="#d9c39a"), .002, grain=2), k.box((s * .48, -.14, .80), (.035, .035, 1.60), OAK.but(tint="#d9c39a"), .002, grain=2)
        for i in range(8):
            k.grid(lambda u, v, i=i: ((i + u) / 8 * 1.14 - .57, .26 - v * .62, 1.76 - .10 * v - .05 * v ** 3), 1, 6, Mat("canvas", "#e8c83a" if i % 2 else "#f1ece0", .85, wear=0, dirt=.2), thick=.003)
        for i in range(5):
            k.box((0, -.17, .10 + i * .115), (1.0, .018, .105), Mat("wood_paint", "#e9e4d6", .7, wear=.4, dirt=.3), .002, (4, 1, 1), grain=0)
    elif n == 0:
        for x in (-.30, .30):
            for z in (.0, .30):
                with k.at(x, 0, z + .001, rz=k.u(-4, 4)):
                    for q in range(3):
                        k.box((0, -.165, .055 + q * .092), (.44, .012, .080), OAK.but(tint="#c2a274"), .0015, grain=0), k.box((0, .165, .055 + q * .092), (.44, .012, .080), OAK.but(tint="#b89868"), .0015, grain=0)
                    for s in (-1, 1):
                        k.box((s * .22, 0, .145), (.012, .33, .27), OAK.but(tint="#b89868"), .0015, grain=1)
    else:
        for s in (-1, 1):
            for t in (-1, 1):
                k.tube([(s * .46, t * .20, 0), (s * .44, t * .18, top - .02)], .012, Mat("steel", "#8c8f91", .4), 7)
    k.box((0, 0, top), (1.10, .48, .025), OAK.but(tint="#d9c39a") if n < 2 else Mat("plastic_grain", "#e4e1d8", .5, wear=.1), .004, (3, 1, 1), grain=0)
    if n != 1:      # a cloth
        c = k.each(["#f0d24a", "", "#7fb0d0", "#e9e4d6"])
        k.grid(lambda u, v: ((u - .5) * 1.12, np.where(v < .5, .22 - v * .94, -.25 - .012 * np.sin(u * 23)), np.where(v < .5, top + .0145, top + .014 - (v - .5) * .60)), 24, 8, Mat("canvas", c, .85, wear=0, dirt=.15), thick=.002)
    t, s_ = k.each([("LEMONADE", "$1  ice cold"), ("LEMONADE", "2 dollars"), ("COOKIES", "for the school trip"), ("FREE LEMONS", "help yourself")])
    with k.at(0, -.262 if n != 1 else -.182, top - .18 if n != 1 else .38, rx=3):
        k.box((0, 0, 0), (.74, .003, .30), Mat("cardboard", "#c9a878", .9, wear=.1) if n % 2 == 0 else Mat("paper", "#f1ece0", .8, wear=0, dirt=.1), 0), words(k, t, "GochiHand", .13, k.each(["#a8281e", "#23508a", "#1f6a4a", "#d86a1c"]), 0, -.0022, .05, .66, deep=.0006), words(k, s_, "GochiHand", .07, "#1b1b1d", 0, -.0022, -.085, .5, deep=.0006)
    glass = Mat("ceramic", "#e6d060", .06, wear=0, dirt=.02)
    z = top + .016
    if n < 2:
        k.lathe(fillet([(0, z), (.075, z), (.085, z + .06), (.075, z + .20), (.080, z + .24), (0, z + .24)], .006), glass, 20, c=(-.28, .04, 0)), k.tube(spline([(-.20, .04, z + .21), (-.14, .04, z + .19), (-.15, .04, z + .09), (-.20, .04, z + .06)], 5), .008, Mat("ceramic", "#dfe6e4", .1, wear=0), 7)
        for i in range(5):
            k.lathe([(.026, z + i * .018), (.036, z + i * .018 + .09), (.033, z + i * .018 + .09), (.0, z + i * .018 + .08)], Mat("paper", "#e9e4d6" if n else "#d8502c", .6, wear=0), 14, c=(.05, .06, 0))
        for i in range(2):
            k.lathe([(0, z), (.026, z), (.036, z + .09), (.033, z + .09), (.030, z + .075), (0, z + .075)], glass, 14, c=(.18 + .10 * i, -.08, 0))
    if n != 2:
        for i in range(14 if n == 3 else 6):
            r = .034
            x, y, q = ((-.30 + .085 * (i % 5) + .04 * (i // 5 % 2)) if n == 3 else .33 + .07 * (i % 3)), (-.10 + .08 * (i // 5)) if n == 3 else .06 + .07 * (i // 3), z + r * .9
            with k.at(x, y, q, rx=k.u(-90, 90), rz=k.u(0, 360)):
                k.lathe([(0, -r * 1.3), (r * .35, -r * 1.1), (r * .9, -r * .5), (r, 0), (r * .9, r * .5), (r * .35, r * 1.1), (0, r * 1.35)], Mat("plastic_grain", "#e8c62a" if n < 3 or i % 6 else "#b8c43a", .5, wear=0, dirt=.1), 10, sharp=80)
        if n == 3:
            for i in range(3):
                with k.at(.30, -.02 + .02 * i, z + .003 + .002 * i, rz=k.u(-20, 20)):
                    k.box((0, 0, 0), (.20, .30, .002), Mat("paper", "#b08a5a", .9, wear=0), 0)
    else:
        for q, (x, c) in enumerate(((-.30, "#b8803c"), (.02, "#6a4426"), (.33, "#c99a5a"))):
            k.lathe(fillet([(0, z), (.12, z), (.135, z + .012), (.12, z + .010), (0, z + .008)], .002), Mat("ceramic", ["#e9e4d6", "#7fb0d0", "#e8a8b8"][q], .2, wear=0), 24, c=(x, 0, 0))
            for i in range(9):
                a, r = i * 2.4, .035 + .022 * (i % 3)
                k.lathe([(0, 0), (.030, .001), (.032, .008), (0, .013)], Mat("foam", c, .85, wear=0, scale=.4), 9, c=(x + r * math.cos(a), r * math.sin(a), z + .010 + .010 * (i // 4)), sharp=90)
    k.lathe(fillet([(0, z), (.045, z), (.048, z + .11), (.044, z + .11), (.041, z + .01), (0, z + .01)], .002), Mat("ceramic", "#cfdedb", .08, wear=0), 16, c=(.45, .12, 0)), k.box((.45, .12, z + .03), (.05, .03, .035), Mat("paper", "#8fa58a", .8, wear=0), 0)      # the jar with the money
    if n != 3:      # a stool behind it
        k.lathe(fillet([(0, .36), (.15, .36), (.15, .39), (0, .395)], .006), Mat("plastic", k.each(["#c8342c", "#2a78b8", "#4f9a48"]), .45, wear=.2), 18, c=(.1, .52, 0))
        for a in (45, 135, 225, 315):
            k.tube([(.1 + .15 * math.cos(math.radians(a)), .52 + .15 * math.sin(math.radians(a)), 0), (.1 + .10 * math.cos(math.radians(a)), .52 + .10 * math.sin(math.radians(a)), .37)], .012, OAK, 6)


@kind("hand_wash", 3, {}, "site", scale=(1, 1), budget=5500, coarse=520)
def hand_wash(k):
    """the sink on wheels beside portable toilets, with pumps for the feet"""
    c = Mat("plastic_grain", k.each(["#5a6a74", "#2f6a8a", "#8a8f8c"]), .55, wear=.3, dirt=.5, fade=.15)
    k.pillow((0, 0, .47), (.66, .56, .94), c, .05, (4, 4, 6))
    k.pillow((0, 0, 1.24), (.30, .54, .62), c.but(tint=c.tint * .92), .04, (3, 4, 4))
    for s in (-1, 1):
        k.lathe(fillet([(.13, .02), (.15, .01), (.14, 0), (.12, -.04), (0, -.07)], .01), Mat("plastic", "#1d1f20", .3, wear=.1, dirt=.3), 22, c=(s * .20 if False else s * .245, 0, .945), sy=1.25)
        k.tube(spline([(s * .14, 0, 1.08), (s * .22, 0, 1.13), (s * .27, 0, 1.08)], 4), .011, CHROME, 7)
        with k.at(s * .152, 0, 1.33):
            k.box((s * .045, 0, 0), (.09, .20, .20), Mat("plastic", "#e4e6e2", .35, wear=.2, dirt=.3), .012), k.box((s * .05, -.14, -.02), (.08, .07, .13), Mat("plastic", "#2a2c2e", .3, wear=.1), .010)
        k.box((s * .20, -.31, .07), (.16, .10, .03), Mat("rubber", "#1c1d1e", .8), .006), k.tube([(s * .20, -.27, .08), (s * .20, -.27, .20)], .012, CHROME, 6)
        k.box((s * .20, -.285, .52), (.02, .002, .3), Mat("film", "#a8b8b8", .2, wear=0), 0)
    with k.at(0, -.2835, .70):
        k.box((0, 0, 0), (.30, .002, .16), Mat("paper", "#f1efe8", .5, wear=.2, dirt=.2), 0), words(k, "WASH", "ArchivoBlack", .055, "#23508a", 0, -.0014, .03, .24, deep=.0005), words(k, "YOUR HANDS", "ArchivoBlack", .03, "#23508a", 0, -.0014, -.035, .24, deep=.0005)
    if k.n == 1:
        for i in range(4):
            with k.at(.42 + .05 * i, -.12 + .09 * (i % 2), .012, rz=k.u(0, 90)):
                k.pillow((0, 0, .012), (.10, .08, .03), Mat("paper", "#e6e2d6", .9, wear=0, dirt=.3), .01, (3, 3, 1), .0, .01)
