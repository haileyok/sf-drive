"""Bars before windows, and what people sell, play and leave on the sidewalk: goods on a cloth, prints on a rack, pianos for everybody, a cat asleep."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import book
from recipes_bulk import _shoe

BLACK = Mat("paint", "#1a1b1d", .5, wear=.55, dirt=.5)
STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)

# width and height of the opening each look of window_bars is made for; src/buildings/dev/fixtures.ts takes the nearest
BARS = [(.92, 1.72), (1.12, 1.68), (1.92, 1.66), (.92, .92)]


@kind("window_bars", 12, {"wall_low": 1}, "bars", scale=(1, 1), budget=2600, coarse=260, mount=(.3, 1.6), back=True)
def window_bars(k):
    """a grating before a window of the ground floor; looks 0-3 plain bars, 4-7 bellied with scrolls, 8-11 squares of the fifties; the four of each are for the openings in BARS. The origin is the middle of the lower edge"""
    W, H = BARS[k.n % 4]
    st = k.n // 4
    m = Mat("paint", ["#1b1c1e", "#e4e0d6", "#1b1c1e", "#3a2d24", "#1b1c1e", "#1b1c1e", "#e4e0d6", "#1b1c1e", "#d9d4c6", "#2a3a34", "#1b1c1e", "#e4e0d6"][k.n], .5, wear=.5, dirt=.55)
    w, d = W + .10, .085
    frame = lambda z, y=-d: k.box((0, y, z), (w, .012, .032), m, .001)  # noqa: E731
    r = .0068
    n = max(3, round(w / .118))
    xs = np.linspace(-w / 2 + .012, w / 2 - .012, n + 1)
    lo, hi = -.03, H + .03
    if st == 0:
        for z in (lo + .10, hi - .10, *((H * .5,) if H > 1.2 else ())):
            frame(z)
        for x in xs:
            k.tube([(x, -d - .002, lo), (x, -d - .002, hi)], r, m, 7 if not k.lod else 4, least=4)
    elif st == 1:
        belly = lambda z: -d - .15 * math.sin(math.pi * np.clip((z - lo) / (hi - lo) * 1.55, 0, 1)) ** 1.4 if H > 1.2 else -d - .07 * math.sin(math.pi * (z - lo) / (hi - lo))  # noqa: E731
        zs = np.linspace(lo, hi, 12 if not k.lod else 6)
        for x in xs:
            k.tube([(x, belly(z), z) for z in zs], r, m, 7 if not k.lod else 4, simplify=False, least=4)
        for z in (lo + .015, hi - .015):
            frame(z, belly(z))
        z = lo + (hi - lo) * .66
        k.box((0, belly(z) + .002, z), (w, .012, .028), m, .001)
        for i in range(n):  # scrolls between the bars, above the middle
            x = (xs[i] + xs[i + 1]) / 2
            zz, y = z + .10, belly(z + .1)
            for s in (-1, 1):
                k.tube([(x + s * (.026 - .020 * t) * math.cos(t * 7) - s * .004, y, zz + .055 * (1 - t) * (1 if s > 0 else 1) - .03 + (.026 - .020 * t) * math.sin(t * 7)) for t in np.linspace(0, 1, 11)], .0042, m, 5, detail=True)
    else:
        a = w / max(2, round(w / .27))
        q = max(2, round((hi - lo) / .27))
        b = (hi - lo) / q
        for i in range(round(w / a) + 1):
            k.box((-w / 2 + i * a, -d, (lo + hi) / 2), (.014, .014, hi - lo), m, .001)
        for j in range(q + 1):
            k.box((0, -d, lo + j * b), (w, .014, .014), m, .001)
        for i in range(round(w / a)):
            for j in range(q):
                if (i + j) % 2 == 0:
                    c = np.array([-w / 2 + (i + .5) * a, -d, lo + (j + .5) * b])
                    e = .30
                    P = [c + [-a * e, 0, 0], c + [0, 0, -b * e], c + [a * e, 0, 0], c + [0, 0, b * e]]
                    k.tube(P, .0055, m, 5 if not k.lod else 4, closed=True, least=4)
                    for u, v in (((-a / 2, 0, 0), P[0] - c), ((a / 2, 0, 0), P[2] - c), ((0, 0, -b / 2), P[1] - c), ((0, 0, b / 2), P[3] - c)):
                        k.tube([c + u, c + v], .0045, m, 4, detail=True)
    for s in (-1, 1):  # into the wall
        for z in (lo + .10, hi - .10):
            k.box((s * (w / 2 - .012), -d / 2 + .012, z), (.030, d + .03, .012), m, .001)


def cloth(k, W, D, c, c2=None, seed=0):
    """a cloth on the pavement; gives the height at a place"""
    def z(x, y):
        P = np.column_stack([x, y, 0 * x])
        e = np.clip(np.maximum(np.abs(x) / (W / 2), np.abs(y) / (D / 2)) * 6 - 5, 0, 1)
        return .006 + .006 * vnoise(P, .4, seed) + e * .022 * vnoise(P, .14, seed + 4)

    def f(u, v):
        x, y = (u - .5) * W, (v - .5) * D
        return np.column_stack([x + .03 * np.sin(y * 4 + seed), y + .025 * np.sin(x * 3.1 + seed), z(x, y)])
    a, b = lin(c), lin(c2 or c)
    tint = (lambda u, v: np.where((((v * D / .07).astype(int) % 5) == 0)[:, None], b, a)) if c2 else None
    k.grid(f, 26, 18, Mat("fleece", c, .95, wear=0, dirt=.35), tint=tint, solid=True)
    return lambda x, y: float(z(np.array([x]), np.array([y]))[0]) + .003


@kind("vendor_blanket", 8, {"market": 2}, "for sale", scale=(1, 1), budget=8000, coarse=900)
def vendor_blanket(k):
    """what somebody sells on a cloth on the sidewalk: 0 shoes, 1 cables and phones, 2 toys, 3 books and records, 4 clothes, 5 sunglasses and rings, 6 pots and cups, 7 tools"""
    W, D = k.each([(2.0, 1.2), (1.7, 1.1), (1.9, 1.3), (2.0, 1.2), (2.1, 1.3), (1.5, 1.0), (1.8, 1.2), (1.8, 1.1)])
    c, c2 = k.each([("#2a3a5a", None), ("#6a6a66", None), ("#a8322c", "#ece6da"), ("#26282b", None), ("#8a7a5a", "#5a3a2a"), ("#1c1d22", None), ("#3f6a5a", "#cfc8a8"), ("#3a5f8a", None)])
    at = cloth(k, W, D, c, c2, k.n * 5 + 2)
    grid = lambda nx, ny, m=.18: [((i + .5) / nx * (W - 2 * m) - W / 2 + m, (j + .5) / ny * (D - 2 * m) - D / 2 + m) for j in range(ny) for i in range(nx)]  # noqa: E731
    if k.n == 0:
        cols = "#e9e5da #1d1e21 #9a2f28 #3a5a7a #c9b48c #5a6b4a #e3a9b8 #d8a52a #2a2b2e #6a4a30".split()
        for i, (x, y) in enumerate(grid(5, 2)):
            for s in (-1, 1):
                with k.at(x + s * .055, y, at(x, y), 0, 0, k.u(-6, 6)):
                    _shoe(k, Mat("canvas", cols[i], .9, wear=.1, dirt=.35, scale=.4), i * 3 + s, sole="#e9e5da" if i % 3 else "#26282b", high=i % 4 == 1)
    elif k.n == 1:
        for i, (x, y) in enumerate(grid(6, 4)):
            z = at(x, y)
            col = k.pick("#1b1c1e #e4e2dc #2f5a8a #c8432c #d8d4c8 #26282b #5a8a5a")
            if i % 4 == 0:  # a coil of cable
                k.tube([(x + .055 * math.cos(t) * (1 - .1 * (t // TAU)), y + .055 * math.sin(t), z + .004 + .0016 * t / TAU * 2) for t in np.linspace(0, TAU * 2.6, 34)], .0028, Mat("rubber", col, .6, wear=0, dirt=.2), 5)
                k.box((x + .07, y, z + .006), (.02, .012, .008), STEEL, .001)
            elif i % 4 == 1:
                k.box((x, y, z + .005), (.074, .150, .009), Mat("plastic", col, .3, wear=.4, dirt=.2), .004), k.box((x, y, z + .0098), (.066, .138, .0008), Mat("ceramic", "#0c0f12", .06, wear=0, dirt=.2), 0)
            elif i % 4 == 2:
                k.box((x, y, z + .02), (.05, .05, .035), Mat("plastic", col, .4, wear=.2, dirt=.2), .006)
                for s in (-1, 1):
                    k.box((x + s * .008, y - .032, z + .024), (.0015, .018, .006), STEEL, 0, detail=True)
            else:  # headphones
                k.tube([(x + .075 * math.cos(t), y + .085 * math.sin(t), z + .012) for t in np.linspace(-.4, math.pi + .4, 15)], .007, Mat("plastic", col, .4, wear=.2), 7)
                for s in (-1, 1):
                    k.lathe(fillet([(0, 0), (.036, 0), (.036, .028), (0, .028)], .008), Mat("leather", "#1c1c1e", .6), 14, c=(x + s * .072, y - .035, z))
    elif k.n == 2:
        cols = "#d8322c #f0b41c #2f7fc0 #4a9a4a #e8702c #7a4ab0 #ee7ab0 #e9e5da".split()
        for i, (x, y) in enumerate(grid(6, 3)):
            z, m = at(x, y), Mat("plastic", cols[(i * 3) % 8], .35, wear=.3, dirt=.2)
            q = i % 6
            with k.at(x, y, z, rz=k.u(-30, 30)):
                if q == 0:  # a truck
                    k.box((.02, 0, .055), (.16, .075, .05), m, .008), k.box((-.075, 0, .07), (.05, .075, .08), Mat("plastic", cols[(i + 4) % 8], .35), .01)
                    for xx in (-.07, .07):
                        for s in (-1, 1):
                            with k.at(xx, s * .04, .022, rx=90):
                                k.lathe(fillet([(0, -.01), (.022, -.01), (.022, .01), (0, .01)], .003), BLACK, 12)
                elif q == 1:  # a bear
                    f = Mat("fleece", k.pick("#b8865a #e4d8c4 #6a4a34"), .95, wear=0, dirt=.2)
                    for p, r in (((0, 0, .06), .058), ((0, -.005, .145), .046), ((-.035, 0, .185), .017), ((.035, 0, .185), .017), ((-.045, -.045, .022), .024), ((.045, -.045, .022), .024), ((-.062, -.02, .085), .020), ((.062, -.02, .085), .020)):
                        k.lathe([(r * math.cos(t), r * math.sin(t)) for t in np.linspace(-1.5, 1.5, 8)], f, 12, c=p, sharp=120)
                    for s in (-1, 1):
                        k.lathe([(.005 * math.cos(t), .005 * math.sin(t)) for t in np.linspace(-1.5, 1.5, 4)], BLACK, 6, c=(s * .016, -.050, .153), detail=True)
                elif q == 2:  # blocks
                    for a, b, h in ((0, 0, 0), (.055, .012, 0), (.022, .006, .046)):
                        k.box((a - .02, b, h + .023), (.045, .045, .045), Mat("wood_paint", cols[(i + int(a * 100) + int(h * 60)) % 8], .5, wear=.3), .003)
                elif q == 3:  # a ball
                    k.lathe([(.062 * math.cos(t), .062 + .062 * math.sin(t)) for t in np.linspace(-1.55, 1.55, 14)], m, 22, sharp=120)
                elif q == 4:  # a dinosaur
                    k.tube(spline([(-.13, 0, .03), (-.07, 0, .06), (0, 0, .075), (.05, 0, .10), (.075, 0, .145), (.11, 0, .15)], 4), np.interp(np.linspace(0, 1, 21), [0, .25, .5, .7, .85, 1], [.004, .022, .036, .024, .016, .012]), m, 12, simplify=False)
                    for a in (-.03, .03):
                        for s in (-1, 1):
                            k.tube([(a, s * .024, .06), (a + .005, s * .03, .0)], [.014, .011], m, 7)
                else:  # rings on a post
                    k.lathe([(0, 0), (.055, 0), (.055, .012), (0, .014)], Mat("wood", "#c9a672", .6), 18)
                    for j in range(5):
                        R = .05 - j * .007
                        k.tube([(R * math.cos(t), R * math.sin(t), .026 + j * .022) for t in np.linspace(0, TAU, 17)[:-1]], .0115, Mat("plastic", cols[j], .35), 8, closed=True)
    elif k.n == 3:
        for i, (x, y) in enumerate(grid(6, 3)):
            z = at(x, y)
            if i % 6 in (4, 5):
                for j in range(2 if i > 6 else 1):
                    a = k.u(-6, 6)
                    k.box((x, y, z + .003 + j * .006), (.31, .31, .0045), Mat("paper", k.pick("#c8432c #2f5a6a #d8b43c #1c1d20 #7a4a6a"), .5, wear=.3), 0, rot=a)
                    k.decal(f"record_{(i + j * 3) % 10}", (x, y, z + .0055 + j * .006), (0, 0, 1), (0, 1, 0), w=.305, flat=True)
            else:
                for j in range(1 + (i % 3 == 0) * 2):
                    book(k, i * 5 + j, .135 + .02 * (i % 2), .205 + .02 * (j % 2), .018 + .01 * (i % 3), x, y, z + j * .032, k.u(-9, 9))
    elif k.n == 4:
        cols = "#2c3e55 #7a3a36 #c9c2b2 #4a5a48 #1d1e21 #a5763a #6a6f78 #e3a9b8 #d8b43c #3f5a4e #8a4a6a #e9e5da".split()
        for i, (x, y) in enumerate(grid(6, 2)):
            z = at(x, y)
            for j in range(1 + int(k.r.integers(0, 3))):
                m = Mat("fleece" if (i + j) % 2 else "canvas", cols[(i * 5 + j * 3) % 12], .95, wear=0, dirt=.2)
                k.pillow((x + k.u(-.01, .01), y + k.u(-.01, .01), z + .017 + j * .034), (.25, .32, .034), m, .015, (5, 6, 2), .006, .006)
    elif k.n == 5:
        k.box((0, .16, at(0, .16) + .02), (1.1, .42, .035), Mat("fleece", "#3a1c2a", .95, wear=0), .01, (3, 2, 1))
        for i in range(12):  # sunglasses on the board
            x, y, z = (i % 6 - 2.5) * .17, .27 - (i // 6) * .2, at(0, .16) + .038
            m = Mat("plastic", k.pick("#1b1c1e #6a3a22 #c8432c #e4e0d6 #2f5a8a #d8a52a"), .3, wear=.1)
            for s in (-1, 1):
                q = np.array([(s * .034 + .027 * math.cos(t), .020 * math.sin(t) + .012) for t in np.linspace(0, TAU, 15)[:-1]])
                with k.at(x, y, z, rx=78):
                    k.prism(q, 0, .002, Mat("ceramic", k.pick("#14171a #2a2018 #1c2a3a"), .06, wear=0), 0), k.tube([(a, b, .001) for a, b in q], .0022, m, 5, closed=True)
                k.tube([(x + s * .062, y, z + .014), (x + s * .060, y + .06, z + .012), (x + s * .056, y + .12, z + .003)], .0022, m, 5, detail=True)
        for i, (x, y) in enumerate([((j % 9 - 4) * .14, -.18 - (j // 9) * .13) for j in range(18)]):  # rings, chains, bracelets
            z, g = at(x, y), Mat("steel", k.pick("#d8b45a #c9cccc #b87a4a"), .22, wear=.1)
            R = (.011, .030, .042)[i % 3]
            k.tube([(x + R * math.cos(t), y + R * math.sin(t), z + .003) for t in np.linspace(0, TAU, 15)[:-1]], (.0018, .0035, .0016)[i % 3], g, 6, closed=True)
            if i % 3 != 1:
                k.lathe([(0, 0), (.0045, .002), (0, .007)], Mat("ceramic", k.pick("#2f9a8a #c8322c #2f5ac0 #e4e0d6"), .1), 7, c=(x, y - R, z + .003))
    elif k.n == 6:
        for i, (x, y) in enumerate(grid(5, 3)):
            z, q = at(x, y), i % 5
            g = Mat("ceramic", k.pick("#e9e5da #3a5f8a #c8622a #4a6a4a #d8b43c #2a2c2f"), .2, wear=.1, dirt=.2)
            with k.at(x, y, z, rz=k.u(0, 360)):
                if q == 0:  # a pan
                    k.lathe(fillet([(0, 0), (.115, 0), (.135, .055), (.130, .055), (.110, .006), (0, .006)], .004), Mat("paint", "#1d1e20", .5, wear=.4), 26), k.beam((.13, 0, .045), (.31, 0, .06), .028, .012, BLACK, bev=.004)
                elif q == 1:  # cups
                    for j in range(3):
                        a = j * 2.1
                        with k.at(.055 * math.cos(a), .055 * math.sin(a)):
                            k.lathe(fillet([(0, 0), (.032, 0), (.040, .09), (.036, .09), (.029, .008), (0, .008)], .003), g, 18), k.tube([(.036 + .024 * math.sin(t), 0, .045 + .026 * math.cos(t)) for t in np.linspace(0, math.pi, 9)], .0045, g, 6)
                elif q == 2:  # plates in a pile
                    for j in range(5):
                        k.lathe([(0, .003), (.07, .003), (.115, .014), (.115, .018), (.07, .008), (0, .008)], g if j % 2 else g.but(tint=lin("#e9e5da")), 26, c=(0, 0, j * .0085))
                elif q == 3:  # a pot with a lid
                    s = Mat("steel", "#b9bcbc", .25, wear=.4, dirt=.25)
                    k.lathe(fillet([(0, 0), (.10, 0), (.10, .12), (.106, .122), (0, .15)], .006), s, 26), k.lathe([(0, .15), (.016, .152), (.018, .172), (0, .176)], BLACK, 12)
                    for e in (-1, 1):
                        k.tube([(e * .10, -.03, .10), (e * .135, -.025, .10), (e * .135, .025, .10), (e * .10, .03, .10)], .005, s, 6)
                else:  # a vase
                    k.lathe([(0, 0), (.04, 0), (.07, .07), (.055, .14), (.025, .19), (.034, .215), (.028, .215), (.020, .19), (0, .18)], g, 22, sharp=80)
    else:
        for i, (x, y) in enumerate(grid(8, 2)):
            z, h = at(x, y) + .012, Mat("plastic", k.pick("#c8322c #d8a52a #2f5a8a #1c1d20 #3f7a4a"), .5, wear=.4, dirt=.4)
            with k.at(x, y, z, rz=90 + k.u(-7, 7)):
                q = i % 5
                if q == 0:  # hammer
                    k.tube([(-.15, 0, 0), (.12, 0, 0)], .012, Mat("wood", "#b8894f", .7, wear=.4, dirt=.4), 8), k.box((.135, 0, .0), (.03, .11, .026), STEEL.but(wear=.6, dirt=.6), .005)
                elif q == 1:  # spanner
                    k.box((0, 0, -.004), (.20, .018, .006), STEEL, .002)
                    for s in (-1, 1):
                        k.lathe([(.010, -.004), (.019, -.004), (.019, .004), (.010, .004)], STEEL, 12, c=(s * .105, 0, -.004))
                elif q == 2:  # drill
                    k.box((0, 0, .018), (.17, .055, .058), h, .012)
                    k.box((-.04, -.085, .012), (.045, .13, .04), BLACK, .008), k.tube([(.085, 0, .018), (.12, 0, .018)], .014, BLACK, 10), k.tube([(.12, 0, .018), (.19, 0, .018)], .003, STEEL, 6)
                elif q == 3:  # screwdrivers
                    for j in (-1, 0, 1):
                        k.tube([(-.11, j * .032, 0), (-.02, j * .032, 0)], .012, h, 8), k.tube([(-.02, j * .032, 0), (.09, j * .032, 0)], .0032, STEEL, 6)
                else:  # pliers
                    for s in (-1, 1):
                        k.tube(spline([(-.13, s * .030, 0), (-.05, s * .020, 0), (0, 0, 0)], 4), .007, h, 7), k.beam((0, 0, 0), (.065, -s * .006, 0), .012, .010, STEEL, bev=.002)
    # a card with the price, and a crate to sit on
    if k.n in (0, 3, 4, 7):
        with k.at(W / 2 - .16, -D / 2 + .08, at(W / 2 - .16, -D / 2 + .08), rx=-62):
            k.box((0, 0, .07), (.20, .003, .13), Mat("cardboard", "#b08a58", .9, wear=0, dirt=.2), 0)
            with k.at(0, -.002, .075, rx=90):
                k.letters(["$10 A PAIR", "", "", "3 FOR $5", "$5 EACH", "", "", "ASK ME"][k.n], "PermanentMarker", .032, .0006, Mat("paint", "#1b1b1b", .6, wear=0), width=.18)


@kind("sleeping_cat", 7, {"stoop": 3, "balcony": 2, "yard": 1, "window_sill": 3}, "animals", scale=(.95, 1.08), budget=5200, coarse=420)
def sleeping_cat(k):
    """a cat curled up in the sun: 0 grey tabby, 1 black, 2 ginger, 3 white with patches, 4 tortoiseshell, 5 cream, 6 grey"""
    base, dark, pale = [lin(c) for c in k.each([("#8a7f70", "#3a332c", "#c9c0b0"), ("#1c1b1c", "#141314", "#2a282a"), ("#c4803e", "#8f5222", "#ecd8bc"), ("#e4dfd4", "#3a3836", "#f2eee6"), ("#3a2c24", "#b0682c", "#d8c8b0"), ("#d9c09a", "#b8946a", "#f0e4cf"), ("#6f7276", "#54575c", "#a9acaf")])]
    fur = Mat("straw", "#ffffff", .8, wear=0, dirt=.05, var=.02, scale=.5, dust=0)      # short hair

    def coat(P, along):
        """colour of the fur: stripes across the body, patches, a pale belly"""
        n = vnoise(P, .05, k.n + 3)
        if k.n in (0, 2):
            s = np.clip(np.sin(along * 62 + n * 3) * 2.2 - .5, 0, 1)
        elif k.n in (3, 4):
            s = (vnoise(P, .11, k.n * 7) > (.58 if k.n == 3 else .5)).astype(float)
        else:
            s = n * .5
        c = base * (1 - s[:, None]) + dark * s[:, None]
        w = np.clip(.030 - P[:, 2], 0, .03)[:, None] / .03
        return (c * (1 - w * .7) + pale * w * .7) * (.86 + .28 * n[:, None])
    # the body is a thick ring that does not close: hips, back, shoulders
    a0, a1, R = -1.15, 2.85, .106
    t = np.linspace(0, 1, 20 if not k.lod else 11)
    ang = a0 + (a1 - a0) * t
    rad = np.interp(t, [0, .1, .28, .55, .8, .93, 1], [.026, .058, .072, .066, .062, .050, .032])
    C = np.column_stack([R * np.cos(ang) * 1.18, R * np.sin(ang), rad * .86])
    m = 16 if not k.lod else 9
    V, along = [], []
    for i, (c, r) in enumerate(zip(C, rad)):
        o = np.array([math.cos(ang[i]), math.sin(ang[i]), 0])
        for q in range(m):
            b = q / m * TAU
            p = c + o * math.cos(b) * r * 1.02 + np.array([0, 0, math.sin(b) * r * .92])
            p[2] = max(p[2], .001)
            V.append(p)
            along.append(t[i])
    V, along = np.array(V), np.array(along)
    V += (vnoise(V, .03, 5)[:, None] - .5) * .005 * [1, 1, 0]
    F = [[i * m + q, i * m + (q + 1) % m, (i + 1) * m + (q + 1) % m, (i + 1) * m + q] for i in range(len(t) - 1) for q in range(m)] + [list(range(m))[::-1], [(len(t) - 1) * m + q for q in range(m)]]
    uv = [((q + e) / m * .40, t[i + d] * .46) for i in range(len(t) - 1) for q in range(m) for e, d in ((0, 0), (1, 0), (1, 1), (0, 1))]
    uv += [(.05 * math.cos(q / m * TAU), .05 * math.sin(q / m * TAU)) for _ in (0, 1) for q in range(m)]
    k.add(V, F, fur, uv=uv, sharp=180, tint=lambda P: coat(P, along))      # the hair runs along the back
    # belly in the middle, so that no hole is left
    ball = lambda c, r, mt=None, n=12, flat=1.0, al=None: k.lathe([(r * math.cos(u), r * math.sin(u) * flat) for u in np.linspace(-math.pi / 2, math.pi / 2, 9)], fur, n, c=c, sharp=180, tint=mt or (lambda P: coat(P + np.array(c), P[:, 0] * 3 + .3)))  # noqa: E731
    ball((.02, .0, .045), .075, flat=.62)
    # the head lies on the hind paws
    h = np.array([.052, -.112, .050])
    face = lambda P: np.where((P[:, 1:2] < -.030) & (P[:, 2:3] < .004), pale, coat(P + h, P[:, 1] * 2.4))  # noqa: E731
    with k.at(*h, rz=52):
        k.lathe([(.047 * math.cos(u), .043 * math.sin(u)) for u in np.linspace(-math.pi / 2, math.pi / 2, 11)], fur, 18, sharp=180, tint=face)
        k.lathe([(.022 * math.cos(u), .018 * math.sin(u)) for u in np.linspace(-math.pi / 2, math.pi / 2, 7)], fur, 12, c=(0, -.036, -.010), sharp=180, tint=lambda P: np.repeat(pale[None], len(P), 0))
        k.lathe([(0, -.004), (.005, 0), (0, .004)], Mat("rubber", "#b8746a" if k.n not in (1, 6) else "#2a2426", .6), 7, c=(0, -.058, -.004), detail=True)
        for s in (-1, 1):
            q = np.array([(s * .012, .004, .034), (s * .044, .004, .018), (s * .036, -.002, .066), (s * .028, .014, .026)])
            k.add(q, [[0, 1, 2], [1, 3, 2], [3, 0, 2]] if s > 0 else [[1, 0, 2], [3, 1, 2], [0, 3, 2]], fur, sharp=60, solid=False, tint=lambda P: np.repeat((base * .8)[None], len(P), 0))
            k.add(q * [.82, 1, .94] + [s * .006, -.003, .001], [[0, 1, 2]] if s > 0 else [[1, 0, 2]], fur, solid=False, tint=lambda P: np.repeat(lin("#b88a7c")[None], len(P), 0))
            k.tube(spline([(s * .012, -.0445, .006), (s * .020, -.0435, .0025), (s * .029, -.0375, .006)], 3), .0011, BLACK, 4, detail=True)      # the eyes are shut
            for j in range(3):
                k.tube([(s * .016, -.050, -.008), (s * (.060 + .006 * j), -.050 - .004 * j, -.014 + .009 * j)], .0003, Mat("straw", "#efeae0", .6), 3, detail=True)
    # tail round the front, paws under the chin
    T = spline([(.055, -.080, .030), (.128, -.075, .022), (.150, .0, .020), (.120, .085, .019), (.045, .118, .018)][::1], 6)
    k.tube(T, np.linspace(.020, .013, len(T)), fur, 10, simplify=False, sharp=180, tint=lambda P: coat(P, np.arange(len(P)) / len(P) * 1.8))
    for p, q in (((-.02, -.10, .022), (.03, -.158, .014)), ((.0, -.075, .02), (.066, -.150, .013))):
        k.tube(spline([p, (np.array(p) + q) / 2 + [0, 0, .004], q], 4), .0155, fur, 9, sharp=180, tint=lambda P: np.repeat((pale if k.n in (0, 2, 3) else base)[None], len(P), 0))


@kind("street_piano", 4, {"park": 1}, "music", scale=(1, 1), budget=7500, coarse=700)
def street_piano(k):
    """an old upright piano that somebody has painted, for whoever wants to play; keys at -y"""
    a, b, c = [lin(q) for q in k.each([("#2f9ab0", "#f0b43c", "#e8584a"), ("#e85a8a", "#f4e9d0", "#3a5fb0"), ("#f0c22c", "#2a8a5a", "#e8582c"), ("#3a2f6a", "#e8e0d0", "#e0a02c")])]
    W, D, H = 1.48, .30, 1.26

    m = Mat("wood_paint", "#ffffff", .5, wear=.25, dirt=.3)
    k.box((0, .15, H / 2), (W, D, H), Mat("wood_paint", a * .9, .5, wear=.4, dirt=.35), .008, (3, 1, 3))
    hw, y, hills = W * .492, -.004, lambda x: np.sin(x * 9 + 1) * .07  # noqa: E731
    strip = lambda lo, hi, col, nu, x0=-hw, x1=hw: k.grid(lambda u, v: np.column_stack([x0 + (x1 - x0) * u, 0 * u + y, lo(x0 + (x1 - x0) * u) * (1 - v) + hi(x0 + (x1 - x0) * u) * v]), nu, 1, m.but(tint=col), solid=False)  # noqa: E731
    for z0, z1 in ((.10, .60), (.78, 1.24)):                                           # what is painted on the lower and the upper panel
        inside = lambda f, z0=z0, z1=z1: (lambda x: np.clip(f(x), z0, z1))  # noqa: E731
        if k.n == 0:  # waves
            for q in range(12):
                z = z0 - .10 + q * .058
                strip(inside(lambda x, z=z: z + .045 * np.sin(x * 6)), inside(lambda x, z=z: z + .036 + .045 * np.sin(x * 6)), [b, c, a * 1.25][q % 3], 24)
        elif k.n == 1:  # dots
            for q in range(3):
                for i in range(9 - q % 2):
                    p = ((i - (8 - q % 2) / 2) * .16, y, z0 + .09 + q * (z1 - z0 - .18) / 2)
                    with k.at(*p, rx=90):
                        k.lathe([(0, 0), (.052, 0), (.052, .0012), (0, .0014)], m.but(tint=c if (i * 5 + q * 3) % 7 == 0 else b), 18, least=9)
        elif k.n == 2:  # rays of a sun
            for q in range(17):
                t0 = .10 + q * (math.pi - .2) / 17
                if q % 2:
                    continue

                def ray(u, v, t0=t0, z0=z0, z1=z1):
                    t = t0 + u * (math.pi - .2) / 17
                    lo, hi = np.maximum(.10, (z0 - .12) / np.sin(t)), np.minimum((z1 - .12) / np.sin(t), hw / np.maximum(1e-3, np.abs(np.cos(t))))
                    d = lo + (np.maximum(hi, lo) - lo) * v
                    return np.column_stack([np.clip(d * np.cos(t), -hw, hw), 0 * u + y, np.clip(.12 + d * np.sin(t), z0, z1)])
                k.grid(ray, 4, 1, m.but(tint=c if q % 4 else b), solid=False)
        else:  # hills under stars
            if z0 < .5:
                strip(lambda x: 0 * x + .10, lambda x: .42 + hills(x), b, 24), strip(lambda x: 0 * x + .101, lambda x: .24 + .05 * np.sin(x * 7 + 3), c, 24)
            else:
                for i in range(15):
                    p, q = ((i * .618 % 1 - .5) * 1.3, .83 + (i * .377 % 1) * .36), .012 + .02 * (i * .73 % 1)
                    star = [(p[0] + (q if j % 2 == 0 else q * .42) * math.cos(j * math.pi / 5 + 1.57), p[1] + (q if j % 2 == 0 else q * .42) * math.sin(j * math.pi / 5 + 1.57)) for j in range(10)]
                    with k.at(0, y, 0, rx=90):
                        k.prism(star, 0, .0012, m.but(tint=c if i % 4 else b), 0)
    k.box((0, .14, H + .015), (W + .05, D + .07, .03), m.but(tint=c), .008, (3, 1, 1))
    k.box((0, -.13, .665), (W, .27, .07), m.but(tint=b), .008, (3, 1, 1)), k.box((0, -.005, .775), (W, .03, .09), m.but(tint=a * .8), .004)
    for s in (-1, 1):
        k.box((s * (W / 2 - .035), -.13, .735), (.07, .27, .10), m.but(tint=c), .012), k.lathe([(.030, .03), (.034, .10), (.022, .16), (.036, .40), (.030, .52), (.044, .60), (.044, .63)], m.but(tint=b), 14, c=(s * (W / 2 - .045), -.21, 0)), k.box((s * (W / 2 - .05), -.05, .03), (.08, .46, .06), m.but(tint=a * .8), .008)
    ivory, eb = Mat("plastic", "#e9e2cf", .3, wear=.1, dirt=.35), Mat("plastic", "#17181a", .3, wear=.2, dirt=.2)
    if not k.lod:
        for i in range(52):
            x = (i - 25.5) * .0252
            miss = k.n == 3 and i in (11, 37)
            k.box((x, -.165 if not miss else -.16, .712 if not miss else .702), (.0238, .15, .022), ivory if not miss else Mat("wood", "#a5834f", .9), .0015)
            if i % 7 in (0, 2, 3, 5, 6) and i < 51:
                k.box((x + .0126, -.140, .729), (.0125, .095, .016), eb, .002)
    else:
        k.box((0, -.165, .712), (52 * .0252, .15, .022), ivory, 0), k.box((0, -.14, .727), (51 * .0252, .06, .010), eb, 0)
    for i in (-1, 0, 1):
        k.box((i * .07, -.05, .045), (.03, .13, .012), Mat("steel", "#c9a85a", .3, wear=.6, dirt=.4), .004)
    with k.at(0, .02, .86, rx=-12):
        k.box((0, 0, .02), (.5, .03, .02), m.but(tint=b), .003)
        k.box((-.08, -.004, .16), (.21, .003, .28), Mat("paper", "#efe9da", .8, wear=0, dirt=.2), 0), k.box((.14, -.004, .16), (.21, .003, .28), Mat("paper", "#f2eee2", .8, wear=0, dirt=.2), 0)
        for j in range(8):
            for x in (-.08, .14):
                k.box((x, -.0062, .06 + j * .028), (.17, .0008, .008), Mat("paper", "#5a5650", .9, wear=0, dirt=0), 0, detail=True)
    if k.n != 2:  # the stool
        with k.at(.1, -.62, 0, rz=8):
            k.box((0, 0, .47), (.62, .32, .04), m.but(tint=c), .01, (2, 1, 1)), k.box((0, 0, .505), (.58, .29, .04), Mat("leather", "#26282b", .6, wear=.4, dirt=.3), .014, (3, 2, 1))
            for s in (-1, 1):
                for t in (-1, 1):
                    k.beam((s * .27, t * .12, 0), (s * .27, t * .12, .45), .045, .045, m.but(tint=a), bev=.004)


@kind("print_rack", 4, {"market": 3, "park": 1}, "for sale", scale=(1, 1), budget=5200, coarse=520)
def print_rack(k):
    """a street artist's folding wall with pictures on it"""
    art = "art_0 art_1 art_2 art_3 art_4 art_5 art_6 art_7".split()
    m = k.each([Mat("wood", "#b08850", .7, wear=.2, dirt=.3), Mat("paint", "#1c1d20", .5), Mat("galv", "#a5a8a8", .5), Mat("wood_paint", "#e4e0d6", .6, wear=.4)])
    n, w, H = k.each([3, 2, 3, 2]), .92, 1.78
    j0 = 0
    for i in range(n):
        s = 1 if i % 2 else -1
        x, y = (i - (n - 1) / 2) * w * .92, .10 * s * 0
        with k.at(x, y, 0, rz=s * 19):
            for e in (-1, 1):
                k.box((e * (w / 2 - .018), 0, H / 2), (.036, .024, H), m, .002, grain=2)
            for z in (.16, H - .02):
                k.box((0, 0, z), (w - .07, .02, .036), m, .002, grain=0)
            if not k.lod:  # wire between them
                for q in range(9):
                    k.tube([(-w / 2 + .03 + q * (w - .06) / 8, 0, .17), (-w / 2 + .03 + q * (w - .06) / 8, 0, H - .03)], .0016, STEEL, 3), k.tube([(-w / 2 + .03, 0, .3 + q * .17), (w / 2 - .03, 0, .3 + q * .17)], .0016, STEEL, 3)
            for f in (-1, 1):
                for r, c in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)):
                    j0 += 1
                    if (j0 * 7 + k.n) % 9 == 0:
                        continue
                    pw, ph = ((.30, .38), (.36, .28), (.33, .42))[(j0 + r) % 3]
                    cx, cz = (c - .5) * .41, .47 + r * .50
                    if f < 0:                                                              # the sheet is as wide as its picture asks, with a margin
                        ph = max(ph, .36)
                        pw = (ph - .05) / 1.28 + .05
                    k.box((cx, f * .020, cz), (pw, .012, ph), Mat("paper", "#f2eee4", .7, wear=0, dirt=.1), .001)
                    k.box((cx, f * .0265, cz), (pw * .8, .0012, ph * .8), Mat("paper", ("#c8622a", "#2f6a8a", "#d8b43c", "#5a7a4a", "#8a3a5a", "#2a3a5a")[j0 % 6], .6, wear=0, dirt=.05), 0)
                    if f < 0:
                        k.decal(art[j0 % 8], (cx, -.0272, cz), (0, -1, 0), w=pw - .05, h=ph - .05, flat=True, off=.0008)
