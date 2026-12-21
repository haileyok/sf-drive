"""What people hang over the rails of their fire escapes: washing, rugs, planters, strings of lamps, flags and banners.
Origin: the top of the rail, in the middle; the rail runs along x, the street is at -y. src/buildings/dev/fixtures.ts, `escapes`, puts them there."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline
from itemparts import sprig
from recipes_plants import _planting

ESC = {"fire_escape": 5}
CLOTH = dict(wear=0, dirt=.1, var=.05, dust=.1, fade=0)


def drape(k, x, W, front, back, m, folds=.022, nf=5.0, tint=None, thick=.004, r=.026, nu=26, nv=16, patch=0):
    """a cloth W wide over the rail, hanging `front` down to the street and `back` behind it, with folds that grow downwards"""
    sd, arc = k.u(0, 99), math.pi * r
    T = front + arc + back

    def sew(x):      # patches sewn together: of the four rows of points on a patch the outer two lie at its seams, so that it has one colour
        return (np.floor(x * patch + 1e-6) + np.clip((x * patch + 1e-6) % 1 * (4 / 3), .004, .996)) / patch

    def fn(u, v):
        if patch and not k.lod:
            u, v = sew(u), sew(v)
        s = v * T
        a = np.clip((s - front) / arc, 0, 1) * math.pi
        z = np.where(s < front, s - front, np.where(s > front + arc, front + arc - s, 0)) + r * np.sin(a)
        d = np.maximum(0, -z)
        q = np.minimum(1.15, (d / .45) ** .8)
        X = (u - .5) * W
        w = folds * q * (np.sin(X * nf * TAU + 1.6 * np.sin(X * 7 + sd) + sd) + .45 * np.sin(X * nf * 2.3 * TAU + sd * 2 + d * 3))
        side = np.where(s < front + arc / 2, -1, 1)
        y = side * r * np.abs(np.cos(a)) + side * np.maximum(w + folds * q, 0) * 1.1
        return np.column_stack([x + X * (1 - folds * 2.2 * q) + .01 * d * np.sin(sd), y, z + .012 * q * np.sin(X * 9 + sd)])
    k.grid(fn, nu, nv, m, thick=thick, sharp=80, solid=True, **({"tint": tint} if tint else {}))


def pegs(k, xs, c="#c9a86a"):
    for x in xs:
        k.box((x, -.034, .0), (.012, .012, .06), Mat("wood", c, .7), .002, detail=True)


@kind("rail_towel", 14, ESC, "washing", scale=(.95, 1.05), budget=2600, coarse=420)
def rail_towel(k):
    """0 beach towel, 1 bath towel, 2 rug, 3 plaid blanket, 4 two small towels, 5 jeans, 6 three shirts, 7 quilt, 8 yoga mat, 9 socks, 10 sheet, 11 another rug, 12 a coat and a scarf, 13 dish cloths"""
    k.ground, k.centre = False, (0, 0)
    n, white = k.n, "#ffffff"
    stripes = lambda cols, m: (lambda u, v: np.array([lin(c) for c in cols])[(np.floor(v * m) % len(cols)).astype(int)])  # noqa: E731
    if n == 0:
        drape(k, 0, .76, .86, .55, Mat("fleece", white, .95, **CLOTH), .018, 3.5, stripes(["#e9e4d6", "#e0a030", "#e9e4d6", "#c8452c", "#e9e4d6", "#2f7a8a"], 18), .007, nv=36)
    elif n == 1:
        drape(k, 0, .68, .72, .60, Mat("fleece", white, .97, **CLOTH), .020, 4, lambda u, v: np.where(((v > .07) & (v < .11))[:, None], lin("#9fb4bd"), lin("#e6e3da")), .008, nv=30)
    elif n in (2, 11):  # rugs are stiff
        m = Mat("rug", "#c9a08a" if n == 2 else "#a8b4c0", .95, wear=.1, dirt=.3)
        drape(k, 0, .92 if n == 2 else .74, .95, .62, m, .006, 1.3, None, .010, r=.032, nu=8, nv=18)
        for s in (-1, 1):  # fringe
            for i in range(24 if not k.lod else 0):
                x, z = (i / 23 - .5) * (.9 if n == 2 else .72), (-.95 if s < 0 else -.62)
                k.tube([(x, s * .036, z + .01), (x + k.u(-.006, .006), s * .036, z - .05)], .0022, Mat("canvas", "#d9d0b8", .95, wear=0, dirt=.3), 3, detail=True)
    elif n == 3:
        def plaid(u, v):
            a, b = np.abs((u * 7) % 1 - .5) < .22, np.abs((v * 8) % 1 - .5) < .22
            return np.where((a & b)[:, None], lin("#4a1512"), np.where((a | b)[:, None], lin("#8c2a22"), lin("#c9b99a")))
        drape(k, 0, 1.25, .74, .55, Mat("fleece", white, .98, **CLOTH), .030, 3, plaid, .010, nu=42, nv=32)
    elif n == 4:
        for x, c, f in ((-.30, "#7fa89a", .46), (.28, "#d9b0a0", .52)):
            drape(k, x, .42, f, f * .8, Mat("fleece", c, .97, **CLOTH), .012, 5, None, .007, nu=12)
    elif n == 5:
        m = Mat("canvas", "#33475f", .9, wear=.1, dirt=.15, scale=.7)
        for s in (-1, 1):  # the legs in front, the seat behind
            drape(k, s * .105, .20, .78 + .03 * s, .30, m, .006, 6, None, .016, nu=8, nv=14)
        k.box((0, .036, -.27), (.40, .022, .09), m.but(tint=m.tint * .85), .006)
        for s in (-1, 1):
            k.box((s * .11, .050, -.20), (.13, .006, .13), m.but(tint=m.tint * 1.15), .004, detail=True)
    elif n == 6:
        for i, c in enumerate(("#b8452f", "#e3dfd2", "#3f5f56")):
            m, x = Mat("plastic", c, .95, **CLOTH), (i - 1) * .60
            drape(k, x, .46, .44, .24, m, .014, 5, None, .005, nu=14)
            for s in (-1, 1):  # sleeves
                k.grid(lambda u, v, s=s, x=x: np.column_stack([x + s * (.22 + .15 * u), -.036 - .012 * np.sin(v * 3 + u * 2), -.02 - .13 * u - .20 * v + .02 * u * v]), 4, 5, m, thick=.007)
            pegs(k, (x - .19, x + .19))
    elif n == 7:
        P = np.array([lin(c) for c in ("#c86a4a", "#e4d9b8", "#6f8a7a", "#d9a84a", "#8aa0b8", "#a85a6a", "#efe8d6", "#5f6f8a")])
        drape(k, 0, 1.45, .78, .62, Mat("canvas", white, .95, **CLOTH), .034, 2.2, lambda u, v: P[((np.floor(u * 9) * 5 + np.floor(v * 9) * 3 + np.floor(u * 9) * np.floor(v * 9)) % 8).astype(int)], .028, r=.04, nu=36, nv=36, patch=9)
    elif n == 8:
        drape(k, 0, .61, .92, .80, Mat("rubber", "#6a4a8a", .85, wear=.05, dirt=.15), .003, 1, None, .006, nu=6, nv=16)
    elif n == 9:
        for i, c in enumerate(("#e6e2d6", "#e6e2d6", "#3a3d44", "#3a3d44", "#c8792f", "#c8792f", "#7f9ab0")):
            x, m = (i - 3) * .15 + k.u(-.01, .01), Mat("fleece", c, .98, **CLOTH)
            if i == 6:
                drape(k, x, .22, .30, .22, m, .008, 7, None, .005, nu=8)
                continue
            Q = spline([(x, -.034, .0), (x, -.040, -.14), (x + .004, -.046, -.20), (x + .05, -.052, -.245)], 4)
            k.tube(Q, np.interp(np.linspace(0, 1, len(Q)), [0, .4, .7, .92, 1], [.030, .029, .034, .028, .012]), m, 8, flat=.35, sharp=90)
            pegs(k, (x,), "#4a7ab0" if i % 2 else "#c9a86a")
    elif n == 10:
        drape(k, 0, 1.7, .95, .80, Mat("plastic", "#e8e6e0", .92, **CLOTH), .040, 2.6, None, .003, nu=44, nv=20)
    elif n == 12:
        m = Mat("fleece", "#3c4a5a", .97, **CLOTH)
        drape(k, -.12, .56, .74, .42, m, .020, 3.5, None, .016, nu=16)
        for s in (-1, 1):
            Q = spline([(-.12 + s * .24, -.05, -.06), (-.12 + s * .31, -.07, -.32), (-.12 + s * .29, -.075, -.60)], 4)
            k.tube(Q, np.linspace(.055, .044, len(Q)), m, 9, flat=.6, sharp=90)
        drape(k, .34, .17, .70, .62, Mat("fleece", white, .98, **CLOTH), .008, 9, stripes(["#d8a83c", "#7a2f2a"], 14), .008, nu=6, nv=28)
    else:
        for i, c in enumerate(("#d9d4c4", "#c8553c", "#e6e2d6", "#6f94a8")):
            drape(k, (i - 1.5) * .36, .30, k.u(.26, .36), k.u(.2, .3), Mat("canvas", white, .95, **CLOTH), .010, 6, (lambda u, v, c=c, i=i: np.where((np.floor(u * 6) % 2 == i % 2)[:, None], lin(c), lin("#e9e6dc"))), .003, nu=12, nv=10)


@kind("rail_box", 7, ESC, "plants", scale=(.95, 1.05), budget=6500, coarse=520)
def rail_box(k):
    """planters hooked over the rail; 5 tin cans with herbs, 6 one full of dead stalks"""
    k.ground, k.centre = False, (0, 0)
    ir = Mat("paint", "#1c1d1f", .5, wear=.6, dirt=.4)
    if k.n == 5:
        for i in range(4):
            x = (i - 1.5) * .26 + .02 * (-1) ** i
            m = Mat("galv", ["#a8a49a", "#b8452f", "#d9cfae", "#3f6f86", "#a8a49a"][i], .4, .7, wear=.4, dirt=.4)
            k.lathe(fillet([(0, 0), (.055, 0), (.058, .14), (.054, .14), (.052, .125), (0, .125)], .003), m, 16, c=(x, -.085, -.16)), k.tube([(x, -.03, -.05), (x, -.005, .024), (x, .028, -.02)], .003, ir, 5)
            with k.at(x, -.085, -.035):
                _planting(k, .11, .11, 0, i)
        return
    W, D, H = k.each([(.80, .19, .17), (.62, .18, .16), (1.0, .20, .18), (.75, .20, .17), (.55, .17, .16), None, (.8, .19, .17)])
    m = k.each([Mat("plastic_grain", "#5f4231", .7, wear=.2, dirt=.4), Mat("plastic", "#e3e0d6", .5, wear=.1, dirt=.5), Mat("galv", "#a4a7a4", .45, wear=.3, dirt=.5), Mat("terracotta", "#a8643f", .9, wear=.3, dirt=.5), Mat("plastic", "#3f6a58", .5, dirt=.4), None, Mat("plastic", "#4a4d50", .6, dirt=.6)])
    y, z, t = -.035 - D / 2, -H - .03, .010
    with k.at(0, y, z):
        for s in (-1, 1):
            k.box((0, s * (D - t) / 2, H / 2), (W, t, H), m, .003), k.box((s * (W - t) / 2, 0, H / 2), (t, D - 2 * t, H), m, .003)
        k.box((0, 0, t / 2), (W, D, t), m, .002), k.box((0, -D / 2 - .004, H - .012), (W + .012, .012, .022), m, .003)
        k.grid(lambda u, v: ((u - .5) * (W - 2 * t), (v - .5) * (D - 2 * t), H - .03 + .008 * np.sin(u * 40)), 10, 3, Mat("soil", "#43301f", dirt=0, cut=False), solid=True)
        zs = H - .03
        if k.n == 6:
            for i in range(60 if not k.lod else 16):
                x, a = k.u(-.46, .46) * W, k.u(0, TAU)
                k.tube(spline([(x, k.u(-.05, .05), zs), (x + .03 * math.cos(a), .03 * math.sin(a), zs + k.u(.05, .16)), (x + .10 * math.cos(a), -.03 + .06 * math.sin(a), zs + k.u(.02, .2))], 2), .0022 * (1 if not k.lod else 2), Mat("straw", ["#8a744c", "#a48e62", "#6a5636"][i % 3], .9, wear=0), 3, least=3)
        else:
            _planting(k, W * .94, D * .85, zs, k.n + 1)
            for i in range([8, 0, 12, 6, 5][k.n] if not k.lod else 3):
                x, L = k.u(-.45, .45) * W, k.u(.12, .5 if k.n == 2 else .34)
                P = spline([(x, -D * .3, zs), (x + .01, -D / 2 - .02, H + .02), (x + k.u(-.03, .03), -D / 2 - .035, H - L * .5), (x + k.u(-.06, .06), -D / 2 - .03, H - L)], 5)
                k.tube(P, .0014, Mat("straw", "#6d7f45", .8, wear=0), 3, detail=True)
                q = int(8 + L * 30) if not k.lod else 5
                for j in range(q):
                    sprig(k, f"ivyleaf_{j % 4}", P[int((.2 + .8 * j / q) * (len(P) - 1))], ((-1) ** j * .8, -.5, k.u(-.4, .3)), k.u(.03, .05) * (1 if not k.lod else 1.8), (0, -1, .5), .15, .2, lin("#cfd8bf") * k.u(.6, 1.1), 2)
    for x in (-W * .34, W * .34):
        k.box((x, -.030, -.10), (.022, .005, .24), ir, 0), k.box((x, 0, .026), (.022, .066, .005), ir, 0), k.box((x, .031, -.02), (.022, .005, .09), ir, 0), k.box((x, y, z - .004), (.022, D + .02, .005), ir, 0)


@kind("rail_lights", 4, ESC, "lamp", scale=(1, 1), budget=3000, coarse=600, lit=True)
def rail_lights(k):
    """strings of small lamps wound round 2.4 m of rail: 0 warm bulbs, 1 coloured ones, 2 little paper balls, 3 tiny lights that hang down"""
    k.ground, k.centre = False, (0, 0)
    L, wire = 2.4, Mat("rubber", "#1f2a22" if k.n in (1, 3) else "#26241f", .8)
    glow = lambda c, g=.8: Mat("ceramic", lin(c) * g, .3, wear=0, dirt=0, glow=True)  # noqa: E731
    t = np.linspace(0, 1, 60 if not k.lod else 25)
    a = t * TAU * 6
    k.tube(np.column_stack([(t - .5) * L, .030 * np.cos(a), .030 * np.sin(a) - .002]), .0035 if not k.lod else .005, wire, 5 if not k.lod else 3, least=3, simplify=False)
    if k.n == 3:
        m = 24 if not k.lod else 12
        for i in range(m):
            x, d = (i / (m - 1) - .5) * L, [.12, .28, .18, .34][i % 4]
            k.tube([(x, -.03, 0), (x, -.034, -d)], .002, wire, 3, least=3)
            for j in range(int(d / .055)):
                k.lathe([(0, .008), (.006, 0), (0, -.009)], glow("#ffdf9e", 1.0), 6, c=(x + .004 * (-1) ** j, -.036, -.04 - j * .055), least=4)
        return
    n = 12 if k.n < 2 else 8
    for i in range(n):
        x = ((i + .5) / n - .5) * L
        c = "#ffd89a" if k.n == 0 else ["#e8483a", "#f0b83a", "#4aa85a", "#4a86d8", "#d85aa8"][i % 5] if k.n == 1 else ["#f4e6c8", "#e88a6a", "#e9c46a", "#8ac0b0"][i % 4]
        if k.n == 2:
            k.lathe([(.055 * math.sin(q), .055 * math.cos(q)) for q in np.linspace(.15, math.pi - .15, 11 if not k.lod else 6)], glow(c, .55), 16 if not k.lod else 8, c=(x, -.05, -.075), least=6, sharp=90), k.tube([(x, -.03, 0), (x, -.05, -.02)], .003, wire, 4, least=3)
        else:
            k.lathe([(0, .01), (.010, .008), (.010, -.012), (0, -.012)], wire, 8, c=(x, -.036, -.015), least=5), k.lathe([(.008, -.012), (.018, -.032), (.016, -.050), (0, -.060)], glow(c), 10 if not k.lod else 6, c=(x, -.036, -.015), least=5, sharp=90)


@kind("rail_banner", 10, ESC, "sign", scale=(1, 1), budget=3400, coarse=700, own=True)
def rail_banner(k):
    """0 rainbow, 1 prayer flags, 2 a painted sheet, 3 a row of pennants, 4 the flag of a club, 5 a protest, 6 a birthday, 7 a flag with flowers, 8 a chequered cloth, 9 a room to let"""
    k.ground, k.centre = False, (0, 0)
    n, sd = k.n, k.u(0, 9)
    cl = Mat("plastic", "#ffffff", .92, **CLOTH)

    def sheet(W, H, m, tint=None, a=.012, nu=20, nv=12):
        f = lambda X, d: a * (d / H) ** .7 * (np.sin(X * 9 + sd) + .5 * np.sin(X * 21 + sd * 3))  # noqa: E731
        k.grid(lambda u, v: np.column_stack([(u - .5) * W, -.042 - f((u - .5) * W, v * H), .02 - v * H]), nu, nv, m, thick=.004, sharp=80, **({"tint": tint} if tint else {}))
        return lambda x, d: -.046 - float(f(np.float64(x), d))

    def words(text, font, size, W, z, y, c, tilt=0.0):
        with k.at(0, y, z, rx=90):
            with k.at(rz=tilt):
                k.letters(text, font, size, .003, Mat("paint", c, .7, wear=0, dirt=.05), width=W)

    if n == 0:
        C = np.array([lin(c) for c in ("#c8322c", "#e07a2a", "#e6c33a", "#3a8a4a", "#2f55a0", "#6a3a86")])
        sheet(1.45, .90, cl, lambda u, v: C[np.minimum(5, np.floor(v * 6 + 1e-6)).astype(int)], .020, 22, 24)
    elif n == 1:
        for i in range(9):
            m = Mat("canvas", ["#2f55a0", "#e6e2d6", "#c23a2e", "#3a8a5a", "#e0b83a"][i % 5], .95, **CLOTH)
            x, b = (i - 4) * .30, k.u(-.03, .04)
            k.grid(lambda u, v, x=x, b=b, i=i: np.column_stack([x + (u - .5) * .25 + b * v, -.036 - .03 * v * np.sin(u * 4 + i), -.27 * v + .012 * np.sin(u * 9) * v]), 5, 5, m, thick=.002, sharp=80)
        k.tube([(-1.38, -.036, .004), (1.38, -.036, .004)], .003, Mat("canvas", "#c9bfa4", .9, wear=0), 4, least=3)
    elif n == 3:
        for i in range(11):
            m = Mat("canvas", ["#c8452c", "#e9e4d4", "#2f6f86", "#e0a83a"][i % 4], .9, **CLOTH)
            x = (i - 5) * .24
            k.grid(lambda u, v, x=x, i=i: np.column_stack([x + (u - .5) * .2 * (1 - v * .97), -.037 - .02 * v * np.sin(u * 3 + i), -.25 * v]), 2, 4, m, thick=.002, sharp=80)
        k.tube([(-1.32, -.036, .004), (1.32, -.036, .004)], .003, Mat("canvas", "#e0dccb", .9, wear=0), 4, least=3)
    elif n == 8:
        sheet(1.1, .8, cl, lambda u, v: np.where(((np.floor(u * 10 + 1e-6) + np.floor(v * 7 + 1e-6)) % 2 < 1)[:, None], lin("#17181a"), lin("#e6e3da")), .010, 30, 21)
    elif n == 7:
        y = sheet(.95, .85, Mat("canvas", "#d9e4e0", .95, **CLOTH), None, .006)
        for x, z, r, c in ((-.2, -.3, .13, "#e07a8a"), (.17, -.44, .16, "#e8b03a"), (-.12, -.64, .10, "#c8452c")):
            with k.at(x, y(x, -z) - .003, z, rx=90):
                for i in range(6):
                    a = i * TAU / 6
                    k.lathe([(0, 0), (r * .36, 0), (r * .36, .003), (0, .004)], Mat("canvas", c, .95, **CLOTH), 10, c=(r * .6 * math.cos(a), r * .6 * math.sin(a), 0), least=6)
                k.lathe([(0, 0), (r * .34, 0), (r * .34, .006), (0, .007)], Mat("canvas", "#5a3a2a", .95, **CLOTH), 10, least=6)
            k.tube([(x, y(x, -z) - .002, z - r), (x + .02, y(x, -z) - .002, z - r - .12)], .008, Mat("canvas", "#3f7a4a", .95, **CLOTH), 4, flat=.4, least=3)
    else:
        W, H, c = {2: (1.9, .80, "#e6e2d6"), 4: (1.3, .85, "#1f4a5a"), 5: (1.8, .75, "#dcd8cc"), 6: (2.0, .62, "#f0d9c0"), 9: (1.5, .60, "#e8c23a")}[n]
        sheet(W, H, Mat("plastic", c, .92, **CLOTH), None, .007, 20, 8)
        y = -.058
        if n == 2:
            words("WELCOME", "PermanentMarker", .20, W * .8, -.22, y, "#b8322a", 1.5), words("home Jo!", "PermanentMarker", .20, W * .7, -.54, y, "#2a4a8a", -1)
        elif n == 4:
            words("BAY GULLS", "ArchivoBlack", .15, W * .82, -.64, y, "#e9e4d6")
            Q = spline([(-.34, y, -.26), (-.16, y, -.18), (0, y, -.34), (.16, y, -.18), (.34, y, -.26)], 5)
            k.tube(Q, np.interp(np.linspace(0, 1, len(Q)), [0, .5, 1], [.012, .045, .012]), Mat("paint", "#e8a83a", .8, wear=0), 6, flat=.15, up=(0, -1, 0))
        elif n == 5:
            words("OUR HOMES", "RockSalt", .15, W * .82, -.21, y, "#1c1d20", 1), words("NOT FOR SALE", "ArchivoBlack", .17, W * .86, -.50, y, "#b8322a", -.8)
        elif n == 6:
            words("HAPPY 80th", "Chango", .17, W * .8, -.20, y, "#7a3a8a"), words("NANA", "Chango", .16, W * .4, -.45, y, "#2f7a6a")
        else:
            words("ROOM TO LET", "ArchivoBlack", .17, W * .84, -.20, y, "#1c1d20"), words("ask for Bea, 3rd floor", "PermanentMarker", .09, W * .8, -.43, y, "#1c1d20")
        for x in np.linspace(-W / 2 + .05, W / 2 - .05, 5):
            k.tube([(x, -.045, .01), (x, 0, .032), (x, .03, .0)], .004, Mat("plastic", "#d9d6cc", .5), 4, detail=True)
