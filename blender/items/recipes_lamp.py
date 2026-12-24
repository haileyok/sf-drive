"""Lamps beside front doors, in more makes than `porch_lamp` has. The wall is y = 0, the origin is the middle of the plate on the wall. items_place.py hangs them where a porch_lamp was (SWAP).
They have hung there for decades: brass gone brown and streaked, paint chalky and chipped, dust and flies in the bottom of the glass, a bead of caulk round the plate, and few hang quite straight."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import screw
from recipes_wall import GLASS, disc, slab

DOOR = {"wall_door": 0}
OPAL = (.66, .58, .46)      # white glass, brighter by day than the clear one with a bulb in it
METAL = lambda n: [Mat("paint", "#262521", .62, wear=.55, dirt=.8, var=.1, fade=.25), Mat("steel", "#7d6747", .55, wear=.6, dirt=.85, var=.16), Mat("steel", "#9b9d9a", .5, wear=.35, dirt=.7, var=.1),  # noqa: E731
                   Mat("paint", "#45372a", .6, .3, wear=.5, dirt=.75, var=.08, fade=.15), Mat("paint", "#cfc8b6", .55, wear=.65, dirt=.8, var=.08), Mat("steel", "#5f4832", .6, wear=.5, dirt=.8, var=.15)][n % 6]
SOOT = ["#1a1916", "#3a3424", "#5a4a36", "#221a12", "#7a6a52", "#2c2418"]      # what the rain leaves on each of them
CAULK = Mat("plastic", "#d3cdbd", .8, wear=.1, dirt=.85, var=.1, dust=.5)
SCREW = Mat("steel", "#6e655a", .6, wear=.4, dirt=.7)


def patina(m, n, seed, size=.03, soot=None):
    """a tint for old metal by a door: blotches, and dark runs where the rain comes down (z up in the part's own frame)"""
    c, d = m.tint, lin(soot or SOOT[n % 6])

    def fn(V):
        V = np.asarray(V, float)
        b = vnoise(V, size, seed, 2)
        run = vnoise(np.column_stack([V[:, 0] * 1.4 + V[:, 1], 0 * V[:, 0], V[:, 2] * .08]), size * .4, seed + 5, 1)
        f = (np.clip((run - .5) * 2.4, 0, .7) + np.clip((.4 - b) * 1.8, 0, .3))[:, None]
        return np.clip(c * (.8 + .4 * b)[:, None] * (1 - f) + d * f, 0, .9)
    return fn


def flies(glass, z0, z1, seed):
    """a tint for lamp glass: the bottom darkens where dead flies and dust lie, z0..z1 the glass in its own frame"""
    c = glass.tint

    def fn(V):
        V = np.asarray(V, float)
        q = (V[:, 2] - z0) / max(z1 - z0, 1e-6)
        n = vnoise(V, .014, seed, 2)
        f = np.clip(np.clip((.26 - q) / .26, 0, 1) ** .8 * (.5 + .8 * n) + np.clip((n - .68) * 1.6, 0, .25) + .12 * np.clip((q - .8) / .2, 0, 1), 0, .82)[:, None]
        return c * (1 - f) + lin("#1c140c") * .3 * f
    return fn


def specks(k, pts, w=.016):
    """flies stuck behind the glass: (point, normal) on it"""
    for i, (p, n) in enumerate(pts):
        k.decal(f"splat_{(k.n + i) % 5}", p, n, w=w * k.u(.6, 1.2), rot=k.u(0, 360), tint="#1b130c", rough=.7, wear=0, dirt=.1, reach=.02, detail=True)


def ball_specks(k, r, c, sz=1.0, n=4):
    """flies in the bottom of a round glass, on the side one sees"""
    pts = []
    for i in range(n):
        a, e = math.radians(-90 + k.u(-45, 45)), math.radians(k.u(-62, -38))
        q = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), sz * math.sin(e)])
        pts.append((np.asarray(c) + r * q, q / np.linalg.norm(q)))
    specks(k, pts, .014)


def caulk(k, w, h, x=0, z=0, r=.0022):
    """the bead of caulk the last painter ran round a plate"""
    P = rrect(w + .004, h + .004, min(.006, w * .2), 2)
    k.tube(np.column_stack([P[:, 0] + x, np.full(len(P), -.0012), P[:, 1] + z]), r, CAULK, 5, closed=True, up=(0, 1, 0), detail=True)


def caulk_ring(k, R, x=0, z=0, r=.0022):
    a = np.arange(20) / 20 * TAU
    k.tube(np.column_stack([x + (R + .002) * np.cos(a), np.full(20, -.0012), z + (R + .002) * np.sin(a)]), r, CAULK, 5, closed=True, up=(0, 1, 0), detail=True)


def plate_screws(k, xs, zs, y, gone=-1):
    """the screws that hold a plate; one has rusted away or was never put back"""
    for i, (x, z) in enumerate(zip(xs, zs)):
        if i != gone:
            screw(k, (x, y, z), (0, -1, 0), .0038, SCREW)


@kind("porch_globe", 6, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2600, coarse=160)
def porch_globe(k):
    """balls of white glass: 0 close to the wall, 1 a large one on black, 2 on a brass arm, 3 two on one plate, 4 an egg on a gallery of steel, 5 an acorn, standing"""
    j = k.each([4, 0, 1, 2, 2, 5])
    m0 = METAL(j)
    with k.at(ry=k.u(-2, 2)):
        m, pat = m0, patina(m0, j, k.seed % 997)

        def ball(r, x, y, z, sz=1.0, a0=-1.45):
            t = np.linspace(a0, math.pi / 2, 17)
            g = GLASS("#fff6e6", .22, OPAL).but(dirt=.3, dust=.45)
            k.lathe([(0, r * sz * math.sin(a0))] + [(r * math.cos(a), r * sz * math.sin(a)) for a in t[:-1]] + [(0, r * sz)], g, 36, c=(x, y, z), sharp=120, tint=flies(g, z - r * sz, z + r * sz, k.seed % 991))
            ball_specks(k, r, (x, y, z), sz)
        if k.n in (0, 1):
            r = (.075, .105)[k.n]
            R = r * .8
            disc(k, fillet([(R, 0), (R, .018), (r * .62, .034), (0, .034)], .006), m, 26, tint=pat), ball(r, 0, -.034 - r * .78, 0)
            caulk_ring(k, R)
        elif k.n == 2:
            disc(k, fillet([(.05, 0), (.05, .006), (.036, .018), (0, .022)], .004), m, 26, tint=pat)
            k.tube(spline([(0, -.015, 0), (0, -.07, .035), (0, -.13, .02), (0, -.135, -.03)], 6), .007, m, 8, tint=pat)
            k.lathe(fillet([(0, -.02), (.034, -.03), (.040, -.052), (.036, -.056), (0, -.056)], .004), m, 20, c=(0, -.135, 0), tint=pat), ball(.078, 0, -.135, -.125, a0=-math.pi / 2 + .02)
            caulk_ring(k, .05)
        elif k.n == 3:
            slab(k, .07, .30, .016, m, bev=.004, tint=pat)
            caulk(k, .07, .30), plate_screws(k, (0, 0), (-.13, .13), -.016, 1)
            for z in (-.085, .085):
                k.lathe(fillet([(0, 0), (.024, 0), (.024, .02), (0, .02)], .003), m, 14, c=(0, -.06, z - .01), tint=pat), k.tube([(0, -.012, z), (0, -.07, z)], .009, m, 8), ball(.058, 0, -.075, z + (.058 if z > 0 else -.058), a0=-math.pi / 2 + .02)
        elif k.n == 4:
            slab(k, .09, .14, .018, m, bev=.005, tint=pat), slab(k, .03, .03, .08, m, 0, -.03)
            caulk(k, .09, .14), plate_screws(k, (-.03, .03), (.05, -.05), -.018)
            k.lathe(fillet([(0, -.07), (.05, -.07), (.054, -.045), (.050, -.045), (.046, -.062), (0, -.062)], .002), m, 24, c=(0, -.10, 0), tint=pat), ball(.056, 0, -.10, .02, 1.45, -1.2)
        else:
            disc(k, fillet([(.05, 0), (.05, .01), (.03, .02), (0, .022)], .004), m, 22, tint=pat)
            caulk_ring(k, .05)
            k.tube(spline([(0, -.015, -.02), (0, -.07, -.075), (0, -.12, -.06), (0, -.12, -.02)], 6), .008, m, 8, tint=pat), k.lathe(fillet([(0, -.02), (.036, -.01), (.042, .01), (0, .01)], .004), m, 18, c=(0, -.12, 0), tint=pat)
            g = GLASS("#fff1da", .22, OPAL).but(dirt=.3, dust=.45)
            k.lathe([(.034, .01)] + [(a, b) for a, b, _ in spline([(.040, .015, 0), (.062, .05, 0), (.068, .09, 0), (.052, .13, 0), (.030, .15, 0)], 4)] + [(0, .16)], g, 28, c=(0, -.12, 0), sharp=120, tint=flies(g, .01, .16, k.seed % 991))
            k.lathe(fillet([(.03, .15), (.034, .158), (.008, .176), (.006, .19), (0, .195)], .003), m, 14, c=(0, -.12, 0), tint=pat)
            specks(k, [((.05 * math.cos(a), -.12 + .05 * math.sin(a), .03), (math.cos(a), math.sin(a), -.3)) for a in (math.radians(-90 + k.u(-40, 40)) for _ in range(3))], .012)


@kind("porch_lantern", 9, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=3400, coarse=220)
def porch_lantern(k):
    """0 six sides, iron, 1 brass with a glass chimney, 2 a square one that hangs from a curl, 3 a wide roof of copper, 4 amber glass, iron, 5 a tall narrow one, 6 a white one of 1890, 7 a pagoda, 8 a ship's lamp"""
    j = k.each([0, 1, 0, 5, 3, 0, 4, 3, 1])
    m = METAL(j)
    pat = patina(m, j, k.seed % 997, .025)
    sides = k.each([6, 8, 4, 4, 6, 4, 8, 4, 16])
    r0, r1, H = k.each([(.055, .080, .20), (.055, .070, .18), (.07, .07, .16), (.085, .085, .14), (.06, .085, .17), (.045, .045, .27), (.05, .080, .19), (.080, .080, .17), (.062, .062, .15)])
    y0, z0 = -.13, -H * .62
    glass = GLASS("#fff0d2" if k.n != 4 else "#ffc47a", .25, (.47, .39, .27) if k.n != 4 else (.50, .30, .10)).but(dirt=.35, dust=.4)
    ring = lambda r, z: [(r * math.cos((i + .5) / sides * TAU), r * math.sin((i + .5) / sides * TAU) + y0, z + z0) for i in range(sides)]  # noqa: E731
    with k.at(ry=k.u(-1.8, 1.8)):
        k.loft([ring((r0 + (r1 - r0) * f) * .94, H * f) for f in (0, .08, .2, .45, 1)], glass, sharp=20, tint=flies(glass, z0, z0 + H, k.seed % 991))
        posts = sides if k.n != 8 else 6
        for i in range(posts):
            a = (i + .5) / posts * TAU
            k.beam((r0 * math.cos(a), r0 * math.sin(a) + y0, z0), (r1 * math.cos(a), r1 * math.sin(a) + y0, z0 + H), .007, .007, m, (math.cos(a), math.sin(a), 0), .001)
        pane = [(j_ / sides * TAU) for j_ in range(sides) if math.sin(j_ / sides * TAU) < -.3]
        pts = []
        for i in range(3 + k.n % 3):
            a = pane[i % len(pane)] + k.u(-.25, .25) * TAU / sides
            z = k.u(.008, .035)
            rr = (r0 + (r1 - r0) * z / H) * .94 * math.cos(math.pi / sides)
            pts.append(((rr * math.cos(a), rr * math.sin(a) + y0, z0 + z), (math.cos(a), math.sin(a), 0)))
        specks(k, pts)
        roof = k.each([[(1.25, 0), (1.2, .008), (.45, .055), (.25, .075)], [(1.2, 0), (1.05, .015), (.55, .04), (.5, .07), (.3, .08)], [(1.2, 0), (1.2, .012), (.35, .05), (.2, .055)], [(1.75, -.006), (1.72, .004), (.35, .075), (.18, .085)], [(1.2, 0), (1.15, .01), (.5, .06), (.2, .08)],
                       [(1.35, 0), (1.35, .012), (1.0, .02), (.3, .022)], [(1.25, 0), (1.2, .01), (.75, .035), (.6, .07), (.2, .09)], [(1.9, .012), (1.55, .012), (.9, .035), (.35, .07), (.15, .09)], [(1.15, 0), (1.1, .012), (.6, .045), (.3, .06)]])
        k.loft([ring(r1 * a, H + b) for a, b in roof], m, sharp=25, tint=pat), k.loft([ring(r0 * 1.18, -.012), ring(r0 * 1.18, 0), ring(r0 * .9, .004)], m, sharp=25, tint=pat)
        top = z0 + H + roof[-1][1]
        k.lathe(fillet([(.012, 0), (.014, .012), (.005, .022), (.007, .034), (0, .040)], .002), m, 10, c=(0, y0, top), detail=True), k.lathe(fillet([(0, -.045), (.008, -.034), (.018, -.02), (.014, -.012), (0, -.012)], .003), m, 10, c=(0, y0, z0), detail=True)
        # how it hangs
        if k.n in (0, 3, 5, 7):
            h = .20 if k.n != 5 else .30
            pm = m if k.n != 5 else Mat("paint", "#d9d2c0", .6, wear=.7, dirt=.6, var=.06)      # painted over with the house
            slab(k, .085, h, .014, pm, 0, -.01, 0, .003, tint=pat if k.n != 5 else None), slab(k, .026, .022, abs(y0) - r1 * .6, m, 0, z0 + H * .5) if k.n == 5 else k.beam((0, -.01, z0 + H * .35), (0, y0 + r0 * .7, z0 + .01), .022, .014, m)
            caulk(k, .085, h, 0, -.01), plate_screws(k, (0, 0), (-.01 - h * .42, -.01 + h * .42), -.014, k.n % 2)
            if k.n != 5:
                slab(k, .022, .016, abs(y0), m, 0, top - .004)
        elif k.n in (1, 8):
            disc(k, fillet([(.055, 0), (.055, .007), (.038, .018), (0, .022)], .004), m, 26, tint=pat), k.tube(spline([(0, -.015, 0), (0, -.05, -.06), (0, -.09, z0 - .035), (0, y0, z0 - .012)], 6), .008, m, 8, tint=pat)
            caulk_ring(k, .055)
            if k.n == 1:
                k.lathe([(.026, 0), (.030, .05), (.022, .09), (.020, .15)], GLASS("#fff6e6", .1).but(dirt=.4, dust=.4), 14, c=(0, y0, z0 + .01))
            else:
                for q in (.05, .10):
                    k.tube([(x, y + y0, z0 + q) for x, y in np.array(circle(.069, 20))[:, :2]], .003, m, 5, closed=True, simplify=False)
        else:
            slab(k, .055, .16, .010, m, bev=.003, tint=pat)
            caulk(k, .055, .16), plate_screws(k, (0, 0), (-.065, .065), -.010)
            k.tube(spline([(0, -.01, -.03), (0, -.05, .05), (0, -.10, .115), (0, y0 - .01, .10), (0, y0, top + .02)], 6), .0065, m, 8, tint=pat)
            t = np.linspace(0, 4.4, 18)
            k.tube([(0, -.045 - (.028 - .005 * a) * math.cos(a) * .9, .02 + (.028 - .005 * a) * math.sin(a) - .02) for a in t], .004, m, 5, detail=True)


@kind("porch_shade", 6, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2400, coarse=160)
def porch_shade(k):
    """shades of enamel on a bent pipe: 0 green, 1 white, 2 black dome, 3 galvanised, with a cage, 4 a red cone, 5 a blue one, at an angle. The enamel has chipped at the rim and rust has run from the chips"""
    j = k.each([0, 4, 0, 2, 0, 4])
    m = METAL(j)
    c = k.each(["#2a4a3a", "#ddd8ca", "#1e1f20", "#a3a7a8", "#93302a", "#2f5277"])
    sh = Mat("paint", c, .26, wear=.6, dirt=.6, var=.06, fade=.15) if k.n != 3 else Mat("galv", "#a3a7a8", .5, wear=.4, dirt=.65, var=.08)
    rust = patina(sh, 3, k.seed % 997, .02, "#5a3418")
    inn = Mat("ceramic", "#e4e0d4", .3, wear=0, dirt=.6, dust=0, var=.06)
    R, h = k.each([(.125, .075), (.105, .09), (.115, .10), (.12, .06), (.10, .10), (.115, .07)])
    with k.at(ry=k.u(-1.5, 1.5)):
        disc(k, fillet([(.045, 0), (.045, .008), (.022, .018), (0, .02)], .003), m, 22, tint=patina(m, j, k.seed % 997))
        caulk_ring(k, .045)
        k.tube(spline([(0, -.01, 0), (0, -.06, .075), (0, -.12, .095), (0, -.165, .06), (0, -.17, .02)], 6), .009, m, 9, tint=patina(m, j, k.seed % 997))
        dome = k.n in (2, 3)
        prof = [(R * math.sin(a), h * math.cos(a) - h) for a in np.linspace(.18, math.pi / 2, 8)] if dome else [(.022, 0), (.034, -.018), (R * .72, -h * .72), (R, -h)]
        with k.at(0, -.17, .02, rx=-24 if k.n in (0, 5) else 0):
            k.lathe([(0, .012), (.020, .010), *prof, (R + .004, prof[-1][1] - .004)][::-1], sh, 32, tint=rust), k.lathe([(R - .002, prof[-1][1] + .001), *[(max(.004, r - .004), z - .004) for r, z in prof[::-1]], (0, -.006)][::-1], inn, 32)
            k.lathe([(0, -h * 1.02), (.018, -h * .98), (.028, -h * .72), (.018, -h * .4), (.012, -.02), (0, -.02)], GLASS("#fff3dc", .2).but(dirt=.35, dust=.3), 14, sharp=100)
            for i in range(2 + k.n % 3):      # chips in the enamel round the rim
                a = k.u(0, TAU)
                k.decal(f"splat_{(i + k.n) % 5}", (R * 1.01 * math.cos(a), R * 1.01 * math.sin(a), -h * .93), (math.cos(a), math.sin(a), -.25), w=k.u(.012, .02), rot=k.u(0, 360), tint="#26201a", rough=.7, wear=0, dirt=.3, reach=.02, detail=True)
            if k.n == 3:
                for i in range(4):
                    a = i / 4 * math.pi
                    k.tube([(.045 * math.cos(a), .045 * math.sin(a), -h * .5), (.045 * math.cos(a), .045 * math.sin(a), -h * 1.05), (0, 0, -h * 1.35), (-.045 * math.cos(a), -.045 * math.sin(a), -h * 1.05), (-.045 * math.cos(a), -.045 * math.sin(a), -h * .5)], .0025, m, 4, detail=True)


@kind("porch_sconce", 8, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2400, coarse=160)
def porch_sconce(k):
    """close to the wall: 0 a fan of 1930, 1 half a moon of white glass, 2 a bar of light, upright, 3 a wedge that shines down, 4 a frosted tube on steel, 5 a cube with slots, 6 a shell of plaster, 7 stepped, of three glass bars"""
    j = k.each([1, 2, 0, 0, 2, 3, 4, 1])
    m = METAL(j)
    pat = patina(m, j, k.seed % 997, .025)
    sd = k.seed % 991
    G = lambda c, rough=.35: GLASS(c, rough, OPAL).but(dirt=.4, dust=.45)  # noqa: E731
    with k.at(ry=k.u(-1.5, 1.5)):
        if k.n == 0:
            for i in range(7):
                a = math.radians(90 + (i - 3) * 22)
                with k.at(0, -.03, -.06, ry=-(math.degrees(a) - 90)):
                    k.beam((0, 0, .02), (0, -.035, .175), .046, .008, G("#fff0d2", .3), (0, 1, 0), .002)
            k.lathe(fillet([(0, -.03), (.03, -.02), (.05, .0), (.05, .03), (0, .03)], .004), m, 18, c=(0, -.03, -.055), a0=180, a1=360, tint=pat), slab(k, .10, .07, .03, m, 0, -.06, bev=.006, tint=pat)
            caulk(k, .10, .07, 0, -.06)
        elif k.n == 1:
            g = G("#fbf3e2", .25)
            k.lathe([(0, -.075), (.05, -.066), (.095, -.035), (.12, .01), (.124, .05)], g, 26, a0=180, a1=360, c=(0, -.004, 0), sharp=80, tint=flies(g, -.075, .05, sd)), k.lathe(fillet([(0, .048), (.128, .048), (.128, .062), (0, .062)], .003), m, 24, a0=180, a1=360, c=(0, -.004, 0), tint=pat), slab(k, .06, .10, .02, m, 0, .01)
            specks(k, [((.06 * math.cos(a), -.004 + .06 * math.sin(a), -.06), (math.cos(a) * .6, math.sin(a) * .6, -.8)) for a in (math.radians(-90 + k.u(-50, 50)) for _ in range(4))], .014)
            caulk(k, .248, .016, 0, .055, .002)
        elif k.n == 2:
            slab(k, .055, .36, .022, m, bev=.004, tint=pat), slab(k, .030, .32, .014, G("#fff2e0", .4), 0, 0, -.022, .004)
            caulk(k, .055, .36), plate_screws(k, (0, 0), (-.17, .17), -.022, 0)
        elif k.n == 3:
            k.loft([[(-.06, 0, -.07), (.06, 0, -.07), (.06, -.10, -.07), (-.06, -.10, -.07)], [(-.06, 0, .09), (.06, 0, .09), (.06, -.022, .09), (-.06, -.022, .09)]], m, sharp=20, tint=pat), k.box((0, -.05, -.072), (.09, .07, .006), G("#fff2e0", .4), .001), k.box((0, -.011, .096), (.10, .020, .014), m, .003), screw(k, (-.035, -.075, 0), (0, -1, .5), .004, SCREW)
            caulk(k, .12, .16, 0, .01)
        elif k.n == 4:
            slab(k, .09, .09, .02, m, bev=.004, tint=pat), slab(k, .02, .02, .05, m)
            caulk(k, .09, .09), plate_screws(k, (-.03, .03), (.03, -.03), -.02, 1)
            g = G("#fff6e8", .35)
            k.lathe(fillet([(0, -.12), (.036, -.12), (.036, .12), (0, .12)], .006), g, 22, c=(0, -.085, 0), tint=flies(g, -.12, .12, sd))
            for z in (-.125, .125):
                k.lathe(fillet([(0, z - .012), (.039, z - .012), (.039, z + .012), (0, z + .012)], .003), m, 22, c=(0, -.085, 0), tint=pat)
        elif k.n == 5:
            slab(k, .13, .13, .012, m, bev=.002), k.box((0, -.065, 0), (.095, .095, .095), G("#fff0d2", .4), .002)
            caulk(k, .13, .13)
            for i in range(6):
                k.box((0, -.065, -.05 + i * .02), (.118, .118, .008), m, .001)
        elif k.n == 6:
            pl = Mat("ceramic", "#d4ccb8", .85, wear=.2, dirt=.7, var=.08, dust=.5)
            for i in range(9):
                a = (i - 4) / 4 * 1.12
                k.tube([(0, -.012, -.085), (.075 * math.sin(a), -.045, -.03 + .03 * math.cos(a)), (.118 * math.sin(a), -.062, -.085 + .185 * math.cos(a) ** .8)], [.010, .017, .022], pl, 8)
            k.lathe([(0, 0), (.05, .0), (.03, .05), (0, .06)], G("#fff0d2", .3), 14, c=(0, -.03, .02)), k.lathe(fillet([(0, -.02), (.022, -.012), (.022, .012), (0, .012)], .004), pl, 14, c=(0, -.022, -.09))
        else:
            slab(k, .16, .05, .05, m, 0, -.10, bev=.004, tint=pat), slab(k, .11, .20, .010, m, 0, .02)
            caulk(k, .11, .20, 0, .02), plate_screws(k, (-.04, .04), (.105, .105), -.010)
            for x, h in ((-.045, .17), (0, .23), (.045, .17)):
                k.box((x, -.032, -.075 + h / 2), (.034, .028, h), G("#fff0d2", .3), .005)
