"""Lamps beside front doors, in more makes than `porch_lamp` has. The wall is y = 0, the origin is the middle of the plate on the wall. items_place.py hangs them where a porch_lamp was (SWAP)."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, spline
from itemparts import screw
from recipes_wall import BLACK, BRASS, GLASS, disc, slab

DOOR = {"wall_door": 0}
OPAL = (.66, .58, .46)      # white glass, brighter by day than the clear one with a bulb in it
METAL = lambda n: [Mat("paint", BLACK, .45, wear=.35, dirt=.5), Mat("steel", BRASS, .3, wear=.5, dirt=.5), Mat("steel", "#b4b6b6", .35, wear=.2, dirt=.4), Mat("paint", "#4b3b2c", .5, .3, wear=.3, dirt=.5),  # noqa: E731
                   Mat("paint", "#d8d5cb", .5, wear=.6, dirt=.5), Mat("steel", "#7a5a3c", .5, wear=.4, dirt=.6)][n % 6]


@kind("porch_globe", 6, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2600, coarse=160)
def porch_globe(k):
    """balls of white glass: 0 close to the wall, 1 a large one on black, 2 on a brass arm, 3 two on one plate, 4 an egg on a gallery of steel, 5 an acorn, standing"""
    m = METAL(k.each([4, 0, 1, 2, 2, 5]))

    def ball(r, x, y, z, sz=1.0, a0=-1.45):
        t = np.linspace(a0, math.pi / 2, 12)
        k.lathe([(0, r * sz * math.sin(a0))] + [(r * math.cos(a), r * sz * math.sin(a)) for a in t[:-1]] + [(0, r * sz)], GLASS("#fff6e6", .2, OPAL), 24, c=(x, y, z), sharp=120)
    if k.n in (0, 1):
        r = (.075, .105)[k.n]
        disc(k, fillet([(r * .8, 0), (r * .8, .018), (r * .62, .034), (0, .034)], .006), m, 26), ball(r, 0, -.034 - r * .78, 0)
    elif k.n == 2:
        disc(k, fillet([(.05, 0), (.05, .006), (.036, .018), (0, .022)], .004), m, 26)
        k.tube(spline([(0, -.015, 0), (0, -.07, .035), (0, -.13, .02), (0, -.135, -.03)], 6), .007, m, 8)
        k.lathe(fillet([(0, -.02), (.034, -.03), (.040, -.052), (.036, -.056), (0, -.056)], .004), m, 20, c=(0, -.135, 0)), ball(.078, 0, -.135, -.125, a0=-math.pi / 2 + .02)
    elif k.n == 3:
        slab(k, .07, .30, .016, m, bev=.004)
        for z in (-.085, .085):
            k.lathe(fillet([(0, 0), (.024, 0), (.024, .02), (0, .02)], .003), m, 14, c=(0, -.06, z - .01)), k.tube([(0, -.012, z), (0, -.07, z)], .009, m, 8), ball(.058, 0, -.075, z + (.058 if z > 0 else -.058), a0=-math.pi / 2 + .02)
    elif k.n == 4:
        slab(k, .09, .14, .018, m, bev=.005), slab(k, .03, .03, .08, m, 0, -.03)
        k.lathe(fillet([(0, -.07), (.05, -.07), (.054, -.045), (.050, -.045), (.046, -.062), (0, -.062)], .002), m, 24, c=(0, -.10, 0)), ball(.056, 0, -.10, .02, 1.45, -1.2)
    else:
        disc(k, fillet([(.05, 0), (.05, .01), (.03, .02), (0, .022)], .004), m, 22)
        k.tube(spline([(0, -.015, -.02), (0, -.07, -.075), (0, -.12, -.06), (0, -.12, -.02)], 6), .008, m, 8), k.lathe(fillet([(0, -.02), (.036, -.01), (.042, .01), (0, .01)], .004), m, 18, c=(0, -.12, 0))
        k.lathe([(.034, .01)] + [(a, b) for a, b, _ in spline([(.040, .015, 0), (.062, .05, 0), (.068, .09, 0), (.052, .13, 0), (.030, .15, 0)], 4)] + [(0, .16)], GLASS("#fff1da", .2, OPAL), 22, c=(0, -.12, 0), sharp=120), k.lathe(fillet([(.03, .15), (.034, .158), (.008, .176), (.006, .19), (0, .195)], .003), m, 14, c=(0, -.12, 0))


@kind("porch_lantern", 9, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=3400, coarse=220)
def porch_lantern(k):
    """0 six sides, iron, 1 brass with a glass chimney, 2 a square one that hangs from a curl, 3 a wide roof of copper, 4 amber glass, iron, 5 a tall narrow one, 6 a white one of 1890, 7 a pagoda, 8 a ship's lamp"""
    m = METAL(k.each([0, 1, 0, 5, 3, 0, 4, 3, 1]))
    sides = k.each([6, 8, 4, 4, 6, 4, 8, 4, 16])
    r0, r1, H = k.each([(.055, .080, .20), (.055, .070, .18), (.07, .07, .16), (.085, .085, .14), (.06, .085, .17), (.045, .045, .27), (.05, .080, .19), (.080, .080, .17), (.062, .062, .15)])
    y0, z0 = -.13, -H * .62
    glass = GLASS("#fff0d2" if k.n != 4 else "#ffc47a", .25, (.47, .39, .27) if k.n != 4 else (.50, .30, .10))
    ring = lambda r, z: [(r * math.cos((i + .5) / sides * TAU), r * math.sin((i + .5) / sides * TAU) + y0, z + z0) for i in range(sides)]  # noqa: E731
    k.loft([ring(r0 * .94, 0), ring(r1 * .94, H)], glass, sharp=20)
    for i in range(sides if k.n != 8 else 6):
        a = (i + .5) / (sides if k.n != 8 else 6) * TAU
        k.beam((r0 * math.cos(a), r0 * math.sin(a) + y0, z0), (r1 * math.cos(a), r1 * math.sin(a) + y0, z0 + H), .007, .007, m, (math.cos(a), math.sin(a), 0), .001)
    roof = k.each([[(1.25, 0), (1.2, .008), (.45, .055), (.25, .075)], [(1.2, 0), (1.05, .015), (.55, .04), (.5, .07), (.3, .08)], [(1.2, 0), (1.2, .012), (.35, .05), (.2, .055)], [(1.75, -.006), (1.72, .004), (.35, .075), (.18, .085)], [(1.2, 0), (1.15, .01), (.5, .06), (.2, .08)],
                   [(1.35, 0), (1.35, .012), (1.0, .02), (.3, .022)], [(1.25, 0), (1.2, .01), (.75, .035), (.6, .07), (.2, .09)], [(1.9, .012), (1.55, .012), (.9, .035), (.35, .07), (.15, .09)], [(1.15, 0), (1.1, .012), (.6, .045), (.3, .06)]])
    k.loft([ring(r1 * a, H + b) for a, b in roof], m, sharp=25), k.loft([ring(r0 * 1.18, -.012), ring(r0 * 1.18, 0), ring(r0 * .9, .004)], m, sharp=25)
    top = z0 + H + roof[-1][1]
    k.lathe(fillet([(.012, 0), (.014, .012), (.005, .022), (.007, .034), (0, .040)], .002), m, 10, c=(0, y0, top), detail=True), k.lathe(fillet([(0, -.045), (.008, -.034), (.018, -.02), (.014, -.012), (0, -.012)], .003), m, 10, c=(0, y0, z0), detail=True)
    # how it hangs
    if k.n in (0, 3, 5, 7):
        slab(k, .085, .20 if k.n != 5 else .30, .014, m, 0, -.01, 0, .003), slab(k, .026, .022, abs(y0) - r1 * .6, m, 0, z0 + H * .5) if k.n == 5 else k.beam((0, -.01, z0 + H * .35), (0, y0 + r0 * .7, z0 + .01), .022, .014, m)
        if k.n != 5:
            slab(k, .022, .016, abs(y0), m, 0, top - .004)
    elif k.n in (1, 8):
        disc(k, fillet([(.055, 0), (.055, .007), (.038, .018), (0, .022)], .004), m, 26), k.tube(spline([(0, -.015, 0), (0, -.05, -.06), (0, -.09, z0 - .035), (0, y0, z0 - .012)], 6), .008, m, 8)
        if k.n == 1:
            k.lathe([(.026, 0), (.030, .05), (.022, .09), (.020, .15)], GLASS("#fff6e6", .1), 14, c=(0, y0, z0 + .01))
        else:
            for q in (.05, .10):
                k.tube([(x, y + y0, z0 + q) for x, y in np.array(circle(.069, 20))[:, :2]], .003, m, 5, closed=True, simplify=False)
    else:
        slab(k, .055, .16, .010, m, bev=.003)
        k.tube(spline([(0, -.01, -.03), (0, -.05, .05), (0, -.10, .115), (0, y0 - .01, .10), (0, y0, top + .02)], 6), .0065, m, 8)
        t = np.linspace(0, 4.4, 18)
        k.tube([(0, -.045 - (.028 - .005 * a) * math.cos(a) * .9, .02 + (.028 - .005 * a) * math.sin(a) - .02) for a in t], .004, m, 5, detail=True)


@kind("porch_shade", 6, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2400, coarse=160)
def porch_shade(k):
    """shades of enamel on a bent pipe: 0 green, 1 white, 2 black dome, 3 galvanised, with a cage, 4 a red cone, 5 a blue one, at an angle"""
    m = METAL(k.each([0, 4, 0, 2, 0, 4]))
    sh = Mat("ceramic", k.each(["#1f4a38", "#e4e0d4", "#1b1c1e", "#a3a7a8", "#a8281e", "#2a5486"]), .2, wear=.35, dirt=.35) if k.n != 3 else Mat("galv", "#a3a7a8", .5, wear=.4, dirt=.5)
    inn = Mat("ceramic", "#e9e6dc", .3, wear=0, dirt=.2)
    R, h = k.each([(.125, .075), (.105, .09), (.115, .10), (.12, .06), (.10, .10), (.115, .07)])
    disc(k, fillet([(.045, 0), (.045, .008), (.022, .018), (0, .02)], .003), m, 22)
    k.tube(spline([(0, -.01, 0), (0, -.06, .075), (0, -.12, .095), (0, -.165, .06), (0, -.17, .02)], 6), .009, m, 9)
    dome = k.n in (2, 3)
    prof = [(R * math.sin(a), h * math.cos(a) - h) for a in np.linspace(.18, math.pi / 2, 8)] if dome else [(.022, 0), (.034, -.018), (R * .72, -h * .72), (R, -h)]
    with k.at(0, -.17, .02, rx=-24 if k.n in (0, 5) else 0):
        k.lathe([(0, .012), (.020, .010), *prof, (R + .004, prof[-1][1] - .004)][::-1], sh, 28), k.lathe([(R - .002, prof[-1][1] + .001), *[(max(.004, r - .004), z - .004) for r, z in prof[::-1]], (0, -.006)][::-1], inn, 28)
        k.lathe([(0, -h * 1.02), (.018, -h * .98), (.028, -h * .72), (.018, -h * .4), (.012, -.02), (0, -.02)], GLASS("#fff3dc", .2), 14, sharp=100)
        if k.n == 3:
            for i in range(4):
                a = i / 4 * math.pi
                k.tube([(.045 * math.cos(a), .045 * math.sin(a), -h * .5), (.045 * math.cos(a), .045 * math.sin(a), -h * 1.05), (0, 0, -h * 1.35), (-.045 * math.cos(a), -.045 * math.sin(a), -h * 1.05), (-.045 * math.cos(a), -.045 * math.sin(a), -h * .5)], .0025, m, 4, detail=True)


@kind("porch_sconce", 8, DOOR, "lamp", lit=True, mount=(1.8, 2.05), budget=2400, coarse=160)
def porch_sconce(k):
    """close to the wall: 0 a fan of 1930, 1 half a moon of white glass, 2 a bar of light, upright, 3 a wedge that shines down, 4 a frosted tube on steel, 5 a cube with slots, 6 a shell of plaster, 7 stepped, of three glass bars"""
    m = METAL(k.each([1, 2, 0, 0, 2, 3, 4, 1]))
    if k.n == 0:
        for i in range(7):
            a = math.radians(90 + (i - 3) * 22)
            with k.at(0, -.03, -.06, ry=-(math.degrees(a) - 90)):
                k.beam((0, 0, .02), (0, -.035, .175), .046, .008, GLASS("#fff0d2", .3, OPAL), (0, 1, 0), .002)
        k.lathe(fillet([(0, -.03), (.03, -.02), (.05, .0), (.05, .03), (0, .03)], .004), m, 18, c=(0, -.03, -.055), a0=180, a1=360), slab(k, .10, .07, .03, m, 0, -.06, bev=.006)
    elif k.n == 1:
        k.lathe([(0, -.075), (.05, -.066), (.095, -.035), (.12, .01), (.124, .05)], GLASS("#fbf3e2", .25, OPAL), 22, a0=180, a1=360, c=(0, -.004, 0), sharp=80), k.lathe(fillet([(0, .048), (.128, .048), (.128, .062), (0, .062)], .003), m, 24, a0=180, a1=360, c=(0, -.004, 0)), slab(k, .06, .10, .02, m, 0, .01)
    elif k.n == 2:
        slab(k, .055, .36, .022, m, bev=.004), slab(k, .030, .32, .014, GLASS("#fff2e0", .4, OPAL), 0, 0, -.022, .004)
    elif k.n == 3:
        k.loft([[(-.06, 0, -.07), (.06, 0, -.07), (.06, -.10, -.07), (-.06, -.10, -.07)], [(-.06, 0, .09), (.06, 0, .09), (.06, -.022, .09), (-.06, -.022, .09)]], m, sharp=20), k.box((0, -.05, -.072), (.09, .07, .006), GLASS("#fff2e0", .4, OPAL), .001), k.box((0, -.011, .096), (.10, .020, .014), m, .003), screw(k, (-.035, -.075, 0), (0, -1, .5), .004), screw(k, (.035, -.075, 0), (0, -1, .5), .004)
    elif k.n == 4:
        slab(k, .09, .09, .02, m, bev=.004), slab(k, .02, .02, .05, m)
        k.lathe(fillet([(0, -.12), (.036, -.12), (.036, .12), (0, .12)], .006), GLASS("#fff6e8", .35, OPAL), 22, c=(0, -.085, 0))
        for z in (-.125, .125):
            k.lathe(fillet([(0, z - .012), (.039, z - .012), (.039, z + .012), (0, z + .012)], .003), m, 22, c=(0, -.085, 0))
    elif k.n == 5:
        slab(k, .13, .13, .012, m, bev=.002), k.box((0, -.065, 0), (.095, .095, .095), GLASS("#fff0d2", .4, OPAL), .002)
        for i in range(6):
            k.box((0, -.065, -.05 + i * .02), (.118, .118, .008), m, .001)
    elif k.n == 6:
        for i in range(9):
            a = (i - 4) / 4 * 1.12
            k.tube([(0, -.012, -.085), (.075 * math.sin(a), -.045, -.03 + .03 * math.cos(a)), (.118 * math.sin(a), -.062, -.085 + .185 * math.cos(a) ** .8)], [.010, .017, .022], Mat("ceramic", "#d9d2c0", .8, wear=.1, dirt=.4), 8)
        k.lathe([(0, 0), (.05, .0), (.03, .05), (0, .06)], GLASS("#fff0d2", .3, OPAL), 14, c=(0, -.03, .02)), k.lathe(fillet([(0, -.02), (.022, -.012), (.022, .012), (0, .012)], .004), Mat("ceramic", "#d9d2c0", .8, wear=.1, dirt=.4), 14, c=(0, -.022, -.09))
    else:
        slab(k, .16, .05, .05, m, 0, -.10, bev=.004), slab(k, .11, .20, .010, m, 0, .02)
        for x, h in ((-.045, .17), (0, .23), (.045, .17)):
            k.box((x, -.032, -.075 + h / 2), (.034, .028, h), GLASS("#fff0d2", .3, OPAL), .005)
