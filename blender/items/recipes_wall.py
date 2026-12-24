"""Things fixed to buildings. The wall is the plane y = 0, the street is at -y, z is up; the origin is where the thing is screwed on."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import bush, lump, note, screw, sprig
from recipes_plants import _planting

BRASS, STEEL, BLACK, GREY = "#b39a68", "#a9abab", "#1d1e20", "#8d9190"


def GLASS(c="#fff0d2", rough=.35, warm=(.47, .39, .27)):
    """lamp glass. The game lights it with its own colour, so it is as dark and warm as a bulb of 2700 K behind it should look at night"""
    c = lin(c) * warm
    return Mat("ceramic", c, rough, wear=0, dirt=.12, var=.02, dust=.1, glow=True)


def slab(k, w, h, t, m, x=0, z=0, y=0, bev=.002, **kw):
    """a plate or box with its back on the wall; a printed one is a single sheet"""
    if m.label:
        k.decal(m.label, (x, y - t, z), (0, -1, 0), w=w, h=h, mat=m, flat=True)
        return
    k.box((x, y - t / 2, z), (w, t, h), m, bev, **kw)


def disc(k, prof, m, seg=24, x=0, y=0, z=0, **kw):
    """turned part standing out of the wall: profile [(r, distance from the wall)]"""
    with k.at(x, y, z, rx=90):
        k.lathe(prof, m, seg, **kw)


def pipe(k, pts, r, m, seg=10, bend=None, straps=(), n=4):
    P = fillet([np.asarray(p, float) for p in pts], bend or r * 3, n)
    k.tube(P, r, m, seg)
    for p, up in straps:  # p on the pipe's axis, up = the pipe stands
        w = (r * 5.4, .003, .018) if up else (.018, .003, r * 5.4)
        k.box((p[0], -.0015, p[2]), w, m, .0008)
        k.tube([(p[0] - (0 if up else .008), p[1], p[2] - (.008 if up else 0)), (p[0] + (0 if up else .008), p[1], p[2] + (.008 if up else 0))], r + .0022, m, seg, detail=True)
        for s in (-1, 1):
            screw(k, (p[0] + (s * r * 2.1 if up else 0), -.003, p[2] + (0 if up else s * r * 2.1)), (0, -1, 0), .004)


def raised(k, t, f, size, depth, m, x=0, z=0, y=0, rot=0, **kw):
    with k.at(x, y, z, rx=90):
        with k.at(rz=rot):
            k.letters(t, f, size, depth, m, **kw)


def ring(w, h, r=.004, step=.015):
    """points (x, z) round a rounded rectangle, about `step` apart, counter-clockwise"""
    P = rrect(w, h, min(r, w * .45, h * .45), 2)
    P = np.vstack([P, P[:1]])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, L[-1], max(8, int(L[-1] / step)), endpoint=False)
    return np.column_stack([np.interp(t, L, P[:, 0]), np.interp(t, L, P[:, 1])])


def caulk(k, w, h, m=None, r=.0022, x=0.0, z=0.0, rr=.004, Q=None):
    """the bead of sealant run round a plate where it meets the wall, never quite even; Q: points (x, z) of another outline"""
    m = m or Mat("plastic", "#d6d0c2", .62, wear=0, dirt=.6, var=.08)
    Q = ring(w + r, h + r, rr + r) if Q is None else np.asarray(Q, float)
    q = np.column_stack([Q[:, 0], 0 * Q[:, 0], Q[:, 1]])
    wob = vnoise(q, .03, k.seed % 991) - .5
    k.tube(np.column_stack([Q[:, 0] + x, -r * (.25 + .9 * wob), Q[:, 1] + z]), r * (.85 + .5 * wob), m, 5, closed=True, up=(0, 1, 0), detail=True)


def rust_run(k, x, z, y=0.0, length=.03, w=.008, tint="#6c3e22", wall=False):
    """a run of rust down from a screw, on whatever lies below it; wall: on the wall itself, under the thing"""
    k.decal("splat_1", (x, -.0004 if wall else y - .0002, z - length * .45), (0, -1, 0), w=w, h=length, rot=k.u(-3, 3), tint=tint, rough=.75, wear=0, dirt=.25, nu=2, detail=True, flat=wall)


def bolt(k, x, z, y=0.0, r=.0035, m=None, cross=True):
    """a screw head seen from the front with its slot or cross"""
    m = m or Mat("steel", "#9a9a98", .42, wear=0, dirt=.5)
    disc(k, [(r, 0), (r * .92, r * .35), (r * .55, r * .55), (0, r * .58)], m, 8, x, y, z, detail=True)
    a = k.u(0, 180)
    for t in ((a, a + 90) if cross else (a,)):
        with k.at(x, y - r * .56, z, ry=t):
            k.box((0, 0, 0), (r * 1.5, r * .12, r * .3), Mat("rubber", "#121212", .9, wear=0, dirt=0), 0, detail=True)


# ------------------------------------------------------------------ beside the door
@kind("house_number", 8, {"wall_door": 10}, "house number", mount=(1.5, 1.8))
def house_number(k):
    brass = Mat("steel", BRASS, .3, wear=.5, dirt=.35)
    if k.n == 0:
        for i, c in enumerate("1138"):
            raised(k, c, "DMSerifDisplay", .10, .007, brass, (i - 1.5) * .074, 0, -.0015)
    elif k.n == 1:  # one under the other, on pins
        m = Mat("paint", BLACK, .45, wear=.4, dirt=.4)
        for i, c in enumerate("742"):
            raised(k, c, "Oswald", .12, .008, m, 0, (1 - i) * .145, -.012)
            for x in (-.012, .012):
                k.tube([(x, 0, (1 - i) * .145), (x, -.013, (1 - i) * .145)], .002, m, 5, detail=True)
    elif k.n == 2:  # painted tiles in an iron frame
        t, b = Mat("ceramic", "#e9e2cf", .12, wear=.2, dirt=.3), Mat("ceramic", "#1f3f86", .15, wear=0, dirt=.1)
        for i, c in enumerate("2216"):
            slab(k, .078, .108, .009, t.but(tint=t.tint * k.u(.92, 1.04)), (i - 1.5) * .08, 0, 0, .002)
            raised(k, c, "PlayfairDisplay", .066, .0006, b, (i - 1.5) * .08, 0, -.009)
            for z in (-.046, .046):
                slab(k, .07, .004, .0005, b, (i - 1.5) * .08, z, -.009, 0)
        f = Mat("paint", "#26241f", .5, wear=.6, dirt=.4)
        for z in (-.06, .06):
            slab(k, .345, .012, .014, f, 0, z)
        for x in (-.166, .166):
            slab(k, .012, .132, .014, f, x)
    elif k.n == 3:  # enamel
        with k.at(rx=90):
            k.lathe(fillet([(.118, 0), (.12, .004), (.095, .012), (0, .014)], .004), Mat("ceramic", "#1b3f7d", .12, wear=.5, dirt=.3), 36, sy=.62)
            k.lathe([(.108, .0086), (.106, .0101), (.103, .0108)], Mat("ceramic", "#ece8dc", .15, wear=.2), 36, sy=.62, sharp=90)
        raised(k, "55", "AbrilFatface", .072, .002, Mat("ceramic", "#ece8dc", .15, wear=.2, dirt=.2), 0, 0, -.0125)
    elif k.n == 4:
        m = Mat("steel", "#c0c2c2", .32, wear=.1, dirt=.25)
        raised(k, "83", "Anton", .2, .004, m, -.055, 0, -.016), raised(k, "0", "Anton", .2, .004, m, .102, 0, -.016)
        for x in (-.11, -.02, .1):
            k.tube([(x, 0, .05), (x, -.017, .05)], .003, m, 6, detail=True), k.tube([(x, 0, -.05), (x, -.017, -.05)], .003, m, 6, detail=True)
    elif k.n == 5:  # painted board
        slab(k, .4, .15, .022, Mat("wood_finish", "#5b3a22", .5, wear=.7, dirt=.4), bev=.005, div=(4, 1, 2))
        raised(k, "1907", "AlfaSlabOne", .082, .003, Mat("wood_paint", "#e9e2d0", .6, wear=.9, dirt=.3), 0, 0, -.021)
        for x in (-.18, .18):
            screw(k, (x, -.022, 0), (0, -1, 0), .005, Mat("steel", BRASS, .4))
    elif k.n == 6:  # sticky ones from the hardware shop, one slipped
        b, g = Mat("plastic", "#161618", .4, wear=.4, dirt=.4), Mat("steel", "#c9a24a", .35, wear=.3)
        for i, c in enumerate("416"):
            r = (2, -1.5, -19)[i]
            with k.at(i * .066 - .066, 0, (0, .003, -.014)[i], ry=r):
                slab(k, .06, .092, .0016, b, bev=.0004)
                raised(k, c, "ArchivoBlack", .064, .0008, g, 0, 0, -.0016)
    else:  # written out
        m = Mat("paint", "#23211f", .5, wear=.5, dirt=.4)
        raised(k, "nineteen", "Pacifico", .13, .006, m, 0, 0, -.012, width=.46)
        for x in (-.18, 0, .18):
            k.tube([(x, 0, 0), (x, -.013, 0)], .003, m, 6, detail=True)


@kind("doorbell", 5, {"wall_door": 8}, "bell", mount=(1.15, 1.35))
def doorbell(k):
    """brass ring (0), a bell with a camera (1), Victorian rose (2), the cheap plastic one (3), a pull knob (4). Fingers leave grime round every button;
    old brass is brown, bright only where it is rubbed"""
    br = Mat("steel", "#a68b5a", .36, wear=.22, dirt=.6, var=.08, dust=.5)
    pearl = Mat("plastic", "#e4dece", .3, wear=0, dirt=.35, var=.04)      # glazed ceramic crackled like crumpled foil this small
    if k.n == 0:
        disc(k, fillet([(.031, 0), (.031, .003), (.026, .006), (.024, .0055), (.016, .009), (.0125, .009), (.012, .006), (0, .006)], .0015), br, 40)
        disc(k, fillet([(.0105, .005), (.0105, .009), (.006, .0113), (0, .012)], .002), pearl, 24)
        caulk(k, 0, 0, Mat("paint", "#d9d3c4", .7, wear=0, dirt=.6), .0012, Q=np.column_stack([.0315 * np.cos(np.linspace(0, TAU, 28, endpoint=False)), .0315 * np.sin(np.linspace(0, TAU, 28, endpoint=False))]))
        k.touch((0, -.012, 0), .016, 1, dirt=True)
    elif k.n == 1:  # a camera in it
        m, g = Mat("plastic", "#1c1d1f", .45, wear=0, dirt=.4, var=.04, fade=.15, dust=.6), Mat("plastic", "#0c0d10", .12, wear=0, dirt=.15)
        with k.at(rx=90):
            k.prism(rrect(.056, .134, .018, 5), 0, .004, Mat("plastic", "#8d8f8e", .5, wear=0, dirt=.5), .001)      # the bracket behind it
            k.prism(rrect(.052, .13, .016, 5), .002, .024, m, .004, steps=2)
            k.prism(rrect(.045, .056, .014, 5, 0, .031), .0225, .0252, g, .001)
            k.lathe(fillet([(.009, .024), (.0085, .0275), (0, .029)], .002), g, 16, c=(0, .036, 0))
            k.lathe(fillet([(.0165, .023), (.0165, .0258), (.0135, .0262), (.0125, .0245), (0, .0245)], .0006), Mat("plastic", "#b8baba", .3, wear=0, dirt=.5), 24, c=(0, -.032, 0))      # chromed plastic
        disc(k, [(.0013, .0252), (0, .0256)], Mat("ceramic", "#3f7fb8", .2, wear=0, dirt=0), 8, 0, 0, .052, detail=True)      # the little light
        k.touch((0, -.024, -.032), .02, 1, dirt=True)
    elif k.n == 2:  # Victorian
        with k.at(rx=90):
            t = np.linspace(0, TAU, 40, endpoint=False)
            q = .036 * (1 + .10 * np.cos(4 * t)) + .004 * np.cos(8 * t)
            k.prism(np.column_stack([q * np.cos(t), 1.5 * q * np.sin(t)]), 0, .004, br, .0015, steps=2)
            k.lathe(fillet([(.022, .003), (.021, .009), (.015, .011), (.0125, .010), (0, .009)], .002), br, 24)
            k.lathe(fillet([(.0115, .008), (.011, .012), (0, .015)], .002), pearl, 16)
        for z in (-.043, .043):
            bolt(k, k.u(-.0005, .0005), z, -.004, .0033, br, cross=False)
        k.touch((0, -.014, 0), .02, 1, dirt=True)
    elif k.n == 3:  # the cheap one from the hardware shop, hanging off one screw, wired with bell wire, with a note
        p = Mat("plastic", "#d3cbb6", .5, wear=0, dirt=.8, var=.05, fade=.35, dust=.7)
        with k.at(0, 0, 0, ry=k.u(5, 9)):
            with k.at(rx=90):
                k.prism(rrect(.036, .072, .006, 3), 0, .0045, p.but(tint=p.tint * .9), .001)          # the base on the wall
                k.prism(rrect(.034, .07, .008, 3), .0045, .0135, p, .003, steps=2)                    # the cover snapped onto it
            disc(k, fillet([(.0115, .013), (.0115, .0148), (.0095, .0152), (0, .0152)], .0006), p.but(tint=p.tint * .82), 20, 0, 0, .012)
            disc(k, fillet([(.0082, .013), (.0082, .0162), (.005, .0172), (0, .0174)], .0012), Mat("plastic", "#c18a45", .35, wear=0, dirt=.5, var=.05), 18, 0, 0, .012)
            bolt(k, 0, -.026, -.0136, .0021)
            k.touch((0, -.016, .012), .016, 1, dirt=True)
        wire = spline([(.0, -.005, .033), (.002, -.0035, .055), (.0, -.0015, .09), (-.001, -.0012, .12), (0, .002, .135)], 5)
        for s, c in ((-1, "#e2ddd0"), (1, "#c9b9a0")):      # two cores side by side
            k.tube(wire + [s * .0009, 0, 0], .0008, Mat("plastic", c, .5, wear=0, dirt=.6), 4)
        for z in (.07, .11):  # the staples that hold it
            k.box((0, -.0018, z), (.006, .0012, .0012), Mat("galv", "#8d8f8e", .5, wear=0, dirt=.6), 0, detail=True)
        slab(k, .15, .1, .0004, Mat(label="note_2", rough=.85, wear=0, dirt=.25), 0, -.11, bev=0)
        slab(k, .09, .02, .0004, Mat(label="tape_clear", rough=.3, wear=0), 0, -.062, -.0006, bev=0)
    else:  # pull knob
        disc(k, fillet([(.036, 0), (.036, .004), (.03, .008), (.017, .010), (.0125, .018), (.012, .022), (0, .022)], .002), br, 26)
        disc(k, fillet([(.005, .02), (.005, .034), (.012, .037), (.0165, .046), (.012, .056), (0, .058)], .003), br, 20)
        raised(k, "PULL", "BarlowCondensed-Bold", .0065, .0006, br.but(tint=lin("#4a3a20")), 0, -.0255, -.0068)
        k.touch((0, -.05, 0), .02, 1, dirt=True)


@kind("intercom", 4, {"wall_door": 5}, "bell", mount=(1.3, 1.5))
def intercom(k):
    W, H = k.each([(.15, .24), (.13, .30), (.19, .26), (.12, .2)])
    m = [Mat("steel", "#b9bbba", .3, wear=.3, dirt=.35), Mat("plastic", "#1c1d1f", .4, wear=.2, dirt=.4), Mat("steel", BRASS, .32, wear=.6, dirt=.5), Mat("paint", "#cfccc2", .5, wear=.4, dirt=.5)][k.n]
    dark = Mat("rubber", "#111112", .9, wear=0)
    slab(k, W, H, .012 if k.n != 1 else .03, m, bev=.003)
    y = -.012 if k.n != 1 else -.03
    h = H * .52
    w = h * 60 / 110
    x0 = -W / 2 + w / 2 + .012
    slab(k, w, h, .002, Mat(label=f"names_{k.n}", rough=.25, wear=0, dirt=.15), x0, -H / 2 + h / 2 + .014, y, .0004)
    for j in range(5):
        z = -H / 2 + .014 + h * (1 - (4 + j * 21 + 9) / 110)
        disc(k, fillet([(.0085, 0), (.0085, .002), (.0065, .0032), (.006, .0025), (0, .003)], .0005), Mat("steel", "#cfd0cf", .3, wear=.3), 14, x0 + w / 2 + .018, y, z)
    for i in range(6):  # speaker
        for j in range(5):
            disc(k, [(.0022, 0), (0, .0002)], dark, 7, (i - 2.5) * .0095, y, H / 2 - .024 - j * .0095, detail=True)
    for x in (-1, 1):
        for z in (-1, 1):
            screw(k, (x * (W / 2 - .008), y, z * (H / 2 - .008)), (0, -1, 0), .003)
    if k.n == 2:
        slab(k, W + .02, H + .02, .006, Mat("wood_finish", "#4a2f1d", .5, wear=.4), bev=.003)


@kind("letter_box", 6, {"wall_door": 7}, "post", mount=(1.2, 1.4))
def letter_box(k):
    env = Mat("paper", "#eeebe2", .85, wear=.1, dirt=.1)
    if k.n in (0, 3):  # upright with a lid and scroll hooks
        m = Mat("paint", BLACK, .45, wear=.7, dirt=.5) if k.n == 0 else Mat("steel", "#7d4a30", .45, wear=.3, dirt=.6)
        w, h, d = .16, .30, .09
        slab(k, w, h, d, m, bev=.004, div=(2, 1, 3))
        with k.at(0, 0, h / 2, rx=-22 if k.n == 0 else 3):
            k.box((0, -d / 2 - .008, .004), (w + .018, d + .03, .004), m, .0015), k.box((0, -d - .022, -.008), (w + .018, .003, .026), m, .001)
        for x in (-.05, .05):
            k.tube(spline([(x, -.03, -h / 2), (x, -.035, -h / 2 - .03), (x, -.06, -h / 2 - .045), (x, -.09, -h / 2 - .03), (x, -.092, -h / 2 - .005), (x, -.08, -h / 2 - .002)], 4), .003, m, 6)
        if k.n == 0:
            for i in range(2):
                with k.at(-.01 + .02 * i, -.066 + .012 * i, h / 2 - .018, rx=44 - 5 * i, ry=3 - 6 * i):      # leaning out under the lid
                    k.box((0, 0, 0), (.115, .0015, .13), env, 0, (3, 1, 3))
            for x in (-1, 1):       # the ears that the lid turns on
                slab(k, .003, .036, d * .55, m, x * (w / 2 + .003), h / 2 - .004, 0, .001)
            P = [(-.12, -.063, -h / 2 - .028), (.13, -.063, -h / 2 - .024)]
            k.tube(P, .017, Mat("paper", "#cfcbbf", .9, dirt=.2), 12)
        else:
            raised(k, "POST", "PlayfairDisplay", .028, .002, m.but(tint=m.tint * 1.5), 0, .03, -d)
    elif k.n == 1:  # flats: a row of three
        m = Mat("paint", "#8b8f8c", .5, wear=.6, dirt=.5)
        for i in range(3):
            x = (i - 1) * .142
            slab(k, .138, .36, .1, m.but(tint=m.tint * k.u(.93, 1.06)), x, bev=.002)
            slab(k, .122, .22, .003, m, x, -.05, -.1, .001)
            slab(k, .122, .042, .004, m, x, .115, -.1, .001)
            disc(k, fillet([(.009, 0), (.009, .005), (.004, .006), (0, .006)], .001), Mat("steel", "#c0c0be", .3), 14, x + .04, -.103, .03)
            slab(k, .09, .022, .0006, Mat(label="slip_0", rough=.6), x, .072, -.1, 0)
        k.box((.142, -.105, .16), (.1, .03, .0012), env, 0, detail=True)
        slab(k, .44, .012, .11, m, 0, .184, bev=.002)
    elif k.n == 2:  # broad with a hood, post sticking out
        m = Mat("paint", "#efece3", .4, wear=.8, dirt=.5)
        with k.at(ry=90):
            k.prism([(.0, 0), (.09, 0), (.09, -.085), (.02, -.105), (-.085, -.055), (-.105, 0)], -.17, .17, m, .003)
        slab(k, .3, .006, .012, Mat("rubber", "#0c0c0c", .9), 0, .045, -.093, 0)
        for i in range(3):
            with k.at(-.04 + .04 * i, -.098, .05, rx=-20 - 6 * i, ry=k.u(-6, 6)):
                k.box((0, 0, .05), (.21, .0015, .11), env.but(tint=lin(("#efece3", "#d9c39a", "#c9dbe6")[i])), 0, (3, 1, 2))
        k.box((.182, -.05, .05), (.004, .02, .07), Mat("paint", "#b3231d", .4, wear=.6), .001)
    elif k.n == 4:  # locking, modern
        m = Mat("paint", "#3a3d40", .55, wear=.2, dirt=.35)
        slab(k, .28, .4, .12, m, bev=.004)
        slab(k, .262, .24, .003, m, 0, -.065, -.12, .001), slab(k, .262, .008, .006, Mat("rubber", "#0c0c0c", .9), 0, .095, -.12, 0)
        slab(k, .262, .06, .004, Mat("wood", "#9c7448", .6, wear=.2), 0, .14, -.12, .001)
        disc(k, fillet([(.01, 0), (.01, .004), (0, .005)], .001), Mat("steel", "#c0c0be", .3), 16, .1, -.123, .0)
    else:  # basket under a slot: a wire one
        m = Mat("galv", "#8a8d8c", .45, wear=.5, dirt=.5)
        w, h, d = .3, .22, .1
        for z in (-h / 2, 0, h / 2):
            k.tube(fillet([(-w / 2, 0, z), (-w / 2, -d, z), (w / 2, -d, z), (w / 2, 0, z)], .012), .003, m, 6)
        for i in range(11):
            x = -w / 2 + w * i / 10
            k.tube(fillet([(x, 0, -h / 2), (x, -d, -h / 2), (x, -d, h / 2)], .008), .0018, m, 5, detail=i % 2 == 1)
        for i in range(3):
            with k.at(-.03 + .02 * i, -.03 - .018 * i, -h / 2 + .005, ry=k.u(-6, 6), rx=8):
                k.box((0, 0, .09), (.2, .002, .16), env.but(tint=lin(("#efece3", "#cdd9c2", "#e8d6a8")[i])), 0, (2, 1, 2))


@kind("mail_slot", 4, {"wall_door": 5}, "post", mount=(.9, 1.15))
def mail_slot(k):
    m = [Mat("steel", BRASS, .3, wear=.7, dirt=.5), Mat("paint", BLACK, .45, wear=.7, dirt=.4), Mat("steel", "#b9bbba", .3, wear=.3, dirt=.4), Mat("wood_paint", "#d9d2c0", .5, wear=1, dirt=.4)][k.n]
    W, H = k.each([(.27, .085), (.25, .075), (.3, .07), (.26, .09)])
    with k.at(rx=90):
        k.prism(rrect(W, H, .008, 3), 0, .005, m, .0015)
    with k.at(0, -.0045, H * .28, rx=-(0 if k.n not in (1, 3) else 34)):  # the flap
        k.box((0, -.003, -H * .27), (W * .8, .003, H * .54), m, .001)
        if k.n in (0, 2):
            raised(k, "LETTERS", "PlayfairDisplay" if k.n == 0 else "BarlowCondensed-Bold", .014, .0012, m.but(tint=m.tint * .75), 0, -H * .27, -.0045)
        k.tube([(-W * .42, -.002, 0), (W * .42, -.002, 0)], .0035, m, 8)
    if k.n in (1, 3):
        with k.at(.02, -.01, 0, rx=70, ry=0, rz=4):
            k.box((0, 0, .026), (.16, .003, .10), Mat("paper", "#ebe7dc", .85, dirt=.1), 0, (3, 1, 3))
        with k.at(-.01, -.014, -.004, rx=78, rz=-5):
            k.box((0, 0, .018), (.19, .002, .08), Mat("paper", "#b9574a", .5, wear=.2, dirt=.1), 0)
    for x in (-1, 1):
        screw(k, (x * W * .455, -.005, 0), (0, -1, 0), .004, m)


@kind("porch_lamp", 6, {"wall_door": 8}, "lamp", lit=True, mount=(1.8, 2.05))
def porch_lamp(k):
    m = [Mat("paint", BLACK, .45, wear=.7, dirt=.5), Mat("steel", BRASS, .3, wear=.5, dirt=.5), Mat("steel", "#b4b6b6", .35, wear=.2, dirt=.4), Mat("paint", "#5a5d5a", .5, wear=.7, dirt=.6), Mat("paint", "#4a3b2a", .5, wear=.6, dirt=.5), Mat("paint", "#e6e2d6", .4, wear=.7, dirt=.5)][k.n]
    if k.n in (0, 4):  # lantern on an arm
        s0, s1, H = (.055, .085, .2) if k.n == 0 else (.075, .075, .17)
        disc(k, fillet([(.045, 0), (.045, .008), (.03, .016), (0, .018)], .003), m, 22)
        k.tube(spline([(0, -.01, .0), (0, -.06, .035), (0, -.13, .06), (0, -.14, .035)], 5), .008, m, 8) if k.n == 0 else slab(k, .03, .03, .13, m, 0, .02)
        with k.at(0, -.14 if k.n == 0 else -.13, -H - .02 if k.n == 0 else -H * .72):
            g = lambda a, z: [(-a, -a, z), (a, -a, z), (a, a, z), (-a, a, z)]
            k.loft([g(s0 * .93, 0), g(s1 * .93, H)], GLASS(), sharp=20)
            for x in (-1, 1):
                for y in (-1, 1):
                    k.beam((x * s0, y * s0, 0), (x * s1, y * s1, H), .009, .009, m, (0, 1, 0), .001)
            for a, z in ((s0, 0), (s1, H)):
                k.prism(rrect(a * 2 + .018, a * 2 + .018, .002, 1), z - .006, z + .006, m, .002)
            if k.n == 4:
                for f in (.33, .66):
                    for y in (-1, 1):
                        k.box((0, y * s1, H * f), (s1 * 2, .005, .005), m, 0, detail=True), k.box((y * s1, 0, H * f), (.005, s1 * 2, .005), m, 0, detail=True)
            k.loft([g(s1 * 1.35, H + .004), g(s1 * 1.3, H + .012), g(s1 * .45, H + .06), g(s1 * .3, H + .075)], m, sharp=25)
            k.lathe(fillet([(.008, H + .07), (.012, H + .085), (.004, H + .1), (0, H + .108)], .003), m, 10, detail=True)
            k.lathe(fillet([(0, -.03), (.009, -.018), (.02, -.006), (0, -.004)], .003), m, 12, detail=True)
    elif k.n == 1:  # globe
        disc(k, fillet([(.055, 0), (.055, .008), (.042, .02), (.02, .03), (.0, .032)], .004), m, 28)
        k.tube(spline([(0, -.02, 0), (0, -.08, -.02), (0, -.12, .0), (0, -.12, .03)], 5), .008, m, 8)
        k.lathe(fillet([(0, .02), (.03, .025), (.045, .045), (.04, .05), (0, .05)], .003), m, 22, c=(0, -.12, 0))
        t = np.linspace(-1.25, math.pi / 2, 12)
        k.lathe([(0, .125 - .09)] + [(.085 * math.cos(a), .125 + .085 * math.sin(a)) for a in t[:-1]] + [(0, .21)], GLASS("#fff6e6", .2), 26, c=(0, -.12, 0), sharp=120)
    elif k.n == 2:  # up and down cylinder
        slab(k, .07, .1, .02, m, bev=.003), slab(k, .03, .04, .05, m)
        k.lathe(fillet([(.0, -.09), (.034, -.09), (.034, -.1), (.04, -.1), (.04, .1), (.034, .1), (.034, .09), (0, .09)], .002), m, 26, c=(0, -.085, 0))
        for s in (-1, 1):
            k.lathe([(0, s * .092), (.033, s * .092)][::s], GLASS(), 20, c=(0, -.085, 0))
    elif k.n == 3:  # jelly jar in a cage
        disc(k, fillet([(.06, 0), (.06, .02), (.045, .034), (.0, .034)], .004), m, 26)
        disc(k, fillet([(.036, .03), (.038, .1), (.03, .13), (0, .14)], .015, 4), GLASS("#f4ecd8", .15), 22, sharp=80)
        for i in range(4):
            a = i * TAU / 8
            c, s = math.cos(a), math.sin(a)
            k.tube(fillet([(.05 * c, -.03, .05 * s), (.05 * c, -.13, .05 * s), (0, -.155, 0), (-.05 * c, -.13, -.05 * s), (-.05 * c, -.03, -.05 * s)], .02), .0028, m, 5)
        for q in (.06, .1):
            with k.at(rx=90):
                k.tube(circle(.051, 18, q), .0028, m, 5, closed=True, up=(0, 0, 1))
    else:  # schoolhouse half-bowl against the wall
        slab(k, .12, .2, .02, m, bev=.006)
        P = [(0, -.10), (.03, -.095), (.07, -.05), (.085, .0), (.085, .055), (.08, .06)]
        k.lathe(P, GLASS("#fbf3e2", .2), 20, a0=180, a1=360, c=(0, -.018, 0), sharp=80)
        k.lathe(fillet([(.0, .06), (.09, .06), (.09, .066), (0, .066)], .002), m, 24, a0=180, a1=360, c=(0, -.018, 0))
    if k.n in (0, 3):  # a spider lives here
        k.tube([(.06, -.004, -.03), (.02, -.12, -.09)], .0004, Mat("paper", "#cfcfca", .9, wear=0), 3, caps=False, detail=True)


@kind("wall_sign", 8, {"wall_door": 6, "alley": 4, "driveway": 5}, "sign", mount=(1.4, 1.9))
def wall_sign(k):
    W, H = k.each([(.45, .33), (.45, .33), (.4, .293), (.3, .22), (.3, .22), (.3, .22), (.36, .264), (.3, .22)])
    m = Mat("paint", "#d9d8d2", .5, wear=.8, dirt=.5)
    sd = k.seed % 99
    cr = k.each([.03, .0, .02, .0, .012, .0, .0, .02])

    def bent(P):  # one corner was knocked, the middle bows off the wall
        Q = P.copy()
        q = np.clip((P[:, 0] / W + P[:, 2] / H - .55) * 2.2, 0, 1)
        Q[:, 1] -= cr * 1.6 * q ** 2 + .003 * np.cos(P[:, 0] / W * math.pi) + .002 * vnoise(P, .1, sd)
        return Q
    with k.at(ry=k.each([.6, -1.5, 0, 2.5, 0, -1, .5, 1.5])), k.warp(bent):
        if not k.lod:       # made simpler each by itself, the metal would come through the print
            slab(k, W, H, .0016, m, 0, 0, -.001, 0, div=(6, 1, 5), inset=0)
        k.grid(lambda u, v: ((u - .5) * (W - .002), 0 * u - .0032, (v - .5) * (H - .002)), 6, 5, Mat(label=f"wsign_{k.n}", rough=.35, wear=.5, dirt=.45, cut=False), solid=False)
        for x in (-1, 1):
            screw(k, (x * W * .453, -.0032, 0), (0, -1, 0), .006, Mat("rust", "#7a5a44", .8, .4))


@kind("wall_plaque", 2, {"wall_door": 2}, "sign", mount=(1.4, 1.6))
def wall_plaque(k):
    W, H = k.each([(.42, .308), (.36, .264)])
    slab(k, W + .03, H + .03, .012, Mat("steel", "#6a4c2c", .45, wear=.3, dirt=.6), bev=.004)
    slab(k, W, H, .003, Mat(label=f"plaque_{k.n}", rough=.4, metal=.85, wear=0, dirt=.4), 0, 0, -.012, .001)
    for x in (-1, 1):
        for z in (-1, 1):
            disc(k, fillet([(.01, 0), (.009, .005), (0, .008)], .002), Mat("steel", "#8a6638", .4), 12, x * W * .47, -.012, z * H * .46)


@kind("key_box", 4, {"wall_door": 4, "wall_low": 1}, "box", mount=(1.2, 1.6))
def key_box(k):
    bl = Mat("paint", "#1f2022", .45, wear=.7, dirt=.5)
    if k.n == 0:  # for the fire brigade
        slab(k, .125, .125, .08, bl, bev=.004), slab(k, .11, .11, .008, bl, 0, 0, -.08, .002)
        disc(k, fillet([(.016, 0), (.016, .008), (.008, .009), (.008, .005), (0, .005)], .001), Mat("steel", BRASS, .3, wear=.5), 20, 0, -.088, -.015)
        raised(k, "FIRE DEPT", "BarlowCondensed-Bold", .012, .001, Mat("paint", "#b3231d", .5), 0, .032, -.088)
    elif k.n == 1:  # the estate agent's, on a hose bib or railing hook
        slab(k, .02, .06, .004, bl, 0, .05)
        k.tube(fillet([(-.02, -.02, -.0), (-.02, -.02, .045), (.02, -.02, .045), (.02, -.02, 0)], .018, 5), .005, Mat("steel", "#c4c6c6", .25, wear=.2), 9)
        slab(k, .062, .11, .038, Mat("plastic", "#26282b", .4, wear=.5, dirt=.4), 0, -.055, -.001, .008)
        for i in range(4):
            with k.at(0, -.040, -.03 - .017 * i, ry=90):
                k.lathe(fillet([(0, -.012), (.008, -.012), (.008, .012), (0, .012)], .001), Mat("steel", "#b0a070", .4, wear=.4), 12)
    elif k.n == 2:  # push buttons
        slab(k, .07, .125, .045, Mat("paint", "#6a6e70", .5, wear=.5, dirt=.5), bev=.005)
        for i in range(12):
            disc(k, fillet([(.0055, 0), (.0055, .003), (0, .0035)], .0008), Mat("plastic", "#e8e6dd", .4, wear=.2, dirt=.5), 10, (i % 3 - 1) * .018, -.045, .035 - (i // 3) * .018)
        slab(k, .03, .012, .008, Mat("steel", "#b9bbba", .3), 0, -.045, -.045)
        with k.at(0, -.045, -.066, rx=-150):
            k.box((0, .004, .06), (.07, .004, .115), Mat("rubber", "#1a1a1b", .7), .002)
    else:  # an old one, painted over with the wall
        m = Mat("paint", "#c9c0aa", .6, wear=1, dirt=.6)
        slab(k, .16, .22, .07, m, bev=.004), slab(k, .14, .2, .005, m, 0, 0, -.07, .002)
        for z in (-.06, .06):
            k.tube([(-.082, -.072, z - .015), (-.082, -.072, z + .015)], .005, m, 7)
        disc(k, fillet([(.012, 0), (.012, .004), (0, .005)], .001), Mat("rust", "#7a5a44", .8, .4), 14, .05, -.075, 0)


@kind("menu_case", 3, {"wall_door": 1, "restaurant": 2, "cafe": 1}, "sign", mount=(1.35, 1.5))
def menu_case(k):
    m = [Mat("paint", BLACK, .4, wear=.4, dirt=.4), Mat("wood_finish", "#5b3a22", .4, wear=.5, dirt=.4), Mat("steel", BRASS, .3, wear=.4, dirt=.5)][k.n]
    W, H = .30, .40
    slab(k, W, H, .02, Mat("paper", "#cfc8b8", .9, wear=0), bev=0)
    for s in (-1, 1):
        slab(k, .03, H + .06, .045, m, s * (W / 2 + .013), 0, 0, .004), slab(k, W + .056, .03, .045, m, 0, s * (H / 2 + .013), 0, .004)
    slab(k, .235, .336, .001, Mat(label=f"menu_{k.n}", rough=.12, wear=0, dirt=.1), 0, .012, -.021, 0)
    slab(k, .02, .01, .0015, Mat("steel", "#c4c4c0", .3), .1, .17, -.021)
    if k.n == 1:
        slab(k, .12, .025, .001, Mat(label="slip_2", rough=.8), -.04, -.18, -.021, 0)
    disc(k, fillet([(.007, 0), (.007, .004), (0, .005)], .001), Mat("steel", "#b9bbba", .3), 12, W / 2 + .013, -.045, 0)
    k.box((0, -.04, H / 2 + .034), (W + .09, .08, .012), m, .004)


# ------------------------------------------------------------------ low on the wall
@kind("hose_tap", 4, {"wall_low": 7}, "water", mount=(.4, .7))
def hose_tap(k):
    br = Mat("steel", "#8f7440", .45, wear=.4, dirt=.7)
    pi = [br, Mat("galv", "#8d8f8e", .5, wear=.5, dirt=.6), Mat("steel", "#8a5a3c", .45, wear=.2, dirt=.6), br][k.n]
    if k.n in (1, 2):  # the pipe comes up the wall
        pipe(k, [(0, -.03, -.42), (0, -.03, 0), (0, -.075, 0)], .0135, pi, straps=[((0, -.03, -.12), True), ((0, -.03, -.34), True)])
    else:
        disc(k, fillet([(.03, 0), (.028, .004), (.014, .006), (0, .006)], .001), pi, 20)
        k.tube([(0, 0, 0), (0, -.06, 0)], .0125, pi, 10)
    y = -.08
    with k.at(0, y, 0):
        k.lathe(fillet([(0, -.012), (.017, -.012), (.019, .0), (.017, .014), (.011, .02), (.010, .034), (.013, .036), (.013, .042), (0, .044)], .002), br, 16)
        k.tube(fillet([(0, 0, -.002), (0, -.032, -.006), (0, -.045, -.042)], .02, 4), .0125, br, 12)
        with k.at(0, -.045, -.05, rx=-16):
            k.lathe(fillet([(.0, .004), (.0165, .004), (.0165, -.012), (.0125, -.012), (.0125, -.004), (0, -.004)], .001), br, 16)
        k.tube([(0, 0, .04), (0, 0, .058)], .004, br, 7)
        t = np.linspace(0, TAU, 24, endpoint=False)
        q = .027 * (1 + .09 * np.cos(6 * t))
        k.prism(np.column_stack([q * np.cos(t), q * np.sin(t)]), .054, .061, Mat("paint", k.each(["#b3231d", "#2a5a8f", "#b3231d", "#2f6a3a"]), .5, wear=.9, dirt=.5), .002, holes=[circle(.007, 6, 0, .014 * math.cos(a), .014 * math.sin(a)) for a in np.arange(4) * 1.57 + .8])
    if k.n in (0, 3):  # a hose hangs on it
        g = Mat("rubber", k.each(["#2f5f3a", 0, 0, "#8a8f3a"]), .55, wear=.2, dirt=.6)
        n = 5
        k.tube(spline([(0, y - .055, -.06), (.01, y - .06, -.14), (-.06, -.06, -.3), (-.17, -.045, -.2), (-.16, -.04, .02), (0, -.035, .1)], 9), .0085, g, 8)
        for i in range(n):
            r, dz = .15 + .008 * i + k.u(-.01, .01), k.u(-.02, .02)
            t = np.linspace(0, TAU, 44, endpoint=False)
            k.tube(np.column_stack([r * .85 * np.sin(t) + k.u(-.01, .01), -.026 - .017 * i + .004 * np.sin(t * 2 + i), .085 - r * 1.15 + r * 1.15 * np.cos(t) + dz * (1 - np.cos(t))]), .0085, g, 7, closed=True, up=(0, 1, 0))
        slab(k, .05, .03, .1, Mat("paint", "#5a5d5a", .5, wear=.7, dirt=.5), 0, .066)
    else:  # drip below
        k.tube([(0, y - .052, -.063), (0, y - .052, -.069)], .0025, Mat("ceramic", "#c4cccc", .05, wear=0), 6, detail=True)


def _gasmeter(k, x, m, head=False):
    """one meter with its regulator; the pipe comes out of the pavement 0.55 m below"""
    pi = Mat("paint", "#9a9d9a", .5, wear=.7, dirt=.6)
    with k.at(x, -.13, 0):
        k.pillow((0, -.035, 0), (.19, .07, .23), m, .03, (3, 1, 3), puff=.008), k.pillow((0, .035, 0), (.19, .07, .23), m, .03, (3, 1, 3), puff=.008)
        k.box((0, 0, .0), (.205, .008, .245), m, .003)  # flange between the halves
        for q in range(8):
            a = (q % 4 - 1.5) * .05
            screw(k, (a, -.005, .117 if q < 4 else -.117), (0, -1, 0), .004)
        k.box((0, -.08, .045), (.1, .035, .07), m, .004)
        slab(k, .066, .058, .001, Mat(label="dial_2", rough=.1, wear=0, dirt=.1), 0, .045, -.0975)
        for s in (-1, 1):
            k.lathe(fillet([(.022, .11), (.022, .13), (.03, .132), (.03, .155), (.02, .157), (.0, .157)], .002), pi, 8, c=(s * .06, 0, 0), sharp=30)
        # inlet: riser, cock, regulator
        pipe(k, [(-.06, 0, .15), (-.06, 0, .24), (-.16, 0, .24), (-.16, .03, .24), (-.16, .03, -.55)], .015, pi, bend=.028)
        k.lathe(fillet([(.026, -.56), (.026, -.53), (0, -.53)], .003), pi, 12, c=(-.16, .03, 0))
        with k.at(-.16, .03, -.32):
            k.lathe(fillet([(.0, -.03), (.021, -.03), (.024, 0), (.021, .03), (0, .03)], .003), Mat("steel", "#8f7440", .5, wear=.4, dirt=.6), 12)
            k.box((0, -.03, 0), (.012, .02, .034), pi, .002)
        with k.at(-.16, .0, .1, rx=90):
            k.lathe(fillet([(0, -.03), (.03, -.03), (.055, -.012), (.06, -.004), (.06, .004), (.055, .012), (.03, .03), (.016, .034), (.016, .05), (0, .052)], .003), m, 24)
        if head:
            k.tube([(.06, 0, .15), (.06, 0, .42)], .015, pi, 10)
        else:
            pipe(k, [(.06, 0, .15), (.06, 0, .3), (.06, .13, .3)], .015, pi, bend=.028)


@kind("gas_meter", 4, {"wall_low": 7}, "meter", mount=(.55, .55), budget=8000)
def gas_meter(k):
    m = Mat("paint", k.each(["#8f9490", "#a3a69e", "#7f8a88", "#c2b8a0"]), .5, wear=.7, dirt=.6)
    n = k.each([1, 2, 3, 1])
    for i in range(n):
        _gasmeter(k, (i - (n - 1) / 2) * .36, m.but(tint=m.tint * k.u(.88, 1.1)), n > 1)
    if n > 1:
        x0, x1 = -(n - 1) * .18 + .02, (n - 1) * .18 + .28
        pipe(k, [(x0, -.13, .42), (x1, -.13, .42), (x1, .02, .42)], .019, Mat("paint", "#9a9d9a", .5, wear=.7, dirt=.6), bend=.04)
        for x in (x0 + .1, x1 - .1):
            slab(k, .025, .05, .15, Mat("galv", "#8d8f8e", .5), x, .4)
    if k.n == 3:  # guard posts in front would be separate: a tag instead
        slab(k, .07, .045, .0006, Mat(label="caution_0", rough=.6), .0, -.06, -.207, 0)


@kind("electric_meter", 5, {"wall_low": 6, "wall_door": 1, "alley": 1}, "meter", mount=(1.35, 1.6))
def electric_meter(k):
    m = Mat("paint", k.each(["#8f9492", "#a8aaa4", "#8f9492", "#b9b2a0", "#6f7675"]), .5, wear=.6, dirt=.5)
    con = Mat("galv", "#9a9c9b", .45, wear=.3, dirt=.5)
    n = k.each([1, 2, 4, 1, 3])

    def meter(x, z):
        with k.at(x, 0, z):
            slab(k, .2, .3, .09, m, bev=.004), slab(k, .19, .29, .004, m, 0, 0, -.09, .002)
            disc(k, fillet([(.092, .092), (.092, .104), (.084, .106)], .002), Mat("steel", "#b9bbba", .35, wear=.2), 30, 0, 0, .04)
            disc(k, fillet([(.083, .1), (.083, .155), (.076, .168), (.066, .1705)], .004), Mat("ceramic", "#40464a", .06, wear=0, dirt=.1), 30, 0, 0, .04)
            with k.at(0, -.171, .04, rx=90):
                q = circle(.07, k.seg(26, 10))
                k.add(q, [list(range(len(q)))], Mat(label=f"dial_{(k.n + int(x * 10)) % 2}", rough=.05, wear=0, dirt=.05), q[:, :2] / .14 + .5, solid=False)
            slab(k, .03, .012, .006, Mat("steel", "#b9bbba", .3), 0, -.125, -.094)
            k.tube([(.008, -.1, -.12), (.012, -.103, -.15)], .0008, Mat("plastic", "#c8281e", .4), 4, detail=True)
    if n == 1:
        meter(0, 0)
        pipe(k, [(0, -.045, .15), (0, -.045, 1.5)], .02, con, straps=[((0, -.045, .5), True), ((0, -.045, 1.2), True)])
        if k.n == 0:  # the weather head
            k.lathe(fillet([(.021, 1.48), (.028, 1.5), (.034, 1.54), (.02, 1.57), (0, 1.575)], .006), con, 14, c=(0, -.045, 0))
            for i in range(3):
                k.tube(spline([(.012 * (i - 1), -.075, 1.52), (.03 * (i - 1), -.13, 1.47), (.05 * (i - 1), -.17, 1.56)], 5), .004, Mat("rubber", "#1c1c1d", .7), 6)
        pipe(k, [(.05, -.05, -.15), (.05, -.05, -.4), (.05, .02, -.44)], .0135, con)
    else:
        for i in range(n):
            meter(((i % 2 if n == 4 else i) - ((1 if n == 4 else n - 1) / 2)) * .22, (.18 if i < 2 else -.18) if n == 4 else 0)
        z = -.36 if n == 4 else -.18
        slab(k, .24 * (2 if n == 4 else n), .1, .1, m, 0, z - .05, bev=.004)
        pipe(k, [(0, -.05, z - .1), (0, -.05, -1.3)], .03, con, straps=[((0, -.05, z - .3), True)])
        pipe(k, [(.1, -.05, z - .1), (.1, -.05, z - .3), (.35, -.05, z - .3), (.35, -.05, -1.3)], .014, con)
    k.touch((0, 0, -.3), .3, .5, dirt=True)


@kind("dryer_vent", 5, {"wall_low": 6, "wall_high": 2, "alley": 1}, "vent", mount=(.35, 1.2))
def dryer_vent(k):
    """where a clothes dryer blows out: flaps in a plastic frame (0, 3), a hood of thin sheet (1; 2 painted over with the wall), a pipe with a screen (4).
    Sealant round the flange, screws, lint caught where the air comes out, rust run from the screws of the metal ones. Wear stays low:
    on these few large faces it spread in blotches"""
    m = [Mat("plastic", "#d8d2c2", .5, wear=.04, dirt=.75, var=.06, fade=.3, dust=.6), Mat("galv", "#a2a4a2", .45, wear=.12, dirt=.65, var=.1, dust=.6),
         Mat("paint", "#cdc4ae", .62, wear=.08, dirt=.75, var=.06, dust=.7), Mat("plastic", "#6a4a34", .5, wear=.04, dirt=.6, var=.06, fade=.4, dust=.6),
         Mat("steel", "#b5b7b6", .38, wear=.1, dirt=.65, var=.08, dust=.6)][k.n]
    dark = Mat("rubber", "#0d0d0d", .95, wear=0, dirt=0)
    lint = Mat("fleece", "#a29e95", .95, wear=0, dirt=.5, var=.1)
    rusty = k.n in (1, 4)
    sc = Mat("steel", "#8e8f8c", .45, wear=0, dirt=.6) if k.n != 2 else m
    if k.n in (0, 3):  # three flaps in a frame
        slab(k, .16, .16, .005, m, bev=.0015, inset=.004)
        with k.at(rx=90):
            k.prism(rrect(.16, .16, .006, 2), .004, .012, m, .002, holes=[rrect(.13, .138, .003, 2)], steps=2)
        slab(k, .128, .136, .001, dark, 0, 0, -.005, 0)
        for s in (-1, 1):
            slab(k, .008, .13, .03, m, s * .066, 0, -.012, .001)
        for i in range(3):
            o = 22 if i == 1 and k.n == 0 else k.u(1, 6)      # one stuck open on lint
            with k.at(0, -.03, .055 - .042 * i, rx=-o):
                k.box((0, 0, -.021), (.122, .0022, .043), m.but(tint=m.tint * k.u(.94, 1.0)), .0006)
            if o > 10:
                k.box((k.u(-.03, .03), -.03, .055 - .042 * i - .036), (.06, .008, .006), lint, .003, detail=True)
        for x, z in ((-.07, .07), (.07, -.07)):
            bolt(k, x, z, -.012, .003, sc)
        k.box((k.u(-.02, .02), -.014, -.066), (.07, .008, .004), lint, .002, detail=True)      # fluff along the lower edge
        caulk(k, .16, .16, None if k.n == 0 else Mat("plastic", "#cfc8b8", .62, wear=0, dirt=.6, var=.08), rr=.006)
    elif k.n in (1, 2):  # hood
        slab(k, .17, .17, .003, m, bev=.001, inset=.006)
        with k.at(ry=90):
            k.prism([(-.075, 0), (.05, 0), (.05, -.085), (.035, -.095), (-.06, -.035)], -.065, .065, m, .004, steps=2)
        k.tube([(-.064, -.0915, -.041), (.064, -.0915, -.041)], .0022, m, 6)                                       # the rolled lip
        slab(k, .118, .005, .07, dark, 0, -.0515, -.012, 0)
        k.box((k.u(-.03, .03), -.074, -.0535), (.075, .012, .004), lint, .002, detail=True)                  # lint hanging out of the mouth
        for x, z in ((-.074, .074), (.074, .074), (-.074, -.074), (.074, -.074)):
            if k.n == 2 or k.chance(.85):
                bolt(k, x, z, -.003, .0032, sc, cross=k.n == 1)
                if rusty and z < 0 and k.chance(.7):
                    rust_run(k, x, z - .002, -.003, k.u(.025, .05), .007)
        caulk(k, .17, .17, m if k.n == 2 else None, rr=.003)
    else:  # pipe with an elbow and a screen
        disc(k, fillet([(.075, 0), (.075, .003), (.054, .005), (0, .005)], .001), m, 26)
        k.tube(fillet([(0, 0, 0), (0, -.1, 0), (0, -.1, -.09)], .06, 6), .051, m, 22)
        k.lathe([(.0, -.0905), (.046, -.0905)][::-1], dark, 18, c=(0, -.1, 0))
        for q in (.02, .06):
            disc(k, fillet([(.0515, q), (.054, q + .002), (.0515, q + .005)], .001), m, 26, detail=True)
        for i in range(7):  # the screen over the mouth, furred with lint
            k.tube([(-.046 + .0135 * i + .0045, -.1 + .045, -.091), (-.046 + .0135 * i + .0045, -.1 - .045, -.091)], .0009, Mat("galv", "#8d8f8e", .5, wear=0, dirt=.7), 3, detail=True)
        k.box((0, -.1, -.093), (.07, .05, .003), lint, .0015, detail=True)
        for a in (90, 210, 330):
            x, z = .066 * np.cos(np.radians(a)), .066 * np.sin(np.radians(a))
            bolt(k, x, z, -.005, .003, sc)
            if z < 0 and k.chance(.6):
                rust_run(k, x, z - .002, -.005, k.u(.02, .04), .006)
        caulk(k, 0, 0, Q=np.column_stack([.077 * np.cos(np.linspace(0, 2 * np.pi, 32, endpoint=False)), .077 * np.sin(np.linspace(0, 2 * np.pi, 32, endpoint=False))]))
    k.touch((0, -.02, -.08), .12, .8, dirt=True)


@kind("crawl_vent", 4, {"wall_low": 7}, "vent", mount=(.25, .4))
def crawl_vent(k):
    """the vent of the crawl space low in the foundation: a cast grille (0 rusty, 3 painted black), wire mesh in a galvanised frame (1),
    louvres painted with the wall (2). Set in a lip of mortar, rust run down from the screws, soil splashed up from the pavement on its lower part"""
    W, H = k.each([(.4, .2), (.36, .16), (.42, .22), (.3, .3)])
    m = [Mat("rust", "#4e3c31", .8, .4, wear=.15, dirt=.7, var=.12, dust=.6), Mat("galv", "#8d8f8e", .5, wear=.12, dirt=.8, var=.1, dust=.6),
         Mat("paint", "#d3ccb9", .62, wear=.12, dirt=.8, var=.06, dust=.7), Mat("paint", "#2b2c2e", .55, wear=.15, dirt=.75, var=.06, fade=.2, dust=.7)][k.n]
    dark = Mat("rubber", "#0b0b0b", 1, wear=0, dirt=0)
    slab(k, W - .02, H - .02, .002, dark, 0, 0, .0, 0)
    with k.at(rx=90):
        if k.n in (0, 3):  # cast lattice
            a = .032
            holes = []
            nx, ny = int((W - .05) / a / 1.42), int((H - .05) / a / 1.42)
            for i in range(-nx, nx + 1):
                for j in range(-ny, ny + 1):
                    x, y = i * a * .74, j * a * .74
                    if (i + j) % 2 == 0 and abs(x) < W / 2 - .038 and abs(y) < H / 2 - .038:
                        s = a * .60 if k.n == 0 else a * .5
                        holes.append([(x + s, y), (x, y + s), (x - s, y), (x, y - s)] if k.n == 0 else circle(s, 7, 0, x, y)[:, :2])
            k.prism(rrect(W, H, .004, 1), .002, .009, m, .0012, holes=holes)
        elif k.n == 1:  # wire mesh in a frame
            k.prism(rrect(W, H, .003, 1), .0, .008, m, .001, holes=[rrect(W - .05, H - .05, .003, 1)])
            for i in range(int((W - .05) / .0127)):
                x = -(W - .05) / 2 + .0127 * (i + .5)
                k.tube([(x, -(H - .05) / 2, .004), (x, (H - .05) / 2, .004)], .0007, m, 3, caps=False, detail=True)
            for i in range(int((H - .05) / .0127)):
                y = -(H - .05) / 2 + .0127 * (i + .5)
                k.tube([(-(W - .05) / 2, y, .0045), ((W - .05) / 2, y, .0045)], .0007, m, 3, caps=False, detail=True)
        else:  # louvres
            k.prism(rrect(W, H, .003, 1), .0, .012, m, .001, holes=[rrect(W - .05, H - .05, .003, 1)])
            for i in range(6):
                with k.at(0, (i - 2.5) * .028, .009, rx=-42):
                    k.box((0, 0, 0), (W - .048, .026, .002), m, .0005)
    sc = Mat("rust", "#6e5040", .8, .4, wear=0, dirt=.6) if k.n != 2 else m
    for x in (-1, 1):
        for z in (-1, 1):
            bolt(k, x * (W / 2 - .012), z * (H / 2 - .012), -.010 if k.n != 1 else -.008, .004, sc, cross=False)
            if z < 0 and k.n != 2 and k.chance(.65):
                rust_run(k, x * (W / 2 - .012), -H / 2 + .001, 0, k.u(.045, .09) * H, .012, wall=True)      # short: the vent keeps its old height
    caulk(k, W, H, Mat("concrete", "#a9a396", .9, wear=0, dirt=.7, var=.1), .004, rr=.004)       # the mortar it is set in
    k.touch((0, -.01, -H / 2), W * .55, .9, dirt=True)
    if k.n == 2:  # one leaf that the wind has pushed between two louvres; five of them on the face of every vent looked stuck on
        sprig(k, "litter_0", (k.u(-W / 4, W / 4), -.004, -H / 2 + .055), (.5, -.55, .4), .022, (0, -1, .5), 0)
    elif k.n == 1:  # a cobweb in a corner of the mesh, and dust caught low in it
        k.tube([(-W / 2 + .03, -.009, H / 2 - .03), (-W / 2 + .07, -.009, H / 2 - .026)], .0003, Mat("paper", "#cfcfca", .9, wear=0), 3, caps=False, detail=True)


def chain(k, a, b, n, m, r=.0011, sag=.03):
    """a chain of n links hanging between a and b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n + 1)
    P = a * (1 - t)[:, None] + b * t[:, None]
    P[:, 2] -= sag * 4 * t * (1 - t)
    u = np.linspace(0, TAU, 6, endpoint=False)
    for i in range(n):
        c, d = (P[i] + P[i + 1]) / 2, P[i + 1] - P[i]
        L = np.linalg.norm(d)
        d = d / L
        e = np.cross(d, (0, 1.0, 0) if i % 2 else (1.0, 0, 0))
        e /= max(np.linalg.norm(e), 1e-9)
        k.tube(c + np.outer(np.cos(u), d) * L * .62 + np.outer(np.sin(u), e) * L * .3, r, m, 3, closed=True, detail=True)


@kind("fire_connection", 3, {"wall_low": 4, "wall_door": 1}, "fire", mount=(.85, 1.05))
def fire_connection(k):
    """where the fire brigade pumps into the sprinklers: a cast brass Siamese on a round plate (0; 1 painted red), a single inlet (2). Caps hang on
    chains, the plate has its word cast in; the brass has gone brown, darkest in the hollows by the wall, the paint chalky"""
    tint = ["#9a7a45", "#8e2b23", "#aeb0b0"][k.n]
    b = [Mat("steel", tint, .4, wear=.15, dirt=.6, var=.1, dust=.5), Mat("paint", tint, .55, wear=.1, dirt=.6, var=.07, fade=.3, dust=.6), Mat("steel", tint, .34, wear=.08, dirt=.55, var=.06, dust=.5)][k.n]
    cap = Mat("paint", "#952a22", .55, wear=.1, dirt=.55, var=.08, fade=.35, dust=.6) if k.n != 1 else Mat("steel", "#9a7a45", .4, wear=.15, dirt=.6, var=.1, dust=.5)
    hollow = (lambda c: lambda V: lin(c) * (.58 + .42 * np.clip(V[:, 2] / .09, 0, 1))[:, None])(tint if k.n != 1 else "#8e2b23")
    ch = Mat("steel", "#6f6a5e", .5, wear=0, dirt=.6, var=.1)
    disc(k, fillet([(.15, 0), (.15, .005), (.144, .0085), (.136, .0085), (.131, .0062), (.095, .0062), (.09, .0095), (0, .0095)], .0015, 1), b, 40)
    raised(k, "STANDPIPE" if k.n == 2 else "AUTO SPKR", "Oswald", .019, .0045, b, 0, -.112, -.0062)
    for x in (-.115, .115):
        bolt(k, x, .0, -.0062, .0045, b, cross=False)
    if k.n != 2:
        for s in (-1, 1):
            with k.at(s * .035, -.02, 0, rx=90, ry=0):
                with k.at(ry=s * 30):
                    k.lathe(fillet([(.04, -.01), (.04, .06), (.046, .064), (.046, .085), (.04, .087), (0, .087)], .003), b, 22, tint=hollow)
                    k.lathe(fillet([(.047, .08), (.052, .084), (.052, .108), (.046, .114), (0, .114)], .003), cap, 22)
                    for q in range(3):  # lugs
                        a = q * TAU / 3 + .5 + s * .3
                        k.box((.055 * math.cos(a), .055 * math.sin(a), .096), (.014, .014, .012), cap, .003)
                    k.box((0, -.0525, .1), (.006, .004, .008), cap, .001)      # the eye for the chain
            chain(k, (s * .085, -.1066, -.054), (s * .03, -.03, -.05), 7, ch, sag=.035)
    else:
        disc(k, fillet([(.045, .01), (.045, .05), (.054, .055), (.054, .08), (.047, .085), (0, .085)], .003), b, 30, tint=hollow)
        disc(k, fillet([(.018, .083), (.018, .1), (0, .101)], .002), b, 6)
        chain(k, (.0, -.07, -.054), (.035, -.02, -.07), 7, ch, sag=.05)
    # the plate above, its screws rusting
    z = .27
    slab(k, .19, .19, .003, Mat("paint", "#8f8f8a", .55, wear=.05, dirt=.6, var=.06), 0, z, bev=.001, inset=.004)
    slab(k, .186, .186, .0008, Mat(label=f"fdc_{k.each([0, 0, 1])}", rough=.45, wear=.1, dirt=.45), 0, z, -.003, 0)
    for x in (-.08, .08):
        bolt(k, x, z + .08, -.0038, .0038, Mat("steel", "#8d8e8b", .45, wear=0, dirt=.6))
        if k.chance(.7):
            rust_run(k, x, z + .077, -.0038, k.u(.03, .07), .009)


@kind("phone_box", 4, {"wall_low": 5, "wall_high": 2, "alley": 2}, "wires", mount=(.9, 1.4))
def phone_box(k):
    """where the telephone line comes into a house: a box of grey plastic with a hinged cover and a screw to lock it, gone chalky in the sun;
    the drop line comes down from above, the house wires and the earth wire go out below, clipped to the wall, never tidied"""
    m = Mat("plastic", k.each(["#a5a69c", "#8d8a7e", "#b3ae9e", "#7c7f7e"]), .6, wear=0, dirt=.7, var=.06, fade=.45, dust=.8)
    W, H, D = k.each([(.2, .28, .09), (.3, .36, .11), (.13, .2, .06), (.24, .24, .09)])
    slab(k, W, H, D * .5, m.but(tint=m.tint * .9), bev=.003)
    with k.at(0, -D * .45, 0, rx=90):      # the cover, rounded, with two ribs
        k.prism(rrect(W + .008, H + .008, .012, 3), 0, D * .55, m, .008, steps=2)
    for zz in (.32, -.12):
        slab(k, W * .82, .006, .003, m, 0, H * zz, -D, .0015)
    k.tube([(-W / 2 - .006, -D * .45, -H * .4), (-W / 2 - .006, -D * .45, H * .4)], .005, m, 8)               # the hinge
    slab(k, W * .5, .02, .004, m, 0, -H * .3, -D, .002)
    if k.n in (0, 1):
        slab(k, W * .5, W * .19, .0008, Mat(label=f"maker_{4 + k.n}", rough=.55, wear=.1, dirt=.5), 0, H * .12, -D, 0)
    bl, gr = Mat("rubber", "#1c1c1d", .6, wear=0, dirt=.55), Mat("plastic", "#8d8f8c", .55, wear=0, dirt=.6)
    clip = Mat("plastic", "#2a2a2a", .5, wear=0, dirt=.5)
    n = k.each([3, 5, 2, 4])
    for i in range(n):  # cables that were never tidied
        x = (i - (n - 1) / 2) * W * .7 / n
        c = (bl, gr, bl, Mat("plastic", "#d8d4c6", .5, wear=0, dirt=.6), bl)[i]
        s = k.u(-.1, .1)
        k.lathe(fillet([(.008, -H / 2 + .004), (.008, -H / 2 - .008), (.005, -H / 2 - .012)], .002), Mat("rubber", "#202020", .8, wear=0, dirt=.5), 8, c=(x, -D * .4, 0), detail=True)
        k.tube(spline([(x, -D * .4, -H / 2 + .005), (x + k.u(-.02, .02), -D * .4 - .02, -H / 2 - .08), (x + s * .5, -.02, -H / 2 - .22), (x + s, -.006, -H / 2 - .4), (x + s, -.006, -H / 2 - .58), (x + s, .012, -H / 2 - .62)], 5), (.0035, .003, .0045, .003, .0035)[i], c, 6)
        for z in (-H / 2 - .45,):
            k.box((x + s, -.007, z), (.016, .012, .008), clip, .002, detail=True)
    k.tube(spline([(W * .3, -D * .4, H / 2), (W * .3, -.03, H / 2 + .1), (W * .3 + .02, -.006, H / 2 + .25), (W * .3 + .015, -.006, H / 2 + .76), (W * .3 + .015, .012, H / 2 + .8)], 5), .004, bl, 6)
    for z in (H / 2 + .4, H / 2 + .65):
        k.box((W * .3 + .016, -.007, z), (.016, .012, .008), clip, .002, detail=True)
    k.tube(spline([(-W * .38, -D * .3, -H / 2), (-W * .4, -.01, -H / 2 - .1), (-W * .42, -.003, -H / 2 - .5), (-W * .42, .006, -H / 2 - .56)], 5), .0016, Mat("steel", "#8c5a3a", .4, wear=0, dirt=.5), 5)   # the earth wire, bare copper
    if k.n in (0, 3):  # a loop left over
        t = np.linspace(0, TAU, 20, endpoint=False)
        for i in range(3):
            k.tube(np.column_stack([.07 * np.cos(t) + W / 2 + .03, -.012 - .007 * i + 0 * t, .08 * np.sin(t) - H / 2 - .02 + k.u(-.01, .01)]), .0033, bl, 5, closed=True, up=(0, 1, 0))
    bolt(k, W * .32, -H * .3, -D - .001, .0042, Mat("steel", "#8d8e8b", .45, wear=0, dirt=.6), cross=False)      # the screw that keeps it shut; drawn after the cables, which keep their old random places
    if k.n == 1:
        slab(k, .09, .06, .0006, Mat(label="stick_9", rough=.5), .06, -.02, -D - .0006, 0)
    elif k.paint and k.chance(.5):      # a sticker on some of the others
        k.decal(f"stick_{int(k.u(0, 12))}", (k.u(-.25, .25) * W, -D, k.u(-.3, .0) * H), (0, -1, 0), w=.06, rot=k.u(-8, 8), wear=.2, dirt=.4, detail=True)


@kind("outdoor_socket", 4, {"wall_low": 5, "wall_door": 1, "roof": 1}, "wires", mount=(.35, .6))
def outdoor_socket(k):
    m = [Mat("galv", "#9da09e", .45, wear=.3, dirt=.5), Mat("plastic", "#c9ccca", .3, wear=.1, dirt=.5), Mat("paint", "#d6cfbd", .55, wear=1, dirt=.6), Mat("plastic", "#8d908e", .5, wear=.3, dirt=.6)][k.n]
    slab(k, .07, .115, .05, m, bev=.004), slab(k, .078, .122, .005, m, 0, 0, -.05, .0015)
    if k.n in (0, 2):  # flip lid, open on one
        with k.at(0, -.056, .05, rx=-(118 if k.n == 0 else 3)):
            k.box((0, -.004, -.05), (.066, .006, .1), m, .003)
        if k.n == 0:
            f = Mat("plastic", "#cfcabb", .4, dirt=.3)
            for z in (-.02, .02):
                disc(k, fillet([(.0165, 0), (.0165, .0025), (0, .003)], .001), f, 18, 0, -.055, z)
                for x in (-.006, .006):
                    slab(k, .002, .008, .0004, Mat("rubber", "#0c0c0c", .9), x, z + .003, -.058, 0, detail=True)
    else:  # bubble cover, cord out of the bottom
        slab(k, .08, .125, .045, m.but(rough=.2), 0, 0, -.055, .012)
        c = Mat("rubber", ("", "#d8611c", "", "#1c1c1d")[k.n], .5, dirt=.4)
        k.tube(spline([(0, -.08, -.06), (.01, -.09, -.14), (.05, -.05, -.26), (.12, -.03, -.31), (.3, -.03, -.32), (.5, -.02, -.33)], 6), .0045, c, 7)
    pipe(k, [(0, -.026, -.057 if k.n in (0, 2) else .057), (0, -.026, -.36 if k.n in (0, 2) else .6)], .0105, Mat("galv", "#9da09e", .45, wear=.3, dirt=.5), straps=[((0, -.026, -.22 if k.n in (0, 2) else .4), True)])


@kind("conduit_run", 5, {"wall_low": 4, "alley": 4, "wall_high": 1}, "wires", mount=(.5, .8))
def conduit_run(k):
    g = Mat("galv", "#a0a2a1", .42, wear=.3, dirt=.5)
    p = Mat("paint", k.each(["#8d918f", "#b9b1a0", "#8d918f", "#5a5f60", "#c9c2b2"]), .5, wear=.7, dirt=.6)
    if k.n == 0:
        slab(k, .25, .35, .1, p, bev=.003), slab(k, .235, .335, .005, p, 0, 0, -.1, .002)
        slab(k, .06, .04, .0008, Mat(label="caution_1", rough=.5), 0, .08, -.105, 0)
        for i, x in enumerate((-.08, 0, .08)):
            z = (1.7, 1.45, 1.9)[i]
            pipe(k, [(x, -.03, .17), (x, -.03, .5), (x + .1 * i, -.03, .6), (x + .1 * i, -.03, z), (x + .1 * i, .02, z + .05)], (.0135, .0105, .017)[i], g, straps=[((x + .1 * i, -.03, 1.0 + .1 * i), True)], bend=.06)
    elif k.n == 1:  # a disconnect with its handle
        slab(k, .2, .3, .12, p, bev=.003), slab(k, .19, .29, .004, p, 0, 0, -.12, .002)
        k.beam((.108, -.06, -.02), (.125, -.06, .08), .02, .03, Mat("paint", "#b3231d", .5, wear=.8), (0, 1, 0), .004)
        slab(k, .09, .06, .0008, Mat(label="caution_1", rough=.5), 0, .04, -.124, 0)
        pipe(k, [(0, -.05, .15), (0, -.05, 1.6), (0, .02, 1.66)], .02, g, straps=[((0, -.05, .7), True), ((0, -.05, 1.3), True)])
        pipe(k, [(-.05, -.05, -.15), (-.05, -.05, -.32), (-.5, -.05, -.32), (-.5, .02, -.32)], .0135, g, straps=[((-.3, -.05, -.32), False)])
        slab(k, .19, .036, .0006, Mat(label="addr_1", rough=.7), 0, -.08, -.1246, 0)
    elif k.n == 2:  # junction boxes in a row
        for x, z in ((0, 0), (.6, 0), (.6, .8)):
            slab(k, .11, .11, .05, g, x, z, bev=.002), slab(k, .105, .105, .003, g, x, z, -.05, .001)
            for s in (-1, 1):
                screw(k, (x + s * .042, -.053, z + s * .042), (0, -1, 0), .003)
        pipe(k, [(.055, -.025, 0), (.545, -.025, 0)], .0105, g, straps=[((.3, -.025, 0), False)])
        pipe(k, [(.6, -.025, .055), (.6, -.025, .745)], .0105, g, straps=[((.6, -.025, .4), True)])
        pipe(k, [(0, -.025, .055), (0, -.025, 1.5), (0, .02, 1.54)], .0135, g, straps=[((0, -.025, .5), True), ((0, -.025, 1.2), True)])
        pipe(k, [(-.055, -.025, 0), (-.25, -.025, 0), (-.25, -.025, -.35)], .0105, g)
    elif k.n == 3:  # a loom of black pipes with a ladder of brackets
        bl = Mat("rubber", "#232324", .6, wear=.1, dirt=.6)
        for i in range(4):
            x = (i - 1.5) * .045
            pipe(k, [(x, -.045, -.45), (x, -.045, 1.2 + .06 * i), (x + .3, -.045, 1.5 + .06 * i), (x + .3, .02, 1.55 + .06 * i)], .014 + .003 * (i % 2), bl, bend=.08)
        for z in (-.2, .4, .95):
            slab(k, .24, .03, .025, g, 0, z), slab(k, .24, .03, .004, g, 0, z, -.063)
    else:  # painted with the house
        slab(k, .16, .2, .07, p, bev=.003), slab(k, .15, .19, .003, p, 0, 0, -.07, .001)
        pipe(k, [(0, -.03, .1), (0, -.03, 1.2), (-.3, -.03, 1.5), (-.3, .02, 1.55)], .0135, p, straps=[((0, -.03, .6), True)], bend=.07)
        pipe(k, [(.04, -.03, -.1), (.04, -.03, -.55)], .0135, p, straps=[((.04, -.03, -.35), True)])
        k.tube(spline([(.06, -.03, .1), (.1, -.05, .3), (.085, -.01, .7), (.1, -.008, 1.5)], 6), .004, Mat("rubber", "#1c1c1d", .6), 6)


@kind("downspout", 5, {"wall_low": 6, "alley": 3}, "water", mount=(0, 0))
def downspout(k):
    m = [Mat("galv", "#8f9291", .5, wear=.5, dirt=.6), Mat("steel", "#5f8272", .7, .3, wear=.1, dirt=.4, var=.2), Mat("paint", "#d6cfbd", .5, wear=1, dirt=.6), Mat("paint", "#2f3234", .5, wear=.8, dirt=.6), Mat("rust", "#5a4236", .8, .4, wear=.2, dirt=.5)][k.n]
    H, r = k.each([3.1, 2.9, 3.3, 3.0, 2.8]), .04
    y = -.06
    if k.n in (0, 2):  # square, folded
        def sq(z, yy=y, s=1.0):  # rolled with ribs, as they all are
            a, b, d = .038 * s, .028 * s, .0028
            f = [(-a + 2 * a * t, -b + (d if i % 2 else 0)) for i, t in enumerate((0, .16, .22, .40, .46, .54, .60, .78, .84, 1))]
            f = [(x, -b + d * (i in (2, 3, 6, 7))) for i, (x, _) in enumerate(f)]
            e = [(a - d * (i in (1, 2)), -b + 2 * b * t) for i, t in enumerate((.3, .4, .6, .7))]
            r = f + e
            return [(x, yy + q, z) for x, q in r + [(-x, -q) for x, q in r]]
        k.loft([sq(.12), sq(H * .5)], m, sharp=20), k.loft([sq(H * .5 - .04, y, 1.05), sq(H - .1, y)], m, sharp=20)
        k.loft([[(-.038, y - .028, H - .1), (.038, y - .028, H - .1), (.038, y + .028, H - .1), (-.038, y + .028, H - .1)], [(-.038, y - .028, H + .02), (.038, y - .028, H + .02), (.038, y + .028, H - .07), (-.038, y + .028, H - .07)], [(-.038, .02, H + .02), (.038, .02, H + .02), (.038, .02, H - .05), (-.038, .02, H - .05)]], m, sharp=20)
        a = [(-.038, y - .028, .13), (.038, y - .028, .13), (.038, y + .028, .13), (-.038, y + .028, .13)]
        k.loft([a, [(-.038, y - .06, .07), (.038, y - .06, .07), (.038, y + .01, .03), (-.038, y + .01, .03)], [(-.042, y - .13, .055), (.042, y - .13, .055), (.042, y - .12, .004), (-.042, y - .12, .004)]], m, caps=(False, True), sharp=20)
    else:
        z0 = 1.1 if k.n != 1 else .1
        k.tube([(0, y, z0), (0, y, H - .06), ] , r, m, 16), k.tube(fillet([(0, y, H - .08), (0, y, H), (0, .03, H)], .05, 4), r * 1.04, m, 16)
        if k.n != 1:  # cast-iron boot, thicker, into the pavement
            b = Mat("rust", "#4f3c32", .8, .4, wear=.2, dirt=.6) if k.n == 4 else m
            k.lathe(fillet([(.05, 0), (.05, .02), (.046, .03), (.046, 1.05), (.056, 1.06), (.056, 1.14), (.044, 1.145), (.042, 1.1)], .003), b, 18, c=(0, y, 0))
            for q in (.35, .7):
                k.lathe(fillet([(.047, q - .012), (.052, q - .01), (.052, q + .01), (.047, q + .012)], .002), b, 18, c=(0, y, 0))
        else:
            k.tube(fillet([(0, y, .12), (0, y, .06), (0, y - .1, .04)], .05, 4), r * 1.04, m, 16)
        for z in (H * .45, H * .72):
            k.lathe(fillet([(r, z - .015), (r + .005, z - .013), (r + .005, z + .013), (r, z + .015)], .001), m, 16, c=(0, y, 0), detail=True)
    for z in (H * .3, H * .62, H * .9):
        slab(k, .13, .025, .003, m, 0, z, bev=.0005)
        for s in (-1, 1):
            k.box((s * .0445, y / 2, z), (.003, abs(y) + .02, .025), m, 0), screw(k, (s * .057, -.003, z), (0, -1, 0), .004)
        k.box((0, y - .043 if k.n not in (0, 2) else y - .031, z), (.092, .003, .025), m, 0)
    k.touch((0, y, .1), .35, .7, dirt=True)


@kind("wall_ashtray", 2, {"wall_door": 1, "restaurant": 1, "wall_low": 1}, "box", mount=(.95, 1.05))
def wall_ashtray(k):
    m = Mat("steel", "#b0b2b1", .35, wear=.4, dirt=.6) if k.n == 0 else Mat("paint", BLACK, .5, wear=.7, dirt=.6)
    if k.n == 0:
        k.lathe(fillet([(0, -.16), (.035, -.16), (.035, .14), (.0, .15)], .004), m, 22, c=(0, -.045, 0))
        for i in range(5):
            disc(k, [(.0045, .0), (0, .0002)], Mat("rubber", "#0c0c0c", .9), 8, (i - 2) * .011, -.0802 + .0016 * abs(i - 2) ** 1.5, .1)
        slab(k, .05, .3, .012, m, bev=.002)
        k.beam((0, -.08, .118), (0, -.105, .112), .05, .003, m, (0, 0, 1), .001)
    else:
        slab(k, .22, .2, .09, m, bev=.004)
        slab(k, .2, .018, .002, Mat("rubber", "#0c0c0c", .9), 0, .06, -.0895, 0)
        k.box((0, -.05, .106), (.24, .12, .012), m, .004)
        raised(k, "BUTTS", "BarlowCondensed-Bold", .028, .0012, Mat("paint", "#d8d5ca", .6, wear=.8), 0, -.01, -.09)
    for i in range(3):
        x = k.u(-.03, .03)
        with k.at(x, -.088 if k.n == 0 else -.1, .115 if k.n == 0 else .114, rx=80, rz=k.u(0, 180)):
            k.lathe([(0, 0), (.0038, 0), (.0038, .02), (0, .02)], Mat("paper", "#c98a4a" if i % 2 else "#e6e2d8", .9), 7, detail=True)


# ------------------------------------------------------------------ high on the wall
@kind("barn_lamp", 4, {"wall_high": 5}, "lamp", lit=True, mount=(2.8, 3.5))
def barn_lamp(k):
    m = [Mat("paint", "#23401f", .35, wear=.6, dirt=.4), Mat("paint", BLACK, .35, wear=.5, dirt=.4), Mat("galv", "#a2a5a3", .4, wear=.3, dirt=.5), Mat("paint", "#a3261c", .35, wear=.6, dirt=.4)][k.n]
    disc(k, fillet([(.05, 0), (.05, .006), (.035, .018), (0, .02)], .003), m, 24)
    L = k.each([.42, .34, .5, .3])
    P = spline([(0, -.01, 0), (0, -.05, .07), (0, -L * .5, .15), (0, -L * .92, .09), (0, -L, -.0)], 6)
    k.tube(P, .0105, m, 10)
    with k.at(0, -L, 0, rx=(6, 0, -18, 0)[k.n]):
        R = k.each([.17, .14, .19, .13])
        k.lathe(fillet([(.0, .005), (.024, .004), (.03, -.05), (.05, -.066), (R * .62, -.085), (R * .97, -.135), (R, -.145), (R - .003, -.147), (R * .94, -.137), (R * .6, -.09), (.044, -.071), (.0, -.071)], .004), m, 32)
        k.lathe([(R * .93, -.138), (R * .59, -.0915), (.045, -.0725), (0, -.0725)], Mat("ceramic", "#efece2", .25, wear=.2, dirt=.3), 32)
        t = np.linspace(-math.pi / 2, .9, 8)
        k.lathe([(0, -.151)] + [(.028 * math.cos(a), -.123 + .028 * math.sin(a)) for a in t[1:]] + [(.013, -.08), (0, -.08)], GLASS("#fff2d8", .15), 16, sharp=90)


@kind("camera", 5, {"wall_high": 4, "wall_door": 2}, "camera", mount=(2.6, 3.6))
def camera(k):
    """bullet on an arm (0, 3), dome under an arm (1) or on a plate (4), floodlight with an eye (2). Housings of cast aluminium or plastic that the
    sun has chalked, dust on everything that faces up, a seam at every joint, screws, the cable in a drip loop, the maker's name on the side"""
    c = k.each(["#dedcd3", "#e2e0d8", "#26272a", "#d4d1c6", "#dedcd3"])
    w = Mat("plastic", c, .45, wear=.03, dirt=.55, var=.05, fade=.35, dust=.8)
    seam = Mat("rubber", "#2a2a2a", .8, wear=0, dirt=.3)
    g = Mat("ceramic", "#0b0c0f", .05, wear=0, dirt=.2)
    sc = Mat("steel", "#9a9b98", .45, wear=0, dirt=.6)
    if k.n in (0, 3):  # bullet on an arm
        disc(k, fillet([(.044, 0), (.044, .014), (.04, .02), (.034, .022), (0, .022)], .002), w, 28)        # the junction box on the wall
        disc(k, [(.0442, .0095), (.0442, .0105)], seam, 28, detail=True)
        for a in (30, 150, 270):
            bolt(k, .034 * math.cos(math.radians(a)), .034 * math.sin(math.radians(a)), -.0195, .0026, sc)
        k.tube(fillet([(0, -.015, 0), (0, -.05, 0), (0, -.075, -.02)], .015), .0105, w, 12)
        disc(k, fillet([(.016, 0), (.016, .008), (.012, .012)], .003), w, 16, 0, -.075 + .005, -.02)   # the ball joint
        with k.at(0, -.08, -.035, rx=78, rz=k.each([25, 0, 0, -30])):
            k.lathe(fillet([(0, -.055), (.027, -.055), (.03, -.045), (.031, -.04), (.033, .09), (.03, .092), (.028, .086), (0, .086)], .004), w, 28)
            k.lathe([(.0312, -.041), (.0318, -.038), (.0318, -.035), (.0312, -.032)], seam, 28, detail=True)     # where the back cap screws on
            k.lathe([(.0275, .087), (.022, .0878), (.0, .0886)], g, 24)
            k.lathe([(.012, .0878), (.0105, .0895), (.0, .090)], Mat("ceramic", "#1d2430", .03, wear=0, dirt=.05), 16)      # the lens behind the glass
            k.loft([[(x * .036, y, z) for x, y in ((-1, .012), (-.8, .031), (.8, .031), (1, .012), (1.04, .014), (.84, .035), (-.84, .035), (-1.04, .014))] for z in (-.05, .118)], w, sharp=25)
            for i in range(8):
                a = i * TAU / 8
                k.lathe([(.0028, .0885), (0, .0892)], Mat("ceramic", "#3a1518", .1, wear=0), 6, c=(.019 * math.cos(a), .019 * math.sin(a), 0), detail=True)
            k.decal("badge_2", (.0332, 0, .03), (1, 0, 0), (0, 0, 1), w=.034, rot=90, tint="#7e807e", rough=.4, wear=0, dirt=.3, detail=True)      # the maker's name in grey on its side
        k.tube(spline([(.012, -.045, -.006), (.040, -.044, -.040), (.056, -.034, -.078), (.052, -.016, -.092), (.050, .004, -.086)], 5), .0026, Mat("rubber", "#1e1f21", .55, wear=0, dirt=.4), 6)
        with k.at(.050, 0, -.086):
            disc(k, fillet([(.009, 0), (.009, .004), (.006, .006), (0, .006)], .001), w, 12)
        caulk(k, 0, 0, None, .0016, Q=np.column_stack([.0455 * np.cos(np.linspace(0, TAU, 30, endpoint=False)), .0455 * np.sin(np.linspace(0, TAU, 30, endpoint=False))]))
    elif k.n in (1, 4):  # dome under an arm or on a plate
        dome = Mat("ceramic", "#1a1c21", .04, wear=0, dirt=.3, dust=.5)
        with k.at(0, -.1 if k.n == 1 else 0, 0, rx=0 if k.n == 1 else 90):
            if k.n == 1:
                slab(k, .1, .12, .012, w, 0, 0, .1, .004), k.box((0, .045, .015), (.05, .1, .05), w, .012)
                for x, z in ((-.038, .046), (.038, .046), (-.038, -.046), (.038, -.046)):
                    bolt(k, x, z, .088, .0028, sc)
                k.lathe(fillet([(0, .03), (.065, .03), (.068, .0), (.064, -.012), (.05, -.014)], .003), w, 32)
                k.lathe([(.0682, .0015), (.0684, -.0012)], seam, 32, detail=True)
            else:
                k.lathe(fillet([(.07, 0), (.07, .016), (.069, .03), (.055, .042), (.05, .042)], .004), w, 32)
                k.lathe([(.0702, .015), (.0702, .017)], seam, 32, detail=True)
            s = -1 if k.n == 1 else 1
            t = np.linspace(0, math.pi / 2, 9)
            k.lathe([(.05 * math.cos(a) if i < 8 else 0, s * ((.013 if k.n == 1 else .041) + .048 * math.sin(a))) for i, a in enumerate(t)][::1 if s > 0 else -1], dome, 28, sharp=100)
        if k.n == 4:
            for a in (90, 210, 330):
                bolt(k, .061 * math.cos(math.radians(a)), .061 * math.sin(math.radians(a)), -.036, .0026, sc)
            caulk(k, 0, 0, None, .0016, Q=np.column_stack([.0715 * np.cos(np.linspace(0, TAU, 36, endpoint=False)), .0715 * np.sin(np.linspace(0, TAU, 36, endpoint=False))]))
    else:  # floodlight with an eye: two lamp heads with fins at the back, a motion sensor and a camera below
        disc(k, fillet([(.06, 0), (.06, .02), (.05, .03), (0, .03)], .003), w, 28)
        disc(k, [(.0602, .009), (.0602, .0105)], seam, 28, detail=True)
        for s in (-1, 1):
            k.tube([(0, -.03, 0), (s * .07, -.06, .02)], .009, w, 10)
            disc(k, fillet([(.014, 0), (.014, .01), (.01, .013)], .003), w, 14, s * .07, -.055, .02)
            with k.at(s * .11, -.085, .03, rx=62, rz=s * 24):
                k.box((0, 0, -.002), (.12, .09, .026), w, .008, (3, 2, 1))
                with k.at(0, 0, .011):
                    k.prism(rrect(.12, .09, .01, 3), 0, .006, w, .002, holes=[rrect(.104, .074, .004, 2)])
                k.box((0, 0, .0135), (.105, .075, .002), GLASS("#f4f2ea", .3, .45), 0)
                for i in range(5):  # fins to shed the heat
                    k.box(((i - 2) * .021, 0, -.019), (.004, .08, .012), w, .0012)
                for i in range(4):  # the diodes under the glass
                    for j in range(3):
                        k.box(((i - 1.5) * .022, (j - 1) * .02, .0147), (.007, .007, .0006), Mat("ceramic", "#e6d9a8", .4, wear=0, dirt=0, glow=True), 0, detail=True)
        with k.at(0, -.06, -.05, rx=76):
            k.lathe(fillet([(0, -.03), (.026, -.03), (.03, .02), (.022, .034), (0, .036)], .005), w, 24), k.lathe([(.017, .0355), (.011, .0368), (0, .038)], g, 18)
            k.lathe([(.0072, .0368), (0, .0392)], Mat("ceramic", "#1d2430", .03, wear=0, dirt=.05), 12, detail=True)
        k.lathe(fillet([(0, -.0), (.016, 0), (.016, -.008), (.012, -.016), (0, -.019)], .004), Mat("plastic", "#dcdad2", .6, wear=0, dirt=.5, var=.03, fade=.3), 16, c=(.04, -.018, -.044))     # the motion sensor, frosted
        caulk(k, 0, 0, None, .0016, Q=np.column_stack([.0615 * np.cos(np.linspace(0, TAU, 32, endpoint=False)), .0615 * np.sin(np.linspace(0, TAU, 32, endpoint=False))]))


@kind("alarm_box", 4, {"wall_high": 5, "wall_door": 1}, "box", mount=(2.8, 4.8))
def alarm_box(k):
    """the bell box of a burglar alarm, high up: a steel box under a cover with the company's plate (0 plastic), slots below for the sound,
    the conduit coming down from above; sun-faded, rust run from the screws of the steel ones, the last one painted over with the wall"""
    m = [Mat("plastic", "#ddd8c8", .5, wear=.02, dirt=.7, var=.05, fade=.45, dust=.7), Mat("paint", "#2c4c74", .55, wear=.1, dirt=.65, var=.07, fade=.3, dust=.7),
         Mat("paint", "#923128", .55, wear=.1, dirt=.65, var=.07, fade=.3, dust=.7), Mat("paint", "#c6bea9", .65, wear=.08, dirt=.75, var=.06, dust=.8)][k.n]
    W, H, D = k.each([(.25, .22, .07), (.28, .24, .09), (.24, .22, .1), (.2, .28, .1)])
    dark = Mat("rubber", "#0e0e0e", .95, wear=0, dirt=0)
    slab(k, W - .012, H - .012, D - .014, m.but(tint=m.tint * .9), bev=.004, inset=.006)              # the back box
    slab(k, W, H, .016, m, 0, 0, -(D - .016), .006 if k.n else .014, div=(2, 1, 2), inset=.008)      # the cover over it
    if k.n < 3:
        w = W * .66
        slab(k, w, w * 190 / 220, .0008, Mat(label=f"alarm_{k.n}", rough=.45, wear=.18, dirt=.45), 0, H * .08, -D, 0)
        if k.n == 0:
            k.lathe(fillet([(.02, -.012), (.022, 0), (.0, 0)], .002), Mat("ceramic", "#2f5a9c", .15, wear=0, dirt=.4), 16, c=(0, -D / 2, -H / 2 + .001))
    for i in range(5 if k.n < 3 else 7):  # slots for the sound
        z = -H * .36 + i * .013 if k.n == 3 else -H * .4
        x = 0 if k.n == 3 else (i - 2) * W * .14
        slab(k, W * .6 if k.n == 3 else W * .1, .0045, .0012, dark, x, z, -D, 0)
        if k.n == 3:
            with k.at(0, -D, z + .003, rx=-35):
                k.box((0, -.003, 0), (W * .62, .006, .0015), m, 0)
    for x in (-1, 1):
        for zz in ((-.42, .42) if k.n else (-.42,)):
            bolt(k, x * W * .43, zz * H, -D, .0035, Mat("steel", "#8d8e8b", .45, wear=0, dirt=.6) if k.n != 3 else m, cross=k.n == 0)
            if k.n in (1, 2) and zz < 0 and k.chance(.75):
                rust_run(k, x * W * .43, zz * H - .003, -D, k.u(.03, .06), .008)
    if k.n in (1, 2) and k.chance(.7):
        rust_run(k, k.u(-.3, .3) * W, -H / 2 + .001, 0, k.u(.025, .04), .014, wall=True)      # down the wall from the seam at the bottom, short: the box keeps its old height
    g = Mat("galv", "#9a9c9b", .45, wear=.05, dirt=.6, var=.08) if k.n != 3 else m
    pipe(k, [(0, -.02, H / 2), (0, -.02, H / 2 + .2), (0, .02, H / 2 + .23)], .008, g, straps=[((0, -.02, H / 2 + .14), True)])
    k.lathe(fillet([(.012, H / 2 - .002), (.012, H / 2 + .012), (.0095, H / 2 + .016)], .002), g, 10, c=(0, -.02, 0))        # the fitting where it enters


@kind("sprinkler_bell", 3, {"wall_high": 3, "alley": 1}, "fire", mount=(2.7, 3.3))
def sprinkler_bell(k):
    """the water-motor gong that rings when a sprinkler runs: cast iron painted red (2 grey), the paint chalky and chipped at the rim,
    rust run down from the motor box and the screws of the plate above"""
    m = Mat("paint", k.each(["#922b22", "#8a2a23", "#85898a"]), .55, wear=.16, dirt=.65, var=.08, fade=.3, dust=.7)
    R = k.each([.125, .1, .11])
    st = Mat("steel", "#8d8e8b", .45, wear=0, dirt=.6)
    slab(k, .07, .07, .035, m, bev=.004)
    disc(k, fillet([(.0, .03), (.03, .03), (R * .7, .034), (R, .055), (R, .062), (R * .97, .062), (R * .66, .042), (0, .040)], .004), m, 44)
    disc(k, fillet([(R * .92, .05), (R * .62, .07), (.02, .078), (.012, .086), (0, .086)], .012, 3), m, 40)
    disc(k, fillet([(.011, .084), (.011, .094), (.0, .095)], .001), st, 6)                                   # the nut that holds the gong
    slab(k, .1, .05, .05, m, .0, -R - .03, bev=.006, inset=.006)                                            # the motor box under it
    for x in (-.04, .04):
        bolt(k, x, -R - .03, -.05, .0032, st, cross=False)
        if k.chance(.7):
            rust_run(k, x, -R - .033, -.05, k.u(.015, .022), .007)
    if k.chance(.8):
        rust_run(k, k.u(-.03, .03), -R - .054, 0, k.u(.06, .12), .016, wall=True)
    g = Mat("galv", "#9a9c9b", .45, wear=.05, dirt=.6, var=.08)
    pipe(k, [(.02, -.025, -R - .05), (.02, -.025, -R - .3), (.02, .02, -R - .34)], .012, g, straps=[((.02, -.025, -R - .2), True)])
    k.lathe(fillet([(.017, -R - .072), (.017, -R - .052), (.013, -R - .05)], .002), g, 10, c=(.02, -.025, 0))
    slab(k, .2, .2, .003, Mat("paint", "#8f8f8a", .55, wear=.05, dirt=.6, var=.06), 0, R + .14, bev=.001, inset=.004)
    slab(k, .196, .196, .0008, Mat(label="fdc_2", rough=.45, wear=.1, dirt=.5), 0, R + .14, -.003, 0)
    for x in (-.085, .085):
        bolt(k, x, R + .225, -.0038, .0036, st)
        if k.chance(.6):
            rust_run(k, x, R + .222, -.0038, k.u(.03, .06), .008)


@kind("flood_light", 3, {"wall_high": 4, "roof": 1, "alley": 2}, "lamp", lit=True, mount=(2.8, 5))
def flood_light(k):
    m = Mat("paint", k.each(["#3a3b3c", "#5a4a38", "#d9d6cc"]), .5, wear=.5, dirt=.6)
    if k.n < 2:
        slab(k, .11, .11, .03, m, bev=.005)
        for s in ((0,) if k.n == 0 else (-1, 1)):
            k.tube([(s * .03, -.03, 0), (s * .08, -.08, -.02)], .01, m, 8)
            with k.at(s * .1, -.12, -.03, rx=52, rz=s * 20):
                w, h = (.17, .13) if k.n == 0 else (.11, .11)
                k.prism(rrect(w, h, .012, 3), -.022, .02, m, .005), k.prism(rrect(w - .004, h - .004, .011, 3), .019, .028, m, .003, holes=[rrect(w - .026, h - .026, .006, 2)])
                k.box((0, 0, .0205), (w - .024, h - .024, .003), GLASS("#e9e9e2", .1, .4), 0)
                for a in (-1, 1):
                    for b in (-1, 1):
                        screw(k, (a * (w / 2 - .0065), b * (h / 2 - .0065), .028), (0, 0, 1), .0035)
                        k.box((a * (w * .22), b * (h * .2), .0225), (w * .3, h * .26, .0012), Mat("ceramic", "#e6d9a8", .4, wear=0, dirt=0, glow=True), 0, detail=True)
                for i in range(6):
                    k.box((-.06 + .024 * i if k.n == 0 else -.04 + .016 * i, 0, -.03), (.003, .1, .018), m, 0, detail=True)
            k.tube(fillet([(s * .1 - .066 * (k.n == 0), -.105, -.04), (s * .06 - .07 * (k.n == 0), -.06, -.075), (s * .02, -.032, -.03)], .02, 3), .0035, Mat("rubber", "#17181a", .7, dirt=.4), 6, detail=True)
        if k.n == 1:  # movement sensor
            k.lathe(fillet([(0, -.09), (.022, -.085), (.026, -.06), (.02, -.045), (0, -.045)], .006), Mat("ceramic", "#d8d6cc", .3, wear=0), 14, c=(0, -.05, 0))
    else:  # wall pack
        with k.at(ry=90):
            k.prism([(-.09, 0), (.09, 0), (.09, -.04), (.02, -.14), (-.07, -.12), (-.09, -.05)], -.15, .15, m, .005)
        st, ga = Mat("steel", STEEL, .4, wear=.2, dirt=.5), Mat("galv", "#8d8f8e", .5, wear=.3, dirt=.6)
        with k.at(0, -.0875, -.055, rx=54.5):  # a ribbed lens in a hinged frame
            k.prism(rrect(.286, .124, .008, 2), -.004, .007, m, .002, holes=[rrect(.256, .094, .004, 2)])
            k.box((0, 0, .001), (.257, .095, .006), GLASS("#f2ead6", .2), 0)
            for i in range(21):
                k.tube([(-.120 + i * .012, -.045, .005), (-.120 + i * .012, .045, .005)], .0042, GLASS("#f2ead6", .15), 5, caps=False, detail=True)
            for a in (-1, 1):
                for b in (-1, 1):
                    screw(k, (a * .134, b * .053, .007), (0, 0, 1), .0045)
                k.box((a * .09, -.066, .002), (.030, .010, .012), st, .002, detail=True)
        k.lathe(fillet([(0, 0), (.017, 0), (.017, .030), (.013, .036), (0, .036)], .003), Mat("plastic", "#7a8ea0", .3, wear=0, dirt=.5), 14, c=(.09, -.022, .088))  # the light cell
        k.tube([(-.06, -.016, .088), (-.06, -.016, .34)], .0107, ga, 10), k.lathe(fillet([(.0107, 0), (.017, 0), (.017, .022), (.0107, .024)], .002), ga, 12, c=(-.06, -.016, .088))
        k.box((-.06, -.012, .24), (.050, .006, .018), ga, .001), k.box((-.06, -.0225, .24), (.026, .006, .018), ga, .002)
        for q in (-1, 1):
            screw(k, (-.06 + q * .020, -.015, .24), (0, -1, 0), .004)
        for i in range(5):
            k.box((-.09 + i * .045, -.0905, .0315 - .004), (.020, .0015, .0025), Mat("soil", "#141414", dirt=0, wear=0), 0, detail=True)
        k.touch((-.1, -.09, -.03), .09, .8, dirt=True), k.touch((.12, -.05, .03), .07, .8)


@kind("window_ac", 4, {"wall_high": 5, "alley": 2}, "climate", mount=(3, 8.5))
def window_ac(k):
    m = [Mat("paint", "#cfccc0", .5, wear=.7, dirt=.7), Mat("plastic", "#dedbd0", .5, wear=.2, dirt=.7, fade=.4), Mat("paint", "#a39a86", .55, wear=.9, dirt=.8), Mat("paint", "#cfccc0", .5, wear=.5, dirt=.5)][k.n]
    W, H, D = k.each([(.52, .36, .38), (.47, .32, .32), (.6, .42, .45), (.5, .35, .36)])
    fin = Mat("steel", "#7d807e", .55, wear=.1, dirt=.7)
    with k.at(0, 0, H / 2, rx=3):
        k.box((0, -D / 2 + .02, 0), (W, D, H), m, .006, (3, 3, 3))
        k.box((0, -D + .0195, -.01), (W * .84, .003, H * .8), fin, 0)
        n = 24
        for i in range(n):  # condenser behind bars
            k.box((-W * .41 + W * .82 * i / (n - 1), -D + .0165, -.01), (.0016, .004, H * .8), fin.but(tint=fin.tint * .6), 0, detail=True)
        for i in range(5):
            k.box((0, -D + .013, (i - 2) * H * .17 - .01), (W * .86, .005, .008), m, .001)
        for s in (-1, 1):  # louvres on the cheeks
            for i in range(7):
                k.box((s * W / 2, -D * .55 + (i - 3) * .028, .03), (.006, .016, H * .55), m, .001, detail=True)
        if k.n in (0, 3):
            k.decal(f"maker_{(0, 0, 0, 1)[k.n]}", (W * .28, -D + .0165, H * .43), (0, -1, 0), w=.09, flat=True)
        # accordion to both sides of the sash
        ac = Mat("plastic", "#d8d4c6", .6, wear=.1, dirt=.7)
        for s in (-1, 1):
            q = [(s * (W / 2 + .004 + .0145 * j), .0045 * (1 if j % 2 else -1) - .012) for j in range(13)]
            k.loft([[(x, y, z) for x, y in q + [(a, b + .003) for a, b in q[::-1]]] for z in (-H / 2 + .012, H / 2)], ac, sharp=15)
            k.box((s * (W / 2 + .185), -.010, 0), (.016, .024, H - .002), ac, .002)                      # the frame that holds the pleats: without it they hung like icicles
        k.box((0, -.010, -H / 2 + .008), (W + .386, .024, .016), ac, .002)
        k.box((0, -.008, H / 2 + .014), (W + .42, .03, .026), Mat("wood_paint", "#d9d3c4", .5, wear=.8, dirt=.5), .003)
    if k.n != 1:  # stays under it
        st = Mat("paint", "#5d6264", .5, wear=.8, dirt=.6)
        for s in (-1, 1):
            k.beam((s * W * .3, -.0, -.02), (s * W * .3, -D * .85, -.004), .025, .012, st, (0, 0, 1)), k.beam((s * W * .3, -.0, -.26), (s * W * .3, -D * .8, -.012), .02, .012, st, (1, 0, 0))
            slab(k, .04, .3, .006, st, s * W * .3, -.14)
    else:
        k.box((0, -.09, -.012), (.3, .09, .024), Mat("wood_grey", "#8a7a66", .9, dirt=.5), .003), slab(k, .15, .05, .06, Mat("wood_grey", "#8a7a66", .9, dirt=.5), 0, -.045)
    k.tube([(W * .3, -D + .05, 0), (W * .3, -D + .05, -.02)], .005, Mat("plastic", "#d8d4c6", .5), 7)
    if k.n == 2:  # a pigeon was here
        for i in range(5):
            k.decal("splat_0", (k.u(-.2, .2), -k.u(.1, .35), H + .002), (0, 0, 1), w=k.u(.03, .07), rot=k.u(0, 360), tint="#e6e4da", rough=.9, reach=.06, detail=True)


@kind("sat_dish", 4, {"wall_high": 4, "roof": 3, "balcony": 1}, "aerial", mount=(3.5, 9))
def sat_dish(k):
    m = Mat("paint", k.each(["#b9bbb6", "#8d9190", "#c9c4b6", "#b9bbb6"]), .5, wear=.6, dirt=.7, var=.06)
    st = Mat("galv", "#8d8f8e", .5, wear=.4, dirt=.6)
    slab(k, .12, .16, .005, st, bev=.001)
    for x in (-1, 1):
        for z in (-1, 1):
            screw(k, (x * .045, -.005, z * .06), (0, -1, 0), .007)
    pipe(k, [(0, 0, -.02), (0, -.22, -.02), (0, -.24, .26)], .02, st, bend=.06)
    R = k.each([.25, .3, .24, .33])
    with k.at(0, -.26, .27, rx=k.each([52, 48, 55, 50]), rz=k.each([25, -35, 10, 40])):
        q = np.linspace(0, 1, 8)
        prof = [(R * a, .16 * R * a * a) for a in q[::-1]] + [(R * a, .16 * R * a * a - .003) for a in q[1:]] + [(R * 1.0, .16 * R + .0)]
        k.lathe([(max(0, a), b) for a, b in [(0, 0)] + [(R * a, .16 * R * a * a) for a in q[1:]] + [(R * 1.01, .16 * R - .002)] + [(R * a, .16 * R * a * a - .005) for a in q[1:][::-1]] + [(0, -.005)]], m, 34, sy=1.1, sharp=50)
        k.box((0, 0, -.03), (.1, .12, .05), st, .006)
        P = [(0, -R * 1.05, .02), (0, -R * .95, R * .5), (0, -R * .28, R * 1.12)]
        k.tube(spline(P, 5), .009, st, 7)
        with k.at(0, -R * .22, R * 1.13, rx=-150):
            k.lathe(fillet([(0, -.05), (.02, -.05), (.022, 0), (.032, .012), (.032, .03), (0, .034)], .004), Mat("plastic", "#d9d6cb", .5, wear=.1, dirt=.5), 18)
        if k.n in (0, 3):
            up = .0016 if not k.lod else .012      # the coarse dish is less hollow
            k.lathe([(R * .30, .16 * R * .09 + up), (0, up)], Mat("paint", ("#1c4f7a", 0, 0, "#a8231f")[k.n], .4, wear=.5), 24, sy=.5)
            k.parts[-1]["text"] = .12      # the mark of who sold it is seen as far as large letters
    bl = Mat("rubber", "#1c1c1d", .6, dirt=.5)
    k.tube(spline([(0, -.24, .2), (.03, -.22, .0), (.05, -.1, -.1), (.04, -.008, -.2), (.05, -.006, -.66), (.05, .012, -.7)], 6), .0035, bl, 6)


@kind("cable_coil", 5, {"wall_high": 6, "alley": 1}, "wires", mount=(2.6, 5))
def cable_coil(k):
    """spare cable coiled on a hook high on a wall, where a line comes to a house. Nothing hangs loose: the line comes down the wall clipped to it and
    into the coil, and leaves it either straight into the wall or into a splice case (looks 0, 2, 3), from which its branches go down together into the wall"""
    bl = Mat("rubber", "#1b1b1c", .55, wear=.1, dirt=.5)
    clip = Mat("plastic", "#222222", .5)
    n = k.each([7, 5, 10, 4, 6])
    R = k.each([.14, .11, .17, .19, .13])
    t = np.linspace(0, TAU, 30, endpoint=False)
    for i in range(n):  # loops that sag, held by two ties
        r, a, d = R * k.u(.9, 1.1), k.u(-.02, .02), k.u(.0, .05)
        z = r * np.cos(t)
        k.tube(np.column_stack([r * np.sin(t) * k.u(.82, 1.0) + a, -.012 - .006 * (i % 5) - .006 * np.sin(2 * t + i), z - r - d * (1 - np.cos(t)) / 2]), k.pick([.0035, .0045, .003]), bl if i % 4 else bl.but(tint=lin("#5a5c5c")), 6, closed=True, up=(0, 1, 0))
    slab(k, .02, .03, .02, Mat("galv", "#8d8f8e", .5), 0, .0)
    k.tube([(0, 0, .002), (0, -.055, .004), (0, -.06, .02)], .004, Mat("galv", "#8d8f8e", .5), 7)
    for a in (.0, .9, -.8):
        k.box((R * .92 * math.sin(a + .1), -.024, R * .95 * math.cos(a + .1) - R), (.03, .036, .006), Mat("plastic", "#d8d4c6" if k.n % 2 else "#222222", .5), .001)

    def run(pts, r):
        """a cable flat along the wall, a clip across it every 30 cm"""
        P = spline(pts, 6)
        k.tube(P, r, bl, 6)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for s in np.arange(.12, L[-1] - .1, .3):
            i = min(int(np.searchsorted(L, s)), len(P) - 2)
            p, d = P[i], P[i + 1] - P[i]
            if p[1] > -.02:
                k.box((p[0], -.009, p[2]), (.024, .018, .012) if abs(d[2]) > abs(d[0]) else (.012, .018, .024), clip, .002)

    def entry(x, z):
        """where cable goes through the wall: a grey bushing"""
        disc(k, [(.017, 0), (.017, .012), (.01, .022), (0, .022)], Mat("plastic", "#7a7c78", .6, dirt=.5), 12, x=x, z=z)

    up = k.each([.6, .5, .7, .55, .65])            # the line comes down the wall from above (where it comes in from the pole), clipped
    xl = -R - .3
    run([(xl, .012, up + .03), (xl, -.008, up), (xl, -.008, up * .5), (xl, -.008, .12), (xl + .06, -.008, .05), (-R - .05, -.02, .03), (-R * .3, -.02, -.02)], .0045)
    entry(xl, up + .02)
    if k.n in (0, 2, 3):  # the splice case or tap it feeds
        x = R + .12
        g = Mat("plastic", "#6d7271", .55, dirt=.6, fade=.3) if k.n != 2 else Mat("galv", "#9da09e", .45, dirt=.6)
        slab(k, .13, .18, .06, g, x, -.08, bev=.006), slab(k, .11, .16, .006, g, x, -.08, -.06, .003)
        k.tube(spline([(.02, -.02, -.0), (R + .02, -.025, .03), (x - .04, -.03, -.0), (x - .05, -.03, .0)], 5), .0045, bl, 6)
        zin = -.62 - .05 * (k.n == 2)
        for i in range(4):  # the branches go down together, side by side, into the wall below
            q = x - .045 + .03 * i
            k.tube([(q, -.03, -.17), (q, -.03, -.185)], .006, Mat("steel", "#a8823f", .4), 6, detail=True)
            e = x - .012 + .008 * i
            k.tube(spline([(q, -.03, -.18), (q + (e - q) * .5, -.022, -.27), (e, -.012, -.38), (e, -.008, zin + .06), (e, .01, zin)], 5), .0035, bl, 6)
        for z in (-.3, -.47):
            k.box((x, -.011, z), (.05, .014, .012), clip, .002)
        entry(x, zin)
    else:  # straight into the wall below, clipped
        xr = R + .16
        dn = k.each([0, -.55, 0, 0, -.7])
        run([(.02, -.02, -.0), (R + .02, -.025, .03), (xr - .04, -.008, -.02), (xr, -.008, -.1), (xr, -.008, dn * .5), (xr, -.008, dn + .04), (xr, .012, dn)], .0045)
        entry(xr, dn)


@kind("flag_pole", 5, {"wall_high": 4, "wall_door": 1}, "flag", mount=(2.7, 4.2))
def flag_pole(k):
    br = Mat("steel", "#b9bbba", .35, wear=.3, dirt=.5) if k.n % 2 else Mat("steel", BRASS, .35, wear=.4, dirt=.5)
    slab(k, .06, .12, .008, br, bev=.003)
    L, th = 1.45, math.radians(k.each([48, 40, 52, 45, 36]))
    yaw = math.radians(k.each([24, -28, 18, -20, 32]))
    d = np.array([math.sin(yaw) * math.cos(th), -math.cos(yaw) * math.cos(th), math.sin(th)])
    k.tube([d * .0, d * .13], .017, br, 12)
    pole = Mat("wood_finish", "#8a5a32", .4, wear=.4, dirt=.3) if k.n % 2 == 0 else Mat("paint", "#e9e6dd", .35, wear=.3, dirt=.3)
    k.tube([d * .03, d * L], .0125, pole, 10)
    c = d * (L + .02)
    k.lathe([(0, -.022), (.018, -.012), (.022, 0), (.018, .012), (0, .022)], br, 14, c=tuple(c), sharp=100)
    W, H = .9, .58
    sd = k.seed % 999
    ph = k.u(0, 6)

    def fn(u, v):  # hangs from the pole: the hoist runs along the pole, the fly drops and gathers
        s = 1 - v
        a = d * (L - .04)
        p = a - np.outer(s * H, d)  # along the pole, top edge first
        drop = u * W
        fold = np.sin(u * 7 + s * 5 + ph) * .035 * np.clip(u * 2, 0, 1) + (vnoise(np.column_stack([u * 2, s * 2, 0 * u]), .5, sd, 2) - .5) * .08 * u
        q = p + np.column_stack([fold + .06 * u ** 2 * math.sin(ph), .18 * drop * np.cos(s * 2 + 1) * u - .04 * u, -drop * (.96 - .10 * u)])
        # the lower part of the hoist hangs in front of the upper: spread it so that the cloth does not cut itself
        q[:, 0] += (.5 - s) * .05 * u
        return q
    k.grid(fn, 22, 14, Mat(label=f"flag_{k.n}", rough=.8, wear=0, dirt=.15, cut=True))
    for f in (.0, .97):
        k.tube(circle(.016, 8) @ np.eye(3) + d * (L - .05 - f * H), .0018, br, 4, closed=True, up=(0, 0, 1), detail=True)


@kind("flower_box", 5, {"wall_high": 6, "window_sill": 2, "balcony": 3}, "plants", mount=(3.0, 8), budget=7000)
def flower_box(k):
    W, D, H = k.each([(.9, .2, .19), (.7, .19, .17), (1.1, .22, .2), (.8, .2, .18), (.6, .18, .16)])
    m = [Mat("wood_paint", "#e6e0d0", .5, wear=1, dirt=.6), Mat("terracotta", "#a8643f", .9, wear=.4, dirt=.6), Mat("wood_paint", "#2f4a3f", .5, wear=1, dirt=.5), Mat("plastic_grain", "#6a4a34", .6, wear=.3, dirt=.6), Mat("paint", "#2a2b2d", .5, wear=.6, dirt=.5)][k.n]
    t = .016
    with k.at(0, -D / 2 - .03, 0):
        for s in (-1, 1):
            k.box((0, s * (D - t) / 2, H / 2), (W, t, H), m, .003, (4, 1, 1), grain=0), k.box((s * (W - t) / 2, 0, H / 2), (t, D - 2 * t, H), m, .003, grain=1)
        k.box((0, 0, t / 2), (W, D, t), m, .002, grain=0)
        if k.n in (0, 2):
            k.box((0, -D / 2 - .006, H - .02), (W + .02, .014, .026), m, .004, grain=0)
        zs = H - .03
        k.grid(lambda u, v: ((u - .5) * (W - 2 * t), (v - .5) * (D - 2 * t), zs + .008 * np.sin(u * 40)), 12, 3, Mat("soil", "#43301f", dirt=0, cut=False), solid=True)
        _planting(k, W * .94, D * .8, zs, k.each([0, 2, 1, 0, 2]))
        for i in range(k.each([7, 0, 9, 5, 4]) if k.lod == 0 else 3):  # trailing over the front
            x = k.u(-.45, .45) * W
            L = k.u(.15, .4)
            P = spline([(x, -D * .3, zs), (x + .01, -D / 2 - .02, H + .02), (x + k.u(-.03, .03), -D / 2 - .035, H - L * .5), (x + k.u(-.06, .06), -D / 2 - .03, H - L)], 5)
            k.tube(P, .0014, Mat("straw", "#6d7f45", .8, wear=0), 3, detail=True)
            q = int(8 + L * 30) if k.lod == 0 else 5
            for j in range(q):
                p = P[int((.2 + .8 * j / q) * (len(P) - 1))]
                sprig(k, f"ivyleaf_{j % 4}", p, ((-1) ** j * .8, -.5, k.u(-.4, .3)), k.u(.03, .05) * (1 if k.lod == 0 else 1.8), (0, -1, .5), .15, .2, lin("#cfd8bf") * k.u(.6, 1.1), 2)
    ir = Mat("paint", BLACK, .5, wear=.7, dirt=.5)
    for x in (-W * .35, W * .35):
        slab(k, .02, .24, .004, ir, x, -.09, bev=.001)
        k.box((x, -D / 2 - .02, -.004), (.02, D + .04, .005), ir, .001), k.tube(spline([(x, -.006, -.19), (x, -D * .35, -.15), (x, -D * .85, -.01)], 5), .005, ir, 6)


@kind("vent_hood", 4, {"wall_high": 5, "alley": 3}, "vent", mount=(2.8, 5.5))
def vent_hood(k):
    m = [Mat("galv", "#9c9f9d", .42, wear=.4, dirt=.7), Mat("steel", "#b0b2b1", .35, wear=.3, dirt=.8), Mat("paint", "#8f8a7c", .55, wear=.8, dirt=.8), Mat("galv", "#9c9f9d", .42, wear=.4, dirt=.7)][k.n]
    dark = Mat("rubber", "#0c0c0c", 1, wear=0)
    if k.n == 0:  # louvred box
        W, H = .5, .5
        slab(k, W + .06, H + .06, .012, m, bev=.002), slab(k, W - .02, H - .02, .002, dark, 0, 0, -.012, 0)
        for s in (-1, 1):
            slab(k, .02, H, .09, m, s * W / 2, 0), slab(k, W, .02, .09, m, 0, s * H / 2)
        for i in range(7):
            with k.at(0, -.05, (i - 3) * .066, rx=-40):
                k.box((0, 0, 0), (W - .02, .075, .002), m, 0)
    elif k.n in (1, 3):  # duct that climbs the wall and turns out
        r = k.each([0, .15, 0, .11])
        H = k.each([0, 1.9, 0, 1.5])
        y = -r - .06
        k.tube([(0, y, 0), (0, y, H - .06)], r, m, 26)
        for z in np.arange(.02, H, .45):
            k.lathe(fillet([(r, z), (r + .007, z + .003), (r + .007, z + .014), (r, z + .017)], .001), m, 26, c=(0, y, 0))
        k.tube(fillet([(0, y, .06), (0, y, -.12), (0, .02, -.12)], r * .95, 5), r, m, 26)
        # cap
        k.lathe(fillet([(r * .98, H - .08), (r * .98, H + .02), (r * .9, H + .02), (r * .88, H - .07)], .002), m, 26, c=(0, y, 0))
        for i in range(4):
            a = i * TAU / 4 + .4
            k.box((r * math.cos(a), y + r * math.sin(a), H + .05), (.02, .004, .11), m, 0)
        k.lathe(fillet([(r * 1.6, H + .09), (r * 1.55, H + .095), (0, H + .19), (0, H + .185)], .001), m, 26, c=(0, y, 0)), k.lathe([(0, H + .183), (r * 1.55, H + .091)], m, 26, c=(0, y, 0))
        for z in (H * .25, H * .75):
            slab(k, r * 2 + .1, .03, .004, m, 0, z), k.lathe(fillet([(r + .001, z - .015), (r + .005, z - .014), (r + .005, z + .014), (r + .001, z + .015)], .001), m, 26, c=(0, y, 0), detail=True)
            for s in (-1, 1):
                k.box((s * (r + .012), y / 2, z), (.004, abs(y), .03), m, 0)
    else:  # hooded kitchen fan, black with grease
        W, H = .55, .45
        with k.at(ry=90):
            k.prism([(-.25, 0), (.24, 0), (.24, -.2), (.2, -.36), (-.02, -.33), (-.23, -.08)], -W / 2, W / 2, m, .004)
        with k.at(0, -.28, -.2205, rx=-14):      # the opening below, with its filter
            k.box((0, 0, 0), (W * .9, .13, .004), dark, 0)
            for i in range(10):
                k.box((-W * .405 + W * .09 * i, 0, -.004), (.012, .13, .005), m, 0, detail=True)
        k.touch((0, -.35, -.2), .3, 1, dirt=True)


@kind("hanging_basket", 4, {"wall_high": 4, "sidewalk_shop": 1}, "plants", mount=(2.5, 3.0))
def hanging_basket(k):
    ir = Mat("paint", BLACK, .5, wear=.7, dirt=.5)
    slab(k, .025, .28, .006, ir, 0, -.08, bev=.002)
    k.tube(spline([(0, -.004, .04), (0, -.12, .075), (0, -.27, .055), (0, -.33, .02), (0, -.31, -.005), (0, -.285, .01)], 6), .0065, ir, 8)
    k.tube(spline([(0, -.004, -.18), (0, -.09, -.12), (0, -.14, -.02), (0, -.2, .06)], 6), .005, ir, 7)
    R = k.each([.17, .15, .18, .13])
    c = np.array([0, -.31, -.52])
    for i in range(3 if k.n != 1 else 4):
        a = i * TAU / (3 if k.n != 1 else 4) + .3
        k.tube([(0, -.31, -.01), c + [R * math.cos(a), R * math.sin(a), 0]], .0014, Mat("galv", "#8d8f8e", .5), 4)
    if k.n in (0, 2):  # wire basket with coir
        t = np.linspace(0, math.pi / 2, 7)
        k.lathe([(0, -R * .8)] + [(R * .97 * math.sin(a), -R * .8 * math.cos(a)) for a in t[1:]] + [(R * .88, 0), (0, -.03)], Mat("coir", "#8a6440", 1, wear=0, dirt=.3), 24, c=tuple(c), sharp=80)
        for a in np.arange(8) * TAU / 8:
            k.tube([c + [R * math.sin(b) * math.cos(a), R * math.sin(b) * math.sin(a), -R * .82 * math.cos(b)] for b in np.linspace(0, math.pi / 2, 7)], .002, ir, 4)
        for q in (.6, 1.0):
            k.tube(circle(R * q, 24, c[2] - R * .82 * math.sqrt(max(0, 1 - q * q)), c[0], c[1]), .0025, ir, 5, closed=True, up=(0, 0, 1))
    else:
        k.lathe(fillet([(0, -R * .95), (R * .6, -R * .95), (R * .92, -.015), (R, -.01), (R, .004), (R * .9, .004), (R * .8, -.03), (0, -.03)], .004), Mat("plastic", ("", "#3f5a3a", "", "#d9d5c8")[k.n], .5, dirt=.5), 26, c=tuple(c))
    lab = k.each([["heart_0", "heart_1"], ["fern_0", "fern_1"], ["serrate_0", "ivyleaf_1"], ["heart_2", "heart_0"]])
    bush(k, c + [0, 0, .03], R * 1.2, lab, k.each([90, 44, 110, 70]), k.each([.09, .32, .08, .08]), (1, 1, .7), "#bcd09c", -.2, .4, k.each([.6, .8, .5, .7]), .2, "#223016", .5)
    for i in range(k.each([9, 0, 10, 12]) if k.lod == 0 else 4):  # trails
        a = i * 2.4
        o = np.array([math.cos(a), math.sin(a), 0])
        L = k.u(.15, .45)
        P = spline([c + o * R * .6, c + o * R * 1.08 + [0, 0, .02], c + o * (R * 1.15) + [0, 0, -L * .5], c + o * R * 1.1 + [k.u(-.03, .03), 0, -L]], 5)
        k.tube(P, .0013, Mat("straw", "#6d7f45", .8, wear=0), 3, detail=True)
        for j in range(int(6 + L * 22) if k.lod == 0 else 4):
            p = P[int((.25 + .75 * j / (6 + L * 22)) * (len(P) - 1))]
            sprig(k, lab[j % 2], p, o * .6 + np.array([-o[1], o[0], 0]) * (-1) ** j * .7 + [0, 0, k.u(-.6, .1)], k.u(.04, .06) * (1 if k.lod == 0 else 1.7), o + [0, 0, .5], .2, .2, lin("#bcd09c") * k.u(.6, 1.1), 2)
    if k.n in (0, 2):
        from itemparts import card
        for i in range(26 if k.lod == 0 else 8):
            a, e = i * 2.4, k.u(-.2, 1.2)
            d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e) * .8])
            q = c + d * R * k.u(1.12, 1.32) + [0, 0, .03]
            k.tube([c + d * R * .5, (c + d * R * .5 + q) / 2 + [0, 0, .01], q], .0011, Mat("straw", "#6d8f45", .7, wear=0), 3, detail=True)
            card(k, f"floret_{i % 2}", q, d + k.r.normal(0, .3, 3), .045 * (1 if k.lod == 0 else 1.6), cup=.35, tint=lin(k.pick(["#d8286a", "#7a3fc0", "#f0ece4"] if k.n == 0 else ["#ee7d1a", "#f3c83a", "#d8283a"])) * k.u(.8, 1.1))


@kind("wind_chime", 3, {"wall_high": 3, "balcony": 3}, "ornament", mount=(2.4, 2.8))
def wind_chime(k):
    ir = Mat("paint", BLACK, .5, wear=.6, dirt=.4)
    slab(k, .02, .1, .005, ir, 0, -.02), k.tube(spline([(0, -.004, .01), (0, -.08, .03), (0, -.14, .01), (0, -.135, -.012), (0, -.12, -.005)], 5), .004, ir, 7)
    c = np.array([0, -.135, -.14])
    st = Mat("straw", "#cfc8b4", .9, wear=0)
    top = Mat("wood_finish", "#6a4128", .5, wear=.4) if k.n != 2 else Mat("ceramic", "#3f7a86", .2)
    k.lathe(fillet([(0, -.006), (.048, -.006), (.05, .004), (.03, .01), (0, .012)], .003), top, 20, c=tuple(c))
    for i in range(3):
        a = i * 2.09
        k.tube([(0, -.135, -.012), c + [.042 * math.cos(a), .042 * math.sin(a), .008]], .0008, st, 3)
    al = Mat("steel", k.each(["#c4c6c6", "#8a5a3c", "#c4c6c6"]), .3, wear=.2, dirt=.3)
    n = k.each([6, 5, 7])
    for i in range(n):
        a = i * TAU / n
        p = c + [.036 * math.cos(a), .036 * math.sin(a), 0]
        L = .2 + .035 * i
        b = p + [.004 * math.cos(a), .004 * math.sin(a), -.035]
        k.tube([p, b], .0006, st, 3)
        if k.n == 2:  # sea glass
            for j in range(4):
                k.tube([b - [0, 0, .06 * j], b - [0, 0, .06 * j + .06]], .0005, st, 3, detail=True)
                with k.at(*(b - [0, 0, .06 * j + .03]), k.u(0, 40), k.u(0, 90), k.u(0, 180)):
                    k.lathe(fillet([(0, -.0025), (.013, -.0025), (.014, 0), (.012, .0025), (0, .0025)], .001), Mat("ceramic", k.pick(["#4f9a86", "#9fc4c0", "#2f6a8a", "#dfe6e0"]), .3, wear=0), 7, sy=.7)
        else:
            k.tube([b, b - [0, 0, L]], .0065, al, 10)
    k.tube([c, c - [0, 0, .42]], .0006, st, 3)
    k.lathe(fillet([(0, -.004), (.02, -.004), (.021, .004), (0, .004)], .002), top, 14, c=tuple(c - [0, 0, .16]))
    with k.at(*(c - [0, 0, .46]), rz=25):
        k.box((0, 0, 0), (.05, .003, .08), top, .001)


@kind("string_lights", 3, {"wall_high": 2, "restaurant": 2, "cafe": 2, "balcony": 2}, "lamp", lit=True, mount=(2.6, 3.4))
def string_lights(k):
    L, n = k.each([(3.0, 11), (2.4, 24), (3.4, 9)])
    bl = Mat("rubber", "#1c1c1d" if k.n != 1 else "#2f4a2c", .6, dirt=.4)
    f = lambda x: -(.16 if k.n != 1 else .05) * (1 - (2 * abs((x / L * (2 if k.n == 2 else 1)) % 1 - .5)) ** 2)
    xs = np.linspace(0, L, 34)
    k.tube(np.column_stack([xs - L / 2, np.full(34, -.03), [f(x) for x in xs]]), .0032 if k.n != 1 else .0022, bl, 6, simplify=False)
    for x in ((0, L) if k.n != 2 else (0, L / 2, L)):
        k.tube(spline([(x - L / 2, .0, .012), (x - L / 2, -.028, .012), (x - L / 2, -.036, .002), (x - L / 2, -.03, -.006)], 4), .002, Mat("galv", "#8d8f8e", .5), 5)
    for i in range(n):
        x = L * (i + .5) / n
        z = f(x)
        col = "#ffdf9e" if k.n != 1 else ("#e0483a", "#f0b83a", "#4a9a5a", "#3f6fc0")[i % 4]
        with k.at(x - L / 2, -.03, z, k.u(-6, 6), k.u(-6, 6)):
            if k.n == 1:
                k.lathe(fillet([(0, 0), (.006, 0), (.006, -.014), (0, -.014)][::-1], .001), bl, 7), k.lathe([(0, -.042), (.005, -.034), (.0072, -.022), (.005, -.013), (0, -.012)], GLASS(col, .2), 8, sharp=100)
            else:
                k.lathe(fillet([(0, .004), (.012, 0), (.0135, -.035), (0, -.036)][::-1], .002), bl, 12)
                k.lathe([(0, -.108), (.014, -.103), (.0245, -.085), (.024, -.068), (.013, -.045), (.012, -.034), (0, -.034)], GLASS(col, .1, .6), 14, sharp=100, least=6)
