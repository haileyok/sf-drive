"""Street life: what is left of bicycles, deliveries, rides for coins, buskers' gear, pedicabs; planters made of what was at hand, art in front yards, swings in street trees, shoes on wires, buoys.
Names and words on them are invented."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import blade, bush, flower_ball, rosette, soil, wheel
from recipes_bulk import _shoe
from recipes_goods import words
from recipes_home import _boot
from recipes_plants import _planting
from recipes_street import bicycle, netting

CHROME = Mat("steel", "#b8bbbc", .25, wear=.25, dirt=.35)
BLACK = Mat("plastic", "#1b1c1e", .5, wear=.3, dirt=.4)
IRON = Mat("paint", "#1f2022", .45, .3, wear=.4, dirt=.4)
RUB = Mat("rubber", "#1c1c1d", .85, wear=0, dirt=.6)
RIM = Mat("steel", "#a9acad", .35, wear=.2, dirt=.4)
OAK = Mat("wood_finish", "#8a6238", .5, wear=.4, dirt=.3)
WALL_SHOP = {"sidewalk_shop": .7, "grocery": 2.5}


def ball(k, c, r, m, sq=(1, 1, 1), nu=18, nv=11, **kw):
    k.grid(lambda u, v: (c[0] + r * sq[0] * np.sin(v * math.pi) * np.cos(u * TAU), c[1] + r * sq[1] * np.sin(v * math.pi) * np.sin(u * TAU), c[2] + r * sq[2] * np.cos(v * math.pi)), nu, nv, m, closed_u=True, solid=True, sharp=85, **kw)


def u_lock(k, x, y, z, rz=0, w=.055, h=.20):
    with k.at(x, y, z, rz=rz):
        k.tube(fillet([(-w, 0, 0), (-w, 0, -h), (w, 0, -h), (w, 0, 0)], .05), .008, Mat("rubber", "#1c1d20", .5, wear=.3), 7), k.tube([(-w - .03, 0, 0), (w + .03, 0, 0)], .013, Mat("rubber", "#d8a52a", .5, wear=.3), 8)


# ------------------------------------------------------------------ bicycles
@kind("bike_remains", 6, {}, "bikes", scale=(1, 1), budget=7000)
def bike_remains(k):
    """locked for too long: no front wheel, no saddle, a bent wheel, a frame alone, a wheel alone with its lock. Along x like `bicycle`"""
    rust = Mat("rust", "#6a4a38", .8, .4, wear=.2, dirt=.5)
    p = Mat("paint", k.each(["#a83a2c", "#2a5a7a", "#d8d2c4", "#3a5f3f", "#26282b", "#c8902a"]), .45, wear=.8, dirt=.7)
    if k.n in (0, 1, 2):
        with k.at(rx=k.each([9, 7, 12]), ry=k.each([-9, 0, -8])):
            bicycle(k, p, k.each(["fixie", "city", "road"]), rust if k.n != 1 else RIM, .017, front=k.n == 1, saddle=k.n == 2)
        if k.n == 1:                                                                       # somebody has kicked the front wheel
            with k.at(-.46, -.42, .02, rx=80, rz=20):
                k.tube([(.30 * math.cos(a), .30 * math.sin(a), .05 * math.sin(2 * a)) for a in np.linspace(0, TAU, 26, endpoint=False)], .012, rust, 7, closed=True, simplify=False)
        u_lock(k, .05, -.06, .52, 20)
    elif k.n in (3, 5):                                                                    # the frame alone, on its side against the rack
        with k.at(0, 0, .0, rx=k.each([0, 0, 0, 24, 0, 30])):
            tr, ty = .017, RUB
            R, BB, ST, HT, HB = (np.array(q, float) for q in ((.51, 0, .335), (.075, 0, .275), (.215, 0, .76), (-.315, 0, .80), (-.362, 0, .655)))
            with k.at(0, 0, -.22):
                for a, b, r in ((BB, ST, tr), (HB, HT, tr + .004), (ST, HT, tr * .92), (BB, HB, tr * 1.15)):
                    k.tube([a, b], r, p, 10)
                for s in (-1, 1):
                    y = np.array([0, s, 0])
                    k.tube([BB + y * .02, R + y * .062], .0085, p, 7), k.tube([ST + y * .014, R + y * .062], .0075, p, 7)
                    k.tube([HB + y * .035, (-.50, s * .05, .36), (-.515, s * .052, .28)], .0105, p, 8)
                k.tube([BB + [0, -.035, 0], BB + [0, .035, 0]], .021, rust, 12)
                k.tube([ST, ST + [.02, 0, .07]], .0135, rust, 9)
                if k.n == 5:                                                               # one wheel is still there
                    wheel(k, R, .335, ty, rust, rust, 20, "y", .017)
        u_lock(k, -.02, -.05, .42, 10)
    else:                                                                                  # a wheel
        with k.at(0, -.04, 0, rx=14):
            wheel(k, (0, 0, .335), .335, RUB, RIM, CHROME, 24, "y", .017)
        u_lock(k, .22, -.06, .44, 80)
    k.touch((0, 0, .3), .5, .5, dirt=True)


@kind("delivery_bike", 5, {"restaurant": 3, "cafe": 1.5, "sidewalk_shop": .8}, "bikes", scale=(1, 1), budget=8000)
def delivery_bike(k):
    """an electric bicycle with a thermal box behind the saddle, on its stand; a poncho, a phone on the bars"""
    c, t = k.each([("#1b1c1e", "BAO BOLT"), ("#c8322c", "QUICK SOUP"), ("#2a7a5a", "HOT & FAST"), ("#e0a92c", "SLURP"), ("#2f5f9a", "BAO BOLT")])
    with k.at(rx=7):
        bicycle(k, Mat("paint", k.each(["#26282b", "#d8d4c8", "#1f3f5f", "#26282b", "#7a1f24"]), .35, wear=.6, dirt=.5), k.each(["fixie", "city", "fixie", "city", "city"]), RIM, .026, fenders=True, rack=True, lamp=True)
        k.box((-.14, 0, .45), (.30, .085, .10), BLACK, .02)                                 # battery
        with k.at(.46, 0, .72):
            m = Mat("canvas", c, .6, wear=.3, dirt=.5, scale=.7)
            k.box((0, 0, .0), (.46, .44, .012), BLACK, .003), k.pillow((0, 0, .22), (.44, .42, .42), m, .025, (6, 6, 6), puff=.008)
            k.box((0, 0, .435), (.45, .43, .012), m.but(tint=lin(c) * .8), .005)
            for z in (.05, .39):
                k.box((0, 0, z), (.452, .432, .018), Mat("fleece", "#d8dcdc", .4, wear=.2), .004)
            words(k, t, "ArchivoBlack", .075, "#f3f0e6", 0, -.2235, .19, .36)
        k.tube([(.12, -.03, .26), (.20, -.14, .02)], .008, CHROME, 7)
        with k.at(-.36, 0, .985, rx=-50):
            k.box((0, 0, .01), (.075, .15, .010), BLACK, .003), k.box((0, 0, .0158), (.066, .135, .001), Mat("ceramic", "#1c2a34", .08), 0)
        if k.n in (1, 3):
            k.grid(lambda u, v: (-.38 + .10 * (u - .5) + .03 * np.sin(v * 9), -.30 + .60 * v, .92 - .22 * np.abs(u - .5) * 2 - .05 * np.sin(v * 7)), 8, 14, Mat("film", "#2a6a8a" if k.n == 1 else "#d8a52a", .3, wear=0, dirt=.3, cut=False), thick=.003, sharp=50)


@kind("ghost_bike", 2, {}, "bikes", scale=(1, 1), budget=8000)
def ghost_bike(k):
    """a bicycle painted white all over, with flowers: somebody died riding here"""
    w = Mat("paint", "#e9e8e2", .55, wear=.15, dirt=.45)
    with k.at(rx=6):
        bicycle(k, w, k.each(["road", "city"]), w, .015, rack=k.n == 1)
    g = Mat("leaf", "#5a7a3c", .6, wear=0, dirt=.2, cut=True)
    for i, (x, z, c) in enumerate((((-.30, .93, "#c8322c"), (.05, .62, "#e8b52a"), (-.05, .50, "#e9e4f2"), (.30, .80, "#c86a9a")) if k.n == 0 else ((-.28, .98, "#e8b52a"), (.42, .72, "#c8322c"), (.0, .46, "#e9e4f2")))):
        for j in range(5):
            a = j * 2.4
            flower_ball(k, (x + .035 * math.cos(a), -.05 + .035 * math.sin(a), z + .012 * j), .026, c, 12, 0)
        for j in range(6):
            a = j * 1.05
            k.tube([(x, -.05, z), (x + .05 * math.cos(a), -.05, z - .07 - .02 * (j % 3))], .002, g.but(cut=False), 4, detail=True)
    k.lathe([(0, 0), (.032, .001), (.034, .10), (0, .10)], Mat("ceramic", "#c8322c", .3), 14, c=(-.10, -.26, 0)), k.lathe([(0, 0), (.030, .001), (.032, .12), (0, .12)], Mat("ceramic", "#e4e0d4", .3), 14, c=(.02, -.30, 0))


# ------------------------------------------------------------------ before shops
@kind("kiddie_ride", 6, WALL_SHOP, "store", scale=(1, 1), back=True, budget=6000)
def kiddie_ride(k):
    """a ride for a coin: horse, rocket, car, elephant, duck, boat, on a box that rocks"""
    c, d = k.each([("#c8322c", "#8a5a34"), ("#2f5f9a", "#d8dcde"), ("#e0a92c", "#c8322c"), ("#2a7a8a", "#a5a8b0"), ("#7a3f8a", "#e8c43a"), ("#c8322c", "#2f6f9a")])
    b, body = Mat("paint", c, .35, wear=.6, dirt=.5), Mat("paint", d, .25, wear=.5, dirt=.35)
    W, L = .52, .92
    k.box((0, 0, .11), (L, W, .22), b, .02, (4, 3, 2), inset=.02), k.box((0, 0, .235), (L * .92, W * .9, .03), Mat("steel", "#8f9294", .4, wear=.5), .006)
    words(k, k.each(["GIDDY UP", "ORBIT", "BEEP BEEP", "JUMBO", "QUACK", "AHOY"]), "Bungee", .09, "#f6e9b8", 0, -W / 2 - .003, .11, .62)
    k.box((.40, .16, .62), (.12, .12, .78), b, .015), k.box((.40, .098, .86), (.075, .006, .10), CHROME, .002), k.box((.40, .096, .70), (.05, .008, .035), BLACK, .002), k.tube([(.40, .16, 1.0), (.40, .16, 1.07)], .02, CHROME, 8)
    ball(k, (.40, .16, 1.11), .045, Mat("ceramic", "#e8e0c8", .2, wear=0))
    k.tube([(0, 0, .24), (0, 0, .42)], .04, CHROME, 12)
    z = .42
    if k.n == 0:                                                                           # horse
        k.loft([np.column_stack([np.full(14, x), w * np.cos(t), z + h + v * np.sin(t)]) for t in [np.linspace(0, TAU, 14, endpoint=False)] for x, w, v, h in ((-.33, .02, .03, .20), (-.31, .11, .12, .16), (-.12, .12, .13, .14), (.08, .11, .13, .15), (.22, .10, .12, .18), (.28, .02, .03, .2))], body, sharp=70)
        k.tube(spline([(-.26, 0, z + .20), (-.36, 0, z + .36), (-.40, 0, z + .48)], 4), np.linspace(.095, .062, 9), body, 12), k.tube([(-.38, 0, z + .50), (-.47, 0, z + .44), (-.55, 0, z + .38)], [.066, .056, .038], body, 11)
        for s in (-1, 1):
            k.tube([(-.24, s * .08, z + .1), (-.40, s * .09, z + .02), (-.38, s * .09, z - .12)], [.045, .034, .03], body, 9), k.tube([(.20, s * .08, z + .1), (.33, s * .09, z + .0), (.44, s * .09, z - .1)], [.05, .034, .03], body, 9)
            k.tube([(-.37, s * .035, z + .53), (-.36, s * .045, z + .61)], [.02, .006], body, 7), ball(k, (-.44, s * .052, z + .47), .011, BLACK, nu=8, nv=6)
        k.grid(lambda u, v: (-.31 - .09 * v + .05 * np.sin(u * math.pi), (u - .5) * .05, z + .27 + .27 * v + .03 * np.sin(v * 20)), 4, 12, Mat("fleece", "#2a1f18", .9, wear=0), thick=.02)
        k.tube(spline([(.27, 0, z + .22), (.38, 0, z + .18), (.42, 0, z + .02)], 4), np.linspace(.03, .012, 9), Mat("fleece", "#2a1f18", .9, wear=0), 8)
        k.grid(lambda u, v: (-.10 + .24 * v, .135 * np.sin((u - .5) * 3.0), z + .14 + .145 * np.cos((u - .5) * 3.0) + .035 * np.abs(2 * v - 1) ** 2), 10, 6, Mat("leather", "#b8322c", .4, wear=.4), thick=.012)
    elif k.n == 1:                                                                         # rocket
        with k.at(-.02, 0, z + .16, ry=-90 + 12):
            k.lathe([(0, -.42), (.07, -.42), (.12, -.38), (.155, -.2), (.16, 0), (.13, .22), (.07, .38), (0, .46)], body, 24)
            k.lathe([(.158, -.12), (.163, -.11), (.163, -.05), (.158, -.04)], b, 24)
        for a in (90, 210, 330):
            with k.at(.30, 0, z + .24, rx=a):
                k.prism([(-.02, .10), (.14, .10), (.22, .27), (.10, .27)], -.012, .012, Mat("paint", "#c8322c", .3, wear=.5), .004)
        k.box((.04, 0, z + .30), (.26, .18, .05), Mat("leather", "#26282b", .4, wear=.4), .012), k.tube([(-.13, -.10, z + .42), (-.13, .10, z + .42)], .012, CHROME, 8), k.tube([(-.10, 0, z + .26), (-.13, 0, z + .42)], .016, CHROME, 8)
    elif k.n in (2, 5):                                                                    # car, boat
        P = [(-.44, .02), (-.46, .14), (-.40, .20), (-.14, .22), (-.06, .22), (-.04, .12), (.18, .12), (.22, .26), (.40, .24), (.45, .12), (.43, .02)] if k.n == 2 else [(-.52, .22), (-.40, .20), (-.12, .19), (-.08, .10), (.20, .10), (.22, .20), (.42, .21), (.38, .0), (-.30, .0)]
        with k.at(0, 0, z - .02, rx=90):
            k.prism(P, -.17, .17, body, .02)
        k.box((.09, 0, z + .13), (.20, .24, .05), Mat("leather", "#26282b" if k.n == 2 else "#e4dcc8", .4, wear=.4), .012), k.box((.20, 0, z + .24), (.05, .24, .22), Mat("leather", "#26282b" if k.n == 2 else "#e4dcc8", .4, wear=.4), .015)
        with k.at(-.08, 0, z + .27, ry=60):
            k.tube([(.07 * math.cos(a), .07 * math.sin(a), 0) for a in np.linspace(0, TAU, 20, endpoint=False)], .010, BLACK, 7, closed=True), k.lathe([(0, 0), (.018, .004), (.016, .012), (0, .014)], CHROME, 10)
        if k.n == 2:
            for x in (-.28, .27):
                for s in (-1, 1):
                    with k.at(x, s * .175, z + .02, rx=90):
                        k.lathe([(0, -.03), (.085, -.03), (.095, -.018), (.095, .018), (.085, .03), (0, .03)], RUB, 18), k.lathe([(0, -.034 * s), (.05, -.034 * s), (.05, -.03 * s)], CHROME, 12)
            for s in (-1, 1):
                ball(k, (-.455, s * .11, z + .12), .034, Mat("ceramic", "#f0e6c0", .1, wear=0), (.6, 1, 1))
        else:
            k.tube([(-.25, 0, z + .18), (-.25, 0, z + .60)], .012, CHROME, 7), k.grid(lambda u, v: (-.25 + .20 * u, .01 * np.sin(u * 5), z + .46 + .12 * (v - .5) * (1 - .6 * u) + .06), 6, 4, Mat("canvas", "#e8b52a", .8), thick=.004)
            k.tube([(-.50, -.0, z + .20), (.0, -.175, z + .17), (.40, -.175, z + .19)], .010, Mat("paint", "#f0ece0", .4), 7)
    elif k.n == 3:                                                                         # elephant
        ball(k, (.05, 0, z + .16), .20, body, (1.25, .85, .85)), ball(k, (-.26, 0, z + .28), .135, body)
        k.tube(spline([(-.36, 0, z + .24), (-.46, 0, z + .12), (-.50, 0, z + .0), (-.58, 0, z - .03), (-.62, 0, z + .04)], 4), np.linspace(.055, .024, 17), body, 11)
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: (-.22 + .02 * np.sin(u * 3) + .10 * v * np.cos(u * TAU), s * (.12 + .10 * v + .04 * v * np.sin(u * 3)), z + .30 + .15 * v * np.sin(u * TAU)), 16, 3, body, closed_u=True, thick=.010)
            ball(k, (-.355, s * .075, z + .33), .013, BLACK, nu=8, nv=6)
            for x in (-.12, .20):
                k.tube([(x, s * .10, z + .10), (x, s * .10, z - .14)], [.065, .055], body, 11)
        k.grid(lambda u, v: (-.06 + .26 * v, .19 * np.sin((u - .5) * 2.6), z + .16 + .185 * np.cos((u - .5) * 2.6)), 10, 5, Mat("canvas", "#c8322c", .7, wear=.3), thick=.012)
    else:                                                                                  # duck
        ball(k, (.02, 0, z + .14), .21, body, (1.3, .85, .72)), ball(k, (-.24, 0, z + .38), .125, body)
        k.tube([(-.16, 0, z + .20), (-.22, 0, z + .32)], [.10, .085], body, 12)
        ball(k, (-.37, 0, z + .36), .06, Mat("paint", "#e0762a", .3, wear=.4), (1.1, .9, .35))
        for s in (-1, 1):
            ball(k, (-.33, s * .07, z + .43), .016, BLACK, nu=8, nv=6), ball(k, (.06, s * .17, z + .18), .11, body.but(tint=lin(d) * .85), (1.2, .3, .7))
        k.box((.06, 0, z + .30), (.24, .20, .05), Mat("leather", "#26282b", .4, wear=.4), .012)
        k.tube([(-.13, -.10, z + .46), (-.13, .10, z + .46)], .013, CHROME, 8)


@kind("atm", 5, WALL_SHOP, "store", scale=(1, 1), back=True, budget=3500)
def atm(k):
    """a cash machine as it stands before a corner shop"""
    c, t = k.each([("#2a4a7a", "CASH"), ("#26282b", "ATM"), ("#7a1f24", "CASH 24 HR"), ("#c8c4b8", "ATM"), ("#1f5a3f", "MONEY HERE")])
    m, g = Mat("plastic_grain", c, .45, wear=.4, dirt=.4), Mat("plastic_grain", "#9a9c9e" if k.n != 3 else "#4a4c50", .45, wear=.4, dirt=.4)
    W, D = .42, .46
    k.box((0, 0, .02), (W + .04, D + .04, .04), IRON, .004), k.box((0, .02, .44), (W, D - .04, .80), g, .012, (2, 2, 3))
    k.box((0, -.205, .52), (W * .8, .012, .46), g.but(tint=g.tint * .8), .004), k.box((W * .30, -.213, .52), (.018, .012, .05), CHROME, .002)
    with k.at(ry=90):                                                                      # the head: a wedge
        k.prism([(-.84, -.24), (-.84, .20), (-1.42, .20), (-1.42, .02), (-1.02, -.16), (-.98, -.24)], -W / 2, W / 2, m, .008)
    a = math.atan2(.40, .18)
    with k.at(0, -.074, 1.222, rx=math.degrees(a)):
        k.box((0, .06, .004), (.24, .18, .012), BLACK, .004), k.box((0, .06, .0112), (.215, .155, .001), Mat("ceramic", k.each(["#1f4a7a", "#c4ccd0", "#173a62", "#1f5f52", "#1c4274"]), .1, wear=0, dirt=.15, glow=True), 0)
        ink = Mat("paint", "#1c2a3a" if k.n == 1 else "#f0f4f6", .3, wear=0, dirt=0, glow=True)
        with k.at(0, .06, .0118):
            for j, (l, h) in enumerate((("WELCOME", .021), ("insert card", .015), ("English     Español     中文", .009))):
                with k.at(0, .042 - .036 * j, 0):
                    k.letters(l if j < 2 else "English     Espanol", "Inter", h, .0004, ink, width=.18, detail=True)
        k.box((-.122, -.10, .006), (.034, .070, .012), Mat("plastic", "#2f3338", .3), .003), k.box((-.122, -.082, .013), (.024, .003, .003), Mat("plastic", "#5ad07a", .3, glow=True), 0, detail=True)                        # where the card goes in
        for i in range(12):
            k.box((-.055 + .030 * (i % 4), -.085 - .026 * (i // 4), .006), (.022, .018, .010), CHROME, .002, detail=True)
        k.box((.13, -.10, .006), (.045, .07, .012), Mat("plastic", "#3f7a4a", .3), .003), k.box((.13, -.10, .013), (.036, .004, .002), BLACK, 0, detail=True)
    k.box((0, -.215, .90), (.22, .05, .035), BLACK, .005), k.box((0, -.243, .90), (.17, .006, .010), Mat("plastic", "#0c0c0d", .4), 0)
    k.box((0, .05, 1.53), (W * 1.02, .16, .20), m.but(glow=True, tint=lin(c) * .9) if k.n in (0, 2, 4) else m, .012)
    words(k, t, "ArchivoBlack", .11 if len(t) < 5 else .06, "#f3f0e6", 0, -.0325, 1.53, W * .84)
    k.touch((0, -.2, .95), .3, .5)


@kind("claw_machine", 4, WALL_SHOP | {"sidewalk_shop": .4}, "store", scale=(1, 1), back=True, lit=True, budget=7500)
def claw_machine(k):
    """a box full of plush animals and a claw that never holds one"""
    c, t = k.each([("#d8407a", "GRABBY"), ("#2f6fb0", "LUCKY PAW"), ("#e0a92c", "ONE MORE TRY"), ("#7a3f9a", "SO CLOSE")])
    m = Mat("paint", c, .3, wear=.4, dirt=.35)
    W, D, H = .82, .80, 1.95
    k.box((0, 0, .40), (W, D, .80), m, .015, (3, 3, 3)), k.box((0, .37, 1.25), (W, .05, .95), m.but(tint=lin(c) * .7), .005), k.box((0, 0, 1.82), (W, D, .24), m, .015, (3, 3, 1))
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * (W / 2 - .02), y * (D / 2 - .02), 1.25), (.04, .04, .92), CHROME, .006)
    k.box((0, 0, 1.695), (W - .06, D - .06, .015), Mat("ceramic", "#fff4d8", .3, wear=0, glow=True), .002)
    words(k, t, "Bungee", .12, "#fff3c4", 0, -D / 2 - .003, 1.83, W * .82, glow=True)
    k.box((0, -D / 2 - .05, .84), (W * .9, .16, .05), BLACK, .012), k.tube([(-.12, -D / 2 - .06, .86), (-.12, -D / 2 - .06, .96)], .008, CHROME, 7), ball(k, (-.12, -D / 2 - .06, .98), .022, Mat("plastic", "#c8262a", .25), nu=12, nv=8)
    k.lathe([(0, 0), (.026, 0), (.026, .014), (.02, .02), (0, .021)], Mat("plastic", "#e8c43a", .25, glow=True), 14, c=(.10, -D / 2 - .06, .865))
    k.box((.20, -D / 2 - .008, .36), (.32, .020, .36), CHROME, .006), k.box((.20, -D / 2 - .016, .36), (.27, .010, .30), BLACK, .004), k.box((.20, -D / 2 - .024, .385), (.255, .008, .235), Mat("plastic", "#33363a", .2, wear=.5, dirt=.2), .010)
    words(k, "PRIZE", "Bungee", .040, "#f3f0e6", .20, -D / 2 - .0285, .385, .2)
    k.box((-.22, -D / 2 - .006, .50), (.24, .014, .34), Mat("steel", "#8f9396", .35, wear=.5, dirt=.3), .005)                                # where the coins go
    for z, q in ((.60, "#e8c43a"), (.53, "#c8262a")):
        k.box((-.26, -D / 2 - .016, z), (.075, .012, .055), BLACK, .003), k.box((-.26, -D / 2 - .023, z), (.006, .004, .034), CHROME, 0, detail=True), k.box((-.17, -D / 2 - .015, z), (.075, .006, .040), Mat("plastic", q, .3, glow=True), .002, detail=True)
    k.box((-.22, -D / 2 - .016, .41), (.09, .010, .07), BLACK, .004), k.lathe([(0, 0), (.011, 0), (.011, .006), (0, .008)], CHROME, 10, c=(-.13, -D / 2 - .013, .41), detail=True)
    k.box((0, 0, .025), (W - .08, D - .08, .05), BLACK, 0), k.box((0, -D / 2 - .001, .10), (W * .98, .008, .10), Mat("steel", "#7a7d80", .45, wear=.6, dirt=.6), .002)                              # kicked for years
    for s in (-1, 1):                                                                      # strips of light up the front corners
        k.box((s * (W / 2 - .02), -D / 2 - .003, 1.25), (.014, .006, .86), Mat("plastic", "#fff0c8", .3, wear=0, glow=True), 0)
    for i in range(3):
        k.decal(f"stick_{(k.n * 3 + i) % 8}", (-.30 + .26 * i, -D / 2 - .001, .70 + .02 * (i % 2)), (0, -1, 0), w=.075, rot=k.u(-14, 14), detail=True)
    g = np.random.default_rng((k.seed, 4))                                                 # plush, heaped up towards the back
    cols = ["#d8a07a", "#e8d8c0", "#7fb0d8", "#e88aa8", "#8a5a3a", "#9ad0a0", "#f0d04a", "#b08ad0", "#e4e4e0"]
    heap = lambda x, y: .85 + .20 * (y + .35) + .03 * np.sin(x * 19 + k.n) * np.sin(y * 23)  # noqa: E731
    nu, nv = (12, 9) if not k.lod else (5, 4)
    U, V = np.meshgrid(np.linspace(-.38, .38, nu), np.linspace(-.37, .34, nv))
    Z = heap(U, V) + g.uniform(-.018, .018, U.shape)
    I = np.arange(nu * nv).reshape(nv, nu)
    F = np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])
    k.add(np.column_stack([U.ravel(), V.ravel(), Z.ravel()]), F, Mat("fleece", "#ffffff", .95, wear=0, dirt=.1), tint=np.array([lin(cols[j]) * .7 for j in g.integers(0, len(cols), nu * nv)]))   # the ones below
    for i in range(26 if not k.lod else 9):
        x, y = g.uniform(-.32, .32), g.uniform(-.30, .28)
        z, r = float(heap(x, y)) - .012, g.uniform(.050, .078) * (1.35 if k.lod else 1)
        f = Mat("fleece", cols[int(g.integers(len(cols)))], .95, wear=0, dirt=.05, scale=.3)
        ball(k, (x, y, z + r * .6), r, f, (1, .9, .95), 10, 7)
        if not k.lod:
            for s in (-1, 1):
                ball(k, (x + s * r * .62, y, z + r * 1.4), r * .33, f, nu=7, nv=5)
                ball(k, (x + s * r * .32, y - r * .82, z + r * .8), r * .10, BLACK, nu=5, nv=4, detail=True)
            ball(k, (x, y - r * .9, z + r * .5), r * .26, f.but(tint=f.tint * .4 + .5), nu=7, nv=5)
    k.tube([(.05, .02, 1.69), (.05, .02, 1.42)], .012, CHROME, 7), k.lathe([(0, 1.37), (.035, 1.375), (.04, 1.42), (0, 1.43)], CHROME, 14, c=(.05, .02, 0))
    for i in range(3):
        a = i * TAU / 3 + .4
        d = np.array([math.cos(a), math.sin(a), 0])
        k.tube([np.array([.05, .02, 1.385]) + d * .03, np.array([.05, .02, 1.33]) + d * .085, np.array([.05, .02, 1.25]) + d * .07, np.array([.05, .02, 1.225]) + d * .03], .006, CHROME, 5)


@kind("community_fridge", 4, {"sidewalk_shop": .12}, "store", scale=(1, 1), back=True, budget=6000)
def community_fridge(k):
    """a fridge on the walk that anybody may fill or empty, in a painted shelter"""
    c, d = k.each([("#e8b52a", "#2a7a8a"), ("#d8697f", "#3f7a4a"), ("#3f8ab0", "#e8d8a0"), ("#5a9a5a", "#d8602c")])
    w, f = Mat("wood_paint", c, .7, wear=.7, dirt=.4), Mat("paint", d, .35, wear=.4, dirt=.35)
    k.box((0, .33, 1.02), (1.36, .03, 2.04), w, .004, (3, 1, 4))
    for s in (-1, 1):
        k.box((s * .67, 0, 1.0), (.03, .66, 2.0), w, .004, (1, 3, 4))
    with k.at(0, 0, 2.06, rx=6):
        k.box((0, -.02, 0), (1.5, .86, .035), Mat("galv", "#a5a8a8", .5, wear=.2, dirt=.4), .003, (6, 4, 1))
    k.box((-.28, .02, .84), (.62, .56, 1.60), f, .025, (3, 3, 5)), k.box((-.28, -.262, .84), (.60, .012, 1.56), f, .01), k.box((-.28, -.268, 1.20), (.60, .004, .008), BLACK, 0), k.box((-.03, -.285, 1.05), (.02, .025, .30), CHROME, .006)
    words(k, "TAKE WHAT", "CaveatBrush", .085, "#fff7e0", -.29, -.2695, 1.50, .5), words(k, "YOU NEED", "CaveatBrush", .085, "#fff7e0", -.29, -.2695, 1.39, .46)
    words(k, "LEAVE WHAT YOU CAN", "CaveatBrush", .05, "#fff7e0", -.29, -.2695, 1.28, .5)
    for i in range(7):                                                                     # painted flowers
        x, z = -.29 + .22 * math.cos(i * 2.4) * (i / 7) ** .5, .62 + .42 * math.sin(i * 2.4) * (i / 7) ** .5
        with k.at(x, -.2695, z, rx=90):
            q = [(.055 * (1 + .35 * math.cos(6 * a)) * math.cos(a), .055 * (1 + .35 * math.cos(6 * a)) * math.sin(a)) for a in np.linspace(0, TAU, 30, endpoint=False)]
            k.prism(q, 0, .001, Mat("paint", ["#f3f0e6", "#e88aa8", "#f0c84a", c][i % 4], .5, wear=.2), 0), k.prism(circle(.018, 10)[:, :2], .001, .002, Mat("paint", "#d8602c", .5), 0, detail=True)
    for z in (.45, .85, 1.25):                                                             # a pantry beside it
        k.box((.36, .06, z), (.58, .48, .022), OAK, .003)
        for i in range(6):
            x, y = .13 + .09 * i, k.u(-.10, .08)
            q = i + int(z * 7) + k.n
            if q % 3 == 0:
                k.lathe([(0, z + .011), (.037, z + .011), (.037, z + .015), (.0355, z + .018), (.0355, z + .108), (.037, z + .111), (.037, z + .115), (.034, z + .115), (.034, z + .112), (0, z + .112)], CHROME, 14, c=(x, y, 0))
                k.wrap(f"can_{q % 8}" if q % 2 else f"jar_{q % 8}", .0359, z + .019, z + .107, 10, 190, 350, c=(x, y), rough=.5)
            elif q % 3 == 1:
                k.box((x, y, z + .095), (.075, .05, .165), Mat("cardboard", ["#d8a53a", "#c8602c", "#5a8ab0"][q % 3 + (q % 2)], .6, wear=.1), .002), k.decal(f"pack_{q % 5}", (x, y - .0252, z + .095), (0, -1, 0), w=.072, h=.158, rough=.5, reach=.006)
            else:
                k.pillow((x, y, z + .06), (.085, .07, .10), Mat("film", ["#e8e0d0", "#d8b07a", "#c84a3a"][i % 3], .35, wear=0), .02, (4, 4, 4), puff=.005)
    k.touch((0, -.3, .2), .8, .6, dirt=True)


@kind("shoeshine_stand", 3, {"office_lobby": 1}, "trade", scale=(1, 1), back=True, budget=5000)
def shoeshine_stand(k):
    """a high chair on a step with brass rests for the feet, brushes and tins"""
    w = k.each([Mat("wood_finish", "#4a2a1a", .4, wear=.5, dirt=.3), Mat("wood_finish", "#7a4a2a", .45, wear=.5, dirt=.3), Mat("wood_paint", "#7a1f24", .5, wear=.7, dirt=.3)])
    l, brass = Mat("leather", k.each(["#7a1f1c", "#26282b", "#2a4a3a"]), .4, wear=.5, dirt=.3), Mat("steel", "#b8924a", .3, wear=.4, dirt=.3)
    n = k.each([1, 2, 1])
    W = .80 * n
    k.box((0, 0, .18), (W, 1.10, .36), w, .008, (3 * n, 3, 2)), k.box((0, -.40, .09), (W, .30, .18), w, .006)
    for i in range(n):
        x = (i - (n - 1) / 2) * .80
        k.box((x, .22, .58), (.62, .56, .44), w, .008), k.pillow((x, .18, .84), (.56, .54, .11), l, .03, (6, 6, 3), puff=.012), k.pillow((x, .46, 1.24), (.56, .09, .74), l, .03, (6, 2, 7), puff=.012)
        k.box((x, .52, 1.24), (.62, .035, .86), w, .006)
        for s in (-1, 1):
            k.box((x + s * .33, .20, 1.06), (.05, .54, .05), w, .012), k.box((x + s * .33, -.04, .84), (.045, .045, .42), w, .008)
            k.tube([(x + s * .12, -.28, .36), (x + s * .12, -.28, .50)], .012, brass, 8)                                                          # a rest: a small sole of brass
            with k.at(x + s * .12, -.30, .51, rx=18):
                k.prism([(-.035, -.12), (.035, -.12), (.042, .02), (.03, .11), (-.03, .11), (-.042, .02)], 0, .012, brass, .003)
        for j in range(4):
            k.lathe([(0, 0), (.040, 0), (.040, .022), (0, .023)], Mat("paint", ["#26282b", "#7a4a2a", "#a8322c", "#c8a43a"][j], .3, .5, wear=.4), 14, c=(x - .24 + .10 * j, -.44, .18))
        k.box((x + .26, -.40, .205), (.16, .055, .03), OAK, .006), k.box((x + .26, -.40, .185), (.15, .045, .02), Mat("fleece", "#1c1814", .95), .002)
    with k.at(0, .545, 1.86):
        k.box((0, 0, 0), (W * .9, .025, .24), w, .005), words(k, "SHOE SHINE", "DMSerifDisplay", .11, "#e8c878", 0, -.0145, 0, W * .8)
        for s in (-1, 1):
            k.box((s * W * .4, .0, -.40), (.03, .02, .9), w, .003)


BUSK = [("amp", "electric"), ("buckets",), ("keys",), ("horn",), ("one man band",), ("cello case", "stool")]


@kind("busker_kit", 6, {"waterfront": 1.2, "sidewalk_shop": .25, "park": .4, "market": .5}, "music", scale=(1, 1), budget=8000)
def busker_kit(k):
    """what a street musician has left for a moment: amplifier and guitar, upturned buckets, a keyboard, a trumpet on its stand, a drum with cymbals, an open case with coins"""
    st = IRON

    def amp(x, y, w=.42, h=.44, rz=0, c="#26241f", cloth="#a5895a"):
        with k.at(x, y, 0, rz=rz):
            k.box((0, 0, h / 2), (w, .24, h), Mat("canvas", c, .7, wear=.4, dirt=.3), .012), k.box((0, -.122, h * .42), (w * .88, .006, h * .66), Mat("canvas", cloth, .85, wear=.1), .002), k.box((0, -.122, h * .86), (w * .88, .008, h * .12), CHROME if c != "#26241f" else Mat("steel", "#b8924a", .35), .002)
            for i in range(6):
                k.tube([(-w * .34 + i * w * .13, -.126, h * .86), (-w * .34 + i * w * .13, -.142, h * .86)], .010, BLACK, 8, detail=i % 2 == 0)
            k.tube(fillet([(-.10, 0, h), (-.10, 0, h + .03), (.10, 0, h + .03), (.10, 0, h)], .02), .009, BLACK, 7)

    def case(x, y, rz, c="#1c1c1e", inside="#7a1f2a", L=1.05):
        """an open guitar case, some money in it"""
        g = np.random.default_rng((k.seed, 8))
        P = spline([(-.17, -.50), (-.21, -.30), (-.13, -.08), (-.16, .10), (-.07, .24), (-.055, .50), (0, .54), (.055, .50), (.07, .24), (.16, .10), (.13, -.08), (.21, -.30), (.17, -.50), (0, -.55)], 3, True)[:, :2] * L
        with k.at(x, y, 0, rz=rz):
            m = Mat("plastic_grain", c, .5, wear=.6, dirt=.4)
            k.prism(P, 0, .012, m, .003), k.prism(P * .955, .012, .020, Mat("fleece", inside, .95, wear=0, dirt=.2), 0)
            R = np.column_stack([P, 0 * P[:, 0]])
            k.loft([R + [0, 0, .005], R * [1.01, 1.01, 1] + [0, 0, .11], R * [.97, .97, 1] + [0, 0, .11], R * [.955, .955, 1] + [0, 0, .015]], m, (False, False), sharp=40)
            with k.at(.20 * L, 0, .11, ry=-112), k.at(.20 * L, 0, 0):
                k.prism(P, -.012, 0, m, .003), k.loft([R + [0, 0, -.005], R * [1.01, 1.01, 1] + [0, 0, .06], R * [.97, .97, 1] + [0, 0, .06]], m, (False, False), sharp=40), k.prism(P * .955, 0, .004, Mat("fleece", inside, .95, wear=0, dirt=.2), 0)
            for i in range(16 if not k.lod else 0):
                a, b = g.normal(0, .06), g.normal(-.22, .12)
                k.lathe([(0, .022), (.011, .022), (.011, .0205)], Mat("steel", ["#b0b2b4", "#9a5f3a", "#a8aaac"][i % 3], .35), 10, c=(a, b, 0), least=5)
            for i in range(4):
                with k.at(g.normal(0, .06), g.normal(-.20, .14), .021 + .002 * i, rz=g.uniform(0, 360)):
                    k.grid(lambda u, v: ((u - .5) * .066, (v - .5) * .156, .012 * np.abs(2 * v - 1) ** 2 + .004 * np.sin(u * 5)), 3, 6, Mat("paper", "#8fa58a", .8, wear=.2, dirt=.2, cut=False), thick=.0006, detail=i > 1)

    def stool(x, y, r=.17, h=.46, c="#26282b"):
        k.lathe(fillet([(0, h - .05), (r, h - .05), (r, h), (0, h + .005)], .015), Mat("leather", c, .5, wear=.5), 20, c=(x, y, 0))
        for i in range(3):
            a = i * TAU / 3 + .5
            k.tube([(x, y, h * .55), (x + .20 * math.cos(a), y + .20 * math.sin(a), 0)], .010, CHROME, 7), k.tube([(x, y, h - .05), (x, y, h * .4)], .014, CHROME, 8, detail=i > 0)

    def mic(x, y, h=1.35):
        k.lathe([(0, 0), (.13, 0), (.13, .012), (.03, .02), (0, .02)], st, 22, c=(x, y, 0)), k.tube([(x, y, 0), (x, y, h * .75), (x + .02, y + .02, h * .78), (x + .28, y + .10, h)], .009, st, 7)
        k.tube([(x + .28, y + .10, h), (x + .37, y + .13, h + .02)], [.012, .016], BLACK, 9), ball(k, (x + .385, y + .135, h + .024), .025, Mat("steel", "#6a6c6e", .5), nu=12, nv=8)

    def guitar(x, y, rz, c, solid):
        """on its stand, leaning back"""
        P = spline([(0, -.24), (.13, -.21), (.175, -.10), (.13, .02), (.105, .08), (.12, .16), (.09, .22), (0, .235), (-.09, .22), (-.12, .16), (-.105, .08), (-.13, .02), (-.175, -.10), (-.13, -.21)], 3, True)[:, :2] * (.86 if solid else 1.05)
        with k.at(x, y, .32, rz=rz), k.at(rx=-14 + 90):
            t = .045 if solid else .10
            k.prism(P, -t, 0, Mat("wood_finish" if not solid else "paint", c, .2, wear=.3, dirt=.15), .008), k.box((0, .42, .006), (.046, .50, .024), Mat("wood_finish", "#3f2a1c", .4), .004), k.box((0, .70, .0), (.07, .13, .016), Mat("wood_finish", "#26180f", .4), .006)
            if solid:
                for q in (-.10, -.02, .05):
                    k.box((0, q, .004), (.075, .025, .010), BLACK, .002)
            else:
                k.lathe([(0, .0012), (.045, .0012)], Mat("soil", "#120c08", .9), 18, c=(0, .03, 0)), k.box((0, -.12, .005), (.13, .022, .010), Mat("wood_finish", "#26180f", .4), .002)
            for i in range(6):
                q = (i - 2.5) * .0068
                k.tube([(q * 1.2, -.12, .012), (q, .66, .020)], .0008, CHROME, 3, detail=True)
        for s in (-1, 1):
            k.tube([(x + s * .16, y - .10, 0), (x + s * .05, y + .06, .16), (x, y + .13, .52)], .008, st, 6)
    if k.n == 0:
        amp(-.45, .15, rz=8), guitar(.10, .10, -10, "#a8322c", True), mic(.45, -.05), case(-.02, -.62, 80)
        k.tube(spline([(-.40, .03, .36), (-.25, -.12, .02), (-.05, -.15, .008), (.08, .02, .10)], 5), .003, BLACK, 5)
    elif k.n == 1:                                                                         # drums of buckets and a pan
        for i, (x, y, r, c) in enumerate(((-.42, .05, .15, "#e4e2da"), (-.12, -.18, .15, "#d8622c"), (.20, -.12, .15, "#e4e2da"), (.46, .12, .17, "#2f5f9a"))):
            h = .37
            k.lathe([(0, h), (r * .86, h), (r * .88, h - .008), (r, .02), (r + .008, .02), (r + .008, 0), (r - .004, 0)], Mat("plastic", c, .5, wear=.8, dirt=.6), 28, c=(x, y, 0))
        k.lathe([(0, .012), (.12, .010), (.16, .05), (.165, .05)], Mat("steel", "#8f9294", .4, wear=.6), 24, c=(.0, .32, 0)), stool(.02, .55, .16, .38)
        for s in (-1, 1):
            k.tube([(.10 + s * .03, -.32, .385), (.16 + s * .10, .06, .378)], [.006, .008], OAK, 6)
        k.lathe([(0, .006), (.13, .004), (.135, .10), (.14, .10)], Mat("plastic", "#e8b52a", .5, wear=.5, dirt=.5), 22, c=(-.05, -.62, 0))
    elif k.n == 2:                                                                         # keyboard on an X stand
        for s in (-1, 1):
            k.tube([(s * .36, -.14, .02), (s * .36, .14, .74)], .012, st, 7), k.tube([(s * .36, .14, .02), (s * .36, -.14, .74)], .012, st, 7), k.tube([(s * .36, -.17, .015), (s * .36, .17, .015)], .013, st, 7)
        for y in (-.14, .14):
            k.tube([(-.36, y, .74), (.36, y, .74)], .012, st, 7)
        k.box((0, 0, .80), (1.20, .30, .085), BLACK, .012), k.box((0, -.07, .846), (1.12, .135, .010), Mat("plastic", "#eceae2", .25, wear=.1), .001)
        for i in range(36 if not k.lod else 0):
            if i % 7 not in (2, 6):
                k.box((-.545 + i * .0311 + .0155, -.045, .858), (.014, .085, .012), Mat("plastic", "#141416", .3), .002)
        stool(.05, -.55), amp(.78, .10, .34, .36, -12, "#1c1c1e", "#3a3a3c"), case(-.62, -.70, 60, "#5a3a24", "#2a4a3a", .8)
    elif k.n == 3:                                                                         # a trumpet, a music stand
        b = Mat("steel", "#c8a04a", .2, wear=.3, dirt=.25)
        k.tube([(-.35, 0, .0), (-.35, 0, .95)], .009, st, 7), k.box((-.35, -.03, 1.08), (.48, .012, .32), st, .002, rot=0)
        for i in range(3):
            a = i * TAU / 3
            k.tube([(-.35, 0, .28), (-.35 + .26 * math.cos(a), .26 * math.sin(a), 0)], .007, st, 6)
        with k.at(-.35, -.040, 1.08):
            for s in (-1, 1):
                k.box((s * .11, 0, .0), (.20, .002, .27), Mat("paper", "#ecebe2", .8, wear=.1), 0)
                for q in range(6 if not k.lod else 0):
                    k.box((s * .11, -.0016, .10 - .04 * q), (.17, .0008, .012), Mat("paint", "#3a3c40", .7), 0)
        stool(.10, .15), amp(.60, .25, .32, .34, -16, "#1c1c1e", "#3a3a3c")
        with k.at(.12, .13, .53, rz=30):                                                    # it lies on the stool
            k.tube(fillet([(-.26, 0, .03), (.10, 0, .03), (.17, 0, .03), (.17, 0, .11), (-.08, 0, .11), (-.08, 0, .045), (.02, 0, .045)], .035), .0065, b, 8), k.tube([(-.05, 0, .03), (-.18, 0, .03), (-.24, 0, .03), (-.28, 0, .03)], [.007, .014, .034, .062], b, 14)
            for i in range(3):
                k.tube([(-.02 + .028 * i, .0, .0), (-.02 + .028 * i, .0, .15)], .010, b, 9)
        case(.10, -.55, 84, "#3a2a22", "#2a2f5a", .62)
    elif k.n == 4:                                                                         # one-man band: big drum, cymbals, washboard, guitar
        with k.at(0, .20, .31, rx=90):
            k.lathe([(0, -.17), (.27, -.17), (.285, -.168), (.29, -.15), (.29, .15), (.285, .168), (.27, .17), (0, .17)], Mat("paint", "#c8322c", .3, wear=.5), 36), k.lathe([(0, .1705), (.262, .1705), (.262, .169)], Mat("paper", "#e8e0c8", .6, wear=.3), 32)
            k.lathe([(.268, .172), (.292, .175), (.292, .15), (.29, .148)], CHROME, 32)
        words(k, "ONE", "Rye", .13, "#7a1f1c", 0, .0285, .37, .34), words(k, "MAN BAND", "Rye", .07, "#7a1f1c", 0, .0285, .24, .40)
        for s in (-1, 1):
            k.tube([(s * .25, .10, .10), (s * .34, .0, 0)], .010, CHROME, 7)
        k.tube([(.30, .25, .30), (.30, .25, .95)], .008, CHROME, 7)
        for z in (.95, .99):
            k.lathe([(.006, z), (.15, z - .010), (.03, z + .012), (.02, z + .020), (.006, z + .020)], Mat("steel", "#c8a04a", .25, wear=.2), 28, c=(.30, .25, 0))
        guitar(-.52, .15, 14, "#c08a4a", False), stool(.05, .62), case(.05, -.60, 90, "#4a2f1f", "#7a1f2a")
        with k.at(.62, .10, .0, rz=-10), k.at(rx=-8):
            k.box((0, 0, .32), (.32, .025, .62), OAK, .004), k.grid(lambda u, v: ((u - .5) * .26, -.016 - .006 * np.sin(v * 90), .16 + .36 * v), 2, 60, Mat("galv", "#a8acac", .4, wear=.4), sharp=80)
    else:                                                                                  # accordion on a chair, hat for coins
        for x in (-.18, .18):
            for y in (-.17, .17):
                k.tube([(x, y, .45), (x * 1.1, y * 1.15, 0)], .014, OAK, 7)
        k.box((0, 0, .46), (.42, .42, .03), OAK, .008)
        for s in (-1, 1):
            k.tube([(s * .18, .18, .46), (s * .19, .24, .92)], .014, OAK, 7)
        for z in (.68, .80, .91):
            k.box((0, .225, z), (.38, .018, .05), OAK, .006)
        red = Mat("ceramic", "#8a1f24", .15, wear=.2, dirt=.1)
        with k.at(0, -.02, .475, rz=8):
            k.box((-.15, 0, .18), (.10, .19, .34), red, .012), k.box((.15, 0, .17), (.09, .19, .32), red, .012)
            k.grid(lambda u, v: (-.10 + .20 * u, (.085 - .010 * (np.floor(u * 22) % 2)) * np.cos(v * TAU) * 1.05, .175 + (.150 - .012 * (np.floor(u * 22) % 2)) * np.sin(v * TAU)), 22, 16, Mat("cardboard", "#26282b", .6, wear=.2), sharp=20)
            for i in range(14):
                k.box((-.206, -.055, .035 + .021 * i), (.012, .07, .017), Mat("plastic", "#ece8dc", .25), .002, detail=True)
        amp(-.62, .10, .30, .30, 14, "#4a3a2a", "#a5895a")
        with k.at(.05, -.58, .115):                                                   # the hat, upside down
            k.lathe([(0, -.115), (.075, -.115), (.085, -.10), (.092, -.012), (.150, .0), (.150, -.003), (.088, -.016), (.080, -.10), (0, -.110)], Mat("fleece", "#4a4038", .95, wear=.1, dirt=.3), 26)
        for i in range(5):
            k.lathe([(0, .012 + .001 * i), (.011, .012 + .001 * i), (.011, .0105 + .001 * i)], CHROME, 9, c=(.05 + .03 * math.cos(i * 2.4), -.58 + .03 * math.sin(i * 2.4), 0), detail=True)


@kind("pedicab", 4, {"waterfront": .5}, "wheels", scale=(1, 1), budget=8000)
def pedicab(k):
    """a tricycle with a bench for two and a roof, for hire along the water; along x, front at -x"""
    c, r = k.each([("#e0a92c", "#26282b"), ("#c8322c", "#f0e8d8"), ("#2f8a7a", "#e8dcc0"), ("#5a3f8a", "#e8b52a")])
    p, cl = Mat("paint", c, .3, wear=.5, dirt=.4), Mat("canvas", r, .8, wear=.2, dirt=.4)
    wheel(k, (-1.18, 0, .335), .335, RUB, RIM, CHROME, 24, "y", .024)
    for s in (-1, 1):
        wheel(k, (.55, s * .50, .335), .335, RUB, RIM, CHROME, 24, "y", .024)
        k.grid(lambda u, v, s=s: (.55 + .40 * np.cos(math.pi * (.08 + .84 * u)), s * (.44 + .13 * v), .345 + .40 * np.sin(math.pi * (.08 + .84 * u))), 14, 2, p, thick=.006)
    k.tube([(-1.02, 0, .80), (-1.18, 0, .335)], .016, p, 9), k.tube([(-.98, 0, .92), (-.62, 0, .36), (.40, 0, .36)], .024, p, 10), k.tube([(-.62, 0, .36), (-.50, 0, .84)], .018, p, 9), k.tube([(-.98, 0, .84), (-.52, 0, .72)], .016, p, 9), k.tube([(.55, -.50, .335), (.55, .50, .335)], .018, IRON, 9)
    k.tube(fillet([(-.86, -.30, 1.06), (-1.00, -.24, 1.08), (-1.02, 0, 1.0), (-1.00, .24, 1.08), (-.86, .30, 1.06)], .05), .013, CHROME, 8), k.tube([(-1.02, 0, .84), (-1.02, 0, 1.02)], .014, CHROME, 8)
    k.pillow((-.50, 0, .88), (.26, .20, .07), Mat("leather", "#1c1c1e", .5, wear=.5), .03, (5, 4, 2), puff=.01)
    with k.at(-.62, -.03, .36, rx=90):
        k.lathe([(0, -.004), (.095, -.004), (.095, .004), (0, .004)], IRON, 26)
    for s in (-1, 1):
        k.beam((-.62, s * .05, .36), (-.62 + s * .13, s * .06, .36 + s * .10), .02, .012, CHROME), k.box((-.62 + s * .13, s * .11, .36 + s * .10), (.09, .08, .022), BLACK, .005)
    # the cabin
    k.box((.36, 0, .40), (.95, .86, .04), p, .01), k.box((.55, 0, .56), (.46, .84, .28), p, .02, (2, 3, 1)), k.pillow((.52, 0, .75), (.48, .84, .12), Mat("leather", r, .45, wear=.4, dirt=.3), .035, (6, 8, 3), puff=.015)
    with k.at(.80, 0, 1.00, ry=10):
        k.pillow((0, 0, 0), (.10, .84, .52), Mat("leather", r, .45, wear=.4, dirt=.3), .035, (2, 8, 6), puff=.02), k.box((.06, 0, 0), (.03, .88, .56), p, .01)
    k.tube(fillet([(-.10, -.40, .42), (-.14, -.40, .62), (-.14, .40, .62), (-.10, .40, .42)], .04), .014, CHROME, 8)
    for s in (-1, 1):
        k.tube(fillet([(.88, s * .43, .60), (.92, s * .43, 1.60), (.55, s * .43, 1.92), (-.05, s * .43, 1.86)], [0, .2, .2, 0]), .013, CHROME, 8), k.tube([(.10, s * .43, .42), (.16, s * .43, 1.88)], .010, CHROME, 7)
    k.grid(lambda u, v: (np.interp(u, [0, .12, .35, .55, 1], [1.02, .98, .86, .55, -.16]), (v - .5) * .94, np.interp(u, [0, .12, .35, .55, 1], [1.30, 1.55, 1.80, 1.955, 1.89]) + .03 * np.sin(math.pi * v) - .012 * np.sin(math.pi * v) * np.sin(u * 19) ** 2), 20, 8, cl, thick=.006, sharp=50)
    for i in range(8):                                                                     # fringe
        k.grid(lambda u, v, i=i: (-.16 + .004 * np.sin(u * 7), -.47 + .94 * (i + u) / 8, 1.89 - .10 * v * np.sin(u * math.pi) ** .5), 6, 2, cl.but(tint=lin(c)), thick=.003, detail=i % 2 == 1)
    with k.at(.80, 0, 1.00, ry=10), k.at(.0765, 0, .05, rz=90):
        words(k, k.each(["BAY RIDES", "PEDAL TAXI", "SEAWALL CAB", "UPHILL?"]), "Righteous", .13, "#f3ecd8" if k.n != 2 else "#f0e0a8", 0, 0, 0, .74)
    for i in range(9):                                                                     # lights round the roof
        ball(k, (-.16, -.44 + .11 * i, 1.80), .013, Mat("ceramic", "#ffd890", .2, wear=0, glow=True), nu=7, nv=5, detail=i % 2 == 1)


# ------------------------------------------------------------------ on water and wires
@kind("buoy", 7, {}, "ships", scale=(1, 1), budget=5000, coarse=900)
def buoy(k):
    """red and green buoys of the channels, a bell in its cage, a mooring ball, a crab float; the water's surface is z = 0"""
    k.ground, k.centre = False, (0, 0)
    red, green, wh = (Mat("paint", c, .4, wear=.5, dirt=.6) for c in ("#a8281e", "#1f6a44", "#d8d6cc"))
    weed = Mat("soil", "#2f3a24", .9, wear=0)
    if k.n in (0, 1, 2):                                                                   # a lit buoy: float, tower, lamp; 2 with a bell
        m = [red, green, red][k.n]
        tilt = [5, -7, 4][k.n]
        with k.at(rx=tilt, ry=k.each([3, 4, -5])):
            k.lathe([(0, -.7), (1.0, -.7), (1.12, -.5), (1.12, .30), (1.0, .42), (0, .46)], m, 34), k.lathe([(1.122, -.5), (1.128, -.45), (1.128, .02), (1.122, .10)], weed, 34)
            for i in range(4):
                a = i * TAU / 4 + .4
                k.tube([(.80 * math.cos(a), .80 * math.sin(a), .42), (.34 * math.cos(a), .34 * math.sin(a), 2.9)], .035, m, 8)
            for z, q in ((1.3, .63), (2.2, .47), (2.9, .36)):
                k.tube([(q * math.cos(b), q * math.sin(b), z) for b in np.linspace(0, TAU, 20, endpoint=False)], .022, m, 6, closed=True)
            k.lathe([(0, 2.88), (.40, 2.88), (.40, 2.93), (0, 2.94)], m, 22), k.lathe([(0, 2.94), (.10, 2.94), (.10, 3.05), (.075, 3.07), (.075, 3.22), (.05, 3.26), (0, 3.27)], Mat("ceramic", "#ff5a3a" if m is red else "#5affa0", .15, wear=0, glow=True), 16)
            for s in (0, 1):                                                               # radar reflector: crossed plates
                with k.at(0, 0, 2.52, rz=90 * s + 20):
                    k.box((0, 0, 0), (.52, .006, .52), Mat("steel", "#9a9c9c", .4, wear=.4), 0)
            if k.n == 2:
                k.lathe([(.29, 1.42), (.30, 1.46), (.20, 1.66), (.10, 1.80), (0, 1.82)], Mat("steel", "#8a7a4a", .4, wear=.4, dirt=.4), 26), k.lathe([(.10, 1.79), (.19, 1.65), (.28, 1.45)], Mat("steel", "#5a4f34", .6), 26)
                for i in range(4):
                    a = i * TAU / 4
                    k.tube([(.05 * math.cos(a), .05 * math.sin(a), 1.98), (.38 * math.cos(a), .38 * math.sin(a), 1.44)], .012, IRON, 6), ball(k, (.38 * math.cos(a), .38 * math.sin(a), 1.44), .05, IRON, nu=10, nv=7)
            with k.at(0, -.60, 1.02, rx=90 - 8):
                k.box((0, 0, 0), (.5, .42, .012), m, .003), k.letters(["4", "7", "2"][k.n], "ArchivoBlack", .30, .004, Mat("paint", "#f3f0e6", .5), z=.007)
    elif k.n in (3, 4):                                                                    # can and nun: green flat, red pointed
        m = [None, None, None, green, red][k.n]
        with k.at(rx=6, ry=-5):
            k.lathe([(0, -.4), (.42, -.4), (.44, -.3), (.44, .55), (.40, .60), (0, .61)] if k.n == 3 else [(0, -.4), (.42, -.4), (.44, -.3), (.44, .20), (.20, .85), (.10, .98), (0, 1.0)], m, 28), k.lathe([(.442, -.3), (.446, -.28), (.446, .02), (.442, .06)], weed, 28)
            k.tube([(-.10, 0, .60 if k.n == 3 else .97), (-.07, 0, .70 if k.n == 3 else 1.06), (.07, 0, .70 if k.n == 3 else 1.06), (.10, 0, .60 if k.n == 3 else .97)], .016, IRON, 7)
    elif k.n == 5:                                                                         # mooring ball
        ball(k, (0, 0, .10), .30, wh, nu=26, nv=16), k.lathe([(.296, .05), (.301, .06), (.301, .13), (.296, .14)], Mat("paint", "#2a5a9a", .4, wear=.4), 30)
        k.tube([(.05 * math.cos(a), 0, .42 + .05 * math.sin(a)) for a in np.linspace(0, TAU, 14, endpoint=False)], .012, CHROME, 7, closed=True)
    else:                                                                                  # floats of crab pots with a flag on a rod
        for i, (x, y, c) in enumerate(((0, 0, "#d8622c"), (.9, .5, "#e4e2da"), (-.7, .8, "#e8c43a"))):
            with k.at(x, y, .04, rx=60 - 20 * i, rz=70 * i):
                k.lathe([(0, -.16), (.06, -.15), (.09, -.06), (.09, .06), (.06, .15), (0, .16)], Mat("foam", c, .7, wear=.4, dirt=.4), 18)
        with k.at(0, .3, 0, rx=7):
            k.tube([(0, 0, -.5), (0, 0, 1.9)], .014, Mat("plastic", "#d8d4c8", .5), 7), k.lathe([(0, -.1), (.10, -.1), (.12, .0), (.10, .1), (0, .1)], Mat("foam", "#d8622c", .7), 16)
            k.grid(lambda u, v: (.35 * u, .03 * np.sin(u * 7), 1.62 + .24 * v - .03 * u), 8, 4, Mat("canvas", "#26282b", .8), thick=.002)


def shoe(k, c, sole, lace="#e8e4d8", cap=True):
    """a sneaker, toe to +x, sole at z = 0"""
    with k.at(rz=90):
        _shoe(k, Mat("canvas", c, .9, wear=.5, dirt=.6, scale=.5), k.n, sole=sole, lace=lace, cap=sole if cap else None)


@kind("wire_shoes", 6, {}, "sky", scale=(1, 1), budget=4500, coarse=600)
def wire_shoes(k):
    """a pair of shoes thrown over a wire; the origin is on the wire, which runs along x"""
    k.ground, k.centre = False, (0, 0)
    for j in range(2 if k.n in (3, 5) else 1):
        c, s = k.each([("#a8322c", "#e4e0d4"), ("#26282b", "#e4e0d4"), ("#d8d4c8", "#d8d4c8"), ("#2f5f9a", "#e4e0d4"), ("#3f3a34", "#8a6a44"), ("#e0a92c", "#26282b")]) if j == 0 else ("#4a4c50", "#d8d4c8")
        x0, l = j * .5, (.42, .62)
        lace = Mat("canvas", "#e0dcd0", .9, wear=0, dirt=.4)
        for q, side in enumerate((-1, 1)):
            L = l[q] + k.u(-.05, .08)
            x = x0 + .03 * side
            k.tube(spline([(x0, 0, .008), (x, side * .035, -.05), (x, side * .05, -L * .6), (x, side * .055, -L)], 4), .0022, lace, 4)
            with k.at(x, side * .055, -L, rz=k.u(0, 360), ry=k.u(38, 66)), k.at(-.0, 0, -.085):   # it hangs by the lace: heel up, toe down
                shoe(k, c, s)


FLAGS5 = ("#2f5f9a", "#e4e2da", "#b8322c", "#2f7a4a", "#e0b43a")


@kind("prayer_flags", 5, {"yard": .8, "roof": .6}, "garden", scale=(.95, 1.05), budget=5000, coarse=700)
def prayer_flags(k):
    """a line of small flags between two poles of bamboo: the five colours, faded by the wind; bunting of triangles; patterned cloths"""
    L, H = k.each([4.2, 3.4, 5.0, 3.8, 4.6]), k.each([2.3, 2.0, 2.5, 2.2, 2.4])
    b, fade = Mat("wood", "#b8a068", .7, wear=.2, dirt=.4), k.each([.75, 1.0, .55, 1.0, .9])
    for s in (-1, 1):
        k.tube([(s * L / 2, 0, 0), (s * (L / 2 + .05), 0, H * .5), (s * (L / 2 - .02), 0, H + .12)], [.022, .019, .015], b, 8)
    y = lambda x: H - .30 * L / 4 * (1 - (2 * x / L) ** 2)  # noqa: E731
    X = np.linspace(-L / 2, L / 2, 22)
    k.tube(np.column_stack([X, 0 * X, y(X)]), .003, Mat("canvas", "#d8d0bc", .9, wear=0), 4, simplify=False)
    n = int(L / (.25 if k.n not in (1, 3) else .29))
    for i in range(n):
        x = -L / 2 + (i + .5) * L / n
        c = lin(FLAGS5[i % 5]) if k.n not in (1, 3) else lin([["#d8407a", "#e8b52a", "#2f8a9a", "#e4e2da"], ["#2a4a7a", "#e4e2da", "#a8322c", "#e4e2da"]][k.n // 3][i % 4])
        c = c * fade + (1 - fade) * .42
        w, h, a, sd = .20, .22 if k.n != 4 else .27, k.u(-22, 40), i
        if k.n in (1, 3):
            f = lambda u, v: ((u - .5) * .22 * (1 - v), .02 * np.sin(v * 3 + sd) * v, -.25 * v)  # noqa: E731
        else:
            f = lambda u, v: ((u - .5) * w, .022 * np.sin(u * 6 + sd * 1.7) * v + .01 * v * np.sin(sd), -h * v + .01 * np.sin(u * 5 + sd) * v)  # noqa: E731
        with k.at(x, 0, float(y(x)), rx=a):
            k.grid(f, 4, 4, Mat("canvas", c, .9, wear=.1, dirt=.3, scale=.4), thick=.0012, sharp=80)
            if k.n in (0, 2, 4) and not k.lod:                                             # block print: a square and lines
                k.grid(lambda u, v: tuple(q + o for q, o in zip(f(.32 + .36 * u, .30 + .34 * v), (0, -.0018, 0))), 2, 2, Mat("canvas", c * .55, .95, wear=.3, cut=True))


@kind("tube_man", 4, {}, "market", scale=(1, 1), budget=4500, coarse=700)
def tube_man(k):
    """a dancer of cloth blown up by a fan, caught in the middle of a wave"""
    c, d = k.each([("#d8322c", "#e8b52a"), ("#2a78b8", "#e8e4d8"), ("#e8762c", "#26282b"), ("#4fa84a", "#e8c43a")])
    m = Mat("canvas", c, .6, wear=0, dirt=.3, fade=.2)
    k.lathe([(.20, 0), (.27, .0), (.28, .04), (.28, .34), (.26, .38), (.21, .38)], Mat("paint", "#2a2c2e", .4, wear=.5, dirt=.5), 26), k.lathe([(0, .30), (.21, .30)], Mat("steel", "#6a6c6e", .5), 18)
    B = spline(np.array(k.each([[(0, 0, .36), (.05, .05, 1.2), (.35, .1, 2.0), (.30, .0, 2.8), (-.15, -.05, 3.4), (-.60, -.1, 3.55)], [(0, 0, .36), (-.08, 0, 1.3), (-.02, .1, 2.2), (.25, .1, 3.1), (.18, .0, 3.9), (.05, 0, 4.4)],
                                [(0, 0, .36), (.10, 0, 1.1), (-.20, .05, 1.9), (.10, .1, 2.6), (.50, .1, 3.0), (.95, .05, 2.8)], [(0, 0, .36), (.0, .1, 1.3), (.25, .1, 2.1), (.10, 0, 3.0), (-.30, 0, 3.6), (-.45, 0, 4.1)]])), 6 if k.lod else 13)
    L = np.linspace(0, 1, len(B))
    bent = np.r_[0, np.linalg.norm(np.diff(B, 2, axis=0), axis=1), 0]
    bent = np.convolve(bent / (bent.max() + 1e-9), np.ones(5) / 5, "same")                   # it creases where it bends
    r = np.interp(L, [0, .05, .55, .62, .70, .95, 1], [.20, .25, .26, .24, .20, .21, .19]) * (1 + .018 * np.sin(L * 23) - (.03 + .10 * bent) * (np.arange(len(B)) % 2))
    k.tube(B, r, m, 18 if not k.lod else 10, up=(0, 1, 0), simplify=False, sharp=50)
    i = int(len(B) * .62)
    for s in (-1, 1):
        a = B[i]
        k.tube(spline([a, a + [s * .45, 0, .35 * k.u(-.5, 1.4)], a + [s * .85, .05, .7 * k.u(-.6, 1.2)], a + [s * 1.05, 0, .9 * k.u(-.5, 1.3)]], 4), np.linspace(.13, .09, 13), m, 11, simplify=False)
    e, h = B[-1], B[-3]
    t = (e - h) / np.linalg.norm(e - h)
    for j in range(9):                                                                     # hair
        a = j * TAU / 9
        o = np.array([math.cos(a), math.sin(a), 0]) * .17
        o = o - t * (o @ t)
        k.tube([e + o, e + o * 1.5 + t * .22, e + o * 2.1 + t * .34 + [0, 0, .05 * math.sin(j * 3)]], [.03, .026, .008], Mat("canvas", d, .7, wear=0), 5)
    f = B[-5]
    for s in (-1, 1):
        ball(k, f + [s * .075, -.185, .05], .055, Mat("canvas", "#f3f0e6", .6, wear=0), (1, .4, 1), 12, 8), ball(k, f + [s * .075, -.208, .05], .026, Mat("canvas", "#141416", .6, wear=0), (1, .4, 1), 10, 7)
    k.tube([f + [-.10, -.195, -.07], f + [0, -.215, -.12], f + [.10, -.195, -.07]], .014, Mat("canvas", "#141416", .6), 6)


# ------------------------------------------------------------------ helping people about
@kind("wheelchair", 4, {"stoop": .25, "sidewalk_home": .25, "bus_stop": .3, "sidewalk_shop": .15}, "entrance", scale=(1, 1), budget=6000)
def wheelchair(k):
    """a folding wheelchair, front to -y"""
    f, c = Mat("paint", k.each(["#26282b", "#7a1f24", "#2a4a7a", "#8f9294"]), .3, .4, wear=.5, dirt=.3), Mat("canvas", k.each(["#1c1c1e", "#26282b", "#1c1c1e", "#2a3a4a"]), .7, wear=.4, dirt=.3)
    for s in (-1, 1):
        x = s * .23
        wheel(k, (s * .285, .14, .305), .305, RUB, RIM, CHROME, 20, "x", .014), k.tube([(s * .315, .14 + .25 * math.cos(a), .305 + .25 * math.sin(a)) for a in np.linspace(0, TAU, 26, endpoint=False)], .0085, CHROME, 6, closed=True, simplify=False)
        wheel(k, (x, -.32, .095), .095, RUB, BLACK, CHROME, 6, "x", .013), k.tube([(x, -.30, .10), (x, -.28, .30)], .012, f, 7)
        k.tube(fillet([(x, -.26, .30), (x, .20, .30), (x, .20, .93), (x, .33, .95)], .03), .012, f, 8), k.tube(fillet([(x, -.42, .16), (x, -.30, .50), (x, .20, .50)], .04), .012, f, 8), k.tube([(x, .27, .94), (x, .36, .955)], .017, RUB, 8)
        k.tube(fillet([(x, -.12, .50), (x, -.12, .72), (x, .20, .72)], .04), .010, f, 7), k.box((x, .0, .735), (.045, .28, .028), BLACK, .010)
        k.box((s * .12, -.45, .13), (.17, .14, .012), BLACK, .004)
    k.pillow((0, -.03, .515), (.44, .42, .05), c, .02, (6, 6, 2), puff=.008), k.grid(lambda u, v: ((u - .5) * .45, .205 + .035 * np.sin(u * math.pi), .55 + .36 * v), 8, 6, c, thick=.008)
    k.tube([(-.23, .0, .30), (.23, .05, .48)], .010, f, 7), k.tube([(.23, .0, .30), (-.23, .05, .48)], .010, f, 7)
    if k.n in (1, 3):
        k.pillow((0, .345, .70), (.34, .12, .32), Mat("canvas", "#5a4a7a" if k.n == 1 else "#7a6a44", .8, wear=.3), .04, (6, 3, 6), puff=.02)


@kind("mobility_scooter", 4, {"sidewalk_shop": .3, "stoop": .2, "sidewalk_home": .2, "grocery": .6}, "entrance", scale=(1, 1), budget=6000)
def mobility_scooter(k):
    """an electric scooter with a seat and a basket, front to -y"""
    p = Mat("paint", k.each(["#8a1f24", "#2a4a8a", "#26282b", "#3f7a7a"]), .22, .2, wear=.4, dirt=.3)
    four = k.n != 2
    for x, y, r in ((-.24, .36, .125), (.24, .36, .125), *(((-.22, -.46, .11), (.22, -.46, .11)) if four else ((0, -.50, .115),))):
        with k.at(x, y, r, ry=90):
            k.lathe([(0, -.042), (r * .55, -.042), (r * .92, -.040), (r, -.025), (r, .025), (r * .92, .040), (r * .55, .042), (0, .042)], RUB, 22), k.lathe([(0, -.046), (r * .5, -.046), (r * .55, -.04), (r * .55, .04), (r * .5, .046), (0, .046)], Mat("plastic", "#a8aaac", .4, wear=.3), 16)
    k.box((0, -.06, .155), (.44, .62, .06), BLACK, .02), k.pillow((0, .34, .28), (.46, .46, .22), p, .06, (7, 7, 4), puff=.02), k.pillow((0, -.46, .26), (.46 if four else .24, .24, .16), p, .055, (7, 4, 4), puff=.015)
    k.tube([(0, -.42, .30), (0, -.30, .86)], .034, BLACK, 10), k.box((0, -.29, .90), (.17, .10, .13), p, .03), k.tube(fillet([(-.27, -.20, .96), (-.22, -.29, .93), (.22, -.29, .93), (.27, -.20, .96)], .05), .013, BLACK, 8)
    k.tube([(0, .28, .38), (0, .28, .52)], .035, CHROME, 12)
    s = Mat("leather", "#26282b" if k.n != 1 else "#6a6c70", .5, wear=.4, dirt=.3)
    k.pillow((0, .26, .57), (.46, .44, .11), s, .035, (7, 6, 3), puff=.015)
    with k.at(0, .47, .82, rx=-10):
        k.pillow((0, 0, 0), (.44, .10, .50), s, .035, (7, 2, 7), puff=.018)
    for q in (-1, 1):
        k.box((q * .27, .26, .74), (.05, .30, .035), BLACK, .012), k.tube([(q * .25, .44, .60), (q * .27, .42, .73)], .012, BLACK, 7)
    net, w = Mat(label="wiremesh", rough=.35, metal=.85, wear=0, dirt=.35), (.17, -.62, -.36, .56, .80)
    q = lambda x, y, z: np.array([x, y, z])  # noqa: E731
    a, y0, y1, z0, z1 = w
    for c in ((q(-a, y0, z0), q(a, y0, z0), q(a * 1.1, y0 - .02, z1), q(-a * 1.1, y0 - .02, z1)), (q(-a, y0, z0), q(-a, y1, z0), q(-a * 1.1, y1, z1), q(-a * 1.1, y0 - .02, z1)), (q(a, y0, z0), q(a, y1, z0), q(a * 1.1, y1, z1), q(a * 1.1, y0 - .02, z1)), (q(-a, y0, z0), q(a, y0, z0), q(a, y1, z0), q(-a, y1, z0))):
        netting(k, list(c), "wiremesh", net)
    k.tube([q(-a * 1.1, y0 - .02, z1), q(a * 1.1, y0 - .02, z1), q(a * 1.1, y1, z1), q(-a * 1.1, y1, z1)], .005, CHROME, 5, closed=True)
    k.box((0, -.585, .30), (.10, .02, .05), Mat("ceramic", "#f0e8d0", .1, wear=0), .01)
    if k.n in (1, 3):                                                                      # a flag on a rod so that drivers see it
        k.tube([(-.20, .56, .35), (-.22, .60, 1.65)], .004, Mat("plastic", "#e8e4d8", .5), 5), k.grid(lambda u, v: (-.22 + .02 * np.sin(u * 7), .60 + .24 * u, 1.62 - .16 * v * (1 - u) - .08 * u), 6, 3, Mat("canvas", "#e8622c", .7), thick=.002)


# ------------------------------------------------------------------ gardens of their own kind
@kind("odd_planter", 10, {"sidewalk_home": 2, "front_yard": .8, "stoop": 1, "yard": 1.5}, "plants", scale=(.96, 1.04), budget=7500)
def odd_planter(k):
    """flowers in what was at hand: a bathtub, a toilet, boots, a wheelbarrow, a tyre, a sink, a teapot, a drawer, a boat's bow, a tuba"""
    n = k.n
    en = Mat("ceramic", "#e4e2da", .15, wear=.3, dirt=.5)
    if n == 0:                                                                             # bathtub with feet
        T = np.linspace(0, TAU, 32, endpoint=False)
        ov = lambda a, b, z: np.column_stack([np.sign(np.cos(T)) * np.abs(np.cos(T)) ** .8 * a, np.sign(np.sin(T)) * np.abs(np.sin(T)) ** .8 * b, np.full(32, z)])  # noqa: E731
        k.loft([ov(.44, .20, .12), ov(.56, .27, .20), ov(.66, .33, .52), ov(.70, .37, .56), ov(.70, .37, .585), ov(.64, .32, .575), ov(.60, .29, .44)], Mat("ceramic", "#dfe0da", .2, wear=.3, dirt=.5), (True, False), sharp=50)
        for x in (-1, 1):
            for y in (-1, 1):
                k.tube(spline([(x * .40, y * .17, .20), (x * .47, y * .22, .10), (x * .46, y * .22, .03), (x * .50, y * .25, .02)], 3), .024, Mat("steel", "#8a7a4a", .4, wear=.5), 8)
        _planting(k, 1.16, .56, .50, 0)
        k.box((0, 0, .48), (1.12, .54, .04), Mat("soil", "#3a2e24", .95), .01)
    elif n == 1:                                                                           # toilet
        k.loft([np.column_stack([circle(1, 24)[:, 0] * a, circle(1, 24)[:, 1] * b + y, np.full(24, z)]) for a, b, y, z in ((.13, .20, .06, 0), (.12, .19, .06, .06), (.10, .15, .08, .18), (.16, .22, -.02, .33), (.185, .245, -.04, .39), (.185, .245, -.04, .41), (.145, .20, -.05, .405), (.13, .18, -.05, .34))], en, (True, False), sharp=50)
        k.box((0, .28, .58), (.40, .18, .36), en, .02), k.box((0, .28, .775), (.42, .20, .03), en, .008)
        k.lathe([(0, .37), (.14, .37)], Mat("soil", "#3a2e24", .95), 16, c=(0, -.05, 0))
        for i in range(26 if not k.lod else 9):
            a = i * 2.4
            blade(k, (.06 * math.cos(a), -.05 + .06 * math.sin(a), .37), math.degrees(a), 12 + 40 * (i / 26), k.u(.22, .40), .018 * (1 if not k.lod else 1.8), Mat("blade", "#5f8a42", .5, wear=0, dirt=.1, var=.1), 0, .6, .3, 5)
        for i in range(7):
            a = i * 2.4
            t = np.array([.13 * math.cos(a), -.05 + .13 * math.sin(a), .37 + k.u(.26, .42)])
            k.tube([(.05 * math.cos(a), -.05 + .05 * math.sin(a), .37), t], .003, Mat("straw", "#7f9a55", .7, wear=0), 4), flower_ball(k, t, .036, k.pick("#e8b52a #d8407a #e8e4d8"), 14, 0)
    elif n == 2:                                                                           # boots in a row
        for i, c in enumerate(("#d8a52a", "#a8322c", "#2f5f9a", "#3f7a4a")):
            with k.at((i - 1.5) * .17, 0, 0, rz=k.u(-10, 10), s_=(.82 if i % 2 else 1.0,) * 3):
                _boot(k, Mat("rubber", c, .3, wear=.3, dirt=.4), Mat("rubber", "#d8d4c8", .6, wear=.3, dirt=.5), .22, .26, i)
                p = np.array([0, .022, .30])
                k.lathe([(0, .30), (.038, .30)], Mat("soil", "#3a2e24", .95), 12, c=(0, .022, 0))
                for j in range(12 if not k.lod else 5):
                    a = j * 2.4
                    blade(k, p + [.02 * math.cos(a), .02 * math.sin(a), 0], math.degrees(a), 15 + 3 * j, k.u(.09, .16), .022, Mat("blade", "#6a8f4a", .5, wear=0, dirt=.1), 0, .4, .3, 4)
                for j in range(3):
                    t = p + [k.u(-.05, .05), k.u(-.05, .05), k.u(.12, .19)]
                    k.tube([p, t], .0025, Mat("straw", "#7f9a55", .7, wear=0), 4), flower_ball(k, t, .028, k.pick("#d8407a #e8b52a #e8e4d8 #7a4fc0"), 12, 0)
    elif n == 3:                                                                           # wheelbarrow, rusty
        m = Mat("rust", "#8a5438", .85, .4, wear=.4, dirt=.4)
        k.loft([np.column_stack([rrect(a, b, .06, 3), np.full(16, z)]) + [x, 0, 0] for a, b, x, z in ((.52, .36, .0, .30), (.80, .56, .04, .52), (.82, .58, .04, .525), (.78, .54, .04, .52), (.62, .44, .02, .40))], m, (True, False), sharp=40)
        k.box((.03, 0, .455), (.70, .48, .04), Mat("soil", "#3a2e24", .95), .02)
        for s in (-1, 1):
            k.tube([(-.62, s * .05, .20), (-.20, s * .16, .30), (.40, s * .25, .40), (.85, s * .28, .52)], .016, OAK, 8), k.tube([(.32, s * .20, .38), (.36, s * .22, .0)], .014, m, 7)
        wheel(k, (-.60, 0, .19), .19, RUB, m, m, 8, "y", .030)
        with k.at(.03, 0, 0):
            _planting(k, .70, .46, .47, 2)
    elif n == 4:                                                                           # a painted tyre
        k.lathe([(.20, .05), (.20, .02), (.24, .0), (.31, .0), (.335, .03), (.34, .10), (.335, .17), (.31, .20), (.24, .20), (.20, .18), (.20, .15)], Mat("rubber", "#e0b43a", .6, wear=.6, dirt=.4), 40)
        for i in range(12):
            with k.at(rz=30 * i):
                k.box((.338, 0, .10), (.006, .05, .15), Mat("rubber", "#c8322c", .6, wear=.6, dirt=.4), .001)
        k.lathe([(0, .16), (.21, .155)], Mat("soil", "#3a2e24", .95), 24)
        for i in range(7 if not k.lod else 4):
            a = i * 2.4
            q = .13 * math.sqrt(i / 7)
            rosette(k, (q * math.cos(a), q * math.sin(a), .17), k.u(.06, .10), k.pick("#8fa88f #7f9f5a #4a3038 #a8b58a"), 16, .42, k.pick("#b8737a #c96a4a #c08a98"))
    elif n == 5:                                                                           # a sink on its pedestal
        k.loft([np.column_stack([rrect(a, b, .05, 3), np.full(16, z)]) for a, b, z in ((.22, .18, 0), (.15, .13, .10), (.14, .12, .55), (.22, .18, .62), (.54, .42, .74), (.58, .46, .78), (.58, .46, .83), (.48, .34, .83), (.42, .30, .74))], en, (True, False), sharp=40)
        k.box((0, 0, .765), (.44, .31, .04), Mat("soil", "#3a2e24", .95), .02), k.tube(fillet([(0, .19, .83), (0, .19, .95), (0, .08, .95), (0, .08, .91)], .03), .013, CHROME, 9)
        with k.at(0, -.01, 0):
            _planting(k, .44, .30, .78, 1)
    elif n == 6:                                                                           # a big teapot and cups
        m = Mat("ceramic", "#3f7a9a", .12, wear=.2, dirt=.3)
        k.lathe([(0, .0), (.10, 0), (.12, .02), (.19, .12), (.20, .20), (.16, .29), (.11, .33), (.105, .345), (.095, .345), (.10, .32)], m, 32), k.tube(spline([(-.17, 0, .14), (-.28, 0, .17), (-.31, 0, .27), (-.37, 0, .32)], 4), np.linspace(.045, .018, 13), m, 11)
        k.tube(spline([(.14, 0, .28), (.27, 0, .30), (.30, 0, .18), (.18, 0, .11)], 4), .016, m, 9), k.lathe([(0, .33), (.10, .33)], Mat("soil", "#3a2e24", .95), 16)
        bush(k, (0, 0, .40), .13, ["twig_box_0", "twig_box_1"], 160, .08, (1, 1, .8), "#b4c69c", -.2)
        for i, x in enumerate((-.42, .40, .56)):
            c = Mat("ceramic", ["#e8b52a", "#d8697f", "#e4e2da"][i], .15, wear=.2, dirt=.3)
            k.lathe([(0, .0), (.075, .004), (.08, .012), (.03, .014), (.03, .03), (.05, .05), (.058, .10), (.053, .10), (.045, .06)], c, 22, c=(x, -.10 + .08 * i, 0)), rosette(k, (x, -.10 + .08 * i, .085), .05, "#8fa88f", 14, .42, "#b8737a")
    elif n == 7:                                                                           # drawers of a chest, stepped
        w = Mat("wood_paint", "#5a8a8a", .7, wear=.9, dirt=.4)
        for i, (y, z) in enumerate(((-.18, .0), (.0, .20), (.18, .40))):
            for a, b in (((0, y - .15, z + .10), (.72, .018, .18)), ((0, y + .15, z + .10), (.72, .016, .16)), ((-.35, y, z + .10), (.016, .30, .16)), ((.35, y, z + .10), (.016, .30, .16)), ((0, y, z + .012), (.70, .30, .010))):
                k.box(a, b, w, .003, (3, 1, 1))
            for s in (-1, 1):
                ball(k, (s * .20, y - .172, z + .10), .018, Mat("steel", "#b8924a", .35, wear=.4), nu=10, nv=7)
            k.box((0, y, z + .13), (.68, .28, .03), Mat("soil", "#3a2e24", .95), .005)
            with k.at(0, y, 0):
                _planting(k, .64, .24, z + .15, i)
        k.box((0, .10, .20), (.70, .46, .012), w, .002), k.box((0, .28, .20), (.70, .02, .40), w, .003)
    elif n == 8:                                                                           # the bow of a boat, on end
        m, L = Mat("wood_paint", "#2f5f7a", .6, wear=.9, dirt=.5), 1.25
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: (s * .34 * np.sin(np.clip((1 - v), 0, 1) ** .6 * math.pi / 2) * (1 - .35 * u), .22 - .40 * u + .05 * np.sin(v * 3), .02 + L * v), 6, 14, m, thick=.018, sharp=50)
        k.grid(lambda u, v: ((u - .5) * .62 * np.sin(np.clip(1 - v, 0, 1) ** .6 * math.pi / 2), .22 + 0 * u, .02 + L * v), 6, 10, m.but(tint="#d8d2c4"), thick=.012)
        for z, w in ((.35, .52), (.70, .42)):
            k.box((0, .10, z), (w, .24, .022), OAK, .003)
            for i in range(3):
                x = (i - 1) * w * .31
                k.lathe([(0, z + .011), (.045, z + .011), (.055, z + .10), (.058, z + .10), (.058, z + .115), (.050, z + .115), (.048, z + .09)], Mat("terracotta", "#b5623c", .85, wear=.3), 16, c=(x, .06, 0)), rosette(k, (x, .06, z + .10), .06, k.pick("#8fa88f #7f9f5a #a8b58a"), 14, .42, "#c96a4a")
        k.box((0, .0, .06), (.60, .40, .10), Mat("soil", "#3a2e24", .95), .02)
        with k.at(0, -.02, 0):
            _planting(k, .52, .30, .11, 2)
    else:                                                                                  # a watering can on a chair without a seat
        for x in (-.19, .19):
            for y in (-.18, .18):
                k.tube([(x, y, .45 if y < 0 else .92), (x * 1.08, y * 1.1, 0)], .015, Mat("wood_paint", "#d8a52a", .7, wear=.9), 8)
        for z, d in ((.42, .0), (.20, 0)):
            for s in (-1, 1):
                k.box((0, s * .18, z), (.38, .022, .035), Mat("wood_paint", "#d8a52a", .7, wear=.9), .004), k.box((s * .19, 0, z), (.022, .36, .035), Mat("wood_paint", "#d8a52a", .7, wear=.9), .004)
        for z in (.68, .80, .90):
            k.box((0, .18, z), (.38, .016, .045), Mat("wood_paint", "#d8a52a", .7, wear=.9), .005)
        k.lathe([(0, .16), (.13, .17), (.165, .36), (.18, .46), (.19, .46), (.175, .36), (.135, .155), (0, .15)], Mat("galv", "#a5a8a8", .45, wear=.3, dirt=.4), 28), k.lathe([(0, .43), (.175, .43)], Mat("soil", "#3a2e24", .95), 20)
        _planting(k, .30, .30, .44, 0)
        for i in range(9 if not k.lod else 4):                                             # something that hangs down
            a = i * TAU / 9
            P = spline([(.14 * math.cos(a), .14 * math.sin(a), .46), (.21 * math.cos(a), .21 * math.sin(a), .44), (.24 * math.cos(a), .24 * math.sin(a), k.u(.12, .3))], 3)
            k.tube(P, .002, Mat("straw", "#6a8a4a", .7, wear=0), 4)
            for p in P[2:]:
                blade(k, p, math.degrees(a) + k.u(-60, 60), 70, .05, .035, Mat("leaf", "#6a9a4a", .5, wear=0, dirt=.1, cut=True), 0, .2, .2, 2)


@kind("yard_art", 12, {"front_yard": .8, "yard": 1.6, "sidewalk_home": .3}, "garden", scale=(.92, 1.08), budget=5000)
def yard_art(k):
    """what people put between their plants: a ball of glass, a tree of bottles, spinners, a heron of sheet iron, sunflowers of hub caps, mushrooms with mosaic, a dinosaur ..."""
    n = k.n
    if n == 0:                                                                             # gazing ball on a column
        k.lathe([(0, 0), (.15, 0), (.15, .03), (.10, .05), (.075, .09), (.06, .16), (.058, .52), (.075, .60), (.11, .64), (.12, .68), (.08, .69), (.07, .67)], Mat("terracotta", "#a8a294", .9, wear=.3, dirt=.5), 28), ball(k, (0, 0, .80), .145, Mat("steel", "#5a7ab8", .06, wear=0, dirt=.1), nu=28, nv=18)
    elif n == 1:                                                                           # bottle tree
        k.tube([(0, 0, 0), (.01, 0, .8), (0, .01, 1.7)], [.022, .018, .012], Mat("rust", "#6a4a38", .85, .4), 8)
        for i in range(16):
            a, z = i * 2.4, .45 + 1.2 * i / 16
            e = np.array([math.cos(a) * .85, math.sin(a) * .85, .62])
            p = np.array([0, 0, z])
            L = .30 - .012 * i
            k.tube([p, p + e * L], .007, Mat("rust", "#6a4a38", .85, .4), 5)
            t = e / np.linalg.norm(e)
            q = p + e * L * .55
            k.tube([q, q + t * .06, q + t * .10, q + t * .13, q + t * .30, q + t * .305], [.015, .015, .022, .036, .037, .010], Mat("ceramic", ["#1f3f9a", "#2a5ab0", "#2f7a4a", "#8a5a2a", "#1f3f9a", "#c8d4d8"][i % 6], .06, wear=0, dirt=.1), 11, simplify=False)
    elif n in (2, 3):                                                                      # wind spinners: two wheels of blades
        c = [("#c8622c", "#2f8a8a"), ("#b8924a", "#6a4a8a")][n - 2]
        k.tube([(0, 0, 0), (0, 0, 1.75 - .2 * (n - 2))], .012, IRON, 8)
        z = 1.75 - .2 * (n - 2)
        for w, (r, m, y) in enumerate(((.30, 12, -.03), (.20, 9, -.06))):
            for i in range(m):
                a = i * TAU / m * (1 if w else -1)
                with k.at(0, y, z, ry=math.degrees(a)):
                    k.grid(lambda u, v: ((u - .5) * .085 * np.sin(v * math.pi * .8 + .3), -.03 * (u - .5) * (1 if w else -1) * 2 - .02 * np.sin(v * 3), .05 + (r - .05) * v), 3, 5, Mat("steel", c[w], .3, wear=.3, dirt=.2), thick=.0018)
            k.tube([(r * .98 * math.cos(b), y, z + r * .98 * math.sin(b)) for b in np.linspace(0, TAU, 30, endpoint=False)], .004, Mat("steel", c[w], .3), 5, closed=True, simplify=False, detail=True)
        ball(k, (0, -.08, z), .035, Mat("steel", "#c8a04a", .2, wear=.1))
    elif n == 4:                                                                           # heron cut from sheet and rod
        m = Mat("rust", "#8a5438", .85, .4, wear=.4)
        for s in (-1, 1):
            k.tube([(s * .03, 0, .72), (s * .035 + .02, -.02, .36), (s * .03, .0, 0)], .008, m, 6)
            for a in (-35, 0, 35):
                k.tube([(s * .03, 0, .01), (s * .03 - .10 * math.cos(math.radians(a)), .10 * math.sin(math.radians(a)), .006)], .005, m, 5)
        k.loft([np.column_stack([np.full(12, x), .07 * w * np.cos(t), z + .10 * w * np.sin(t)]) for t in [np.linspace(0, TAU, 12, endpoint=False)] for x, w, z in ((-.20, .3, .86), (-.10, .9, .82), (.05, 1.0, .78), (.20, .7, .73), (.36, .15, .66))], m, sharp=30)
        for i in range(6):
            s, j = 1 if i % 2 else -1, i // 2                                              # three feathers a side, long and pointed, one over the other
            k.grid(lambda u, v, s=s, j=j: (-.06 + .07 * j + (.34 - .05 * j) * v, s * (.070 + .008 * j + .012 * np.sin(v * 3)), .84 - .018 * j - .13 * v + (.085 - .012 * j) * (u - .5) * np.clip(1.15 - v ** 3, .12, 1)), 2, 6, m.but(tint=["#7a4c34", "#6a4a38", "#8a5a3c"][j]), thick=.002)
        k.tube(spline([(-.18, 0, .87), (-.30, 0, 1.00), (-.20, 0, 1.14), (-.26, 0, 1.30), (-.34, 0, 1.33)], 5), np.linspace(.034, .024, 21), m, 9), k.tube([(-.33, 0, 1.335), (-.42, 0, 1.325), (-.58, 0, 1.28)], [.030, .016, .003], m, 8), k.tube([(-.345, 0, 1.345), (-.27, 0, 1.352), (-.17, 0, 1.335), (-.10, 0, 1.30)], [.014, .010, .006, .002], m, 6)
    elif n == 5:                                                                           # sunflowers with hub caps for faces
        for i, (x, y, z, r) in enumerate(((0, 0, 1.55, .20), (-.38, .08, 1.15, .16), (.34, .05, .95, .15))):
            k.tube([(x * .5, y, 0), (x * .8, y, z * .5), (x, y, z)], .012, Mat("paint", "#3f7a4a", .5, wear=.5), 7)
            with k.at(x, y - .02, z, rx=90 - 12):
                for j in range(16):
                    with k.at(rz=22.5 * j):
                        k.prism([(r * .8, -.035), (r * 1.25, -.045), (r * 1.6, 0), (r * 1.25, .045), (r * .8, .035)], .002 * (j % 2), .002 * (j % 2) + .0018, Mat("paint", "#e0a92c" if j % 2 else "#e8c04a", .4, wear=.5, dirt=.3), 0)
                k.lathe([(0, .030), (r * .3, .028), (r * .45, .016), (r * .8, .020), (r * .92, .010), (r * .92, .0)], Mat("steel", "#a8aaac", .3, wear=.5, dirt=.4), 28)
            for j in range(3):
                t = .25 + .2 * j
                blade(k, (x * .5 + x * .4 * t, y, z * t), 90 + 180 * (j % 2) + k.u(-20, 20), 65, .22, .10, Mat("paint", "#3f7a4a", .5, wear=.5), 0, .3, .3, 4)
    elif n == 6:                                                                           # mushrooms of concrete with bits of tile
        for i, (x, y, h, r) in enumerate(((0, 0, .46, .24), (.30, -.10, .28, .16), (-.24, -.16, .20, .12))):
            k.lathe([(0, 0), (r * .42, 0), (r * .34, h * .3), (r * .30, h * .8)], Mat("terracotta", "#cfc8b8", .9, wear=.2, dirt=.5), 18, c=(x, y, 0)), k.lathe([(r * .25, h * .80), (r * .96, h * .78), (r, h * .84), (r * .93, h * 1.02), (r * .6, h * 1.22), (0, h * 1.32)], Mat("terracotta", "#a8322c", .7, wear=.2, dirt=.4), 28, c=(x, y, 0))
            g = np.random.default_rng((k.seed, i))
            for j in range(int(75 * r / .24) if not k.lod else 0):
                a, t = g.uniform(0, TAU), g.uniform(.05, .97) ** .6
                q, z = r * np.interp(t, [0, .6, .93, 1], [0, .6, .93, 1.0]), h * np.interp(t, [0, .6, .93, 1], [1.33, 1.23, 1.03, .85])
                with k.at(x + q * math.cos(a), y + q * math.sin(a), z, rz=math.degrees(a)), k.at(ry=np.interp(t, [0, .6, .93, 1], [0, 30, 60, 85]), rz=g.uniform(0, 90)):
                    k.box((0, 0, .001), (.028, .022, .005), Mat("ceramic", ["#e4e2da", "#2f6fa8", "#e0b43a", "#c8322c", "#3f9a8a"][int(g.integers(5))], .1, wear=0, dirt=.15), 0)
    elif n == 7:                                                                           # a dinosaur of sheet iron and springs
        m = Mat("paint", "#5a8a4a", .5, wear=.8, dirt=.4)
        k.tube(spline([(.75, 0, .10), (.50, 0, .22), (.20, 0, .42), (-.05, 0, .50), (-.25, 0, .62), (-.36, 0, .84), (-.38, 0, 1.0), (-.50, 0, 1.06)], 5), np.interp(np.linspace(0, 1, 36), [0, .2, .42, .58, .75, .9, .96, 1], [.01, .05, .15, .16, .08, .055, .07, .04]), m, 13, simplify=False)
        for x in (-.12, .22):
            for s in (-1, 1):
                k.tube([(x, s * .10, .40), (x + .02, s * .13, .18), (x, s * .13, 0)], [.06, .042, .05], m, 9)
        for i in range(11):
            t = i / 10
            x, z = np.interp(t, [0, .5, 1], [-.33, .10, .60]), np.interp(t, [0, .3, .5, 1], [.92, .70, .62, .24])
            with k.at(x, 0, z, rx=90):
                k.prism([(-.045, 0), (.045, 0), (.012, .10 * math.sin(.4 + t * 2.4))], -.004, .004, Mat("paint", "#d8762c", .5, wear=.7), 0)
        for s in (-1, 1):
            ball(k, (-.43, s * .05, 1.08), .014, BLACK, nu=8, nv=6)
    elif n == 8:                                                                           # stack of painted stones
        z = 0
        for i, (r, c) in enumerate(((.17, "#7a7a78"), (.14, "#a39a8a"), (.12, "#5f646a"), (.09, "#c4b8a4"), (.06, "#8a7a6a"))):
            h, sd = r * .62, i * 7 + k.seed % 50
            k.grid(lambda u, v: (r * np.sin(v * math.pi) ** .7 * np.cos(u * TAU) * (1 + .12 * vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), v]), .8, sd)), r * .85 * np.sin(v * math.pi) ** .7 * np.sin(u * TAU) + .02 * math.sin(i * 3), z + h / 2 + h / 2 * np.cos(v * math.pi)), 20, 11, Mat("terracotta", c, .8, wear=.2, dirt=.3, scale=.6), closed_u=True, solid=True, sharp=80)
            z += h * .96
    elif n == 9:                                                                           # butterflies on rods
        for i, (x, y, z, c) in enumerate(((0, 0, .85, "#e8762c"), (.22, .10, .60, "#2f7ab0"), (-.20, .06, .70, "#c84a8a"), (.10, -.12, .42, "#e8c43a"))):
            k.tube([(x, y, 0), (x, y, z)], .003, IRON, 5)
            with k.at(x, y - .004, z, rz=k.u(-50, 50), rx=k.u(20, 60)):
                for s in (-1, 1):
                    with k.at(ry=-s * 24):
                        k.prism([(s * a, b) for a, b in ((.004, .0), (.03, .055), (.085, .075), (.10, .045), (.07, .01), (.075, -.02), (.055, -.055), (.02, -.04))], 0, .0014, Mat("paint", c, .35, wear=.3), 0), k.prism([(s * a, b) for a, b in ((.03, .02), (.06, .05), (.075, .045), (.05, .015))], .0014, .002, BLACK, 0, detail=True)
                k.tube([(0, -.04, .003), (0, .045, .003)], .005, BLACK, 6)
    elif n == 10:                                                                          # totem of old pots and cups
        z = 0
        for i, (r, h, c) in enumerate(((.13, .16, "#b5623c"), (.10, .10, "#2f6fa8"), (.14, .03, "#e4e2da"), (.08, .12, "#e0b43a"), (.12, .025, "#c8697f"), (.09, .14, "#3f8a7a"), (.06, .08, "#c8322c"), (.03, .10, "#e4e2da"))):
            k.lathe([(0, z), (r * .7, z), (r, z + h * .45), (r * .92, z + h * .8), (r * .6, z + h), (0, z + h)], Mat("ceramic", c, .2, wear=.2, dirt=.3), 24)
            z += h * .98
    else:                                                                                  # a flock of chickens cut from old doors
        for i, (x, y, s, c) in enumerate(((0, 0, 1, "#a8322c"), (.45, .12, .8, "#e4e0d2"), (-.38, .16, .62, "#d8a53a"))):
            with k.at(x, y, 0, rz=k.u(-25, 25), s_=(s, s, s)), k.at(rx=90):
                P = spline([(-.16, .30), (-.20, .42), (-.17, .54), (-.12, .58), (-.06, .54), (.0, .42), (.10, .38), (.16, .46), (.24, .56), (.26, .46), (.22, .30), (.12, .20), (-.04, .18)], 3, True)[:, :2]
                k.prism(P, -.009, .009, Mat("wood_paint", c, .7, wear=1, dirt=.4), .002), k.prism([(-.20, .50), (-.27, .47), (-.20, .455)], -.005, .005, Mat("paint", "#e0a92c", .5, wear=.5), 0)
                k.prism([(-.165, .56), (-.17, .63), (-.14, .60), (-.125, .645), (-.10, .60), (-.08, .625), (-.08, .55)], -.006, .006, Mat("paint", "#c8262a", .5, wear=.5), 0), k.prism(circle(.012, 10, cx=-.155, cy=.525)[:, :2], -.0105, .0105, BLACK, 0)
                for q in (-.02, .06):
                    k.tube([(q, .19, 0), (q - .01, 0, 0)], .005, IRON, 5)


@kind("tree_swing", 5, {}, "play", scale=(1, 1), budget=2600, coarse=420)
def tree_swing(k):
    """a swing hung from a branch of a street tree; the ropes end in the leaves at 3.3 m: a board, a disc, a tyre, a bucket seat, a hanging chair"""
    k.ground = False
    rope, H = Mat("canvas", k.each(["#c8b48a", "#3f6fa0", "#c8b48a", "#d8d4c8", "#b8a47a"]), .95, wear=0, dirt=.4, scale=.4), 3.3
    if k.n == 0:
        with k.at(0, 0, 0, rz=8):
            k.box((0, 0, .48), (.56, .19, .032), Mat("wood", "#a87c4e", .8, wear=.6, dirt=.4), .006, (4, 1, 1))
            for s in (-1, 1):
                k.tube([(s * .24, 0, .44), (s * .24, 0, .52), (s * .235, .02, 1.8), (s * .22, .03, H)], .009, rope, 7), ball(k, (s * .24, 0, .452), .017, rope, nu=8, nv=6)
    elif k.n == 1:
        k.lathe([(0, .46), (.145, .46), (.15, .47), (.15, .49), (.145, .50), (0, .50)], Mat("wood_paint", "#d8622c", .7, wear=.8, dirt=.4), 26), k.tube([(0, 0, .42), (.004, 0, 1.6), (0, .02, H)], .013, rope, 8), ball(k, (0, 0, .425), .030, rope, nu=10, nv=7)
    elif k.n == 2:
        with k.at(0, 0, .72, rx=90, rz=10):
            k.lathe([(.17, .05), (.17, .02), (.21, -.075), (.29, -.075), (.315, -.05), (.32, .0), (.315, .05), (.29, .075), (.21, .075), (.17, -.02)], RUB, 36)
        k.tube([(0, 0, 1.04), (0, .01, 2.0), (0, 0, H)], .012, rope, 8), k.tube([(.05 * math.cos(a), .10 * math.sin(a), 1.0 + .06 * math.sin(a * 2) ** 2) for a in np.linspace(0, TAU, 14, endpoint=False)], .012, rope, 6, closed=True)
    elif k.n == 3:                                                                         # for small children
        k.loft([np.column_stack([rrect(a, b, .05, 3), np.full(16, z)]) for a, b, z in ((.20, .18, .50), (.30, .26, .56), (.32, .28, .74), (.30, .26, .74), (.27, .23, .58), (.18, .16, .53))], Mat("plastic", "#2f7ab0", .4, wear=.4, dirt=.4), (True, True), sharp=40), k.box((0, -.13, .78), (.33, .035, .035), Mat("plastic", "#e8c43a", .4), .012)
        for s in (-1, 1):
            for y in (-.12, .12):
                k.tube([(s * .155, y, .72), (s * .16, y * .5, 1.3), (s * .17, 0, 1.6)], .007, rope, 6)
            k.tube([(s * .17, 0, 1.6), (s * .16, .01, H)], .008, rope, 6)
    else:
        c = Mat("canvas", "#d8c8a4", .85, wear=.1, dirt=.35)
        k.tube([(-.42, 0, 1.72), (.42, 0, 1.72)], .022, OAK, 9)
        W = lambda u: np.clip(np.sin(np.clip(u, .012, .988) * math.pi), 0, 1) ** .55  # noqa: E731                              it hangs from the two ends of the bar, gathered there
        cloth = lambda u, v: ((u - .5) * (.84 - .10 * W(u) * np.sin(v * 3)), .02 + W(u) * (.36 * v - .30 * (1 - v)), .50 + 1.20 * np.abs(2 * u - 1) ** 2.6 + W(u) * (.62 * v ** 2.2 + .05 * (1 - v) ** 3) * (1 - np.abs(2 * u - 1) ** 2.6))  # noqa: E731
        k.grid(cloth, 22, 10, c, thick=.006, sharp=60)
        for q in (.18, .5, .82):                                                           # woven stripes
            k.grid(lambda u, v, q=q: tuple(a + b for a, b in zip(cloth(u, q - .04 + .08 * v), (0, -.002, .009))), 22, 2, c.but(tint="#a84a3a"), thick=.001, detail=q != .5)
        for s in (-1, 1):
            k.tube([(s * .40, 0, 1.72), (0, 0, 2.15)], .009, rope, 6)
        k.tube([(0, 0, 2.15), (0, .01, H)], .011, rope, 7), k.pillow((0, .10, .70), (.38, .14, .28), Mat("canvas", "#3f6a7a", .85, wear=.1), .05, (6, 3, 5), puff=.03)
