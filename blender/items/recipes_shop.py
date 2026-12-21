"""A neighbourhood shopping street: pavement in front of cafés, grocers and shops; also what lies about there."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import CARD, bottle, can, card, carton, crumple, flower_ball, leaf, lump, paper_cup, screw
from recipes_flora import starred


@kind("traffic_cone", 4, {"construction": 4, "street_work": 6, "driveway": 1, "parking_lot": 2, "sidewalk_shop": 1}, "roadwork", stack=True)
def traffic_cone(k):
    h, r, b = k.each([(.71, .125, .36), (.46, .09, .27), (.92, .115, .40), (.71, .125, .36)])
    o = Mat("plastic", k.each(["#dd3f10", "#dc4a12", "#d23a10", "#d2461a"]), .5, wear=.45, dirt=.55, var=.07, fade=.12)
    bl = Mat("rubber", "#232221", .8, wear=.5, dirt=.8) if k.n != 1 else o
    bent = k.n == 3

    def fn(P):
        if not bent:
            return P + vnoise3(P, .2, k.seed % 99) * .003
        t = np.clip(P[:, 2] / h, 0, 1)
        Q = P.copy()
        Q[:, 1] *= 1 - .45 * np.sin(np.clip(t * 1.1, 0, 1) * math.pi) ** 2
        Q[:, 0] += .16 * t ** 2 + .02 * np.sin(t * 9)
        Q[:, 2] -= .05 * t ** 2
        return Q
    with k.warp(fn):
        s = b / 2
        k.loft([np.column_stack([rrect(b - e, b - e, .045 - e * .3, 3), np.full(16, z)]) for e, z in ((.012, 0), (0, .005), (0, .022), (.012, .03), (.05, .034))], bl, caps=(True, True))
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            k.box((x * s * .62, y * s * .62, .033), (.05, .05, .012), bl, .004, detail=True)
        top = .024
        q = lambda t: (r * .97 + (top - r * .97) * t, .05 + (h - .05) * t)
        wh = Mat("plastic_grain", "#cfd2d2", .3, wear=.7, dirt=.55, var=.05)
        cut = [(0, .52, o), (.52, .74, wh), (.74, .8, o), (.8, .92, wh), (.92, 1, o)] if h > .6 else [(0, 1, o)]
        for a, c, mm in cut:  # bands share their rims, so a bent cone stays closed
            p = [q(t) for t in np.linspace(a, c, max(2, int((c - a) * 14) + 1))]
            if a == 0:
                p = [(r + .012, .03), (r + .002, .041)] + p
            if c == 1:
                p += [(top - .005, h), (top - .006, h - .05)]
            if mm is wh:
                p = [p[0]] + [(x + .0012, z) for x, z in p] + [p[-1]]
            k.lathe(p, mm, 26, least=10)
        if k.n in (0, 2):
            k.decal(f"ink_stencil_{k.n // 2}", (0, -r * .83, h * .27), (0, -1, .22), w=.15)
        for i in range(2):
            k.touch((k.u(-.1, .1), k.u(-.1, .1), h * k.u(.2, .9)), .14, .9, dirt=i == 0)


@kind("coffee_cup", 4, {"sidewalk_shop": 4, "cafe": 5, "bus_stop": 4, "sidewalk_home": 2, "park": 2, "stoop": 2, "car_interior": 3}, "litter", far=False)
def coffee_cup(k):
    if k.n == 0:
        paper_cup(k, "cup_0", sleeve=True)
    elif k.n == 1:
        with k.at(0, 0, .0405, rx=-93.8, rz=k.u(0, 360)):
            paper_cup(k, "cup_1", lid=False)
        k.decal("splat_2", (.03, .06, 0), (0, 0, 1), w=.16, tint="#6b4a2f", rough=.35, detail=True)
    elif k.n == 2:
        paper_cup(k, "cup_2", lid=False, crush=.55)
    else:
        paper_cup(k, "cup_3")
        with k.at(.085, .02, rz=70):
            paper_cup(k, "cup_3", sleeve=True)


BOARDS = [(("LUNCH", "soup + half", "$11"), (3,)), (("Happy Hour", "4 to 6", "every day"), (8,)), (("WASH & FOLD", "$1.85 / lb", "back by 5"), (4,)), (("OPENING", "tonight 6 to 9", "free wine"), (6,)), (("SALE", "all coats", "30% off"), (1,)),
          (("COLD DRINKS", "ice · stamps", "phone cards"), (7,)), (("Oat milk", "is on us", "today"), (2,)), (("NEW IN", "come & look", "no pressure"), (0, 1)), (("WALK-INS", "welcome", "cuts from $28"), (5,)), (("We buy", "used records", "fair prices"), (9,)),
          (("Dumplings", "steamed or", "pan-fried"), (3,)), (("YES", "WE ARE", "OPEN"), (0, 1, 3, 4, 5, 6, 7, 9))]


@kind("sandwich_board", 4 + len(BOARDS), {"sidewalk_shop": 9, "cafe": 4, "market": 1}, "shop front", fits={0: (2,), 1: (), 2: (5,), 3: (9,)} | {4 + i: f for i, (_, f) in enumerate(BOARDS)})
def sandwich_board(k):
    if k.n >= 4:
        return lettered_board(k, BOARDS[k.n - 4][0])
    W, H, ang = k.each([(.62, .98, 13), (.6, .95, 15), (.64, 1.02, 12), (.62, .98, 14)])
    lab = k.each([(0, 1), (2, 2), (3, 3), (5, 5)])
    m = [Mat("wood_finish", "#6e4527", .5, wear=.7, dirt=.4), Mat("plastic_grain", "#e4e2dc", .45, wear=.4, dirt=.6), Mat("steel", "#9a9c9d", .4, wear=.3, dirt=.4), Mat("wood", "#a98a5e", .7, wear=.6, dirt=.5)][k.n]
    b = .034
    y0 = math.sin(math.radians(ang)) * H + .012
    for s in (0, 1):
        with k.at(rz=180 * s):
            with k.at(k.u(-.004, .004), -y0, 0, rx=-ang, rz=k.u(-1.2, 1.2)):
                if k.n == 1:  # moulded plastic with a handle hole
                    e = np.concatenate([[(-W / 2, 0), (-W / 2 + .06, 0), (-W / 2 + .07, .035), (W / 2 - .07, .035), (W / 2 - .06, 0), (W / 2, 0)], [(W / 2, H - .1)], fillet([(W / 2, H - .1), (W / 2, H), (-W / 2, H), (-W / 2, H - .1)], .09, 5)[1:]])
                    with k.at(0, .012, 0, rx=90):
                        k.prism(e, 0, .024, m, .005, holes=[rrect(.14, .035, .016, 3, 0, H - .055)])
                    k.decal(f"board_{lab[s]}", (0, -.012, H * .47), (0, -1, 0), w=.5, h=.78, rough=.3)
                else:
                    for x in (-1, 1):
                        k.box((x * (W - b) / 2, 0, H / 2), (b, .024, H), m, .003, grain=2)
                    for z in (b / 2 + .05, H - b / 2):
                        k.box((0, 0, z), (W - 2 * b, .022, b), m, .003, grain=0)
                    k.box((0, .002, H / 2 + .025), (W - 2 * b + .006, .008, H - .1), Mat("plastic" if k.n == 2 else "plywood", "#d9d6cd" if k.n == 2 else "#3a3a3a", .6), 0)
                    k.decal(f"board_{lab[s]}", (0, -.002, H / 2 + .025), (0, -1, 0), w=W - 2 * b, h=H - .11, rough=.75 if k.n in (0, 3) else .25, off=.0006)
                    for x in (-1, 1):
                        k.box((x * (W / 2 - .09), -.013, H - .03), (.035, .003, .05), Mat("steel", "#a5a6a4", .4, wear=.6), .001, detail=True)
                        for z in (-.012, .012):
                            screw(k, (x * (W / 2 - .09), -.0145, H - .03 + z), (0, -1, 0), .0035)
    for x in (-1, 1):  # what keeps the feet from sliding apart
        yy = y0 * (1 - .32)
        P = [(x * (W / 2 - .02), -yy, .32 * H * .97), (x * (W / 2 - .02), 0, .32 * H * .97 - (.05 if k.n != 2 else 0)), (x * (W / 2 - .02), yy, .32 * H * .97)]
        k.tube(spline(P, 4) if k.n != 2 else P, .003 if k.n != 2 else .005, Mat("canvas", "#3a3a3c") if k.n != 2 else m, 5)
    for x in (-1, 1):
        k.touch((x * W / 2, -y0, 0), .16, .9)
    if k.n == 1:  # a sandbag against the wind
        with k.at(.02, 0, .0, rz=14):
            with k.warp(lump(.02, .12, 4)):
                k.pillow((0, 0, .05), (.42, .2, .1), Mat("canvas", "#c9782c", .9, dirt=.7, wear=.3), .045, (8, 5, 1), puff=.012)


def lettered_board(k, text):
    """an easel board with painted words: slate, white or coloured, in a wooden or a steel frame"""
    W, H, ang, b = k.u(.54, .66), k.u(.88, 1.06), k.u(11, 15), .032
    bg, fg, hi = k.each([("#23262a", "#f3f0e6", "#f2c94c"), ("#efece3", "#1c1d20", "#b8281c"), ("#1f3b33", "#f0e6c8", "#f3f0e6"), ("#23262a", "#f3f0e6", "#e88aa0"), ("#b8281c", "#fbf3e2", "#fbf3e2"), ("#efece3", "#1f3f7a", "#1f3f7a"), ("#23262a", "#f3f0e6", "#8ed0c0"), ("#e9c23c", "#1c1d20", "#1c1d20")])
    f = k.each(["PermanentMarker", "ArchivoBlack", "CaveatBrush", "Oswald", "Shrikhand"])
    wood = k.n % 3 != 1
    m = Mat("wood_finish", k.pick("#6e4527 #8a6238 #3f2a1c"), .5, wear=.7, dirt=.4) if wood else Mat("steel", "#8f9294", .4, wear=.3, dirt=.4)
    y0 = math.sin(math.radians(ang)) * H + .012
    for s in (0, 1):
        with k.at(rz=180 * s):
            with k.at(0, -y0, 0, rx=-ang, rz=k.u(-1.2, 1.2)):
                for x in (-1, 1):
                    k.box((x * (W - b) / 2, 0, H / 2), (b, .024, H), m, .003, grain=2)
                for z in (b / 2 + .06, H - b / 2):
                    k.box((0, 0, z), (W - 2 * b, .022, b), m, .003, grain=0)
                k.box((0, .002, H / 2 + .03), (W - 2 * b + .006, .008, H - .12), Mat("paint", bg, .6, wear=.25, dirt=.45), 0)
                h = H - .2
                with k.at(0, -.0022, .11 + h / 2, rx=90):
                    ink = lambda c: Mat("paper", c, .8, wear=0, dirt=.2, var=.02)  # noqa: E731
                    k.letters(text[0], f, .115, .0008, ink(hi), y=h * .33, width=W * .76)
                    k.letters(text[1], f if k.n % 2 else "CaveatBrush", .08, .0008, ink(fg), y=0.0, width=W * .74)
                    k.letters(text[2], f, .1, .0008, ink(fg if k.n % 2 else hi), y=-h * .31, width=W * .74)
    for x in (-1, 1):
        k.box((x * (W / 2 - .09), 0, H * math.cos(math.radians(ang)) - .012), (.04, .05, .006), Mat("steel", "#a5a6a4", .4, wear=.6), .001, detail=True)
        yy = y0 * (1 - .32)
        z = .32 * H * .97
        k.tube(spline([(x * (W / 2 - .02), -yy, z), (x * (W / 2 - .02), 0, z - .04), (x * (W / 2 - .02), yy, z)], 4), .003, Mat("steel", "#9a9c9d", .4), 5)
        k.touch((x * W / 2, -y0, 0), .16, .9)


@kind("folding_chair", 4, {"sidewalk_shop": 3, "cafe": 2, "kerb_bulk": 2, "yard": 1, "stoop": 1}, "furniture")
def folding_chair(k):
    if k.n in (0, 1):  # pressed steel
        m = Mat("paint", k.each(["#8f8672", "#26282b"]), .4, wear=.8, dirt=.35)
        w = .43
        for x in (-1, 1):
            k.tube([(x * w / 2, -.25, .008), (x * w / 2, -.02, .3), (x * w / 2 * .98, .12, .5)], .0115, m, 8)
        k.tube(fillet([(-w / 2 * .98, .12, .5), (-w / 2 * .96, .24, .79), (w / 2 * .96, .24, .79), (w / 2 * .98, .12, .5)], .06, 5), .0115, m, 8)
        r = w / 2 - .028
        for x in (-1, 1):
            k.tube([(x * r, .27, .008), (x * r, -.12, .415)], .0105, m, 8)
        for y, z, q in ((.235, .045, r), (-.21, .06, w / 2), (-.09, .385, r)):
            k.tube([(-q, y, z), (q, y, z)], .008, m, 7)
        sq = lambda u, v: ((u - .5) * (w - .075) * (1 - .06 * v), -.2 + v * .4, .435 - .012 * np.sin(np.clip(u, 0, 1) * math.pi) * np.sin(v * math.pi) - .03 * np.clip((.12 - v) / .12, 0, 1) ** 2 + .008 * v)
        k.grid(sq, 12, 12, m, thick=.004, sharp=50)
        if k.n == 1:
            k.pillow((0, -.0, .452), (w - .1, .35, .034), Mat("leather", "#2b2c2f", .45, wear=.7, dirt=.35), .016, (7, 7, 1), puff=.01)
            k.decal("rip_2", (.05, .02, .48), (0, 0, 1), (0, 1, 0), w=.13, rot=50)
        k.grid(lambda u, v: ((u - .5) * (w - .035), .175 + v * .062 + .03 * (1 - (2 * u - 1) ** 2), .62 + v * .15 + .012 * (1 - (2 * u - 1) ** 2) * v), 14, 4, m, thick=.0035, sharp=50)
        for x in (-1, 1):
            for y in (-.25, .27):
                k.lathe(fillet([(0, 0), (.014, 0), (.0145, .026), (.012, .03)], .003), Mat("rubber", "#b5b1a6" if k.n == 0 else "#1b1b1c", .8), 9, c=(x * (w / 2 if y < 0 else r), y * .985, 0))
        k.decal("caution_0", (0, .29, .69), (0, 1, 0), w=.05) if k.n == 0 else None
        k.touch((0, -.2, .43), .2, .8)
    else:  # slatted wood
        m = Mat("wood" if k.n == 2 else "wood_paint", "#a5814f" if k.n == 2 else "#8c2f28", .65, wear=.8, dirt=.45, var=.12)
        w = .42
        for x in (-1, 1):
            k.beam((x * w / 2, -.25, .0), (x * w / 2, .19, .82), .04, .019, m, (0, 1, 0), .003)
            k.beam((x * (w / 2 - .024), .26, .0), (x * (w / 2 - .024), -.17, .45), .036, .018, m, (0, 1, 0), .003)
            k.beam((x * (w / 2 - .024), -.2, .435), (x * (w / 2 - .024), .19, .425), .03, .018, m, bev=.003)
            for y, z in ((.0, .235), (-.09, .37)):
                screw(k, (x * (w / 2 + .01), y - .02 if z < .3 else -.045, z), (x, 0, 0), .007)
        for i in range(8):
            if k.n == 3 and i == 5:
                continue
            with k.at(k.u(-.003, .003), -.2 + i * .054, .458 - .0012 * i, rz=k.u(-.6, .6)):
                k.box((0, 0, 0), (w + .01, .042, .013), m, .003, grain=0)
        for i, z in enumerate((.63, .71, .79)):
            y = -.25 + .44 * z / .82
            with k.at(0, y - .012, z, rx=-28):
                k.box((0, 0, 0), (w + .02, .013, .052), m, .003, (6, 1, 1), grain=0)
        k.beam((-w / 2, -.19, .11), (w / 2, -.19, .11), .03, .016, m, bev=.003), k.beam((-w / 2 + .02, .2, .07), (w / 2 - .02, .2, .07), .03, .016, m, bev=.003)
        k.touch((0, -.05, .46), .25, .7)


@kind("cafe_table", 4, {"cafe": 8, "sidewalk_shop": 3, "balcony": 1}, "café")
def cafe_table(k):
    blk = Mat("paint", "#1f2021", .5, wear=.5, dirt=.5)
    if k.n == 3:  # folding, painted green
        m = Mat("paint", "#3f6b52", .4, wear=.8, dirt=.35)
        k.lathe(fillet([(0, .7), (.27, .7), (.295, .69), (.3, .7), (.298, .712), (.27, .715), (0, .713)], .003), m, 40, least=14)
        for x in (-1, 1):
            k.beam((x * .2, -.25, .0), (x * .2, .2, .695), .022, .008, m, (0, 1, 0), .001), k.beam((x * .185, .25, .0), (x * .185, -.2, .695), .022, .008, m, (0, 1, 0), .001)
        for y, z in ((-.2, .08), (.2, .08), (-.17, .66), (.17, .66)):
            k.beam((-.2, y, z), (.2, y, z), .018, .007, m, bev=.001)
        top = .715
    else:
        top = .75
        if k.n == 0:  # enamelled round top with a brass rim
            k.lathe(fillet([(0, .724), (.29, .724), (.29, .75), (0, .75)], .002), Mat("ceramic", "#e3e0d8", .15, wear=.2, dirt=.25, dust=.2), 44, least=16)
            k.lathe(fillet([(.288, .72), (.301, .72), (.301, .754), (.2885, .754)], .003), Mat("paint", "#a5803a", .3, .95, wear=.4), 44, least=16)
        elif k.n == 1:  # wood
            m = Mat("wood_finish", "#7a5230", .4, wear=.5, dirt=.3)
            k.box((0, 0, .735), (.62, .62, .03), m, .004, (3, 3, 1))
        else:  # spun aluminium
            k.lathe(fillet([(0, .735), (.3, .735), (.33, .722), (.338, .73), (.336, .745), (.32, .75), (0, .748)], .004), Mat("steel", "#b9bbbc", .33, wear=.1, dirt=.35), 44, least=16)
        k.tube([(0, 0, .03), (0, 0, .73)], .029, blk if k.n != 2 else Mat("steel", "#b0b2b3", .35), 16)
        k.box((0, 0, .718), (.26, .05, .008), blk, .001), k.box((0, 0, .717), (.05, .26, .008), blk, .001)
        if k.n == 1:
            k.lathe(fillet([(0, 0), (.21, 0), (.215, .012), (.05, .03), (.034, .05), (0, .05)], .006), blk, 36, least=12)
        else:
            for i in range(4):
                a = math.radians(45 + 90 * i)
                c, s = math.cos(a), math.sin(a)
                P = spline([(c * .02, s * .02, .075), (c * .12, s * .12, .062), (c * .24, s * .24, .03), (c * .27, s * .27, .018)], 4)
                k.tube(P, np.linspace(.03, .018, len(P)), blk, 8, flat=.6)
                k.lathe(fillet([(0, 0), (.02, 0), (.02, .012), (.008, .02)], .002), blk, 10, c=(c * .27, s * .27, 0), detail=True)
    with k.at(0, 0, top):
        if k.n == 0:  # cup and saucer left behind
            w = Mat("ceramic", "#efece4", .1, wear=0, dirt=.12, dust=.1)
            with k.at(.09, -.06):
                k.lathe(fillet([(0, .001), (.035, .001), (.04, .003), (.073, .014), (.073, .016), (.035, .006), (0, .006)], .002), w, 26)
                k.lathe(fillet([(0, .006), (.02, .006), (.024, .008), (.042, .058), (.0405, .058), (.022, .012), (0, .011)], .003), w, 24)
                k.lathe([(0, .02), (.027, .02)], Mat("ceramic", "#4a2c18", .08, dust=0), 16)
                k.tube(spline([(.039, 0, .05), (.058, .0, .05), (.062, 0, .035), (.045, 0, .022), (.031, 0, .024)], 3), .0035, w, 6, flat=.7)
            crumple(k, (-.08, .05, .017), .026, "#efece6")
        elif k.n == 1:
            paper_cup_at(k, .16, .12, "cup_2", True)
            with k.at(-.12, -.05, .001, rz=18):
                k.grid(lambda u, v: ((u - .5) * .2, (v - .5) * .27, .004 + .01 * np.abs(np.sin(u * 3.1)) * v), 6, 5, Mat(label="mag_1", rough=.3), thick=.0025)
        elif k.n == 2:
            pot_r = .035
            k.lathe(fillet([(0, 0), (pot_r, 0), (pot_r * 1.1, .07), (pot_r, .07), (pot_r * .9, .06), (0, .06)], .003), Mat("ceramic", "#c9c4b8", .3), 18, c=(0, .14, 0))
            for i in range(9):
                a = i * 137.5
                leaf(k, (.0, .14, .055), (math.cos(math.radians(a)), math.sin(math.radians(a)), .5 + .1 * (i % 3)), .055, .04, Mat("leaf", "#4f7a3a", dirt=0), curl=.4)


def paper_cup_at(k, x, y, label, sleeve=False):
    with k.at(x, y, 0, rz=k.u(-40, 40)):
        paper_cup(k, label, sleeve=sleeve)


@kind("cafe_chair", 4, {"cafe": 9, "sidewalk_shop": 2}, "café")
def cafe_chair(k):
    if k.n in (0, 1):  # bent aluminium with slats
        al = Mat("steel", "#b9bbbc", .3, wear=.1, dirt=.35)
        sl = al if k.n == 0 else Mat("wood_finish", "#8a5c34", .45, wear=.6, dirt=.35)
        for x in (-1, 1):
            k.tube(fillet([(x * .23, -.2, .0), (x * .235, -.21, .44), (x * .27, -.17, .655), (x * .265, .15, .672), (x * .216, .262, .668)], .07, 4), .0125, al, 9)
            k.tube(fillet([(x * .23, .27, .0), (x * .225, .2, .44), (x * .21, .3, .83)], .1, 4), .0125, al, 9)
            k.tube([(x * .23, -.2, .43), (x * .225, .2, .43)], .0115, al, 8)
        k.tube(spline([(-.21, .3, .83), (-.12, .34, .845), (0, .355, .85), (.12, .34, .845), (.21, .3, .83)], 3), .0125, al, 8)
        for y in (-.2, .2):
            k.tube([(-.23, y, .43), (.23, y, .43)], .01, al, 8)
        for i in range(9):
            y = -.2 + .05 * i
            k.grid(lambda u, v: ((u - .5) * .44, y + (v - .5) * .04, .446 - .012 * np.sin(u * math.pi) + .004 * np.cos((v - .5) * 3)), 5, 2, sl, thick=.0035 if k.n == 0 else .01)
        for z in (.56, .64, .72, .79):
            k.grid(lambda u, v: ((u - .5) * .41, .225 + (z - .5) * .25 + .035 * np.sin(u * math.pi), z + (v - .5) * .045), 6, 2, sl, thick=.0035 if k.n == 0 else .01)
    elif k.n == 2:  # bistro folding chair, red slats
        m = Mat("paint", "#a8322a", .4, wear=.7, dirt=.35)
        for x in (-1, 1):
            k.beam((x * .2, -.23, .0), (x * .2, .16, .83), .024, .009, m, (0, 1, 0), .001), k.beam((x * .185, .24, .0), (x * .185, -.17, .44), .024, .009, m, (0, 1, 0), .001)
        for i in range(7):
            k.box((0, -.18 + i * .056, .45), (.42, .032, .005), m, .001)
        for z in (.62, .8):
            y = -.23 + .39 * z / .83
            k.grid(lambda u, v: ((u - .5) * .42, y + .02 * np.sin(u * math.pi) + (v - .5) * .03, z + (v - .5) * .07), 6, 2, m, thick=.004)
        for y, z in ((-.19, .09), (.2, .08), (-.16, .43), (.14, .43)):
            k.beam((-.19, y, z), (.19, y, z), .018, .006, m, bev=.001)
    else:  # metal stool, stackable
        m = Mat("paint", "#c08a22", .38, wear=.9, dirt=.35)
        k.pillow((0, 0, .632), (.3, .3, .024), m, .012, (5, 5, 1))
        e = rrect(.3, .3, .04, 3)
        k.loft([np.column_stack([e * s, np.full(len(e), z)]) for s, z in ((1.0, .632), (1.03, .59), (1.02, .59), (.98, .625))], m, (False, False), sharp=50)
        for x in (-1, 1):
            for y in (-1, 1):
                a, b = np.array([x * .13, y * .13, .62]), np.array([x * .205, y * .205, 0])
                d = np.array([x, y, 0]) / math.sqrt(2)
                t = np.array([-y, x, 0]) / math.sqrt(2)
                R = [[p + d * .012, p + t * w + d * .0, p + t * w * .9 - d * .006, p + d * .004, p - t * w * .9 - d * .006, p - t * w] for p, w in ((a, .045), ((a + b) / 2, .03), (b, .02))]
                k.loft(R, m, sharp=30)
                k.box(b + [0, 0, .006], (.03, .03, .014), Mat("rubber", "#1b1b1c"), .003)
        for x in (-1, 1):
            k.beam((x * .17, -.17, .24), (x * .17, .17, .24), .02, .008, m, bev=.001), k.beam((-.17, x * .17, .27), (.17, x * .17, .27), .02, .008, m, bev=.001)
        k.touch((0, 0, .64), .2, .9)
    if k.n in (0, 1):
        for x in (-1, 1):
            for y in (-.2, .27):
                k.lathe(fillet([(0, 0), (.015, 0), (.0155, .02), (.013, .022)], .002), Mat("rubber", "#2a2a2b", .8), 9, c=(x * .23, y, 0), detail=True)


def crate_shell(k, m, holes=True, w=.33, d=.33, h=.28):
    """a dairy crate, open at the top"""
    t = .0045
    for i, (l, o) in enumerate(((w, d), (d, w), (w, d), (d, w))):
        with k.at(rz=90 * i):
            with k.at(0, -o / 2 + t, 0, rx=90):
                hs = []
                if holes:
                    for r, z in enumerate((.055, .115, .165)):
                        for c in range(5):
                            x = (c - 2) * l * .175
                            if r == 2 and c in (1, 2, 3):
                                continue
                            hs.append(rrect(l * .125, .042, .006, 1 if k.lod == 0 else 0, x, z))
                    hs.append(rrect(l * .36, .036, .016, 3, 0, .215))
                k.prism([(-l / 2, 0), (l / 2, 0), (l / 2, h), (-l / 2, h)], 0, t, m, 0, holes=hs)
            k.box((0, -o / 2, h - .008), (l + .012, .013, .018), m, .003)
            k.box((0, -o / 2 + .001, .008), (l + .004, .009, .016), m, .002)
            k.box((0, -o / 2 + .001, .085), (l + .004, .008, .008), m, .002, detail=True)
            k.box((-l / 2, -o / 2, h / 2), (.02, .02, h), m, .005)
    g = [rrect(.045, .045, .006, 0, (a - 2) * .058, (b - 2) * .058) for a in range(5) for b in range(5)]
    k.prism(rrect(w, d, .01, 1), .012, .017, m, 0, holes=g if k.lod == 0 else [])


@kind("milk_crate", 4, {"sidewalk_shop": 4, "alley": 4, "stoop": 1, "restaurant": 3, "grocery": 2}, "crates", stack=True)
def milk_crate(k):
    m = Mat("plastic_grain", k.each(["#2a5a9a", "#a82a22", "#1f1f21", "#2f6b46"]), .5, wear=.5, dirt=.5, fade=.25)
    if k.n == 2:  # upside down with a folded cardboard seat
        with k.at(0, 0, .28, rx=180):
            crate_shell(k, m)
        with k.at(rz=6):
            for i in range(3):
                with k.warp(lump(.006, .15, i)):
                    k.box((k.u(-.01, .01), k.u(-.01, .01), .285 + i * .006), (.34, .32, .005), Mat("cardboard", k.pick(CARD), wear=.7, dirt=.6), .001, (4, 4, 1), inset=0)
    else:
        crate_shell(k, m)
        k.decal(f"dairy_{k.n % 2}", (0, -.1665, .1685), (0, -1, 0), w=.17, rough=.5)
        if k.n == 1:
            with k.at(.012, -.008, .27, rz=5):
                crate_shell(k, m.but(tint="#c9782c", wear=.3))
        if k.n == 3:
            for i in range(4):
                bottle(k, k.pick(["wine", "beer"]), k.pick("#0f180c #1c0e05 #14260f"), f"wine_{i}", x=k.u(-.03, .03) + (i % 2 - .5) * .13, y=(i // 2 - .5) * .13)


@kind("flower_buckets", 4, {"sidewalk_shop": 4, "grocery": 3, "market": 3}, "flowers", budget=6500)
def flower_buckets(k):
    b = Mat("plastic_grain", "#1f2021", .5, wear=.3, dirt=.5) if k.n != 2 else Mat("galv", "#a2a5a4", .5, .95, wear=.4, dirt=.5, scale=.5)
    st = Mat("straw", "#5f7f3c", .6, wear=0, dirt=0)
    g = Mat("leaf", "#4a7233", .5, wear=0, dirt=0, dust=0, var=.12)
    n = k.each([1, 2, 1, 2])
    kinds = k.each([("tulip",), ("sun", "small"), ("small",), ("rose", "tulip")])
    for j in range(n):
        x = (j - (n - 1) / 2) * .3
        with k.at(x, k.u(-.03, .03), 0, rz=k.u(0, 90)):
            r0, r1, h = (.085, .115, .27)
            k.lathe(fillet([(0, .004), (r0 - .004, .004), (r0 - .002, 0), (r0, 0), (r1, h - .02), (r1 + .006, h - .018), (r1 + .007, h), (r1, h), (r0, .012), (0, .012)], .002), b, 26, least=8)
            k.lathe([(0, h * .55), (r0 * 1.12, h * .55)], Mat("ceramic", "#3a4a42", .04, dirt=0), 16)
            f = kinds[j]
            N = {"tulip": 16, "sun": 6, "small": 9, "rose": 9}[f]
            cols = {"tulip": k.pick(["#d8412c #e0a92c #e9e4da", "#c94a7f #f0d8dc #8a4a9a"]).split(), "sun": ["#e8a91c"], "small": ["#efece6", "#d98ab0", "#8f6fb8"], "rose": ["#b8222c", "#eab7a4", "#efe6d2"]}[f]
            for i in range(N):
                a, q = i * 2.39996, r1 * .8 * math.sqrt((i + .5) / N)
                H = h + k.u(.14, .28) - q * .5
                tip = np.array([q * 1.9 * math.cos(a), q * 1.9 * math.sin(a), H])
                foot = np.array([q * .5 * math.cos(a), q * .5 * math.sin(a), h * .3])
                P = spline([foot, (foot + tip) / 2 + [q * .15 * math.cos(a), q * .15 * math.sin(a), 0], tip], 3)
                k.tube(P, .003, st, 4)
                d = P[-1] - P[-2]
                d /= np.linalg.norm(d)
                c = lin(cols[i % len(cols)]) * k.u(.85, 1.12)
                m = Mat("leaf", "#ffffff", .5, wear=0, dirt=0, var=.08, dust=0)
                if f == "tulip":
                    with k.at(*tip, rx=k.u(-15, 15), ry=k.u(-15, 15), rz=k.u(0, 90)):
                        k.lathe([(.004, -.004), (.017, .008), (.0205, .024), (.018, .042), (.0125, .053), (.011, .05), (.012, .03), (0, .02)], Mat("ceramic", c, .5, wear=0, dirt=0, dust=0, var=.1), 7, least=5, sharp=40)
                elif f == "sun":
                    at = len(k.parts)
                    s = np.cross(d, [0, 0, 1.0]) + 1e-6
                    s /= np.linalg.norm(s)
                    t = np.cross(d, s)
                    d2 = d * .5 + np.array([math.cos(a), math.sin(a), .4]) * .6
                    d2 /= np.linalg.norm(d2)
                    s = np.cross(d2, [0, 0, 1.0])
                    s /= np.linalg.norm(s)
                    t = np.cross(s, d2)
                    for p in range(15 if k.lod == 0 else 6):
                        w = p / (15 if k.lod == 0 else 6) * TAU
                        e = s * math.cos(w) + t * math.sin(w)
                        leaf(k, tip + e * .022, e + d2 * .12, .042, .02 if k.lod == 0 else .045, m, up=d2, curl=.2, nv=2, tint=c)
                    with k.at(*tip):
                        k.grid(lambda u, v: tip * 0 + (s * (np.cos(u * TAU) * v * .027)[:, None] + t * (np.sin(u * TAU) * v * .027)[:, None] + d2 * (.012 - .012 * v ** 2)[:, None]), 12, 3, Mat("soil", "#3a2412", 1, dirt=0), solid=True, closed_u=True)
                    starred(k, at, [tip + d2 * .008], [d2], .062, c, "#3a2412")
                elif f == "rose":  # peonies and carnations: full heads
                    flower_ball(k, tip, k.u(.022, .03), cols[i % len(cols)], 9, 3)
                    card(k, "floret_4", tip + d * .024, d + [0, 0, .4], .062, cup=.3, tint=c)
                else:
                    for p in range(8 if k.lod == 0 else 3):
                        o = tip + k.r.normal(0, .025, 3)
                        k.tube([P[-2], o], .0012, st, 3, caps=False, detail=True)
                        card(k, f"floret_{2 if j % 2 else 1}", o, (o - tip) * 20 + [0, 0, .6], .03 if k.lod == 0 else .05, up=(1, 0, 0), cup=.15, tint=c)
                if i % 2 == 0:
                    e = (math.cos(a + 1), math.sin(a + 1), .9)
                    leaf(k, P[len(P) // 2 + 1], e, .1, .03, g, curl=.4)
    with k.at(.05 if n == 1 else 0, -.135, .19, rx=-10):  # price card on the rim
        k.decal(f"price_{k.each([2, 6, 7, 0])}", (0, 0, 0), (0, -1, 0), w=.12, flat=True, curl=.004)


@kind("produce_crate", 4, {"sidewalk_shop": 3, "grocery": 8, "market": 6, "alley": 2}, "food", budget=7500)
def produce_crate(k):
    W, D, H = .5, .34, .17
    if k.n != 3:
        w = Mat("wood", k.pick("#b99a6c #a98a5c"), .85, wear=.4, dirt=.45, var=.14)
        for x in (-1, 1):
            for y in (-1, 1):
                with k.at(x * (W / 2 - .012), y * (D / 2 - .012)):
                    k.prism([(0, 0), (-x * .028, 0), (0, -y * .028)] if x * y > 0 else [(0, 0), (0, -y * .028), (-x * .028, 0)], .008, H + .025, w, 0)
        for s in (-1, 1):
            for z in (.045, .125):
                k.box((0, s * (D / 2 - .006), z + k.u(-.003, .003)), (W, .007, .068), w, .001, (4, 1, 1), grain=0)
            k.box((s * (W / 2 - .006), 0, H / 2), (.009, D - .024, H), w, .0015, grain=1)
        for i in range(5):
            k.box((0, (i - 2) * .064, .006), (W - .02, .054, .005), w, 0, grain=0)
        k.decal(f"crate_{k.each([0, 2, 1])}", (-W * .2, -D / 2 - .003, .125), (0, -1, 0), w=.14, h=.062, rough=.8)
        for x in (-W / 2 + .02, W / 2 - .02):
            for z in (.03, .06, .11, .14):
                screw(k, (x, -D / 2 - .0025, z), (0, -1, 0), .0025)
        col, r, sq, rough = k.each([("#e07a14", .037, .95, .45), ("#a3161c", .038, .92, .36), ("#3f4a22", .034, 1.35, .6)])
        zs = .055 if k.n != 1 else .06
        rng = k.r
        n = 0
        for lay in range(3):
            nx, ny = 6 - lay % 2, 4 - lay % 2
            for i in range(nx):
                for j in range(ny):
                    if lay == 2 and rng.random() < .55:
                        continue
                    if lay == 0 and k.lod:
                        continue
                    x, y = (i - (nx - 1) / 2) * r * 2.08, (j - (ny - 1) / 2) * r * 2.08
                    if abs(x) > W / 2 - r or abs(y) > D / 2 - r + .004 or (lay == 0 and 0 < i < nx - 1 and 0 < j < ny - 1):
                        continue
                    q = r * k.u(.93, 1.05)
                    c = lin(col) * k.u(.85, 1.15) * (np.array([1, k.u(.7, 1.5), 1]) if k.n == 1 else np.ones(3))
                    with k.at(x + k.u(-.004, .004), y + k.u(-.004, .004), zs + lay * r * 1.5, k.u(-60, 60), k.u(-60, 60)):
                        t = np.linspace(-math.pi / 2, math.pi / 2, 8)
                        p = [(q * math.cos(a) * (1 - (.1 * math.sin(a) if k.n != 0 else 0)), q * sq * math.sin(a) * (1 - .16 * math.exp(-((a - math.pi / 2) / .3) ** 2) - .06 * math.exp(-((a + math.pi / 2) / .25) ** 2))) for a in t]
                        p[0], p[-1] = (0, p[0][1]), (0, p[-1][1])
                        blush, sd = k.u(0, TAU), int(rng.integers(9999))

                        def skin(P, c=c, a0=blush, sd=sd, q=q):
                            a, z = np.arctan2(P[:, 1], P[:, 0]), P[:, 2] / (q * sq)
                            if k.n == 1:  # the side that hung in the shade stayed yellow, and round the stalk
                                f = np.clip(.62 * np.cos(a - a0) + .5 * z ** 6 * (z > 0) - .1 + .9 * (vnoise(np.column_stack([np.cos(a), np.sin(a), z * .15]), .22, sd, 2) - .5), 0, 1)
                                return c * (1 - f[:, None]) + np.array([.50, .32, .06]) * f[:, None]
                            f = np.clip((z - .75) / .25, 0, 1) if k.n == 0 else .8 * vnoise(P, .012, sd, 1)
                            return c * (1 + .25 * (vnoise(P, .02, sd, 2) - .5))[:, None] * (1 - .35 * f[:, None])
                        k.lathe(p, Mat("ceramic", c, rough, wear=0, dirt=.05, var=.12, dust=0), 11, least=6, sharp=90, tint=skin)
                        if k.n == 1 and lay:
                            k.tube([(0, 0, q * sq * .72), (.002, .001, q * sq * 1.02), (.006, .002, q * sq * 1.22)], [.0014, .0012, .0018], Mat("wood", "#4a3420", .9), 4, detail=True)
                        elif k.n == 0 and lay:
                            k.tube([(0, 0, q * sq * .78), (0, 0, q * sq * .9)], .003, Mat("wood", "#5a6a30", .9), 5, detail=True)
                    n += 1
        with k.at(W * .27, -D / 2 - .004, .19, rx=-6):
            k.decal(f"price_{k.each([1, 5, 3])}", (0, 0, 0), (0, -1, 0), w=.12, flat=True)
    else:  # waxed box, empty but for leaves
        m = Mat("cardboard", "#c2b394", .6, wear=.5, dirt=.5)
        t = .005
        with k.warp(lump(.012, .25, 7)):
            for s in (-1, 1):
                k.box((0, s * (D / 2), .12), (W, t, .24), m, .001, (6, 1, 3), inset=0)
                with k.at(s * W / 2, 0, .12, rz=90, rx=0):
                    with k.at(rx=90):
                        k.prism([(-D / 2, -.12), (D / 2, -.12), (D / 2, .12), (-D / 2, .12)], -t / 2, t / 2, m, 0, holes=[rrect(.09, .03, .014, 3, 0, .06)])
            k.box((0, 0, .004), (W, D, .006), m, 0, (5, 4, 1))
            k.decal("crate_3", (0, -D / 2, .13), (0, -1, 0), w=.36, h=.13, rough=.6)
        g = Mat("leaf", "#6f9a3f", .5, wear=0, dirt=.1)
        for i in range(9):
            leaf(k, (k.u(-.17, .17), k.u(-.1, .1), .02 + .01 * i), (k.u(-1, 1), k.u(-1, 1), k.u(0, .5)), k.u(.1, .16), k.u(.07, .11), g, curl=.4, tint=lin(k.pick("#7fa546 #5f8a35 #a5a560")))


@kind("hand_truck", 3, {"sidewalk_shop": 3, "loading_dock": 5, "alley": 1, "kerb_bulk": 1}, "deliveries")
def hand_truck(k):
    m = Mat("paint", k.each(["#b3241f", "#2a5a8f", "#3f4346"]), .4, wear=.8, dirt=.4)
    W, H = .36, 1.24
    with k.at(0, 0, 0):
        with k.at(0, .04, .012, rx=-2 if k.n != 1 else 0):
            for x in (-1, 1):
                k.tube(fillet([(x * W / 2, 0, 0), (x * W / 2, 0, H * .84), (x * W / 2, .1, H), (x * W * .32, .14, H + .02)], .09, 4), .0135, m, 10)
                k.tube([(x * W * .36, .133, H + .015), (x * W * .29, .15, H + .03)], [.018, .018], Mat("rubber", "#1a1a1b"), 9) if k.n != 2 else None
            if k.n == 2:
                k.tube(fillet([(-W * .32, .14, H + .02), (0, .17, H + .04), (W * .32, .14, H + .02)], .05), .0135, m, 9)
            for z in (.1, .42, .74, 1.0):
                k.tube([(-W / 2, 0, z), (-W * .2, .012, z), (W * .2, .012, z), (W / 2, 0, z)], .009, m, 7)
            for x in (-.07, .07):
                k.beam((x, .012, .1), (x, .012, 1.0), .022, .005, m, (0, 1, 0), .001)
            k.box((0, -.1, -.004), (W + .02, .2, .008), m, .002)
            k.box((0, .002, .035), (W + .02, .008, .08), m, .002)
            for x in (-1, 1):
                k.beam((x * W * .42, .01, .35), (x * W * .42, .13, .13), .03, .006, m, (0, 1, 0), .001), k.beam((x * W * .42, .005, .05), (x * W * .42, .135, .12), .03, .006, m, (0, 1, 0), .001)
            k.tube([(-W * .62, .13, .12), (W * .62, .13, .12)], .008, Mat("steel", "#9b9c9c", .4), 8)
            for x in (-1, 1):
                with k.at(x * W * .55, .13, .12, ry=90):
                    k.lathe(fillet([(.055, -.024), (.115, -.03), (.13, -.018), (.13, .018), (.115, .03), (.055, .024)], .012, 3), Mat("rubber", "#1b1b1c", .85, dirt=.8), 28, least=10)
                    k.lathe(fillet([(0, -.026), (.02, -.026), (.022, -.008), (.05, -.006), (.058, -.02), (.058, .02), (.05, .006), (.022, .008), (.02, .026), (0, .026)], .002), Mat("paint", "#d8d5cc", .5, wear=.6, dirt=.5), 20)
            if k.n == 1:
                z = .002
                for i, (w, d, h) in enumerate(((.42, .3, .3), (.4, .29, .26), (.36, .26, .2))):
                    with k.at(k.u(-.02, .02), -.012 - d / 2, z, rz=k.u(-2, 2)):
                        carton(k, w, d, h, Mat("cardboard", k.pick(CARD), wear=.5, dirt=.35), tape=k.pick(["tape_print", "tape_clear"]))
                        k.decal(f"ship_{i}", (w * .2, -d / 2, h * .55), (0, -1, 0), w=.1, rot=k.u(-3, 3)), k.decal(f"ink_box_{i}", (-w * .18, -d / 2, h * .5), (0, -1, 0), w=.18)
                    z += h + .0065


def sack(k, m, x, y, z, rz, sd, l=.52, w=.3, h=.13, fine=(22, 16)):
    """a bag of sand, tied at one end, sagging over what lies under it"""
    with k.at(x, y, z, rz=rz):
        with k.warp(lambda P: P + (vnoise3(P, .11, sd, 3) * [.03, .03, .04] - np.array([0, 0, .016]) * ((1 - np.abs(vnoise(P * [.5, 1, 1] + 4, .06, sd + 3, 2) * 2 - 1)) ** 5)[:, None]) * np.clip(P[:, 2:3] / .05, 0, 1)):
            def f(P):
                q = np.abs(P[:, 0]) / l * 2
                Q = P.copy()
                Q[:, 2] *= 1 - .55 * q ** 4
                Q[:, 1] *= 1 - .12 * q ** 3 * (P[:, 0] > 0)
                g = np.clip((P[:, 0] / l - .12) / .38, 0, 1) ** 1.5  # folds that run to the tie
                Q[:, 2] *= 1 + .3 * g * np.sin(P[:, 1] / w * 34 + sd) * (P[:, 2] > h * .5)
                return Q
            with k.warp(f):
                k.pillow((0, 0, h / 2), (l, w, h), m, h * .47, (*fine, 1), puff=.012)
            # the tied end
            k.grid(lambda u, v: (l / 2 - .025 + v * .085, (u - .5) * (.16 + .1 * v) * (1 - .5 * np.sin(v * 3)), .05 + .03 * np.sin(u * 9 + sd) * v - .02 * v), 10, 4, m, thick=.005)
            k.tube([(l / 2 - .0, .05 * math.cos(a), .052 + .03 * math.sin(a)) for a in np.linspace(0, TAU, 10)], .004, Mat("canvas", "#d9d3c2"), 5, detail=True)


@kind("sandbag", 3, {"construction": 4, "street_work": 6, "sidewalk_shop": 1}, "roadwork", stack=False)
def sandbag(k):
    m = Mat("canvas", k.each(["#b9a684", "#c8701f", "#8f8a78"]), .92, wear=0, dirt=.8, var=.2, scale=1.3)
    if k.n == 0:
        sack(k, m, 0, 0, 0, k.u(-10, 10), 3)
    elif k.n == 1:
        sack(k, m, -.02, -.02, 0, 5, 11), sack(k, m, .03, .02, .1, 96, 12)
    else:
        sack(k, m, -.16, 0, 0, 86, 21), sack(k, m, .16, .01, 0, 95, 22), sack(k, m, 0, 0, .105, 8, 23)


def _cut(P, lim, sg):
    """the part of a polygon beyond x = lim"""
    R = []
    for a, b in zip(P, P[1:] + P[:1]):
        ia, ib = (a[0] - lim) * sg >= 0, (b[0] - lim) * sg >= 0
        if ia:
            R.append(a)
        if ia != ib:
            t = (lim - a[0]) / (b[0] - a[0])
            R.append((lim, a[1] + t * (b[1] - a[1])))
    return R


@kind("barricade", 4, {"street_work": 7, "construction": 5, "sidewalk_shop": 1}, "roadwork")
def barricade(k):
    W = k.each([.62, 1.2, .62, 1.2])
    H = k.each([1.02, .95, 1.02, .95])
    wh, orr = Mat("plastic_grain", "#dcdad2", .4, wear=.5, dirt=.5), Mat("paint", "#dd4a12", .35, wear=.5, dirt=.45)
    leg = [Mat("plastic_grain", "#dcdad2", .5, wear=.5, dirt=.6), Mat("wood", "#b3945f", .8, wear=.5, dirt=.6), Mat("plastic_grain", "#dd4a12", .5, wear=.5, dirt=.6, fade=.2), Mat("galv", "#9da0a0", .5, .9, wear=.5, dirt=.5)][k.n]

    def board(z, h, y, tilt):
        with k.at(0, y, z, rx=tilt):
            k.box((0, 0, 0), (W, .018, h), wh, .003, (4, 1, 1))
            n = int(W / .2)
            s = h * 1.0
            for i in range(-1, n + 1):
                x = -W / 2 + .05 + i * .2 + .02
                p = [(x, -h / 2), (x + .1, -h / 2), (x + .1 + s, h / 2), (x + s, h / 2)]
                q = p
                lo, hi = -W / 2 + .003, W / 2 - .003
                q = _cut(_cut(q, lo, 1), hi, -1)  # stripes end at the board
                if len(q) >= 3:
                    with k.at(0, -.0088, 0, rx=90):
                        k.prism(q, 0, .001, orr, 0)
    spread = .26
    a = math.degrees(math.atan2(spread, H))
    for s in (0, 1):
        with k.at(rz=180 * s):
            for x in (-1, 1):
                k.beam((x * (W / 2 - .06), -spread, 0), (x * (W / 2 - .06), -.012, H), .045 if k.n != 1 else .085, .022 if k.n != 1 else .035, leg, (0, 1, 0), .004)
            for z, h in ((H - .13, .2), (H * .5, .2)) if W < 1 else ((H - .13, .22),):
                y = -spread * (1 - z / H) - .012 - .028
                if s == 0 or k.n != 1:
                    board(z, h, y, -a)
            k.beam((-(W / 2 - .06), -spread * .8, .19), (W / 2 - .06, -spread * .8, .19), .04, .02, leg, bev=.003)
    if k.n in (0, 3):  # amber lamp
        k.beam((W * .32, 0, H - .16), (W * .32, 0, H + .03), .03, .004, Mat("steel", "#8f9190", .5), (0, 1, 0), .001)
        with k.at(W * .32, 0, H + .01):
            k.box((0, 0, .06), (.11, .065, .12), Mat("plastic", "#e0a51c", .45, wear=.4, dirt=.5), .012)
            with k.at(0, 0, .19, rx=90):
                k.lathe(fillet([(0, -.035), (.07, -.03), (.088, -.012), (.088, .012), (.07, .03), (0, .035)], .01), Mat("ceramic", "#d9820f", .12, wear=0, dirt=.3), 26, least=10)
                k.lathe(fillet([(.086, -.014), (.094, -.014), (.094, .014), (.086, .014)], .003), Mat("plastic", "#1b1b1c"), 26, least=10)
    k.decal("ink_stencil_1", (0, -spread * .5 - .055, H * .5), (0, -1, .25), w=.26, reach=.1) if W < 1 else None


@kind("pizza_box", 4, {"sidewalk_shop": 2, "park": 3, "stoop": 1, "alley": 3, "sidewalk_home": 1}, "litter", stack=True)
def pizza_box(k):
    s, h, t = .41, .045, .0035
    m = Mat("cardboard", "#cbb591" if k.n % 2 else "#d9d3c6", .85, wear=.5, dirt=.4)

    def tray():
        k.box((0, 0, t / 2), (s, s, t), m, 0, (4, 4, 1))
        for i in range(4):
            with k.at(rz=90 * i):
                k.box((0, -s / 2 + t / 2, h / 2), (s, t, h), m, .001, (4, 1, 1), inset=0)

    def lid(lab=True):
        k.box((0, 0, 0), (s + .004, s + .004, t), m, .001, (6, 6, 1), inset=0)
        k.box((0, -s / 2 - .002, -h / 2 + .002), (s, t, h - .006), m, .001, (4, 1, 1), inset=0)
        k.decal("pizza", (0, 0, t / 2), (0, 0, 1), (0, 1, 0), w=s * .985, rough=.8)
    grease = Mat("cardboard", "#8a6a3f", .5)
    if k.n in (0, 1):
        with k.warp(lump(.007, .2, 3 + k.n)):
            tray()
            with k.at(0, 0, h, rx=k.each([-.6, -4]), rz=0):
                lid()
        if k.n == 1:
            with k.at(.03, .02, h + .024, rz=16):
                with k.warp(lump(.006, .2, 9)):
                    tray()
                    with k.at(0, 0, h):
                        lid()
    elif k.n == 2:  # open, two crusts left
        with k.warp(lump(.008, .2, 5)):
            tray()
            with k.at(0, s / 2, h, rx=-104):
                with k.at(0, -s / 2, 0):
                    k.box((0, 0, 0), (s, s, t), m, .001, (6, 6, 1), inset=0)
                    k.box((0, -s / 2, -.02), (s, t, h - .006), m, .001, inset=0)
                    k.decal("pizza", (0, 0, t / 2), (0, 0, 1), (0, 1, 0), w=s * .98)
        k.decal("splat_1", (-.02, -.03, t), (0, 0, 1), w=.26, tint="#a5844f", rough=.4)
        for i in range(3):
            a, x, y = k.u(0, 360), k.u(-.09, .09), k.u(-.09, .09)
            with k.at(x, y, .016, rz=a):
                P = [(.13 * math.sin(q), .13 * math.cos(q) - .12, 0) for q in np.linspace(-.42, .42, 6)]
                with k.warp(lump(.006, .02, i)):
                    k.tube(P, [.006, .011, .012, .0115, .012, .006], Mat("leather", k.pick("#b5803f #a06a30"), .75, wear=.3, dirt=.1, scale=.4), 8, flat=.85)
        crumple(k, (.13, -.12, .03), .032, "#ece9e2")
    else:  # jammed into a fold
        with k.at():
            for i, a in enumerate((58, 118)):
                with k.at(0, (i - .5) * .02 + .0, .008, rx=a):
                    with k.warp(lump(.012, .13, 7 + i)):
                        with k.at(0, s / 4 * 1.0, 0):
                            k.box((0, 0, 0), (s, s / 2, t), m, .001, (8, 5, 1), inset=0)
                            k.box((0, s / 4 - .002, h / 2 * (1 if i else -1)), (s, t, h), m, .001, (6, 1, 1), inset=0)
            k.touch((0, 0, .1), .3, .2, dirt=True)


@kind("bottles", 4, {"stoop": 1, "alley": 3, "park": 2, "kerb_bulk": 1, "sidewalk_home": 1, "bus_stop": 1}, "litter")
def bottles(k):
    g = ["#0f180c", "#1c0e05", "#14260f", "#1b2629"]
    if k.n == 0:
        bottle(k, "wine", g[0], "wine_0", cap="#7a1f24", x=-.05, y=.02), bottle(k, "wine", g[2], "wine_3", x=.045, y=-.01, rz=30), bottle(k, "beer", g[1], "wine_4", x=.0, y=-.1, rz=-15)
    elif k.n == 1:  # in a brown bag
        bottle(k, "spirit", g[3], "wine_1", cap="#1d1d1f")
        m = Mat("paper", "#9a7a50", .9, wear=.4, dirt=.4)
        sd = k.seed % 999

        def bagf(u, v):
            a = u * TAU
            neck = np.clip((v - .72) / .2, 0, 1)
            n = np.abs(vnoise(np.column_stack([np.cos(a) * 2, np.sin(a) * 2, v * 4]), .8, sd, 2) * 2 - 1)
            r = .0485 + .02 * n * (.4 + v) + .004 * np.sin(a * 6 + 7 * v) ** 2 - neck * (.02 - .012 * n) + .016 * np.clip(v - .92, 0, 1) * 12
            return r * np.cos(a), r * np.sin(a), .002 + v * .235 + .008 * np.sin(a * 7) * (v > .97)
        k.grid(bagf, 30, 12, m, closed_u=True, thick=.001, sharp=35)
    elif k.n == 2:  # three on their side
        bottle(k, "beer", g[1], "wine_5", x=-.06, y=.0, lie=20), bottle(k, "beer", g[1], "wine_5", x=.03, y=-.03, lie=-35), bottle(k, "beer", g[1], "wine_5", x=.12, y=.09, rz=40)
    else:  # smashed
        m = Mat("ceramic", g[2], .05, wear=0, dirt=.1, dust=.1)
        ph = np.random.default_rng(k.seed).uniform(.01, .07, 18)
        k.grid(lambda u, v: (.037 * np.cos(u * TAU), .037 * np.sin(u * TAU), v * np.interp(u, np.linspace(0, 1, 18), np.r_[ph[:-1], ph[0]])), 34, 3, m, closed_u=True, thick=.003, sharp=30)
        k.lathe([(0, .012), (.034, .001)], m, 16)
        for i in range(34 if k.lod == 0 else 12):
            r, a, s = .03 + abs(k.r.normal(0, .11)), k.u(0, TAU), k.u(.004, .02)
            with k.at(r * math.cos(a), r * math.sin(a), .0015, rx=k.u(-12, 12), ry=k.u(-12, 12), rz=k.u(0, 360)):
                k.prism([(s * q * math.cos(b), s * q * math.sin(b)) for q, b in zip(k.r.uniform(.4, 1.2, 4), (0, 1.5, 3.1, 4.6))], 0, .0028, m, 0)


@kind("newspaper", 4, {"driveway": 3, "stoop": 4, "sidewalk_shop": 2, "bus_stop": 2, "sidewalk_home": 2}, "paper", far=False)
def newspaper(k):
    n0, n1 = Mat(label="news_0", rough=.9, dirt=.25, wear=0), Mat(label="news_1", rough=.9, dirt=.25, wear=0)
    if k.n == 0:  # folded once, slightly fanned
        for i in range(4):
            sd = i * 7
            with k.at(k.u(-.004, .004), k.u(-.004, .004), .003 + i * .005, rz=k.u(-2, 2)):
                k.grid(lambda u, v: ((u - .5) * .3, (v - .5) * .38, .004 * np.sin(u * 3 + sd) + (.02 + .004 * i) * np.clip(u - .72, 0, 1) ** 2 * 6 * (i > 1) * v), 8, 6, n0 if i == 3 else n1, thick=.003)
    elif k.n in (1, 3):  # rolled for throwing, in a plastic sleeve or with a rubber band
        with k.at(0, 0, .034, rz=k.u(-40, 40)):
            for i, r in enumerate((.032, .026, .019, .012)):
                k.grid(lambda u, v: ((v - .5) * (.3 - i * .004) + .003 * i, r * np.cos(u * TAU * .97) * (1 + .08 * np.sin(u * 9)), r * np.sin(u * TAU * .97)), 22, 2, n0 if i == 0 else n1, thick=.0012, uvfn=lambda u, v: (v, u), sharp=70)
            if k.n == 1:
                k.tube([(.02 + .004 * math.sin(a), .0335 * math.cos(a), .0335 * math.sin(a)) for a in np.linspace(0, TAU, 16, endpoint=False)], .0016, Mat("rubber", "#a5662f", .6), 5, closed=True, up=(1, 0, 0))
            else:  # in its blue plastic sleeve, the end twisted shut
                sd = k.seed % 999

                def sleeve(u, v):
                    a = u * TAU + v * .6
                    e = np.column_stack([np.cos(a), np.sin(a), v * 5])
                    w = np.interp(v, [0, .04, .1, .62, .72, .8, .9, 1], [.1, .75, 1, 1, .7, .32, .45, .75])
                    r = .036 * w * (1 + .16 * (np.abs(vnoise(e, .5, sd, 2) * 2 - 1) - .3) + .25 * np.clip(v - .68, 0, 1) * 3 * np.sin(a * 7))
                    z = r * np.sin(a)
                    return -.17 + v * .5, r * np.cos(a) * np.where(v > .8, 1.5, 1), np.where(v > .74, z * .5 - .034 * np.clip((v - .74) / .14, 0, 1) + .008, z)
                k.grid(sleeve, 30, 24, Mat("film", "#3568a5", .22, wear=0, dirt=.15, scale=.6, cut=True), closed_u=True)
    else:  # come apart in the wind
        for i, (x, y, rz, sd) in enumerate(((-.12, .05, 20, 1), (.17, -.06, -35, 5), (.02, .2, 80, 9))):
            with k.at(x, y, .002 + .003 * i, rz=rz):
                k.grid(lambda u, v: ((u - .5) * .58, (v - .5) * .38, np.maximum(.002, .05 * vnoise(np.column_stack([u, v, 0 * u]), .45, sd, 2) ** 2 + .05 * np.exp(-((u - .5) / .04) ** 2) * v * (i == 1) + .06 * np.clip(u - .8, 0, 1) * (i == 0) * 5 * v ** 2)), 14, 9,
                       n0 if i == 0 else n1, thick=.0008, uvfn=lambda u, v: (np.abs(u * 2 - 1), v))


@kind("flyers", 4, {"sidewalk_shop": 3, "bus_stop": 3, "stoop": 2, "alley": 1, "sidewalk_home": 1}, "litter", far=False)
def flyers(k):
    n = k.each([1, 3, 1, 2])
    for i in range(n):
        sd = k.seed % 777 + i
        lab = Mat(label=f"flyer_{(k.n + i * 2) % 5}", rough=.8, wear=0, dirt=.35, cut=True)
        if k.n == 2 or (k.n == 3 and i):  # screwed up and opened again
            f = lambda u, v: ((u - .5) * .17, (v - .5) * .2, .002 + .06 * np.abs(vnoise(np.column_stack([u, v, 0 * u]), .34, sd, 2) * 2 - 1))
        else:
            f = lambda u, v: ((u - .5) * .216, (v - .5) * .28, .001 + .03 * np.clip(np.abs(u - .5) * 2 - .5, 0, 1) ** 2 * (1 + np.sin(sd)) + .02 * np.clip(v - .7, 0, 1) * (sd % 2) * 2 + .002 * np.sin(u * 7 + v * 5))
        with k.at(k.u(-.16, .16) * (n > 1), k.u(-.14, .14) * (n > 1), .0012 * i, rz=k.u(0, 360) if n > 1 else k.u(-20, 20)):
            k.grid(f, 9, 9, lab)


@kind("recycling_crate", 4, {"kerb_bulk": 3, "driveway": 3, "stoop": 1, "alley": 2, "sidewalk_home": 2}, "rubbish")
def recycling_crate(k):
    m = Mat("plastic_grain", k.each(["#28588f", "#2f6b46", "#28588f", "#8a8d8f"]), .5, wear=.5, dirt=.55, fade=.3)
    W, D, H = .52, .38, .31
    e = lambda w, d, z: np.column_stack([rrect(w, d, .045, 3), np.full(16, z)])
    k.loft([e(W - .1, D - .1, 0), e(W - .075, D - .075, .006), e(W - .03, D - .03, H - .05), e(W - .028, D - .028, H - .035), e(W, D, H - .032), e(W + .004, D + .004, H - .02), e(W + .004, D + .004, H - .002), e(W, D, H),
            e(W - .034, D - .034, H - .003), e(W - .036, D - .036, H - .05), e(W - .085, D - .085, .008)], m, sharp=40)
    for x in (-1, 1):
        k.tube(fillet([(x * (W / 2 - .02), -.07, H - .045), (x * (W / 2 + .018), -.065, H - .05), (x * (W / 2 + .018), .065, H - .05), (x * (W / 2 - .02), .07, H - .045)], .015), .008, m, 7)
    for y in (-1, 1):
        for i in range(5):
            with k.at((i - 2) * .085, y * (D / 2 - .031), H * .42, rx=y * -5.5):
                k.box((0, 0, 0), (.012, .008, H * .66), m, .002, detail=True)
    k.decal("stick_9" if k.n % 2 else "stick_11", (0, -D / 2 + .03, H * .5), (0, -1, 0), w=.1, reach=.06)
    if k.n == 3:  # empty, tipped by the wind: only leaves in it
        for i in range(4):
            k.decal(f"leaf_{i}", (k.u(-.15, .15), k.u(-.1, .1), .01), (0, 0, 1), rot=k.u(0, 360), w=.07, flat=True, curl=.01, nu=3)
        return
    if k.n == 0:
        for i in range(5):
            with k.at(-.16 + .075 * i, k.u(-.06, .06), .12 + k.u(0, .05), rx=k.u(-30, 30), ry=k.u(-22, 22)):
                bottle(k, ["wine", "beer", "wine", "beer", "wine"][i], ["#0f180c", "#1c0e05", "#14260f", "#1c0e05", "#c9cfc4"][i], f"wine_{i}")
        with k.at(.14, -.06, .24, rx=80, rz=40):
            can(k, "can_2")
        with k.at(-.04, .08, .3, rx=70, rz=100):
            can(k, "can_5", crush=.4)
    elif k.n == 1:  # flattened cardboard and paper
        for i in range(5):
            with k.at(k.u(-.03, .03), -.09 + i * .035, .02, rx=k.u(-7, -2), ry=k.u(-5, 5)):
                with k.warp(lump(.01, .2, i)):
                    k.box((0, 0, k.u(.2, .27)), (k.u(.32, .43), .006, k.u(.38, .5)), Mat("cardboard", k.pick(CARD), wear=.6, dirt=.4), .001, (4, 1, 4), inset=0)
        with k.at(-.02, -.12, .15, rx=-9):
            k.box((0, 0, .08), (.2, .055, .27), Mat("paper", "#e6e2d6", .6), .002)
            k.decal("pack_1", (0, -.0276, .08), (0, -1, 0), w=.2, h=.27, rough=.4, reach=.006)
    else:
        for i in range(10):
            can(k, f"can_{i % 8}", k.u(-.17, .17), k.u(-.1, .1), .14 + .013 * i, rx=k.u(60, 120), rz=k.u(0, 360), crush=k.pick([0, 0, .35, .5]))
        crumple(k, (.1, .06, .25), .07), crumple(k, (-.13, -.02, .24), .06, "#e6e2d8")
        with k.at(-.05, .06, .22, rz=20, ry=12):
            k.box((0, 0, .06), (.19, .06, .27), Mat("paper", "#e6e2d6", .6), .002)
            k.decal("pack_3", (0, -.0302, .06), (0, -1, 0), w=.19, h=.27, rough=.4, reach=.006)


@kind("pallet", 4, {"construction": 5, "alley": 4, "loading_dock": 6, "sidewalk_shop": 1}, "crates", stack=True)
def pallet(k):
    w = Mat("wood_grey" if k.n != 1 else "wood", k.each(["#8f8474", "#b3925f", "#857a6a", "#7a7062"]), .92, wear=.6, dirt=.6, var=.09)

    def one(z, broken=False, seed=0):
        r = np.random.default_rng(seed)
        with k.at(0, 0, z, rz=r.uniform(-1.5, 1.5)):
            for x in (-.585, 0, .585):
                k.box((x, 0, .065), (.038, 1.0, .09), w, .003, grain=1)
            for z2, n in ((.119, 7), (.0095, 3)):
                for i in range(n):
                    y = (i / (n - 1) - .5) * .91
                    ww = r.uniform(.085, .1)
                    if broken and z2 > .1 and i in (2, 5):
                        if i == 2:
                            with k.at(-.35, y, z2, rz=r.uniform(-2, 2)):
                                k.box((0, 0, 0), (.52, ww, .017), w, .002, grain=0)
                            for q in range(4):
                                k.beam((-.1, y + (q - 1.5) * .022, z2), (-.03 + r.uniform(-.02, .05), y + (q - 1.5) * .022 + r.uniform(-.005, .005), z2 + r.uniform(-.01, .004)), .016, .008, w, bev=0, detail=True)
                        continue
                    with k.at(r.uniform(-.006, .006), y, z2, rz=r.uniform(-.5, .5)):
                        k.box((0, 0, 0), (1.21, ww, .017), w, .002, (3, 1, 1), grain=0)
                        if z2 > .1:
                            for x in (-.585, 0, .585):
                                for s in (-1, 1):
                                    k.lathe([(.004, 0), (.003, .0012), (0, .0013)], Mat("rust"), 5, c=(x + r.uniform(-.006, .006), s * .025, .0085), detail=True)
    if k.n == 3:
        for i in range(3):
            one(i * .13, False, i + 5)
    else:
        one(0, k.n == 2, k.n)
    k.decal("ink_cert", (0, -.5, .068), (0, -1, 0), w=.07, tint="#6b4a3a") if k.n < 2 else None


@kind("soda_cans", 4, {"park": 3, "bus_stop": 3, "alley": 2, "sidewalk_shop": 2, "parking_lot": 2}, "litter", far=False)
def soda_cans(k):
    if k.n == 0:
        can(k, "can_0", rz=k.u(0, 90))
    elif k.n == 1:
        can(k, "can_3", 0, 0, .031, rx=90, rz=k.u(0, 90), crush=.45)
    elif k.n == 2:
        can(k, "can_1", -.05, 0, rz=30), can(k, "can_1", .035, .02, rz=100), can(k, "can_1", .03, -.09, .033, rx=90, rz=35)
    else:  # trodden flat
        with k.at(0, 0, .0, rz=k.u(0, 360), s_=(1, 1, .16)):
            can(k, "can_6", 0, 0, .033, rx=90, crush=.3)
        k.decal("splat_4", (.05, .02, 0), (0, 0, 1), w=.13, tint="#4a3426", rough=.3, detail=True)


@kind("monobloc_chair", 4, {"sidewalk_shop": 2, "yard": 3, "kerb_bulk": 3, "alley": 2, "stoop": 1}, "furniture", stack=True)
def monobloc_chair(k):
    m = Mat("plastic_grain", k.each(["#dedcd4", "#2f5f46", "#d9d4c2", "#8a5a3a"]), .42, wear=.4, dirt=k.each([.5, .5, .9, .5]), fade=.2)

    def chair():
        k.grid(lambda u, v: ((u - .5) * (.46 - .05 * v) * (1 + .0 * v), -.24 + v * .44, .425 - .02 * np.sin(u * math.pi) * np.sin(v * 2.6) - .035 * np.clip((.14 - v) / .14, 0, 1) ** 2 + .012 * v), 14, 14, m, thick=.005,
               keep=lambda u, v: ~((np.abs(u - .5) < .3) & (v > .3) & (v < .86) & (np.floor(v * 14) % 2 == 0)))

        def back(u, v):
            a = (u - .5) * 1.9
            r = .235 + .015 * v
            top = .40 + .02 * np.cos(a * 1.4)
            return r * np.sin(a), .2 + .10 * v * 1.0 - .075 + .17 * (np.cos(a) - .55) * 1.0, .43 + v * top
        k.grid(back, 16, 10, m, thick=.005, keep=lambda u, v: ~((np.abs(u - .5) < .36) & (v > .16) & (v < .8) & (np.floor(u * 16) % 2 == 1)))
        for x in (-1, 1):
            P = spline([(x * .2, .19, .73), (x * .255, .06, .675), (x * .275, -.12, .655), (x * .27, -.225, .63), (x * .262, -.262, .52), (x * .262, -.268, .42)], 4)
            k.tube(P, .024, m, 8, flat=.42, up=(0, 0, 1))
            for (a, b, w) in (((x * .262, -.268, .43), (x * .285, -.3, 0), .024), ((x * .19, .21, .44), (x * .235, .33, 0), .024)):
                a, b = np.array(a), np.array(b)
                d = np.array([x * .7, -.7 if a[1] < 0 else .7, 0])
                t = np.array([-d[1], d[0], 0])
                R = [[p + d * q * .6, p + t * q + d * 0 - d * .1 * q, p + t * q * .8 - d * q * .3, p + d * q * .28, p - t * q * .8 - d * q * .3, p - t * q - d * .1 * q] for p, q in ((a, w * 1.5), ((a + b) / 2, w * 1.15), (b, w * .85))]
                k.loft(R, m, sharp=30)
            k.beam((x * .2, .2, .44), (x * .262, -.26, .43), .035, .012, m, bev=.003)
    if k.n == 2:
        with k.at(0, 0, 0, rx=96, rz=25):
            chair()
    else:
        chair()
        if k.n == 3:
            with k.at(0, .02, .085):
                chair()


@kind("cinder_block", 4, {"construction": 4, "alley": 3, "yard": 2, "driveway": 2, "sidewalk_shop": 1}, "building material", stack=True)
def cinder_block(k):
    c = Mat("concrete", k.pick("#a5a198 #989389 #b0aba0"), .97, wear=.6, dirt=.55, var=.08, scale=.7)

    def block(x, y, z, rz, broken=False):
        with k.at(x, y, z, rz=rz):
            o = [(-.195, -.095), (.195, -.095), (.195, -.03), (.188, -.022), (.188, .022), (.195, .03), (.195, .095), (-.195, .095), (-.195, .03), (-.188, .022), (-.188, -.022), (-.195, -.03)]
            h = [rrect(.14, .125, .015, 2, s * .088, 0) for s in (-1, 1)]
            if broken:
                o = [(-.195, -.095), (.06, -.095), (.075, -.07), (.068, -.062), (.02, -.0625), (.013, -.045), (.012, .045), (.02, .0625), (.09, .063), (.1, .075), (.115, .095), (-.195, .095), (-.195, .03), (-.188, .022), (-.188, -.022), (-.195, -.03)]
                h = h[:1]
            with k.warp(lump(.0025, .035, int(abs(x * 100)) + 1)):
                k.prism(o, 0, .19, c, .004, holes=h)
    if k.n == 0:
        block(0, 0, 0, k.u(-10, 10))
    elif k.n == 1:
        block(0, 0, 0, 3), block(.02, .01, .191, 12)
    elif k.n == 2:
        block(-.05, 0, 0, 8, True)
        for i in range(12):
            s = k.u(.008, .04)
            with k.at(k.u(.05, .3), k.u(-.13, .13), s * .3, k.u(0, 360), k.u(0, 360)):
                with k.warp(lump(s * .5, s * .8, i)):
                    k.box((0, 0, 0), (s, s * .8, s * .7), c, .002, (2, 2, 2), inset=0)
    else:  # bricks
        b = Mat("terracotta", "#8f4a34", .95, wear=.25, dirt=.6, var=.1, scale=.5)
        z = 0
        for lay in range(3):
            for i in range(4 if lay < 2 else 2):
                q = i % 2
                x, y = ((i // 2 - .5) * .208, (q - .5) * .1) if lay % 2 == 0 else ((q - .5) * .1 * 1.02 + (i // 2 - .5) * .205, 0)
                with k.at(x + k.u(-.006, .006), y + k.u(-.006, .006), z, rz=(0 if lay % 2 == 0 else 90) + k.u(-3, 3)):
                    with k.warp(lump(.002, .03, i + lay * 7)):
                        k.prism([(-.1, -.046), (.1, -.046), (.1, .046), (-.1, .046)], 0, .057, b.but(tint=lin("#8f4a34") * k.u(.7, 1.25)), .003, holes=[rrect(.028, .028, .013, 3, s * .06, 0) for s in (-1, 0, 1)])
            z += .058


@kind("grocery_bag", 4, {"stoop": 5, "sidewalk_home": 2, "bus_stop": 1, "sidewalk_shop": 1}, "deliveries")
def grocery_bag(k):
    n = k.each([1, 2, 1, 1])
    for j in range(n):
        w, d, h = .3, .17, k.each([.37, .36, .3, .34])
        m = Mat("paper", k.pick("#b08a5c #a88456"), .85, wear=.4, dirt=.25, var=.04)
        sd = k.seed % 999 + j
        with k.at((j - (n - 1) / 2) * .34, k.u(-.03, .03), 0, rz=k.u(-12, 12)):
            def side(P):
                t = np.clip(P[:, 2] / h, 0, 1)
                Q = P.copy()
                Q[:, 1] += np.sign(P[:, 1]) * .02 * np.sin(t * math.pi) * (1 - (P[:, 0] / w * 2) ** 2) * (np.abs(P[:, 1]) > d * .4)
                Q[:, 0] -= np.sign(P[:, 0]) * .03 * t ** 1.5 * np.exp(-(P[:, 1] / .03) ** 2) * (np.abs(P[:, 0]) > w * .45)  # gusset
                return Q + vnoise3(P, .11, sd, 2) * .016 * t[:, None]
            with k.warp(side):
                t = .0012
                for s in (-1, 1):
                    k.box((0, s * d / 2, h / 2), (w, t, h), m, 0, (7, 1, 8), inset=0, grain=2), k.box((s * w / 2, 0, h / 2), (t, d, h), m, 0, (1, 6, 8), inset=0, grain=2)
                    k.tube(spline([(-.05, s * (d / 2 - .003), h - .05), (-.047, s * (d / 2 - .003), h + .035), (0, s * (d / 2 - .008), h + .06), (.047, s * (d / 2 - .003), h + .035), (.05, s * (d / 2 - .003), h - .05)], 4), .0025, m.but(tint=m.tint * .9), 5)
                    k.box((0, s * (d / 2 - .002), h - .035), (.15, .002, .045), m, 0, detail=True)
                k.box((0, 0, .002), (w, d, .003), m, 0)
            if j == 0:
                k.decal(f"receipt_{k.n % 2}", (.05, -d / 2 - .02, h - .06), (0, -1, 0), w=.066, h=.125, rot=k.u(-8, 8), reach=.06, rough=.9)
            top = h - .06
            if (k.n + j) % 2 == 0:  # bread and leaves
                P = spline([(-.05, .02, .12), (-.07, .015, h), (-.1, .01, h + .17)], 4)
                with k.warp(lump(.006, .04, 2)):
                    k.tube(P, np.r_[np.full(len(P) - 2, .031), .026, .012], Mat("leather", "#b5793a", .75, wear=.4, dirt=0, scale=.5), 10, flat=.85)
                for q in (3, 4, 5, 6, 7):  # slashes in the crust
                    a, b = P[q] + [-.018, -.0245, -.004], P[q] + [.016, -.0245, .016]
                    k.tube([a, (a + b) / 2 + [0, -.004, 0], b], [.001, .0055, .001], Mat("paper", "#e6c48a", .9, wear=0, dirt=0), 6, flat=.6, up=(0, 1, 0), detail=True)
                g = Mat("leaf", "#ffffff", .5, wear=0, dirt=0, dust=0)
                for i in range(16):
                    a = i * 2.4
                    leaf(k, (.06 + .02 * math.cos(a), .0 + .02 * math.sin(a), top - .06), (math.cos(a) * .45, math.sin(a) * .3, 1), k.u(.12, .2), .06, g, curl=.25, tint=lin(k.pick("#4f7f34 #6f9a45 #3f6a2c")))
                k.box((.06, .03, top - .05), (.07, .05, .18), Mat("paper", "#dcd8cc"), .003)
            else:
                with k.at(-.07, .0, top - .13, rz=8):
                    k.box((0, 0, .1), (.13, .055, .26), Mat("paper", "#e2ddd0", .5), .002)
                    k.decal(f"pack_{(k.n + 2) % 5}", (0, -.0276, .1), (0, -1, 0), w=.13, h=.25, rough=.35, reach=.006)
                with k.at(.07, .02, top - .1):
                    bottle(k, "wine", "#0f180c", "wine_4", cap="#1d1d1f")
                crumple(k, (.0, -.02, top - .02), .05, "#dcd8cc")


@kind("cigarette_ends", 3, {"sidewalk_shop": 10, "bus_stop": 10, "cafe": 2, "alley": 3, "office_lobby": 2, "sidewalk_home": 4, "parking_lot": 2}, "litter", far=False)
def cigarette_ends(k):
    for i in range(k.each([5, 9, 7])):
        with k.at(k.r.normal(0, .07), k.r.normal(0, .07), .0035, rz=k.u(0, 360)):
            L = k.u(.024, .036)
            sq = k.u(.6, 1)
            k.tube([(0, 0, 0), (.02, 0, 0)], .0037, Mat("paper", "#b8843f" if k.chance(.7) else "#dcd8cd", .8, wear=0, dirt=.3), 7, flat=sq)
            k.tube([(.0201, 0, 0), (L * .9, k.u(-.002, .002), 0), (L, k.u(-.002, .002), -.0005)], [.0037, .0036, .0024], Mat("paper", "#dedad0", .8, wear=0, dirt=.5), 7, flat=sq)
            k.tube([(L - .0002, 0, 0), (L + .002, 0, -.0005)], [.0024, .001], Mat("soil", "#1c1a18", dirt=0), 6, detail=True)
    if k.n == 1:
        with k.at(.06, -.05, .003, rz=30):
            k.box((0, 0, .001), (.055, .09, .004), Mat("paper", "#a83228", .4, wear=.8), .001), k.box((0, .028, .0035), (.055, .03, .002), Mat("paper", "#e4e0d6", .4), .0005)
    if k.n == 2:
        for i in range(3):
            k.beam((k.u(-.06, .06), k.u(-.06, .06), .001), (k.u(-.06, .06), k.u(-.06, .06), .001), .002, .002, Mat("wood", "#c9ab78", dirt=.1), bev=0)
