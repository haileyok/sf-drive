"""Display windows of the department stores round Union Square (o_farrell_store.py, city_of_paris.py, post_powell_store.py), in place of blocks.store:
between granite piers on a low stall riser, clear glass 2.9 m high in a thin bronze frame and behind it a shallow box, 1.4 m deep, with a floor of oak or
stone, a painted back wall and a ceiling whose lit panel shows the goods at night (ceiling_glow: landmarks_glow.py gives it its light). No
mannequins: goods on plinths and tables, bags, shoes, bottles, folded stacks, clothes on a brass rail, a vase of branches. Over the box a bronze
band and the store's own windows of its first floor. Every third bay a door in the store's own glass. Over each bay a canvas awning with its valance on brass arms; on the band over the doors the store's name in lit
letters (invented, or a street's)."""
import math
import random

from blocks import *  # noqa
from classic import glass_wall

GLASS = lambda: plain("store_vitrine_glass", "#ffffff", .03, 0)            # ends in glass: real glass in the engine
OAK = lambda: plain("store_display_oak", "#ffffff", .45, 0)
PANEL = lambda: plain("store_display_panel", "#ffffff", .75, 0)
CEIL = lambda: plain("store_ceiling_glow", "#f2eee6", .5, 0, "#fff1dc", 3.0)
GOODS = lambda: plain("store_goods", "#ffffff", .5, 0)
GLOSS = lambda: plain("store_goods_gloss", "#ffffff", .18, 0)
CLOTH = lambda: plain("store_cloth", "#ffffff", .9, 0, double=True)
BRASS = lambda: plain("store_brass", "#a8854f", .3, 1.0)
CANVAS = lambda: plain("store_awning", "#ffffff", .85, 0, double=True)
NAME = lambda: plain("store_name_glow", "#f1e8d6", .4, 0, "#fff3dc", 4.0)

WALLS = [(.78, .74, .66), (.52, .55, .54), (.28, .26, .25), (.66, .58, .50), (.84, .82, .78), (.36, .40, .44)]
COLOURS = [(.62, .08, .07), (.06, .09, .2), (.72, .66, .52), (.1, .1, .1), (.42, .3, .18), (.8, .78, .74), (.16, .3, .22), (.55, .42, .5),
           (.85, .62, .18), (.3, .33, .38)]


def vitrine(B, w, u0, u1, z0, z1, look):
    """the shop floor of one side from u0 to u1, its pavement at z0, the head of its glass band at z1. look: bay (m), tint (granite),
    canvas (the awning's colour), name, seed"""
    r = random.Random(look["seed"] * 7919 + round(w.P(0, 0)[0] * 10))
    n = max(1, round((u1 - u0) / look.get("bay", 5.6)))
    p, pier = (u1 - u0) / n, .8
    doors = {j for j in range(n) if j % 3 == 1} if n >= 3 else {n // 2}
    named = min(doors, key=lambda j: abs(j - (n - 1) / 2))                 # the name over the door nearest the middle of the side
    for j in range(n):
        a, b = u0 + p * j + pier / 2, u0 + p * (j + 1) - pier / 2
        if b - a < 1.2:
            continue
        if j in doors:
            k = max(1, round((b - a) / 1.6))
            glass_wall(B, w, GLASS_HALL, a, b, z0 + .1, z1 - .6, k, M.alu, col("#2f3233"), doors={k // 2} if k >= 2 else {0}, rails=(z0 + 2.9,),
                       key=j, d=-.35, bar=.06, deep=.12, L=b - a, fine=B.fine)
            with B.paint(look["tint"], 0):
                w.reveal(a, b, z0 + .1, z1 - .6, 0.0, -.35, M.granite, "LRT")
            if look.get("name") and j == named and b - a > 2.5:
                text = look["name"]
                ht = .34
                W = min(b - a + pier * .6, len(text) * ht * .78)
                with B.paint((1, 1, 1), 0):
                    letters(B, w, text, (a + b) / 2 - W / 2, z1 - .47, ht, .08, .13, NAME(), BRASS(), width=W, side_tint=(.6, .5, .34))
        else:
            box(B, w, a, b, z0, min(z1 - .6, z0 + 3.45), look, r)
            if z1 - .6 > z0 + 4.4:                                      # over the box a bronze band, then the store's own windows
                with B.paint((.2, .16, .11), .02):
                    w.slab(a, b, z0 + 3.45, z0 + 3.95, -.1, 0.0, BRASS(), "FTB")
                with B.paint(look["tint"], 0):
                    w.reveal(a, b, z0 + 3.95, z1 - .6, 0.0, -.3, M.granite, "LRTB")
                k = max(1, round((b - a) / 1.6))
                glass_wall(B, w, GLASS_HALL, a, b, z0 + 3.95, z1 - .6, k, M.alu, col("#2f3233"), key=j + 50, d=-.3, bar=.05, deep=.1, L=b - a, fine=B.fine)
        awning(B, w, a - .15, b + .15, min(z1 - .62, z0 + 3.9), look)
    with B.paint(look["tint"], .02):
        for j in range(n + 1):
            u = u0 + p * j
            w.slab(max(u0, u - pier / 2), min(u1, u + pier / 2), z0, z1, 0.0, .06, M.granite, "FLR")
        w.slab(u0, u1, z1 - .6, z1, 0.0, .08, M.granite, "FTB")


def box(B, w, a, b, z0, zt, look, r):
    """one display window: riser, glass, the box behind and what stands in it"""
    zf, D = z0 + .55, 1.4
    g = -.12
    with B.paint(look["tint"], .02):
        w.slab(a, b, z0, zf, g, 0.0, M.granite, "FT")                    # the stall riser
        w.reveal(a, b, zf, zt, 0.0, g, M.granite, "LRT")
    with B.paint((1, 1, 1), 0):
        w.rect(a, b, zf, zt, GLASS(), g)
    with B.paint((.24, .19, .13), 0):                                    # bronze frame round the glass
        for u0_, u1_, c0, c1 in ((a, a + .05, zf, zt), (b - .05, b, zf, zt), (a, b, zf, zf + .05), (a, b, zt - .05, zt)):
            w.slab(u0_, u1_, c0, c1, g - .02, g + .015, BRASS(), "FLRTB")
    d0, d1 = g - .03, g - D
    with B.paint(r.choice(((.62, .5, .36), (.5, .38, .26), (.82, .8, .76), (.3, .29, .28))), .02):
        w.reveal(a, b, zf, zt, d0, d1, OAK(), "B")
    wall = r.choice(WALLS)
    with B.paint(wall, .01):
        w.rect(a, b, zf, zt, PANEL(), d1)
        w.reveal(a, b, zf, zt, d0, d1, PANEL(), "LR")
    with B.paint((.86, .85, .82), 0):
        w.reveal(a, b, zf, zt, d0, d1, PANEL(), "T")
    with B.paint((1, 1, 1), 0):
        w.slab(a + .2, b - .2, zt - .04, zt - .005, d1 + .45, d0 - .2, CEIL(), "B")
    if r.random() < .5:                                                  # a drape of cloth hung over the back wall
        with B.paint(r.choice(COLOURS), .03):
            for i in range(int((b - a - .3) / .25)):
                u = a + .15 + i * .25
                w.slab(u, u + .25, zf + .02, zt - .08, d1 + .02, d1 + .06 + .05 * (i % 2), CLOTH(), "FLR")
    m = (a + b) / 2
    pair = ((a + .2, m - .05), (m + .05, b - .2)) if b - a > 3.2 else ((a + .25, b - .25),)
    for x0, x1 in pair:
        r.choice((plinths, plinths, rail, table, vase))(B, w, x0, x1, zf, zt, d0 - .15, d1 + .15, r)


def plinths(B, w, a, b, zf, zt, front, back, r):
    """plinths of three heights, on each a bag, a pair of shoes or bottles"""
    k = max(2, int((b - a) / .9))
    white = r.random() < .6
    for i in range(k):
        c = a + (b - a) * (i + .5) / k + r.uniform(-.1, .1)
        s = r.uniform(.32, .5)
        h = r.choice((.25, .5, .8, .45))
        dz = r.uniform(back + .1, front - s - .05)
        with B.paint((.9, .89, .86) if white else (.12, .12, .12), 0):
            w.slab(c - s / 2, c + s / 2, zf, zf + h, dz, dz + s, PANEL(), "FLRT")
        top, mid = zf + h, dz + s / 2
        item = r.choice((bag, shoes, bottles))
        item(B, w, c, top, mid, r)


def bag(B, w, c, z, d, r):
    col_ = r.choice(COLOURS)
    sw, sh, sd = r.uniform(.24, .36), r.uniform(.18, .26), r.uniform(.1, .14)
    with B.paint(col_, 0):
        w.slab(c - sw / 2, c + sw / 2, z, z + sh, d - sd / 2, d + sd / 2, GLOSS(), "FLRT")
    with B.paint((col_[0] * .8, col_[1] * .8, col_[2] * .8), 0):          # the handle, an arch of four rods
        q = [w.P(c + sw * x, z + sh + y, d) for x, y in ((-.3, 0), (-.25, .09), (.25, .09), (.3, 0))]
        for p0, p1 in zip(q, q[1:]):
            B.cyl(p0, p1, .007, .007, GLOSS(), 6, False, False)


def shoes(B, w, c, z, d, r):
    col_ = r.choice(COLOURS)
    with B.paint(col_, 0):
        for s in (-.06, .06):
            w.slab(c + s - .04, c + s + .04, z, z + .03, d - .13, d + .13, GLOSS(), "FLRT")
            w.slab(c + s - .04, c + s + .04, z + .03, z + .1, d - .13, d - .02, GLOSS(), "FLRT")
            B.cyl(w.P(c + s, z, d + .1), w.P(c + s, z + .08, d + .1), .008, .008, GLOSS(), 6, False, False)


def bottles(B, w, c, z, d, r):
    for k in range(r.choice((1, 2, 3))):
        x = c + (k - 1) * .09
        h = r.uniform(.12, .26)
        with B.paint(r.choice(((.75, .6, .3), (.2, .25, .3), (.85, .84, .8), (.4, .1, .12))), 0):
            B.cyl(w.P(x, z, d), w.P(x, z + h, d), .035, .035, GLOSS(), 10, False, True)
        with B.paint((.75, .62, .35), 0):
            B.cyl(w.P(x, z + h, d), w.P(x, z + h + .05, d), .015, .015, BRASS(), 8, False, True)


def rail(B, w, a, b, zf, zt, front, back, r):
    """a brass rail on two posts, clothes hung face out, a low stool with a folded scarf"""
    zr = min(zt - .25, zf + 1.85)
    d = (front + back) / 2
    with B.paint((1, 1, 1), 0):
        B.cyl(w.P(a + .1, zr, d), w.P(b - .1, zr, d), .012, .012, BRASS(), 8, True, True)
        for u in (a + .12, b - .12):
            B.cyl(w.P(u, zf, d), w.P(u, zr, d), .012, .012, BRASS(), 8, False, False)
    k = max(2, int((b - a - .3) / .5))
    for i in range(k):
        u = a + .3 + (b - a - .6) * (i + .5) / k
        L = r.uniform(.75, 1.15)
        wd = r.uniform(.38, .5)
        dz = d - .03 + .04 * (i % 2)
        with B.paint((.75, .62, .35), 0):
            B.cyl(w.P(u - wd * .45, zr - .12, dz), w.P(u, zr - .03, dz), .004, .004, BRASS(), 4, False, False)
            B.cyl(w.P(u, zr - .03, dz), w.P(u + wd * .45, zr - .12, dz), .004, .004, BRASS(), 4, False, False)
        with B.paint(r.choice(COLOURS), .02):
            w.slab(u - wd / 2, u + wd / 2, zr - .12 - L, zr - .12, dz - .02, dz + .02, CLOTH(), "FLRTB")


def table(B, w, a, b, zf, zt, front, back, r):
    """a low table with stacks of folded knitwear and a lamp"""
    c, s = (a + b) / 2, min(1.6, b - a - .2)
    d0, d1 = back + .15, front - .1
    with B.paint(r.choice(((.45, .33, .22), (.85, .84, .8), (.15, .14, .13))), 0):
        w.slab(c - s / 2, c + s / 2, zf + .66, zf + .7, d0, d1, OAK(), "FLRTB")
        for u in (c - s / 2 + .05, c + s / 2 - .1):
            w.slab(u, u + .05, zf, zf + .66, d1 - .08, d1 - .03, OAK(), "FLR")
    for i in range(int(s / .36)):
        u = c - s / 2 + .1 + i * .36
        z = zf + .7
        for _ in range(r.randint(2, 5)):
            t = r.uniform(.05, .08)
            with B.paint(r.choice(COLOURS), 0):
                w.slab(u, u + .3, z, z + t, d1 - .4, d1 - .12, CLOTH(), "FLRT")
            z += t


def vase(B, w, a, b, zf, zt, front, back, r):
    """a tall vase of branches before a plinth with one bag"""
    c = a + (b - a) * r.uniform(.3, .4)
    d = (front + back) / 2
    with B.paint(r.choice(((.18, .2, .22), (.85, .84, .8), (.5, .35, .25))), 0):
        B.lathe([(.12, 0), (.17, .25), (.12, .55), (.08, .62), (.09, .66)], GLOSS(), seg=14, c=(*w.P(c, zf, d)[:2], zf))
    with B.paint((.25, .2, .14), 0):
        for k in range(7):
            ang = k * 2.4
            top = w.P(c + .5 * math.cos(ang) * r.uniform(.4, 1), zf + r.uniform(1.4, 1.9), d + .2 * math.sin(ang))
            B.cyl(w.P(c, zf + .6, d), top, .012, .006, GOODS(), 5, False, False)
    plinths(B, w, c + .5, b, zf, zt, front, back, r)


def awning(B, w, a, b, zt, look):
    """a canvas awning: 1.25 m out and 0.75 m down, a valance of 0.28 m, two brass arms under it"""
    out, drop = 1.25, .75
    with B.paint(look["canvas"], .02):
        q = [w.P(a, zt, .1), w.P(b, zt, .1), w.P(b, zt - drop, out), w.P(a, zt - drop, out)]
        B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (b - a, 0), (b - a, 1.46), (0, 1.46)]], CANVAS())
        w.rect(a, b, zt - drop - .28, zt - drop, CANVAS(), out)
    with B.paint((1, 1, 1), 0):
        for u in (a + .2, b - .2):
            B.cyl(w.P(u, zt - drop - .05, .1), w.P(u, zt - drop + .02, out - .03), .012, .012, BRASS(), 6, False, False)
