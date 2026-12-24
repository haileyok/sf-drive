"""The state court building on McAllister Street facing the Civic Center's plaza (1922): a granite palazzo, its two lower floors rusticated with
round-arched openings, the three floors over them behind a giant order of engaged Ionic columns along the middle of the long sides and
pilasters at the ends, a deep cornice, the attic storey with its balustrade.

  tools/b4.sh earl_warren.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the cornice and attic to 26 m over the lowest pavement (19.5 m above the
sea), the low court part 8.5 m. Granite from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP, box as SB

D = block("earl_warren")
S = D.site
PARTS = layered(D, least=80.0, names=["court", "main"])
GRAN, DARKG = col("#cbc7bd"), col("#a9a59b")
BASE_H, ORDER_TOP = 8.6, 21.6
FAN = lambda: plain("earl_warren_fanlight", "#23272a", .12, 0)
HALL = Lobby("earl_warren_rooms_windows", (8.0, 4.3, 9.0), ("oak", "granite"), .9, .4)


def round_arch(u0, u1, z0, z1, n=10):
    r = (u1 - u0) / 2
    zs = z1 - r
    return SP([(u0, z0), (u1, z0)] + [(u0 + r + r * math.cos(math.pi * k / n), zs + r * math.sin(math.pi * k / n)) for k in range(n + 1)])


def base(B, w, z0, z1, bay):
    """rusticated granite: courses with deep joints, an arched opening in each bay with its voussoirs"""
    L = w.L
    with B.paint(DARKG, .03):
        w.rect(0, L, z0, z1, M.granite, 0.0)
        zz = max(z0, 0.0) + 1.0
        while zz < z1 - .8:
            w.slab(-.02, L + .02, zz, zz + .56, 0.0, .1, M.granite, "FTB")
            zz += .64
        w.slab(-.05, L + .05, z0, 1.0, 0.0, .18, M.granite, "FT")
        w.slab(-.08, L + .08, z1 - .5, z1, 0.0, .3, M.granite, "FTB")
    n = max(1, round(L / bay))
    p = L / n
    for j in range(n):
        u = p * (j + .5)
        wd = min(2.6, p * .5)
        a = round_arch(u - wd / 2, u + wd / 2, 1.4, z1 - 1.4)
        t, B.tint = B.tint, (1, 1, 1)
        HALL.pane(B, w, u - wd / 2, u + wd / 2, 1.4, z1 - 1.4 - wd / 2, .115, (0, j // 2), u, 1.4)
        B.tint = t
        with B.paint((1, 1, 1), 0):
            solid(B, w, a.intersection(SB(u - wd, z1 - 1.4 - wd / 2, u + wd, z1)), .11, .12, FAN(), FAN())
        with B.paint(col("#2b2b2a"), 0):
            w.slab(u - wd / 2, u + wd / 2, 4.3, 4.4, .12, .16, M.metal, "FTB")
            w.slab(u - .04, u + .04, 1.4, z1 - 1.4, .12, .16, M.metal, "FLR")
        with B.paint(DARKG, .03):
            solid(B, w, a.buffer(.55, join_style=2).difference(a), .1, .2, M.granite, M.granite)
            w.slab(u - .45, u + .45, z1 - 1.4 - .1, z1 - .5, .1, .32, M.granite, "FBLR")


def order(B, w, z0, z1, bay, columns):
    """the giant order: engaged Ionic columns (or pilasters) on pedestals, a window between each pair on every floor"""
    L = w.L
    stone(B, w, 0, L, z0, z1, bay=bay, storey=(z1 - z0 - .6) / 3, win=(1.7, 2.3), mat=M.ashlar, tint=GRAN, base=.6, cornice=False, deep=.32, hall=HALL)
    n = max(1, round(L / bay))
    p = L / n
    ang = math.degrees(math.atan2(w.n.y, w.n.x)) - 90
    r = .55
    for j in range(n + 1):
        u = min(L - .7, max(.7, p * j))
        col_ = columns(u)
        with B.paint(GRAN, .03):
            w.slab(u - .75, u + .75, z0, z0 + 1.3, 0.0, .7 if col_ else .35, M.ashlar, "FTLR")
            if not col_:
                w.slab(u - .55, u + .55, z0 + 1.3, z1 - .9, 0.0, .28, M.ashlar, "FLR")
                w.slab(u - .65, u + .65, z1 - .9, z1 - .4, 0.0, .36, M.ashlar, "FTBLR")
                continue
            c = w.P(u, 0, .3)
            with B.put(c[0], c[1], ang, 0.0):
                B.column(0.0, 0.0, z0 + 1.3, z1 - z0 - 1.3, r, M.ashlar, seg=16 if B.fine else 10, order="ionic", base=True, taper=.86)
    with B.paint(GRAN, .02):
        for k, zz in enumerate(floors(z0 + .6, z1 - .6, (z1 - z0 - .6) / 3)[1:-1]):
            for j in range(n):                     # a stone balcony rail under the windows of the first order floor
                if k == 0:
                    uu = p * (j + .5)
                    w.slab(uu - 1.2, uu + 1.2, zz + .45, zz + .6, 0.0, .45, M.ashlar, "FTBLR")
                    for q in range(5):
                        b = uu - 1.0 + q * .5
                        w.slab(b - .06, b + .06, zz - .35, zz + .45, .05, .35, M.ashlar, "FLR")
                    w.slab(uu - 1.2, uu + 1.2, zz - .45, zz - .35, 0.0, .45, M.ashlar, "FTBLR")


def entablature(B, w, z0, z1):
    """architrave, frieze, the cornice on modillions, the attic with its balustrade"""
    L = w.L
    with B.paint(GRAN, .02):
        w.rect(0, L, z0, z1, M.ashlar, 0.0)
        w.slab(-.1, L + .1, z0, z0 + .7, 0.0, .5, M.ashlar, "FTB")
        w.slab(-.1, L + .1, z0 + .7, z0 + 1.6, 0.0, .42, M.ashlar, "FB")
        w.slab(-.3, L + .3, z0 + 1.6, z0 + 1.9, 0.0, .7, M.ashlar, "FTB")
        n = int(L / .9)
        for k in range(n + 1):
            u = .2 + k * (L - .4) / max(1, n)
            w.slab(u - .12, u + .12, z0 + 1.9, z0 + 2.3, 0.0, 1.0, M.ashlar, "FBLR")
        w.slab(-.5, L + .5, z0 + 2.3, z0 + 2.75, 0.0, 1.25, M.ashlar, "FTBLR")
        w.slab(-.05, L + .05, z1 - 1.4, z1 - 1.25, 0.0, .3, M.ashlar, "FTB")
        m = int(L / .42)
        for k in range(m):                          # balusters, square and plain at this distance
            u = (k + .5) * L / m
            w.slab(u - .09, u + .09, z1 - 1.25, z1 - .2, .05, .25, M.ashlar, "FLR")
        w.slab(-.05, L + .05, z1 - .2, z1, 0.0, .32, M.ashlar, "FTB")


def front(B, kind, w, z0, z1, street):
    L = w.L
    if kind == "court" or L < 6 or z1 - z0 < 12:
        stone(B, w, 0, L, z0, z1, bay=4.2, storey=4.2, win=(1.5, 2.1), mat=M.granite, tint=DARKG, base=1.0, cornice=True, deep=.25, hall=HALL)
        return
    bay = L / max(1, round(L / 4.6))
    long_ = L > 60
    lo = z0
    if street and z0 < 1:
        base(B, w, z0, BASE_H, bay)
        lo = BASE_H
    m = L / 2
    order(B, w, lo, ORDER_TOP, bay, (lambda u: abs(u - m) < L * .32) if long_ else (lambda u: False))
    entablature(B, w, ORDER_TOP, z1)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.02, plant=kind == "main", tint=GRAN, seed=5)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


_r = D.ring
_i = max(range(len(_r)), key=lambda i: math.hypot(_r[(i + 1) % len(_r)][0] - _r[i][0], _r[(i + 1) % len(_r)][1] - _r[i][1]))
_t = ((_r[(_i + 1) % len(_r)][0] - _r[_i][0]), (_r[(_i + 1) % len(_r)][1] - _r[_i][1]))
_l = math.hypot(*_t)
_t = (_t[0] / _l, _t[1] / _l)
_n = (_t[1], -_t[0])
EYES = [((_n[0] * 60 + _t[0] * 25, _n[1] * 60 + _t[1] * 25, 1.7), (0.0, 0.0, 12.0), 62, 0),
        ((_n[0] * 30 - _t[0] * 10, _n[1] * 30 - _t[1] * 10, 1.7), (_n[0] * 16 + _t[0] * 10, _n[1] * 16 + _t[1] * 10, 11.0), 62, 0),
        ((-_n[0] * 80 + _t[0] * 90, -_n[1] * 80 + _t[1] * 90, 70.0), (0.0, 0.0, 10.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=160)
