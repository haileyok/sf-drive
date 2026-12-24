"""The railway terminal at Fourth and King: a low station hall of the 1970s in buff concrete, glass between square piers along the streets under
a deep flat canopy, a clerestory over the waiting room, and on the tracks' side a long canopy on steel columns over the platform ends.

  tools/b4.sh caltrain_depot.py [--look 0,2] [--fast] [--count]
Outline from blocks_data.json (OpenStreetMap; the lidar gives no clean roof here): the hall 6.5 m over the pavement (3.6 m above the sea), the
clerestory to 8.7 m. Concrete, glass and steel from photographs. No names, no operator's marks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP

D = block("caltrain_depot")
S = D.site
HALL_H, CLEAR_H = 6.5, 8.7
_body = SP(D.ring)
_clear = _body.buffer(-9.0, join_style=2)
PARTS = [(_body.difference(_clear), HALL_H, "hall")] + [(p, CLEAR_H, "clear") for p in polys(_clear, 40.0)]
BUFF, DARK_ = col("#cdbfa6"), col("#3a3c3e")
HALL = Lobby("caltrain_rooms_windows", (14.0, 6.0, 16.0), ("white", "foyer"), .9, .6)
R2 = math.sqrt(.5)


def tracks(w):
    """the long side towards the platforms faces south-west"""
    fx, fz = facing(w)
    return -fx * R2 - fz * R2 > .8


def street_front(B, w, z0, z1):
    L = w.L
    n = max(1, round(L / 6.0))
    p = L / n
    glass_wall(B, w, HALL, 0.0, L, z0, z1 - 1.6, max(1, round(L / 1.5)), M.alu, col("#6d7073"), rails=(2.7,), key=3,
               doors=tuple(range(1, max(2, round(L / 1.5)), 7)))
    with B.paint(BUFF, .03):
        for j in range(n + 1):
            u = min(L - .4, max(.4, p * j))
            w.slab(u - .4, u + .4, z0, z1 - 1.6, 0.0, .45, M.smooth, "FLR")
        w.rect(0, L, z1 - 1.6, z1, M.smooth, 0.0)
        w.slab(-2.5, L + 2.5, z1 - 1.6, z1 - .9, 0.0, 3.0, M.smooth, "FTBLR")      # the deep canopy
    with B.paint(col("#6b6152"), .06):                # rain marks down the piers from the canopy's edge
        for j in range(n + 1):
            u = min(L - .4, max(.4, p * j))
            w.rect(u - .3, u + .3, max(z0, z1 - 1.6 - 2.2), z1 - 1.6, M.stucco_rain, .452)
    with B.paint(col("#fff3df"), 0):                  # lamps in the canopy's soffit
        for j in range(n):
            u = p * (j + .5)
            w.slab(u - .25, u + .25, z1 - 1.62, z1 - 1.6, 1.8, 2.3, LAMP(), "B")


def platform_side(B, w, z0, z1):
    L = w.L
    with B.paint(BUFF, .03):
        w.rect(0, L, z0, z1, M.smooth, 0.0)
        n = max(1, round(L / 8.0))
        for j in range(n):
            u = L * (j + .5) / n
            with B.paint((1, 1, 1), 0):
                glass_wall(B, w, HALL, u - 2.4, u + 2.4, z0, 3.2, 3, M.alu, col("#6d7073"), doors=(1,), key=5 + j)
    with B.paint(DARK_, .02):                          # the platform canopy: a steel roof on round columns, 8 m deep
        dd = 8.0
        w.slab(-6.0, L + 6.0, 4.9, 5.3, 0.0, dd, M.metal, "FTBLR")
        m = max(2, round((L + 12) / 9.0))
        for j in range(m + 1):
            u = -6.0 + (L + 12) * j / m
            c = w.P(u, 0, dd - .6)
            B.tube([(c[0], c[1], z0), (c[0], c[1], 4.9)], .16, M.metal, 10 if B.fine else 6)
            w.slab(u - .08, u + .08, 4.4, 4.9, .2, dd - .4, M.metal, "FBLR")
    with B.paint(col("#fff3df"), 0):
        for j in range(m):
            u = -6.0 + (L + 12) * (j + .5) / m
            w.slab(u - 1.2, u + 1.2, 4.88, 4.9, dd / 2 - .1, dd / 2 + .1, LAMP(), "B")


def front(B, kind, w, z0, z1, street):
    if kind == "clear":
        with B.paint((1, 1, 1), 0):
            curtain(B, w, 0, w.L, z0, z1 - .4, mull=1.2, storey=z1 - z0, tint=col("#7c7f82"), span=.3, deep=.1)
        with B.paint(BUFF, .03):
            w.slab(-.1, w.L + .1, z1 - .4, z1, 0.0, .5, M.smooth, "FTBLR")
        return
    if w.L < 3:
        with B.paint(BUFF, .03):
            w.rect(0, w.L, z0, z1, M.smooth, 0.0)
        return
    (platform_side if tracks(w) else street_front)(B, w, z0, z1)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.3, plant=kind == "hall", tint=BUFF, seed=4)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


_r = D.ring
_i = max(range(len(_r)), key=lambda i: math.hypot(_r[(i + 1) % len(_r)][0] - _r[i][0], _r[(i + 1) % len(_r)][1] - _r[i][1]))
_t = ((_r[(_i + 1) % len(_r)][0] - _r[_i][0]), (_r[(_i + 1) % len(_r)][1] - _r[_i][1]))
_l = math.hypot(*_t)
_t = (_t[0] / _l, _t[1] / _l)
_n = (_t[1], -_t[0])
EYES = [((_n[0] * 35 + _t[0] * 25, _n[1] * 35 + _t[1] * 25, 1.7), (0.0, 0.0, 4.0), 65, 0),
        ((-_n[0] * 35 - _t[0] * 25, -_n[1] * 35 - _t[1] * 25, 1.7), (0.0, 0.0, 4.0), 65, 0),
        ((_n[0] * 60 - _t[0] * 60, _n[1] * 60 - _t[1] * 60, 40.0), (0.0, 0.0, 3.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=120)
