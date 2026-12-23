"""The federal office slab on Golden Gate Avenue (1964): twenty floors of a long slab in pale precast concrete, its long sides a close grid of deep
frames round each window, the whole lifted on a recessed glass ground floor behind square columns, a plant storey
on the roof.

  tools/b4.sh federal_building.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the roof 90 m over the lowest pavement (22.7 m above the sea, 2.2 m more at the
high corner), the plant storey to 96.5 m. Concrete and glass from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa

D = block("federal_building")
S = D.site
PARTS = layered(D, least=100.0, names=["slab", "plant"])
CONC, PLANT = col("#cfcac0"), col("#b9b6ae")
BASE_H, STOREY = 7.2, 4.14
HALL = Lobby("federal_rooms_windows", (12.0, 7.2, 12.0), ("granite", "white"), .9, .5)


def ends(w):
    """only short pieces of wall go blind"""
    return w.L < 6


def crate(B, w, z0, z1, bay=1.55, sill=1.05, deep=.55):
    """the long sides: a window in each frame, fins between them standing out, a deep sill band at every floor"""
    L = w.L
    n = max(1, round(L / bay))
    p = L / n
    zs = floors(z0, z1, STOREY)
    t, B.tint = B.tint, (1, 1, 1)
    for a, b in zip(zs, zs[1:]):
        for j in range(n):
            OFFICE.pane(B, w, p * j, p * (j + 1), a + sill, b, 0.0, (int(a), j // 3), p * (j + .5), a + sill)
    B.tint = t
    with B.paint(CONC, .03):
        for j in range(n + 1):
            u = p * j
            w.slab(max(0, u - .13), min(L, u + .13), z0, z1, 0.0, deep, M.rain, "FLR")
        for a in zs[:-1]:
            w.slab(-.01, L + .01, a, a + sill, 0.0, deep, M.rain, "FTB")
        w.slab(-.05, L + .05, z1 - .9, z1 + .6, 0.0, deep + .1, M.rain, "FTBLR")
    with B.paint(raw("#9a968e"), 0):               # the frames' dark inner edge where the glass meets them
        for a in zs[:-1]:
            w.slab(0, L, a + sill, a + sill + .05, 0.0, .06, M.metal, "FT")


def blind(B, w, z0, z1):
    L = w.L
    with B.paint(CONC, .03):
        w.rect(0, L, z0, z1, M.rain, 0.0)
        n = max(2, round(L / 2.4))
        for j in range(1, n):
            u = L * j / n
            w.slab(u - .5, u + .5, z0, z1 - .9, 0.0, .12, M.rain, "FLR")
        w.slab(-.05, L + .05, z1 - .9, z1 + .6, 0.0, .65, M.rain, "FTBLR")


def ground_floor(B, w, z0, z1):
    """the glass storey, 3 m behind the columns; a solid pier at each corner"""
    L = w.L
    dd = -3.0
    with B.paint(CONC, .02):
        w.slab(0, L, z1 - .7, z1, dd, 0.0, M.smooth, "FB")
        w.slab(0, min(3.0, L / 2), z0, z1, dd, 0.0, M.smooth, "FR")
        w.slab(max(L - 3.0, L / 2), L, z0, z1, dd, 0.0, M.smooth, "FL")
    if L < 8:
        return
    n = max(1, round((L - 6) / 6.2))
    p = (L - 6) / n
    with B.paint(CONC, .02):
        for j in range(1, n):
            u = 3 + p * j
            w.slab(u - .45, u + .45, z0, z1 - .7, -.9, 0.0, M.smooth, "FLR")
    with B.paint((1, 1, 1), 0):
        GLASS_HALL.pane(B, w, 3.0, L - 3.0, max(z0, 0), z1 - .7, dd, (0, 0), L / 2, 0.0)
    with B.paint(col("#2a2c2e"), 0):
        m = max(1, round((L - 6) / 1.8))
        for k in range(m + 1):
            u = 3 + (L - 6) * k / m
            w.slab(u - .04, u + .04, max(z0, 0), z1 - .7, dd, dd + .1, M.metal, "FLR")
        w.slab(3.0, L - 3.0, 3.2, 3.28, dd, dd + .1, M.metal, "FTB")
    with B.paint(col("#8f8c86"), .03):             # the paving under the soffit, a step down to the street
        w.slab(0, L, z0, .05, dd, 0.0, M.granite, "T")


def front(B, kind, w, z0, z1, street):
    if kind == "plant":
        with B.paint(PLANT, .03):
            w.rect(0, w.L, z0, z1, M.rain, 0.0)
            n = max(1, round(w.L / 1.2))
            for j in range(n):
                u = w.L * (j + .5) / n
                w.slab(u - .04, u + .04, z0 + 1.0, z1 - 1.0, 0.0, .15, M.metal, "FLR")
            w.slab(-.05, w.L + .05, z1 - .6, z1, 0.0, .2, M.rain, "FTB")
        return
    lo = z0
    if street:
        ground_floor(B, w, z0, BASE_H)
        lo = BASE_H
    (blind if ends(w) else crate)(B, w, lo, z1 - .6)
    if not ends(w):
        with B.paint(CONC, .03):
            w.rect(0, w.L, z1 - .6, z1, M.rain, 0.0)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.9 if kind == "slab" else .4, plant=False, tint=CONC)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


_r = D.ring
_i = max(range(len(_r)), key=lambda i: math.hypot(_r[(i + 1) % len(_r)][0] - _r[i][0], _r[(i + 1) % len(_r)][1] - _r[i][1]))
_t = ((_r[(_i + 1) % len(_r)][0] - _r[_i][0]), (_r[(_i + 1) % len(_r)][1] - _r[_i][1]))
_l = math.hypot(*_t)
_n = (_t[1] / _l, -_t[0] / _l)                     # outward from the first long side
EYES = [((_n[0] * 75 + _t[0] / _l * 50, _n[1] * 75 + _t[1] / _l * 50, 1.7), (0.0, 0.0, 30.0), 62, 0),
        ((_n[0] * 28, _n[1] * 28, 1.7), (_n[0] * 22 + _t[0] / _l * 20, _n[1] * 22 + _t[1] / _l * 20, 6.0), 70, 0),
        ((-_n[0] * 160 - _t[0] / _l * 120, -_n[1] * 160 - _t[1] / _l * 120, 130.0), (0.0, 0.0, 40.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=200)
