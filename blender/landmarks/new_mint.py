"""The mint of 1937 on its rock above Market and Duboce: a stone fortress, the walls sheer and pale, cut by tall narrow window strips between
square piers, a heavy granite foot, the block in the middle stepping up to a tower; no ornament but the piers' shadows.

  tools/b4.sh new_mint.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): its terrace 48.3 m above the sea, the walls to 15.5 m with a lower edge at
5 and 9.5 m, the middle block 21 m and its top 24 m. The rock and the streets below are the ground's. Stone and steel windows from
photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa

D = block("new_mint")
S = D.site
PARTS = layered(D, least=80.0, names=["edge", "edge", "body", "tower", "top"])
STONE_T, GRAN = col("#d6d1c5"), col("#a8a399")
HALL = Lobby("new_mint_rooms_windows", (8.0, 4.0, 10.0), ("white", "granite"), .9, .3)
STOREY = 4.0


def strips(B, w, z0, z1, bay=3.6, wd=1.25, foot=True):
    """tall window strips between piers; a dark steel spandrel at each floor inside the strip"""
    L = w.L
    lo = z0
    if foot and z0 < 1:
        with B.paint(GRAN, .03):                   # the granite foot, battered out a little
            q = [w.P(-.1, z0, .45), w.P(L + .1, z0, .45), w.P(L + .1, 1.8, .15), w.P(-.1, 1.8, .15)]
            B.raw(q, [[0, 1, 2, 3]], [[(0, z0), (L, z0), (L, 1.8), (0, 1.8)]], M.granite)
            w.slab(-.1, L + .1, 1.8, 2.1, 0.0, .25, M.granite, "FTB")
        lo = 2.1
    n = max(1, round(L / bay))
    p = L / n
    top = z1 - 1.6
    bot = lo + 1.2
    if L < 5 or z1 - lo < 4:
        with B.paint(STONE_T, .03):
            w.rect(0, L, z0, z1, M.ashlar, 0.0)
            w.slab(-.05, L + .05, z1 - .8, z1, 0.0, .35, M.ashlar, "FTBLR")
        return
    with B.paint(STONE_T, .03):                    # the wall round the strips, in pieces so that the strips are open
        w.rect(0, L, z0, bot, M.ashlar, 0.0)
        w.rect(0, L, top, z1, M.ashlar, 0.0)
        us = [0.0] + [v for j in range(n) for v in (p * (j + .5) - wd / 2, p * (j + .5) + wd / 2)] + [L]
        for a, b in zip(us[0::2], us[1::2]):
            w.rect(a, b, bot, top, M.ashlar, 0.0)
        w.slab(-.05, L + .05, z1 - .8, z1, 0.0, .35, M.ashlar, "FTBLR")
    t, B.tint = B.tint, (1, 1, 1)
    for j in range(n):
        u = p * (j + .5)
        for k, (a, b) in enumerate(zip(floors(bot, top, STOREY), floors(bot, top, STOREY)[1:])):
            HALL.pane(B, w, u - wd / 2, u + wd / 2, a + .5, b, -.35, (int(a), j // 3), u, a + .5)
    B.tint = t
    with B.paint(col("#3b3d3e"), 0):
        for j in range(n):
            u = p * (j + .5)
            for a in floors(bot, top, STOREY)[:-1]:
                w.slab(u - wd / 2, u + wd / 2, a, a + .5, -.35, -.3, M.metal, "F")
            w.slab(u - .03, u + .03, bot, top, -.33, -.27, M.metal, "FLR")
    with B.paint(STONE_T, .03):
        for j in range(n):
            u = p * (j + .5)
            w.reveal(u - wd / 2, u + wd / 2, bot, top, 0.0, -.35, M.ashlar)
        for j in range(n + 1):                     # the piers, standing out, stopping short of the cornice
            u = min(L - .5, max(.5, p * j))
            w.slab(u - (p - wd) / 2 + .05, u + (p - wd) / 2 - .05, lo, top + .3, 0.0, .3, M.ashlar, "FTLR")
    with B.paint(col("#4f4a42"), .08):              # rain under the cornice and the sills
        for j in range(n):
            u = p * (j + .5)
            w.rect(u - wd / 2 - .1, u + wd / 2 + .1, max(lo, bot - 2.4), bot, M.stucco_rain, .002)


def front(B, kind, w, z0, z1, street):
    if kind in ("tower", "top"):
        strips(B, w, z0, z1, bay=3.0, wd=1.0, foot=street)
    else:
        strips(B, w, z0, z1, foot=street)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.02, plant=kind == "body", tint=STONE_T, seed=21)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


_r = D.ring
_i = max(range(len(_r)), key=lambda i: math.hypot(_r[(i + 1) % len(_r)][0] - _r[i][0], _r[(i + 1) % len(_r)][1] - _r[i][1]))
_t = ((_r[(_i + 1) % len(_r)][0] - _r[_i][0]), (_r[(_i + 1) % len(_r)][1] - _r[_i][1]))
_l = math.hypot(*_t)
_t = (_t[0] / _l, _t[1] / _l)
_n = (_t[1], -_t[0])
EYES = [((_n[0] * 55 + _t[0] * 30, _n[1] * 55 + _t[1] * 30, 1.7), (0.0, 0.0, 10.0), 62, 0),
        ((-_n[0] * 50 - _t[0] * 35, -_n[1] * 50 - _t[1] * 35, 1.7), (0.0, 0.0, 10.0), 62, 0),
        ((_n[0] * 90 - _t[0] * 70, _n[1] * 90 - _t[1] * 70, 60.0), (0.0, 0.0, 8.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=160)
