"""The Marriott Marquis on 4th and Mission, 1989: a stepped tower of pale grey bands and blue-green ribbons of glass, and at its top the great
half-round windows on each face that gave it its nickname (the jukebox).

  tools/b4.sh marriott_marquis.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the base steps up from 12 to 59 m, the tower to 90 m, then the
ziggurat's steps at 95, 99 and 103 m and the top to 127 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("marriott_marquis")
entry(D, (-0.7, 0.7), "780 MISSION")
S = D.site
D.levels = [D.levels[i] for i in (0, 3, 9, 10, 12, 13, 14)]      # the base's ten small steps taken as three
PARTS = layered(D, least=80.0, names=["base", "base", "base", "tower", "step", "step", "crown"])
CL = col("#c9c9c3")
FAN = lambda: plain("marquis_fan_windows", "#33424d", .08, .3)


def fan(B, w, z0, z1):
    """a half-round window standing on the floor of the crown, as wide as the face allows, its frame white and its bars fanning out"""
    r = min(w.L / 2 - 1.0, z1 - z0 - 2.0)
    if r < 3:
        return
    c, n = w.L / 2, 10
    with B.paint((1, 1, 1), 0):
        for k in range(n):
            a0, a1 = math.pi * k / n, math.pi * (k + 1) / n
            q = [w.P(c, z0 + .6, .06), w.P(c + r * math.cos(a0), z0 + .6 + r * math.sin(a0), .06), w.P(c + r * math.cos(a1), z0 + .6 + r * math.sin(a1), .06)]
            B.raw(q, [[0, 1, 2]], [[(0, 0), (1, 0), (1, 1)]], FAN())
    with B.paint(col("#e6e5e0"), .02):
        m = 24
        for k in range(m):                                       # the rim
            a0, a1 = math.pi * k / m, math.pi * (k + 1) / m
            beam(B, w, c + r * math.cos(a0), z0 + .6 + r * math.sin(a0), c + r * math.cos(a1), z0 + .6 + r * math.sin(a1), .7, 0.0, .45)
        for k in range(1, n):                                    # the bars
            a = math.pi * k / n
            beam(B, w, c, z0 + .6, c + r * math.cos(a), z0 + .6 + r * math.sin(a), .22, .06, .3)
        w.slab(c - r - .4, c + r + .4, z0 + .2, z0 + .6, 0.0, .5, M.alu, "FTBLR")


def front(B, kind, w, z0, z1, street):
    ribbons(B, w, z0, z1, street, storey=3.55, glass_h=1.55, tint=CL, du=6.0, pw=3.0)
    if kind == "crown" and w.L > 10:
        fan(B, w, max(z0 + 2.0, z1 - 24.0), z1 - 1.0)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=1.0, tint=CL, plant=kind == "base", seed=780)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
