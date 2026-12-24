"""The store at Geary and Stockton built on the site of the City of Paris: walls of pink and white granite laid in diamonds, and at the corner over
Union Square the glass rotunda that keeps the old store's dome. No name on it.

  tools/b4.sh city_of_paris.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap w332521036, lidar 2023): 25.5 m over the lowest pavement (14.9 m), its back rising to 30, 34.5
and 38 m. The rotunda: a round corner of glass 9 m across, four storeys of it under a shallow cap."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from vitrines import vitrine
from shapely.geometry import Point
from shapely.geometry import Polygon as SP

D = block("city_of_paris")
D.hollow = (6.1, 1.8)          # behind the display windows, 1.4 m deep
S = D.site
CORNER, _GEARY, _STOCKTON = ((-(x - D.cx), -(z - D.cz)) for x, z in [(836.0, 1027.1), (927.6, 1042.4), (842.8, 985.4)])   # Geary and Stockton's corner
R = 9.0
_e = [((q[0] - CORNER[0]) / math.hypot(q[0] - CORNER[0], q[1] - CORNER[1]), (q[1] - CORNER[1]) / math.hypot(q[0] - CORNER[0], q[1] - CORNER[1])) for q in (_GEARY, _STOCKTON)]
CENTRE = (CORNER[0] + R * (_e[0][0] + _e[1][0]), CORNER[1] + R * (_e[0][1] + _e[1][1]))     # of the rotunda's round
PARTS = layered(D, least=60.0, names=["store", "back1", "back2", "back3"])
PINK, WHITE = col("#c9a395"), col("#e7e1d6")
LOOK = dict(bay=6.0, tint=col("#8a7c74"), canvas=(.03, .07, .045), name="CITY OF PARIS", seed=19)   # display windows (vitrines.py), the site's old name
ROT = Lobby("paris_rooms_windows", (9.0, 5.0, 9.0), ("foyer", "white"), 1.2, .6)


def rotunda_cut(P):
    """the corner rounded off with the rotunda's radius"""
    c = Point(CORNER)
    if P.distance(c) > 1.0:
        return P
    core = P.buffer(-R, join_style=1).buffer(R, join_style=1)
    return core if core.area > .8 * P.area else P


PARTS = [(rotunda_cut(P), z, k) for P, z, k in PARTS]


def front(B, kind, w, z0, z1, street):
    L = w.L
    near = min(math.hypot(w.P(u, 0)[0] - CORNER[0], w.P(u, 0)[1] - CORNER[1]) for u in (0, L / 2, L))
    if near < R * 1.6 and L < 4.0:                         # a piece of the rotunda's round
        g = z0 + .25
        curtain(B, w, 0, L, z0, z1 - .6, mull=L / max(1, round(L / 1.2)), storey=(z1 - .6 - z0) / 4, hall=ROT, span=.5, deep=.2, tint=col("#c8c2b6"), glass_tint=raw("#3d3f3d"))
        cap(B, w, z1 - .6, WHITE, .5)
        return
    if street and z1 - z0 > 10:
        g = z0 + .25
        vitrine(B, w, 0, L, z0, g + 5.5, LOOK)
        z0 = g + 5.5
    k = max(1, round(L / 6.0))
    wins = [(L * (j + .5) / k - .9, L * (j + .5) / k + .9, z0 + 4.0, z0 + 6.4) for j in range(k) if j % 2 == 0] if z1 - z0 > 10 else []
    checker(B, w, 0, L, z0, z1 - .6, cell=1.55, tints=(PINK, WHITE), windows=wins)
    cap(B, w, z1 - .6, WHITE)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.01, plant=kind != "store", seed=19, tint=WHITE)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))
    z = min(z for _, z, k in PARTS if k == "store")
    with B.paint(col("#c8c2b6"), 0):                       # the rotunda's cap: a low cone of metal
        c = CENTRE
        B.lathe([(R - .3, 0), (R * .75, 1.0), (R * .35, 1.9), (0, 2.2)], M.metal, seg=24, c=(c[0], c[1], z + .6))


# eyes, model X = -(x - 885), Y = -(z - 1014): from Union Square at Geary and Stockton, along Geary from the east, above from the north-west
EYES = [((75.0, -55.0, 3.0), (49.0, -13.1, 12.0), 60, 0), ((-80.0, -45.0, 1.7), (-20.0, -20.0, 10.0), 70, 0), ((110.0, -120.0, 90.0), (0.0, 0.0, 15.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES)
