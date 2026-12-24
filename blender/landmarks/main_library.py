"""The Main Library at Larkin and Grove, on Civic Center Plaza: a block of pale grey granite, its rows of windows between plain piers, a heavy
cornice, shop-like glass at the foot only at the entrances. No name on it but the building's own is not drawn either.

  tools/b4.sh main_library.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): 25.6 m over the lowest pavement (16.8 m), a lower part at 12.1 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa

D = block("main_library")
S = D.site
PARTS = layered(D, least=60.0, names=["low", "library"])
GRANITE = col("#cfcdc6")
HALL = Lobby("library_rooms_windows", (10.0, 6.0, 12.0), ("white", "oak"), .9, .5)


def front(B, kind, w, z0, z1, street):
    L = w.L
    if street and z1 - z0 > 12 and L > 30:
        g = z0 + .25
        k = max(1, round(L / 30))
        with B.paint(GRANITE, .03):
            w.rect(0, L, z0, g + 1.2, M.granite, 0.0)
        for j in range(k):                                  # an entrance of tall glass in the middle of each 30 m
            c = L * (j + .5) / k
            glass_wall(B, w, HALL, c - 4.5, c + 4.5, g + 1.2, g + 8.0, 6, M.alu, col("#55585a"), doors={2, 3}, rails=(g + 4.0,), key=j, d=-.6, L=9.0, fine=B.fine)
            with B.paint(GRANITE, 0):
                w.reveal(c - 4.5, c + 4.5, g + 1.2, g + 8.0, 0.0, -.6, M.granite, "LRT")
        us = [0.0] + [v for j in range(k) for v in (L * (j + .5) / k - 4.5, L * (j + .5) / k + 4.5)] + [L]
        for a, b in zip(us[::2], us[1::2]):
            stone(B, w, a, b, g + 1.2, g + 8.0, bay=3.0, storey=6.8, win=(1.4, 3.6), mat=M.granite, tint=GRANITE, base=.01, cornice=False)
        stone(B, w, 0, L, g + 8.0, z1 - 1.4, bay=3.0, storey=4.6, win=(1.5, 2.8), mat=M.granite, tint=GRANITE, base=.6, cornice=False)
    else:
        stone(B, w, 0, L, z0, z1 - 1.4, bay=3.0, storey=4.6, win=(1.5, 2.8), mat=M.granite, tint=GRANITE, base=1.2 if street else .6, cornice=False)
    with B.paint(GRANITE, .02):
        w.slab(-.02, L + .02, z1 - 1.4, z1 - .7, 0.0, .3, M.granite, "FTBLR")
        w.slab(-.02, L + .02, z1 - .7, z1 + .4, 0.0, .7, M.granite, "FTBLR")


def top(B, kind, ring, z):
    roof(B, ring, z + .4, parapet=.01, plant=True, seed=29, tint=GRANITE)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


# eyes, model X = -(x - 23.4), Y = -(z - 93.9): from the plaza (north), from Larkin (west), above
EYES = [((10.0, -85.0, 1.7), (5.0, -30.0, 14.0), 65, 0), ((90.0, 10.0, 1.7), (50.0, 0.0, 12.0), 70, 0), ((100.0, -120.0, 80.0), (0.0, 0.0, 12.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES)
