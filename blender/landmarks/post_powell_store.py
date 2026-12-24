"""The store at Post and Powell, Union Square's north-west corner: a block of pale stone with a rounded corner, shop windows at the foot and rows of
small windows above. No name on it.

  tools/b4.sh post_powell_store.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap w32863589, lidar 2023): 28.2 m over the lowest pavement (24.8 m), a plant room to 33.2 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from vitrines import vitrine

D = block("post_powell_store")
D.hollow = (6.1, 1.8)          # behind the display windows, 1.4 m deep
S = D.site
PARTS = layered(D, least=60.0, names=["store", "plant"])
PALE = col("#d6cfc2")

LOOK = dict(bay=5.2, tint=col("#6f6b67"), canvas=(.035, .035, .035), name="POST & POWELL", seed=23)           # its display windows (vitrines.py): an invented name or the streets'


def front(B, kind, w, z0, z1, street):
    if kind == "plant" and not street:                 # a plant room on the roof; where it stands on the street's line the front goes on up
        with B.paint(col("#9a9c9b"), .03):
            w.rect(0, w.L, z0, z1, M.metal, 0.0)
        return
    stone_front(B, w, z0, z1 - .6, street, PALE, bay=3.2, storey=4.0, win=(1.4, 2.0), shop=5.5, shopfront=lambda B, w, a, b, c, e: vitrine(B, w, a, b, c, e, LOOK))
    cap(B, w, z1 - .6, PALE)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.01, plant=kind == "store", seed=23, tint=PALE)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


# eyes, model X = -(x - 691.7), Y = -(z - 1151.2): from Union Square (south-east), along Post from the west, above
EYES = [((-60.0, 50.0, 1.7), (-20.0, 15.0, 12.0), 65, 0), ((60.0, -40.0, 1.7), (10.0, -20.0, 12.0), 70, 0), ((-90.0, 110.0, 80.0), (0.0, 0.0, 12.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES)
