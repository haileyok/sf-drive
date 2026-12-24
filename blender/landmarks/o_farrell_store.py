"""The department store on Union Square's south side, between Stockton, Geary and O'Farrell: a cream stone block, deep shop windows under an awning
all round, few windows above, its upper floors stepping back. No name on it.

  tools/b4.sh o_farrell_store.py [--look 0,2] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap w32863633, lidar 2023): 35.5 m over the lowest pavement (15.8 m at O'Farrell and Stockton;
Powell's side is 5 m higher), steps at 39.5, 43 and 49 m, plant on top."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from vitrines import vitrine

D = block("o_farrell_store")
D.hollow = (6.1, 1.8)          # behind the display windows, 1.4 m deep
S = D.site
PARTS = layered(D, least=80.0, names=["store", "step1", "step2", "step3", "plant", "plant"])
CREAM = col("#d9d0bd")

LOOK = dict(bay=5.6, tint=col("#6f6b67"), canvas=(.16, .025, .025), name="THE STOCKTON", seed=11)           # its display windows (vitrines.py): an invented name or the streets'


def front(B, kind, w, z0, z1, street):
    if kind == "plant" and not street:                 # a plant room on the roof; where it stands on the street's line the front goes on up
        with B.paint(col("#9a9c9b"), .03):
            w.rect(0, w.L, z0, z1, M.metal, 0.0)
        return
    stone_front(B, w, z0, z1 - .6, street, CREAM, bay=4.8, storey=4.4, win=(1.5, 2.0), shop=6.5, shopfront=lambda B, w, a, b, c, e: vitrine(B, w, a, b, c, e, LOOK))
    cap(B, w, z1 - .6, CREAM)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.01, plant=kind in ("store", "step1", "step2"), seed=17, tint=CREAM)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


# eyes, model X = -(x - 773.9), Y = -(z - 974.8): from Union Square over Geary (north), from Stockton and O'Farrell's corner, above from the north-west
EYES = [((10.0, -75.0, 6.0), (0.0, -35.0, 15.0), 65, 0), ((-75.0, 45.0, 1.7), (-50.0, 25.0, 12.0), 70, 0), ((90.0, -150.0, 110.0), (0.0, 0.0, 20.0), 45, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES)
