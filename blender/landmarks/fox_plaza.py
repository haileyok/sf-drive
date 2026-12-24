"""Fox Plaza, 1966, on Market where the Fox Theatre stood: a slab of white precast concrete, a close grid of narrow windows, the plant floors
on top behind louvres.

  tools/b4.sh fox_plaza.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the slab 101 m, its top 108 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("fox_plaza")
entry(D, (-0.7, 0.7), "1390 MARKET")
S = D.site
PARTS = layered(D, least=60.0, names=["tower", "top"])


def front(B, kind, w, z0, z1, street):
    if kind == "top" and is_plant(z0, z1):
        ribbons(B, w, z0, z1, False, storey=2.4, glass_h=.01, tint=col("#cfcabd"))
    else:
        frame(B, w, z0, z1, street, bay=1.52, storey=3.05, win=(.98, 1.95), tint=col("#d9d3c6"), deep=.3, shop=5.5)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.9, tint=col("#d4cec1"), plant=kind == "tower", seed=1390)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
