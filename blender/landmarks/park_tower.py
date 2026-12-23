"""Park Tower at Transbay, 2019: a glass tower beside the transit centre's roof park, clear blue glass in a fine grid, light bands at the
floors, terraces where it steps in near the top.

  tools/b4.sh park_tower.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the base 45 m, the tower 107 m, steps at 165 and 168 m, the top
179 m and its plant 185 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("park_tower")
entry(D, (0.7, -0.7), "250 HOWARD")
S = D.site
PARTS = layered(D, least=60.0, names=["base", "tower", "tower", "tower", "tower", "top"])


def front(B, kind, w, z0, z1, street):
    if kind == "top" and is_plant(z0, z1):
        ribbons(B, w, z0, z1, False, storey=2.6, glass_h=.01, tint=col("#bfc3c4"))
    else:
        glass(B, w, z0, z1, street, mull=1.5, storey=4.1, frame=col("#c3c8ca"), band=raw("#8f999d"), span=.75, shop=8.0)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=1.15, tint=col("#c9cdce"), plant=kind != "top", seed=181)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
