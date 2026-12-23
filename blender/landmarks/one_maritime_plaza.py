"""One Maritime Plaza, 1964, at Clay and Front: a dark bronze tower held by the lattice of diagonal steel on its faces, over the plaza of the
garage at its foot.

  tools/b4.sh one_maritime_plaza.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the tower 116 m, the plant on top to 121 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("one_maritime_plaza")
entry(D, (0, -1), "300 CLAY")
S = D.site
PARTS = layered(D, least=60.0, names=["tower", "top"])


def front(B, kind, w, z0, z1, street):
    if kind == "top" and is_plant(z0, z1):
        ribbons(B, w, z0, z1, False, storey=2.5, glass_h=.01, tint=col("#4c4844"))
    else:
        xbrace(B, w, z0, z1, street, cols=max(2, round(w.L / 15)), rise=11.7)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=.8, tint=col("#4c4844"), plant=kind == "tower", seed=300)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
