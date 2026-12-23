"""One Rincon Hill, the two glass towers on the hill above the bridge's ramps (2008 and 2014): pale blue-green glass, white bands at the
floors, the tall one crowned by an open white frame round the water tank that steadies it; town houses and a podium at their feet.

  tools/b4.sh one_rincon_hill.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): podium 18 and 25 m, the north tower 126 to 156 m, the south one
to 181 m and its crown to 192 m (above the lowest pavement, 22 m above the sea; the hill falls 14 m across the site)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("one_rincon_hill")
entry(D, (1, 0), "425 FIRST")
S = D.site
PARTS = layered(D, least=60.0, names=["podium", "podium", "tower", "tower", "tower", "tower", "tower", "tower", "crown"])


def front(B, kind, w, z0, z1, street):
    if kind == "podium":
        frame(B, w, z0, z1, street, bay=3.2, storey=3.3, win=(2.2, 2.2), tint=col("#cfcbc2"), shop=5.0)
    elif kind == "crown":
        glass(B, w, z0, z1 - 9.0, False, mull=1.5, storey=3.0, frame=col("#c9cecf"), band=raw("#dfe3e1"), span=.55)
        with B.paint(col("#8d9294"), .03):
            w.rect(0, w.L, z1 - 9.0, z1, M.metal, -2.0)              # the tank's housing behind the frame
    else:
        glass(B, w, z0, z1, street, mull=1.5, storey=3.0, frame=col("#c9cecf"), band=raw("#dfe3e1"), span=.55, shop=6.0)


def top(B, kind, ring, z):
    if kind == "crown":
        roof(B, ring, z, parapet=.3, plant=False)
        crown_frame(B, ring, z - 9.0, 13.0, posts=3.0, rings=(.0, .33, .66, 1.0), tint=col("#e3e5e3"))
    elif kind == "tower" and z > 120:
        roof(B, ring, z, parapet=1.4, tint=col("#d9dcdb"), plant=True, seed=11)
        crown_frame(B, ring, z, 4.0, posts=3.0, rings=(.0, 1.0), tint=col("#e3e5e3"))
    else:
        roof(B, ring, z, parapet=1.1, plant=True, seed=12)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
