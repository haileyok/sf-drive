"""1550 Mission, 2020: a tower of white precast frames round deep windows over a glass podium on Mission at South Van Ness, the nearest of
the tall towers to Twin Peaks.

  tools/b4.sh mission_1550.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): podium to 39 m, a middle block to 72 m, the tower 119 to 127 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("1550_mission")
entry(D, (-0.7, 0.7), "1550 MISSION")
S = D.site
PARTS = layered(D, least=60.0, names=["podium", "podium", "podium", "podium", "tower", "tower", "tower", "top"])


def front(B, kind, w, z0, z1, street):
    if kind == "podium":
        glass(B, w, z0, z1, street, mull=1.6, storey=4.2, frame=col("#9ea3a5"), band=raw("#40484b"), span=.9)
    elif kind == "top" and is_plant(z0, z1):
        ribbons(B, w, z0, z1, False, storey=3.0, glass_h=.01, tint=col("#d9d8d2"))
    else:
        frame(B, w, z0, z1, street, bay=1.55, storey=3.1, win=(1.22, 2.45), tint=col("#e6e4de"), deep=.42)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=1.1, tint=col("#e2e0da"), plant=kind != "top", seed=1550)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
