"""50 Fremont Center, 1983: a notched tower striped white and black, pale piers running up between dark glass and spandrels.

  tools/b4.sh fremont_50.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the tower 173 m, its top 182 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("50_fremont")
entry(D, (0.7, 0.7), "50 FREMONT")
S = D.site
PARTS = layered(D, least=60.0, names=["tower", "tower", "top"])


def front(B, kind, w, z0, z1, street):
    if kind == "top" and is_plant(z0, z1):
        piers(B, w, z0, z1, False, pier=(1.3, .3), bay=3.0, storey=4.5, tint=col("#dedcd6"), spandrel=raw("#1d1f21"), mat=M.alu)
    else:
        piers(B, w, z0, z1, street, pier=(1.3, .38), bay=3.05, storey=3.95, tint=col("#dedcd6"), spandrel=raw("#1d1f21"), mat=M.alu)


def top(B, kind, ring, z):
    roof(B, ring, z, parapet=1.2, tint=col("#dedcd6"), plant=kind != "top", seed=50)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
