"""345 California Center, 1986: pale rose granite piers the whole height with dark bronze glass between, the tower over a stone base on
California and Sansome, and at the top two square towers with glass points, a bridge of the hotel between them.

  tools/b4.sh california_345.py [--look 0,2] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023): the base 19 m, the tower 140 m with steps at 147, 153 and 184 m,
the two tops to 188 m; the points over them (12 m) from photographs, the lidar's cells too coarse for them."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D = block("345_california")
entry(D, (0, 1), "345 CALIFORNIA")
S = D.site
_spires = D.levels[-1][1]                              # the two tops as the lidar has them, each under its point
D.levels = D.levels[:-1]
PARTS = layered(D, least=60.0, names=["base", "tower", "tower", "tower", "upper"])
PARTS += [(Polygon(r).buffer(0), 188.4, "spire") for r in _spires if Polygon(r).area > 40]
GR, GR2 = col("#c4b3a8"), col("#a9978d")


def front(B, kind, w, z0, z1, street):
    if kind == "base":
        piers(B, w, z0, z1, street, pier=(1.6, .5), bay=5.0, storey=4.5, tint=GR2, spandrel=raw("#2a2624"))
    elif kind == "spire":
        glass(B, w, z0, z1, False, mull=1.5, storey=3.6, frame=col("#4e4844"), band=raw("#2e2a27"))
    else:
        piers(B, w, z0, z1, street, pier=(1.1, .4), bay=2.9, storey=3.75, tint=GR, spandrel=raw("#2a2624"))


def top(B, kind, ring, z):
    if kind == "spire":
        pyramid(B, ring, z, 12.0, tint=col("#4d4a46"))
        with B.paint(col("#d8d3c9"), 0):                        # the finial
            cx, cy = sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring)
            B.cyl((cx, cy, z + 11.5), (cx, cy, z + 16.0), .18, .05, M.metal, 8)
    else:
        roof(B, ring, z, parapet=1.2, tint=GR, plant=kind != "upper", seed=345)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


EYES = street_eyes(D)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
