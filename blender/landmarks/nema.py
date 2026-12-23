"""NEMA, 2013, on Market at 10th: glass towers with white bands at the floors over a podium.

  tools/b4.sh nema.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("nema", lambda B, w, z0, z1, st: glass(B, w, z0, z1, st, mull=1.5, storey=3.05, frame=col("#c9cdcd"), band=raw("#e1e3e1"), span=.45, shop=6.0),
                                 base=lambda B, w, z0, z1, st: glass(B, w, z0, z1, st, mull=2.0, storey=4.0, frame=col("#7e8487"), band=raw("#3f474a"), span=.9),
                                 facing=(-.7, .7), text="8 TENTH")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
