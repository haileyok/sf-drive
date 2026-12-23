"""44 Montgomery, 1967: a tall slab of white piers the whole height, dark glass between, on a plaza at Market.

  tools/b4.sh montgomery_44.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("44_montgomery", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(.75, .45), bay=1.55, storey=3.75, tint=col("#e1dfd9"), spandrel=raw("#25292b"), mat=M.smooth),
                                 facing=(-.3, -1), text="44 MONTGOMERY")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
