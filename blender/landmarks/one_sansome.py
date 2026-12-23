"""One Sansome, 1984: a granite tower with bands of tinted glass rising behind the old bank's hall at Sutter and Sansome.

  tools/b4.sh one_sansome.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("one_sansome", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(1.2, .3), bay=3.0, storey=3.9, tint=col("#c9b8a5"), spandrel=raw("#3a3631")),
                                 facing=(.7, .7), text="ONE SANSOME")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
