"""The hotel at 55 Cyril Magnin, 1984: a tall block of pale precast stepping in at its corners, its windows close; no name on it.

  tools/b4.sh parc_55.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("parc_55", lambda B, w, z0, z1, st: frame(B, w, z0, z1, st, bay=1.9, storey=2.9, win=(1.35, 1.55), tint=col("#d9cfc0"), deep=.28),
                                 facing=(.7, .7), text="55 CYRIL MAGNIN", keep=(0, 2, 4, 6, 8, 9, 10))
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
