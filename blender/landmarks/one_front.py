"""One Front Street, 1979: a stepped tower of light granite with dark ribbon windows, terraces where it steps in at the top.

  tools/b4.sh one_front.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("one_front", lambda B, w, z0, z1, st: ribbons(B, w, z0, z1, st, storey=3.85, glass_h=1.75, tint=col("#d4cfc6"), du=6.0, pw=3.0),
                                 facing=(.7, -.7), text="ONE FRONT")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
