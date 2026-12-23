"""The Spear Tower of One Market, 1976: red-brown granite piers and bronze glass, beside the old Southern Pacific building.

  tools/b4.sh spear_tower.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("spear_tower", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(1.0, .4), bay=2.9, storey=3.9, tint=col("#8e6e5f"), spandrel=raw("#3a2b24")),
                                 facing=(.7, .7), text="ONE MARKET")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
