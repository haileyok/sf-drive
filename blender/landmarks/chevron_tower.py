"""575 Market, 1975: a tower of grey granite with tall window strips between its piers.

  tools/b4.sh chevron_tower.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("chevron_tower", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(1.0, .35), bay=2.6, storey=3.85, tint=col("#a8a6a1"), spandrel=raw("#2b2e30")),
                                 facing=(-.7, .7), text="575 MARKET")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
