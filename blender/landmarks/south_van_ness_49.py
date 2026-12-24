"""49 South Van Ness, 2020, the city's permit centre: glass behind slim white fins, a glass lobby on the corner.

  tools/b4.sh south_van_ness_49.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("49_south_van_ness", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(.35, .7), bay=1.6, storey=4.2, tint=col("#e8e7e2"), spandrel=raw("#55606a"), mat=M.alu, shop=6.0),
                                 facing=(-1, 0), text="49 SOUTH VAN NESS")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
