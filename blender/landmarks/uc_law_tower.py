"""The McAllister Tower, 1930 (now the law school's): a Gothic tower of buff brick stepping back to its crown, piers running up between the windows, small pinnacles on every step.

  tools/b4.sh uc_law_tower.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("uc_law_tower", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(.9, .35), bay=2.4, storey=3.6, tint=col("#c2a988"), spandrel=raw("#4b3a2e"), mat=M.brick, shop=6.0),
                                 facing=(0, 1), text="100 MCALLISTER", keep=(0, 2, 3, 5, 6, 7, 8),
                                 crown=lambda B, kind, ring, z: pinnacles(B, ring, z, 3.6, 2.2, col("#cbb79a")) if z > 30 else None)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
