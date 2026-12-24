"""The Russ Building, 1927, on Montgomery: once the tallest in the city, a Gothic tower of buff terracotta, piers running up to its pinnacled top, wings round a court.

  tools/b4.sh russ_building.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("russ_building", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(.85, .4), bay=2.2, storey=3.6, tint=col("#d2c3a6"), spandrel=raw("#3d362c"), mat=M.ashlar),
                                 facing=(1, 0), text="235 MONTGOMERY",
                                 crown=lambda B, kind, ring, z: pinnacles(B, ring, z, 3.4, 2.6, col("#d8caae")) if z > 40 else None)
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
