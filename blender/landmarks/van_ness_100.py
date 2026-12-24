"""100 Van Ness, 1974, clad again in glass in 2015: blue-green glass in a fine grid, light bands at the floors, its plant behind louvres.

  tools/b4.sh van_ness_100.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("100_van_ness", lambda B, w, z0, z1, st: glass(B, w, z0, z1, st, mull=1.5, storey=3.6, frame=col("#c7cccd"), band=raw("#9fb2b3"), span=.8),
                                 facing=(-1, 0), text="100 VAN NESS")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
