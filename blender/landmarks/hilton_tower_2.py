"""The second tower of the big hotel by Union Square, 1971: white concrete, windows in a close grid, its plant on top; no name on it.

  tools/b4.sh hilton_tower_2.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("hilton_tower_2", lambda B, w, z0, z1, st: frame(B, w, z0, z1, st, bay=1.75, storey=2.9, win=(1.3, 1.5), tint=col("#ddd9cf"), deep=.25),
                                 facing=(0, -1), text="333 OFARRELL")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
