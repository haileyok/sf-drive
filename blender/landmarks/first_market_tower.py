"""525 Market, 1973: a dark bronze glass box in a steel grid, the tallest of its row on Market.

  tools/b4.sh first_market_tower.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("first_market_tower", lambda B, w, z0, z1, st: glass(B, w, z0, z1, st, mull=1.52, storey=3.8, frame=col("#4a4440"), band=raw("#2c2724"), span=1.1),
                                 facing=(-.7, .7), text="525 MARKET")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
