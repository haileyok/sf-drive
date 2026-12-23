"""1455 Market, 1979: a broad office block over a lower one at Market and South Van Ness, beige bands and dark ribbons of glass.

  tools/b4.sh market_1455.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("1455_market", lambda B, w, z0, z1, st: ribbons(B, w, z0, z1, st, storey=3.9, glass_h=1.7, tint=col("#cbbfae"), du=6.0, pw=3.0),
                                 facing=(-.7, .7), text="1455 MARKET")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
