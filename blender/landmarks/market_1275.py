"""1275 Market, 1960s: a block of light stone set back in steps above the street, punched windows in a grid.

  tools/b4.sh market_1275.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("1275_market", lambda B, w, z0, z1, st: frame(B, w, z0, z1, st, bay=1.6, storey=3.6, win=(1.15, 2.0), tint=col("#d6d1c6"), deep=.3),
                                 facing=(-.7, .7), text="1275 MARKET", keep=(0, 3, 5, 8, 9))
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
