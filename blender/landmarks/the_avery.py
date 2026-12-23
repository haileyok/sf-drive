"""The Avery, 488 Folsom, 2019: a glass tower with fins of pale metal on its faces over a podium of town houses.

  tools/b4.sh the_avery.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("the_avery", lambda B, w, z0, z1, st: glass(B, w, z0, z1, st, mull=1.5, storey=3.3, frame=col("#b9bec0"), band=raw("#6e7a7f"), span=.7, deep=.35),
                                 base=lambda B, w, z0, z1, st: frame(B, w, z0, z1, st, bay=3.0, storey=3.4, win=(2.1, 2.3), tint=col("#b9a48f"), mat=M.brick, shop=5.0),
                                 facing=(-.7, -.7), text="488 FOLSOM")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
