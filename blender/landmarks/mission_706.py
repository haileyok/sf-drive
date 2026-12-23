"""706 Mission, 2020: a tower of white stone in a deep grid over the old Aronson building of 1903, beside the Jewish museum.

  tools/b4.sh mission_706.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

D, S, PARTS, build, EYES = tower("706_mission", lambda B, w, z0, z1, st: frame(B, w, z0, z1, st, bay=1.6, storey=3.3, win=(1.25, 2.55), tint=col("#e8e4da"), deep=.45),
                                 facing=(-.7, .7), text="706 MISSION")
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)
