"""Everything about the ground, in order.

  python ground.py                      # all steps
  python ground.py yards classes ...    # some, always in the order below
  python ground.py --from classes       # this one and all after it

aerial     public/data/aerial.jpg, WORK/aerial_core.npy
curbs      the curb survey as closed faces, parcels, buildings               WORK/ground_faces.pkl
wild       hills, woods and scrub: rock, bare soil, dry grass, floor of a wood  WORK/ground_wild.pkl, wild.npy
yards      front yards (needs WORK/lotline.json from BUILDINGS)              WORK/ground_yards_plan.pkl
classes    the partition of the ground, kerb ramps                           WORK/surfaces.pkl, road_polygons.pkl, surface.png
surface    heights, retaining walls, yards' levels, crown of the roads       WORK/ground_h_*.npy, public/data/height.bin
points     the lidar's points on the ground in cells of 0.5 m                WORK/ground05_*.npy
drops      upright walls inside the lots, openings for public stairs,        WORK/ground_drops.pkl, the same fields again, public/data/height.bin,
           quays, podiums; what moved                                        WORK/ground_changed.npz
decks      elevated freeways and footbridges                                 WORK/ground_structures.pkl
wells      stairs down to the stations, Hallidie Plaza, mouths of tunnels    WORK/ground_wells.pkl
mesh       public/data/ground/{id}.sfm
far        public/data/ground/{id}_far.sfm
backdrop   public/data/far_land.sfm, backdrop.jpg
bridge     public/data/bridge.sfm, the Bay Bridge
landmarks  the models' own steps and podiums in the grid one walks on        public/data/height.bin, WORK/height_landmarks.npz

About 20 minutes on 18 processes. $SF_GROUND: another folder for the tiles, for trying things out.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

STEPS = ("aerial", "curbs", "wild", "yards", "classes", "surface", "points", "drops", "decks", "wells", "mesh", "far", "backdrop", "bridge", "landmarks")


def main(args):
    if args[:1] == ["--from"]:
        todo = STEPS[STEPS.index(args[1]):]
    else:
        bad = [a for a in args if a not in STEPS]
        if bad:
            sys.exit(f"unknown step {bad[0]}; there are {', '.join(STEPS)}")
        todo = [s for s in STEPS if s in args or not args]
    for s in todo:
        t = time.time()
        print(f"== {s}", flush=True)
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(f"ground_{s}.py"))], check=True)
        print(f"   {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
