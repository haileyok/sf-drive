"""Ring C north of the map's tiles, for the engine only: the rows from z = 2560 (where round7's tiles end, at Filbert) to about 2850, x 200 to 1000 (Washington
Square's north side, Saints Peter and Paul's neighbours, Greenwich and Lombard). Footprints, parts and heights by the map's own pipeline (pipeline/buildings*.py:
the city's footprints and OSM aligned to the 2023 lidar, roofs from it, walls classed against neighbours and curbs, use and style from the assessor's roll), run
on round7's work files for these rows alone. The lidar and the ground of round7 reach z = 2860 (core plus margin), so the rows stop there.

  ~/scratch-ref/sf-drive/venv/bin/python engine/export/houses_ringc.py

Reads round7/work through links in work/houses/ringc/work (nothing is written there but this run's own files: bld_shapes.pkl, bld_final.pkl), writes
work/houses/ringc/out/buildings/<i>_<j>.json in the tiles' format (engine/export/houses.ts reads them besides round7's).
Left out against the map's tiles: doors and steps (buildings_doors), the later cuts (slabs, roofs on posts), the far city. No ground tiles exist up here, so
the walls stand on the surface they would be made from (round7's ground_h_final) plus a kerb.
"""
import os
import sys
from pathlib import Path

HOME = Path.home()
R7W = HOME / "scratch-ref/sf-drive/round7/work"
HERE = HOME / "scratch-ref/sf-drive/work/houses/ringc"
WORK, OUT = HERE / "work", HERE / "out"
BOX = (200.0, 2560.0, 1000.0, 2850.0)  # what is written: buildings whose middle is in here
KEEP = (160.0, 2520.0, 1040.0, 2860.0)  # what is made: these, and their neighbours
LINK = ["bld_assessor.pkl", "bld_centerlines.pkl", "bld_curbs.pkl", "bld_footprints.pkl", "bld_landuse.pkl", "bld_osm.pkl", "bld_parcels.pkl", "bld_tall.pkl",
        "bld_stage1.pkl", "dsm05.npy", "low05.npy", "multi05.npy", "ground_h.npy", "ground_h_final.npy", "road_polygons.pkl", "aerial_core.npy"]

WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
for f in LINK:
    (WORK / f).unlink(missing_ok=True)
    (WORK / f).symlink_to(R7W / f)
os.environ |= {"SF_WORK": str(WORK), "SF_OUT": str(OUT), "SF_RAW": str(HOME / "scratch-ref/sf-drive/raw"), "SF_PROCS": os.environ.get("SF_PROCS", "12")}
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

import buildings as B  # noqa: E402
import buildings_data as D  # noqa: E402
import buildings_edges as E  # noqa: E402
import buildings_ground as GR  # noqa: E402
import buildings_shapes as S  # noqa: E402
import buildings_trees as TR  # noqa: E402
from common import CORE, tile_of  # noqa: E402
from heightfield import H  # noqa: E402

log = S.log
S.KEEP = shapely.box(*KEEP)
recs = S.build(reuse=True)  # outlines and roofs of what KEEP holds, from round7's stage 1
recs = [r for r in recs if r["id"] not in B.GONE]
first, n = [], 0
for r in recs:
    first.append(n)
    n += len(r["parts"])
log("walls ...")
# drawn: round7's tiles and these rows; a neighbour anywhere else hides nothing
E.CORE = (CORE[0], CORE[1], CORE[2], BOX[3])
sur = E.Surroundings(recs, D.curb_lines())
drawn = shapely.union(shapely.box(*CORE), shapely.box(*BOX))
c = shapely.centroid(np.array([r["poly"] for r in recs]))
out = ~shapely.contains(drawn, c)
sur.up |= out[sur.rec]
B.G.update(recs=recs, first=first, sur=sur)
for k in range(len(recs)):
    recs[k]["edges"] = B._edges(k)[1][0]
# no ground tiles are drawn up here (ground_height reads the map's): the surface they are made from, the pavement a kerb above it
GR.ground_y = lambda x, z, normal=False: H.sample(x, z) + 0.15
GR.settle(recs, log)
log("attributes ...")
B.attributes(recs)
B.afloat(recs)
TR.clear(recs, [bool(r.get("wood")) for r in recs], log)
B.roof_colours(recs)
marks = {}  # the pipeline's landmarks are none of these rows; the engine's (Saints Peter and Paul) take their houses out themselves (houses.ts, underLandmarks)
B.CORE = BOX
B.tiles = lambda: sorted({tile_of(x, z) for x in (BOX[0], BOX[2] - 0.01) for z in (BOX[1], BOX[3] - 0.01)} | {tile_of(x, z) for x in np.arange(BOX[0], BOX[2], 64) for z in np.arange(BOX[1], BOX[3], 64)})
B.emit(recs, marks)
log("done:", sum(BOX[0] <= r["poly"].centroid.x < BOX[2] and BOX[1] <= r["poly"].centroid.y < BOX[3] for r in recs), "buildings in the rows")
