#!/bin/bash
# Ground north of the city's tiles, for the engine's rings C and D: the city's pipeline on a core of its own, z 2560 to 4096 and x 0 to 1536
# (tiles i 0..5, j 10..15; the aerial wants a square core). ground.mjs takes the far tiles it writes ($SF_GROUND_NORTH, j 10..12 hold land).
# The steps as they were run for the first build (by hand, one after the other); CPU only. Lidar and aerial pieces it lacks go to $SF_RAW.
#
#   engine/export/north/build.sh [<sandbox>]
set -e
W=$HOME/scratch-ref/sf-drive
N=${1:-$W/engine/north}
R7=$W/round7
HERE=$(cd "$(dirname "$0")" && pwd)
P=$(cd "$HERE/../../../pipeline" && pwd)
export SF_CORE=0,6,10,16 SF_RAW=$W/raw SF_WORK=$N/work SF_OUT=$N/data SF_PROCS=${SF_PROCS:-12} PYTHONPATH=$P
export NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$N/work" "$N/data/buildings" "$N/log"
py() { (cd "$P" && taskset -c "${CORES:-0-11,24-35}" nice -n 19 "$W/venv/bin/python" -W ignore -u "$@"); }

py heightfield.py
py lidar_fetch.py
py lidar_dsm.py
# yards need BUILDINGS' lotline.json, which this core has not got: none here
py ground.py aerial curbs wild yards classes surface points
# BUILDINGS' houses of ring C (work/houses/ringc), shops and doors none
cp "$W"/work/houses/ringc/out/buildings/* "$N/data/buildings/"
echo '{}' > "$N/work/shops.json"
echo '[]' > "$N/work/doors.json"
py -c "import ground_mesh as gm; from ground_io import put; from common import WORK; put(WORK / 'ground_houses.pkl', gm.under_houses())"
py ground.py drops decks
# no tunnels, wells or portals up here (ground_wells.py also reaches for the city's own places, outside this grid)
py -c "from ground_io import put; from common import WORK; put(WORK / 'ground_wells.pkl', dict(cut=[], under=[], portals=[], meshes={}, rails={}))"
# round7's heights wherever round7 has them (BUILDINGS' houses stand on them), and its canopy
py "$HERE/heights.py" "$R7/work"
# what the city's run made once for all of it: the parking lots' plan and the footprints with their years
cp "$W/work/lots.json" "$N/work/"
cp "$R7/work/bld_final.pkl" "$N/work/"
# what ground_mesh.main prepares before it meshes, which ground_far reads
py -c "
import ground_mesh as gm, ground_lots, ground_yards
from ground_io import put
from common import WORK
put(WORK / 'ground_trails.pkl', gm.trails())
put(WORK / 'ground_lots.pkl', ground_lots.plan())
put(WORK / 'ground_lot_banks.pkl', ground_lots.banks())
put(WORK / 'ground_shore.npy', gm.shore())
put(WORK / 'ground_yards_paved.pkl', ground_yards.paved())
"
py ground_far.py 0_10 1_10 2_10 3_10 4_10 5_10 0_11 1_11 2_11 3_11 4_11 5_11 0_12 1_12 2_12 3_12 4_12 5_12
