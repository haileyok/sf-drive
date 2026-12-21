#!/bin/bash
# Rebuild every landmark: room pictures -> texture sheets -> one GLB per script, strictly one after the other (they share manifest.json).
#   blender/landmarks/build_all.sh [--sheet] [--rooms]     --rooms renders the lit interiors again (needed once, results stay in $SF_SCRATCH)
# A script that fails is reported at the end; the others still run.
set -u
cd "$(dirname "$0")"
SF=${SF_SCRATCH:-$HOME/scratch-ref/sf-drive}
BL=${BLENDER:-$SF/tools/blender-5.3.1-linux-x64/blender}
RUN="taskset -c 0-11,24-35 nice -n 19"
SHEET=""; ROOMS=0
for a in "$@"; do case $a in --sheet) SHEET=--sheet;; --rooms) ROOMS=1;; esac; done
bad=()
[ $ROOMS = 1 ] || [ ! -f "$SF/work/props/landmarks/rooms/hall.npy" ] && { $RUN "$BL" -b --factory-startup -P rooms.py || exit 1; }
for t in textures castro_sheets coit_sheets grace_sheets; do $RUN "$SF/venv/bin/python" $t.py || exit 1; done
for s in transamerica california_555 salesforce fremont_181 millennium california_101 sutro_tower city_hall castro_theatre ferry_building coit_tower grace_cathedral st_marys_cathedral palace_hotel flood_building opera_house davies_hall old_mint sfmoma hallidie_building emporium_dome; do
    echo "== $s"
    out=$($RUN "$BL" -b --factory-startup -P $s.py -- $SHEET 2>&1); echo "$out" | grep -E "^\[kit|Error|Traceback" | tail -n 8
    echo "$out" | grep -q "Traceback" && bad+=("$s")
done
[ ${#bad[@]} = 0 ] || { echo "FAILED: ${bad[*]}"; exit 1; }
