#!/bin/bash
# run.sh <folder for lists> <trees.<hash>.json>: whatever stands wrongly on its ground, after streets.py or streets_walls.py and before walks.py. Needs SF_RAW, SF_WORK, SF_OUT and ITEMS_OUT.
#   floating   what stands over the edge of a wall steps back onto it
#   yards      no car on a bed, no tree in a playground, trees on squares clear of tubs and benches and with a grate
#   beds, bare, room, soft   no tree straight out of the pavement: a step of up to 1.2 m gives it room for a bed, or 3 m bring it onto soil, or it goes
#   canopies   no crown through the marquee or cornice of a landmark: a step along the sidewalk, or it goes
#   no_grate   on squares, where no grate fits, the game's own bed
#   road       nothing of all this, nor of streets_hand.py, put a tree onto the asphalt: ends with 1 if so. Run it alone after a change by hand
#   lay        the plane of each open bed, so that the pavement meets its slabs all round. All of it goes by the drawn ground: run it when ground_mesh.py is through
# Then: walks.py, roadwear.py --beds. data/woods.bin is made here.
H=$(cd "$(dirname "$0")" && pwd); P="${PY:-python} -W ignore -u"; set -e; T=$(realpath "$2"); mkdir -p "$1"; cd "$1"
$P $H/floating.py --write; $P $H/yards.py --write
$P $H/beds.py; $P $H/bare.py; HALF=.52 ROOM=.75 $P $H/room.py bare.json --write
$P -c "import json; json.dump([[*q[:3], 9, 2, .5] for q in json.load(open('bare_left.json'))], open('left.json', 'w'))"; $P $H/under.py left.json; $P $H/soft.py left_c.json --write
woods() { (cd $H/../.. && node tools/woods.mjs "$SF_OUT" "$T"); }                # which look each tree has, as the game picks it
woods; $P $H/canopies.py "$T" --write; woods; $P $H/canopies.py "$T"
$P $H/yards.py --write; $P $H/beds.py; $P $H/no_grate.py --write; $P $H/lay.py "$T" --write; woods
$P $H/road.py
