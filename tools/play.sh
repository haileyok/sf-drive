#!/bin/bash
# A frozen copy to play in while work goes on: builds what is in this tree now (or in $SRC), copies the map data, and switches over when all is there.
#   STAY=1 tools/play.sh   -> builds and copies only, to be looked at first; then `ln -sfn <folder> next && mv -Tf next current` in that place
#   PUB=<folder with data/ and assets/>: takes the map from there instead of public/; PLAY=<folder>: makes the copy in there instead of beside the ones that are played
#   tools/play.sh            -> ~/scratch-ref/sf-drive/play/current, served on 127.0.0.1:5190 by `node tools/serve.mjs`
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=${SRC:-$REPO}
PUB=${PUB:-$REPO/public}
P="${PLAY:-$HOME/scratch-ref/sf-drive/play}"
D="$P/$(date +%m%d-%H%M)"
mkdir -p "$D"
( cd "$SRC" && npx vite build --configLoader native --outDir "$D" --emptyOutDir --logLevel warn )
# without what only the workshop needs: staging folders, lock files and the item packs from before they were split
OLD=$(cd "$PUB/assets/items/lib" && ls | grep -vE '\.l[012]\.sfm$' | sed 's#^#--exclude=/assets/items/lib/#')
rsync -aL --exclude=/data/backdrop.sfm --exclude=/data/buildings_far.sfm --exclude='/assets/_*' --exclude='.*' $OLD "$PUB/data" "$PUB/assets" "$D/"
taskset -c 0-11,24-35 nice -n 19 "$HOME/scratch-ref/sf-drive/venv/bin/python" "$REPO/tools/squeeze.py" "$D/data"      # smaller copies of the largest files
taskset -c 0-11,24-35 nice -n 19 "$HOME/scratch-ref/sf-drive/venv/bin/python" -B "$REPO/tools/first_maps.py" "$D/data"      # what a visit begins with of the maps of the whole city
taskset -c 0-11,24-35 nice -n 19 "$HOME/scratch-ref/sf-drive/venv/bin/python" -B "$REPO/pipeline/buildings_first.py" "$D/data"      # the far houses of the first picture in one file
taskset -c 0-11,24-35 nice -n 19 "$HOME/scratch-ref/sf-drive/venv/bin/python" "$REPO/tools/squeeze_ground.py" "$D/data"      # the ground's tiles: half as large
UV_THREADPOOL_SIZE=24 taskset -c 0-11,24-35 nice -n 19 node "$REPO/tools/brotli.mjs" "$D"
[ -f "$D/index.html" ] && [ -d "$D/data/ground" ]
( cd "$REPO" && [ "$(nice)" -le 5 ] && tools/gpu.sh node tools/first_files.mjs "$D" ) || echo "play.sh: no list of the first files, the first picture comes later" >&2      # what index.html asks for at once
[ -n "$STAY" ] && { echo "$D (not switched over: STAY is set)"; exit; }
ln -sfn "$D" "$P/next" && mv -Tf "$P/next" "$P/current"
ls -1dt "$P"/[0-9]* | tail -n +3 | xargs -r rm -rf      # the last two stay
echo "$D"
