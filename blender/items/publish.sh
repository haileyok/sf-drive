#!/bin/bash
# Items are built and looked at in a staging folder; this copies them to the live one: pictures and models first, the lists last. ITEMS_PLACED: the placement by which the packs are made. The packs
# (lib/<pack>.sfm) are only for the tools and stay in the staging folder.
# ITEMS_LIVE: another place than public/, for a map that is still being put together.
# Every file is written beside its place and then moved over it, so nobody reads half a file.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; LIVE="${ITEMS_LIVE:-$HERE/../../public/assets/items}"; STAGE="${ITEMS_OUT:-$HOME/scratch-ref/sf-drive/work/items/stage}"
ITEMS_OUT="$STAGE" "$HOME/scratch-ref/sf-drive/venv/bin/python" "$HERE/check.py"
ITEMS_OUT="$STAGE" "$HOME/scratch-ref/sf-drive/venv/bin/python" "$HERE/bundle.py"
mkdir -p "$LIVE/1k" "$LIVE/surf/1k"
put() { cmp -s "$1" "$2" || { cp "$1" "$2.new" && mv "$2.new" "$2" && echo "live: $(basename "$2")"; }; }
for f in "$STAGE"/labels*.webp "$STAGE"/1k/*.webp "$STAGE"/surf/*.* "$STAGE"/surf/1k/*.webp "$STAGE"/first.*.sfm; do put "$f" "$LIVE/${f#"$STAGE"/}"; done
for f in "$STAGE"/lib/*.l[012].sfm; do put "$f" "$LIVE/lib/$(basename "$f")"; done
put "$STAGE/labels.json" "$LIVE/labels.json"
put "$STAGE/packs.json" "$LIVE/packs.json"
put "$STAGE/catalogue.json" "$LIVE/catalogue.json"
