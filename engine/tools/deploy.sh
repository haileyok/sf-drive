#!/bin/sh
# Puts the engine's page and one small scene where visitors get it: <play>/share/engine.   engine/tools/deploy.sh <scene, or keep: only the page is new>
set -e
N="${1:?scene}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; BASE="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"; TO="${SF_SHARE:-$HOME/scratch-ref/sf-drive/play/share}/engine"
cd "$HERE"; rm -rf "$BASE/dist.new"; SF_OUT="$BASE/dist.new" node_modules/.bin/vite build -c engine/vite.config.ts --logLevel warn
if [ "$N" = keep ]; then [ -d "$TO/columbus" ]; cp -al "$TO/columbus" "$BASE/dist.new/columbus"; else cp -al "$BASE/ship/$N" "$BASE/dist.new/columbus"; fi
# who plays just now goes on asking for the old city's files: they stay beside the new ones, whose names tell what is in them (made more than two days ago they go)
for d in packs tiles; do if [ -d "$TO/columbus/$d" ] && [ -d "$BASE/dist.new/columbus/$d" ]; then (cd "$TO/columbus/$d" && find . -type f -mtime -2 -print0) | (cd "$TO/columbus/$d" && xargs -0 -r cp -al --update=none --parents -t "$BASE/dist.new/columbus/$d"); fi; done
[ -d "$TO" ] && { rm -rf "$BASE/dist.old"; mv "$TO" "$BASE/dist.old"; }
mv "$BASE/dist.new" "$TO"; du -sh "$TO/columbus" | cut -f1
