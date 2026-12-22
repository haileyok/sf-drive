#!/bin/sh
# Puts the engine's page and one small scene where visitors get it: <play>/share/engine.   engine/tools/deploy.sh <scene>
set -e
N="${1:?scene}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; BASE="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"; TO="${SF_SHARE:-$HOME/scratch-ref/sf-drive/play/share}/engine"
cd "$HERE"; rm -rf "$BASE/dist.new"; SF_OUT="$BASE/dist.new" node_modules/.bin/vite build -c engine/vite.config.ts --logLevel warn
cp -al "$BASE/ship/$N" "$BASE/dist.new/columbus"
[ -d "$TO" ] && { rm -rf "$BASE/dist.old"; mv "$TO" "$BASE/dist.old"; }
mv "$BASE/dist.new" "$TO"; du -sh "$TO/columbus" | cut -f1
