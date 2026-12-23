#!/bin/sh
# Puts the engine's page and one small scene where visitors get it: <play>/share/engine.   engine/tools/deploy.sh <scene, or keep: only the page is new>
set -e
N="${1:?scene}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; BASE="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"; TO="${SF_SHARE:-$HOME/scratch-ref/sf-drive/play/share}/engine"
cd "$HERE"; rm -rf "$BASE/dist.new"; SF_OUT="$BASE/dist.new" node_modules/.bin/vite build -c engine/vite.config.ts --logLevel warn
FROM="$BASE/ship/$N"; if [ "$N" = keep ]; then FROM="$TO/columbus"; fi; [ -d "$FROM" ]; C="$BASE/dist.new/columbus"; mkdir "$C"
# packs and tiles are called by what is in them and never change: links will do. All else (the index, the lists, bags of small pictures) is written again in place by the next build, which must not reach
# whoever plays: once a new index asked for packs that weren't there, and the page stayed at 93 %
for e in "$FROM"/*; do case "$(basename "$e")" in packs | tiles) cp -al "$e" "$C/";; *) cp -a "$e" "$C/";; esac; done
# who plays just now goes on asking for the old city's files: they stay beside the new ones, whose names tell what is in them (made more than two days ago they go)
for d in packs tiles; do if [ -d "$TO/columbus/$d" ] && [ -d "$BASE/dist.new/columbus/$d" ]; then (cd "$TO/columbus/$d" && find . -type f -mtime -2 -print0) | (cd "$TO/columbus/$d" && xargs -0 -r cp -al --update=none --parents -t "$BASE/dist.new/columbus/$d"); fi; done
# everything the index names must be there
node -e 'const f=require("fs"),b=process.argv[1],j=JSON.parse(f.readFileSync(b+"/cells.json","utf8")),m=j.names.filter((n)=>!f.existsSync(`${b}/packs/${n}.bin`)).length+(j.tiles??[]).filter((t)=>!f.existsSync(`${b}/tiles/${t[1]}.json.gz`)).length;if(m){console.error(m+" files are missing");process.exit(1)}' "$BASE/dist.new/columbus"
[ -d "$TO" ] && { rm -rf "$BASE/dist.old"; mv "$TO" "$BASE/dist.old"; }
mv "$BASE/dist.new" "$TO"; du -sh "$TO/columbus" | cut -f1
