#!/bin/sh
# What moves, for the whole city: traffic (lanes and signals by tile, the cars from afar by night), packed with the walkers and the coupe as they are (export/walkers.mjs makes the crowd).   engine/tools/movers.sh <city>      after props and ground of all tiles
set -e
C="${1:?city}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"; B="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"
SF_TILES="$(tr '\n' ' ' < "$B/tiles_order.txt")" node engine/export/traffic.mjs; node engine/export/streams.mjs; node engine/export/traffic.mjs
node engine/tools/world.ts "$C" traffic coupe walkers; node --max-old-space-size=24000 engine/tools/pack.ts "$C@movers" traffic coupe walkers --slim 1.5 --world "$C" --bare
