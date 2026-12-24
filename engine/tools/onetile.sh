#!/bin/sh
# One tile from its parts to what the page loads: materials, packing, levels of detail.   engine/tools/onetile.sh <city> <i,j> [pixels]
# Takes each part in its fine finish (parts/) where it is there, else in the plain one (parts_plain/).
set -e
C="${1:?city}"; T="${2:?tile}"; PX="${3:-1.5}"; I="$(echo "$T" | tr , _)"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"; B="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"; P=""
# a tile built by hand from a finer scene: its name lies in scene/<city>.given
if [ -f "$B/scene/$C.given/$I" ]; then exec node --max-old-space-size=24000 engine/tools/tile.ts "$C" "$T" "$(cat "$B/scene/$C.given/$I")"; fi
for p in ground houses landmarks items props trees grass wires tunnel; do if [ -f "$B/parts/$p@$I/part.json" ] || [ -f "$B/parts_plain/$p@$I/part.json" ]; then P="$P $p@$I"; fi; done
[ -n "$P" ] || { echo "$I: nothing there"; exit 0; }
node engine/tools/world.ts "$C" $P; node --max-old-space-size=16000 engine/tools/pack.ts "$C@$I-raw" $P --slim "$PX" --world "$C" --tile "$T" --bare
node --max-old-space-size=20000 engine/tools/tile.ts "$C" "$T" "$C@$I-raw"; rm -r "$B/scene/$C@$I-raw"; if [ -d "$B/scene/$C@$I-raw.old" ]; then rm -r "$B/scene/$C@$I-raw.old"; fi
