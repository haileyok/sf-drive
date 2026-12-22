#!/bin/sh
# A city of tiles from its parts to what the page loads.   engine/tools/city.sh <name> "<i,j> <i,j> ..." [pixels]
# Parts that are cut into tiles are taken as such (parts/<part>@<i>_<j>, parts/<part>@far), of the others only what lies in a tile (pack.ts --clip). What moves goes with `far`.
# Wants the page on 5200 (vite -c engine/vite.config.ts) and now and then the graphics card (tools/gpu.sh). SF_FAR=no leaves out the far city, SF_FROM=<step> begins later (world pack mark cull cells).
set -e
N="${1:?name}"; TILES="${2:?tiles}"; PX="${3:-1.5}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"; BASE="${SF_ENGINE:-$HOME/scratch-ref/sf-drive/engine}"; PARTS="$BASE/parts"
export SF_THREADS="${SF_THREADS:-20}" UV_THREADPOOL_SIZE=16; CPU="taskset -c 0-11,24-35 nice -n 19 node --max-old-space-size=60000"; STILL="ground houses landmarks items people props trees wires"; MOVES="${MOVES:-traffic coupe}"; FROM="${SF_FROM:-world}"; ALL="$TILES"; [ "$SF_FAR" = no ] || ALL="$TILES far"
key() { echo "$1" | tr , _; }
# which parts a tile has: its own, else the whole one, clipped
parts() { P=""; C=""; for p in $STILL; do if [ -f "$PARTS/$p@$(key "$1")/part.json" ]; then P="$P $p@$(key "$1")"; elif [ -f "$PARTS/$p/part.json" ]; then P="$P $p"; C="$C,$p"; fi; done; [ "$1" = far ] && P="$P $MOVES"; return 0; }
at() { case "world pack mark cull cells opening" in *"$FROM"*"$1"*) return 0;; *) [ "$FROM" = "$1" ];; esac; }
if at world; then W=""; for t in $ALL; do parts "$t"; W="$W $P"; done; $CPU engine/tools/world.ts "$N" $(echo $W | tr ' ' '\n' | sort -u); fi
S=""; R=""; for t in $ALL; do S="$S $N@$(key "$t")"; R="$R $N@$(key "$t")-raw"; done
if at pack; then for t in $ALL; do parts "$t"; echo "== $t:$P"; $CPU engine/tools/pack.ts "$N@$(key "$t")-raw" $P --slim "$PX" --world "$N" --tile "$t" ${C:+--clip "${C#,}"}; done; fi
if at mark; then for t in $ALL; do GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/mark.mjs "$N@$(key "$t")-raw" 500 | tail -1; done; $CPU engine/tools/unite.ts $R; fi
if at cull; then for t in $ALL; do $CPU engine/tools/cull.ts "$N@$(key "$t")-raw" "$N@$(key "$t")" 2000000; done; fi
if at cells; then $CPU engine/tools/cells.ts "$N" $S; fi
GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/sight.mjs "$N"
GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/opening.mjs "$N"
