#!/bin/sh
# From the parts to a scene for the line: pack, slim, look what can be seen, leave out the rest, cut into cells with levels of detail.   engine/tools/all.sh <name> [pixels]
# Wants the page on 5200 (vite -c engine/vite.config.ts) and the graphics card for half a minute (tools/gpu.sh).
set -e
N="${1:?name}"; P="${2:-1.5}"; HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"
CPU="taskset -c 0-11,24-35 nice -n 19 node --max-old-space-size=24000"; export SF_THREADS="${SF_THREADS:-20}" UV_THREADPOOL_SIZE=16
$CPU engine/tools/pack.ts "$N-raw" ${PARTS_LIST:-ground houses landmarks items people props traffic coupe trees wires} --slim "$P"
GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/mark.mjs "$N-raw" 800
$CPU engine/tools/unite.ts "$N-raw"
$CPU engine/tools/cull.ts "$N-raw" "$N" 4000000
$CPU engine/tools/cells.ts "$N"
GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/sight.mjs "$N"
GPU_FIRST=1 GPU_WAIT=1200 tools/gpu.sh node engine/tools/opening.mjs "$N"
