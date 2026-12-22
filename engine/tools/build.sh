#!/bin/sh
# Builds the two helpers for scene files. They run here only, nothing of them goes into the page.
# REF: folder with the sources of tinybvh (github.com/jbikker/tinybvh, MIT) and bc7enc_rdo (github.com/richgel999/bc7enc_rdo, MIT or public domain).
set -e
REF="${REF:-$HOME/scratch-ref/sf-drive/engine/ref}"; BIN="${BIN:-$HOME/scratch-ref/sf-drive/engine/bin}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$BIN"
g++ -O3 -march=native -ffast-math -I "$REF/bc7enc_rdo" "$HERE/texpack.cpp" "$REF/bc7enc_rdo/bc7enc.cpp" -o "$BIN/texpack"
g++ -O3 -march=native -std=c++20 -pthread -I "$REF/tinybvh" "$HERE/bvh.cpp" -o "$BIN/bvh"
