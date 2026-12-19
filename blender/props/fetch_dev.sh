#!/bin/bash
# HDRIs (Poly Haven, CC0) for props.html only; the game does not use them.
cd "$(dirname "$0")/../../public/assets" && mkdir -p props/_dev && cd props/_dev
u=https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k
[ -f env.hdr ] || curl -fsS -A "Mozilla/5.0" -o env.hdr $u/kloofendal_48d_partly_cloudy_puresky_2k.hdr
[ -f street.hdr ] || curl -fsS -A "Mozilla/5.0" -o street.hdr $u/wide_street_01_2k.hdr
