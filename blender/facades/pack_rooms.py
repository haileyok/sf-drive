"""Packs the rendered rooms (rooms.py) and the things on the sill (sill.py) into public/assets/facades/w_{i}.webp, 512 px.

Layers 0..75: rooms times lights, in the order of `ROOM_LAYERS` in src/buildings/layers.ts. value = (radiance / 4)^(1/2.2); a group of lamps
is scaled to a mean of 0.3 (less in some shops), daylight to ten times the radiance behind a window of radiance 1. Layers 76..79: sill.py, colour^(1/2.2) and alpha.
Layers 80..111: sixteen more shops.

  python blender/facades/pack_rooms.py <indir> [outdir]
"""
import os
import sys

import numpy as np
from PIL import Image

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "../../public/assets/facades/")
HOME, REST = (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19), (8, 9, 10, 11, 12, 13, 14, 15)
order = [(r, g) for r in HOME for g in ("day", "ceil", "lamp", "tv", "hall")] + [(r, g) for r in REST for g in ("day", "ceil")]

LEVEL = {20: 0.24, 32: 0.13, 33: 0.22}   # rooms that are meant to be dark


def small(a):
    return np.stack([np.asarray(Image.fromarray(a[..., c]).resize((512, 512), Image.LANCZOS)) for c in range(a.shape[-1])], -1)


# the sills keep their place, the shops that came later stand behind them
order += [None] * 4 + [(r, g) for r in range(20, 36) for g in ("day", "ceil")]
for i, o in enumerate(order):
    if not o:
        continue
    r, g = o
    a = np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}.npy")), 0)  # first row = floor, like v = 0
    if np.median(a) < 1e-5:  # a kitchen has no such lamp
        a = np.maximum(small(np.load(f"{src}/room_{r:02d}_ceil.npy")), 0)
    k = 10.0 if g == "day" else LEVEL.get(r, 0.30) / np.minimum(a, 4 * np.median(a.mean(-1)) + 1).mean()
    if "-v" in sys.argv:
        print(i, r, g, "mean", (a.mean() * k).round(3), "p5", np.percentile(a.mean(-1) * k, 5).round(3), "p95", np.percentile(a.mean(-1) * k, 95).round(2), "k", round(float(k), 2))
    Image.fromarray((np.clip(a * k / 4, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(f"{out}/w_{i}.webp", quality=92 if r in LEVEL else 84, method=6)
for n in range(4):
    a = np.load(f"{src}/sill_{n}.npy"); al = np.clip(small(a[..., 3:]), 0, 1)
    c = small(a[..., :3]) / np.maximum(al, 0.02)
    # colour runs on under the transparent part, so that filtering doesn't draw a dark rim
    for _ in range(12):
        hole = al[..., 0] < 0.05
        nb = [np.roll(np.where(hole[..., None], 0, c), s, ax) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]; wt = [np.roll(~hole, s, ax)[..., None].astype(np.float32) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]
        q = sum(wt); c = np.where(hole[..., None] & (q > 0), sum(nb) / np.maximum(q, 1), c); al = np.where(hole[..., None] & (q > 0), 0.051, al)
    al = np.clip(small(a[..., 3:]), 0, 1)
    im = np.dstack([np.clip(c, 0, 1) ** (1 / 2.2), al])
    Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(f"{out}/w_{order.index(None) + n}.webp", quality=88, method=6, exact=True)
print(len(order), "layers")
