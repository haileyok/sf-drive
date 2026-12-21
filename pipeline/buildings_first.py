"""The far part of the town that the first picture shows, in one file: python pipeline/buildings_first.py <data folder>   (tools/play.sh runs it on every copy)

data/buildings/first.bin   u32 length of the list, the list {tile: [from, bytes]} as JSON, then the pages of these tiles ({i}_{j}.json) one after the other

A visit begins at START with the view ahead, and the street waits for every tile in that picture (`Houses.around`). Asked for one by one, two hundred of them cost two hundred
round trips. Which ones: the same questions as `Houses.first` (src/buildings/houses.ts) asks with `Horizon` (src/core/view.ts, around.ts), so change them together; a tile that is wanted
all the same comes by itself. Only what lies beyond NEAR, where nothing finer than level 3 follows: the nearer ones are read again and again.
Needs height.bin, solid.png and the tiles.
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

START, YAW, AHEAD = (-1560.0, -250.0), math.radians(80), 0.8       # main.ts, houses.ts
NEAR, TILE, I0, I1, J0, J1 = 1400, 256, -14, 9, -13, 10
AROUND, FINE, GROW = 768, 50, math.log(1.025)
STEPS = FINE + math.ceil(math.log(5200 / 102) / GROW)
DIST = np.array([4 + 2 * s if s < FINE else 102 * math.exp((s - FINE + 1) * GROW) for s in range(STEPS)])


def main(data):
    m = json.loads((data / "height.json").read_text()); nx, nz, x0, z0, step = (m[k] for k in ("nx", "nz", "x0", "z0", "step"))
    ground = np.fromfile(data / "height.bin", "<u2").reshape(nz, nx) * m["scale"] + m["base"]
    house = np.asarray(Image.open(data / "solid.png")); assert house.shape == (nz, nx), house.shape
    top = ground - 0.4 + house * 0.5; thin = minimum_filter(top, 3)
    # how high the highest of every tile stands; the map of the houses ends at 127 m
    i, j = (np.floor((a + np.arange(n) * step) / TILE).astype(int) for a, n in ((x0, nx), (z0, nz)))
    roofs = np.full((J1 - J0, I1 - I0), -1e3); peak = np.where(house == 255, 1e3, ground + house * 0.5); J, I = np.meshgrid(j - J0, i - I0, indexing="ij"); on = (J >= 0) & (J < J1 - J0) & (I >= 0) & (I < I1 - I0)
    np.maximum.at(roofs, (J[on], I[on]), peak[on])
    want = {}
    # she stands at the start and is seen from behind; both places count
    for back, high in ((0, 1.7), (3.2, 2.2)):
        ex, ez = START[0] - math.sin(YAW) * back, START[1] - math.cos(YAW) * back; ey = ground[round((ez - z0) / step), round((ex - x0) / step)] + high
        w = np.arange(AROUND) / AROUND * 2 * math.pi; u, v = ((e - o) / step + 0.5 + f(w)[:, None] / step * DIST for e, o, f in ((ex, x0, np.sin), (ez, z0, np.cos)))
        ok = (u > 0) & (v > 0) & (u < nx) & (v < nz); t = np.where(ok, thin[np.clip(v, 0, nz - 1).astype(int), np.clip(u, 0, nx - 1).astype(int)] - ey - 0.3, -1e9) / DIST
        slope = np.maximum.accumulate(np.maximum(t, -1e3), 1)
        for q in range(J1 - J0):
            for p in range(I1 - I0):
                bx, bz, high_ = (I0 + p) * TILE, (J0 + q) * TILE, min(420, roofs[q, p] + 6)
                far = math.sqrt(max(bx - ex, 0, ex - bx - TILE) ** 2 + max(bz - ez, 0, ez - bz - TILE) ** 2 + max(0, ey - high_) ** 2)
                dx, dz = bx + TILE / 2 - ex, bz + TILE / 2 - ez; d = math.hypot(dx, dz)
                if far <= NEAR or abs((math.atan2(dx, dz) - YAW + 3 * math.pi) % (2 * math.pi) - math.pi) >= AHEAD + math.asin(min(1, 0.71 * TILE / d)): continue
                slack = min(40, max(8, far * 0.04)) * 1.6; r = TILE * math.sqrt(2) / 2 + slack; near = d - r; up = high_ + slack * 0.15 + 0.2 - ey - 0.3
                t = up / (near if up > 0 else d + r) + 0.004; s = min(STEPS - 1, FINE - 1 + math.floor(math.log(near / 102) / GROW)); mid, half = math.atan2(dx, dz) / (2 * math.pi) * AROUND, math.asin(min(1, r / d)) / (2 * math.pi) * AROUND
                if (slope[np.arange(math.floor(mid - half), math.ceil(mid + half) + 1) % AROUND, s] <= t).any(): want[f"{I0 + p}_{J0 + q}"] = far
    of, pages = {}, bytearray()
    for t in sorted(want, key=lambda t: (int(t.split("_")[1]), int(t.split("_")[0]))):          # neighbours beside each other: they pack better
        f = data / "buildings" / f"{t}.json"
        if f.exists(): b = f.read_bytes(); of[t] = [len(pages), len(b)]; pages += b
    head = json.dumps(of, separators=(",", ":")).encode(); out = data / "buildings/first.bin"; new = out.with_suffix(".new")
    new.write_bytes(struct.pack("<I", len(head)) + head + pages); new.rename(out)
    print(f"first.bin: {len(of)} tiles in the first picture, {len(pages) / 1e6:.1f} MB before packing")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
