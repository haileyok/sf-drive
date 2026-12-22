"""What hides things behind it: public/data/solid.png, on the grid of height.bin (row 0 = first row of height.bin).

  value / 2 = metres of solid house above the ground, rounded down, at most 127; 0 where the cell isn't covered by a house from edge to edge.
Read by src/core/view.ts, which draws nothing that lies behind these houses and the hills. Everything here errs on the low side: walls end at
the eaves, and a cell counts only when it and its neighbours at 1 m are inside. Run it after the buildings or the ground changed.
Houses that a landmark replaces are left out: those with "landmark" in the building tiles and those in "replaces" of the landmarks' manifest
(assets/landmarks/manifest.json beside the data folder, or SF_LANDMARKS=<manifest>); without a manifest it refuses to run.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import minimum_filter
from shapely.geometry import Polygon

from common import OUT

TILE = 256


def main():
    m = json.loads((OUT / "height.json").read_text())
    nx, nz, x0, z0, step = m["nx"], m["nz"], m["x0"], m["z0"], m["step"]
    ground = m["base"] + m["scale"] * np.fromfile(OUT / "height.bin", "<u2").reshape(nz, nx).astype(np.float32)
    man = Path(os.environ.get("SF_LANDMARKS", OUT.parent / "assets/landmarks/manifest.json"))
    if not man.is_file():
        sys.exit(f"occluders: no landmarks' manifest at {man}: the houses the landmarks replace would hide what stands behind them (SF_LANDMARKS=<manifest>)")
    gone = {str(k) for k in json.loads(man.read_text()).get("replaces", {})}
    met = set()
    shapes, skipped = [], 0
    for f in sorted((OUT / "buildings").glob("*.json")):
        try:
            i, j = map(int, f.stem.split("_"))
        except ValueError:
            continue
        for b in json.loads(f.read_text())["buildings"]:
            if b.get("landmark") or str(b["id"]) in gone:
                met.add(str(b["id"]))
                skipped += 1
                continue
            up = b["base"] + 2.0
            for p in sorted(b["parts"], key=lambda p: p["y0"]):
                if p["y0"] > up:
                    skipped += 1
                    continue
                up = max(up, p["y1"] + 0.5)
                r = np.array(p["ring"], np.float64).reshape(-1, 2) + (i * TILE, j * TILE)
                g = Polygon(r)
                if not g.is_valid:
                    g = g.buffer(0)
                if not g.is_empty:
                    shapes.append((g, float(p["y1"])))
    shapes.sort(key=lambda s: s[1])                                             # the highest is drawn last
    n = int(round(step))
    assert abs(step - n) < 1e-6
    w, h = nx * n, nz * n
    # samples in the middle of 1 m cells; row 0 at the south, so the picture is made upside down
    top = rasterize(shapes, out_shape=(h, w), transform=from_origin(x0 - step / 2, z0 - step / 2, 1, -1), fill=-1000.0, dtype="float32")
    top = minimum_filter(top, 3)                                                 # inside by a metre
    top = top.reshape(nz, n, nx, n).min(axis=(1, 3))
    v = np.clip(np.floor((top - 0.2 - ground) * 2), 0, 255).astype(np.uint8)
    Image.fromarray(v).save(OUT / "solid.png", optimize=True)
    if gone - met:
        print(f"occluders: {len(gone - met)} houses of the manifest's replaces aren't in the tiles: {sorted(gone - met)[:12]}")
    print(f"solid: {len(shapes)} parts, {skipped} left out, {100 * (v > 0).mean():.1f}% of the map, mean {v[v > 0].mean() / 2:.1f} m, {(OUT / 'solid.png').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
