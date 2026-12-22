"""The ground's pictures for the engine: colour as it is (sRGB) and detail (r, g = normal x, y along +u, +v; b = roughness; a = metal) from the scans
in raw/ph (Poly Haven, CC0) and raw/tex (ambientCG, CC0), each with its size on the ground and the mean reflectance of its colour.

  python ground_tex.py <out dir> [size]      -> <out>/<name>_c.webp, <name>_d.png, <out>/scans.json {name: {metres, mean, file}}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
RAW = Path.home() / "scratch-ref/sf-drive/raw"
PH = json.loads((RAW / "ph/textures.json").read_text())

# name: (colour, GL normal, roughness, metres on the ground)
SCANS = {}
for n in ("worn_asphalt", "asphalt_02", "concrete_pavement_02", "concrete_floor_worn_001", "dirty_concrete", "granular_concrete", "floor_pavement",
          "park_dirt", "brushed_concrete", "concrete_wall_008"):
    d = RAW / "ph" / n
    SCANS[n] = (d / f"{n}_diff_4k.jpg", d / f"{n}_nor_gl_4k.jpg", d / f"{n}_rough_4k.jpg", PH[n]["dimensions"][0] / 1000)
for n, m in (("Grass004", 2.0),):
    d = RAW / "tex" / n
    SCANS[n] = (d / f"{n}_2K-JPG_Color.jpg", d / f"{n}_2K-JPG_NormalGL.jpg", d / f"{n}_2K-JPG_Roughness.jpg", m)


def lin(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main(out, size=2048):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for n, (c, nm, r, metres) in SCANS.items():
        col = Image.open(c).convert("RGB")
        s = min(size, col.width)
        col = col.resize((s, s), Image.LANCZOS)
        col.save(out / f"{n}_c.webp", quality=92, method=4)
        a = np.asarray(col, np.float32)
        mean = float((lin(a) @ np.array([0.2126, 0.7152, 0.0722])).mean())
        nrm = np.asarray(Image.open(nm).convert("RGB").resize((s, s), Image.LANCZOS), np.uint8)
        rough = np.asarray(Image.open(r).convert("L").resize((s, s), Image.LANCZOS), np.uint8)
        d = np.empty((s, s, 4), np.uint8)
        d[..., 0] = nrm[..., 0]                    # x along +u (columns)
        d[..., 1] = 255 - nrm[..., 1]              # GL's green points up the picture, that is towards -v
        d[..., 2] = rough
        d[..., 3] = 0
        Image.fromarray(d, "RGBA").save(out / f"{n}_d.png", optimize=False, compress_level=6)
        info[n] = dict(metres=round(metres, 3), mean=round(mean, 4), color=f"{n}_c.webp", detail=f"{n}_d.png")
        print(n, info[n], flush=True)
    (out / "scans.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2048)
