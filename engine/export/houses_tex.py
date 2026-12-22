"""Pictures of the facades' tiling layers as engine/CONTRACT.md wants them, for engine/export/houses.ts:
<layer>_c.webp (colour, sRGB, lossless copy of the game's) and <layer>_d.png (r,g normal, b roughness, a metal = 0).

  python engine/export/houses_tex.py        reads round7/assets/facades, writes ~/scratch-ref/sf-drive/engine/cache/houses_tex
"""
import os

import numpy as np
from PIL import Image

SRC = os.path.expanduser("~/scratch-ref/sf-drive/round7/assets/facades/")
OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
NAMES = ["lap", "drop", "stucco", "trim", "brickred", "brickdark", "brickbuff", "brickpaint", "ashlar", "granite", "concrete", "boardform", "fish", "shake", "slat", "corr",
         "tar", "membrane", "asphshingle", "clay", "doors", "garage", "ornament", "names0", "names1", "names2"]

os.makedirs(OUT, exist_ok=True)
for n in NAMES:
    a = np.asarray(Image.open(f"{SRC}n_{n}.webp").convert("RGB"))
    Image.fromarray(np.dstack([a, np.zeros(a.shape[:2], np.uint8)]), "RGBA").save(f"{OUT}{n}_d.png", compress_level=3)
    Image.open(f"{SRC}a_{n}.webp").convert("RGBA" if n.startswith("names") else "RGB").save(f"{OUT}{n}_c.webp", lossless=True)
print(len(NAMES), "layers ->", OUT)
