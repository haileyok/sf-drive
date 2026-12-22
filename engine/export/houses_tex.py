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

# Fabrics for curtains and shades behind the panes, from scans (Poly Haven, CC0; raw/ph): colour made grey and even (mean linear 0.92, so that a pane's
# vertex colour and the material's base give the dye), the weave kept; detail from the GL normal (green flipped: here v runs down the picture) and the roughness.
PH = os.path.expanduser("~/scratch-ref/sf-drive/raw/ph/")
for n, src in [("linen", "rough_linen"), ("jacquard", "floral_jacquard")]:
    c = np.asarray(Image.open(f"{PH}{src}/{src}_diff_2k.jpg").convert("RGB")).astype(np.float32) / 255
    lum = (c ** 2.2) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = np.clip(lum * (0.92 / lum.mean()), 0, 1) if n == "linen" else np.clip(0.55 + (lum / lum.mean() - 1) * 0.6, 0.05, 1)
    g = (lum ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(np.dstack([g, g, g]), "RGB").save(f"{OUT}{n}_c.webp", quality=92)
    nm = np.asarray(Image.open(f"{PH}{src}/{src}_nor_gl_2k.jpg").convert("RGB")).copy()
    nm[..., 1] = 255 - nm[..., 1]
    r = np.asarray(Image.open(f"{PH}{src}/{src}_rough_2k.jpg").convert("L"))
    Image.fromarray(np.dstack([nm[..., 0], nm[..., 1], r, np.zeros_like(r)]), "RGBA").save(f"{OUT}{n}_d.png", compress_level=3)
    print(n, "fabric, mean grey", float(lum.mean()))
