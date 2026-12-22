"""Full-size scans with height for the facades' brick, stone and stucco (engine/export/houses.ts, SCANS), in place of the game's pictures of those layers:
<layer>_sc.webp (colour, sRGB), <layer>_sd.png (r,g normal along +u and +v, v down the picture; b roughness; a metal = 0) and <layer>_sh.png (height, linear, 0 = deepest, half as wide: the shader's relief needs no more).

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_scans.py

Scans from Poly Haven (CC0), 4k, downloaded to work/houses/ph (plastered_wall_04 from raw/ph): made 2048 across their real size. Brick keeps its colour, scaled to the
mean brightness of the game's picture of the layer (and its mean colour moved part of the way to that picture's), so that the palettes' tints still give the same reflectance; painted brick, stone and stucco are made grey with a mean of
0.5 (the vertex colour is the paint or the stone), as the game's were. Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex.
"""
import os

import numpy as np
from PIL import Image

WORK = os.path.expanduser("~/scratch-ref/sf-drive/work/houses/ph/")
RAW = os.path.expanduser("~/scratch-ref/sf-drive/raw/ph/")
OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
P = 2048
# layer: scan, folder, how it is coloured, how far the mean colour moves to the game picture's (red_bricks_04 is orange; the city's common brick is a browner red)
SCANS = {
    "brickred": ("red_bricks_04", WORK, "own", 0.85),
    "brickdark": ("brick_wall_10", WORK, "own", 0.5),
    "brickbuff": ("yellow_brick", WORK, "own", 0.3),
    "brickpaint": ("painted_brick", WORK, "grey", 0),
    "ashlar": ("white_sandstone_blocks_02", WORK, "grey", 0),
    "stucco": ("plastered_wall_04", RAW, "grey", 0),
}
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def find(folder, src, kind):
    for res in ("4k", "2k"):
        for ext in ("jpg", "png"):
            f = f"{folder}{src}/{src}_{kind}_{res}.{ext}"
            if os.path.exists(f):
                return f
    raise FileNotFoundError(f"{src} {kind}")


def load(f, mode):
    im = Image.open(f)
    if mode == "H":
        a = np.asarray(im).astype(np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        im = Image.fromarray(a, "F")
    else:
        im = im.convert(mode)
    if im.size[0] != P:
        im = im.resize((P, P), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)


for layer, (src, folder, how, hue) in SCANS.items():
    c = (load(find(folder, src, "diff"), "RGB") / 255) ** 2.2
    lum = c @ LUM
    if how == "own":
        old = (np.asarray(Image.open(f"{OUT}{layer}_c.webp").convert("RGB")).astype(np.float32) / 255) ** 2.2
        k = float((old @ LUM).mean() / lum.mean())
        om, cm = old.reshape(-1, 3).mean(0), c.reshape(-1, 3).mean(0)
        c = np.clip(c * (k * (1 - hue) + hue * om / cm), 0, 1)
    else:
        g = np.clip(lum / lum.mean() * 0.5, 0, 1)
        c = np.dstack([g, g, g])
    nm = load(find(folder, src, "nor_gl"), "RGB")
    nm[..., 1] = 255 - nm[..., 1]
    r = load(find(folder, src, "rough"), "L")
    h = load(find(folder, src, "disp"), "H")
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    h = np.clip((h - lo) / max(hi - lo, 1e-6), 0, 1)
    Image.fromarray((c ** (1 / 2.2) * 255 + 0.5).astype(np.uint8), "RGB").save(f"{OUT}{layer}_sc.webp", quality=92)
    Image.fromarray(np.dstack([nm[..., 0], nm[..., 1], r, np.zeros_like(r)]).astype(np.uint8), "RGBA").save(f"{OUT}{layer}_sd.png", compress_level=3)
    Image.fromarray((h * 255 + 0.5).astype(np.uint8), "L").resize((P // 2, P // 2), Image.BOX).save(f"{OUT}{layer}_sh.png", compress_level=3)
    print(layer, src, how, "mean", np.round(c.reshape(-1, 3).mean(0), 3), "height mean", round(float(h.mean()), 3))
