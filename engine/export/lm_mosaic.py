"""A floor of small hexagonal tiles, white with black flowers of seven, as cafés and halls of 1900-1910 have it: colour, normal and orm sheets for one
square metre that repeats (48 tiles of 21 mm across it, 56 rows down; the flowers 8 tiles apart, every other row of them pushed 4 along). Drawn here, nothing taken from elsewhere.

  ~/scratch-ref/sf-drive/venv/bin/python lm_mosaic.py <folder>      -> cafe_mosaic_c.webp, cafe_mosaic_n.webp, cafe_mosaic_m.webp"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(sys.argv[1])
COLS, ROWS = 48, 56
S = 26.0 / np.sqrt(3)                 # centre to corner, px
W, H = 1248, 1261
rng = np.random.default_rng(1907)

y, x = np.mgrid[0:H, 0:W].astype(float) + .5
q = (np.sqrt(3) / 3 * x - y / 3) / S
r = (2 / 3 * y) / S
cx, cz = q, r
cy = -cx - cz
rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
fx = (dx > dy) & (dx > dz)
fz = ~fx & (dz > dy)
rx = np.where(fx, -ry - rz, rx)
rz = np.where(fz, -rx - ry, rz)
Q, R = rx.astype(int), rz.astype(int)
hx, hy = S * np.sqrt(3) * (Q + R / 2), S * 1.5 * R               # the tile's middle
lx, ly = x - hx, y - hy
ap = S * np.sqrt(3) / 2
m = np.maximum.reduce([np.abs(lx), np.abs(lx * .5 + ly * np.sqrt(3) / 2), np.abs(-lx * .5 + ly * np.sqrt(3) / 2)])
edge = ap - m                                                   # px to the tile's edge
row = R % ROWS
col = (Q + (R - (R & 1)) // 2) % COLS


def flower(c, w):
    """is (col, row) in a flower: middles at (8i, 8j) and (8i + 4, 8j + 4), each with the six tiles round it (odd rows are pushed right)"""
    hit = np.zeros(c.shape, bool)
    for c0, r0 in ((0, 0), (4, 4)):
        mid = lambda cc, rr: ((cc - c0) % 8 == 0) & ((rr - r0) % 8 == 0)
        hit |= mid(c, w) | mid(c - 1, w) | mid(c + 1, w)
        for dr in (-1, 1):                                      # the rows over and under a middle (it lies on an even row)
            hit |= mid(c, w - dr) | mid(c + 1, w - dr)
    return hit


black = flower(col, row)
tone = rng.normal(0, .025, (ROWS, COLS))[row, col]
grey = rng.random((ROWS, COLS))[row, col] < .05
c = np.where(black, .045, np.where(grey, .66, .80)) + tone * np.where(black, .2, 1)
c = c[..., None] * np.where(black[..., None], np.array([1, 1, 1.05]), np.array([1.0, .985, .95]))
g = np.clip(edge / 1.6, 0, 1)                                   # grout 1.5 px wide, a soft grey
c = c * g[..., None] + (1 - g[..., None]) * np.array([.42, .40, .37])
h = np.clip(edge / 2.2, 0, 1) ** .5 + rng.normal(0, .02, (ROWS, COLS))[row, col]
gy, gx = np.gradient(h)
k = 2.2
n = np.dstack([-gx * k, gy * k, np.ones_like(h)])
n /= np.linalg.norm(n, axis=2, keepdims=True)
srgb = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.power(np.clip(v, 0, 1), 1 / 2.4) - .055)
img = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
img(srgb(c)).save(OUT / "cafe_mosaic_c.webp", quality=92)
img(n * .5 + .5).save(OUT / "cafe_mosaic_n.webp", lossless=True)
rough = np.where(g > .5, .16, .8)
img(np.dstack([np.ones_like(h), rough, np.zeros_like(h)])).save(OUT / "cafe_mosaic_m.webp", lossless=True)
print("> mosaic", W, H, "black share", round(float(black.mean()), 3))
