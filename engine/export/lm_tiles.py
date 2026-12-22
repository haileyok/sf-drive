"""Glazed wall tiles as a tunnel of 1952 has them: colour, normal and orm sheets for one square metre that repeats, 9 by 9 square tiles of 11 cm
with a cushioned edge and joints of 3 mm, each tile a little other in tone and gloss, the joints grey and dirty. Drawn here, nothing taken from
elsewhere. The colour is near white; the builder's tint gives the yellow.

  ~/scratch-ref/sf-drive/venv/bin/python lm_tiles.py <folder>      -> tunnel_tiles_c.webp, tunnel_tiles_n.webp, tunnel_tiles_m.webp"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(sys.argv[1])
N, T = 9, 114                          # tiles a side, px a tile
W = N * T
rng = np.random.default_rng(1952)

y, x = np.mgrid[0:W, 0:W].astype(float) + .5
i, j = (x // T).astype(int), (y // T).astype(int)
lx, ly = x - i * T, y - j * T
edge = np.minimum.reduce([lx, T - lx, ly, T - ly]) - 1.5         # px to the joint's middle line, less half the joint
tone = rng.normal(0, .018, (N, N))[j, i] + np.where(rng.random((N, N)) < .06, -.05, 0)[j, i]
gloss = rng.normal(0, .025, (N, N))[j, i]
mott = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(0, 1, (W, W))) * np.exp(-(np.fft.fftfreq(W)[:, None] ** 2 + np.fft.fftfreq(W)[None] ** 2) * 2e4)))
mott = mott / (np.abs(mott).max() + 1e-9)                         # a slow cloud in the glaze
c = (.86 + tone + .012 * mott)[..., None] * np.array([1.0, .99, .955])
g = np.clip(edge / 1.2, 0, 1)
c = c * g[..., None] + (1 - g[..., None]) * np.array([.36, .345, .32])
h = np.clip(edge / 7.0, 0, 1) ** .45                                # the cushion: falls over the last 7 px to the joint
h = h + .004 * mott
gy, gx = np.gradient(h)
k = 3.0
n = np.dstack([-gx * k, gy * k, np.ones_like(h)])
n /= np.linalg.norm(n, axis=2, keepdims=True)
srgb = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.power(np.clip(v, 0, 1), 1 / 2.4) - .055)
img = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
img(srgb(c)).save(OUT / "tunnel_tiles_c.webp", quality=92)
img(n * .5 + .5).save(OUT / "tunnel_tiles_n.webp", lossless=True)
rough = np.where(g > .5, .14 + gloss + .03 * mott, .85)
img(np.dstack([np.ones_like(h), rough, np.zeros_like(h)])).save(OUT / "tunnel_tiles_m.webp", lossless=True)
print("> tiles", W, "px drawn,", N, "a side")
