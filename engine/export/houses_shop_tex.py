"""Pictures for empty shops (engine/export/houses.ts, emptyShops), as engine/CONTRACT.md wants them:

  paper_c.webp, paper_d.png    paper taped inside the glass: grey fibres (the vertex colour makes it kraft brown or white), folds and crumples in the normal. 1 m across.
  whitewash_c.webp             glass whitened from inside with a rag: swirls of strokes, each of bristle streaks; alpha is where the white is (cutout). 1.2 m across.

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_shop_tex.py

Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex. Everything tiles.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
rng = np.random.default_rng(11)
N = 1024


def smooth(cells, amp=1.0, aspect=(1, 1)):
    """Value noise that tiles: random cells scaled up smoothly (wrapped by padding before the resize); aspect stretches the cells along x, y."""
    cx, cy = max(1, cells // aspect[0]), max(1, cells // aspect[1])
    g = rng.random((cy, cx)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    im = Image.fromarray(g, "F").resize(((cx + 4) * N // cx, (cy + 4) * N // cy), Image.BICUBIC)
    a = np.asarray(im)
    oy, ox = 2 * N // cy, 2 * N // cx
    return (a[oy:oy + N, ox:ox + N] - 0.5) * amp


def normals(height, strength):
    """Normal from a height field in pixels (wraps): x along +u (columns), y along +v (rows, down the picture)."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = np.dstack([-dx, -dy, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


def save(name, col_lin, n, rough):
    c = (np.clip(col_lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(c, "RGB").save(f"{OUT}{name}_c.webp", quality=92)
    d = np.dstack([(n[..., 0] * 0.5 + 0.5) * 255 + 0.5, (n[..., 1] * 0.5 + 0.5) * 255 + 0.5, np.clip(rough, 0, 1) * 255 + 0.5, np.zeros(rough.shape)]).astype(np.uint8)
    Image.fromarray(d, "RGBA").save(f"{OUT}{name}_d.png", compress_level=3)
    print(name, c.shape[1], "x", c.shape[0], "mean", np.round(col_lin.reshape(-1, 3).mean(0), 3))


# ------------------------------------------------------------------------------------------------ paper

yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
# folds: straight lines across the sheet (in directions that tile), each a soft ridge or valley that fades along its length; then crumples at three sizes
h = np.zeros((N, N), np.float32)
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2), (3, 1), (1, 3)]
for _ in range(14):
    p, q = DIRS[int(rng.random() * len(DIRS))]
    ln = math.hypot(p, q)
    c = rng.random() * N
    d = ((xx * q - yy * p - c + N / 2) % N - N / 2) / ln
    w = 3 + rng.random() * 6
    s2 = (1 if rng.random() < 0.5 else -1) * (2 + rng.random() * 4)
    along = smooth(4, 1.0) + 0.5
    h += s2 * np.clip(1 - np.abs(d) / w, 0, 1) * np.clip(along * 1.6 - 0.2, 0, 1)
h += smooth(8, 14) + smooth(24, 5) + smooth(96, 1.2)
n = normals(h, 0.35)
# fibres: fine streaks drawn out along the roll, a little mottling
fib = smooth(256, 0.06, (1, 8)) + smooth(512, 0.04, (1, 16)) + smooth(12, 0.05)
g = 0.86 + fib
save("paper", np.dstack([g, g, g]), n, 0.82 + smooth(16, 0.08))

# ------------------------------------------------------------------------------------------------ whitewash

S = 2
W = N * S
im = Image.new("L", (W, W), 0)
dr = ImageDraw.Draw(im)
px = W / 1.2
for _ in range(260):
    cx, cy = rng.random() * W, rng.random() * W
    R = (0.06 + 0.2 * rng.random()) * px
    a0 = rng.random() * 360
    span = 120 + rng.random() * 220
    bw = (0.03 + 0.06 * rng.random()) * px
    strength = 120 + int(rng.random() * 135)
    for _ in range(int(bw / (2.2 * S)) + 4):
        r = R + (rng.random() - 0.5) * bw
        lw = max(1, int((1 + rng.random() * 2.5) * S))
        v = int(strength * (0.45 + 0.55 * rng.random()))
        s0 = a0 + rng.random() * span * 0.15
        s1 = a0 + span * (0.8 + 0.2 * rng.random())
        for ox in (-W, 0, W):
            for oy in (-W, 0, W):
                dr.arc([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r], s0, s1, fill=v, width=lw)
im = im.filter(ImageFilter.GaussianBlur(0.8 * S)).resize((N, N), Image.LANCZOS)
cov = np.asarray(im).astype(np.float32) / 255
# a thin haze between strokes where the rag went too, thinner in places: the cutout leaves it clear below a half
cov = np.clip(cov * 1.15 + 0.02 + smooth(10, 0.55) + smooth(40, 0.2), 0, 1)
col = 0.72 + 0.08 * cov + smooth(20, 0.04)
c = (np.clip(col, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
rgba = np.dstack([c, c, (c * 0.985).astype(np.uint8), (cov * 255 + 0.5).astype(np.uint8)])
Image.fromarray(rgba, "RGBA").save(f"{OUT}whitewash_c.webp", quality=92, lossless=False, exact=True)
print("whitewash", N, "x", N, "covered (alpha > 0.5):", round(float((cov > 0.5).mean()), 3))
