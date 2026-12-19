"""Packs the rendered rooms (see rooms.py) into public/assets/facades/r_{i}.webp: 512 px, value = (radiance / 4)^(1/2.2)."""
import os
import sys

import numpy as np
from PIL import Image

src = sys.argv[1]
out = os.path.join(os.path.dirname(__file__), "../../public/assets/facades/")
for i in range(16):
    a = np.load(f"{src}/room_{i:02d}.npy")  # first row = floor, like v = 0
    im = [np.asarray(Image.fromarray(a[..., c]).resize((512, 512), Image.LANCZOS)) for c in range(3)]
    a = np.maximum(np.stack(im, -1), 0)
    k = 0.30 / np.median(a.mean(-1))
    if "-v" in sys.argv:
        print(i, "median", np.median(a.mean(-1)).round(3), "max", a.max().round(1))
    a = np.clip(a * k / 4, 0, 1) ** (1 / 2.2)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(f"{out}r_{i}.webp", quality=84, method=6)
