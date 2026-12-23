"""The granite layer of the facades (office and hotel fronts, the feet of stone houses) as cut granite cladding: blocks of 1.2 x 0.6 m, honed, with thin joints
(6 mm of grey sealant, the edges eased by 2 mm) in place of the deep, dark rustication of the game's layer. engine/export/houses.ts takes it for the layer granite.

  ~/scratch-ref/sf-drive/venv/bin/python -I engine/export/houses_granite_cut_tex.py

Writes granite_cut_c.webp (colour, sRGB, grey with a mean of 0.5 linear: the vertex colour is the stone's) and granite_cut_d.png (r, g normal, b roughness, a metal = 0)
into ~/scratch-ref/sf-drive/engine/cache/houses_tex, with blender/facades/build_textures.py's helpers and its source scan (ambientCG Granite005B, CC0). New names: the
old granite_d.png is the polished granite's (houses_granite_tex.py), and files in houses_tex are linked into the parts, so none is written over.
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SF_FACADES"] = os.path.expanduser("~/scratch-ref/sf-drive/work/houses/facades_tmp/")
sys.path.insert(0, os.path.join(HERE, "../../blender/facades"))
import build_textures as T  # noqa: E402

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
SIZE, COURSES, ACROSS = 2.4, 4, 2
JOINT, DEPTH, BEVEL = 0.006, 0.004, 0.002


def cut(base, seed):
    X, Y = T.grid(SIZE)
    ch, bw = SIZE / COURSES, SIZE / ACROSS
    row = np.floor(Y / ch).astype(int)
    off = 0.5 * (row % 2)
    col = np.floor(X / bw - off).astype(int)
    fx, fy = (X / bw - off - col) * bw, (Y / ch - row) * ch
    d = np.minimum(np.minimum(fx, bw - fx), np.minimum(fy, ch - fy))
    r = T.rng(seed)
    # each block cut from another part of the quarry: its tone, a little warmer or cooler, and its grain shifted
    tone, hue = 1 + r.normal(0, 0.035, (COURSES, ACROSS)), r.normal(0, 0.008, (COURSES, ACROSS))
    t, u = tone[row % COURSES, col % ACROSS], hue[row % COURSES, col % ACROSS]
    shift = r.integers(0, T.N, (COURSES, ACROSS, 2))
    sx, sy = shift[row % COURSES, col % ACROSS, 0], shift[row % COURSES, col % ACROSS, 1]
    J, I = np.meshgrid(np.arange(T.N), np.arange(T.N))
    b = base[(I + sy) % T.N, (J + sx) % T.N]
    h = DEPTH * T.sstep(JOINT / 2, JOINT / 2 + BEVEL, d)
    a = b * t[..., None]
    a[..., 0] *= 1 + u
    a[..., 2] *= 1 - u
    # the joint: grey sealant, a little darker than the stone, and the faint grime that gathers along it
    seal = d < JOINT / 2
    a[seal] = a[seal] * 0.0 + np.array([0.21, 0.21, 0.205]) * (0.9 + 0.2 * T.noise(seed + 5, 1.6, 4, 200)[seal])[..., None]
    grime = T.sstep(JOINT / 2 + BEVEL + 0.012, JOINT / 2, d) * 0.06
    a *= (1 - grime * (0.7 + 0.5 * np.clip(T.noise(seed + 3, 1.8, 2, 60), -1, 1)))[..., None]
    return a, h


g = T.lin(T.acg("Granite005B", "Color"))
base = T.neutral(np.roll(g, 300, 0), 0.5)
base *= (1 + 0.03 * T.noise(71, 2.0, 1, 30))[..., None]
a, h = cut(base, 173)
n = T.combine(T.normal_from_height(T.blur(h, 0.6), SIZE), T.normal_from_height(0.0006 * T.noise(74, 1.3, 20, 400), SIZE), 0.6)
rough = 0.5 + 0.05 * T.noise(75, 1.4, 4, 300)
rough = np.where(h < DEPTH * 0.5, 0.8, rough)
alb = (T.srgb(T.neutral(a, 1.0)) * 255 + 0.5).astype(np.uint8)[::-1]
nr = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, np.clip(rough, 0, 1)], -1)
det = (np.clip(nr, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
Image.fromarray(alb).save(f"{OUT}granite_cut_c.webp", lossless=True)
Image.fromarray(np.dstack([det, np.zeros(det.shape[:2], np.uint8)]), "RGBA").save(f"{OUT}granite_cut_d.png", compress_level=3)
print("granite_cut ->", OUT, "mean linear", float(T.lin(alb / 255.0).mean()))
