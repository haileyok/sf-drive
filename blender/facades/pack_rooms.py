"""Packs the rendered rooms (rooms.py) and the things on the sill (sill.py) into public/assets/facades/w_{i}.webp, 512 px.

Layers 0..75: rooms times lights, in the order of `ROOM_LAYERS` in src/buildings/layers.ts. value = (radiance / 4)^(1/2.2); a group of lamps
is scaled to a mean of 0.3 (less in some shops), daylight to ten times the radiance behind a window of radiance 1. Layers 76..79: sill.py, colour^(1/2.2) and alpha.
Layers 80..111: sixteen more shops.
The shops once more with 1024 px in r_{i}.webp, i = 5 * shop + 0..3: day, ceiling, both without what stands free in the room. And d_{shop}.webp, 1024 by 640: how far everything
is from the wall, floor or ceiling behind it along the ray of the camera (11 bits, the depth of the room is 2047) and how thick it is (5 bits, sqrt, half a metre is 31), in red
and the upper three bits of green, and the lower five of green. A wall that shows something else's rim in the pictures has the distance 0 and the thickness 31.

  python blender/facades/pack_rooms.py <indir> [outdir]
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "../../public/assets/facades/")
HOME, REST = (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19), (8, 9, 10, 11, 12, 13, 14, 15)
order = [(r, g) for r in HOME for g in ("day", "ceil", "lamp", "tv", "hall")] + [(r, g) for r in REST for g in ("day", "ceil")]

LEVEL = {20: 0.24, 32: 0.13, 33: 0.22}   # rooms that are meant to be dark


def small(a, n=512):
    return np.stack([np.asarray(Image.fromarray(a[..., c]).resize((n, n), Image.LANCZOS)) for c in range(a.shape[-1])], -1)


def save(a, name, quality):
    Image.fromarray((np.clip(a / 4, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(f"{out}/{name}.webp", quality=quality, method=6)


def runs(same):
    """Length of the row of pixels, joined by `same` (from each to the next along the last axis), that each of them is in."""
    n = same.shape[1]; at = np.arange(n)[None].repeat(len(same), 0)
    a = np.maximum.accumulate(np.where(np.hstack([np.zeros((len(same), 1), bool), same[:, :-1]]), 0, at), 1)
    b = np.minimum.accumulate(np.where(same, n, at)[:, ::-1], 1)[:, ::-1]
    return b - a + 1


def thickness(h, far, D, W=5.6):
    """Metres that a thing goes on behind what one sees of it. What stands: as much as it is wide and high there, up to 0.4. What hangs from the ceiling (lamps,
    flags): as round behind as in front, seen from its rim."""
    m, n = h.shape; H = W * SIZE[0] / SIZE[1]; free = h * D > 0.03; px, py = 2 / n * (1 + far), 2 / m * (1 + far)
    right, up = np.zeros_like(free), np.zeros_like(free)
    right[:, :-1] = free[:, 1:] & free[:, :-1] & (np.abs(np.diff(far, axis=1)) * D < 0.10); up[:-1] = free[1:] & free[:-1] & (np.abs(np.diff(far, axis=0)) * D < 0.10)
    t = np.minimum(runs(right) * px * W / 2, 1.2 * runs(up.T).T * py * H / 2).clip(0.04, 0.40)
    i = np.arange(m * n).reshape(m, n); a, b = np.concatenate([i[right], i[up]]), np.concatenate([i[right] + 1, i[up] + n])
    _, part = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (m * n, m * n)), directed=False); part = part.reshape(m, n)
    y = (((np.arange(m) + 0.5) / m * 2 - 1)[:, None] * (1 + far) + 1) / 2 * H; k = part[free]
    low = np.full(part.max() + 1, 9.0); np.minimum.at(low, k, y[free]); rim = np.zeros(part.max() + 1); np.maximum.at(rim, k, far[free])
    hangs = free & (low[part] > 1.75); t = np.where(hangs, (2 * (rim[part] - far) * D + 0.02).clip(0.03, 0.35), t)
    return np.where(free, t, 0)


def filled(a, full):
    """The room without its things, with the black spots on the floor, where they stood and no light came, painted over with what is around them."""
    l = a.mean(-1); gone = binary_opening(np.abs(a - full).mean(-1) > 0.25 * np.maximum(l, full.mean(-1)) + 0.002, iterations=2); near = binary_dilation(gone, iterations=6); ok = gaussian_filter(np.where(near, 0, l), 40) / np.maximum(gaussian_filter(np.where(near, 0.0, 1.0), 40), 1e-3)
    hole = binary_dilation(near & (l < 0.16 * ok), iterations=4)
    i = distance_transform_edt(hole, return_distances=False, return_indices=True); b = a[i[0], i[1]]
    soft = np.stack([gaussian_filter(b[..., c], 6) for c in range(3)], -1); w = gaussian_filter(hole.astype(np.float32), 2)[..., None]
    return a * (1 - w) + soft * w


# the sills keep their place, the shops that came later stand behind them
order += [None] * 4 + [(r, g) for r in range(20, 36) for g in ("day", "ceil")]
SHOPS = (12, 13, 14, *range(20, 36))

for i, o in enumerate(order):
    if not o or not os.path.exists(f"{src}/room_{o[0]:02d}_{o[1]}.npy"):
        continue
    r, g = o
    a = np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}.npy")), 0)  # first row = floor, like v = 0
    if np.median(a) < 1e-5:  # a kitchen has no such lamp
        a = np.maximum(small(np.load(f"{src}/room_{r:02d}_ceil.npy")), 0)
    k = 10.0 if g == "day" else LEVEL.get(r, 0.30) / np.minimum(a, 4 * np.median(a.mean(-1)) + 1).mean()
    if "-v" in sys.argv:
        print(i, r, g, "mean", (a.mean() * k).round(3), "p5", np.percentile(a.mean(-1) * k, 5).round(3), "p95", np.percentile(a.mean(-1) * k, 95).round(2), "k", round(float(k), 2))
    save(a * k, f"w_{i}", 92 if r in LEVEL else 84)
    if r not in SHOPS:
        continue
    at, n, late = SHOPS.index(r) * 5, 1024, g != "day"
    save(np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}.npy"), n), 0) * k, f"r_{at + late}", 90 if r in LEVEL else 82)
    if not late:
        D = float(np.load(f"{src}/room_{r:02d}_deep.npy")); far = np.load(f"{src}/room_{r:02d}_far.npy")[..., 0] / D - 1; SIZE = far.shape
        m = n * 5 // 8; y, x = np.meshgrid(*[np.minimum(((np.arange(q) + 0.5) * e / q).astype(int), e - 1) for q, e in zip((m, n), far.shape)], indexing="ij"); far = far[y, x]
        cy, cx = (np.abs((np.arange(q) + 0.5) / q * 2 - 1) for q in (m, n)); e = np.maximum(cx[None], cy[:, None]); h = np.minimum(1 / np.maximum(e, 1e-3) - 1, 1) - far
        print(r, "nearest", far.min().round(3), "behind the shell", h.min().round(4), "free", (h > 0.02).mean().round(3))
        h = np.where(h < 0.004, 0, h); t = np.sqrt(thickness(h, far, D) / 0.5); free = h * D > 0.03; rim = ~free & binary_dilation(h * D > 0.15, iterations=4)
        a_, b_ = (h.clip(0, 1) * 2047 + 0.5).astype(int), (t.clip(0, 1) * 31 + 0.5).astype(int); a_[rim] = 0; b_[rim] = 31
        Image.fromarray(np.dstack([a_ >> 3, (a_ & 7) << 5 | b_, a_ * 0]).astype(np.uint8)).save(f"{out}/d_{at // 5}.webp", lossless=True, method=6)
    save(filled(np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}_behind.npy"), n), 0) * k, np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}.npy"), n), 0) * k), f"r_{at + 2 + late}", 70)
for n in range(4 if os.path.exists(f"{src}/sill_0.npy") else 0):
    a = np.load(f"{src}/sill_{n}.npy"); al = np.clip(small(a[..., 3:]), 0, 1)
    c = small(a[..., :3]) / np.maximum(al, 0.02)
    # colour runs on under the transparent part, so that filtering doesn't draw a dark rim
    for _ in range(12):
        hole = al[..., 0] < 0.05
        nb = [np.roll(np.where(hole[..., None], 0, c), s, ax) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]; wt = [np.roll(~hole, s, ax)[..., None].astype(np.float32) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]
        q = sum(wt); c = np.where(hole[..., None] & (q > 0), sum(nb) / np.maximum(q, 1), c); al = np.where(hole[..., None] & (q > 0), 0.051, al)
    al = np.clip(small(a[..., 3:]), 0, 1)
    im = np.dstack([np.clip(c, 0, 1) ** (1 / 2.2), al])
    Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(f"{out}/w_{order.index(None) + n}.webp", quality=88, method=6, exact=True)
print(len(order), "layers")
