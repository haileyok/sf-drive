"""Packs the rendered rooms (rooms.py) and the things on the sill (sill.py) into public/assets/facades/w_{i}.webp, 512 px.

Layers 0..75: rooms times lights, in the order of `ROOM_LAYERS` in src/buildings/layers.ts. value = (radiance / 4)^(1/2.2); a group of lamps
is scaled to a mean of 0.3 (less in some shops), daylight to ten times the radiance behind a window of radiance 1. Layers 76..79: sill.py, colour^(1/2.2) and alpha.
Layers 80..111: sixteen more shops, 112..117: the three halls behind the doors of big houses.
The shops once more with 1024 px in r_{i}.webp, i = 5 * shop + 0..3: day, ceiling, both without what stands free in the room. And d_{shop}.webp, 1024 by 640: how far everything
is from the wall, floor or ceiling behind it along the ray of the camera (11 bits, the depth of the room is 2047) and how thick it is (5 bits, sqrt, half a metre is 31), in red
and the upper three bits of green, and the lower five of green. A wall that shows something else's rim in the pictures has the distance 0 and the thickness 31.

  python blender/facades/pack_rooms.py <indir> [outdir]

What panes near by show instead of r_ and d_, whose furniture is geometry (furniture.py): s_{shop}.webp, 2048 px, the bare room with 0.3 times the day and the lamps added up, t_{shop}.webp
the lamps' share of that ^(1/2.2), e_{shop}.webp like d_ for the bare room, and furniture.bin (src/buildings/furniture.ts): u32 length of the list, the list (for each room its size, how
many corners and indices, and its groups), then for each room places (3 int16, mm), normals (3 int8), colours (3 bytes ^(1/2.2)), light of the day and of the lamps (2 bytes, sqrt, of 1 and
of 4), and indices (u16).

  python blender/facades/pack_rooms.py <indir> <outdir> furniture <outdir of furniture.py>
"""
import json
import os
import struct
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
    hangs = free & (low[part] > 1.75); t = np.where(hangs, np.minimum(2 * (rim[part] - far) * D + 0.02, 1.1 * runs(right) * px * W / 2).clip(0.02, 0.35), t)
    return np.where(free, t, 0)


def globes(a, k, far, D, most=1.1):
    """Lamps that hang in the room, less glaring and darker towards the rim, or they would be white discs. How far they are tells how a globe turns away from us."""
    m, n = far.shape; e = np.maximum(np.abs((np.arange(n) + 0.5) / n * 2 - 1)[None], np.abs((np.arange(m) + 0.5) / m * 2 - 1)[:, None]); h = np.minimum(1 / np.maximum(e, 1e-3) - 1, 1) - far
    lit = (a.max(-1) * k > most) & (h * D > 0.1); right, up = lit[:, 1:] & lit[:, :-1] & (np.abs(np.diff(far, axis=1)) * D < 0.12), lit[1:] & lit[:-1] & (np.abs(np.diff(far, axis=0)) * D < 0.12)
    i = np.arange(m * n).reshape(m, n); p, q = np.concatenate([i[:, :-1][right], i[:-1][up]]), np.concatenate([i[:, 1:][right], i[1:][up]])
    _, part = connected_components(coo_matrix((np.ones(len(p), np.int8), (p, q)), (m * n, m * n)), directed=False); part = part.reshape(m, n); c = part[lit]
    near, rim = np.full(part.max() + 1, 9.0), np.zeros(part.max() + 1); np.minimum.at(near, c, far[lit]); np.maximum.at(rim, c, far[lit]); deep = (rim - near)[part] * D
    ball = lit & (deep > 0.04) & (deep < 0.3); turn = np.clip((rim[part] - far) * D / np.maximum(deep, 1e-3), 0, 1)
    v = most / k * (0.45 + 0.55 * turn); gap, at = distance_transform_edt(~ball, return_indices=True); near_ = (gap > 0) & (gap < 4) & (a.max(-1) > 0.4 * most / k)      # its rim, half wall
    v = np.where(near_, np.minimum(v[at[0], at[1]], a.max(-1)), v)
    return np.where((ball | near_)[..., None], a / np.maximum(a.max(-1, keepdims=True), 1e-6) * v[..., None], a)


def filled(a, full):
    """The room without its things, with the black spots on the floor, where they stood and no light came, painted over with what is around them."""
    l = a.mean(-1); gone = binary_opening(np.abs(a - full).mean(-1) > 0.25 * np.maximum(l, full.mean(-1)) + 0.002, iterations=2); near = binary_dilation(gone, iterations=6); ok = gaussian_filter(np.where(near, 0, l), 40) / np.maximum(gaussian_filter(np.where(near, 0.0, 1.0), 40), 1e-3)
    hole = binary_dilation(near & (l < 0.16 * ok), iterations=4)
    i = distance_transform_edt(hole, return_distances=False, return_indices=True); b = a[i[0], i[1]]
    soft = np.stack([gaussian_filter(b[..., c], 6) for c in range(3)], -1); w = gaussian_filter(hole.astype(np.float32), 2)[..., None]
    return a * (1 - w) + soft * w


def lamps_of(r):
    """How much brighter than Blender's lamps a room is in the game."""
    a = np.maximum(small(np.load(f"{src}/room_{r:02d}_ceil.npy")), 0); return LEVEL.get(r, 0.30) / np.minimum(a, 4 * np.median(a.mean(-1)) + 1).mean()


def depths(far, D):
    """Two bytes: how far everything stands before the shell of the room, and how thick it is."""
    m, n = far.shape; cy, cx = (np.abs((np.arange(q) + 0.5) / q * 2 - 1) for q in (m, n)); e = np.maximum(cx[None], cy[:, None]); h = np.minimum(1 / np.maximum(e, 1e-3) - 1, 1) - far
    h = np.where(h < 0.004, 0, h); t = np.sqrt(thickness(h, far, D) / 0.5); free = h * D > 0.03; rim = ~free & binary_dilation(h * D > 0.15, iterations=4)
    a, b = (h.clip(0, 1) * 2047 + 0.5).astype(int), (t.clip(0, 1) * 31 + 0.5).astype(int); a[rim] = 0; b[rim] = 31
    return np.dstack([a >> 3, (a & 7) << 5 | b, a * 0]).astype(np.uint8)


def furniture(shops, frm):
    global SIZE
    lum = np.array([0.2126, 0.7152, 0.0722]); heads, blobs = [], []
    for at, r in enumerate(shops):
        q = np.load(f"{frm}/room_{r:02d}.npz"); k = lamps_of(r); W, H, D = (float(v) for v in q["box"]); V, N, F, G = q["V"], q["N"], q["F"], q["group"]
        # what glows does so no more than the globes in the pictures
        glow = np.minimum(q["glow"] * k, 1.1); lamp = np.where(glow > 0, glow, q["ceil"] * k); day = q["day"] * np.where(glow > 0, 0.6, 1)
        order = np.argsort(G[F[:, 0]], kind="stable"); F = F[order]; gf = G[F[:, 0]]; groups = []
        for g in np.unique(G):
            v, f = np.flatnonzero(G == g), np.flatnonzero(gf == g); assert v[-1] - v[0] == len(v) - 1 and f[-1] - f[0] == len(f) - 1; lo, hi = V[v].min(0), V[v].max(0)
            groups.append([int(v[0]), len(v), int(f[0]) * 3, len(f) * 3, *(round(float(x), 3) for p in zip(lo, hi) for x in p)])
        assert len(V) < 65536; heads.append({"box": [W, H, D], "n": len(V), "m": len(F) * 3, "groups": groups})
        blobs += [np.round(V * 1000).astype("<i2").tobytes(), np.round(N * 127).astype("i1").tobytes(), (np.clip(q["c"], 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("u1").tobytes(), (np.sqrt(np.clip(np.stack([day, lamp / 4], 1), 0, 1)) * 255 + 0.5).astype("u1").tobytes(), F.astype("<u2").tobytes()]
        d, c = (np.maximum(small(np.load(f"{frm}/room_{r:02d}_{g}_shell.npy"), 2048), 0) * e for g, e in (("day", 3.0), ("ceil", k))); full = [np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}.npy"), 2048), 0) * e for g, e in (("day", 3.0), ("ceil", k))]
        d, c = filled(d, full[0]), np.minimum(filled(c, full[1]), 4); s = d + c; t = (c @ lum) / np.maximum(s @ lum, 1e-6)
        save(s, f"s_{at}", 80); Image.fromarray((np.clip(t, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(f"{out}/t_{at}.webp", quality=80, method=6)
        far = np.load(f"{frm}/far_{r:02d}.npy") / D - 1; SIZE = far.shape; Image.fromarray(depths(far, D)).save(f"{out}/e_{at}.webp", lossless=True, method=6)
        print(r, "lamps", round(float(k), 2), "corners", len(V), "bytes", *(os.path.getsize(f"{out}/{c}_{at}.webp") for c in "ste"), flush=True)
    head = json.dumps(heads, separators=(",", ":")).encode(); head += b" " * (-len(head) % 4)
    # every array begins at a multiple of four
    open(f"{out}/furniture.bin", "wb").write(struct.pack("<I", len(head)) + head + b"".join(b + bytes(-len(b) % 4) for b in blobs)); print("furniture.bin", os.path.getsize(f"{out}/furniture.bin"))


# the sills keep their place, the shops that came later stand behind them
order += [None] * 4 + [(r, g) for r in range(20, 39) for g in ("day", "ceil")]
# and after them the halls behind the doors of offices, hotels and big houses of flats
SHOPS = (12, 13, 14, *range(20, 39))
if "furniture" in sys.argv:
    furniture(SHOPS, sys.argv[sys.argv.index("furniture") + 1]); sys.exit()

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
    at, n, late = SHOPS.index(r) * 5 if r in SHOPS else 0, 1024, g != "day"
    if r in SHOPS:
        D = float(np.load(f"{src}/room_{r:02d}_deep.npy")); far = np.load(f"{src}/room_{r:02d}_far.npy")[..., 0] / D - 1; full = np.load(f"{src}/room_{r:02d}_{g}.npy")
        if late:
            full = globes(full * np.minimum(1, 4 / k / np.maximum(full.max(-1, keepdims=True), 1e-6)), k, far, D); a = np.maximum(small(full), 0)
    save(a * k, f"w_{i}", 92 if r in LEVEL else 84)
    if r not in SHOPS:
        continue
    save(np.maximum(small(full, n), 0) * k, f"r_{at + late}", 90 if r in LEVEL else 82)
    if not late:
        SIZE = far.shape
        m = n * 5 // 8; y, x = np.meshgrid(*[np.minimum(((np.arange(q) + 0.5) * e / q).astype(int), e - 1) for q, e in zip((m, n), far.shape)], indexing="ij"); far = far[y, x]
        cy, cx = (np.abs((np.arange(q) + 0.5) / q * 2 - 1) for q in (m, n)); e = np.maximum(cx[None], cy[:, None]); h = np.minimum(1 / np.maximum(e, 1e-3) - 1, 1) - far
        print(r, "nearest", far.min().round(3), "behind the shell", h.min().round(4), "free", (h > 0.02).mean().round(3))
        h = np.where(h < 0.004, 0, h); t = np.sqrt(thickness(h, far, D) / 0.5); free = h * D > 0.03; rim = ~free & binary_dilation(h * D > 0.15, iterations=4)
        a_, b_ = (h.clip(0, 1) * 2047 + 0.5).astype(int), (t.clip(0, 1) * 31 + 0.5).astype(int); a_[rim] = 0; b_[rim] = 31
        Image.fromarray(np.dstack([a_ >> 3, (a_ & 7) << 5 | b_, a_ * 0]).astype(np.uint8)).save(f"{out}/d_{at // 5}.webp", lossless=True, method=6)
    save(filled(np.maximum(small(np.load(f"{src}/room_{r:02d}_{g}_behind.npy"), n), 0) * k, np.maximum(small(full, n), 0) * k), f"r_{at + 2 + late}", 70)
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
