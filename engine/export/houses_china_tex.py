"""Pictures for Chinatown's houses, for engine/export/houses.ts:

  china_fret_c.webp              iron railings of balconies, cut out (alpha is the iron): four panels side by side, each 1 m wide and 1 m high: 0 a key fret
                                 of squares in squares, 1 cracked ice, 2 a lattice of diamonds with a coin at each crossing, 3 bars with a band of rings
                                 over them. White: the vertex colour paints them red, jade, gold or black.
  china_tile_c.webp, _d.png      glazed barrel tiles of the pent roofs, as they lie: 0.4 m across (two pitches of 0.2 m, the cover tile's crest at u 0.25 and 0.75)
                                 and 1.2 m down the slope (four courses of 0.3 m, each tile's lower end shading the one below). Pale: the vertex colour
                                 gives the glaze its jade, yellow or blue; each tile its own shade, glaze pooled at its foot, grime in the pans.

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_china_tex.py
"""
import os

import numpy as np
from PIL import Image, ImageDraw

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
rng = np.random.default_rng(31)


def fret_panels():
    S, K = 512, 4                      # 512 px a metre in the picture, drawn 4 times larger and shrunk
    big = Image.new("L", (S * 4 * K, S * K), 0)
    m = lambda v: int(round(v * S * K))          # metres to pixels of the big picture
    bar = 0.018                                   # flat iron 18 mm wide
    for p in range(4):
        # each panel drawn on its own, so that nothing runs over into the next
        one = Image.new("L", (S * K, S * K), 0)
        d = ImageDraw.Draw(one)
        x0 = 0
        R = lambda a, b, c, e, w=bar: d.rectangle([x0 + m(a) - m(w) // 2, m(b) - m(w) // 2, x0 + m(c) + m(w) // 2, m(e) + m(w) // 2], fill=255)
        # the frame: top and bottom rail, posts at the ends
        R(0.0, 0.02, 1.0, 0.02, 0.035); R(0.0, 0.98, 1.0, 0.98, 0.035); R(0.01, 0.0, 0.01, 1.0, 0.03); R(0.99, 0.0, 0.99, 1.0, 0.03)
        if p == 0:
            # key fret: two rows of squares in squares, joined
            for row in range(2):
                y0, y1 = 0.1 + row * 0.42, 0.46 + row * 0.42
                for c in range(4):
                    a, b = 0.04 + c * 0.24, 0.24 + c * 0.24
                    R(a, y0, b, y0); R(a, y1, b, y1); R(a, y0, a, y1); R(b, y0, b, y1)
                    R(a + 0.06, y0 + 0.08, b - 0.06, y0 + 0.08); R(a + 0.06, y1 - 0.08, b - 0.06, y1 - 0.08)
                    R(a + 0.06, y0 + 0.08, a + 0.06, y1 - 0.08); R(b - 0.06, y0 + 0.08, b - 0.06, y1 - 0.14)
                    R(a + 0.12, y1 - 0.14, b - 0.06, y1 - 0.14)
                R(0.0, (y0 + y1) / 2, 0.04, (y0 + y1) / 2); R(0.96, (y0 + y1) / 2, 1.0, (y0 + y1) / 2)
        elif p == 1:
            # cracked ice: a grid of points shaken, each cell cut once more across a corner
            n = 5
            P = {}
            for i in range(n + 1):
                for j in range(n + 1):
                    edge_i, edge_j = i in (0, n), j in (0, n)
                    P[i, j] = (i / n + (0 if edge_i else rng.uniform(-0.06, 0.06)), 0.02 + 0.96 * j / n + (0 if edge_j else rng.uniform(-0.05, 0.05)))
            L = lambda a, b: d.line([x0 + m(a[0]), m(a[1]), x0 + m(b[0]), m(b[1])], fill=255, width=m(bar))
            for i in range(n + 1):
                for j in range(n + 1):
                    if i < n: L(P[i, j], P[i + 1, j])
                    if j < n: L(P[i, j], P[i, j + 1])
                    if i < n and j < n:
                        k = rng.integers(4)
                        a, b = [((P[i, j], P[i + 1, j + 1])), ((P[i + 1, j], P[i, j + 1])), ((P[i, j], P[i + 1, j + 1])), ((P[i + 1, j], P[i, j + 1]))][k]
                        t = rng.uniform(0.3, 0.7)
                        L(((a[0] * t + P[i + 1, j][0] * (1 - t)), (a[1] * t + P[i + 1, j][1] * (1 - t))), b) if k % 2 else L(a, ((b[0] * t + P[i, j + 1][0] * (1 - t)), (b[1] * t + P[i, j + 1][1] * (1 - t))))
        elif p == 2:
            # diamonds with a coin at each crossing
            for k in range(-6, 7):
                d.line([x0 + m(k * 0.2), m(0.02), x0 + m(k * 0.2 + 0.96), m(0.98)], fill=255, width=m(bar))
                d.line([x0 + m(k * 0.2 + 0.96), m(0.02), x0 + m(k * 0.2), m(0.98)], fill=255, width=m(bar))
            for i in range(0, 11):
                for j in range(0, 11):
                    cx, cy = i * 0.1, 0.02 + j * 0.096
                    if (i + j) % 2 or not (0.03 < cx < 0.97 and 0.05 < cy < 0.95):
                        continue
                    r = 0.035
                    d.ellipse([x0 + m(cx - r), m(cy - r), x0 + m(cx + r), m(cy + r)], outline=255, width=m(0.012))
        else:
            # bars, a band of rings over them
            for k in range(1, 12):
                R(k / 12, 0.36, k / 12, 1.0, 0.016)
            R(0.0, 0.32, 1.0, 0.32, 0.02); R(0.0, 0.10, 1.0, 0.10, 0.02)
            for k in range(8):
                cx, r = (k + 0.5) / 8, 0.075
                d.ellipse([x0 + m(cx - r), m(0.21 - r), x0 + m(cx + r), m(0.21 + r)], outline=255, width=m(0.014))
        big.paste(one, (p * S * K, 0))
    # keep each panel inside its own square
    a = np.asarray(big, np.float32) / 255
    for p in range(4):
        a[:, p * S * K:p * S * K + 2] = 0
    small = Image.fromarray((a * 255).astype(np.uint8), "L").resize((S * 4, S), Image.BOX)
    al = np.asarray(small, np.float32) / 255
    al = np.clip((al - 0.25) * 2.2, 0, 1)        # hard edges: it is cut out
    rgb = np.full((S, S * 4, 3), 0.85, np.float32) * (0.92 + 0.08 * rng.random((S, S * 4, 1)))
    c = (rgb ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    rgba = np.dstack([c, (al * 255 + 0.5).astype(np.uint8)])
    Image.fromarray(rgba, "RGBA").save(f"{OUT}china_fret_c.webp", quality=95, lossless=True, exact=True)
    print("china_fret_c", rgba.shape[1], "x", rgba.shape[0], "iron share", round(float(al.mean()), 3))


def tiles():
    W, H = 512, 1536                 # 0.4 m across, 1.2 m down: 1280 px a metre
    u = (np.arange(W) + 0.5) / W * 0.4
    v = (np.arange(H) + 0.5) / H * 1.2
    U, V = np.meshgrid(u, v)
    col_i = np.floor(U / 0.1).astype(int)           # half-pitch columns: pans and covers alternate
    course = np.floor(V / 0.3).astype(int)
    f = (V % 0.3) / 0.3                              # 0 at the top of a tile's visible length, 1 at its foot
    cover = (col_i % 2 == 0)                          # covers' crests at 0.05 and 0.25 within each 0.2 pitch, as the geometry's cosine has them (u 0.25, 0.75 of the picture)
    ids = (col_i * 7 + course * 13) % 97
    shade = 0.88 + 0.12 * rng.random(97)[ids]
    hue = (rng.random((97, 3)) - 0.5) * 0.06
    base = np.ones((H, W, 3), np.float32) * 0.8
    base *= shade[..., None]
    base += hue[ids]
    # glaze pools at the foot of each tile, thin at the top where the tile above covers it
    pool = 0.85 + 0.2 * f ** 2
    base *= pool[..., None]
    # the overlap: the foot of each tile throws a thin dark line on the one below, its lip a bright edge
    lip = np.exp(-((f - 1.0) / 0.025) ** 2) + np.exp(-((f - 0.0) / 0.02) ** 2)
    base *= (1 - 0.35 * np.exp(-((f - 0.02) / 0.03) ** 2))[..., None]
    # grime in the pans, and runs from the lips down them
    grime = np.where(cover, 0.0, 0.25) * (0.5 + 0.5 * f)
    run = (rng.random((1, W)) < 0.04) * np.exp(-((f - 0.4) / 0.4) ** 2)
    base *= (1 - 0.35 * np.clip(grime + run * 0.6, 0, 1))[..., None]
    # height for the normals: the lip a step, a little waviness of the glaze
    h = 0.8 * f + 0.02 * np.sin(U * 90 + course * 2.1) * np.sin(V * 60)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * 4
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * 4
    gy[np.abs(gy) > 0.2] = 0                         # the jump at each course: no slope, the edge is drawn in the colour
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    rough = 0.12 + 0.5 * np.clip(grime + run * 0.6, 0, 1) + 0.1 * lip
    c = (np.clip(base, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(c, "RGB").save(f"{OUT}china_tile_c.webp", quality=92)
    d = np.dstack([(n[..., 0] * 0.5 + 0.5) * 255 + 0.5, (n[..., 1] * 0.5 + 0.5) * 255 + 0.5, np.clip(rough, 0, 1) * 255 + 0.5, np.zeros(h.shape)]).astype(np.uint8)
    Image.fromarray(d, "RGBA").save(f"{OUT}china_tile_d.png", compress_level=3)
    print("china_tile", W, "x", H, "mean", np.round(base.reshape(-1, 3).mean(0), 3))


fret_panels()
tiles()
