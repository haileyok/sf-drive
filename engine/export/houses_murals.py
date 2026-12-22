"""Murals for walls towards neighbours (engine/export/houses.ts, dressBare): painted scenes in the flat, bold manner of the city's community murals, each as
mural_<name>.webp (sRGB). wall.wgsl lays one over the wall's own picture, so the brick or the stucco shows through its paint and its paint wears off in places.

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_murals.py [--png DIR]

Drawn here, nothing read: a bay at sundown under a suspension bridge, parrots in big leaves, a geometric sun, waves, poppies and lupines, houses on hills in fog.
Landscape ones are 2:1 (2048 x 1024), square ones 1536 x 1536. --png also writes PNG copies to DIR (for a CPU preview). Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
SS = 2  # drawn at twice the size, then halved: smooth edges
rng = np.random.default_rng(11)


def hexc(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def noise(h, w, cells, seed):
    r = np.random.default_rng(seed)
    g = r.random((cells + 3, cells * w // h + 3)).astype(np.float32)
    im = Image.fromarray(g, "F").resize((w + 3 * w // (cells * w // h), h + 3 * h // cells), Image.BICUBIC)
    return np.asarray(im)[:h, :w]


def painted(im, seed):
    """Brush and wall: soft blotches in the paint, strokes that run across, a little grain. The colours stay flat as a mural's do."""
    a = np.asarray(im).astype(np.float32) / 255.0
    h, w = a.shape[:2]
    big = noise(h, w, 6, seed) - 0.5
    mid = noise(h, w, 40, seed + 1) - 0.5
    strokes = np.asarray(Image.fromarray(((noise(h, w, 90, seed + 2) - 0.5) * 255 + 128).clip(0, 255).astype(np.uint8)).resize((w // 8, h), Image.BILINEAR).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255 - 0.5
    k = 1 + 0.07 * big + 0.035 * mid + 0.05 * strokes
    a = a * k[..., None]
    return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


def canvas(w, h, color):
    im = Image.new("RGB", (w * SS, h * SS), color)
    return im, ImageDraw.Draw(im)


def done(im, name, seed, png):
    im = im.resize((im.width // SS, im.height // SS), Image.LANCZOS)
    im = painted(im, seed)
    im.save(os.path.join(OUT, f"mural_{name}.webp"), quality=88)
    if png:
        im.save(os.path.join(png, f"mural_{name}.png"))
    print("mural", name, im.size)


def grad(d, w, y0, y1, c0, c1, steps=None):
    """Bands of colour from c0 at y0 to c1 at y1: painted, so in steps."""
    n = steps or max(1, int((y1 - y0) / (12 * SS)))
    for i in range(n):
        t = i / max(1, n - 1)
        c = tuple(int(c0[k] + (c1[k] - c0[k]) * t) for k in range(3))
        d.rectangle([0, y0 + (y1 - y0) * i / n, w, y0 + (y1 - y0) * (i + 1) / n + 1], fill=c)


def hills(d, w, base, amp, waves, color, seed, h):
    r = np.random.default_rng(seed)
    ph = r.random(4) * 6.28
    pts = [(0, h)]
    for x in range(0, w + 8 * SS, 8 * SS):
        t = x / w
        y = base - amp * (0.55 * math.sin(t * waves * 3.1 + ph[0]) + 0.3 * math.sin(t * waves * 7.3 + ph[1]) + 0.15 * math.sin(t * waves * 15.0 + ph[2]))
        pts.append((x, y))
    pts.append((w, h))
    d.polygon(pts, fill=color)


def bay(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#f6c48a"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h * 0.55, hexc("#5b3a7a"), hexc("#f7b36b"), 14)
    sx, sy, sr = w * 0.62, h * 0.47, h * 0.13
    d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=hexc("#fde7a6"))
    hills(d, w, h * 0.5, h * 0.06, 2.0, hexc("#8a5a8f"), 1, h)
    hills(d, w, h * 0.56, h * 0.05, 3.0, hexc("#5e4a7d"), 2, h)
    # water: bands, and the sun's road across it
    grad(d, w, h * 0.58, h, hexc("#3c5f8a"), hexc("#1f3354"), 10)
    for i in range(26):
        y = h * 0.6 + i * h * 0.015
        half = sr * (1.2 - i * 0.03) * (0.6 + 0.4 * rng.random())
        d.rectangle([sx - half, y, sx + half, y + h * 0.006], fill=hexc("#f9d58c"))
    for i in range(60):
        y = h * 0.6 + rng.random() * h * 0.4
        x = rng.random() * w
        d.rectangle([x, y, x + w * (0.02 + 0.05 * rng.random()), y + h * 0.004], fill=hexc("#5a7fa8"))
    # a suspension bridge: two towers, the cables between and down to the shores, the deck
    red = hexc("#c8452c")
    deck = h * 0.62
    t1, t2 = w * 0.22, w * 0.78
    for t in (t1, t2):
        d.rectangle([t - w * 0.012, h * 0.2, t - w * 0.004, deck + h * 0.12], fill=red)
        d.rectangle([t + w * 0.004, h * 0.2, t + w * 0.012, deck + h * 0.12], fill=red)
        for k in range(4):
            y = h * 0.22 + k * (deck - h * 0.22) / 4
            d.rectangle([t - w * 0.012, y, t + w * 0.012, y + h * 0.012], fill=red)
    def cable(x0, y0, x1, y1, sag):
        pts = [(x0 + (x1 - x0) * i / 60, y0 + (y1 - y0) * i / 60 + sag * math.sin(math.pi * i / 60)) for i in range(61)]
        d.line(pts, fill=red, width=int(5 * SS))
        return pts
    main = cable(t1, h * 0.21, t2, h * 0.21, deck - h * 0.24)
    cable(-w * 0.05, deck - h * 0.02, t1, h * 0.21, h * 0.05)
    cable(t2, h * 0.21, w * 1.05, deck - h * 0.02, h * 0.05)
    for x, y in main[2:-2:2]:
        d.line([(x, y), (x, deck)], fill=red, width=int(1.5 * SS))
    d.rectangle([0, deck, w, deck + h * 0.022], fill=red)
    d.rectangle([0, deck + h * 0.022, w, deck + h * 0.03], fill=hexc("#7a2a1e"))
    # gulls
    for i in range(7):
        x, y, s = w * (0.3 + 0.5 * rng.random()), h * (0.08 + 0.25 * rng.random()), h * (0.012 + 0.015 * rng.random())
        d.line([(x - s * 2, y - s * 0.6), (x - s, y - s), (x, y), (x + s, y - s), (x + s * 2, y - s * 0.6)], fill=hexc("#3a2a44"), width=int(3 * SS), joint="curve")
    done(im, "bay", 1, png)


def leaf(d, cx, cy, L, Wd, ang, c, rib):
    pts = []
    for i in range(21):
        t = i / 20
        x = L * t
        y = Wd * math.sin(math.pi * t) ** 0.8
        pts.append((x, y))
    pts += [(L * (1 - i / 20), -Wd * math.sin(math.pi * (1 - i / 20)) ** 0.8) for i in range(21)]
    ca, sa = math.cos(ang), math.sin(ang)
    P = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]
    d.polygon(P, fill=c)
    d.line([(cx, cy), (cx + L * ca, cy + L * sa)], fill=rib, width=int(3 * SS))


def parrots(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#3fb3a8"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h, hexc("#57c7b5"), hexc("#2a7f86"), 10)
    for i in range(36):
        leaf(d, rng.random() * w, rng.random() * h, h * (0.18 + 0.2 * rng.random()), h * (0.05 + 0.05 * rng.random()), rng.random() * 6.28, [hexc("#1f6b3f"), hexc("#2f8a4a"), hexc("#155a3a"), hexc("#4aa35a")][i % 4], hexc("#0f3f28"))
    for i in range(9):
        x, y, s = rng.random() * w, rng.random() * h, h * (0.04 + 0.03 * rng.random())
        for k in range(5):
            a = k * 2 * math.pi / 5 + rng.random()
            d.ellipse([x + math.cos(a) * s - s * 0.8, y + math.sin(a) * s - s * 0.8, x + math.cos(a) * s + s * 0.8, y + math.sin(a) * s + s * 0.8], fill=[hexc("#e8432f"), hexc("#f08a2c"), hexc("#e2386b")][i % 3])
        d.ellipse([x - s * 0.35, y - s * 0.35, x + s * 0.35, y + s * 0.35], fill=hexc("#f7d44a"))
    # a branch and three parrots on it
    by = h * 0.68
    d.line([(-10, by + h * 0.05), (w * 0.4, by), (w * 0.75, by - h * 0.03), (w + 10, by + h * 0.02)], fill=hexc("#5a3a22"), width=int(18 * SS), joint="curve")
    for k, px in enumerate((w * 0.25, w * 0.5, w * 0.72)):
        s = h * 0.16 * (1 + 0.1 * k)
        py = by - s * 0.95
        green, dark = hexc("#4cbb3c"), hexc("#2c8a2a")
        d.polygon([(px - s * 0.15, py + s * 0.5), (px + s * 0.15, py + s * 0.5), (px + s * 0.05, py + s * 1.6), (px - s * 0.1, py + s * 1.55)], fill=dark)  # tail
        d.ellipse([px - s * 0.38, py - s * 0.2, px + s * 0.38, py + s * 0.75], fill=green)  # body
        d.ellipse([px - s * 0.3, py + s * 0.05, px + s * 0.22, py + s * 0.6], fill=dark)  # wing
        hx, hy, hr = px + s * 0.12, py - s * 0.3, s * 0.27
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=green)
        d.ellipse([hx - hr * 0.2, hy - hr * 0.7, hx + hr * 0.9, hy + hr * 0.5], fill=hexc("#d8342c"))  # red face
        d.ellipse([hx + hr * 0.15, hy - hr * 0.35, hx + hr * 0.45, hy - hr * 0.05], fill=hexc("#f4f0e0"))
        d.ellipse([hx + hr * 0.25, hy - hr * 0.28, hx + hr * 0.4, hy - hr * 0.12], fill=hexc("#141414"))
        d.polygon([(hx + hr * 0.75, hy - hr * 0.2), (hx + hr * 1.35, hy + hr * 0.15), (hx + hr * 0.8, hy + hr * 0.55)], fill=hexc("#f1e3b0"))  # beak
    done(im, "parrots", 2, png)


def geo(png):
    W, H = 2048, 1024
    pal = [hexc(c) for c in ("#1d2c6b", "#e24a6c", "#f5a524", "#14a3a0", "#f6e3b4", "#7b2f8f", "#ef6b2f")]
    im, d = canvas(W, H, pal[0])
    w, h = W * SS, H * SS
    # stripes, a sun of rings and rays, zigzags and triangles
    for i in range(12):
        d.rectangle([0, i * h / 12, w, (i + 0.5) * h / 12], fill=pal[(i % 3) + 1] if i % 4 == 0 else pal[0])
    cx, cy = w * 0.5, h * 0.55
    for k in range(48):
        a0, a1 = k * 2 * math.pi / 48, (k + 0.5) * 2 * math.pi / 48
        d.polygon([(cx, cy), (cx + math.cos(a0) * w, cy + math.sin(a0) * w), (cx + math.cos(a1) * w, cy + math.sin(a1) * w)], fill=pal[[2, 6, 1][k % 3]])
    for k, R in enumerate((0.42, 0.36, 0.3, 0.24, 0.18, 0.12, 0.06)):
        d.ellipse([cx - R * h, cy - R * h, cx + R * h, cy + R * h], fill=pal[[4, 3, 5, 2, 1, 4, 6][k]])
    for row in range(2):
        y = h * (0.12 if row == 0 else 0.9)
        pts = []
        for i in range(41):
            pts.append((i * w / 40, y + (h * 0.05 if i % 2 else -h * 0.05)))
        d.line(pts, fill=pal[4], width=int(14 * SS))
    for i in range(14):
        x = (i + 0.5) * w / 14
        s = h * 0.07
        d.polygon([(x - s, h), (x + s, h), (x, h - s * 1.6)], fill=pal[[3, 5, 2][i % 3]])
        d.polygon([(x - s, 0), (x + s, 0), (x, s * 1.6)], fill=pal[[1, 3, 6][i % 3]])
    done(im, "geo", 3, png)


def waves(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#e9dfc6"))
    w, h = W * SS, H * SS
    d.ellipse([w * 0.72, h * 0.1, w * 0.72 + h * 0.3, h * 0.4], fill=hexc("#d9472b"))
    blues = [hexc(c) for c in ("#1b3a6b", "#24508a", "#2f6aa6", "#4b8cc2", "#7fb2d8")]
    for row in range(9):
        y0 = h * (0.35 + row * 0.08)
        c = blues[row % len(blues)]
        amp, lam = h * (0.05 + 0.012 * row), w / (5 + row)
        pts = [(0, h)]
        for x in range(0, w + 4 * SS, 4 * SS):
            t = (x / lam + row * 0.37) % 1.0
            y = y0 - amp * (math.sin(t * math.pi) ** 2) * (1.4 if t < 0.5 else 1.0)
            pts.append((x, y))
        pts.append((w, h))
        d.polygon(pts, fill=c)
        # foam: curls of white along the crests
        for k in range(int(w / lam) + 2):
            xc = (k - row * 0.37 + 0.5) * lam
            for j in range(5):
                r2 = amp * (0.25 - 0.04 * j)
                d.ellipse([xc - r2 + j * r2 * 0.9, y0 - amp * 1.2 - r2 + j * r2 * 0.3, xc + r2 + j * r2 * 0.9, y0 - amp * 1.2 + r2 + j * r2 * 0.3], fill=hexc("#f4f1e6"))
    done(im, "waves", 4, png)


def poppies(png):
    W, H = 1536, 1536
    im, d = canvas(W, H, hexc("#1c3b4a"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h, hexc("#24485a"), hexc("#16303b"), 8)
    for i in range(30):
        # lupine: a stalk of small blue-violet blossoms
        x, y, L = rng.random() * w, h * (0.35 + 0.6 * rng.random()), h * (0.15 + 0.15 * rng.random())
        d.line([(x, y), (x, y - L)], fill=hexc("#3f7a4a"), width=int(4 * SS))
        for k in range(14):
            t = k / 14
            s = h * 0.012 * (1.2 - t * 0.7)
            d.ellipse([x - s * 1.6, y - L * t - s, x + s * 1.6, y - L * t + s], fill=[hexc("#6a5acd"), hexc("#7b68ee"), hexc("#4b3fa8")][k % 3])
    for i in range(22):
        x, y, s = rng.random() * w, h * (0.2 + 0.75 * rng.random()), h * (0.03 + 0.04 * rng.random())
        d.line([(x, y + s), (x + s * 0.3, y + s * 5)], fill=hexc("#5a8f4a"), width=int(5 * SS))
        for k in range(4):
            a = k * math.pi / 2 + 0.4
            d.ellipse([x + math.cos(a) * s * 0.7 - s, y + math.sin(a) * s * 0.7 - s, x + math.cos(a) * s * 0.7 + s, y + math.sin(a) * s * 0.7 + s], fill=[hexc("#f28c1c"), hexc("#f6a531"), hexc("#e9731a")][(i + k) % 3])
        d.ellipse([x - s * 0.3, y - s * 0.3, x + s * 0.3, y + s * 0.3], fill=hexc("#f9d24a"))
    done(im, "poppies", 5, png)


def hillsfog(png):
    W, H = 1536, 1536
    im, d = canvas(W, H, hexc("#9cc6d8"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h * 0.5, hexc("#7fb0cc"), hexc("#d7e6ea"), 10)
    # a lattice radio tower on the far hill
    tx = w * 0.7
    d.polygon([(tx - w * 0.05, h * 0.45), (tx + w * 0.05, h * 0.45), (tx + w * 0.008, h * 0.12), (tx - w * 0.008, h * 0.12)], outline=hexc("#c0392b"), width=int(6 * SS))
    for k in range(6):
        y = h * (0.12 + k * 0.055)
        hw = w * (0.008 + 0.042 * k / 5)
        d.line([(tx - hw, y), (tx + hw, y)], fill=hexc("#c0392b"), width=int(5 * SS))
    hills(d, w, h * 0.48, h * 0.06, 1.6, hexc("#5f8f6a"), 7, h)
    # fog over the far hill
    for k in range(5):
        d.ellipse([w * (0.1 + 0.2 * k) - w * 0.2, h * 0.38, w * (0.1 + 0.2 * k) + w * 0.2, h * 0.5], fill=hexc("#eef3f3"))
    hills(d, w, h * 0.66, h * 0.1, 1.2, hexc("#8a9a5a"), 8, h)
    # rows of houses down the near hill, each a colour, with windows and a cornice
    cols = [hexc(c) for c in ("#f3d36b", "#e98a6f", "#8fc1a9", "#c9a3d8", "#f4f0e6", "#7fb0d8", "#e7b76b", "#d96b6b")]
    for row in range(5):
        y = h * (0.6 + row * 0.085)
        hw = w / (9 - row)
        x = -rng.random() * hw
        k = row * 3
        while x < w:
            c = cols[k % len(cols)]
            hh = h * (0.09 + 0.02 * row)
            d.rectangle([x, y - hh, x + hw * 0.96, y + h * 0.1], fill=c)
            d.rectangle([x - hw * 0.02, y - hh - h * 0.012, x + hw * 0.98, y - hh], fill=hexc("#f7f3ea"))
            for wi in range(2):
                for wj in range(2):
                    wx, wy = x + hw * (0.18 + wi * 0.42), y - hh + h * (0.02 + wj * 0.045)
                    d.rectangle([wx, wy, wx + hw * 0.22, wy + h * 0.03], fill=hexc("#2c3e50"))
            x += hw
            k += 1
    done(im, "hillsfog", 6, png)


if __name__ == "__main__":
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    os.makedirs(OUT, exist_ok=True)
    for f in (bay, parrots, geo, waves, poppies, hillsfog):
        f(png)
