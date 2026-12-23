"""Murals of the Mission (engine/export/houses.ts: walls and garage doors in the Mission, all over its painted alleys), in the bright, flat manner of its community
murals: a heart in flames among marigolds, maize under a sun and volcanoes, a sugar skull wreathed in flowers, a long-tailed bird in the leaves, strings of cut-paper banners
over marigolds, prickly pears and agaves under a rayed sun, and bands of step frets. Each as mural_m_<name>.webp (sRGB), as houses_murals.py makes its own.

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_murals_mission.py [--png DIR]

Uses the brush and canvas of houses_murals.py (loaded from beside this file). Drawn here, nothing read. Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex (new names
only: what is there is linked into parts and stays as it is).
"""
import importlib.util
import math
import os
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("houses_murals", os.path.join(os.path.dirname(os.path.abspath(__file__)), "houses_murals.py"))
hm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hm)
SS, canvas, grad, hexc, hills = hm.SS, hm.canvas, hm.grad, hm.hexc, hm.hills
if os.environ.get("MURAL_OUT"):
    hm.OUT = os.environ["MURAL_OUT"]  # a trial elsewhere
rng = np.random.default_rng(23)


def done(im, name, seed, png):
    path = os.path.join(hm.OUT, f"mural_{name}.webp")
    if os.path.exists(path):
        print("kept", path)
        return
    small = im.resize((im.width // SS, im.height // SS), hm.Image.LANCZOS)
    small = hm.painted(small, seed)
    small.save(path, quality=88)
    if png:
        small.save(os.path.join(png, f"mural_{name}.png"))
    print("mural", name, small.size)


def marigold(d, x, y, s, cs=("#f39c12", "#e67e22", "#f5b041", "#d35400")):
    """A cempasuchil: rings of round petals, darker inside."""
    for k, f in enumerate((1.0, 0.78, 0.55, 0.32)):
        r = s * f
        n = max(6, int(14 * f))
        for i in range(n):
            a = i * 2 * math.pi / n + k * 0.4
            px, py, pr = x + math.cos(a) * r * 0.62, y + math.sin(a) * r * 0.62, r * 0.42
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=hexc(cs[k % len(cs)]))
    d.ellipse([x - s * 0.15, y - s * 0.15, x + s * 0.15, y + s * 0.15], fill=hexc("#9c4a0a"))


def leaf(d, cx, cy, L, Wd, ang, c, rib="#1e5631"):
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for i in range(21):
        t = i / 20
        pts.append((t, Wd * math.sin(math.pi * t) ** 0.8))
    poly = [(cx + ca * L * t - sa * w, cy + sa * L * t + ca * w) for t, w in pts] + [(cx + ca * L * t + sa * w, cy + sa * L * t - ca * w) for t, w in reversed(pts)]
    d.polygon(poly, fill=hexc(c))
    d.line([(cx, cy), (cx + ca * L, cy + sa * L)], fill=hexc(rib), width=int(3 * SS))


def sun(d, cx, cy, r, rays, c0, c1, ray_len=1.7):
    for i in range(rays):
        a0, a1, am = (i - 0.32) * 2 * math.pi / rays, (i + 0.32) * 2 * math.pi / rays, i * 2 * math.pi / rays
        L = r * (ray_len if i % 2 == 0 else ray_len * 0.78)
        d.polygon([(cx + math.cos(a0) * r * 0.95, cy + math.sin(a0) * r * 0.95), (cx + math.cos(am) * L, cy + math.sin(am) * L), (cx + math.cos(a1) * r * 0.95, cy + math.sin(a1) * r * 0.95)], fill=hexc(c1 if i % 2 else c0))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=hexc(c0))
    d.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78], fill=hexc(c1))


def heart(png):
    W, H = 1536, 1536
    im, d = canvas(W, H, hexc("#1b2a6b"))
    w, h = W * SS, H * SS
    # rays from behind, in two blues
    cx, cy = w * 0.5, h * 0.47
    for i in range(32):
        a0, a1 = i * 2 * math.pi / 32, (i + 1) * 2 * math.pi / 32
        d.polygon([(cx, cy), (cx + math.cos(a0) * w, cy + math.sin(a0) * w), (cx + math.cos(a1) * w, cy + math.sin(a1) * w)], fill=hexc("#22357f" if i % 2 else "#1b2a6b"))
    # flames over the top
    for i in range(9):
        x = cx + (i - 4) * w * 0.035
        top = cy - h * (0.33 + 0.06 * math.cos(i * 0.9))
        d.polygon([(x - w * 0.04, cy - h * 0.12), (x, top), (x + w * 0.04, cy - h * 0.12)], fill=hexc(["#f1c40f", "#e67e22", "#e74c3c"][i % 3]))
    # the heart: two lobes and a point
    r = w * 0.15
    d.ellipse([cx - 2 * r, cy - r * 1.1, cx, cy + r * 0.9], fill=hexc("#c0392b"))
    d.ellipse([cx, cy - r * 1.1, cx + 2 * r, cy + r * 0.9], fill=hexc("#c0392b"))
    d.polygon([(cx - 1.93 * r, cy + r * 0.05), (cx + 1.93 * r, cy + r * 0.05), (cx, cy + r * 2.3)], fill=hexc("#c0392b"))
    # light on its left lobe, a band of thorns round it
    d.ellipse([cx - 1.5 * r, cy - r * 0.75, cx - 0.8 * r, cy - r * 0.2], fill=hexc("#e8574a"))
    for i in range(23):
        t = i / 22
        x = cx - 1.8 * r + 3.6 * r * t
        y = cy + r * 0.25 + math.sin(t * math.pi * 6) * r * 0.08
        d.ellipse([x - r * 0.07, y - r * 0.05, x + r * 0.07, y + r * 0.05], fill=hexc("#2d5a27"))
        d.line([(x, y), (x + r * 0.05, y - r * 0.12)], fill=hexc("#1d3d1a"), width=int(4 * SS))
    # a cross on top among the flames
    d.rectangle([cx - w * 0.008, cy - h * 0.26, cx + w * 0.008, cy - h * 0.13], fill=hexc("#f7e9b0"))
    d.rectangle([cx - w * 0.03, cy - h * 0.23, cx + w * 0.03, cy - h * 0.214], fill=hexc("#f7e9b0"))
    # marigolds along the foot and up the sides
    for i in range(16):
        x = w * (0.03 + 0.94 * i / 15)
        marigold(d, x, h * (0.92 + 0.03 * math.sin(i)), w * (0.045 + 0.015 * (i % 3)))
    for i in range(6):
        for s in (-1, 1):
            marigold(d, cx + s * w * (0.44 - 0.02 * (i % 2)), h * (0.2 + 0.12 * i), w * 0.035)
    done(im, "m_heart", 31, png)


def maize(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#f6c453"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h * 0.62, hexc("#e8562a"), hexc("#f8c24a"), 9)
    sun(d, w * 0.5, h * 0.3, h * 0.13, 20, "#fbe36b", "#f39c12", 2.0)
    # two volcanoes, one smoking, and blue mountains behind
    hills(d, w, h * 0.58, h * 0.06, 2.4, hexc("#5b6fb5"), 41, h)
    for vx, vh, smoke in ((0.2, 0.34, True), (0.8, 0.28, False)):
        x, top = w * vx, h * (0.62 - vh)
        d.polygon([(x - w * 0.16, h * 0.64), (x - w * 0.025, top), (x + w * 0.025, top), (x + w * 0.16, h * 0.64)], fill=hexc("#3d4f8f"))
        d.polygon([(x - w * 0.045, top + h * 0.06), (x - w * 0.025, top), (x + w * 0.025, top), (x + w * 0.045, top + h * 0.06)], fill=hexc("#f4f4f0"))
        if smoke:
            for k in range(5):
                s = h * (0.03 + 0.012 * k)
                d.ellipse([x - s + k * w * 0.012, top - h * 0.05 * (k + 1) - s, x + s + k * w * 0.012, top - h * 0.05 * (k + 1) + s], fill=hexc("#d9d3c7"))
    # a field, furrowed
    d.rectangle([0, h * 0.63, w, h], fill=hexc("#7a4b23"))
    for k in range(9):
        y = h * (0.66 + 0.04 * k)
        d.line([(0, y), (w, y + h * 0.01)], fill=hexc("#5e3819"), width=int(5 * SS))
    # stalks of maize with ears in their husks
    for i in range(13):
        x = w * (0.04 + 0.92 * i / 12) + (rng.random() - 0.5) * w * 0.02
        base, top = h * (0.97 - 0.02 * (i % 2)), h * (0.36 + 0.08 * rng.random())
        d.line([(x, base), (x, top)], fill=hexc("#2e7d32"), width=int(9 * SS))
        for k in range(5):
            y = base - (base - top) * (0.15 + 0.17 * k)
            s = 1 if (k + i) % 2 else -1
            leaf(d, x, y, h * 0.2, h * 0.025, -math.pi / 2 + s * (0.9 + 0.2 * k), "#43a047", "#1b5e20")
        ey = base - (base - top) * 0.5
        d.ellipse([x + w * 0.006, ey - h * 0.07, x + w * 0.03, ey + h * 0.02], fill=hexc("#f9d342"))
        for q in range(5):
            for p in range(2):
                gx, gy = x + w * (0.011 + 0.008 * p), ey - h * (0.055 - 0.015 * q)
                d.ellipse([gx - SS * 4, gy - SS * 4, gx + SS * 4, gy + SS * 4], fill=hexc("#e2a812"))
        leaf(d, x + w * 0.004, ey + h * 0.03, h * 0.11, h * 0.02, -math.pi / 2 + 0.25, "#9ccc65", "#558b2f")
        d.polygon([(x - w * 0.006, top), (x, top - h * 0.07), (x + w * 0.006, top)], fill=hexc("#c9a227"))
    done(im, "m_maize", 32, png)


def calavera(png):
    W, H = 1536, 1536
    im, d = canvas(W, H, hexc("#5b2a86"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h, hexc("#6c3483"), hexc("#341b55"), 7)
    cx, cy = w * 0.5, h * 0.46
    # a wreath of flowers round it
    for i in range(26):
        a = i * 2 * math.pi / 26
        x, y = cx + math.cos(a) * w * 0.37, cy + math.sin(a) * h * 0.37
        if i % 3 == 0:
            leaf(d, x, y, w * 0.08, w * 0.02, a + 1.9, "#27ae60", "#145a32")
        marigold(d, x, y, w * (0.04 + 0.012 * (i % 2)), ("#e84393", "#fd79a8", "#d63031", "#fab1a0") if i % 2 else ("#f39c12", "#e67e22", "#f5b041", "#d35400"))
    # the skull
    d.ellipse([cx - w * 0.24, cy - h * 0.27, cx + w * 0.24, cy + h * 0.16], fill=hexc("#f5efe0"))
    d.rounded_rectangle([cx - w * 0.15, cy + h * 0.06, cx + w * 0.15, cy + h * 0.3], radius=w * 0.04, fill=hexc("#f5efe0"))
    # eyes: flowers in dark sockets
    for s in (-1, 1):
        ex = cx + s * w * 0.1
        d.ellipse([ex - w * 0.075, cy - h * 0.06, ex + w * 0.075, cy + h * 0.07], fill=hexc("#1c1c2e"))
        for k in range(8):
            a = k * math.pi / 4
            px, py = ex + math.cos(a) * w * 0.035, cy + h * 0.005 + math.sin(a) * w * 0.035
            d.ellipse([px - w * 0.022, py - w * 0.022, px + w * 0.022, py + w * 0.022], fill=hexc("#00b894" if s < 0 else "#0984e3"))
        d.ellipse([ex - w * 0.018, cy - h * 0.013, ex + w * 0.018, cy + h * 0.023], fill=hexc("#fdcb6e"))
    # the nose, a heart upside down
    d.polygon([(cx - w * 0.03, cy + h * 0.1), (cx + w * 0.03, cy + h * 0.1), (cx, cy + h * 0.15)], fill=hexc("#1c1c2e"))
    # teeth, stitched
    d.line([(cx - w * 0.11, cy + h * 0.22), (cx + w * 0.11, cy + h * 0.22)], fill=hexc("#1c1c2e"), width=int(5 * SS))
    for k in range(9):
        x = cx - w * 0.1 + k * w * 0.025
        d.line([(x, cy + h * 0.195), (x, cy + h * 0.245)], fill=hexc("#1c1c2e"), width=int(4 * SS))
    # scrolls on the brow and cheeks
    for k in range(7):
        a = math.pi * (1.15 + 0.7 * k / 6)
        x, y = cx + math.cos(a) * w * 0.17, cy - h * 0.07 + math.sin(a) * h * 0.13
        d.ellipse([x - w * 0.018, y - w * 0.018, x + w * 0.018, y + w * 0.018], fill=hexc(["#e84393", "#00b894", "#fdcb6e", "#0984e3"][k % 4]))
    for s in (-1, 1):
        for k in range(4):
            x, y = cx + s * w * (0.16 + 0.012 * k), cy + h * (0.1 + 0.03 * k)
            d.arc([x - w * 0.03, y - w * 0.03, x + w * 0.03, y + w * 0.03], 0, 300, fill=hexc("#e17055"), width=int(5 * SS))
    done(im, "m_calavera", 33, png)


def quetzal(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#0e6655"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h, hexc("#148f77"), hexc("#0b4f43"), 8)
    # big leaves behind
    for i in range(34):
        leaf(d, rng.random() * w, rng.random() * h, h * (0.25 + 0.2 * rng.random()), h * (0.05 + 0.03 * rng.random()), rng.random() * 6.28, ["#1e8449", "#239b56", "#196f3d", "#28b463"][i % 4], "#0b3d22")
    # flowers among them
    for i in range(14):
        x, y, s = rng.random() * w, rng.random() * h, h * (0.04 + 0.03 * rng.random())
        for k in range(5):
            a = k * 2 * math.pi / 5
            d.ellipse([x + math.cos(a) * s - s * 0.7, y + math.sin(a) * s - s * 0.7, x + math.cos(a) * s + s * 0.7, y + math.sin(a) * s + s * 0.7], fill=hexc(["#e74c3c", "#f39c12", "#ec407a"][i % 3]))
        d.ellipse([x - s * 0.4, y - s * 0.4, x + s * 0.4, y + s * 0.4], fill=hexc("#fff176"))
    # the bird on a branch: green body, red breast, a tail of long plumes sweeping right
    d.line([(w * 0.05, h * 0.62), (w * 0.62, h * 0.55)], fill=hexc("#5d4037"), width=int(16 * SS))
    bx, by = w * 0.3, h * 0.42
    for k in range(3):
        pts = []
        for i in range(31):
            t = i / 30
            pts.append((bx + w * 0.04 + t * w * (0.55 + 0.08 * k), by + h * 0.12 + math.sin(t * 3.0 + k) * h * 0.05 + t * h * (0.18 + 0.06 * k)))
        d.line(pts, fill=hexc(["#00a86b", "#2ecc71", "#00796b"][k]), width=int((26 - 6 * k) * SS))
    d.ellipse([bx - w * 0.05, by - h * 0.12, bx + w * 0.07, by + h * 0.16], fill=hexc("#00a86b"))
    d.ellipse([bx - w * 0.035, by + h * 0.0, bx + w * 0.045, by + h * 0.15], fill=hexc("#d32f2f"))
    d.ellipse([bx - w * 0.035, by - h * 0.22, bx + w * 0.04, by - h * 0.06], fill=hexc("#00a86b"))
    d.polygon([(bx - w * 0.01, by - h * 0.22), (bx + w * 0.015, by - h * 0.3), (bx + w * 0.03, by - h * 0.2)], fill=hexc("#00c853"))
    d.polygon([(bx - w * 0.035, by - h * 0.14), (bx - w * 0.06, by - h * 0.12), (bx - w * 0.033, by - h * 0.11)], fill=hexc("#fbc02d"))
    d.ellipse([bx - w * 0.02, by - h * 0.17, bx - w * 0.008, by - h * 0.145], fill=hexc("#111111"))
    d.polygon([(bx + w * 0.0, by - h * 0.04), (bx + w * 0.1, by + h * 0.05), (bx + w * 0.05, by + h * 0.12)], fill=hexc("#00897b"))
    done(im, "m_quetzal", 34, png)


def papel(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#2e86de"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h * 0.7, hexc("#54a0ff"), hexc("#c8e6ff"), 8)
    # rows of houses of the Mission, flat, each a colour
    cols = ["#ff6b6b", "#feca57", "#48dbfb", "#1dd1a1", "#ff9ff3", "#f368e0", "#ff9f43", "#c8d6e5"]
    x, k = 0.0, 0
    while x < w:
        hw, hh = w * (0.07 + 0.03 * rng.random()), h * (0.22 + 0.1 * rng.random())
        d.rectangle([x, h * 0.72 - hh, x + hw, h * 0.75], fill=hexc(cols[k % len(cols)]))
        d.rectangle([x - SS * 6, h * 0.72 - hh - h * 0.02, x + hw + SS * 6, h * 0.72 - hh], fill=hexc("#f5f6fa"))
        for q in range(2):
            for p in range(2):
                wx, wy = x + hw * (0.15 + 0.45 * p), h * 0.72 - hh + h * (0.04 + 0.09 * q)
                d.rectangle([wx, wy, wx + hw * 0.28, wy + h * 0.06], fill=hexc("#222f3e"))
        x += hw
        k += 1
    # marigolds along the foot
    d.rectangle([0, h * 0.75, w, h], fill=hexc("#10ac84"))
    for i in range(26):
        marigold(d, w * (i + 0.5) / 26, h * (0.86 + 0.06 * math.sin(i * 1.7)), h * (0.05 + 0.02 * (i % 3)))
    # three strings of cut paper banners
    for row, y0 in enumerate((0.06, 0.2, 0.34)):
        n = 9 + row
        bw = w / n
        d.line([(0, h * y0), (w, h * y0)], fill=hexc("#576574"), width=int(3 * SS))
        for i in range(n):
            x0, top = i * bw + bw * 0.06, h * y0
            c = ["#ee5253", "#ff9f43", "#feca57", "#10ac84", "#5f27cd", "#ff6b81"][(i + row * 2) % 6]
            bh = h * 0.11
            pts = [(x0, top), (x0 + bw * 0.88, top), (x0 + bw * 0.88, top + bh)]
            for z in range(6, -1, -1):
                pts.append((x0 + bw * 0.88 * z / 6, top + bh + (h * 0.015 if z % 2 else 0)))
            d.polygon(pts, fill=hexc(c))
            # the cut-outs: a flower, little diamonds round it
            cx, cy = x0 + bw * 0.44, top + bh * 0.5
            for q in range(6):
                a = q * math.pi / 3
                px, py = cx + math.cos(a) * bh * 0.18, cy + math.sin(a) * bh * 0.18
                d.ellipse([px - bh * 0.07, py - bh * 0.07, px + bh * 0.07, py + bh * 0.07], fill=hexc("#c8e6ff"))
            for q in range(4):
                px = x0 + bw * (0.12 + 0.21 * q)
                d.polygon([(px, top + bh * 0.85), (px + bw * 0.04, top + bh * 0.78), (px + bw * 0.08, top + bh * 0.85), (px + bw * 0.04, top + bh * 0.92)], fill=hexc("#c8e6ff"))
    done(im, "m_papel", 35, png)


def nopal(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#f0932b"))
    w, h = W * SS, H * SS
    grad(d, w, 0, h * 0.7, hexc("#eb4d4b"), hexc("#f9ca24"), 10)
    sun(d, w * 0.72, h * 0.34, h * 0.16, 24, "#fff200", "#ff9f1a", 1.9)
    hills(d, w, h * 0.66, h * 0.07, 1.8, hexc("#b33939"), 51, h)
    d.rectangle([0, h * 0.74, w, h], fill=hexc("#cc8e35"))
    for k in range(40):
        x, y = rng.random() * w, h * (0.76 + 0.24 * rng.random())
        d.ellipse([x - SS * 5, y - SS * 3, x + SS * 5, y + SS * 3], fill=hexc("#a86b25"))

    def pad(x, y, s, ang, lvl):
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(x + ca * s * 1.3 * math.cos(t) * 0 + (-sa) * s * 0.75 * math.sin(t) + ca * s * 0.6 * (1 - math.cos(t)), y + sa * s * 0.6 * (1 - math.cos(t)) + ca * s * 0.75 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 28)]
        d.polygon(pts, fill=hexc(["#2d6a4f", "#40916c", "#52b788"][lvl % 3]))
        cx, cy = x + ca * s * 0.6, y + sa * s * 0.6
        for q in range(7):
            px, py = cx + (rng.random() - 0.5) * s * 0.9, cy + (rng.random() - 0.5) * s * 0.9
            d.ellipse([px - SS * 3, py - SS * 3, px + SS * 3, py + SS * 3], fill=hexc("#f1f2c4"))
        if lvl < 3:
            for q in range(2):
                a2 = ang + (q - 0.5) * 0.9 + (rng.random() - 0.5) * 0.3
                pad(x + ca * s * 1.15, y + sa * s * 1.15, s * 0.82, a2, lvl + 1)
        elif rng.random() < 0.7:
            fx, fy = x + ca * s * 1.2, y + sa * s * 1.2
            d.ellipse([fx - s * 0.16, fy - s * 0.2, fx + s * 0.16, fy + s * 0.2], fill=hexc("#c0392b" if rng.random() < 0.5 else "#f78fb3"))

    for x in (0.12, 0.42, 0.9):
        pad(w * x, h * 0.95, h * 0.16, -math.pi / 2, 0)
    # agaves: fans of long pointed leaves
    for x in (0.27, 0.62):
        cx, cy = w * x, h * 0.93
        for k in range(13):
            a = math.pi * (1.08 + 0.84 * k / 12)
            L = h * (0.28 + 0.08 * math.sin(k * 1.3))
            ca, sa = math.cos(a), math.sin(a)
            d.polygon([(cx - sa * h * 0.025, cy + ca * h * 0.025), (cx + ca * L, cy + sa * L), (cx + sa * h * 0.025, cy - ca * h * 0.025)], fill=hexc(["#6ab04c", "#7bed9f", "#4a8a3c"][k % 3]))
    done(im, "m_nopal", 36, png)


def greca(png):
    W, H = 2048, 1024
    im, d = canvas(W, H, hexc("#c0392b"))
    w, h = W * SS, H * SS
    bands = [("#c0392b", "#f1c40f"), ("#1abc9c", "#2c3e50"), ("#e67e22", "#ecf0f1"), ("#8e44ad", "#f39c12"), ("#2980b9", "#f1c40f")]
    bh = h / len(bands)
    for i, (c0, c1) in enumerate(bands):
        y0 = i * bh
        d.rectangle([0, y0, w, y0 + bh], fill=hexc(c0))
        u = bh * 0.2
        x = -((i * 37) % 5) * u
        # the step fret: a hook of squares turning in, again and again
        while x < w:
            y = y0 + bh * 0.2
            d.rectangle([x, y + 3 * u, x + 4 * u, y + 4 * u - SS], fill=hexc(c1))
            d.rectangle([x + 3 * u, y + u, x + 4 * u - SS, y + 4 * u], fill=hexc(c1))
            d.rectangle([x + u, y + u, x + 3 * u, y + 2 * u - SS], fill=hexc(c1))
            d.rectangle([x + u, y + u, x + 2 * u - SS, y + 2.6 * u], fill=hexc(c1))
            d.polygon([(x + 4 * u, y + 4 * u), (x + 5 * u, y + 3 * u), (x + 5 * u, y), (x + 6 * u, y), (x + 6 * u, y + 3.4 * u), (x + 5.4 * u, y + 4 * u)], fill=hexc(c1))
            x += 6 * u
        d.rectangle([0, y0, w, y0 + SS * 8], fill=hexc("#1e272e"))
    done(im, "m_greca", 37, png)


if __name__ == "__main__":
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    os.makedirs(hm.OUT, exist_ok=True)
    for f in (heart, maize, calavera, quetzal, papel, nopal, greca):
        f(png)
