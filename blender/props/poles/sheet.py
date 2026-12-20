"""Textures of the wooden utility poles. python sheet.py <folder>   writes pole_wood_{c,orm,n}.png and pole_bits_{c,orm,n}.png

pole_wood: once round the pole in u, two bands in v: LOW is the first 2.3 m above the ground with a century of staples, TILE repeats above it.
The wood is a scan (Poly Haven "Modular Electricity Poles", CC0); cracks, staples, scraps and dirt are drawn on top.
pole_bits: steel, porcelain, transformer paint, flyers, plates and plain swatches. All words are made up."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "street"))
import glyphs as G
from sheet_tools import lin, mix, noise, normals, polys

SRC = Path.home() / "scratch-ref/sf-drive/raw/ph/modular_electricity_poles_4k"
W, H = 1024, 4096
GIRTH, LOW, TILE = .90, 2.30, 1.90  # metres
KV = LOW / (LOW + TILE)  # where the bands meet

S = 2048
AREA = {"flyers": (0, 0, 1024, 1320), "can": (1032, 0, 640, 640), "galv": (1680, 0, 360, 360), "rust": (1680, 368, 272, 272), "endwood": (1032, 648, 256, 256), "grout": (1296, 648, 256, 256),
        "pvc": (1560, 648, 256, 256), "volts": (1032, 912, 96, 512), "tag": (1136, 912, 96, 512), "tag2": (1240, 912, 96, 512), "plate": (1344, 912, 256, 160), "band": (1344, 1080, 256, 96), "tube": (0, 1330, 1024, 64)}
CELL = 60
SW = {"brown": ("#3a1d14", .12, 0), "white": ("#c9c7bd", .16, 0), "sky": ("#8d989c", .16, 0), "polymer": ("#5d6468", .45, 0), "zinc": ("#8f9192", .48, .8), "rusty": ("#5b3a26", .85, .15), "black": ("#0c0c0d", .55, 0), "cable": ("#141414", .62, 0),
      "copper": ("#3b2f26", .6, .5), "alu": ("#a4a6a8", .42, .9), "grey": ("#7f8485", .45, 0), "dark": ("#070707", .95, 0), "yellow": ("#d9a516", .45, 0), "red": ("#7c1712", .5, 0), "glass": ("#3f6f66", .08, 0), "fiber": ("#8b8574", .6, 0)}
SWPOS = {k: (1344 + (i % 8) * CELL, 1190 + (i // 8) * CELL) for i, k in enumerate(SW)}


def uv(name, u, v):
    """0..1 inside an area (v up) -> sheet coordinates (v up)"""
    x, y, w, h = AREA[name]
    m = 1.5
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + CELL / 2) / S, 1 - (y + CELL / 2) / S], (n, 1))


# ------------------------------------------------------------------ wood

def stitch(im, grid, h, wrap):
    """patches of the scan laid side by side with soft joints; grid = rows of (column, row) in the scan"""
    a, b, m = 612, 1366, 44
    rows, cols = len(grid), len(grid[0])
    out, wt = np.zeros((h, W, im.shape[2])), np.zeros((h, W, 1))
    sh, sw = h / (rows if wrap else rows - .12), W / cols
    for i, r in enumerate(grid):
        for j, (c, q) in enumerate(r):
            p = im[q * b + m:(q + 1) * b - m, c * a + m:(c + 1) * a - m]
            ph, pw = int(sh * 1.14), int(sw * 1.22)
            y, x = np.meshgrid(np.linspace(0, p.shape[0] - 1, ph), np.linspace(0, p.shape[1] - 1, pw), indexing="ij")
            p = np.stack([map_coordinates(p[..., k], [y, x], order=1) for k in range(im.shape[2])], -1)
            ramp = lambda n, e: np.clip(np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1) / e, 0, 1)
            w = (ramp(ph, sh * .14)[:, None] * ramp(pw, sw * .22)[None])[..., None]
            yy = np.arange(ph) + int(i * sh - (sh * .07 if wrap else 0))
            xx = (np.arange(pw) + int(j * sw - sw * .11)) % W
            ok = np.ones(ph, bool) if wrap else (yy >= 0) & (yy < h)
            yy = yy % h
            np.add.at(out, (yy[ok][:, None], xx[None]), (p * w)[ok])
            np.add.at(wt, (yy[ok][:, None], xx[None]), w[ok])
    return out / np.maximum(wt, 1e-6)


def wood():
    rng = np.random.default_rng(11)
    im = np.concatenate([np.asarray(Image.open(SRC / f"modular_electricity_poles_{k}_4k.jpg").convert("RGB"), float) / 255 for k in ("diff", "nor_gl", "arm")], 2)
    hl = int(round(H * KV))
    low = stitch(im, [[(0, 0), (3, 0), (5, 0)], [(4, 1), (1, 0), (2, 1)], [(0, 2), (3, 1), (4, 2)]], hl, False)
    til = stitch(im, [[(1, 1), (5, 2), (4, 0)], [(0, 1), (1, 2), (3, 0)]], H - hl, True)
    # picture rows run from the top: the tile above, the low band below, softly joined
    k = np.clip((np.arange(240) + .5) / 240, 0, 1)[:, None, None]
    low[:240] = til[:240] * (1 - k) + low[:240] * k
    a = np.concatenate([til, low])
    C, N, AO, R = a[..., :3], a[..., 3:6] * 2 - 1, a[..., 6], a[..., 7]
    hgt = np.zeros((H, W))
    px = H / (LOW + TILE)
    z = (H - np.arange(H) - .5)[:, None] / px * np.ones(W)  # above the ground, in the low band
    islow = np.arange(H)[:, None] >= H - hl
    # colour: greyer and lighter than the scan, with sun-bleached and tarred places
    L = C.mean(2, keepdims=True)
    C = (L * .55 + C * .45) * 1.62
    row = np.arange(H) % (H - hl)  # both bands go on from each other, and the upper one from itself
    cl = noise(rng, H - hl, W, (150, 60), "wrap")[row]
    C *= 1 + .07 * cl[..., None]
    tar = np.clip(noise(rng, H - hl, W, (190, 26), "wrap")[row] - 1.05, 0, 1.4)
    C = mix(C, lin("#211915"), .55 * tar)
    R = np.clip(R * .5 + .48 - .2 * tar, .3, 1)
    # cracks as the wood dries: long, deep, never quite straight
    im1 = Image.new("L", (W * 3, H), 0)
    d = ImageDraw.Draw(im1)
    for band, n in (((0, H - hl), 13), ((H - hl, H), 17)):
        for _ in range(n):
            x, y, l = rng.uniform(0, W), rng.uniform(*band), rng.uniform(.15, 1.3) * px
            w0, m = rng.uniform(1.2, 6.5) * (1 if rng.random() < .8 else 1.7), 60
            t = np.linspace(0, 1, m)
            xs = x + np.cumsum(rng.normal(0, 1.0, m)) + rng.normal(0, 14) * t
            ys = y + l * t
            for a_, b_, e in zip(range(m - 1), range(1, m), np.sin(np.pi * (t[:-1] + t[1:]) / 2) ** .6):
                for o in (0, W, 2 * W):
                    for v in ((0,) if band[0] else (0, -(H - hl))):
                        if ys[b_] + v < band[1] or not band[0]:
                            y0, y1 = ys[a_] + v, ys[b_] + v
                            if y1 <= band[1]:
                                d.line([xs[a_] + o, y0, xs[b_] + o, y1], fill=int(150 + 105 * e), width=max(1, int(w0 * e + .5)))
    cr = gaussian_filter(np.asarray(im1, float)[:, W:2 * W] / 255, (1.2, .8))
    C *= (1 - .86 * np.clip(cr * 1.2, 0, 1))[..., None]
    hgt -= 5.0 * cr
    AO = AO * (1 - .7 * cr)
    met = np.zeros((H, W))
    # staples, nails and scraps of paper in the low band, thickest where people reach
    draw = Image.new("RGBA", (W * 2, H * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(draw)
    where = lambda: (rng.uniform(0, W), H - np.clip(rng.normal(1.52, .26), .75, 2.24) * px)
    for _ in range(70):
        x, y = where()
        r = rng.uniform(5, 26, 6) * np.array([1, .8, 1, .9, 1, .7])
        p = [(2 * x + 2 * r[i] * np.cos(t) * rng.uniform(.8, 1.6), 2 * y + 2 * r[i] * np.sin(t) * .7) for i, t in enumerate(np.linspace(0, 2 * np.pi, 7)[:-1])]
        c = [(214, 208, 190), (226, 224, 216), (196, 186, 150), (205, 170, 178), (170, 188, 176), (150, 140, 120)][int(rng.integers(6))]
        d.polygon(p, fill=(*c, int(rng.uniform(150, 255))))
    paper = np.asarray(draw.resize((W, H), Image.BOX), float) / 255
    C = mix(C, paper[..., :3] * .8, paper[..., 3] * .92)
    hgt += .5 * paper[..., 3]
    st = Image.new("RGBA", (W * 2, H * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(st)
    for _ in range(1500):
        x, y = where()
        a_ = rng.normal(0, .5) if rng.random() < .75 else rng.uniform(0, np.pi)
        l = 5.6
        c = (62, 40, 26) if rng.random() < .62 else (118, 112, 104) if rng.random() < .8 else (190, 190, 186)
        d.line([2 * (x - np.cos(a_) * l), 2 * (y - np.sin(a_) * l), 2 * (x + np.cos(a_) * l), 2 * (y + np.sin(a_) * l)], fill=(*c, 255), width=3)
    for _ in range(90):
        x, y = rng.uniform(0, W), H - rng.uniform(.5, 2.2) * px
        r = rng.uniform(2.2, 4.4)
        d.ellipse([2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r)], fill=(74, 46, 30, 255))
        for k in range(16):  # what rust leaves below a nail
            d.point([2 * x + rng.normal(0, 2), 2 * y + k * 5], fill=(70, 40, 24, 90))
    s = np.asarray(st.resize((W, H), Image.BOX), float) / 255
    C = mix(C, s[..., :3], s[..., 3])
    hgt += 1.6 * s[..., 3]
    met = np.maximum(met, s[..., 3] * .35)
    R = R * (1 - s[..., 3]) + .5 * s[..., 3]
    # the foot: soaked, dirty, hit by bumpers and dogs
    foot = np.clip(1 - z / (.42 + .10 * noise(rng, H, W, (60, 40), "wrap")), 0, 1) * islow
    C = mix(C, lin("#2b241d"), .72 * foot ** .8)
    dust = np.clip(1 - z / .09, 0, 1) * islow
    C = mix(C, lin("#8a8172"), .45 * dust)
    n = normals(hgt, 1.0)
    N[..., :2] += n[..., :2] / np.maximum(n[..., 2:], .2)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    return C, np.stack([AO, R, met], -1), N


# ------------------------------------------------------------------ everything else

def bits():
    rng = np.random.default_rng(12)
    C, R, M, O, H_ = np.zeros((S, S, 3)) + .3, np.full((S, S), .6), np.zeros((S, S)), np.ones((S, S)), np.zeros((S, S))

    def at(n):
        x, y, w, h = AREA[n]
        return (slice(y, y + h), slice(x, x + w)), w, h
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        sl = (slice(y, y + CELL), slice(x, x + CELL))
        C[sl], R[sl], M[sl] = lin(c), r, m
    # ---- galvanised steel gone dull, and rusted steel
    s, w, h = at("galv")
    cl, fi = noise(rng, h, w, 26, "wrap"), noise(rng, h, w, 1.4, "wrap")
    C[s] = mix(lin("#8c8f90") * (1 + .07 * cl[..., None] + .03 * fi[..., None]), lin("#6b6a66"), np.clip(noise(rng, h, w, (40, 2), "wrap") - .6, 0, 1) * .4)
    r_ = np.clip(noise(rng, h, w, 9, "wrap") - 1.9, 0, 1)
    C[s] = mix(C[s], lin("#6d452b"), r_)
    R[s], M[s], H_[s] = .5 + .05 * cl + .3 * r_, .7 * (1 - r_), .3 * fi + r_
    s, w, h = at("rust")
    cl, fi = noise(rng, h, w, 14, "wrap"), noise(rng, h, w, 2, "wrap")
    C[s] = mix(lin("#5e3a24") * (1 + .14 * fi[..., None]), lin("#2f1f17"), .4 + .4 * cl)
    R[s], M[s], H_[s] = .9, .1, 1.2 * fi
    # ---- transformer paint: u once round, v up
    s, w, h = at("can")
    cl = noise(rng, h, w, (50, 70), ("nearest", "wrap"))
    b = lin("#8b9192") * (1 + .05 * cl[..., None])
    run = np.clip(noise(rng, h, w, (90, 1.8), ("nearest", "wrap")) - .7, 0, 2)
    b = mix(b, lin("#5b5a54"), .28 * run)
    yy = np.arange(h)[:, None] / h * np.ones(w)
    ru = np.clip(noise(rng, h, w, (6, 9), ("nearest", "wrap")) - 2.3 + 1.7 * np.exp(-((1 - yy) / .05)) + 1.0 * np.exp(-(np.abs(yy - .13) / .02)), 0, 1)
    b = mix(b, lin("#8a5c3a"), np.clip(gaussian_filter(ru, (30, 2), mode=("nearest", "wrap")) * 1.3, 0, .6))
    b = mix(b, lin("#5b3420"), ru)
    im = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(im)
    for t, x, y, hh in (("50", .22, .50, .16), ("T 4417", .24, .66, .07), ("50", .72, .52, .16)):
        g, tw = G.text_shapes(t, hh * 2 * h, .16, .14)
        polys(d, g, x * 2 * w - tw / 2, y * 2 * h, 1, 255, 0)
    t = np.asarray(im.resize((w, h), Image.BOX), float) / 255 * np.clip(.9 + .2 * cl, 0, 1)
    C[s], R[s], M[s], H_[s] = mix(b, lin("#26292a"), t * .85), .46 + .06 * cl + .4 * ru, 0, ru * 1.2
    # ---- cut end of the pole, joint in the sidewalk, plastic pipe
    s, w, h = at("endwood")
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = xx - w * .46, yy - h * .53
    r_, a_ = np.hypot(dx, dy), np.arctan2(dy, dx)
    ring = np.sin(r_ * .95 + .5 * noise(rng, h, w, 40, "nearest"))
    ray = np.zeros((h, w))
    for k in range(9):  # drying checks run from the edge towards the heart
        a0, len_ = k * 2 * np.pi / 9 + rng.normal(0, .25), rng.uniform(.25, .95) if k else 1.15
        da = np.abs((a_ - a0 - .10 * np.sin(r_ / 23 + k) + np.pi) % (2 * np.pi) - np.pi) * r_
        ray = np.maximum(ray, np.clip((1.1 + 2.4 * np.clip(r_ / 128 - (1 - len_), 0, 1) - da), 0, 1) * (r_ / 128 > 1 - len_))
    C[s] = mix(lin("#6b5a46") * (1 + .10 * ring[..., None] + .08 * noise(rng, h, w, 9, "nearest")[..., None]), lin("#17110d"), np.clip(ray, 0, 1))
    R[s], H_[s] = .9, .4 * ring - 3 * np.clip(ray, 0, 1)
    s, w, h = at("grout")
    f1, f2, f3 = noise(rng, h, w, 1.2, "wrap"), noise(rng, h, w, 5, "wrap"), noise(rng, h, w, 24, "wrap")
    C[s] = mix(lin("#56524c") * (1 + .10 * f1[..., None] + .10 * f2[..., None]), lin("#837a6a"), np.clip(.35 + .4 * f3, 0, .8))
    R[s], H_[s] = .95, .45 * f1 + .9 * f2
    s, w, h = at("pvc")
    C[s] = mix(lin("#767b7c") * (1 + .03 * noise(rng, h, w, 20, "wrap")[..., None]), lin("#4b4943"), np.clip(noise(rng, h, w, (60, 2), "wrap") - .5, 0, 1) * .45)
    R[s] = .55
    s, w, h = at("tube")
    C[s], R[s] = lin("#101011") * (1 + .1 * noise(rng, h, w, (2, 30), "wrap")[..., None]), .62

    # ---- plates, their letters one below the other
    def column(n, text, bg, fg, frame=None):
        s, w, h = at(n)
        q = 4
        im = Image.new("RGB", (w * q, h * q), bg)
        d = ImageDraw.Draw(im)
        if frame:
            d.rectangle([q * 5, q * 5, w * q - q * 5, h * q - q * 5], outline=frame, width=q * 3)
        step_ = (h * q - 14 * q) / len(text)
        for i, ch in enumerate(text):
            if ch != " ":
                g, tw = G.text_shapes(ch, min(step_ * .80, w * q * .72), .17, .1)
                polys(d, g, w * q / 2 - tw / 2, 7 * q + (i + .9) * step_, 1, fg, bg)
        a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
        dirt = np.clip(noise(rng, h, w, (30, 8), "nearest") - .4, 0, 1)
        C[s] = mix(a, lin("#6a6052"), .35 * dirt)
        R[s] = .42 + .25 * dirt
    column("volts", "HIGH VOLTAGE", "#e0ac17", "#141210", "#141210")
    column("tag", "4183 07", "#dcdad0", "#1a1a1a")
    column("tag2", "110 526", "#cfa21d", "#161412")
    s, w, h = at("plate")
    im = Image.new("RGB", (w * 4, h * 4), "#b9bbba")
    d = ImageDraw.Draw(im)
    for i, (t, hh) in enumerate((("INSPECTED", 90), ("1998", 150), ("SF 27 C", 90))):
        g, tw = G.text_shapes(t, hh, .16, .14)
        polys(d, g, w * 2 - tw / 2, (150, 350, 520)[i], 1, "#3b3d3d", "#b9bbba")
    C[s], R[s], M[s] = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255, .45, .8
    s, w, h = at("band")
    xx = np.arange(w)[None] * np.ones((h, 1))
    C[s] = mix(np.ones((h, w, 3)) * lin("#c99a1c"), lin("#8a7a55"), np.clip(.3 + .3 * noise(rng, h, w, 9, "wrap"), 0, 1))
    R[s] = .4
    flyers(at, C, R, H_, rng)
    n = normals(H_, 1.0)
    return C, np.stack([O, np.clip(R, .04, 1), np.clip(M, 0, 1)], -1), n


def flyers(at, C, R, H_, rng):
    """sixteen sheets of paper, 4 x 4"""
    s, w, h = at("flyers")
    q = 3
    cw, ch = w * q // 4, h * q // 4
    im = Image.new("RGB", (w * q, h * q), "#ffffff")
    d, done = ImageDraw.Draw(im), im.copy()

    def txt(t, x, y, hh, fill, bg, width=.86, stroke=.19):
        g, tw = G.text_shapes(t, hh * ch, stroke, .15)
        from shapely import affinity
        f = min(1, width * cw / tw)
        polys(d, affinity.scale(g, f, 1, origin=(0, 0)), X + x * cw - tw * f / 2, Y + (y + hh) * ch, 1, fill, bg)

    def body(x0, x1, y0, y1, col="#4a4a4a", lh=.022):
        y = y0
        while y < y1:
            x = x0
            e = x1 - (rng.uniform(0, .35) if rng.random() < .3 else 0)
            while x < e:
                l = rng.uniform(.02, .07)
                d.rectangle([X + x * cw, Y + y * ch, X + min(x + l, x1) * cw, Y + (y + lh * .45) * ch], fill=col)
                x += l + .014
            y += lh * 1.5

    def cat(cx, cy, r, col, dog=False):
        e = lambda x, y, a, b, c: d.ellipse([X + (x - a) * cw, Y + (y - b) * ch, X + (x + a) * cw, Y + (y + b) * ch], fill=c)
        d.rectangle([X + (cx - r * 1.5) * cw, Y + (cy - r * 1.1) * ch, X + (cx + r * 1.5) * cw, Y + (cy + r * 1.1) * ch], fill="#b9b2a4")
        e(cx, cy + r * .75, r * .85, r * .5, col)
        e(cx, cy, r * .62, r * .50, col)
        for sg in (-1, 1):
            if dog:
                e(cx + sg * r * .62, cy + r * .06, r * .17, r * .36, "#2c2018")
            else:
                d.polygon([(X + (cx + sg * r * .55) * cw, Y + (cy - r * .22) * ch), (X + (cx + sg * r * .50) * cw, Y + (cy - r * .82) * ch), (X + (cx + sg * r * .12) * cw, Y + (cy - r * .42) * ch)], fill=col)
            e(cx + sg * r * .24, cy - r * .06, r * .085, r * .065, "#e8d27a" if not dog else "#111111")
            e(cx + sg * r * .24, cy - r * .06, r * .035, r * .055, "#0c0c0c")
        e(cx, cy + r * .16, r * .09, r * .05, "#c98d86" if not dog else "#0c0c0c")

    def tabs(col):
        for i in range(9):
            x = X + (i + .08) / 9 * cw
            if rng.random() < .35:
                d.rectangle([x, Y + .87 * ch, x + cw / 9, Y + ch], fill="#3c342c")
            else:
                d.line([x, Y + .87 * ch, x, Y + ch], fill="#8a8a86", width=3)
                d.rectangle([x + .03 * cw, Y + .885 * ch, x + .05 * cw, Y + .985 * ch], fill=col)

    def disc(x, y, r, c):
        d.ellipse([X + x * cw - r * cw, Y + y * ch - r * cw, X + x * cw + r * cw, Y + y * ch + r * cw], fill=c)
    for i in range(16):
        X, Y = (i % 4) * cw, (i // 4) * ch
        bg = ["#f1efe8", "#f3e36a", "#18161c", "#efe9da", "#f4b9c6", "#e9ecef", "#d8492b", "#f1efe8", "#bfe0c4", "#22364f", "#f1efe8", "#f2c14b", "#ece8df", "#101010", "#cfe2ee", "#f1efe8"][i]
        d.rectangle([X, Y, X + cw, Y + ch], fill=bg)
        if i == 0:
            txt("LOST CAT", .5, .06, .11, "#c0201c", bg); cat(.5, .44, .22, "#4a4038"); txt("ANSWERS TO", .5, .72, .045, "#222222", bg, .6); txt("BISCUIT", .5, .79, .08, "#222222", bg, .7); body(.15, .85, .90, .96)
        elif i == 1:
            txt("YARD SALE", .5, .10, .13, "#17150f", bg); txt("SATURDAY", .5, .32, .09, "#17150f", bg, .7); txt("9 TO 3", .5, .46, .14, "#b3201a", bg, .7); body(.12, .88, .70, .9, "#403a20")
        elif i == 2:
            for k in range(7):
                disc(.5, .38, .40 - k * .055, ["#e2502d", "#18161c", "#f0b43c", "#18161c", "#3fa39a", "#18161c", "#f3ead6"][k])
            txt("THE FOG HORNS", .5, .72, .07, "#f3ead6", bg); txt("FRIDAY 9 PM", .5, .82, .05, "#f0b43c", bg, .6); body(.2, .8, .91, .96, "#a9a39a")
        elif i == 3:
            txt("GUITAR", .5, .07, .11, "#27466b", bg, .8); txt("LESSONS", .5, .21, .09, "#27466b", bg, .8); disc(.5, .60, .17, "#a5622d"); disc(.5, .47, .12, "#a5622d"); disc(.5, .57, .055, "#2a170c")
            d.rectangle([X + .485 * cw, Y + .33 * ch, X + .515 * cw, Y + .52 * ch], fill="#3a2414"); tabs("#5a5a58")
        elif i == 4:
            txt("ROOM", .5, .08, .15, "#3b1f36", bg, .8); txt("FOR RENT", .5, .27, .09, "#3b1f36", bg, .8); body(.12, .88, .44, .8, "#5a3a4c"); tabs("#6a4a5c")
        elif i == 5:
            txt("COMMUNITY", .5, .08, .075, "#1d3f73", bg, .84); txt("MEETING", .5, .18, .075, "#1d3f73", bg, .84); body(.1, .9, .32, .62); txt("TUESDAY 7 PM", .5, .68, .055, "#1d3f73", bg, .7); body(.1, .9, .80, .93)
        elif i == 6:
            for k in range(9):
                d.line([X + .5 * cw, Y + .5 * ch, X + (.5 + .8 * np.cos(k * .7)) * cw, Y + (.5 + .8 * np.sin(k * .7)) * ch], fill="#f2d9a0", width=int(.035 * cw))
            disc(.5, .5, .26, "#1b1512"); txt("LOUD", .5, .40, .09, "#f2d9a0", "#1b1512", .4); txt("SOUTH OF MARKET", .5, .90, .045, "#1b1512", bg, .8)
        elif i == 7:
            txt("LOST DOG", .5, .06, .11, "#111111", bg); cat(.5, .44, .22, "#8a5c34", True); txt("REWARD", .5, .74, .10, "#c0201c", bg, .7); body(.15, .85, .88, .95)
        elif i == 8:
            txt("PLANT SWAP", .5, .08, .09, "#1d4a2a", bg)
            for k in range(7):
                a_ = -np.pi / 2 + (k - 3) * .42
                d.line([X + .5 * cw, Y + .72 * ch, X + (.5 + .30 * np.cos(a_)) * cw, Y + (.72 + .30 * np.sin(a_)) * ch], fill="#2f6b3c", width=int(.045 * cw))
            d.polygon([(X + .36 * cw, Y + .70 * ch), (X + .64 * cw, Y + .70 * ch), (X + .59 * cw, Y + .84 * ch), (X + .41 * cw, Y + .84 * ch)], fill="#b5623a"); txt("SUNDAY", .5, .89, .05, "#1d4a2a", bg, .5)
        elif i == 9:
            for k in range(12):
                disc(rng.uniform(.1, .9), rng.uniform(.08, .6), rng.uniform(.01, .03), "#e9dfae")
            disc(.68, .22, .10, "#efe6bb"); d.polygon([(X, Y + .72 * ch), (X + .3 * cw, Y + .5 * ch), (X + .55 * cw, Y + .66 * ch), (X + .8 * cw, Y + .46 * ch), (X + cw, Y + .62 * ch), (X + cw, Y + ch), (X, Y + ch)], fill="#101b2a")
            txt("NIGHT WALK", .5, .77, .08, "#efe6bb", "#101b2a", .8); txt("TWIN PEAKS", .5, .88, .045, "#9fb0c0", "#101b2a", .6)
        elif i == 10:
            txt("MOVING", .5, .10, .14, "#111111", bg); txt("TWO PEOPLE", .5, .30, .07, "#111111", bg, .7); txt("ONE TRUCK", .5, .40, .07, "#111111", bg, .7); body(.12, .88, .54, .8); tabs("#6a6a68")
        elif i == 11:
            txt("SOUP NIGHT", .5, .12, .10, "#4a2110", bg); d.pieslice([X + .22 * cw, Y + .30 * ch, X + .78 * cw, Y + .74 * ch], 0, 180, fill="#7c2a16"); txt("ALL WELCOME", .5, .80, .06, "#4a2110", bg, .7)
        elif i == 12:
            txt("FOUND KEYS", .5, .10, .09, "#2a2a2a", bg); body(.15, .85, .3, .5); disc(.36, .68, .08, "#b08a2a"); disc(.36, .68, .04, bg); d.rectangle([X + .42 * cw, Y + .665 * ch, X + .72 * cw, Y + .695 * ch], fill="#b08a2a")
        elif i == 13:
            for k in range(14):
                d.rectangle([X + k * cw / 14, Y + (.15 + .12 * np.sin(k * .9)) * ch, X + (k + .55) * cw / 14, Y + (.62 + .10 * np.cos(k * 1.3)) * ch], fill="#e9e6df")
            txt("TAPE LOOPS", .5, .76, .08, "#e9e6df", bg); txt("ALL NIGHT", .5, .87, .045, "#d8492b", bg, .5)
        elif i == 14:
            txt("STREET", .5, .10, .11, "#a3201c", bg, .8); txt("CLEANING", .5, .24, .09, "#a3201c", bg, .84); txt("NO PARKING", .5, .40, .08, "#1a1a1a", bg, .84); body(.1, .9, .56, .9)
        # 15 stays blank: rain washed it
        done.paste(im.crop((X, Y, X + cw, Y + ch)), (X, Y))  # nothing spills over its neighbours
    a = np.asarray(done.resize((w, h), Image.LANCZOS), float) / 255
    yy, xx = np.mgrid[0:h, 0:w]
    fy, fx = yy / (h / 4), xx / (w / 4)
    k = (np.floor(fy) * 4 + np.floor(fx)).astype(int)
    age = np.array([.25, .5, .3, .6, .55, .2, .45, .75, .4, .35, .3, .6, .5, .4, .15, .95])[k]
    cl, fi, fold = noise(rng, h, w, 30, "wrap"), noise(rng, h, w, 2, "wrap"), noise(rng, h, w, (7, 26), "wrap")
    a = mix(a, lin("#d8d1bf"), np.clip(age * (.45 + .25 * cl), 0, .8))     # sun and rain
    a = mix(a, lin("#8c7f68"), np.clip(noise(rng, h, w, (40, 7), "wrap") - .7, 0, 1) * .35 * age)
    e = np.minimum(np.minimum(fy % 1, 1 - fy % 1) * 1.29, np.minimum(fx % 1, 1 - fx % 1))
    a = mix(a, lin("#9b917e"), np.clip(1 - e / .05, 0, 1) * .35)
    for i in range(16):  # staples in the corners
        for cx, cy in ((.08, .05), (.92, .05), (.08, .95), (.92, .95), (.5, .03)):
            y, x = int((i // 4 + cy) * h / 4), int((i % 4 + cx) * w / 4)
            a[y:y + 2, x - 6:x + 6] = lin("#8d8b86")
            H_[s][y:y + 2, x - 6:x + 6] += 2
    C[s], R[s] = a * .88, .78
    H_[s] += 1.1 * fold + .1 * fi


def save(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for nm, fn in (("pole_wood", wood), ("pole_bits", bits)):
        c, orm, n = fn()
        for k, a in (("c", c), ("orm", orm), ("n", n * .5 + .5)):
            Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(folder / f"{nm}_{k}.png")
        print(nm, "mean colour", (np.asarray(c).mean((0, 1)) * 255).round())


if __name__ == "__main__":
    save(sys.argv[1])
