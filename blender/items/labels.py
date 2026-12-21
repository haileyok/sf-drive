"""Everything printed on items, drawn from scratch and packed on 4096 px sheets. All names, products and numbers are invented.

  venv/bin/python -I blender/items/labels.py [--fresh]     -> labels.webp (labels_1.webp ...), labels.json in the staging folder
What is there keeps its place, new labels fill the gaps (--fresh packs all anew); build.py rebuilds the kinds whose labels have moved.
labels.json: { "labels": { name: { "uv": [u0, v0, u1, v1] (v up), "sheet": n, "m": [width, height] in metres, "alpha": bool } } }
Artwork is drawn at twice its size on a canvas in millimetres and scaled down; `alpha` ones are ink, torn paper or leaves.
"""
import json
import os
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[2]
RAW = Path.home() / "scratch-ref/sf-drive/raw"
OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
F1, F2 = RAW / "items/fonts", RAW / "facades/fonts"
SIZE, PAD, SS = 4096, 4, 2
LAB = {}


def label(name, w, h, ppm, n=1, alpha=False):
    """w, h in mm, ppm = pixels per mm; n > 1 makes name_0 ... name_<n-1> and passes the number"""
    def reg(fn):
        for i in range(n):
            k = f"{name}_{i}" if n > 1 else name
            assert k not in LAB, f"label {k} is there already"
            LAB[k] = (fn, w, h, ppm, i, alpha)
        return fn
    return reg


VAR = {"Inter": 700, "Oswald": 600, "RobotoCondensed": 700, "Caveat": 700, "PlayfairDisplay": 800, "Fredoka": 600, "Syne": 800}


def font(name, px, wght=None):
    f = next(d / f"{name}{e}.ttf" for d in (F1, F2) for e in ("", "-Regular") if (d / f"{name}{e}.ttf").exists())
    ft = ImageFont.truetype(str(f), max(6, int(px)))
    if name in VAR:
        ax = ft.get_variation_axes()
        ft.set_variation_by_axes([wght or VAR[name] if b"eight" in (a["name"] if isinstance(a["name"], bytes) else a["name"].encode()) else a["default"] for a in ax])
    return ft


class C:
    """canvas in millimetres, origin at the top left"""

    def __init__(s, w, h, ppm, bg, seed):
        s.k = ppm * SS
        s.w, s.h = w, h
        s.im = Image.new("RGBA", (round(w * s.k), round(h * s.k)), bg)
        s.d = ImageDraw.Draw(s.im)
        s.r = np.random.default_rng(seed)

    def p(s, *v):
        return [x * s.k for x in v]

    def glaze(s, fill, draw):
        """a see-through colour goes over what is there instead of replacing it"""
        if isinstance(fill, str) and len(fill) == 9:
            fill = tuple(int(fill[i:i + 2], 16) for i in (1, 3, 5, 7))
        if not (isinstance(fill, tuple) and len(fill) == 4 and 0 < fill[3] < 255):
            return False
        lay = Image.new("RGBA", s.im.size, (0, 0, 0, 0))
        draw(ImageDraw.Draw(lay), fill)
        s.im.alpha_composite(lay)
        s.d = ImageDraw.Draw(s.im)
        return True

    def rect(s, x, y, w, h, fill=None, line=None, lw=.5, r=0):
        if s.glaze(fill, lambda d, f: d.rectangle(s.p(x, y, x + w, y + h), f)):
            return
        s.d.rounded_rectangle(s.p(x, y, x + w, y + h), r * s.k, fill, line, max(1, round(lw * s.k)))

    def line(s, pts, fill="#111", w=.5):
        s.d.line([tuple(s.p(*q)) for q in pts], fill, max(1, round(w * s.k)), joint="curve")

    def poly(s, pts, fill):
        s.d.polygon([tuple(s.p(*q)) for q in pts], fill)

    def oval(s, x, y, rx, ry, fill=None, line=None, lw=.5):
        if s.glaze(fill, lambda d, f: d.ellipse(s.p(x - rx, y - ry, x + rx, y + ry), f)):
            return
        s.d.ellipse(s.p(x - rx, y - ry, x + rx, y + ry), fill, line, max(1, round(lw * s.k)))

    def text(s, x, y, t, f="Inter", size=5, fill="#111", a="la", fit=None, wght=None, track=0):
        """size = height of the letters' box in mm; fit = widest it may get"""
        ft = font(f, size * s.k, wght)
        w = s.d.textlength(t, ft)
        if fit and w > fit * s.k:
            ft = font(f, size * s.k * fit * s.k / w, wght)
        s.d.text(s.p(x, y), t, fill, ft, a)

    def hand(s, x, y, t, f, size, fill, rot=0, a="mm", fit=None, passes=1, wob=.25):
        """marker writing: several passes, slightly turned"""
        lay = Image.new("RGBA", s.im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        ft = font(f, size * s.k)
        w = d.textlength(t, ft)
        if fit and w > fit * s.k:
            ft = font(f, size * s.k * fit * s.k / w)
        for _ in range(passes):
            j = s.r.normal(0, wob * s.k, 2)
            d.text((x * s.k + j[0], y * s.k + j[1]), t, fill, ft, a)
        lay = lay.rotate(rot, Image.BICUBIC, center=(x * s.k, y * s.k))
        s.im.alpha_composite(lay)
        s.d = ImageDraw.Draw(s.im)

    def bars(s, x, y, w, h, fill="#111", n=95):
        q = s.r.integers(1, 4, n)
        e = np.cumsum(q) / q.sum() * w
        a = 0
        for i, b in enumerate(e):
            if i % 2 == 0:
                s.d.rectangle(s.p(x + a, y, x + b, y + h), fill)
            a = b

    def qr(s, x, y, w, n=25, fill="#111"):
        g = s.r.random((n, n)) < .48
        for cx, cy in ((0, 0), (n - 7, 0), (0, n - 7)):
            yy, xx = np.mgrid[0:7, 0:7]
            m = np.maximum(abs(xx - 3), abs(yy - 3))
            g[cy:cy + 7, cx:cx + 7] = (m == 3) | (m <= 1)
        q = w / n
        for j, i in zip(*np.nonzero(g)):
            s.d.rectangle(s.p(x + i * q, y + j * q, x + (i + 1) * q, y + (j + 1) * q), fill)

    def paras(s, x, y, w, lines, h=1.5, gap=2.4, fill="#333", indent=0):
        """greeked small print"""
        for i in range(lines):
            e = w * (1 if (i + 1) % 6 else s.r.uniform(.3, .8))
            q = x + (indent if i % 6 == 0 else 0)
            while q < x + e - 1:
                b = min(s.r.uniform(1.2, 5.5) * h, x + e - q)
                s.d.rectangle(s.p(q, y + i * gap, q + b, y + i * gap + h * .62), fill)
                q += b + h * .55


def noise(shape, seed, cells):
    """smooth noise 0..1"""
    r = np.random.default_rng(seed)
    a, amp = np.zeros(shape, np.float32), 1.0
    for k in range(4):
        n = max(2, int(cells * 2 ** k))
        g = r.random((n, max(2, int(n * shape[1] / shape[0])))).astype(np.float32)
        a += amp * np.asarray(Image.fromarray(g).resize((shape[1], shape[0]), Image.BICUBIC))
        amp *= .5
    return (a - a.min()) / (a.max() - a.min())


def aged(c, dirt=.12, scuff=.12, folds=0, yellow=.0):
    """sun, thumbs and folds on paper"""
    a = np.asarray(c.im, np.float32) / 255
    h, w = a.shape[:2]
    sd = int(c.r.integers(1e6))
    n = noise((h, w), sd, 3)[..., None]
    f = noise((h, w), sd + 1, 60)[..., None]
    rgb = a[..., :3]
    rgb = rgb * (1 - dirt * np.clip(n * 1.6 - .5, 0, 1) * np.array([.7, .85, 1.1])) * (1 - .05 * f)
    rgb = rgb * (1 - scuff * (f > .66) * np.clip(n * 1.8 - .6, 0, 1)) + scuff * (f > .66) * np.clip(n * 1.8 - .6, 0, 1) * .85
    rgb = rgb * (1 - yellow * np.array([.02, .1, .35]))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(folds):
        t = c.r.normal(0, .12) + (math.pi / 2 if c.r.random() < .5 else 0)
        d = (xx - w * c.r.uniform(.25, .75)) * math.cos(t) + (yy - h * c.r.uniform(.25, .75)) * math.sin(t)
        l = np.exp(-(d / (c.k * .35)) ** 2) * (.4 + f[..., 0])
        rgb = rgb * (1 - .25 * np.roll(l, 2, 1)[..., None]) + .22 * l[..., None]
    c.im = Image.fromarray((np.clip(np.dstack([rgb, a[..., 3:]]), 0, 1) * 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)


def eaten(c, amount=.35, cells=70, soft=.18):
    """ink that did not take everywhere: thins the alpha"""
    a = np.asarray(c.im).copy()
    h, w = a.shape[:2]
    n = .55 * noise((h, w), int(c.r.integers(1e6)), cells) + .45 * noise((h, w), int(c.r.integers(1e6)), 4)
    k = np.clip((n - amount) / soft + .5, 0, 1)
    a[..., 3] = (a[..., 3] * k).astype(np.uint8)
    c.im = Image.fromarray(a, "RGBA")
    c.d = ImageDraw.Draw(c.im)


def torn(c, mm=2.0, sides="tblr"):
    """ragged edges"""
    a = np.asarray(c.im).copy()
    h, w = a.shape[:2]
    e = noise((h, w), int(c.r.integers(1e6)), 14) * mm * c.k
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.ones((h, w), bool)
    for k, d in (("l", xx), ("r", w - 1 - xx), ("t", yy), ("b", h - 1 - yy)):
        if k in sides:
            m &= d >= e
    a[..., 3] = np.where(m, a[..., 3], 0)
    c.im = Image.fromarray(a, "RGBA")
    c.d = ImageDraw.Draw(c.im)


NAMES = "R. Okafor|Dana Whitlock|M. Ferreira-Lund|Priya N.|J. Castellanos|Theo Vandermeer|Ingrid Solheim|A. Baptiste".split("|")
STREETS = "1138 Larkspur Ter Apt 4|77 Old Cannery Way|2209 Fennel St #3|640 Quince Ct|918 Halyard Ln Unit B|31 Plover Alley".split("|")
SHIP = [("PARCELWISE", "#111", "Inter"), ("NORTHSTAR FREIGHT", "#12306b", "Oswald"), ("skipjack", "#0a6b52", "Fredoka"), ("QUILL & POST", "#111", "ArchivoBlack"),
        ("TIDEWAY EXPRESS", "#8a1f1f", "BarlowCondensed-Bold"), ("ferrymint", "#3b2a78", "Syne")]


@label("ship", 102, 152, 3.2, 6)
def ship(c, i):
    n, col, f = SHIP[i]
    c.rect(0, 0, c.w, c.h, "#f4f3ef")
    c.rect(2.5, 2.5, 97, 147, None, "#111", .5)
    c.rect(2.5, 2.5, 97, 17, col if i % 2 else None, "#111", .5)
    c.text(6, 11, n, f, 8, "#fff" if i % 2 else col, "lm", 62)
    c.text(96, 11, "GP3 A7 2X".split()[i % 3], "ArchivoBlack", 10, "#fff" if i % 2 else "#111", "rm")
    c.text(5, 22, "FROM", "Inter", 2.4)
    for j, t in enumerate((SHIP[(i + 2) % 6][0].title() + " Returns", "Dock 14, 5500 Mariposa Yard Rd", "Reno NV 89000")):
        c.text(14, 22 + j * 3.6, t, "RobotoCondensed", 3.4, wght=400)
    c.line([(2.5, 35), (99.5, 35)])
    c.text(5, 38, "SHIP TO", "Inter", 2.4)
    for j, t in enumerate((NAMES[i], STREETS[i], "SAN FRANCISCO CA 94100")):
        c.text(19, 37.5 + j * 6, t, "RobotoCondensed", 6 if j else 5.4, fit=78)
    c.line([(2.5, 58), (99.5, 58)])
    c.qr(5, 61, 21)
    c.text(31, 60, "CA 941 9-0%d" % i, "RobotoCondensed", 11)
    c.bars(31, 73, 60, 9)
    c.line([(2.5, 85), (99.5, 85)], w=1.4)
    c.text(5, 87, ("PRIORITY GROUND", "2 DAY", "STANDARD", "NEXT DAY AIR", "GROUND HOME", "ECONOMY")[i], "ArchivoBlack", 7)
    c.text(5, 96, "TRACKING #: 7Q %04d %04d %04d 0%d" % (*c.r.integers(1000, 9999, 3), i), "RobotoCondensed", 3.4)
    c.bars(9, 102, 84, 26)
    c.line([(2.5, 131), (99.5, 131)], w=1.4)
    c.text(5, 133, "REF 1: %06d   WT: %.1f LBS   BOX %d OF 2" % (c.r.integers(1e5, 1e6), c.r.uniform(1, 30), 1 + i % 2), "RobotoCondensed", 3)
    c.paras(5, 139, 60, 3, 1.3, 2.3)
    c.qr(84, 133, 13, 17)
    aged(c, .1, .22, 0)


@label("slip", 100, 62, 3, 3)
def slip(c, i):
    c.rect(0, 0, c.w, c.h, ("#f3f1ea", "#f2d64c", "#f4f3ef")[i])
    c.text(4, 4, ("PACKING SLIP ENCLOSED", "HEAVY  50 LBS +", "RETURN SERVICE")[i], "ArchivoBlack", 6.4 if i != 1 else 10, fit=92)
    c.line([(4, 15 if i != 1 else 19), (96, 15 if i != 1 else 19)], w=1)
    if i == 1:
        c.text(50, 40, "TEAM LIFT", "ArchivoBlack", 15, a="mm")
    else:
        c.paras(4, 19, 60, 7, 1.8, 3.2)
        c.bars(4, 45, 66, 12)
        c.qr(74, 20, 22, 21)
    aged(c, .12, .25)


@label("fragile", 125, 76, 2.6)
def fragile(c, i):
    c.rect(0, 0, c.w, c.h, "#c41e1a")
    c.rect(2, 2, c.w - 4, c.h - 4, None, "#f6efe4", .9)
    c.text(62, 26, "FRAGILE", "ArchivoBlack", 23, "#f6efe4", "mm", 114)
    c.text(62, 50, "HANDLE WITH CARE", "BarlowCondensed-Bold", 12, "#f6efe4", "mm")
    c.text(62, 65, "GLASS  ·  THIS WAY UP", "BarlowCondensed-Medium", 7, "#f6efe4", "mm")
    aged(c, .1, .3)


INK = (28, 24, 21, 255)


@label("ink_up", 110, 80, 2.4, alpha=True)
def ink_up(c, i):
    for x in (18, 56):
        c.poly([(x, 28), (x + 13, 8), (x + 26, 28), (x + 18, 28), (x + 18, 52), (x + 8, 52), (x + 8, 28)], INK)
    c.rect(14, 57, 72, 3, INK)
    c.text(50, 70, "THIS SIDE UP", "ArchivoBlack", 9, INK, "mm")
    c.line([(92, 14), (104, 14), (101, 30), (99, 32), (99, 46), (104, 49), (92, 49), (97, 46), (97, 32), (95, 30), (92, 14)], INK, 1.6)
    eaten(c, .22)


@label("ink_box", 330, 200, 1.6, 4, alpha=True)
def ink_box(c, i):
    k = (INK, (24, 58, 120, 255), (150, 28, 22, 255), (22, 92, 60, 255))[i]
    if i == 0:
        c.text(165, 52, "Barrow & Bay", "Shrikhand", 52, k, "mm", 310)
        c.text(165, 98, "MOVING · STORAGE · PIANOS", "BarlowCondensed-Bold", 21, k, "mm", 300)
        c.text(165, 122, "(415) 555-0142   barrowandbay.example", "BarlowCondensed-Medium", 13, k, "mm")
        for j, t in enumerate(("KITCHEN", "BEDROOM", "OFFICE", "BOOKS", "BATH", "OTHER")):
            x, y = 16 + j % 3 * 104, 142 + j // 3 * 26
            c.rect(x, y, 14, 14, None, k, 1.6)
            c.text(x + 20, y + 7, t, "BarlowCondensed-Bold", 14, k, "lm")
        c.line([(18, 148), (23, 155), (36, 136)], INK, 2.6)
    elif i == 1:
        c.poly([(165, 8), (228, 48), (228, 118), (102, 118), (102, 48)], k)
        c.rect(148, 72, 34, 46, (0, 0, 0, 0))
        c.d.rectangle(c.p(148, 72, 182, 118), (0, 0, 0, 0))
        c.text(165, 142, "SMALL BOX  1.5 CU FT", "Oswald", 26, k, "mm")
        c.text(165, 172, "MAX 65 LBS · DOUBLE TAPE BOTTOM · 32 ECT", "BarlowCondensed-Medium", 13, k, "mm")
    elif i == 2:
        c.text(165, 70, "TILTED MOON", "ArchivoBlack", 48, k, "mm", 310)
        c.text(165, 112, "VINEYARDS  ·  12 x 750 ML", "BarlowCondensed-Bold", 24, k, "mm")
        c.d.pieslice(c.p(130, 130, 200, 196), 180, 360, k)
        c.text(60, 168, "THIS END UP", "BarlowCondensed-Bold", 13, k, "mm")
        c.text(270, 168, "KEEP COOL", "BarlowCondensed-Bold", 13, k, "mm")
    else:
        c.text(165, 60, "leafloop", "Fredoka", 66, k, "mm", 300)
        c.text(165, 106, "please flatten me", "Fredoka", 24, k, "mm")
        for a in (0, 120, 240):
            t = np.radians(np.linspace(a + 15, a + 100, 14))
            c.line([(165 + 28 * math.cos(q), 160 + 28 * math.sin(q)) for q in t], k, 8)
    eaten(c, .2)


@label("ink_cert", 90, 90, 2, alpha=True)
def ink_cert(c, i):
    c.oval(45, 45, 42, 42, None, INK, 1.4)
    c.oval(45, 45, 33, 33, None, INK, .8)
    c.text(45, 34, "32 ECT", "ArchivoBlack", 12, INK, "mm")
    c.text(45, 48, "EDGE CRUSH TEST", "BarlowCondensed-Bold", 7, INK, "mm")
    c.text(45, 58, "65 LBS PER SQ FT", "BarlowCondensed-Medium", 6, INK, "mm")
    eaten(c, .3)


MARK = [("KITCHEN", "PermanentMarker"), ("books (heavy!)", "PermanentMarker"), ("FREE", "PermanentMarker"), ("misc cables + ???", "GochiHand"), ("Mom's china", "CaveatBrush"),
        ("BEDRM 2", "PermanentMarker"), ("free  please take!!", "RockSalt"), ("DONATE", "PermanentMarker"), ("xmas lights", "Kalam-Bold"), ("robot parts :)", "GochiHand"),
        ("BED BUGS", "SedgwickAveDisplay"), ("CURB  /  TAKE ME", "PermanentMarker")]


@label("mark", 270, 100, 2, 12, alpha=True)
def mark(c, i):
    t, f = MARK[i]
    k = [(20, 20, 24, 255), (20, 20, 24, 255), (24, 34, 110, 255), (150, 20, 24, 255)][int(c.r.integers(4)) if i not in (2, 10, 11) else 0]
    c.hand(135, 48, t, f, 62 if len(t) < 9 else 40, k, c.r.uniform(-4, 4), fit=250, passes=3 if i in (2, 7) else 2, wob=.5)
    if i in (0, 2, 5):
        y = 84 + c.r.uniform(-2, 2)
        c.line([(40, y), (140, y - 2.5), (232, y + 1.5)], k, 3.2)
    eaten(c, .12, 90, .1)


def scan(name, box, w, h, ppm, turn=0, dark=1.0):
    d = RAW / "items/acg" / name
    q = next(d.glob("*_Color.png"))
    a = Image.open(q).convert("RGB")
    m = Image.open(next(d.glob("*_Opacity.png"))).convert("L")
    a.putalpha(m)
    W, H = a.size
    a = a.crop([round(v) for v in (box[0] * W, box[1] * H, box[2] * W, box[3] * H)])
    if turn:
        a = a.rotate(turn, Image.BICUBIC, expand=True)
    bb = a.getchannel("A").getbbox()
    a = a.crop(bb).resize((round(w * ppm * SS), round(h * ppm * SS)), Image.LANCZOS)
    if dark != 1:
        x = np.asarray(a, np.float32)
        x[..., :3] *= dark
        a = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8), "RGBA")
    return a


@label("tape_print", 480, 50, 1.8)
def tape_print(c, i):
    c.rect(0, 0, c.w, c.h, "#b98d5a")
    for x in range(0, 480, 160):
        c.text(x + 80, 25, "PARCELWISE", "ArchivoBlack", 17, "#5a2f86", "mm")
        c.poly([(x + 148, 14), (x + 166, 25), (x + 148, 36)], "#5a2f86")
    aged(c, .1, .2, 5)


@label("tape_clear", 480, 50, 1.6)
def tape_clear(c, i):
    c.rect(0, 0, c.w, c.h, "#b28654")
    a = np.asarray(c.im, np.float32).copy()
    n = noise(a.shape[:2], 77, 6)
    s = noise((a.shape[0], a.shape[1]), 78, 3)
    a[..., :3] *= (.86 + .22 * n + .1 * (np.abs(np.sin(s * 40)) > .985))[..., None]
    c.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    aged(c, .06, .25, 3)


@label("mailer", 230, 320, 1.4, 2)
def mailer(c, i):
    if i == 0:  # printed poly bag
        c.rect(0, 0, c.w, c.h, "#d9d6cf")
        for y in range(-40, 360, 44):
            for x in range(-20, 260, 60):
                c.oval(x + (y // 44 % 2) * 30, y, 13, 13, None, "#7d6bb0", 3)
        c.rect(30, 206, 170, 84, "#d9d6cf")
        c.text(115, 234, "threadnest", "Syne", 30, "#4a3a86", "mm", 160)
        c.text(115, 264, "wear it twice", "Inter", 12, "#4a3a86", "mm")
    else:  # kraft bubble mailer
        c.rect(0, 0, c.w, c.h, "#c39a68")
        c.text(18, 290, "QUILL & POST  no. 5 padded  10.5 x 16", "Inter", 7, "#5b4327")
        c.line([(0, 28), (230, 28)], "#a37c4c", 1.2)
        for x in range(4, 230, 9):
            c.oval(x, 12, 2, 2, "#ad8556")
    aged(c, .12, .2, 2)


PAINT = [("HARBOR COAT", "INTERIOR EGGSHELL", "#1c4f82", "#7fa7b9"), ("Goldengate Primer".upper(), "ALL SURFACE · STAIN BLOCKING", "#d06a1d", "#f4f2ea"),
         ("SEALION", "EXTERIOR ACRYLIC SATIN", "#23252a", "#7a8f6a"), ("OLD MINT", "PORCH & FLOOR ENAMEL", "#2d6b58", "#8c3b32")]


@label("paint", 520, 160, 1.7, 4)
def paint(c, i):
    n, sub, col, chip = PAINT[i]
    c.rect(0, 0, c.w, c.h, "#efece4" if i != 2 else "#e9c13b")
    c.rect(0, 0, c.w, 24, col)
    c.rect(0, 142, c.w, 18, col)
    for x in (20, 280):
        c.text(x + 100, 62, n, ("ArchivoBlack", "BarlowCondensed-Bold", "Anton", "AlfaSlabOne")[i], 36, col, "mm", 195)
        c.text(x + 100, 90, sub, "BarlowCondensed-Medium", 12, "#222", "mm")
        c.text(x + 100, 12, "PREMIUM 100% ACRYLIC LATEX", "BarlowCondensed-Medium", 9, "#fff", "mm")
        c.rect(x + 72, 104, 56, 28, chip, "#444", .6)
        c.text(x + 100, 151, "1 GAL  3.78 L", "BarlowCondensed-Bold", 11, "#fff", "mm")
    c.paras(222, 34, 54, 26, 2, 3.8)
    c.bars(484, 40, 28, 40, n=40)
    aged(c, .1, .16)
    # runs from the rim
    k = tuple(int(chip[j:j + 2], 16) for j in (1, 3, 5)) + (255,)
    for _ in range(9):
        x, l, w = c.r.uniform(0, 520), c.r.uniform(15, 120), c.r.uniform(2, 7)
        c.d.rectangle(c.p(x - w / 2, 0, x + w / 2, l), k)
        c.oval(x, l, w * .65, w * .9, k)
    c.d.rectangle(c.p(0, 0, 520, 3), k)


@label("mat", 680, 400, 1.15, 4, alpha=True)
def mat(c, i):
    k = (26, 22, 20, 255)
    if i == 0:
        c.text(340, 200, "hello", "Pacifico", 190, k, "mm")
    elif i == 1:
        c.text(340, 130, "WIPE YOUR", "AlfaSlabOne", 86, k, "mm", 560)
        c.text(340, 262, "PAWS", "AlfaSlabOne", 128, k, "mm")
        for x in (80, 600):
            c.oval(x, 274, 26, 22, k)
            for j in range(4):
                c.oval(x - 30 + j * 20, 236 - (6 if j in (1, 2) else -4), 8, 11, k)
    elif i == 2:
        for y in range(20, 400, 60):
            for x in range(20, 690, 80):
                c.poly([(x, y), (x + 30, y - 22), (x + 60, y), (x + 30, y + 22)], k)
        c.rect(6, 6, 668, 388, None, k, 7)
    else:
        c.rect(18, 18, 644, 364, None, k, 9)
        c.rect(40, 40, 600, 320, None, k, 3)
        c.text(340, 170, "ACCEPT", "ArchivoBlack", 88, k, "mm")
        c.text(340, 268, "ALL COOKIES", "ArchivoBlack", 66, k, "mm")
    eaten(c, .34, 80, .1)


def chalkbase(c, col="#22262a"):
    c.rect(0, 0, c.w, c.h, col)
    a = np.asarray(c.im, np.float32).copy()
    h, w = a.shape[:2]
    n = noise((h, w), int(c.r.integers(1e6)), 3) * .7 + .3 * noise((int(h), w), int(c.r.integers(1e6)), 9)
    a[..., :3] += (n[..., None] * 46)
    c.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)


def chalk(c, x, y, t, f, size, col="#ecebe4", rot=0, fit=None):
    c.hand(x, y, t, f, size, col, rot, fit=fit, passes=1)


@label("board", 560, 830, 1.12, 6)
def board(c, i):
    W = "#ecebe4"
    if i in (0, 1):
        chalkbase(c)
        cut = c.im.copy()
        if i == 0:
            chalk(c, 280, 90, "Fog Lamp", "Pacifico", 92, W)
            chalk(c, 280, 180, "~ coffee + toast ~", "GochiHand", 52, "#e6c35a")
            for j, (a, b) in enumerate((("cortado", "4.75"), ("oat flat white", "5.75"), ("drip (bottomless)", "4"), ("miso egg toast", "11"), ("morning bun", "5.5"))):
                chalk(c, 200, 280 + j * 78, a, "GochiHand", 54, W, fit=330)
                chalk(c, 470, 280 + j * 78, b, "GochiHand", 54, "#8fc7d8")
            chalk(c, 280, 740, "our robot barista quit", "CaveatBrush", 54, "#ee9c8f", 3)
            c.line([(70, 690), (300, 684), (490, 692)], W, 3)
        else:
            chalk(c, 280, 110, "HAPPY HOUR", "PermanentMarker", 84, "#e6c35a", 2, 500)
            chalk(c, 280, 220, "4 - 6 pm", "GochiHand", 90, W)
            chalk(c, 280, 350, "$6 pints", "CaveatBrush", 80, W, -2)
            chalk(c, 280, 450, "$1.50 oysters", "CaveatBrush", 80, W)
            chalk(c, 280, 570, "dogs drink free", "CaveatBrush", 74, "#8fc7d8", 2)
            c.line([(180, 640), (180, 760), (270, 760), (270, 640)], W, 5)
            c.line([(270, 660), (310, 665), (310, 725), (270, 735)], W, 5)
            for x in (190, 215, 240, 262):
                c.oval(x, 636, 17, 14, W)
        a, b = np.asarray(cut, np.float32), np.asarray(c.im, np.float32)
        k = np.clip(noise(a.shape[:2], 5 + i, 160) * 1.7 - .1, 0, 1)[..., None]
        c.im = Image.fromarray(np.clip(a * (1 - k) + b * k, 0, 255).astype(np.uint8), "RGBA")
        c.d = ImageDraw.Draw(c.im)
        return
    if i == 2:
        c.rect(0, 0, 560, 830, "#f3f1ec")
        c.rect(0, 0, 560, 250, "#0f3b57")
        c.text(280, 90, "OPEN", "ArchivoBlack", 120, "#fff", "mm", 480)
        c.text(280, 192, "HOUSE", "ArchivoBlack", 100, "#fff", "mm", 480)
        c.text(280, 330, "SUN 2–4 PM", "Oswald", 90, "#0f3b57", "mm")
        c.poly([(90, 470), (330, 470), (330, 420), (470, 520), (330, 620), (330, 570), (90, 570)], "#c93a2b")
        c.text(280, 690, "Marisol Tran-Hughes", "Inter", 40, "#222", "mm")
        c.text(280, 745, "LANTERN & VALE REALTY", "Oswald", 32, "#0f3b57", "mm")
        c.text(280, 790, "(415) 555-0118", "Inter", 28, "#222", "mm")
    elif i == 3:
        c.rect(0, 0, 560, 830, "#d63f2e")
        c.text(280, 120, "WALK-INS", "BebasNeue", 150, "#f7efe0", "mm", 500)
        c.text(280, 250, "WELCOME", "BebasNeue", 150, "#f7efe0", "mm", 500)
        for j in range(9):
            c.poly([(200, 340 + j * 36), (360, 316 + j * 36), (360, 334 + j * 36), (200, 358 + j * 36)], ("#f7efe0", "#1d3c78")[j % 2])
        c.rect(200, 330, 160, 330, None, "#f7efe0", 7, 16)
        c.text(280, 725, "NO. 9 BARBERS", "BebasNeue", 78, "#f7efe0", "mm")
        c.text(280, 785, "cuts 45 · beard 25 · kids 30", "Inter", 27, "#f7efe0", "mm")
    elif i == 4:
        c.rect(0, 0, 560, 830, "#efe7d6")
        c.oval(280, 300, 190, 190, "#e0a13a")
        for q in range(7):
            c.rect(60, 330 + q * 26, 440, 10 + q * 1.4, "#efe7d6")
        c.text(280, 590, "slow flow yoga", "DMSerifDisplay", 80, "#3a2c22", "mm", 500)
        c.text(280, 665, "first class free · upstairs", "Inter", 34, "#3a2c22", "mm")
        c.text(280, 750, "breathe in / prompt out", "Inter", 27, "#8a6a3a", "mm")
    else:
        c.rect(0, 0, 560, 830, "#111417")
        c.text(280, 140, "WE BUY", "ArchivoBlack", 88, "#f4f4f0", "mm")
        c.text(280, 250, "BOOKS", "ArchivoBlack", 130, "#ffd23c", "mm", 500)
        c.text(280, 350, "(ones people wrote)", "Inter", 40, "#f4f4f0", "mm")
        for j, col in enumerate(("#b7432f", "#e9e1cf", "#2f6f7d", "#d99a2b", "#7b8c5a", "#4a3f6b")):
            c.rect(90 + j * 64, 440 + (j * 37 % 60), 56, 260 - (j * 37 % 60), col)
        c.rect(70, 700, 420, 12, "#f4f4f0")
        c.text(280, 770, "SECOND STORY BOOKS", "BarlowCondensed-Bold", 42, "#f4f4f0", "mm")
    aged(c, .16, .16)


@label("cup", 262, 96, 2.4, 4)
def cup(c, i):
    c.rect(0, 0, c.w, c.h, ("#f3f1ec", "#c59a6b", "#1f4a45", "#efe3d0")[i])
    for x in (0, 131):
        if i == 0:
            c.text(x + 65, 50, "Fog Lamp", "Pacifico", 26, "#1c3a4a", "mm")
            c.text(x + 65, 70, "COFFEE", "Inter", 6, "#1c3a4a", "mm")
        elif i == 1:
            c.rect(x + 40, 26, 50, 44, None, "#2a1d12", 1.6)
            c.text(x + 65, 42, "HALF", "ArchivoBlack", 13, "#2a1d12", "mm")
            c.text(x + 65, 57, "CAFF", "ArchivoBlack", 13, "#2a1d12", "mm")
        elif i == 2:
            c.oval(x + 65, 46, 23, 23, "#efe3d0")
            c.text(x + 65, 46, "m.", "DMSerifDisplay", 32, "#1f4a45", "mm")
        else:
            for q in range(7):
                c.line([(x + q * 20, 96), (x + q * 20 + 60, 0)], ("#c8543a", "#2d6b6b", "#e0a13a")[q % 3], 7)
    c.rect(255, 0, 2, 96, "#00000022")
    c.paras(8, 86, 46, 2, 1.2, 2.2, "#666")
    aged(c, .1, .08)


@label("sleeve", 240, 62, 2)
def sleeve(c, i):
    c.rect(0, 0, c.w, c.h, "#a97c4f")
    for x in np.arange(0, 240, 3):
        c.line([(x, 0), (x, 62)], "#9a6f44", .9)
    c.text(120, 31, "careful, it's coffee", "Caveat", 18, "#3a2513", "mm")
    aged(c, .1, .1)


CAN = [("FIZZ!", "#d8232a", "#fff", "blood orange"), ("Tule Fog", "#dfe6e8", "#234", "hazy pale ale"), ("KELP", "#0f6f5c", "#f2efdf", "sea salt lime"), ("ZERO SHOT", "#1a1a1f", "#b6ff3c", "energy · no training"),
       ("Playa Luna", "#f1b52b", "#7a1d12", "mexican lager"), ("plum bob", "#6b2d5c", "#f5d9e6", "sparkling plum"), ("GRADIENT", "#2b55d9", "#fff", "descent into hops"), ("Sunset Blvd", "#ef7c4b", "#fff4df", "peach seltzer")]


@label("can", 207, 116, 2.1, 8)
def can(c, i):
    n, bg, fg, sub = CAN[i]
    c.rect(0, 0, c.w, c.h, bg)
    f = ("Bungee", "PlayfairDisplay", "ArchivoBlack", "ArchivoBlack", "Lobster", "Shrikhand", "Syne", "Righteous")[i]
    if i == 6:
        for y in range(116):
            t = y / 116
            c.rect(0, y, 207, 1.2, (int(43 + 170 * t), int(85 - 20 * t), int(217 - 60 * t), 255))
    if i in (1, 7):
        for q in range(8):
            c.oval(30 + q * 24, 100 - q % 3 * 9, 24, 12, (255, 255, 255, 90))
    for x in (0, 104):
        c.text(x + 52, 46, n, f, 24, fg, "mm", 84)
        c.text(x + 52, 68, sub, "Inter", 6.5, fg, "mm")
        c.text(x + 52, 104, "12 FL OZ (355 mL)", "Inter", 4.4, fg, "mm")
    c.rect(186, 20, 18, 66, "#f4f4f0")
    c.bars(188, 22, 14, 34, n=34)
    c.paras(188, 60, 14, 10, 1.2, 2.2)
    aged(c, .05, .06)


WINE = [("Tilted Moon", "PINOT NOIR", "#f2ebdc", "#5a1420"), ("Old Pier", "ZINFANDEL", "#1d1d1f", "#d9b25a"), ("KELP 7", "pale ale", "#f4c63d", "#12395c"), ("Marrow", "ORANGE WINE", "#e57b3f", "#fff3e2"),
        ("Ghost Ferry", "MEZCAL", "#f0efe9", "#222"), ("nonna's", "OLIVE OIL", "#3f5a2c", "#f3e9c8")]


@label("wine", 92, 112, 2.3, 6)
def wine(c, i):
    n, sub, bg, fg = WINE[i]
    c.rect(0, 0, c.w, c.h, bg)
    c.rect(3, 3, 86, 106, None, fg, .7)
    if i == 0:
        c.d.pieslice(c.p(30, 14, 62, 46), 90, 270, fg)
    elif i == 1:
        for q in range(5):
            c.rect(20 + q * 12, 22, 4, 26, fg)
        c.rect(14, 20, 64, 3, fg)
    elif i == 2:
        c.poly([(46, 10), (58, 44), (34, 44)], fg)
    else:
        c.oval(46, 28, 15, 15, None, fg, 1.8)
        c.oval(46, 28, 7, 7, fg)
    c.text(46, 62, n, ("DMSerifDisplay", "PlayfairDisplay", "ArchivoBlack", "Syne", "Rye", "Lobster")[i], 17, fg, "mm", 80)
    c.text(46, 78, sub, "BarlowCondensed-Medium", 8, fg, "mm")
    c.text(46, 98, "2021  ·  750 ML", "BarlowCondensed-Medium", 6, fg, "mm")
    aged(c, .12, .1)


@label("pack", 195, 270, 1.35, 5)
def pack(c, i):
    n, sub, bg, fg, f = [("HOOPLE", "toasted oat cereal", "#f3b51e", "#b3261e", "Chango"), ("SOAPBIRD", "laundry powder", "#1f6fc4", "#fff", "Bungee"), ("saltwing", "sea salt crisps", "#d9443a", "#fff3dc", "Shrikhand"),
                         ("MRROW", "indoor cat food", "#5b3a86", "#f7d54a", "Chango"), ("smart bulb", "it only listens a little", "#f2f2ee", "#20242a", "Syne")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.oval(98, 175, 74, 60, (255, 255, 255, 60) if i != 4 else "#dfe7ea")
    for q in range(40 if i in (0, 2, 3) else 0):
        a, b = c.r.uniform(0, 6.28), c.r.uniform(0, 1) ** .5
        x, y = 98 + 62 * b * math.cos(a), 178 + 46 * b * math.sin(a)
        c.oval(x, y, 8, 7, ("#d99a45", 0, "#e6b765", "#7a4a26")[i])
        if i == 0:
            c.oval(x, y, 3, 2.6, "#9a6426")
    if i == 4:
        c.oval(98, 165, 34, 34, "#ffe9a0")
        c.rect(84, 196, 28, 24, "#9aa3a8", r=3)
    if i == 1:
        for q in range(16):
            c.oval(98 + c.r.normal(0, 34), 178 + c.r.normal(0, 26), *(c.r.uniform(6, 18),) * 2, None, "#ffffff", 1.6)
    c.text(98, 60, n, f, 52, fg, "mm", 176)
    c.text(98, 98, sub, "Inter", 13, fg, "mm", 170)
    c.text(12, 256, "NET WT 14 OZ (397 g)", "Inter", 7, fg, "lm")
    aged(c, .08, .14)


BOOK = [("The Quiet Harbor", "#23415a"), ("SALT", "#d9d2c0"), ("How to Keep Bees", "#e2b13c"), ("Prompt & Punishment", "#a32b22"), ("GARDENS OF FOG", "#4d6b52"), ("Second Kitchen", "#e9e4da"),
        ("A Short History of Hills", "#7b3f5c"), ("ROOT ACCESS", "#16181c"), ("Tender Machines", "#e58b6b"), ("Learn Portuguese", "#2f7f6d"), ("The Tenant", "#5a4a3a"), ("Gradients of Love", "#d6bcd0")]
BF = ["PlayfairDisplay", "ArchivoBlack", "DMSerifDisplay", "Anton", "Limelight", "Syne", "AbrilFatface", "ShareTechMono", "Poppins-SemiBold", "Fredoka", "CourierPrime-Bold", "Shrikhand"]


def ink_on(bg):
    r, g, b = (int(bg[j:j + 2], 16) for j in (1, 3, 5))
    return "#f3eee2" if r * .3 + g * .6 + b * .1 < 130 else "#1f1c1a"


@label("book", 140, 210, 1.35, 12)
def book(c, i):
    t, bg = BOOK[i]
    fg = ink_on(bg)
    c.rect(0, 0, c.w, c.h, bg)
    r = c.r
    acc = ["#d99a2b", "#c8543a", "#e9e1cf", "#2f6f7d"][i % 4]
    if i % 3 == 0:
        c.oval(70, 128, 42, 42, acc)
        c.oval(70 + 14, 128 - 6, 42, 42, bg)
    elif i % 3 == 1:
        for q in range(9):
            c.rect(16 + q * 12.4, 100 + r.uniform(0, 40), 7, 60, acc)
    else:
        for q in range(5):
            c.poly([(0, 210 - q * 14), (50, 130 + q * 9 - r.uniform(0, 26)), (100, 160 - r.uniform(0, 20)), (140, 125 + q * 12), (140, 210)], [acc, fg, bg][q % 3])
    w = t.split()
    ls = [t] if len(w) < 3 else [" ".join(w[:(len(w) + 1) // 2]), " ".join(w[(len(w) + 1) // 2:])]
    for j, l in enumerate(ls):
        c.text(70, 34 + j * 23, l, BF[i], 22, fg, "mm", 122)
    c.text(70, 196, NAMES[i % 8].upper(), "Inter", 8, fg, "mm")
    aged(c, .1, .2, 1 if i % 4 == 0 else 0, .2 if i % 3 == 0 else 0)


@label("spine", 28, 210, 1.7, 24)
def spine(c, i):
    t, bg = BOOK[i % 12]
    if i >= 12:
        t = ["Atlas", "Collected Letters", "Soup", "Night Bus", "Calculus II", "KNOTS", "The Lighthouse Year", "Tax Guide 2019", "Dune Grass", "Bread", "Field Notes", "Zen Modem"][i - 12]
        bg = ["#8a2f2a", "#ddd5c3", "#3d6b8a", "#1c1c20", "#c9a13b", "#5e7a55", "#eae6de", "#3a5aa8", "#b56a3a", "#e4c9a8", "#44403a", "#c7443a"][i - 12]
    fg = ink_on(bg)
    c.rect(0, 0, c.w, c.h, bg)
    s = Image.new("RGBA", (c.im.height, c.im.width), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    ft = font(BF[i % 12], 13 * c.k)
    w = d.textlength(t, ft)
    if w > 150 * c.k:
        ft = font(BF[i % 12], 13 * c.k * 150 * c.k / w)
    d.text((20 * c.k, 14 * c.k), t, fg, ft, "lm")
    d.text((196 * c.k, 14 * c.k), "◆", fg, font("Inter", 7 * c.k), "mm")
    c.im.alpha_composite(s.rotate(-90, expand=True))
    c.d = ImageDraw.Draw(c.im)
    if i % 3 == 0:
        c.rect(0, 10, 28, 2, fg)
        c.rect(0, 198, 28, 2, fg)
    aged(c, .1, .3, 0, .15)


@label("news", 300, 380, 1.5, 2)
def news(c, i):
    c.rect(0, 0, c.w, c.h, "#dcd8cc")
    c.text(150, 24, ("The Bay Ledger", "Fog City Weekly")[i], ("DMSerifDisplay", "AbrilFatface")[i], 36, "#1a1a1a", "mm", 280)
    c.line([(8, 44), (292, 44)], w=.8)
    c.text(150, 50, "Vol. CXII  No. 48     San Francisco, California     One Dollar", "PlayfairDisplay", 6, "#222", "mm", wght=500)
    c.line([(8, 56), (292, 56)], w=.8)
    h = (("Robotaxi Convoy Yields", "to Family of Ducks"), ("Neighbors Win Fight", "for One Small Bench"))[i]
    for j, t in enumerate(h):
        c.text(10, 62 + j * 24, t, "PlayfairDisplay", 23, "#151515", fit=280)
    g = noise((int(90 * c.k), int(135 * c.k)), 7 + i, 5)
    ph = Image.fromarray((40 + 170 * g).astype(np.uint8)).convert("RGBA")
    c.im.paste(ph, (int(10 * c.k), int(118 * c.k)))
    c.d = ImageDraw.Draw(c.im)
    c.poly([(10, 208), (10, 178), (50, 160), (80, 176), (145, 150), (145, 208)], "#2b2b2b")
    for x, y, n in ((10, 216, 50), (79, 216, 50), (150, 118, 82), (222, 118, 82)):
        c.paras(x, y, 64, n, 1.7, 3, "#3a3a38", 3)
    aged(c, .14, .1, 2, .25)


@label("mag", 210, 275, 1.5, 3)
def mag(c, i):
    n, bg, f = [("DWELLING", "#cfd8d2", "Syne"), ("Coast", "#2a6f97", "DMSerifDisplay"), ("tensor", "#0f0f14", "Syne")][i]
    c.rect(0, 0, c.w, c.h, bg)
    if i == 0:
        c.poly([(20, 200), (100, 110), (190, 190), (190, 250), (20, 250)], "#b0532f")
        c.rect(60, 190, 36, 60, "#22302c")
        c.rect(120, 185, 40, 30, "#f0dca0")
    elif i == 1:
        for q in range(9):
            c.poly([(0, 150 + q * 14), (60, 138 + q * 15), (130, 156 + q * 13), (210, 140 + q * 15), (210, 275), (0, 275)], (30 + q * 14, 90 + q * 12, 130 + q * 9, 255))
        c.oval(150, 100, 22, 22, "#f4d9a0")
    else:
        for q in range(60):
            x, y = c.r.uniform(20, 190), c.r.uniform(80, 240)
            c.oval(x, y, *(c.r.uniform(1, 9),) * 2, ("#b6ff3c", "#ff4fa0", "#5a7bff")[q % 3])
    c.text(105, 36, n, f, 44, "#fff" if i else "#22302c", "mm", 195)
    for j, t in enumerate((("small rooms, big light", "the $900 stool"), ("40 secret coves", "eat the seaweed"), ("ARE WE AGI YET? (no)", "gpu chic"))[i]):
        c.text(12, 214 + j * 18, t, "Inter", 13, "#fff" if i else "#22302c")
    c.rect(170, 246, 30, 20, "#fff")
    c.bars(172, 248, 26, 16, n=50)
    aged(c, .06, .14, 1)


@label("pizza", 400, 400, 1.2)
def pizza(c, i):
    c.rect(0, 0, c.w, c.h, "#dccfb6")
    c.text(200, 100, "TONY MACHINE'S", "Shrikhand", 56, "#b3261e", "mm", 360)
    c.oval(200, 225, 82, 82, "#b3261e")
    c.oval(200, 225, 74, 74, "#e9b64a")
    for q in range(9):
        a = q * 2.4
        c.oval(200 + 46 * math.cos(a) * (.4 + q % 3 * .35), 225 + 46 * math.sin(a) * (.4 + q % 3 * .35), 11, 11, "#a8241a")
    c.line([(200, 225), (268, 270)], "#dccfb6", 4)
    c.line([(200, 225), (278, 214)], "#dccfb6", 4)
    c.text(200, 340, "PIZZA  ·  HOT & FRESH", "BarlowCondensed-Bold", 30, "#b3261e", "mm")
    aged(c, .1, .1)
    a = np.asarray(c.im, np.float32).copy()
    g = np.clip(noise(a.shape[:2], 3, 4) * 2.4 - 1.5, 0, 1)[..., None]
    a[..., :3] *= 1 - g * np.array([.3, .42, .6])
    c.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


@label("flyer", 216, 280, 1.7, 5, alpha=True)
def flyer(c, i):
    c.rect(0, 0, c.w, c.h, ("#f3f0e6", "#f6e34a", "#f2f2ee", "#f7b9cc", "#e9f0ee")[i])
    if i == 0:
        c.text(108, 30, "LOST CAT", "ArchivoBlack", 34, "#c41e1a", "mm", 196)
        c.rect(43, 55, 130, 110, "#8f8a80")
        c.oval(108, 125, 34, 40, "#3a332c")
        c.oval(108, 88, 22, 19, "#3a332c")
        c.poly([(88, 82), (90, 58), (104, 74)], "#3a332c")
        c.poly([(128, 82), (126, 58), (112, 74)], "#3a332c")
        for x in (99, 117):
            c.oval(x, 86, 3.6, 3, "#d9c840")
        c.text(108, 188, '"Kernel"', "PermanentMarker", 26, a="mm")
        c.text(108, 214, "grey, 11 lbs, very judgmental", "Inter", 11, a="mm")
        c.text(108, 236, "last seen Hayes & Pierce", "Inter", 11, a="mm")
        c.text(108, 260, "555-0177  REWARD", "ArchivoBlack", 16, a="mm")
    elif i == 1:
        c.hand(108, 60, "YARD SALE", "PermanentMarker", 42, "#111", 3, fit=196, passes=2)
        c.hand(108, 120, "SAT 9 - 1", "PermanentMarker", 36, "#111", -2, passes=2)
        c.hand(108, 172, "records, lamps,", "GochiHand", 28, "#1c2f8a")
        c.hand(108, 202, "1 (one) kayak", "GochiHand", 28, "#1c2f8a")
        c.line([(40, 246), (170, 240)], "#c41e1a", 5)
        c.line([(145, 226), (172, 240), (150, 258)], "#c41e1a", 5)
    elif i == 2:
        c.text(108, 34, "ROOM FOR RENT", "Oswald", 28, a="mm", fit=196)
        c.text(108, 62, "$2,450 · no window · good wifi", "Inter", 12, a="mm")
        c.paras(18, 84, 180, 20, 2.6, 5, "#333")
        for j in range(9):
            x = j * 24
            c.line([(x, 206), (x, 280)], "#777", .5)
            if j not in (2, 5, 6):
                s = Image.new("RGBA", (int(70 * c.k), int(22 * c.k)), (0, 0, 0, 0))
                ImageDraw.Draw(s).text((35 * c.k, 11 * c.k), "room 555-0133", "#111", font("Inter", 9 * c.k), "mm")
                c.im.alpha_composite(s.rotate(90, expand=True), (int((x + 1) * c.k), int(208 * c.k)))
                c.d = ImageDraw.Draw(c.im)
            else:
                c.d.rectangle(c.p(x + .3, 208, x + 23.7, 280), (0, 0, 0, 0))
    elif i == 3:
        c.text(108, 60, "BAD", "Bungee", 70, "#1c1c20", "mm")
        c.text(108, 122, "WEATHER", "Bungee", 70, "#1c1c20", "mm", 200)
        c.text(108, 170, "+ the loss functions", "Syne", 20, "#1c1c20", "mm", 190)
        c.text(108, 196, "+ DJ Backprop", "Syne", 20, "#1c1c20", "mm", 190)
        c.text(108, 244, "FRI · THE LANTERN ROOM · 8PM · $12", "BarlowCondensed-Bold", 16, "#1c1c20", "mm", 200)
    else:
        c.text(108, 40, "TUTORING", "ArchivoBlack", 32, "#14504a", "mm", 196)
        c.text(108, 68, "by an actual human", "Inter", 14, "#14504a", "mm")
        c.paras(18, 90, 180, 26, 2.4, 4.8, "#355")
        c.qr(78, 224, 48)
    aged(c, .12, .14, 2)
    if i != 2:
        torn(c, 2.2)


@label("crate", 250, 110, 1.6, 4)
def crate(c, i):
    n, sub, bg, fg, a = [("SUNNY KNOLL", "NAVEL ORANGES", "#16407a", "#f7a823", "#f07a1a"), ("Rio Verde", "AVOCADOS · HASS 48", "#e9e0c4", "#2f5a2a", "#4e7a3a"), ("BLUE HERON", "APPLES · GALA 80", "#23503f", "#f6ecd2", "#c8342a"),
                         ("Delta Belle", "TOMATOES · VINE RIPE", "#f1c53a", "#a8231a", "#c8342a")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.rect(4, 4, 242, 102, None, fg, 1.6)
    for q in range(3):
        c.oval(34 + q * 22, 62 + (q % 2) * 12, 18, 18, a, "#00000030", .8)
    c.text(166, 44, n, ("Oswald", "Lobster", "Anton", "Shrikhand")[i], 36, fg, "mm", 140)
    c.text(166, 74, sub, "BarlowCondensed-Bold", 14, fg, "mm", 140)
    c.text(166, 94, "PRODUCE OF CALIFORNIA · 40 LBS", "BarlowCondensed-Medium", 8, fg, "mm")
    aged(c, .14, .25)


@label("dairy", 200, 44, 1.6, 2, alpha=True)
def dairy(c, i):
    """hot stamped into the plastic"""
    a, b = [("MARSH HEN DAIRY", "PROPERTY OF - DO NOT TAKE THIS CRATE"), ("OUTER SUNSET CREAMERY", "RETURN TO DRIVER - $500 FINE")][i]
    c.text(100, 16, a, "BarlowCondensed-Bold", 21, "#ece9e0", "mm", 192)
    c.text(100, 34, b, "BarlowCondensed-Bold", 9.5, "#ece9e0", "mm", 190)
    eaten(c, .3, 60)


@label("price", 130, 95, 1.9, 8)
def price(c, i):
    c.rect(0, 0, c.w, c.h, ("#f3efe2", "#f6e34a", "#262a2d", "#f3efe2", "#f6e34a", "#f3efe2", "#262a2d", "#f6e34a")[i])
    k = "#f0eee6" if i in (2, 6) else "#1b1b1b"
    a, b = [("peonies", "$18 bunch"), ("oranges", "2 lb / $5"), ("tulips", "$12"), ("avocado", "3 for $5"), ("lemons", "50¢ ea"), ("apples", "$2.99 / lb"), ("sunflowers", "3 for $10"), ("field mix", "$9 bunch")][i]
    c.hand(65, 34, a, "CaveatBrush", 34, k, 1.5, fit=120)
    c.hand(65, 70, b, "PermanentMarker", 24, "#c41e1a" if i not in (2, 6) else "#e6c35a", -1, fit=118, passes=2)
    aged(c, .1, .08)


FRUIT_TAGS = {"orange": ("navels", "2 lb / $5"), "avocado": ("avocados", "3 for $5"), "apple": ("fuji apples", "$2.49 / lb"), "mango": ("mangoes", "2 for $3"), "tomato": ("tomatoes", "$2.99 / lb"),
              "potato": ("russets", "99¢ / lb"), "onion": ("yellow onion", "89¢ / lb"), "sweet_potato": ("garnet yams", "$1.79 / lb"), "peach": ("peaches", "$3.99 / lb"),
              "green_apple": ("granny smith", "$2.29 / lb"), "red_onion": ("red onion", "$1.19 / lb")}


def fruit_tag(c, i, a="", b=""):
    c.rect(0, 0, c.w, c.h, ("#f3efe2", "#f6e34a", "#262a2d", "#f3efe2", "#f6e34a")[i % 5])
    c.hand(65, 34, a, "CaveatBrush", 32, "#f0eee6" if i % 5 == 2 else "#1b1b1b", 1.5, fit=118)
    c.hand(65, 70, b, "PermanentMarker", 24, "#c41e1a" if i % 5 != 2 else "#e6c35a", -1, fit=116, passes=2)
    aged(c, .1, .08)


for _i, (_k, _t) in enumerate(FRUIT_TAGS.items()):
    label(f"tag_{_k}", 130, 95, 1.3)(lambda c, _, i=_i, t=_t: fruit_tag(c, i, *t))


@label("stick", 76, 76, 2.8, 12, alpha=True)
def stick(c, i):
    col = ["#e6432f", "#f4d13a", "#1a1a1d", "#2f8f7a", "#f2f0ea", "#ef8fb3", "#2a56c9", "#ef7a2c", "#f2f0ea", "#5b3a86", "#f2f0ea", "#1a1a1d"][i]
    fg = ink_on(col)
    if i % 3 == 1:
        c.rect(1, 14, 74, 48, col, "#f4f2ec", 1.6, 5)
    elif i % 3 == 2:
        c.rect(3, 3, 70, 70, col, "#f4f2ec", 1.6, 8)
    else:
        c.oval(38, 38, 36, 36, col, "#f4f2ec", 1.8)
    t = ["FOG\nCLUB", "SLOW\nBUS", "NO\nROBOTS", "eat\nmore\nkelp", "I BRAKE\nFOR\nPIGEONS", "soft\nserve", "SKATE\nPLAZA 4", "HOT\nPOT", "free\nadvice", "BAD\nWEATHER", "HUMAN\nMADE*", "404\nPARKING"][i].split("\n")
    f = ["Bungee", "ArchivoBlack", "Anton", "Fredoka", "BarlowCondensed-Bold", "Shrikhand", "Righteous", "Chango", "CaveatBrush", "Bungee", "Syne", "ShareTechMono"][i]
    for j, l in enumerate(t):
        c.text(38, 38 + (j - (len(t) - 1) / 2) * 17 * (3 / max(3, len(t) + 1)), l, f, 17 if len(t) < 3 else 14, fg, "mm", 56)
    aged(c, .2, .35)
    if i % 4 == 3:
        torn(c, 9, "r")


@label("ink_stencil", 260, 70, 1.6, 3, alpha=True)
def ink_stencil(c, i):
    c.text(130, 35, ("CITY YARD 4", "R. MASON CONST.", "PROP. OF BLOCK 12")[i], "AlfaSlabOne" if i == 1 else "Anton", 44, (24, 24, 26, 255), "mm", 250)
    for x in range(14, 260, 23):
        c.d.rectangle(c.p(x, 0, x + 1.3, 70), (0, 0, 0, 0))
    eaten(c, .33, 40, .14)


@label("caution", 90, 60, 2.2, 3)
def caution(c, i):
    c.rect(0, 0, c.w, c.h, ("#f4c81e", "#f3f1ec", "#e0731c")[i])
    c.rect(0, 0, 90, 17, ("#111", "#c41e1a", "#111")[i])
    c.text(45, 8.6, ("CAUTION", "DANGER", "WARNING")[i], "ArchivoBlack", 12, ("#f4c81e", "#fff", "#e0731c")[i], "mm")
    c.poly([(16, 50), (28, 26), (40, 50)], "#111")
    c.text(28, 42, "!", "ArchivoBlack", 15, ("#f4c81e", "#f3f1ec", "#e0731c")[i], "mm")
    c.paras(47, 24, 38, 9, 2, 3.8, "#222")
    aged(c, .16, .3)


@label("splat", 260, 260, 1.05, 6, alpha=True)
def splat(c, i):
    """paint drops and runs; white, to be tinted"""
    W = (238, 236, 230, 255)
    for _ in range(int(c.r.integers(40, 90))):
        a, d = c.r.uniform(0, 6.28), abs(c.r.normal(0, 55))
        q = c.r.exponential(3) + .9
        c.oval(130 + d * math.cos(a), 130 + d * math.sin(a), q * c.r.uniform(.7, 1.3), q, W)
    if i % 2:
        for _ in range(5):
            x, y, l, w = c.r.uniform(70, 190), c.r.uniform(20, 90), c.r.uniform(30, 140), c.r.uniform(2, 6)
            c.line([(x, y), (x + c.r.normal(0, 2), y + l)], W, w)
            c.oval(x, y + l, w * .8, w * 1.2, W)
    if i in (2, 3):
        n = noise((c.im.height, c.im.width), 40 + i, 5)
        yy, xx = np.mgrid[0:c.im.height, 0:c.im.width]
        rr = np.hypot(xx / c.im.width - .5, yy / c.im.height - .5)
        a = np.asarray(c.im).copy()
        a[(rr + n * .22) < .3] = W
        c.im = Image.fromarray(a, "RGBA")


@label("leaf", 90, 60, 2.4, 10, alpha=True)
def leaf(c, i):
    """fallen leaves, from scans"""
    if i < 6:
        x, y = i % 4 * .25, i // 4 * .25
        c.im = scan("LeafSet030", (x, y, x + .25, y + .25), 90, 60, 2.4)
    else:
        j = i - 6
        c.im = scan("LeafSet022", (j % 3 / 3 + .02, j // 3 * .5, j % 3 / 3 + .33, j // 3 * .5 + .5), 90, 42, 2.4, 90, .8)
        full = Image.new("RGBA", (c.im.width, round(60 * 2.4 * SS)), (0, 0, 0, 0))
        full.paste(c.im, (0, (full.height - c.im.height) // 2))
        c.im = full


@label("mirror", 300, 450, 1.5, 3)
def mirror(c, i):
    """silvered glass (metal 1, rough 0): bright where the silver is whole, brown and black where damp crept in from the rim"""
    h, w = c.im.size[::-1]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / c.k
    e = np.minimum(np.minimum(x, c.w - x), np.minimum(y, c.h - y)) if i < 2 else 150 * (1 - np.hypot((x - c.w / 2) / (c.w / 2), (y - c.h / 2) / (c.h / 2)))
    n, f, g = noise((h, w), 301 + i, 7), noise((h, w), 311 + i, 45), noise((h, w), 321 + i, 130)
    low = np.clip(y / c.h, 0, 1) ** 2  # it stood in the wet
    d = np.clip((n * .55 + f * .45) * 1.25 - .32 - e / (9 + 26 * low + 10 * n), 0, 1)
    spots = np.clip((f * .5 + g * .5 - .80 + .13 * np.exp(-e / 40)) * 14, 0, 1)
    k = np.clip(np.maximum(d * 4, spots), 0, 1)[..., None]
    rim = np.exp(-((k - .5) / .3) ** 2)
    rgb = np.array([.86, .88, .875]) * (1 - k) + np.array([.055, .045, .04]) * (1 + 1.2 * g[..., None]) * k
    rgb = rgb * (1 - .45 * rim * np.array([.35, .6, 1.0]))
    rgb = rgb * (1 - .10 * np.clip(noise((h, w), 331 + i, 3) * 2 - 1.1, 0, 1))[..., None]  # a wipe with a dirty cloth
    c.im = Image.fromarray((np.clip(np.dstack([rgb, np.ones((h, w))]), 0, 1) * 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)


@label("rip", 180, 130, 2.0, 3, alpha=True)
def rip(c, i):
    """a tear in upholstery: yellowed foam, shadow under the upper lip, threads across the edge"""
    im = Image.new("L", c.im.size, 0)
    d, k, r = ImageDraw.Draw(im), c.k, c.r
    if i == 0:  # an L-shaped tear that gapes
        top = [(12, 40), (45, 34), (80, 36), (112, 30), (140, 34), (150, 62), (156, 100)]
        low = [(150, 104), (138, 82), (128, 66), (104, 62), (74, 66), (42, 52)]
        d.polygon([(x * k, y * k) for x, y in top + low], fill=255)
    elif i == 1:  # claws
        for q in range(7):
            x = 22 + q * 22 + r.uniform(-5, 5)
            w, t, b, l = r.uniform(3, 9), r.uniform(10, 30), r.uniform(90, 122), r.uniform(-9, 9)
            d.polygon([(x * k, t * k), ((x + w + l * .5) * k, (t + b) / 2 * k), ((x + l) * k, b * k), ((x - w * .6 + l * .5) * k, (t + b) / 2 * k)], fill=255)
    else:  # worn through
        d.ellipse((42 * k, 28 * k, 138 * k, 100 * k), fill=255)
        d.ellipse((104 * k, 58 * k, 160 * k, 108 * k), fill=255)
    h, w = im.size[::-1]
    m = np.asarray(im, np.float32) / 255
    m = ndimage.gaussian_filter(m, 2.2 * k) + (noise((h, w), 71 + i, 9) - .5) * .5 + (noise((h, w), 81 + i, 60) - .5) * .25
    m = m > .5
    n, f = noise((h, w), 91 + i, 5)[..., None], noise((h, w), 95 + i, 90)[..., None]
    rgb = np.array([.80, .66, .42]) * (.55 + .4 * n + .35 * f)
    dep = ndimage.distance_transform_edt(m) / k
    up = np.stack([ndimage.shift(m.astype(np.float32), (q * k, 0), order=0) for q in (1.5, 3, 5, 7)]).mean(0)  # lit from above: the lip throws a shadow
    rgb = rgb * (.22 + .78 * np.clip(up, 0, 1))[..., None] * (.55 + .45 * np.clip(dep / 5, 0, 1))[..., None]
    c.im = Image.fromarray((np.clip(np.dstack([rgb, m]), 0, 1) * 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)
    edge = np.argwhere(m & (dep < .4))
    for y, x in edge[r.integers(len(edge), size=150)]:  # threads
        a, l = r.uniform(0, 6.28), r.uniform(1.5, 7) * k
        p = [(x, y), (x + math.cos(a) * l * .5 + r.normal(0, k), y + math.sin(a) * l * .5 + r.normal(0, k)), (x + math.cos(a) * l, y + math.sin(a) * l + k)]
        g = int(r.uniform(150, 225))
        c.d.line(p, fill=(g, g - 6, g - 20, 255), width=max(1, int(.3 * k)))


@label("sack", 330, 480, 1.05, 3)
def sack(c, i):
    n, sub, bg, fg = [("LOAM & CO", "ORGANIC POTTING MIX", "#e8b43a", "#2a3a1c"), ("REDI-SET", "CONCRETE MIX 60 LB", "#d9cfae", "#b3261e"), ("GOOD BOY", "ADULT KIBBLE 30 LB", "#2c5f8a", "#fff2d6")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.rect(0, 0, 330, 60, fg)
    c.text(165, 30, "EASY OPEN", "BarlowCondensed-Bold", 26, bg, "mm")
    c.text(165, 130, n, ("AlfaSlabOne", "Anton", "Chango")[i], 74, fg, "mm", 300)
    c.text(165, 192, sub, "BarlowCondensed-Bold", 32, fg, "mm", 300)
    if i == 0:
        for q in range(7):
            c.poly([(165, 380), (165 + 90 * math.cos(q * .45 + .2), 380 - 110 * math.sin(q * .45 + .2)), (165 + 60 * math.cos(q * .45 + .45), 380 - 80 * math.sin(q * .45 + .45))], "#4e7a3a")
    elif i == 1:
        c.rect(75, 240, 180, 130, fg)
        c.rect(90, 254, 150, 102, "#a9a49a")
    else:
        c.oval(165, 330, 66, 58, fg)
        for x in (110, 220):
            c.oval(x, 280, 24, 40, fg)
        c.oval(165, 356, 18, 13, bg)
        for x in (142, 188):
            c.oval(x, 318, 7, 8, bg)
    c.paras(24, 420, 282, 9, 3, 5.4, fg)
    aged(c, .16, .2, 4)


@label("deck", 200, 790, .95, 3)
def deck(c, i):
    c.rect(0, 0, c.w, c.h, ("#1b1c20", "#e9dcc0", "#d63f2e")[i])
    if i == 0:
        for q in range(14):
            c.oval(100 + 60 * math.sin(q * .9), 60 + q * 52, 34 - q % 4 * 5, 34 - q % 4 * 5, ("#ff5a36", "#ffd23c", "#35c6b4")[q % 3])
        c.text(100, 400, "VOID", "Bungee", 70, "#f4f2ec", "mm")
    elif i == 1:
        for q in range(9):
            c.poly([(0, 80 + q * 80), (100, 30 + q * 80), (200, 80 + q * 80), (200, 110 + q * 80), (100, 60 + q * 80), (0, 110 + q * 80)], ("#1d4e6b", "#c8543a", "#e0a13a")[q % 3])
    else:
        c.text(100, 230, "bad", "Shrikhand", 96, "#f7efe0", "mm")
        c.text(100, 330, "gradient", "Shrikhand", 58, "#f7efe0", "mm", 186)
        c.oval(100, 520, 70, 70, "#f7efe0")
        c.oval(76, 505, 11, 15, "#1b1c20")
        c.oval(124, 505, 11, 15, "#1b1c20")
        c.line([(65, 548), (100, 562), (135, 548)], "#1b1c20", 6)
    a = np.asarray(c.im, np.float32).copy()
    h, w = a.shape[:2]
    # rails: long scratches across the middle, down to the wood
    r = c.r
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for _ in range(150):
        y = r.normal(h / 2, h * .13)
        x = r.uniform(-w * .2, w)
        d.line((x, y, x + r.uniform(.1, .7) * w, y + r.normal(0, h * .006)), int(r.uniform(60, 255)), int(r.integers(1, 5)))
    m = np.asarray(im, np.float32)[..., None] / 255
    a[..., :3] = a[..., :3] * (1 - m) + np.array([206, 172, 124]) * m
    c.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    aged(c, .1, .2)


@label("note", 150, 100, 1.9, 8)
def note(c, i):
    c.rect(0, 0, c.w, c.h, ("#f5f3ec", "#e8d9ae", "#f3ef9a", "#f5f3ec")[i % 4])
    t = [("works fine!", "needs new home"), ("TV WORKS", "remote inside"), ("please ring", "bell is broken"), ("FREE", "(chair ok,", "vibes bad)"), ("free mirror", "7 yrs luck"), ("free rug", "smells like", "good dog"), ("it flushes", "trust me"), ("TAKE ME", "please :)")][i]
    for j, l in enumerate(t):
        c.hand(75, 50 + (j - (len(t) - 1) / 2) * 32, l, ("Kalam-Bold", "PermanentMarker", "GochiHand", "PermanentMarker")[i % 4], 30, "#17181c" if i % 2 else "#1c2f8a", c.r.uniform(-2, 2), fit=138, passes=2)
    aged(c, .1, .06, 1)


@label("bed", 230, 160, 1.7, 4)
def bed(c, i):
    c.rect(0, 0, c.w, c.h, ("#f1ede0", "#f3ef9a", "#cfe2d8", "#f1ede0")[i])
    t = [("PLEASE curb", "your dog", "- the poppies"), ("slow down!", "kids + cats", "+ 1 tortoise"), ("be nice", "i am a tree", "(since 1974)"), ("Free mulch", "honk if you", "love worms")][i]
    k = ("#1f4a2a", "#a8231a", "#17181c", "#2a3f8f")[i]
    for j, l in enumerate(t):
        c.hand(115, 40 + j * 42, l, ("CaveatBrush", "PermanentMarker", "GochiHand", "Kalam-Bold")[i], 42, k, c.r.uniform(-2, 2), fit=210, passes=2)
    if i == 2:
        c.oval(200, 34, 15, 15, "#3f7a45")
        c.rect(198, 44, 4, 20, "#6b4a2f")
    aged(c, .2, .12, 1)


@label("jack", 230, 170, 1.6, 3, alpha=True)
def jack(c, i):
    """a carved face: the cut flesh shows on the lower and right rims"""
    def hole(pts, dx=4.5, dy=5):
        P = np.array(pts, float)
        c.poly([tuple(p) for p in P], "#d98a34")
        m = P.mean(0)
        c.poly([tuple(m + (p - m) * .97 + [-dx * .45, -dy * .55]) for p in P], "#1a0f08")
    if i == 0:
        hole([(40, 66), (66, 22), (92, 70)]), hole([(138, 70), (164, 22), (190, 66)]), hole([(104, 92), (115, 70), (126, 92)])
        hole([(22, 100), (50, 112), (62, 104), (74, 118), (115, 124), (156, 118), (168, 104), (180, 112), (208, 100), (190, 134), (150, 152), (138, 140), (124, 156), (90, 155), (78, 142), (62, 146), (40, 132)])
    elif i == 1:
        for x in (66, 164):
            hole([(x + 24 * math.cos(a), 52 + 28 * math.sin(a)) for a in np.linspace(0, 6.1, 14)])
        hole([(115 + 30 * math.cos(a), 122 + 34 * math.sin(a)) for a in np.linspace(0, 6.1, 16)])
    else:
        hole([(30, 40), (92, 62), (84, 80), (50, 74)]), hole([(200, 40), (138, 62), (146, 80), (180, 74)])
        hole([(28, 112), (60, 100), (72, 116), (86, 98), (100, 116), (115, 98), (130, 116), (144, 98), (158, 116), (170, 100), (202, 112), (176, 140), (150, 132), (136, 150), (115, 134), (94, 150), (80, 132), (54, 140)])


# ------------------------------------------------------------------ flowers and leaves, light so that a tint colours them
def polar(c):
    h, w = c.im.size[::-1]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x + .5) / w * 2 - 1, 1 - (y + .5) / h * 2
    return np.hypot(x, y), np.arctan2(y, x), x, y


def paste(c, rgb, m):
    """alpha that is a little soft at the rim"""
    a = np.clip(ndimage.gaussian_filter(m.astype(np.float32), 1.2) * 1.6 - .3, 0, 1)
    c.im = Image.fromarray((np.clip(np.dstack([rgb, a]), 0, 1) * 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)


@label("floret", 40, 40, 3.6, 5, alpha=True)
def floret(c, i):
    r, t, x, y = polar(c)
    n = [5, 4, 17, 0, 0][i]
    ph = c.r.uniform(0, 6)
    st = np.interp((t + math.pi) * 60, np.arange(400), c.r.uniform(0, 1, 400))  # streaks from the throat outwards
    if n:
        q = np.abs(np.cos(n / 2 * t + ph))
        R = (.93, .9, .96)[i] * (((.5, .55, .35)[i]) + (1 - (.5, .55, .35)[i]) * q ** (.5, .45, .6)[i]) * (1 + .05 * np.cos(3 * t + ph))
        v = (.72 + .28 * q ** .4) * (.8 + .2 * np.clip(r / .5, 0, 1)) * (.93 + .1 * st)
        rgb = np.dstack([v, v, v])
        if i == 2:  # daisy
            k = (r < .27)[..., None]
            rgb = np.where(k, np.array([.86, .62, .12]) * (.7 + .4 * noise(r.shape, 5, 24))[..., None], rgb)
        else:
            rgb = rgb * (1 - .45 * np.exp(-(r / .1) ** 2))[..., None]
        paste(c, rgb, r < R)
        return
    rgb, m = np.zeros(r.shape + (3,), np.float32), np.zeros(r.shape, bool)  # full heads: rings of petals, the inner ones on top
    rings = 7 if i == 3 else 6
    for k in range(rings):
        f = 1 - k / rings
        n, p = (7 if i == 3 else 9) - k // 2, c.r.uniform(0, 6)
        q = np.abs(np.cos(n / 2 * t + p + .8 * r * (1 if k % 2 else -1)))
        R = .95 * f * (.74 + .26 * q ** .7) * (1 + (.05 if i == 3 else .09) * (np.interp((t + math.pi) * 24, np.arange(200), c.r.uniform(-1, 1, 200))))
        g = r < R
        e = np.clip((R - r) / .16, 0, 1)
        v = (.98 - .3 * e) * (.8 + .2 * q ** .4) * (.95 + .08 * st) * (1 - .04 * k)
        sh = ndimage.gaussian_filter(g.astype(np.float32), 3)
        rgb = rgb * (1 - .45 * sh * ~g)[..., None]
        rgb[g] = np.dstack([v, v, v])[g]
        m |= g
    paste(c, rgb, m)


@label("frond", 60, 60, 2.8, 4, alpha=True)
def frond(c, i):
    """single leaves, the stalk at the bottom: geranium, ivy, serrated, round"""
    r, t, x, y = polar(c)
    a = np.abs((t - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi)  # angle from the tip
    n = noise(r.shape, 40 + i, 6)
    if i == 0:
        R = .93 * (.86 + .07 * np.cos(a * 7)) * (1 + .035 * np.cos(a * 34)) * (1 - .75 * np.clip((a - 2.75) / .4, 0, 1))
        zone = np.exp(-((r / R - .55) / .13) ** 2)
        base = np.array([.40, .58, .24])
    elif i == 1:
        R = .95 * (.42 + .5 * np.maximum.reduce([np.clip(1 - np.abs(a - b) / w, 0, 1) ** .8 * k for b, w, k in ((0, .55, 1), (1.15, .5, .85), (2.2, .5, .6))])) * (1 - .5 * np.clip((a - 2.7) / .4, 0, 1))
        zone, base = 0 * r, np.array([.26, .42, .2])
    elif i == 2:
        yy = (y + 1) / 2
        w = .62 * np.sin(np.clip(yy, 0, 1) ** .75 * math.pi) ** .8 * (1 + .06 * np.sign(np.sin(yy * 60)))
        R = np.where(np.abs(x) < w, 9, 0)
        zone, base = 0 * r, np.array([.3, .47, .2])
    else:
        R = .92 * (1 + .03 * np.cos(a * 5)) * (1 - .5 * np.clip((a - 2.8) / .35, 0, 1))
        zone, base = 0 * r, np.array([.36, .55, .27])
    vein = np.zeros_like(r)
    if i == 2:
        vein += np.exp(-(x / .018) ** 2)
        for q in np.linspace(-.7, .7, 7):
            vein += .7 * np.exp(-((y - q - np.abs(x) * .7) / .016) ** 2)
    else:
        for b in np.linspace(-2.3, 2.3, 7):
            d = np.abs((t - math.pi / 2 - b + math.pi) % (2 * math.pi) - math.pi) * np.hypot(x, y + .55 * 0)
            vein += np.exp(-(d / .02) ** 2) * (r > .04)
    v = .85 + .35 * (n - .5) - .28 * zone + .25 * np.clip(vein, 0, 1) - .12 * np.clip(r - .5, 0, 1)
    rgb = base * v[..., None] + np.array([.12, .1, .02]) * np.clip(n * 2 - 1.3, 0, 1)[..., None]
    rgb = np.where((r > R * .93)[..., None] & (i != 2), rgb * 1.12, rgb)
    paste(c, rgb * 1.25, r < R)


# ------------------------------------------------------------------ packing
def draw(name):
    fn, w, h, ppm, i, alpha = LAB[name]
    c = C(w, h, ppm, (0, 0, 0, 0) if alpha else (255, 255, 255, 255), zlib.crc32(name.encode()))
    fn(c, i)
    im = c.im
    if not alpha:
        im.putalpha(255)
    W, H = round(w * ppm), round(h * ppm)
    a = np.asarray(im, np.float32) / 255
    pre = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])
    q = np.dstack([np.asarray(Image.fromarray(pre[..., k]).resize((W, H), Image.LANCZOS)) for k in range(4)])
    al = np.clip(q[..., 3], 0, 1)
    rgb = q[..., :3] / np.maximum(al, 1e-3)[..., None]
    cut = bool((al < .99).any())
    if cut:  # let the colour run out under the transparent part, so that no fringe shows in the mips
        from scipy.ndimage import distance_transform_edt
        j, i = distance_transform_edt(al <= .3, return_distances=False, return_indices=True)
        rgb = rgb[j, i]
    return name, (np.clip(np.dstack([rgb, al]), 0, 1) * 255 + .5).astype(np.uint8), cut


def place(sizes, old):
    """{name: (sheet, x, y)}: what is on the sheets already stays where it is (`old`, the same form plus width and height), so that adding a
    label leaves the finished kinds alone; new ones go into the first gap from the top"""
    G = 4
    n = SIZE // G
    busy, out = [], {}

    def take(s, x, y, w, h):
        while len(busy) <= s:
            busy.append(np.zeros((n, n), bool))
        busy[s][y // G:(y + h) // G, x // G:(x + w) // G] = True
    for k, (s, x, y, w, h) in old.items():
        if sizes.get(k) == (w, h):
            out[k] = (s, x, y)
            take(s, x, y, w, h)
    for k, (w, h) in sorted(sizes.items(), key=lambda t: (-t[1][1], -t[1][0], t[0])):
        if k in out:
            continue
        a, b = w // G, h // G
        for s in range(len(busy) + 1):
            if s == len(busy):
                busy.append(np.zeros((n, n), bool))
            i = np.pad(np.cumsum(np.cumsum(busy[s], 0, np.int32), 1, np.int32), ((1, 0), (1, 0)))
            free = np.argwhere(i[b:, a:] - i[:-b, a:] - i[b:, :-a] + i[:-b, :-a] == 0)
            if len(free):
                y, x = free[0] * G
                out[k] = (s, int(x), int(y))
                take(s, int(x), int(y), w, h)
                break
    return out, len(busy), [round(float(b.mean()), 2) for b in busy]


LIVING = {"laurel": (.50, .72), "serrate": (.48, .72), "heart": (.55, .75), "willow": (.55, .75), "twig_box": (.70, .8), "twig_broad": (.62, .75), "mat_leaf_0": (.55, .72), "mat_leaf_1": (.55, .72),
          "mat_leaf_3": (.72, .75), "mat_leaf_4": (.95, .7), "frond": (.70, .72)}         # how much light a leaf in the sun really sends back, how strong its colour is


# drawn once, but no thing wears them (any more): they get no place, so that the five sheets hold what is seen. A recipe that wants one takes it off this list
RETIRED = {"board_4", "scan_2", "scan_4", "scan_6", "scan_7", "scan_9", "gum_0", "gum_1", "droppings_0", "droppings_1", "oil_0", "oil_1", "sack_0", "sack_2", "aw_5", "mark_11", "gingham_0", "gingham_1", "thanks", "splat_5",
           "water_1", "ink_stencil_2", "price_4", "frond_1", "frond_2", "frond_3"}


def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(12) as ex:
        art = {n: (a, cut) for n, a, cut in ex.map(draw, list(LAB), chunksize=4)}
    art = {n: v for n, v in art.items() if n not in RETIRED}
    for n, (a, cut) in art.items():                                                        # leaves that were scanned with a light behind them
        if n.rsplit("_", 1)[0] in LIVING or n in LIVING:
            q, sat = LIVING.get(n) or LIVING[n.rsplit("_", 1)[0]]
            c = (a[..., :3] / 255.0) ** 2.2
            c = c * sat + (c @ [.2126, .7152, .0722])[..., None] * (1 - sat)
            art[n] = (np.concatenate([np.clip(255 * (c * q) ** (1 / 2.2) + .5, 0, 255).astype(np.uint8), a[..., 3:]], -1), cut)
    al = lambda v: -(-v // 4) * 4  # keep block compression and the first mips clean
    sizes, f = {n: (al(a.shape[1] + 2 * PAD), al(a.shape[0] + 2 * PAD)) for n, (a, _) in art.items()}, OUT / "labels.json"
    old = {}
    for n, l in (json.loads(f.read_text())["labels"] if f.exists() and "--fresh" not in sys.argv else {}).items():
        u = [v * SIZE for v in l["uv"]]
        old[n] = (l["sheet"], round(u[0] - .5) - PAD, round(SIZE - u[3] - .5) - PAD, al(round(u[2] - u[0]) + 1 + 2 * PAD), al(round(u[3] - u[1]) + 1 + 2 * PAD))
    pos, ns, top = place(sizes, old)
    if ns > 5:
        sys.exit(f"{ns} sheets, at most 5 are allowed; nothing written, filled {top}")
    sheets = [np.zeros((SIZE, SIZE, 4), np.uint8) + np.array([150, 140, 125, 255], np.uint8) for _ in range(ns)]
    info = {}
    for n, (a, cut) in art.items():
        s, x, y = pos[n]
        h, w = a.shape[:2]
        H, W = al(h + 2 * PAD), al(w + 2 * PAD)
        b = np.pad(a, ((PAD, H - h - PAD), (PAD, W - w - PAD), (0, 0)), "edge")
        sheets[s][y:y + H, x:x + W] = b
        x0, y0 = x + PAD, y + PAD
        info[n] = {"uv": [round(v, 6) for v in ((x0 + .5) / SIZE, 1 - (y0 + h - .5) / SIZE, (x0 + w - .5) / SIZE, 1 - (y0 + .5) / SIZE)], "sheet": s,
                   "m": [LAB[n][1] / 1000, LAB[n][2] / 1000], "alpha": cut}
    for s, a in enumerate(sheets):
        f = OUT / ("labels.webp" if s == 0 else f"labels_{s}.webp")
        Image.fromarray(a, "RGBA").save(f, quality=88, method=5, exact=True)
        print(f.name, round(f.stat().st_size / 1e6, 2), "MB")
        Image.fromarray(a, "RGBA").resize((2048, 2048), Image.LANCZOS).save(Path.home() / f"scratch-ref/sf-drive/work/items/labels_{s}.png")
    (OUT / "labels.json").write_text(json.dumps({"size": SIZE, "sheets": ns, "labels": info}, indent=0))
    print(len(info), "labels on", ns, "sheets, filled", top, "moved", [n for n in pos if n in old and old[n][:3] != pos[n]])


# ------------------------------------------------------------------ twigs from scanned leaves (ambientCG LeafSet..., CC0)
PIECES = {}


def pieces(n):
    """the single leaves of a scanned sheet, in reading order"""
    if n not in PIECES:
        d = RAW / f"items/acg/LeafSet{n:03d}"
        a, m = Image.open(next(d.glob("*_Color.png"))).convert("RGB"), Image.open(next(d.glob("*_Opacity.png"))).convert("L")
        a.putalpha(m)
        s = ndimage.binary_dilation(np.asarray(m.resize((512, 512))) > 90, iterations=2)
        l, _ = ndimage.label(s)
        o = [(y.start, x.start, y.stop, x.stop) for i, (y, x) in enumerate(ndimage.find_objects(l)) if (l[y, x] == i + 1).sum() > 500]
        h = np.median([b[2] - b[0] for b in o])
        o.sort(key=lambda b: (round((b[0] + b[2]) / 2 / (h * .9)), b[1]))
        fx, fy = a.width / 512, a.height / 512
        PIECES[n] = []
        for b in o:
            p = a.crop([int(v * f) for v, f in zip((b[1], b[0], b[3], b[2]), (fx, fy, fx, fy))])
            PIECES[n].append(p.crop(p.getchannel("A").point(lambda v: 255 * (v > 60)).getbbox()))
    return PIECES[n]


def toned(p, k, tone=(1, 1, 1), grey=0.0):
    a = np.asarray(p, np.float32).copy()
    g = a[..., :3].mean(-1, keepdims=True)
    a[..., :3] = np.clip((a[..., :3] * (1 - grey) + g * grey) * k * np.array(tone), 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def whole(c, p, turn=0):
    """one scanned piece fills the label"""
    if turn:
        p = p.rotate(turn, Image.BICUBIC, expand=True)
    c.im = p.resize(c.im.size, Image.LANCZOS)


def leafed(c, p, x, y, length, ang, k=1.0, tone=(1, 1, 1), grey=0.0, wide=1.0):
    """lay an upright leaf (stalk at the bottom) with its stalk at x, y mm, pointing ang degrees clockwise from up, with a soft shadow below it"""
    h = max(2, round(length * c.k))
    q = toned(p.resize((max(2, round(p.width / p.height * h * wide)), h), Image.LANCZOS), k, tone, grey)
    f = Image.new("RGBA", (2 * h + 2, 2 * h + 2), (0, 0, 0, 0))
    f.paste(q, (h - q.width // 2, 1), q)
    f = f.rotate(-ang, Image.BICUBIC)
    sh = np.zeros((f.height, f.width, 4), np.uint8)
    sh[..., 3] = ndimage.gaussian_filter(np.asarray(f.getchannel("A"), np.float32), c.k * .8) * .55
    base = np.asarray(c.im.getchannel("A")).copy()
    o = (round(x * c.k) - h - 1, round(y * c.k) - h - 1)
    lay = Image.new("RGBA", c.im.size, (0, 0, 0, 0))
    lay.paste(Image.fromarray(sh, "RGBA"), (o[0] + int(c.k * .8), o[1] + int(c.k * 1.2)))
    s = np.asarray(lay).copy()
    s[..., 3] = np.minimum(s[..., 3], base)  # shadows fall on leaves, not on air
    c.im.alpha_composite(Image.fromarray(s, "RGBA"))
    lay = Image.new("RGBA", c.im.size, (0, 0, 0, 0))
    lay.paste(f, o)
    c.im.alpha_composite(lay)
    c.d = ImageDraw.Draw(c.im)


def stalk(c, pts, w0, w1, col):
    P = np.array(pts, float)
    n = len(P)
    for i in range(n - 1):
        w = w0 + (w1 - w0) * i / max(1, n - 2)
        c.d.line(c.p(*P[i], *P[i + 1]), fill=col, width=max(1, round(w * c.k)), joint="curve")


@label("twig_box", 32, 66, 3, 4, alpha=True)
def twig_box(c, i):
    whole(c, toned(pieces(2)[(1, 2, 4, 5)[i]], .92))


@label("twig_fir", 60, 130, 2.2, 3, alpha=True)
def twig_fir(c, i):
    whole(c, pieces(19)[i], -90)


@label("ivyleaf", 60, 58, 2.4, 4, alpha=True)
def ivyleaf(c, i):
    whole(c, pieces(17)[(0, 2, 3, 5)[i]])


@label("heart", 62, 100, 2.2, 3, alpha=True)
def heart(c, i):
    whole(c, pieces(23)[(1, 2, 4)[i]], 90)


@label("laurel", 44, 100, 2.3, 3, alpha=True)
def laurel(c, i):
    whole(c, pieces(22)[(1, 2, 4)[i]])


@label("willow", 20, 80, 2.4, 2, alpha=True)
def willow(c, i):
    whole(c, pieces(13)[(1, 3)[i]], 180)


@label("serrate", 52, 100, 2.0, 2, alpha=True)
def serrate(c, i):
    whole(c, pieces(14)[(0, 4)[i]])


@label("litter", 90, 40, 2.3, 4, alpha=True)
def litter(c, i):
    whole(c, toned(pieces(8)[(0, 2, 4, 5)[i]], .85))


@label("twig_citrus", 150, 180, 1.9, 2, alpha=True)
def twig_citrus(c, i):
    r = c.r
    x = lambda t: 75 + 16 * math.sin(t * 2.4 + i) * t
    y = lambda t: 178 - 118 * t
    stalk(c, [(x(t), y(t)) for t in np.linspace(0, 1, 12)], 3.2, 1.4, "#6f7a3c")
    P = pieces(22)
    n = 11
    for j in range(n):
        t = .08 + .9 * j / (n - 1)
        a = (62 - 40 * t) * (1 if j % 2 else -1) + r.uniform(-14, 14) if j < n - 1 else r.uniform(-12, 12)
        leafed(c, P[(1, 2, 4)[j % 3]], x(t), y(t), r.uniform(56, 72) * (1 - .2 * t), a, .72 + .34 * t, (.9, 1.0, .75), wide=1.12)


@label("twig_olive", 90, 190, 1.9, 2, alpha=True)
def twig_olive(c, i):
    r = c.r
    x = lambda t: 45 + (12 if i else -10) * math.sin(t * 3)
    y = lambda t: 188 - 160 * t
    stalk(c, [(x(t), y(t)) for t in np.linspace(0, 1, 12)], 2.2, .8, "#8a8672")
    P = pieces(13)
    for j in range(24):
        t = .06 + .92 * (j // 2) / 11
        a = (58 - 34 * t) * (1 if j % 2 else -1) + r.uniform(-12, 12)
        leafed(c, P[(1, 3, 4)[j % 3]].rotate(180), x(t), y(t), r.uniform(33, 46) * (1 - .25 * t), a, r.uniform(.95, 1.35), (.95, 1.0, 1.25), .62, wide=.95)


@label("twig_bamboo", 170, 190, 1.8, 2, alpha=True)
def twig_bamboo(c, i):
    r = c.r
    P = pieces(13)
    for s in range(3):  # three side twigs, each ends in a fan of drooping leaves
        a0 = (-38, 4, 42)[s] + r.uniform(-6, 6)
        L = (105, 125, 100)[s]
        e = (85 + math.sin(math.radians(a0)) * L * .6, 186 - math.cos(math.radians(a0)) * L * .9)
        stalk(c, [(85, 188), ((85 + e[0]) / 2 + 3, (188 + e[1]) / 2), e], 1.8, .8, "#93934a")
        for j in range(7):
            t = .35 + .65 * j / 6
            q = (85 + (e[0] - 85) * t, 188 + (e[1] - 188) * t)
            b = a0 + (1 if j % 2 else -1) * r.uniform(28, 78) * (1.15 - .5 * t) if j < 6 else a0 + r.uniform(-15, 15)
            leafed(c, P[(1, 3, 1)[j % 3]].rotate(180), *q, r.uniform(52, 74), b, r.uniform(.8, 1.15), (1.0, 1.02, .8), .1, wide=.8)


@label("fern", 130, 340, 1.6, 2, alpha=True)
def fern(c, i):
    r = c.r
    P = pieces(13)
    x = lambda t: 65 + 7 * math.sin(t * 2.5 + i * 2)
    y = lambda t: 336 - 322 * t
    n = 30
    for j in range(n):
        t = .1 + .88 * j / (n - 1)
        L = 60 * math.sin(math.pi * min(1, (t * .93 + .07)) ** .72) ** .8 + 3
        for s in (-1, 1):
            leafed(c, P[(1, 3)[j % 2]].rotate(180), x(t), y(t), L * r.uniform(.92, 1.06), s * (74 - 26 * t) + r.uniform(-5, 5), r.uniform(.78, 1.05), (.85, 1.02, .7), .05, wide=.78 if L > 20 else 1.1)
    stalk(c, [(x(t), y(t)) for t in np.linspace(0, .97, 16)], 2.2, .7, "#7d8a45")


@label("lavender", 24, 150, 3, 2, alpha=True)
def lavender(c, i):
    r = c.r
    stalk(c, [(12, 150), (12 + r.uniform(-1, 1), 90), (12, 30)], 1.1, .8, "#8c9c78")
    for w in range(11 if i == 0 else 8):
        y = (62 if w else 80) - 5.2 * w
        n = 9 if w else 6
        for j in range(n):
            a = (j + .5) / n * 2 - 1 + r.uniform(-.08, .08)
            x, k = 12 + a * 6.2 * (1 - .05 * w), .62 + .38 * (1 - abs(a)) + r.uniform(-.1, .1)
            c.oval(x, y + r.uniform(-1, 1), 1.9, 2.9, tuple(int(v * k) for v in (104, 86, 158)))
            if r.random() < .5:
                c.oval(x + r.uniform(-1, 1), y - 1.6 + r.uniform(-1, 1), 1.5, 1.5, tuple(int(v * k) for v in (172, 146, 220)))


# ------------------------------------------------------------------ bins
BINS = [("LANDFILL", "#2b2c2e", ["wrappers + film", "broken toys", "diapers", "pet waste", "sad bagels"]), ("RECYCLING", "#1f5fa8", ["bottles + cans", "paper", "clean cardboard", "jars", "NO bags"]),
        ("COMPOST", "#2f7a3a", ["food scraps", "soiled paper", "plants", "coffee filters", "NO glass"])]


@label("cart", 300, 170, 1.7, 3)
def cart(c, i):
    """the lid's sticker: what goes in"""
    n, col, t = BINS[i]
    c.rect(0, 0, c.w, c.h, "#f0efe9")
    c.rect(0, 0, c.w, 40, col)
    c.text(12, 21, n, "ArchivoBlack", 27, "#f7f6f0", "lm")
    c.text(288, 21, "bayhaul.example", "BarlowCondensed-Medium", 11, "#f7f6f0", "rm")
    for j, w in enumerate(t):
        x = 12 + j * 56.5
        c.rect(x, 50, 50, 62, "#ffffff", col, 1.1, 4)
        if i == 1 and j < 2 or i == 0 and j == 4:
            c.rect(x + 18, 66, 14, 38, col, r=4), c.rect(x + 21.5, 56, 7, 12, col, r=2)
        elif j == 1:
            c.oval(x + 25, 84, 16, 16, col), c.oval(x + 25, 84, 7, 7, "#fff")
        elif j == 2:
            c.rect(x + 9, 66, 32, 34, col, r=2), c.line([(x + 9, 76), (x + 41, 76)], "#fff", 1.5)
        elif j == 3:
            c.poly([(x + 25, 56), (x + 42, 100), (x + 8, 100)], col)
        else:
            c.oval(x + 25, 80, 17, 12, col), c.rect(x + 23, 88, 4, 18, col)
        c.text(x + 25, 121, w, "BarlowCondensed-Bold", 9.4, "#1b1b1b", "mm", 53)
        if w.startswith("NO"):
            c.line([(x + 6, 106), (x + 44, 56)], "#c8281e", 3)
    c.text(12, 145, "SET OUT AFTER 6 PM · WHEELS TO THE KERB · LID CLOSED, PLEASE", "BarlowCondensed-Bold", 11, col, "lm")
    c.text(12, 159, "Questions? 555-0148. Raccoons need not apply.", "BarlowCondensed-Medium", 9, "#444", "lm")
    aged(c, .2, .4)


@label("cartstamp", 260, 120, 1.5, 3, alpha=True)
def cartstamp(c, i):
    """hot stamped in white on the front"""
    c.text(130, 32, BINS[i][0], "ArchivoBlack", 34, "#e9e8e2", "mm", 250)
    c.text(130, 70, "BAYHAUL", "Righteous", 38, "#e9e8e2", "mm", 220)
    c.text(130, 102, f"NO. {48211 + i * 9377}  ·  64 GAL", "ShareTechMono", 15, "#e9e8e2", "mm")
    eaten(c, .3, 60)


@label("addr", 200, 80, 1.3, 6, alpha=True)
def addr(c, i):
    """painted or written on a bin by its owner"""
    t = ("1138", "742 B", "55", "1907 #3", "2216", "830")[i]
    c.hand(100, 42, t, ("PermanentMarker", "CaveatBrush", "SedgwickAveDisplay", "PermanentMarker", "RockSalt", "CaveatBrush")[i], (64, 62, 72, 50, 44, 66)[i], "#ecebe4", c.r.uniform(-5, 5), fit=190, passes=2)
    eaten(c, .26, 50)


# ------------------------------------------------------------------ on walls
@label("names", 60, 110, 3.2, 4)
def names(c, i):
    c.rect(0, 0, c.w, c.h, ("#e9e4d6", "#1d1e20", "#f2f0ea", "#c9c2b0")[i])
    r = c.r
    for j in range(5):
        y = 4 + j * 21
        c.rect(3, y, 54, 18, ("#fbfaf4", "#2b2d30", "#ffffff", "#f3efdf")[i], "#8a8578", .4, 1)
        s = NAMES[(i * 3 + j) % len(NAMES)].replace("Dr. ", "")
        if i == 1:
            c.text(6, y + 9, f"{j + 1:02d}  {s.upper()}", "ShareTechMono", 5.4, "#dfe6ea", "lm", 48)
        elif j % 2 == 0:
            c.hand(30, y + 9, s, "Kalam-Bold", 8.5, "#1c2f8a", r.uniform(-2, 2), fit=50)
        else:
            c.text(30, y + 9, s, "CourierPrime-Bold", 6.4, "#26241f", "mm", 50)
    aged(c, .2, .15)


@label("wsign", 300, 220, 1.7, 8)
def wsign(c, i):
    """enamelled and screen-printed metal signs"""
    bg, fg = [("#f3f2ec", "#c4201a"), ("#f3f2ec", "#c4201a"), ("#c4201a", "#f7f5ee"), ("#f3c81f", "#141414"), ("#f3f2ec", "#1b4d8a"), ("#f3f2ec", "#1f6a3a"), ("#1b1c1e", "#f0eee6"), ("#f3f2ec", "#141414")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.rect(6, 6, 288, 208, None, fg, 2.4, 9)
    t = [[("NO PARKING", 52), ("DRIVEWAY IN USE", 26), ("24 HOURS · YES, NOW TOO", 15)], [("TOW-AWAY", 54), ("NO STOPPING ANY TIME", 24), ("555-0133 · CASH ONLY", 16)], [("DO NOT", 50), ("BLOCK GARAGE", 40), ("not even for a minute", 20)],
         [("CAUTION", 54), ("LOW PIPE", 40), ("ask Dennis", 18)], [("SMILE", 60), ("CAMERAS ON SITE", 28), ("(they are lonely)", 18)], [("PLEASE", 34), ("CLEAN UP AFTER", 32), ("YOUR DOG", 50)],
         [("DELIVERIES", 44), ("RING TWICE, WAIT ONCE", 22), ("REAR ENTRANCE", 24)], [("NO SOLICITING", 36), ("NO FLYERS", 36), ("menus negotiable", 20)]][i]
    f = ("Anton", "BebasNeue", "AlfaSlabOne", "ArchivoBlack", "Staatliches", "Oswald", "BarlowCondensed-Bold", "Anton")[i]
    y = 0
    H = sum(s for _, s in t) * 1.25
    y = 110 - H / 2
    for w, s in t:
        y += s * .62
        c.text(150, y, w, f if s > 21 else "BarlowCondensed-Bold", s, fg, "mm", 264)
        y += s * .63
    for x in (14, 286):
        c.oval(x, 110, 2.6, 2.6, "#77746c")
    aged(c, .22, .35)


@label("alarm", 220, 190, 1.7, 3)
def alarm(c, i):
    n, s, bg, fg = [("HEDGEHOG", "ALARM CO.", "#e9e7df", "#1f4f9a"), ("NIGHTJAR", "SECURITY", "#1c4e8c", "#f5d33a"), ("SENTINEL & DAUGHTER", "SINCE 1961", "#a8231f", "#f3ead2")][i]
    c.rect(0, 0, c.w, c.h, bg)
    if i == 0:
        c.oval(110, 66, 40, 28, fg)
        for q in range(9):
            a = math.pi * (1.05 + q * .11)
            c.poly([(110 + 36 * math.cos(a - .08), 66 + 24 * math.sin(a - .08)), (110 + 56 * math.cos(a), 66 + 42 * math.sin(a)), (110 + 36 * math.cos(a + .08), 66 + 24 * math.sin(a + .08))], fg)
        c.oval(82, 66, 3.5, 3.5, bg)
    elif i == 1:
        c.poly([(110, 18), (160, 36), (150, 90), (110, 112), (70, 90), (60, 36)], fg)
        c.text(110, 62, "N", "AbrilFatface", 62, bg, "mm")
    else:
        c.oval(110, 62, 42, 42, None, fg, 4)
        c.text(110, 62, "S&D", "DMSerifDisplay", 32, fg, "mm")
    c.text(110, 134, n, ("ArchivoBlack", "Righteous", "Oswald")[i], 26, fg, "mm", 204)
    c.text(110, 164, s, "BarlowCondensed-Bold", 18, fg, "mm")
    aged(c, .28, .3, 0, .4)


@label("dial", 90, 90, 3, 3)
def dial(c, i):
    """meter faces"""
    c.rect(0, 0, c.w, c.h, ("#e4e3dc", "#d8d9d6", "#efece2")[i])
    if i == 0:  # a digital one
        c.rect(18, 20, 54, 22, "#9aa38c", "#33352f", .8, 1)
        c.text(45, 31.5, "048213", "ShareTechMono", 17, "#20241c", "mm")
    else:  # four clock dials
        for q in range(4 if i == 1 else 5):
            x = 45 + (q - (1.5 if i == 1 else 2)) * (18 if i == 1 else 15)
            c.oval(x, 32, 7.6, 7.6, "#fbfaf5", "#33352f", .5)
            for a in range(10):
                t = a / 10 * 6.283
                c.line([(x + 6 * math.sin(t), 32 - 6 * math.cos(t)), (x + 7.4 * math.sin(t), 32 - 7.4 * math.cos(t))], "#222", .4)
            t = c.r.uniform(0, 6.28)
            c.line([(x, 32), (x + 5.4 * math.sin(t), 32 - 5.4 * math.cos(t))], "#111", .8)
    c.text(45, 50, "KILOWATT HOURS" if i < 2 else "CUBIC FEET", "BarlowCondensed-Bold", 5.6, "#222", "mm")
    c.text(45, 58, ("TIDEWATER GAS & POWER", "TIDEWATER GAS & POWER", "HALYARD METER WORKS")[i], "BarlowCondensed-Medium", 4.6, "#222", "mm")
    c.bars(22, 64, 46, 9, "#1a1a1a", 60)
    c.text(45, 78, f"CL200 240V 3W  {c.r.integers(1e8, 9e8)}", "IBMPlexMono-Medium", 3.4, "#222", "mm")
    aged(c, .12, .08)


@label("fdc", 200, 200, 1.6, 3)
def fdc(c, i):
    c.rect(0, 0, c.w, c.h, ("#b3231d", "#b08a4a", "#b3231d")[i])
    fg = ("#f4f1e8", "#2a1d0e", "#f4f1e8")[i]
    c.oval(100, 100, 93, 93, None, fg, 3)
    for j, (w, s) in enumerate([(("AUTO", 34), ("SPRINKLER", 28), ("DEPT. CONN.", 16)), (("STAND", 36), ("PIPE", 36), ("FLOORS 1-4", 14)), (("FIRE", 40), ("ALARM", 34), ("WHEN BELL RINGS CALL 911", 11))][i]):
        c.text(100, (58, 100, 138)[j], w, "Oswald" if i != 1 else "Rye", s, fg, "mm", 160)
    aged(c, .3, .4)


@label("maker", 160, 60, 2, 6)
def maker(c, i):
    """rating plates and makers' badges"""
    n, bg, fg = [("NORTHWIND", "#c9cbca", "#1c4f7a"), ("Polarbear", "#e9e7e0", "#b3231d"), ("GULLWING HVAC", "#1f2a36", "#e9e7e0"), ("ACME-ISH AIR", "#c9cbca", "#1b1b1b"), ("Saturnine", "#b9bcbb", "#22384f"), ("HALYARD", "#2a2b2d", "#d6b25a")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.text(8, 18, n, ("ArchivoBlack", "Lobster", "Oswald", "Staatliches", "Righteous", "Limelight")[i], 22, fg, "lm", 144)
    c.line([(8, 33), (152, 33)], fg, .8)
    c.paras(8, 38, 100, 4, 1.8, 4.2, fg)
    c.bars(116, 38, 36, 14, fg, 40)
    aged(c, .2, .3)


@label("flag", 900, 580, .62, 5)
def flag(c, i):
    if i == 0:  # pride
        for j, k in enumerate(("#d3222a", "#ee7a1c", "#f4d21f", "#1f8a3c", "#224fa6", "#6e2a86")):
            c.rect(0, j * 580 / 6, 900, 580 / 6 + 1, k)
    elif i == 1:  # the neighbourhood team
        c.rect(0, 0, 900, 580, "#e8641b")
        c.text(450, 210, "GO", "Shrikhand", 170, "#f6efe0", "mm")
        c.text(450, 400, "FOGHORNS", "ArchivoBlack", 130, "#1a1a1c", "mm", 820)
    elif i == 2:  # nautical
        c.rect(0, 0, 900, 580, "#f1eee4")
        for x, y in ((0, 0), (450, 290)):
            c.rect(x, y, 450, 290, "#1f4f8f")
    elif i == 3:  # open
        c.rect(0, 0, 900, 580, "#1f5fa8")
        c.rect(0, 0, 900, 90, "#d3222a"), c.rect(0, 490, 900, 90, "#d3222a")
        c.text(450, 290, "OPEN", "AlfaSlabOne", 270, "#f6f3ea", "mm", 800)
    else:  # poppies
        c.rect(0, 0, 900, 580, "#dfe6d8")
        for q in range(7):
            x, y = 120 + q * 112, 190 + (q % 3) * 90
            c.line([(x, y), (x + 14, 580)], "#4e7a3a", 10)
            for a in range(4):
                c.oval(x + 34 * math.cos(a * 1.57 + .7), y + 30 * math.sin(a * 1.57 + .7), 44, 40, "#ee7d1a")
            c.oval(x, y, 14, 14, "#7a3a10")
    aged(c, .15, .05, 3)


@label("plaque", 300, 220, 1.7, 2)
def plaque(c, i):
    """cast bronze: raised letters rubbed bright on a dark ground"""
    c.rect(0, 0, c.w, c.h, "#4a3a26")
    c.rect(7, 7, 286, 206, None, "#b08d55", 3, 3)
    t = [("THE FENNEL HOUSE", 25), ("BUILT 1894", 20), ("Survived the fire of 1906", 14), ("and three remodels", 14), ("MISSION HERITAGE SOCIETY", 11)] if i == 0 else [("ON THIS SITE", 21), ("IN 1897", 26), ("NOTHING HAPPENED", 27), ("but the fog was", 15), ("exceptional", 15)]
    for j, (w, s) in enumerate(t):
        c.text(150, 42 + j * 35, w, "DMSerifDisplay" if s > 15 else "PlayfairDisplay", s, "#c9a468", "mm", 268)
    aged(c, .35, .3)


@label("solar", 990, 1650, .62)
def solar(c, i):
    """monocrystalline half cells: nearly black, clipped corners, hair-thin silver fingers and seams"""
    c.rect(0, 0, c.w, c.h, "#a4a9ac")
    r = c.r
    for a in range(6):
        for b in range(20):
            x, y, k = 13 + a * 161.5, 15 + b * 80 + (14 if b > 9 else 0), r.uniform(.8, 1.25)
            t = 9 if b % 2 == 0 else 0
            c.poly([(x + t, y), (x + 158 - t, y), (x + 158, y + t), (x + 158, y + 77 - 9 + t), (x + 149 + t, y + 77), (x + 9 - t, y + 77), (x, y + 68 + t), (x, y + t)], tuple(int(v * k) for v in (11, 13, 19)))
            for q in range(9):
                c.line([(x + 158 * (q + .5) / 9, y), (x + 158 * (q + .5) / 9, y + 77)], "#3f464e", .9)
    aged(c, .1, .02)


@label("receipt", 72, 150, 2.3, 2)
def receipt(c, i):
    c.rect(0, 0, c.w, c.h, "#f6f5f0")
    c.text(36, 12, ("SPROUT & SONS", "FENNEL ST MARKET")[i], "BarlowCondensed-Bold", 9.5, "#222", "mm", 64)
    c.text(36, 20, "555-0172 · est. a while ago", "BarlowCondensed-Medium", 4.6, "#222", "mm")
    t = [("SOURDOUGH", 7.5), ("LEEKS 3", 4.2), ("OAT MILK", 5.99), ("LEMONS 6", 3), ("KALE (SORRY)", 3.49), ("RED WINE", 13), ("CHOCOLATE", 4.5)] if i == 0 else [("TOMATOES", 6.1), ("BASIL", 2.99), ("SPAGHETTI", 2.49), ("PARMESAN", 11.8), ("GARLIC", 1), ("ICE CREAM", 7.99)]
    for j, (a, b) in enumerate(t):
        c.text(6, 31 + j * 8, a, "IBMPlexMono-Medium", 5.2, "#333", "lm"), c.text(66, 31 + j * 8, f"{b:.2f}", "IBMPlexMono-Medium", 5.2, "#333", "rm")
    y = 34 + len(t) * 8
    c.line([(6, y), (66, y)], "#333", .4)
    c.text(6, y + 7, "TOTAL", "IBMPlexMono-Medium", 7, "#222", "lm"), c.text(66, y + 7, f"{sum(b for _, b in t):.2f}", "IBMPlexMono-Medium", 7, "#222", "rm")
    c.text(36, y + 18, "THANK YOU, COME BACK", "IBMPlexMono-Medium", 4.4, "#333", "mm")
    c.bars(14, y + 24, 44, 14, "#222", 60)
    aged(c, .06, .04, 2)


@label("menu", 210, 300, 1.9, 3)
def menu(c, i):
    n, sub, f, bg, fg = [("Fig & Anchor", "SUPPER · WED-SUN", "PlayfairDisplay", "#f4efe2", "#2a241d"), ("NOODLE DEPT.", "hand pulled, lightly judged", "Righteous", "#fbf7ec", "#a8281e"), ("Osteria Pigeon", "cucina, more or less", "Lobster", "#f6f2e8", "#23443a")][i]
    c.rect(0, 0, c.w, c.h, bg)
    c.rect(8, 8, 194, 284, None, fg, .8)
    c.text(105, 34, n, f, 24, fg, "mm", 176)
    c.text(105, 52, sub, "BarlowCondensed-Medium", 8, fg, "mm")
    t = [[("Burnt leeks, romesco", 14), ("Dungeness on toast", 21), ("Chicories, anchovy, egg", 16), ("Half a chicken, all the lemon", 29), ("Halibut, brown butter", 34), ("Beans that took two days", 18), ("Olive oil cake", 11)],
         [("Cumin lamb biang", 17), ("Dan dan, very", 15), ("Tomato egg", 13), ("Cold sesame", 12), ("Smashed cucumber", 8), ("Chili wontons", 12), ("Extra noodle", 3)],
         [("Focaccia", 6), ("Cacio e pepe", 19), ("Ragu della nonna (not ours)", 23), ("Rapini", 11), ("Branzino", 32), ("Tiramisu", 12), ("Amaro, any", 10)]][i]
    for j, (a, b) in enumerate(t):
        y = 76 + j * 27
        c.text(20, y, a, "PlayfairDisplay" if i != 1 else "Oswald", 10.5, fg, "lm", 150)
        c.text(190, y, str(b), "PlayfairDisplay" if i != 1 else "Oswald", 10.5, fg, "rm")
        c.text(20, y + 10, "with " + ("herbs", "vinegar", "breadcrumbs", "salt, mostly", "a small salad", "chili crisp", "whatever is ripe")[(j + i * 2) % 7], "BarlowCondensed-Medium", 6.4, "#6a6258", "lm")
    c.text(105, 272, "a 5% fee keeps the lights on", "BarlowCondensed-Medium", 6, "#6a6258", "mm")
    aged(c, .1, .05)


# ------------------------------------------------------------------ on the pavement
@label("spray", 620, 420, .8, 5, alpha=True)
def spray(c, i):
    """marks of the utility locators"""
    col, t = [("#1c62c4", "W"), ("#cf2a24", "E"), ("#e46a17", "COMM"), ("#e2b714", "GAS"), ("#e9e7df", "OK")][i]
    r = c.r
    im = Image.new("L", c.im.size, 0)
    d, k = ImageDraw.Draw(im), c.k

    def ln(P, w=15):
        P = [(x * k + r.normal(0, 1.5 * k), y * k + r.normal(0, 1.5 * k)) for x, y in P]
        d.line(P, 255, int(w * k), joint="curve")
        for p in (P[0], P[-1]):
            d.ellipse((p[0] - w * k / 2, p[1] - w * k / 2, p[0] + w * k / 2, p[1] + w * k / 2), fill=255)
    if i == 4:
        ln([(120, 330), (300, 330), (300, 130), (120, 130), (120, 330)]), ln([(120, 330), (300, 130)])
    else:
        ln([(30, 330 - i * 8), (590, 320)])
        ln([(530, 285), (592, 320), (530, 358)]) if i % 2 == 0 else (ln([(30, 290), (30, 372)]), ln([(590, 282), (590, 364)]))
    f = font("PermanentMarker", 170 * k)
    b = d.textbbox((0, 0), t, font=f)
    z = min(1, 420 * k / (b[2] - b[0]))
    f = font("PermanentMarker", 170 * k * z)
    d.text(((420 if i == 4 else 300) * k, 160 * k), t, 255, font=f, anchor="mm")
    m = ndimage.gaussian_filter(np.asarray(im, np.float32) / 255, 3.2 * k)
    h, w = m.shape
    n = noise((h, w), 700 + i, 150) * .6 + noise((h, w), 720 + i, 30) * .4
    a = np.clip((m * 1.5 - .3 - n * .75) * 6, 0, 1)
    rgb = np.array(Image.new("RGB", (1, 1), col).getpixel((0, 0)), np.float32) * (.85 + .3 * n[..., None])
    c.im = Image.fromarray(np.clip(np.dstack([rgb, a * 255]), 0, 255).astype(np.uint8), "RGBA")


@label("cstamp", 420, 150, 1.4, 14, alpha=True)
def cstamp(c, i):
    """a paving contractor's stamp, or what a finger, a paw or a leaf left in wet cement: grooves full of dirt"""
    k = (58, 52, 45, 255)
    if i < 9:
        a, b = [("L. VANZETTI & SONS", "1926"), ("BAY PAVING CO.", "MAKERS · 1938"), ("FOLEY BROS", "CEMENT WORK 1911"), ("T. OKSANEN", "CONTRACTOR · S.F."), ("MARDIKIAN CONCRETE", "LIC. 118-C  1964"), ("P. DELUCCHI CO.", "ARTIFICIAL STONE 1907"),
                ("GOLDEN HILL PAVING", "1949"), ("H. LINDQVIST & CO.", "SIDEWALKS  1931"), ("CASTELLAN BROS INC", "2014")][i]
        if i in (0, 5):
            c.oval(210, 75, 200, 68, None, k, 4)
        elif i in (2, 6):
            c.rect(8, 8, 404, 134, None, k, 4)
        elif i == 3:
            c.line([(20, 75), (70, 12), (350, 12), (400, 75), (350, 138), (70, 138), (20, 75)], k, 4)
        elif i == 7:
            c.oval(210, 75, 200, 68, None, k, 3.5), c.oval(210, 75, 186, 56, None, k, 2)
        c.text(210, 56, a, ("Oswald", "BarlowCondensed-Bold", "Rye", "Oswald", "BarlowCondensed-Bold", "Rye", "Oswald", "BarlowCondensed-Bold", "BarlowCondensed-Bold")[i], 38, k, "mm", 330 if i != 7 else 300)
        c.text(210, 104, b, "BarlowCondensed-Bold", 28, k, "mm", 300 if i != 7 else 250)
        return eaten(c, .32, 50)
    r = c.r
    if i == 9:
        c.text(140, 76, "TITO", "GochiHand", 84, k, "mm", 200), c.text(330, 76, "LUZ", "GochiHand", 84, k, "mm", 130), c.line([(232, 76), (262, 76)], k, 8), c.line([(247, 61), (247, 91)], k, 8)
    elif i == 10:                                                                 # a dog went across
        for n in range(4):
            x, y = 52 + n * 104 + r.uniform(-6, 6), (48, 100)[n % 2] + r.uniform(-5, 5)
            c.oval(x, y, 13, 11, k)
            for q in range(4):
                c.oval(x + 19 - abs(q - 1.5) * 7, y + (q - 1.5) * 10.5, 7, 4.6, k)
    elif i == 11:
        c.text(210, 76, "ROSA 9/88", "GochiHand", 92, k, "mm", 380)
    elif i == 12:                                                                 # leaves of a plane tree that fell on it
        for x, y, s, w in ((120, 76, 60, .3), (300, 80, 46, 2.1)):
            P = []
            for q in range(40):
                f = q / 40 * 2 * math.pi
                R = s * (.45 + .5 * abs(math.cos(f * 2.5)) ** 1.5) * (.35 if abs(f - math.pi) < .2 else 1)
                P.append((x + R * math.cos(f + w), y + R * math.sin(f + w)))
            c.poly(P, (58, 52, 45, 150)), c.line([(x, y), (x - s * 1.15 * math.cos(w), y - s * 1.15 * math.sin(w))], k, 3.5)
            for f in (-1.25, -.62, 0, .62, 1.25):
                c.line([(x, y), (x + s * .85 * math.cos(f + w), y + s * .85 * math.sin(f + w))], k, 2.2)
    else:                                                                         # a heart
        P = [(210 + 78 * math.sin(f) ** 3, 72 - 4.4 * (13 * math.cos(f) - 5 * math.cos(2 * f) - 2 * math.cos(3 * f) - math.cos(4 * f))) for f in np.linspace(0, 2 * math.pi, 60)]
        c.line(P, k, 8), c.text(210, 66, "M+J", "GochiHand", 46, k, "mm", 105)
    eaten(c, .24, 40)


# ------------------------------------------------------------------ magazines: invented ones, their covers are pictures of this city and of things out of this library
MAG = [("TIDE", "ArchivoBlack", "s0", "#f4f1e8", ["The long view", "Six parks before noon", "Fog, explained"]), ("Corner", "PlayfairDisplay", "s1", "#f4f1e8", ["Kiosks we love", "Tulips in winter", "A street a day"]),
       ("SOIL", "ArchivoBlack", "s2", "#22301f", ["Hollyhocks, at last", "Compost for cynics", "The lazy border"]), ("GRID", "Oswald", "s3", "#f6d23a", ["Under the brick ring", "Who paints the lines?", "87 lids, ranked"]),
       ("Spoke", "Syne", "q0", "#1f4f5a", ["Baskets are back", "Hills: a love story", "True your own wheel"]), ("MRROW", "ArchivoBlack", "q1", "#f0e4c8", ["He sat there all day", "Window sills, tested", "Naps"]),
       ("good dog", "Fredoka", "q2", "#ffffff", ["Tied up outside", "The 40 best corners", "Is it a stick?"]), ("Allotment", "PlayfairDisplay", "q3", "#f6e6a0", ["Taller than you", "Seeds to swap", "Soup from the plot"]),
       ("CREMA", "Oswald", "q4", "#f3e7d3", ["Pull it yourself", "Cups on top: why", "The quiet cafe"]), ("spike", "Syne", "q5", "#f7f3ea", ["Water less", "In bloom, once", "Pots with feet"]),
       ("PATIO", "ArchivoBlack", "q6", "#f4f1e8", ["Paint what you have", "Sit down", "A deck in a day"]), ("Zest", "PlayfairDisplay", "q7", "#f2d23c", ["Lemons from the yard", "Marmalade weekend", "Eleven salads"])]


@label("cover", 210, 275, .8, 12)
def cover(c, i):
    n, f, pic, fg, ls = MAG[i]
    im = Image.open(RAW / f"items/covers/{pic}.jpg").convert("RGB")
    im = im.crop((0, 30, 420, 540)) if pic[0] == "q" else im                               # without the caption of the test picture
    q = c.im.height / c.im.width
    w, h = im.size
    im = im.crop((0, 0, w, int(w * q))) if h > w * q else im.crop((int((w - h / q) / 2), 0, int((w + h / q) / 2), h))
    c.im.paste(im.resize(c.im.size, Image.LANCZOS), (0, 0))
    c.d = ImageDraw.Draw(c.im)
    c.text(105, 33, n, f, 52, fg, "mm", 192)
    c.text(12, 64, f"no. {41 + i * 13}   $" + ["9", "12", "8", "14"][i % 4], "Inter", 7, fg)
    left = i % 2 == 0
    for j, l in enumerate(ls):
        y = 268 - (len(ls) - j) * (17 if j else 19)
        c.text(12 if left else 198, y, l, "Oswald" if j == 0 else "Inter", 15 if j == 0 else 9.5, fg if j == 0 else "#ffffff" if fg != "#22301f" else fg, "la" if left else "ra", 150)
    if i % 3 != 1:
        c.rect(158 if left else 12, 238, 40, 26, "#ffffff"), c.bars(161 if left else 15, 241, 34, 17)
    c.rect(0, 0, 2.2, 275, "#ffffff30")


# ------------------------------------------------------------------ a coat
@label("hair", 60, 100, .85, 2, alpha=True)
def hair(c, i):
    """a lock of hair, root at the bottom: straight, or in waves; white, the coat gives it its colour"""
    r = c.r
    for q in range(40):
        x = 30 + 24 * r.uniform(-1, 1)
        s = abs(x - 30) / 24
        low, top, lean = 100 - (6 + 34 * s) * r.uniform(.2, 1), 4 + 40 * s + 34 * r.random() ** 1.6, r.normal(0, 8)      # a lens: no straight edge where it grows out
        g, wd, ph = r.uniform(.80, 1), r.uniform(2.0, 3.2), r.uniform(0, 6.3)
        P = [(x + lean * t ** 1.6 - (x - 30) * .35 * t ** 2 + ((5.5 * math.sin(t * 9 + ph)) if i else 1.2 * math.sin(t * 3 + ph)) * t, low - (low - top) * t) for t in np.linspace(0, 1, 15)]
        for (a, b), (e, t) in zip(zip(P, P[1:]), enumerate(np.linspace(0, 1, 14))):
            v = int(255 * g * (.86 + .14 * t))
            c.line([a, b], (v, v, v, 255), max(.55, wd * (1 - t ** 2.2) * min(1, .35 + 3 * t)))


@label("pelt", 100, 110, 1.9, 3, alpha=True)
def pelt(c, i):
    """a piece of a coat with ragged edges, roots at the bottom: long hair in pointed locks, curls, short hair; white, the coat gives it its colour"""
    r = c.r
    many, long, thick = [(1700, (44, 80), .62), (1700, (44, 76), .62), (4200, (9, 16), .60)][i]
    tips = np.sort(r.uniform(2, 98, 15 if i == 0 else 11))
    tone, reach = r.uniform(.74, 1, len(tips)), r.uniform(.72, 1.05, len(tips))
    H = []
    for q in range(many):
        x = r.uniform(5, 95)
        edge = min(1, min(x, 100 - x) / 22)                                             # an oval outline
        root = (108 - 26 * (1 - edge) * r.random()) - (30 if i < 2 else 92) * r.random() ** (1.3 if i < 2 else 1)
        if i == 2 and ((x - 50) / 46) ** 2 + ((root - 60) / 50) ** 2 > 1 + .15 * r.normal():
            continue
        H.append((root, x, r.uniform(*long) * (.45 + .55 * edge) if i < 2 else r.uniform(*long), r.random(), r.uniform(0, 6.3), r.normal()))
    for root, x, L, g, ph, lean in sorted(H):                                          # what grows further ahead lies on top of what comes behind it
        j = int(np.argmin(np.abs(tips - x)))
        pull = (tips[j] - x) * (.75 if i == 0 else .5 if i == 1 else 0)
        L = min(L * (reach[j] if i < 2 else 1), root - 1)
        P = []
        for t in np.linspace(0, 1, 13 if i < 2 else 4):
            wave = (3.4 * math.sin(t * 11 + j * 1.7 + .5 * lean) if i == 1 else .8 * math.sin(t * 3 + ph)) * min(1, t * 3)
            P.append((x + pull * t ** 1.6 + lean * (1.6 if i < 2 else 1.4) * t + wave, root - L * t))
        lit = (tone[j] if i < 2 else .94) * (.86 + .14 * g)
        for n, (a, b) in enumerate(zip(P, P[1:])):
            t = (n + .5) / (len(P) - 1)
            v = lit * ((.50 + .50 * min(1, t * 1.7)) if i < 2 else (.74 + .26 * t))
            if i == 1:
                v *= .86 + .14 * math.cos(t * 11 + j * 1.7)
            v = int(255 * min(1, v))
            c.line([a, b], (v, v, v, 255), max(.34, thick * (1 - t ** 3 * .7)))


# ------------------------------------------------------------------ wire nets
@label("chainlink", 400, 400, 1.3, alpha=True)
def chainlink(c, i):
    """woven wire, 50 mm diamonds; repeats at its edges"""
    a = np.zeros((c.im.height, c.im.width, 4), np.uint8)
    yy, xx = np.mgrid[0:c.im.height, 0:c.im.width] / c.k
    best, tone = np.full(xx.shape, 9.0), np.zeros(xx.shape)
    for s in (-1, 1):
        d = np.abs((xx + s * yy + 25) % 50 - 25) / 1.414
        over = np.sin((xx - s * yy) / 50 * math.pi * 2 + (0 if s > 0 else math.pi)) * .2
        n = d < best + over
        best, tone = np.where(n, d, best), np.where(n, 1 - (d / 2.4) ** 2 * .6 + s * .06, tone)
    a[..., :3] = np.clip(tone[..., None] * np.array([168, 171, 170]), 0, 255)
    a[..., 3] = np.where(best < 2.3, 255, 0)
    c.im = Image.fromarray(a, "RGBA")


@label("wiremesh", 400, 300, 1.4, alpha=True)
def wiremesh(c, i):
    for x in np.arange(0, 401, 25):
        c.line([(x, 0), (x, 300)], "#8f9293", 4.2), c.line([(x - .6, 0), (x - .6, 300)], "#d5d8d8", 1.4)
    for y in np.arange(0, 301, 50):
        c.line([(0, y), (400, y)], "#9da0a1", 4.6), c.line([(0, y - .8), (400, y - .8)], "#dcdfdf", 1.5)


@label("tape_caution", 480, 75, 1.4, 2)
def tape_caution(c, i):
    c.rect(0, 0, c.w, c.h, ("#f2c91c", "#c9281e")[i])
    for x in (0, 240):
        c.text(x + 120, 38, ("CAUTION", "DANGER")[i], "ArchivoBlack", 46, ("#141414", "#f4efe2")[i], "mm", 215)
    aged(c, .08, .06, 6)


# ------------------------------------------------------------------ posters and signs
@label("poster", 460, 610, .95, 6, alpha=True)
def poster(c, i):
    r = c.r
    c.rect(0, 0, c.w, c.h, ("#e9402c", "#f1ead6", "#1d2440", "#f3c6d4", "#101113", "#dfe7df")[i])
    if i == 0:
        for q in range(9, 0, -1):
            c.oval(230, 250, q * 24, q * 24, "#f6d23a" if q % 2 else "#e9402c")
        c.text(230, 80, "THE SOFTMAXES", "Bungee", 62, "#171717", "mm", 420)
        c.text(230, 520, "TWO NIGHTS · THE LANTERN ROOM", "BarlowCondensed-Bold", 34, "#171717", "mm", 420), c.text(230, 565, "with Dead Reckoning + Small Moon", "Inter", 19, "#171717", "mm", 400)
    elif i == 1:
        c.text(230, 110, "your calendar", "PlayfairDisplay", 66, "#1b1b1b", "mm", 420), c.text(230, 180, "has feelings now", "PlayfairDisplay", 66, "#1b1b1b", "mm", 420)
        c.oval(230, 350, 96, 96, "#e8641b"), c.oval(196, 330, 11, 15, "#1b1b1b"), c.oval(264, 330, 11, 15, "#1b1b1b"), c.line([(200, 392), (260, 392)], "#1b1b1b", 6)
        c.text(230, 530, "Dovetail AI", "Syne", 44, "#1b1b1b", "mm"), c.text(230, 572, "it noticed you moved the 4 pm again", "Inter", 17, "#444", "mm")
    elif i == 2:
        for _ in range(60):
            c.oval(r.uniform(0, 460), r.uniform(0, 380), *(2 * [r.uniform(.8, 2.4)]), "#f4efdc")
        c.oval(330, 130, 58, 58, "#f1e2a8")
        c.poly([(0, 400), (90, 300), (170, 360), (270, 250), (380, 350), (460, 290), (460, 430), (0, 430)], "#38507c")
        c.text(230, 460, "FOG CITY SHORTS", "Limelight", 56, "#f1e2a8", "mm", 420), c.text(230, 515, "a festival of very small films", "Inter", 22, "#f4efdc", "mm"), c.text(230, 565, "NOV 8 - 14 · THE ALMA THEATRE", "BarlowCondensed-Bold", 28, "#f1e2a8", "mm")
    elif i == 3:
        c.text(230, 96, "STOP", "ArchivoBlack", 130, "#1a1a1a", "mm", 420), c.text(230, 200, "HIRING", "ArchivoBlack", 104, "#1a1a1a", "mm", 420), c.text(230, 290, "YOURSELF", "ArchivoBlack", 80, "#1a1a1a", "mm", 420)
        c.rect(40, 350, 380, 150, "#1a1a1a"), c.text(230, 398, "agents that do the", "Inter", 30, "#f3c6d4", "mm"), c.text(230, 446, "second half of the job", "Inter", 30, "#f3c6d4", "mm", 350)
        c.text(230, 555, "halfstack.example", "IBMPlexMono-Medium", 28, "#1a1a1a", "mm")
    elif i == 4:
        for q in range(14):
            y = 60 + q * 24
            c.line([(x, y + 26 * math.sin(x / 40 + q * .5) * math.exp(-((x - 230) / 110) ** 2)) for x in range(30, 431, 8)], "#e8e4da", 2.2)
        c.text(230, 470, "LOW TIDE", "Syne", 78, "#e8e4da", "mm", 410), c.text(230, 530, "new record · out now", "Inter", 24, "#e8e4da", "mm"), c.text(230, 570, "GRAVEL PIT RECORDS", "BarlowCondensed-Bold", 20, "#9a968c", "mm")
    else:
        c.text(230, 74, "RENTERS'", "AlfaSlabOne", 74, "#1f4d38", "mm", 420), c.text(230, 150, "ASSEMBLY", "AlfaSlabOne", 74, "#1f4d38", "mm", 420)
        c.rect(60, 210, 340, 190, "#1f4d38")
        for x in range(4):
            for y in range(2):
                c.rect(84 + x * 78, 232 + y * 82, 54, 62, "#f1c84a" if (x + y) % 3 else "#dfe7df")
        c.text(230, 450, "THURSDAYS 7 PM", "Oswald", 48, "#1f4d38", "mm", 400), c.text(230, 505, "the library basement, bring a chair", "Inter", 22, "#1f4d38", "mm", 400), c.paras(60, 545, 340, 5, 3, 6, "#1f4d38")
    aged(c, .2, .2, 5, .3)
    torn(c, 7)


@label("lawn", 600, 450, .9, 5)
def lawn(c, i):
    c.rect(0, 0, c.w, c.h, ("#c8261e", "#f3f1ea", "#1c4a86", "#f3f1ea", "#f5dc3a")[i])
    if i == 0:
        c.text(300, 110, "FOR RENT", "ArchivoBlack", 116, "#f6f2e8", "mm", 540), c.rect(40, 190, 520, 4, "#f6f2e8"), c.text(300, 262, "1 BD  ·  1 BA  ·  NO PARKING", "BarlowCondensed-Bold", 48, "#f6f2e8", "mm", 520)
        c.rect(60, 320, 480, 90, "#f6f2e8"), c.hand(300, 365, "555-0148", "PermanentMarker", 74, "#151515", passes=2)
    elif i == 1:
        c.rect(0, 0, 600, 120, "#17605a"), c.text(300, 60, "TERN & HOLLOW REALTY", "Oswald", 56, "#f3f1ea", "mm", 540)
        c.text(300, 210, "FOR SALE", "PlayfairDisplay", 104, "#17605a", "mm", 520), c.text(300, 305, "Ingrid Solheim", "Inter", 40, "#222", "mm"), c.text(300, 370, "555-0162", "Oswald", 60, "#222", "mm")
    elif i == 2:
        c.text(300, 95, "YES ON", "ArchivoBlack", 84, "#f3f1ea", "mm"), c.text(300, 235, "PROP Q", "ArchivoBlack", 150, "#f4c73a", "mm", 540), c.text(300, 365, "BENCHES FOR EVERYONE", "BarlowCondensed-Bold", 54, "#f3f1ea", "mm", 520)
    elif i == 3:
        c.text(300, 110, "SLOW DOWN", "ArchivoBlack", 92, "#c8261e", "mm", 540), c.text(300, 230, "KIDS, CATS &", "ArchivoBlack", 64, "#1b1b1b", "mm", 500), c.text(300, 320, "DELIVERY ROBOTS", "ArchivoBlack", 64, "#1b1b1b", "mm", 540)
    else:
        c.hand(300, 110, "GARAGE SALE", "PermanentMarker", 104, "#141414", 2, fit=540, passes=2), c.hand(270, 230, "SAT + SUN", "PermanentMarker", 84, "#141414", -2, passes=2)
        c.line([(70, 360), (500, 345)], "#141414", 20), c.line([(430, 290), (512, 344), (436, 410)], "#141414", 20)
    aged(c, .16, .16, 1)


@label("tempsign", 300, 430, 1.1, 2)
def tempsign(c, i):
    c.rect(0, 0, c.w, c.h, "#f2efe6")
    c.oval(150, 100, 74, 74, None, "#c4231b", 15), c.text(150, 102, "P", "ArchivoBlack", 104, "#161616", "mm"), c.line([(98, 48), (202, 152)], "#c4231b", 14)
    c.text(150, 208, "TOW-AWAY", "ArchivoBlack", 46, "#c4231b", "mm", 270), c.text(150, 252, "NO STOPPING", "BarlowCondensed-Bold", 42, "#c4231b", "mm", 270)
    c.rect(20, 285, 260, 122, None, "#c4231b", 3)
    c.hand(150, 316, ("MON 7A - 6P", "SAT 8 - 5")[i], "PermanentMarker", 38, "#1c2f8a", 1, fit=240, passes=2), c.hand(150, 356, ("MOVING VAN", "FILMING")[i], "PermanentMarker", 36, "#1c2f8a", -1, fit=240, passes=2)
    c.paras(34, 384, 230, 3, 2.6, 6, "#444")
    aged(c, .16, .16, 3)


@label("wet", 240, 480, 1.1)
def wet(c, i):
    c.rect(0, 0, c.w, c.h, "#f0c41a")
    c.text(120, 50, "CAUTION", "ArchivoBlack", 40, "#1a1a1a", "mm", 210)
    c.poly([(120, 90), (218, 262), (22, 262)], "#1a1a1a"), c.poly([(120, 114), (198, 250), (42, 250)], "#f0c41a")
    c.oval(134, 146, 11, 11, "#1a1a1a"), c.line([(130, 160), (112, 196), (76, 214)], "#1a1a1a", 13), c.line([(112, 196), (150, 222), (166, 208)], "#1a1a1a", 11), c.line([(126, 168), (166, 170)], "#1a1a1a", 9), c.line([(124, 166), (92, 158)], "#1a1a1a", 9)
    c.text(120, 312, "WET FLOOR", "ArchivoBlack", 36, "#1a1a1a", "mm", 210), c.text(120, 362, "PISO MOJADO", "ArchivoBlack", 30, "#1a1a1a", "mm", 210)
    aged(c, .2, .35)


@label("newsbox", 400, 130, 1.1, 4)
def newsbox(c, i):
    n, bg, fg, f = [("The Fog Signal", "#f2efe6", "#14213a", "Limelight"), ("BAY WEEKLY", "#d8301f", "#f6f2e6", "ArchivoBlack"), ("El Tranvía", "#f3c52e", "#1a1a1a", "Lobster"), ("free listings!", "#1f7a5a", "#f6f2e6", "Fredoka")][i]
    c.rect(0, 0, c.w, c.h, bg), c.text(200, 58, n, f, 66, fg, "mm", 370), c.text(200, 108, ("daily · 2.00", "FREE · TAKE ONE · JUST ONE", "gratis cada jueves", "homes, jobs, a drum kit")[i], "Inter", 17, fg, "mm", 360)
    aged(c, .25, .35)


@label("library", 300, 90, 1.5)
def library(c, i):
    c.rect(0, 0, c.w, c.h, "#e9dfc6"), c.hand(150, 32, "Little Street Library", "CaveatBrush", 40, "#2a4a6a", passes=2, fit=280), c.hand(150, 68, "take one, leave one, no spoilers", "Kalam-Bold", 19, "#6a3a2a", fit=270)
    aged(c, .2, .25)


# ------------------------------------------------------------------ machines
@label("vend", 760, 1500, .62)
def vend(c, i):
    c.rect(0, 0, c.w, c.h, "#c7261f"), c.rect(0, 0, 760, 210, "#a11912"), c.text(380, 105, "THIRSTY?", "Chango", 110, "#f7e9c8", "mm", 700)
    c.rect(40, 250, 500, 1010, "#0d1216")
    cols = ["#d8a21c", "#2f6fae", "#3f8a4a", "#c9402e", "#8a4a9a", "#e8e2d4"]
    for y in range(5):
        c.rect(52, 268 + y * 198, 476, 172, "#1d262c")
        for x in range(6):
            k = cols[(x // 2 + y) % 6]
            X, Y = 60 + x * 78, 300 + y * 198
            c.rect(X, Y, 62, 138, k, r=9), c.rect(X + 8, Y, 9, 138, "#ffffff38"), c.oval(X + 31, Y + 62, 19, 19, "#f4efe2"), c.rect(X + 14, Y - 8, 34, 9, "#b9bcbd")
        c.rect(52, 268 + y * 198 + 172, 476, 13, "#b9bcbd")
        for x in range(6):
            c.text(91 + x * 78, 268 + y * 198 + 178, "2.75", "Inter", 13, "#222", "mm")
    c.rect(572, 300, 156, 460, "#24292d"), c.rect(592, 326, 116, 46, "#0c2417"), c.text(650, 349, "EXACT", "ShareTechMono", 26, "#58e08a", "mm")
    for y in range(4):
        for x in range(3):
            c.rect(596 + x * 38, 396 + y * 42, 30, 32, "#cfd1cf", r=4)
    c.rect(600, 590, 100, 60, "#0a0a0a"), c.rect(640, 690, 18, 44, "#c9cbca"), c.rect(60, 1310, 460, 120, "#15181a"), c.text(290, 1370, "PUSH", "Oswald", 44, "#8b8f91", "mm")
    c.rect(572, 860, 156, 220, "#f3f0e6"), c.text(650, 905, "out of", "Kalam-Bold", 34, "#1c2f8a", "mm"), c.text(650, 950, "the good", "Kalam-Bold", 34, "#1c2f8a", "mm"), c.text(650, 995, "one", "Kalam-Bold", 34, "#1c2f8a", "mm")
    aged(c, .12, .1)


@label("ice", 700, 260, .8)
def ice(c, i):
    c.rect(0, 0, c.w, c.h, "#1f63b0"), c.text(350, 128, "ICE", "ArchivoBlack", 220, "#f4f8fb", "mm", 600)
    for x in range(0, 700, 28):
        c.poly([(x, 0), (x + 28, 0), (x + 14, c.r.uniform(16, 60))], "#f4f8fb")
    aged(c, .2, .2)


@label("propane", 420, 200, 1.0)
def propane(c, i):
    c.rect(0, 0, c.w, c.h, "#f2efe6"), c.rect(0, 0, 420, 72, "#c4231b"), c.text(210, 38, "PROPANE", "ArchivoBlack", 60, "#f2efe6", "mm", 390), c.text(210, 108, "FLAMMABLE GAS", "BarlowCondensed-Bold", 42, "#1a1a1a", "mm"), c.text(210, 160, "NO SMOKING WITHIN 25 FT", "BarlowCondensed-Bold", 32, "#c4231b", "mm", 390)
    aged(c, .2, .25)


@label("potty", 320, 230, 1.1)
def potty(c, i):
    c.rect(0, 0, c.w, c.h, "#f2efe6"), c.text(160, 60, "Throne & Sons", "Lobster", 58, "#174a86", "mm", 300), c.text(160, 116, "PORTABLE RESTROOMS", "BarlowCondensed-Bold", 28, "#174a86", "mm", 290), c.text(160, 176, "555-0120", "ArchivoBlack", 50, "#c4231b", "mm")
    aged(c, .18, .25)


@label("panel_oven", 110, 260, 2, 2)
def panel_oven(c, i):
    c.rect(0, 0, c.w, c.h, ("#17181a", "#dcdad2")[i])
    fg = ("#d9d9d4", "#2a2a2a")[i]
    c.rect(12, 14, 86, 30, "#07130d"), c.text(55, 29, "12:00", "ShareTechMono", 24, "#46d07c", "mm")
    for y in range(6):
        for x in range(3):
            c.rect(12 + x * 30, 58 + y * 25, 26, 20, None, fg, .6, 2), c.text(25 + x * 30, 68 + y * 25, "POPCORN|DEFROST|REHEAT|1|2|3|4|5|6|7|8|9|TIMER|0|CLOCK|POWER|STOP|+30".split("|")[y * 3 + x], "Inter", 6 if y in (0, 4, 5) else 11, fg, "mm", 23)
    c.text(55, 234, "Popwell", "Righteous", 17, fg, "mm")
    aged(c, .2, .2)


@label("panel_wash", 600, 120, 1.0)
def panel_wash(c, i):
    c.rect(0, 0, c.w, c.h, "#d4d6d5"), c.text(20, 34, "Tumblewell", "Lobster", 32, "#1f4f8f", "lm"), c.text(20, 74, "HEAVY DUTY · 8 CYCLE", "BarlowCondensed-Bold", 17, "#333", "lm")
    for x, t in ((260, "WASH TEMP"), (380, "LOAD SIZE"), (520, "CYCLE")):
        c.text(x, 104, t, "BarlowCondensed-Bold", 13, "#333", "mm")
        for a in range(8):
            c.line([(x + 40 * math.cos(a * .6 + 3.6), 54 + 40 * math.sin(a * .6 + 3.6)), (x + 46 * math.cos(a * .6 + 3.6), 54 + 46 * math.sin(a * .6 + 3.6))], "#333", 1.4)
    aged(c, .2, .25)


@label("bot", 230, 90, 1.5, 2, alpha=True)
def bot(c, i):
    c.text(115, 36, ("trundle", "Mr. Toast")[i], ("Fredoka", "Lobster")[i], 52, ("#1b2a3a", "#c4402a")[i], "mm", 215), c.text(115, 74, ("i carry soup", "unit 0114 · please say hi")[i], "Inter", 15, ("#1b2a3a", "#c4402a")[i], "mm", 205)


@label("scoot", 420, 44, 1.5, 3)
def scoot(c, i):
    n, bg, fg = [("ZIPLET", "#6bd04a", "#142014"), ("dash.", "#f0eee8", "#e2542a"), ("HOPPER", "#15181c", "#36c8e0")][i]
    c.rect(0, 0, c.w, c.h, bg), c.text(20, 22, n, ("ArchivoBlack", "Fredoka", "Syne")[i], 32, fg, "lm"), c.text(400, 22, f"#{40718 + i * 3391}", "IBMPlexMono-Medium", 17, fg, "rm")
    aged(c, .2, .3)


# ------------------------------------------------------------------ packets and what lies on the ground
@label("chips", 150, 210, 1.9, 4)
def chips(c, i):
    n, s, bg, fg = [("CRUNCHLE", "sea salt", "#d9a514", "#a81f18"), ("HOT ZIGS", "chile + lime", "#b3201b", "#f6d23a"), ("tide chips", "vinegar", "#1f6f8f", "#f1efe4"), ("NUTTY DAN", "peanut brittle", "#5a2f1c", "#f2d9a0")][i]
    c.rect(0, 0, c.w, c.h, bg)
    for y in (0, 196):
        c.rect(0, y, 150, 14, "#b9bcbd")
    c.oval(75, 72, 66, 34, fg), c.text(75, 72, n, ("Chango", "Bungee", "Pacifico", "AlfaSlabOne")[i], 34, bg, "mm", 118), c.text(75, 118, s, "Inter", 13, fg, "mm")
    for _ in range(9):
        x, y = c.r.uniform(30, 120), c.r.uniform(140, 178)
        c.oval(x, y, c.r.uniform(12, 18), c.r.uniform(8, 13), "#d8a040", "#a8742a", .8)
    c.paras(16, 184, 60, 2, 1.8, 4, fg)
    aged(c, .1, .25, 6)


@label("water", 210, 56, 2, 2)
def water(c, i):
    c.rect(0, 0, c.w, c.h, ("#d9ecf4", "#1c6ea8")[i])
    for x in range(0, 211, 6):
        c.line([(x, 40 + 4 * math.sin(x / 11)), (x + 6, 40 + 4 * math.sin((x + 6) / 11))], ("#1c6ea8", "#d9ecf4")[i], 2)
    for x in (55, 160):
        c.text(x, 22, ("Glacierish", "TAP+")[i], ("Pacifico", "ArchivoBlack")[i], 22, ("#1c6ea8", "#ffffff")[i], "mm", 84)
    aged(c, .06, .1, 2)


@label("thanks", 200, 230, 1.3, alpha=True)
def thanks(c, i):
    for y in range(5):
        c.text(100, 30 + y * 36, "THANK YOU", "Shrikhand", 31, "#c4231b", "mm", 180)
    c.text(100, 210, "HAVE A NICE DAY", "BarlowCondensed-Bold", 20, "#c4231b", "mm", 160)


@label("fruitbox", 380, 130, 1.3, 2)
def fruitbox(c, i):
    c.rect(0, 0, c.w, c.h, ("#1f5fa8", "#f0c62a")[i]), c.text(190, 52, ("TRES RAYOS", "Doña Cielo")[i], ("AlfaSlabOne", "Lobster")[i], 58, ("#f6d23a", "#1c5a34")[i], "mm", 350), c.text(190, 104, ("BANANAS · 40 LB · KEEP COOL", "PREMIUM PLANTAINS · 50 LB")[i], "BarlowCondensed-Bold", 24, ("#f3f1ea", "#1c5a34")[i], "mm", 350)
    aged(c, .15, .3, 3)


@label("gingham", 300, 300, 1.0, 2)
def gingham(c, i):
    k = [("#b8262a", "#f1ece0"), ("#24507e", "#e9e6da")][i]
    c.rect(0, 0, 300, 300, k[1])
    n = 10
    for q in range(n):
        if q % 2 == 0:
            c.rect(q * 30, 0, 30, 300, k[0] + "88"), c.rect(0, q * 30, 300, 30, k[0] + "88")


def blots(c, i, n, sizes, spread, col, alpha=1.0, edge=.35, cells=26):
    """dark round spots of any outline"""
    h, w = c.im.height, c.im.width
    yy, xx = np.mgrid[0:h, 0:w] / c.k
    m = np.zeros((h, w), np.float32)
    f = noise((h, w), 900 + i, cells)
    for _ in range(n):
        x, y = c.w / 2 + c.r.normal(0, spread) * c.w, c.h / 2 + c.r.normal(0, spread) * c.h
        q = c.r.uniform(*sizes)
        e, t = c.r.uniform(.7, 1), c.r.uniform(0, 3.1)
        u, v = (xx - x) * math.cos(t) + (yy - y) * math.sin(t), -(xx - x) * math.sin(t) + (yy - y) * math.cos(t)
        m = np.maximum(m, 1 - np.hypot(u, v / e) / q + (f - .5) * edge * 2)
    g = noise((h, w), 930 + i, 90)
    rgb = np.array(col, np.float32) * (.8 + .4 * g[..., None])
    return m, rgb, g


@label("gum", 600, 600, .85, 2, alpha=True)
def gum(c, i):
    m, rgb, g = blots(c, i, (26, 40)[i], (9, 17), .24, (52, 49, 46), cells=60, edge=.18)
    c.im = Image.fromarray(np.clip(np.dstack([rgb, np.where(m > .12, 255, 0)]), 0, 255).astype(np.uint8), "RGBA")


@label("droppings", 420, 420, 1.1, 2, alpha=True)
def droppings(c, i):
    m, rgb, g = blots(c, 10 + i, (22, 34)[i], (3, 15), .22, (222, 219, 208), cells=70, edge=.6)
    core = np.clip((m - .5) * 4, 0, 1)[..., None]
    rgb = rgb * (1 - core * .75) + np.array([88, 86, 66]) * core * .75
    c.im = Image.fromarray(np.clip(np.dstack([rgb, np.where(m > .1, 255, 0)]), 0, 255).astype(np.uint8), "RGBA")


@label("oil", 800, 620, .6, 2, alpha=True)
def oil(c, i):
    m, rgb, g = blots(c, 20 + i, (7, 13)[i], (60, 170), .16, (58, 54, 50), cells=16, edge=.5)
    a = np.clip(np.clip(m, 0, 1) * 1.8 - (g - .5) * 1.7 - .25 * (m < .06), 0, 1) * (m > -.05)
    c.im = Image.fromarray(np.clip(np.dstack([rgb, np.where(a > .42, 255, 0)]), 0, 255).astype(np.uint8), "RGBA")


if __name__ == "__main__":
    sys.modules["labels"], sys.path[:0] = sys.modules["__main__"], [str(Path(__file__).resolve().parent)]
    import labels_plants  # noqa: E402, F401
    import labels_shop  # noqa: E402, F401
    import labels_twigs  # noqa: E402, F401
    main()
