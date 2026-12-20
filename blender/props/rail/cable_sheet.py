"""Painted panels of the cable cars (slot `cable`, colour only): side with gold lines and number, letter board, dash, signs. One field of 1024 x 512 per livery.
The railway is made up; the boards name streets. python cable_sheet.py <folder>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
P_ = Path(__file__).resolve().parents[1]
sys.path += [str(P_), str(P_ / "kerb")]
from kerb_sheet import font
from sheet_tools import lin, mix, noise

W, H = 2048, 1024
# in one field: x, y, width, height
AREA = {"side": (0, 0, 1024, 200), "board": (0, 206, 1024, 50), "dash": (0, 262, 512, 246), "sign": (520, 262, 500, 80), "rear": (520, 348, 330, 160), "small": (856, 348, 164, 160)}
MAROON, GREEN, BLUE, CREAM, GOLD = "#5a1719", "#1d4636", "#1d3a70", "#e8ddbd", "#c39a42"
LIVERY = [dict(body=MAROON, trim=CREAM, sash="#7f9fb0", line=GOLD, no="15", board="POWELL AND MASON STREETS", sign="TAYLOR & BAY"),
          dict(body=GREEN, trim=CREAM, sash="#8a5a34", line=GOLD, no="3", board="POWELL AND HYDE STREETS", sign="HYDE & BEACH"),
          dict(body=BLUE, trim="#d8a62c", sash="#d8a62c", line="#d8a62c", no="22", board="POWELL AND MASON STREETS", sign="POWELL & MARKET"),
          dict(body="#651c20", trim=CREAM, sash="#6b1d20", line=GOLD, no="52", board="CALIFORNIA STREET", sign="VAN NESS AVENUE")]


def field(k, name, u, v):
    """texture coordinates of a point of a panel, 0..1 from its lower left corner"""
    x, y, w, h = AREA[name]
    x, y, m = x + 1024 * (k % 2), y + 512 * (k // 2), 1.
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / W, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / H], -1)


def text(d, t, x, y, h, col, name, width=None, shade=None, gap=0):
    """capitals h high round x, y; narrower if they would pass `width`"""
    f = font(name, 100)
    b = f.getbbox("H")
    f = font(name, 100 * h / (b[3] - b[1]))
    n = sum(f.getlength(c) + gap for c in t) - gap
    if width and n > width:
        return text(d, t, x, y, h * width / n, col, name, None, shade, gap * width / n)
    b, x = f.getbbox("H"), x - n / 2
    for c in t:
        p = (x, y - (b[1] + b[3]) / 2)
        if shade:
            for i in range(1, max(2, int(h * .09)) + 1):
                d.text((p[0] + i, p[1] + i), c, font=f, fill=shade)
        d.text(p, c, font=f, fill=col)
        x += f.getlength(c) + gap


def frame(d, b, r, col, w):
    d.rounded_rectangle(b, r, outline=col, width=int(w))


def scroll(d, x, y, s, col, w):
    """a painter's corner: three curls"""
    for a, r in ((0, 1.), (1, .62), (2, .36)):
        d.arc([x - r * s, y - r * s, x + r * s, y + r * s], 200 + 70 * a, 470 + 70 * a, fill=col, width=int(w))


def paint(k):
    L, z = LIVERY[k], 3
    im = Image.new("RGB", (1024 * z, 512 * z), L["body"])
    d = ImageDraw.Draw(im)
    box = lambda n: [AREA[n][0] * z, AREA[n][1] * z, (AREA[n][0] + AREA[n][2]) * z, (AREA[n][1] + AREA[n][3]) * z]
    dark = "#1a0c08"
    x0, y0, x1, y1 = box("side")
    q = 14 * z
    frame(d, [x0 + q, y0 + q, x1 - q, y1 - q], 16 * z, L["line"], 2.6 * z)
    frame(d, [x0 + q + 8 * z, y0 + q + 8 * z, x1 - q - 8 * z, y1 - q - 8 * z], 10 * z, L["line"], 1 * z)
    for sx in (0, 1):
        for sy in (0, 1):
            scroll(d, (x0 + 46 * z, x1 - 46 * z)[sx], (y0 + 46 * z, y1 - 46 * z)[sy], 12 * z, L["line"], 1.8 * z)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    text(d, "CITY CABLE RAILWAY", cx, cy - 26 * z, 26 * z, L["line"], "Limelight-Regular", 620 * z, dark, 5 * z)
    text(d, L["no"], cx, cy + 34 * z, 46 * z, L["line"], "AbrilFatface-Regular", None, dark)
    for s in (-1, 1):
        d.line([cx + s * 60 * z, cy + 34 * z, cx + s * 300 * z, cy + 34 * z], fill=L["line"], width=int(2 * z))
        d.ellipse([cx + s * 306 * z - 4 * z, cy + 30 * z, cx + s * 306 * z + 4 * z, cy + 38 * z], fill=L["line"])
    x0, y0, x1, y1 = box("board")
    d.rectangle([x0, y0, x1, y1], fill=L["trim"])
    d.rectangle([x0, y0, x1, y0 + 3 * z], fill=L["body"])
    d.rectangle([x0, y1 - 3 * z, x1, y1], fill=L["body"])
    text(d, L["board"], (x0 + x1) / 2, (y0 + y1) / 2, 25 * z, L["body"], "PlayfairDisplay", 900 * z, None, 9 * z)
    x0, y0, x1, y1 = box("dash")
    q = 16 * z
    frame(d, [x0 + q, y0 + q, x1 - q, y1 - q], 18 * z, L["line"], 3 * z)
    frame(d, [x0 + q + 9 * z, y0 + q + 9 * z, x1 - q - 9 * z, y1 - q - 9 * z], 12 * z, L["line"], 1.1 * z)
    for s in (-1, 1):                                                # the number left and right of the lamp
        text(d, L["no"], (x0 + x1) / 2 + s * 145 * z, y0 + 98 * z, 54 * z, L["line"], "AbrilFatface-Regular", None, dark)
        scroll(d, (x0 + x1) / 2 + s * 206 * z, y0 + 52 * z, 11 * z, L["line"], 1.8 * z)
    text(d, "CITY CABLE RAILWAY", (x0 + x1) / 2, y1 - 48 * z, 19 * z, L["line"], "Limelight-Regular", 380 * z, dark, 4 * z)
    x0, y0, x1, y1 = box("sign")
    d.rectangle([x0, y0, x1, y1], fill="#101214")
    frame(d, [x0 + 4 * z, y0 + 4 * z, x1 - 4 * z, y1 - 4 * z], 4 * z, L["line"], 1.6 * z)
    text(d, L["sign"], (x0 + x1) / 2, (y0 + y1) / 2, 40 * z, "#efe7cf", "BarlowCondensed-Bold", 450 * z, None, 5 * z)
    x0, y0, x1, y1 = box("rear")
    frame(d, [x0 + 12 * z, y0 + 12 * z, x1 - 12 * z, y1 - 12 * z], 14 * z, L["line"], 3 * z)
    text(d, L["no"], (x0 + x1) / 2, (y0 + y1) / 2, 62 * z, L["line"], "AbrilFatface-Regular", None, dark)
    x0, y0, x1, y1 = box("small")
    d.rectangle([x0, y0, x1, y1], fill="#e9e4d4")
    d.rectangle([x0 + 5 * z, y0 + 5 * z, x1 - 5 * z, y0 + 40 * z], fill="#a11a20")
    text(d, "HOLD ON", (x0 + x1) / 2, y0 + 22 * z, 19 * z, "#f5f1e6", "BarlowCondensed-Bold", 140 * z)
    for i, t in enumerate(("CURVES AND HILLS", "KEEP FEET INSIDE", "PAY THE CONDUCTOR")):
        text(d, t, (x0 + x1) / 2, y0 + (62 + 32 * i) * z, 12 * z, "#22262a", "BarlowCondensed-Medium", 144 * z)
    return np.asarray(im.resize((1024, 512), Image.LANCZOS), float) / 255


def sheet():
    out, rng = np.zeros((H, W, 3)), np.random.default_rng(7)
    for k in range(4):
        c = paint(k)
        N = lambda s: noise(rng, 512, 1024, s, "nearest")
        c = c * (1 + .025 * N(26)[..., None])                         # brushed enamel, a little dust along the lower edges
        for n in ("side", "dash", "rear"):
            x, y, w, h = AREA[n]
            t = np.linspace(0, 1, h)[:, None]
            a = np.clip((t - .72) * 1.2, 0, .3) * np.clip(.6 + .5 * N(18)[y:y + h, x:x + w], 0, 1.4)
            c[y:y + h, x:x + w] = mix(c[y:y + h, x:x + w], lin("#6b6358"), a)
        out[512 * (k // 2):512 * (k // 2) + 512, 1024 * (k % 2):1024 * (k % 2) + 1024] = c
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    f = Path(sys.argv[1])
    f.mkdir(parents=True, exist_ok=True)
    sheet().save(f / "cable_c.png")
