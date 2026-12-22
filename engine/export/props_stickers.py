"""Bumper stickers and parking permits for the parked cars of part props. Invented, every one: no company, no real club.

stdin: {"out": folder}; writes sticker_<n>.png (2 mm per pixel at 0.25 m wide) and prints their names with their sizes in metres.
"""
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = str(Path.home() / "scratch-ref/sf-drive/round7/assets/fonts/overpass-700.woff2")
PX = 1000  # pixels per metre: 1 mm per pixel

# (text, small text, background, ink, width m, height m)
STICKERS = [
    ("FOG HAPPENS", "", (28, 64, 120), (240, 240, 232), 0.28, 0.075),
    ("I BRAKE FOR CABLE CARS", "", (236, 196, 40), (20, 20, 22), 0.29, 0.075),
    ("NORTH BEACH BOCCE", "LEAGUE OF THE HILL", (150, 28, 34), (244, 238, 226), 0.27, 0.08),
    ("HILL 10K", "RAN IT  2025", (240, 240, 236), (22, 60, 46), 0.2, 0.08),
    ("SAVE THE SEA LIONS", "", (36, 110, 120), (248, 246, 238), 0.29, 0.075),
    ("SOURDOUGH ENTHUSIAST", "", (246, 240, 226), (92, 58, 30), 0.29, 0.07),
]
# residential permits: a big letter for the area, the year, on the bumper's left
PERMITS = [("C", (40, 150, 70)), ("A", (220, 120, 30)), ("Q", (60, 90, 170)), ("S", (190, 40, 60))]


def fit(d, text, box_w, box_h, start):
    size = start
    while size > 10:
        f = ImageFont.truetype(FONT, size)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
        if x1 - x0 <= box_w and y1 - y0 <= box_h:
            return f, (x1 - x0, y1 - y0, y0)
        size -= 2
    return ImageFont.truetype(FONT, 10), (0, 0, 0)


def sticker(text, small, bg, ink, w, h):
    W, H = round(w * PX), round(h * PX)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, W - 5, H - 5], outline=ink, width=3)
    main_h = H * (0.52 if small else 0.62)
    f, (tw, th, oy) = fit(d, text, W - 30, main_h, int(H * 0.8))
    y = (H * (0.42 if small else 0.5)) - th / 2 - oy
    d.text(((W - tw) / 2, y), text, font=f, fill=ink)
    if small:
        g, (sw, sh, sy) = fit(d, small, W - 40, H * 0.2, int(H * 0.3))
        d.text(((W - sw) / 2, H * 0.74 - sh / 2 - sy), small, font=g, fill=ink)
    return img


def permit(letter, colour, year="26"):
    k = 4
    W, H = 100 * k, 75 * k  # 10 x 7.5 cm
    img = Image.new("RGB", (W, H), (246, 246, 242))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - 1, 17 * k], fill=colour)
    f, (hw, hh, hy) = fit(d, "RESIDENT PERMIT", W - 10 * k, 12 * k, 14 * k)
    d.text(((W - hw) / 2, 9 * k - hh / 2 - hy), "RESIDENT PERMIT", font=f, fill=(255, 255, 255))
    f2, (tw, th, oy) = fit(d, letter, 44 * k, 50 * k, 56 * k)
    d.text((8 * k, 20 * k - oy + (52 * k - th) / 2), letter, font=f2, fill=colour)
    f3, (yw, yh, yy) = fit(d, year, 40 * k, 34 * k, 40 * k)
    d.text((W - yw - 8 * k, 24 * k - yy + (40 * k - yh) / 2), year, font=f3, fill=(30, 30, 32))
    d.rectangle([0, 0, W - 1, H - 1], outline=(120, 120, 120), width=k)
    return img


def main():
    out = Path(json.load(sys.stdin)["out"])
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for i, s in enumerate(STICKERS):
        p = out / f"sticker_{i}.png"
        sticker(*s).save(p)
        made.append({"file": str(p), "w": s[4], "h": s[5], "kind": "sticker"})
    for i, (letter, colour) in enumerate(PERMITS):
        p = out / f"permit_{letter}.png"
        permit(letter, colour).save(p)
        made.append({"file": str(p), "w": 0.1, "h": 0.075, "kind": "permit"})
    json.dump(made, sys.stdout)


if __name__ == "__main__":
    main()
