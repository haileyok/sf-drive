"""What people leave on the poles round the block: stickers, the last strips of torn flyers, tape, a scraped-off label. Invented, every one:
no company, no real band, no real club.

stdin: {"out": folder}; writes pole_stickers.png (a 4 x 4 sheet, 256 pixels a cell) and prints, as JSON, for every cell its size in metres and
its outline (in the cell, 0..1, y up), which the mesh follows, so nothing needs a cut-out.
"""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = str(Path.home() / "scratch-ref/sf-drive/round7/assets/fonts/overpass-700.woff2")
CELL, N = 256, 4


def font(px):
    return ImageFont.truetype(FONT, px)


def fit(d, text, w, h, start):
    size = start
    while size > 8:
        f = font(size)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
        if x1 - x0 <= w and y1 - y0 <= h:
            return f, x1 - x0, y1 - y0, y0
        size -= 2
    return font(8), w, h, 0


def text(d, s, box, ink, start=80):
    x0, y0, x1, y1 = box
    f, w, h, off = fit(d, s, x1 - x0, y1 - y0, start)
    d.text((x0 + (x1 - x0 - w) / 2, y0 + (y1 - y0 - h) / 2 - off), s, font=f, fill=ink)


def torn(rng, w, h, bottom_only=False, rough=.06):
    """outline of a scrap: straight top where it was cut, ragged where it was torn; 0..1 in the cell, y up"""
    pts = []
    k = 14
    for i in range(k + 1):  # bottom edge, left to right, ragged
        pts.append((i / k * w, max(0, rng.uniform(0, rough * 2) * h + (rng.uniform(.05, .22) * h if rng.random() < .2 else 0))))
    for i in range(1, k):  # right edge going up
        pts.append((w - (0 if bottom_only else rng.uniform(0, rough) * w), i / k * h))
    for i in range(k, -1, -1):  # top
        pts.append((i / k * w, h - (0 if bottom_only else rng.uniform(0, rough) * h)))
    for i in range(k - 1, 0, -1):
        pts.append(((0 if bottom_only else rng.uniform(0, rough) * w), i / k * h))
    return pts


def rect(w, h, r=.04):
    pts = []
    for cx, cy, a0 in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
        for j in range(4):
            a = math.radians(a0 + j * 30)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def circle(r, n=20):
    return [(.5 + r * math.cos(2 * math.pi * i / n), .5 + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def poly_px(pts, ox, oy):
    return [(ox + x * CELL, oy + (1 - y) * CELL) for x, y in pts]


def age(im, rng, fade=.25, dirt=.25):
    """sun and rain: paler, a grey film, specks"""
    w, h = im.size
    grey = Image.new("RGB", (w, h), (150, 146, 138))
    im = Image.blend(im, grey, fade)
    d = ImageDraw.Draw(im)
    for _ in range(int(400 * dirt)):
        x, y = rng.randrange(w), rng.randrange(h)
        c = rng.randrange(70, 130)
        d.point((x, y), fill=(c, c - 4, c - 8))
    return im.filter(ImageFilter.GaussianBlur(.6))


def main():
    out = Path(json.loads(sys.stdin.read())["out"])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    sheet = Image.new("RGB", (CELL * N, CELL * N), (128, 128, 128))
    cells = []

    def cell(i, size, pts, draw):
        ox, oy = (i % N) * CELL, (i // N) * CELL
        im = Image.new("RGB", (CELL, CELL), (200, 200, 200))
        draw(im, ImageDraw.Draw(im))
        im = age(im, rng, *size[2:]) if len(size) > 2 else age(im, rng)
        sheet.paste(im, (ox, oy))
        cells.append(dict(cell=i, w=size[0], h=size[1], poly=[[round(x, 4), round(y, 4)] for x, y in pts]))

    # 0, 1: what is left of flyers torn down: the top strip under the staples or tape, ragged below
    for i, (paper, ink) in enumerate((((236, 234, 226), (40, 40, 44)), ((232, 220, 168), (60, 40, 30)))):
        pts = torn(rng, 1, .42, bottom_only=True, rough=.10)

        def draw(im, d, paper=paper, ink=ink):
            d.rectangle((0, 0, CELL, CELL), fill=paper)
            for k in range(3):
                y = 150 + k * 22
                d.rectangle((24, y, 24 + rng.randrange(120, 210), y + 9), fill=ink)
            for x in (30, 226):
                d.rectangle((x, 160, x + 10, 163), fill=(150, 150, 150))  # staples
        cell(i, (.21, .09, .15, .4), pts, draw)
    # 2: band sticker
    pts = rect(1, .34)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(242, 240, 232))
        d.rectangle((6, CELL - 82, CELL - 6, CELL - 6), outline=(20, 20, 22), width=4)
        text(d, "THE FOGHORNS", (16, CELL - 76, CELL - 16, CELL - 12), (20, 20, 22))
    cell(2, (.14, .048), pts, draw)
    # 3: round sticker, a star on red
    pts = circle(.48)

    def draw(im, d):
        d.ellipse((4, 4, CELL - 4, CELL - 4), fill=(178, 34, 40))
        c, R, r = CELL / 2, 96, 40
        d.polygon([(c + (R if j % 2 == 0 else r) * math.cos(math.pi / 2 + j * math.pi / 5), c - (R if j % 2 == 0 else r) * math.sin(math.pi / 2 + j * math.pi / 5)) for j in range(10)], fill=(244, 236, 220))
    cell(3, (.07, .07), pts, draw)
    # 4: name-tag label with a marker scribble
    pts = rect(1, .66, .05)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(244, 244, 240))
        d.rectangle((0, CELL - 168, CELL, CELL - 118), fill=(30, 80, 170))
        text(d, "HI, I AM", (20, CELL - 164, CELL - 20, CELL - 122), (244, 244, 240), 40)
        x, y = 30, CELL - 60
        pts_ = []
        for k in range(26):
            pts_.append((x + k * 7.5, y + rng.uniform(-26, 18)))
        d.line(pts_, fill=(10, 10, 12), width=9, joint="curve")
    cell(4, (.10, .066), pts, draw)
    # 5: black sticker, white letters
    pts = rect(1, .30, .03)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(16, 16, 18))
        text(d, "SEAL ROCK SOUND", (10, CELL - 72, CELL - 10, CELL - 8), (236, 236, 232))
    cell(5, (.12, .036), pts, draw)
    # 6: grey tape, torn at both ends
    pts = torn(rng, 1, .22, rough=.03)
    pts = [(x, y) for x, y in pts]

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(132, 134, 136))
        for k in range(0, CELL, 3):
            d.line((0, CELL - k, CELL, CELL - k), fill=(122 + (k % 9), 124 + (k % 9), 126 + (k % 9)))
    cell(6, (.16, .035, .1, .5), pts, draw)
    # 7: what a scraper leaves of a label: white paper fibres in patches
    pts = torn(rng, 1, .7, rough=.16)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(214, 212, 204))
        for _ in range(60):
            x, y, r = rng.randrange(CELL), rng.randrange(CELL), rng.randrange(6, 26)
            d.ellipse((x - r, y - r * .6, x + r, y + r * .6), fill=(120, 118, 112))
    cell(7, (.09, .063, .2, .6), pts, draw)
    # 8: lost cat (invented), its bottom torn off
    pts = torn(rng, 1, .8, bottom_only=True, rough=.08)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(240, 238, 232))
        text(d, "LOST CAT", (20, CELL - 200, CELL - 20, CELL - 150), (30, 30, 34), 60)
        d.rectangle((70, CELL - 140, 186, CELL - 60), fill=(96, 92, 88))
        d.ellipse((100, CELL - 128, 156, CELL - 80), fill=(150, 140, 128))
    cell(8, (.20, .16, .25, .45), pts, draw)
    # 9: bike sticker, green
    pts = rect(1, .40, .06)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(40, 120, 70))
        text(d, "BIKE THE HILL", (14, CELL - 96, CELL - 14, CELL - 10), (246, 244, 230))
    cell(9, (.13, .052), pts, draw)
    # 10: a square of dots (a code to scan)
    pts = rect(1, 1, .03)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(244, 244, 240))
        g = 21
        s = (CELL - 40) / g
        for a in range(g):
            for b in range(g):
                corner = (a < 7 and b < 7) or (a < 7 and b >= g - 7) or (a >= g - 7 and b < 7)
                on = (corner and (a % 6 == 0 or b % 6 == 0 or (2 <= a % 14 <= 4 and 2 <= b % 14 <= 4))) or (not corner and rng.random() < .45)
                if on:
                    d.rectangle((20 + a * s, 20 + b * s, 20 + (a + 1) * s, 20 + (b + 1) * s), fill=(14, 14, 16))
    cell(10, (.05, .05), pts, draw)
    # 11: yellow warning-style sticker of a made-up skate shop
    pts = rect(1, .5, .05)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(236, 196, 36))
        text(d, "DRIFTWOOD", (14, CELL - 118, CELL - 14, CELL - 20), (20, 20, 22))
    cell(11, (.11, .055), pts, draw)
    # 12: silver tape across, fresh
    pts = torn(rng, 1, .20, rough=.025)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(176, 178, 182))
    cell(12, (.12, .026, .05, .3), pts, draw)
    # 13: pink flyer strip
    pts = torn(rng, 1, .35, bottom_only=True, rough=.12)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(236, 170, 190))
        for k in range(2):
            d.rectangle((30, 190 + k * 24, 30 + rng.randrange(100, 190), 199 + k * 24), fill=(60, 30, 40))
    cell(13, (.20, .07, .3, .4), pts, draw)
    # 14: blue oval
    pts = [(.5 + .48 * math.cos(2 * math.pi * k / 20), .5 + .3 * math.sin(2 * math.pi * k / 20)) for k in range(20)]

    def draw(im, d):
        d.ellipse((6, CELL / 2 - 76, CELL - 6, CELL / 2 + 76), fill=(30, 70, 150))
        text(d, "OUTER SUNSET", (40, CELL / 2 - 30, CELL - 40, CELL / 2 + 30), (240, 240, 236), 40)
    cell(14, (.09, .056), pts, draw)
    # 15: white sticker gone grey, letters nearly gone
    pts = rect(1, .45, .04)

    def draw(im, d):
        d.rectangle((0, 0, CELL, CELL), fill=(206, 204, 196))
        text(d, "FREE THE FOG", (16, CELL - 110, CELL - 16, CELL - 20), (150, 146, 140))
    cell(15, (.11, .05, .35, .7), pts, draw)

    f = out / "pole_stickers.png"
    sheet.save(f)
    print(json.dumps(dict(file=str(f), n=N, cells=cells)))


if __name__ == "__main__":
    main()
