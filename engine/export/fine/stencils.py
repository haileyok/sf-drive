"""What is stencilled on the faces of ring A's kerbs: the words of a painted zone (white on red, green and blue, black on yellow and white) and,
on bare kerbs, house numbers in black on a white box, as the city's own kerbs have them in front of many doors. The letters lie in one
picture (kerb_letters.png in the fine folder: r the letters, g the boxes), 16 rows of 9 cm and 1.44 m; each kerb station carries a word
for the ground program (Hit.x): which text, which way it reads, and where along the line it starts.

  word = id << 18 | flip << 17 | start in cm along the line       id 1..12 a zone's words (row id - 1), 16..31 a house number (row 12 +
                                                                   (id - 16) / 4, a quarter of it); flip: it reads towards falling s
"""
from __future__ import annotations

import numpy as np

WIDTH, ROW, ROWS, PX = 1.44, 0.09, 16, 1024          # metres of the picture's width and of a row, rows, pixels across
T0 = 0.02                                            # the letters' row starts 2 cm up the face from its foot
ZONES = {                                            # kerb paint (kerbs.PAINT) -> the rows of its words
    1: ["NO PARKING", "TOW AWAY", "BUS ZONE", "NO STOPPING"],
    2: ["LOADING ZONE", "COMMERCIAL LOADING"],
    3: ["PASSENGER LOADING", "5 MIN LIMIT"],
    4: ["15 MIN", "10 MIN", "30 MIN"],
    5: ["DISABLED"],
}
TEXTS = [t for v in ZONES.values() for t in v]       # row k holds TEXTS[k], its id is k + 1
NUMBERS = ["412", "1527", "638", "1730", "455", "524", "1216", "709", "350", "1648", "583", "426", "1301", "766", "917", "2041"]
COUNTERS = set("ABDOPQR04689")                       # letters whose inner part a stencil has to hold with bridges


def _font(px):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _stencil(draw, x, y, text, font, track):
    """Letters one by one, each with the bridges of a stencil across its counters; returns the width drawn (px)."""
    from PIL import Image, ImageDraw
    x0 = x
    for ch in text:
        if ch == " ":
            x += font.getlength(" ") + track
            continue
        bb = font.getbbox(ch)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        g = Image.new("L", (w + 4, h + 4), 0)
        ImageDraw.Draw(g).text((2 - bb[0], 2 - bb[1]), ch, font=font, fill=255)
        a = np.asarray(g).copy()
        if ch in COUNTERS:
            c = a.shape[1] // 2
            k = max(1, round(0.07 * h))
            a[: 2 + int(0.3 * h), c - k:c + k + 1] = 0
            a[2 + int(0.7 * h):, c - k:c + k + 1] = 0
        draw.bitmap((int(x), int(y + bb[1])), Image.fromarray(a), fill=255)
        x += w + track
    return x - x0 - track


def atlas(path):
    """Draws the picture to `path` and returns the width in metres of every id's text."""
    from PIL import Image, ImageDraw, ImageFilter
    rp = PX // ROWS                                  # a row is 64 px (the picture is square: 16 rows of 9 cm make 1.44 m)
    R = Image.new("L", (PX, rp * ROWS), 0)
    G = Image.new("L", (PX, rp * ROWS), 0)
    dr, dg = ImageDraw.Draw(R), ImageDraw.Draw(G)
    font = _font(int(rp * 0.72))
    width = {}
    for k, t in enumerate(TEXTS):
        w = _stencil(dr, 6, k * rp + rp * 0.14, t, font, 3)
        width[k + 1] = (w + 12) / PX * WIDTH
    nf = _font(int(rp * 0.62))
    for n, t in enumerate(NUMBERS):
        row, slot = 12 + n // 4, n % 4
        x0, y0 = slot * PX // 4, row * rp
        tw = sum(nf.getbbox(c)[2] - nf.getbbox(c)[0] for c in t) + 4 * (len(t) - 1)
        dg.rectangle([x0 + 4, y0 + 4, x0 + tw + 28, y0 + rp - 4], fill=255)
        _stencil(dr, x0 + 16, y0 + rp * 0.17, t, nf, 4)
        width[16 + n] = (tw + 32) / PX * WIDTH
    R = R.filter(ImageFilter.GaussianBlur(0.7))
    G = G.filter(ImageFilter.GaussianBlur(1.2))
    Image.merge("RGB", (R, G, Image.new("L", R.size, 0))).save(path)
    return width


def place(ln, S, pc, face, width):
    """The words along one kerb line: S its stations, pc their paint, face the straight face's length at each. -> word per station."""
    rng = np.random.default_rng(int(abs(ln.anchor[0] * 7919 + ln.anchor[1] * 104729)) % 2 ** 31)       # (kerbs.Line: from its corner)
    flip = 0 if ln.side > 0 else 1
    words = np.zeros(len(S), np.uint32)
    if ln.steel:
        return words
    texts = []
    i = 0
    while i < len(S) - 1:                            # runs of one paint
        j = i
        while j + 1 < len(S) and pc[j + 1] == pc[i]:
            j += 1
        a, b, code = S[i], S[j], int(pc[i])
        if code in ZONES:
            if rng.random() < 0.65:
                k = TEXTS.index(ZONES[code][int(rng.integers(len(ZONES[code])))]) + 1
                w = width[k]
                n = max(1, int((b - a) // 11.0))
                for c in a + (b - a) * (np.arange(n) + 0.5) / n:
                    if c - w / 2 > a + 0.4 and c + w / 2 < b - 0.4:
                        texts.append((c, k, w))
        elif code == 0:
            c = a + rng.uniform(1.0, 4.0)
            while c < b - 1.0:
                if rng.random() < 0.28:
                    k = 16 + int(rng.integers(len(NUMBERS)))
                    texts.append((c, k, width[k]))
                c += rng.uniform(6.0, 9.0)
        i = j + 1
    for c, k, w in texts:
        lo, hi = c - w / 2 - 0.02, c + w / 2 + 0.02
        seg = (S[:-1] < hi) & (S[1:] > lo)
        if not seg.any() or np.interp([lo, c, hi], S, face).min() < T0 + ROW + 0.008:
            continue
        start = c - w / 2 if flip == 0 else c + w / 2
        words[:-1][seg & (words[:-1] == 0)] = (k << 18) | (flip << 17) | int(round(start * 100)) & 0x1FFFF
    return words
