"""Texture sheet of the boxes that papers are sold and given away from (slot `news`): eight titles, each with the skin of its box (side and front, paint and all that
has happened to it), a front page and a card, and the paint, labels and advertisement of the green row of boxes. Every title, headline and price is made up.
python news_sheet.py <folder>   writes news_c.png (2048), news_n.png and news_orm.png (1024)"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
sys.path.append(str(Path(__file__).resolve().parents[1]))
from kerb_sheet import font, words
from sheet_tools import lin, mix, noise, normals

S = 2048
SIDE, FRONT = (.42, 1.06), (.48, 1.06)          # metres that a skin covers, from the ground up
AREA = {"coat": (0, 1664, 384, 384), "ad": (392, 1664, 640, 320), "coin": (1040, 1664, 160, 176), "top": (1704, 1664, 336, 336), "inside": (1040, 1848, 160, 136)}
for i_ in range(8):
    AREA |= {f"side{i_}": (256 * i_, 0, 256, 640), f"front{i_}": (256 * i_, 640, 256, 640), f"page{i_}": (256 * i_, 1280, 256, 216), f"card{i_}": (256 * i_, 1496, 256, 168),
             f"stick{i_}": (1208 + 122 * (i_ % 4), 1664 + 86 * (i_ // 4), 118, 82), f"strip{i_}": (1208 + 244 * (i_ % 2), 1838 + 36 * (i_ // 2), 240, 32)}
SW = {"white": ("#e2e2dd", .5, 0), "black": ("#141516", .5, 0), "dark": ("#070707", .95, 0), "steel": ("#a3a6a8", .32, .95), "zinc": ("#94979a", .5, .85), "rusty": ("#5b3a26", .85, .1), "brass": ("#9a7a3c", .35, .9),
      "rubber": ("#1a1a19", .85, 0), "paper": ("#d9d3c4", .9, 0), "cup": ("#e9e4d8", .55, 0), "lid": ("#1d1b1a", .4, 0), "green": ("#1c3a2b", .45, 0)}
SWPOS = {k: (392 + 50 * i, 1992) for i, k in enumerate(SW)}

# title, its letters, paint, colour of the letters, headline, letters of the headline, what the picture shows, sold or free
T = [dict(t="The Fog Ledger", f="PlayfairDisplay", c="#1c4378", l="#f1ead8", head="FOG RETURNS, BLAMES TRAVEL", hf="DMSerifDisplay", pic="bridge", coin=1, wear=1.0),
     dict(t="SOUP WEEKLY", f="Anton", c="#d99a12", l="#1b1713", head="THE BROTH ISSUE", hf="Anton", pic="bowl", bg="#e8b71c", wear=.8),
     dict(t="roomfinder", f="Poppins-SemiBold", c="#2b7fa6", l="#ffffff", head="812 rooms, one closet", hf="Poppins-SemiBold", pic="house", bg="#2f8fbf", wear=.5),
     dict(t="Seven Hills Courier", f="DMSerifDisplay", c="#d8d2c0", l="#23402f", head="Who moved the seventh hill?", hf="PlayfairDisplay", pic="hills", coin=1, wear=1.3),
     dict(t="BUCKET SHOPPER", f="BebasNeue", c="#a8231c", l="#fff1d4", head="HALF PRICE ON LIDS", hf="BebasNeue", pic="buckets", bg="#c43a2a", wear=1.0),
     dict(t="AUTOS & ENDS", f="AlfaSlabOne", c="#e4e2da", l="#1b4c8c", head="PARTS · PARTS · PARTS", hf="AlfaSlabOne", pic="car", bg="#f1f1ee", wear=1.2),
     dict(t="Wellness, Probably", f="Pacifico", c="#3f7f5b", l="#f2f4e6", ink="#275c3c", head="breathe, then pay", hf="Pacifico", pic="face", bg="#cfe3d2", wear=.6),
     dict(t="NIGHT DESK", f="ArchivoBlack", c="#1b1c20", l="#e9c54a", head="THE MOON: A FOLLOW-UP", hf="ArchivoBlack", pic="moon", coin=1, wear=.9)]


class Sheet:
    def __init__(self):
        self.rng = np.random.default_rng(311)
        self.C, self.R, self.M, self.H = np.zeros((S, S, 3)) + .3, np.full((S, S), .6), np.zeros((S, S)), np.zeros((S, S))

    def put(self, n, c, r, m=0., h=0.):
        x, y, w, d = AREA[n]
        s = slice(y, y + d), slice(x, x + w)
        self.C[s], self.R[s], self.M[s], self.H[s] = np.clip(c, 0, 1), r, m, h


def photo(kind, w, h, g):
    """a small printed picture, painted: returns an RGB image"""
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    ridge = lambda s, a, b: b + a * gaussian_filter(g.standard_normal(w * 3), s * w)[w:2 * w] / .02
    sky = np.stack([.52 + .3 * y, .60 + .25 * y, .70 + .16 * y], -1)
    im = sky + .03 * noise(g, h, w, h / 7, "nearest")[..., None]
    if kind in ("bridge", "hills"):
        for i in range(4):
            line = np.interp(np.arange(w), np.linspace(0, w, 60), gaussian_filter(np.cumsum(g.standard_normal(60)), 4)) * .012 + .48 + .11 * i
            im = mix(im, np.array([.38, .43, .45]) * (1 - .22 * i), np.clip((y - line[None]) * h * .8, 0, 1))
        im = mix(im, np.array([.86, .87, .88]), np.clip(1.1 - np.abs(y - .60) / .13 + .3 * noise(g, h, w, (h / 12, w / 5), "nearest"), 0, .85))
    p = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((w * 3, h * 3), Image.BICUBIC)
    d, W, H = ImageDraw.Draw(p), w * 3, h * 3
    if kind == "bridge":
        for a in (.30, .74):
            for q in (-.018, .018):
                d.rectangle([W * (a + q - .008), H * .12, W * (a + q + .008), H * .66], fill="#9c3a22")
            for b in (.16, .30, .44):
                d.rectangle([W * (a - .02), H * b, W * (a + .02), H * (b + .025)], fill="#9c3a22")
        t = np.linspace(0, 1, 90)
        s = np.where(t < .3, .14 + (.3 - t) * 1.35, np.where(t > .74, .14 + (t - .74) * 1.6, .14 + .40 * (1 - ((t - .52) / .22) ** 2)))
        d.line([(W * a, H * b) for a, b in zip(t, s)], fill="#7e2f1d", width=5)
        for a, b in zip(t[::3], s[::3]):
            d.line([W * a, H * b, W * a, H * .60], fill="#7e2f1d", width=1)
        d.rectangle([0, H * .60, W, H * .625], fill="#8c3520")
    elif kind == "bowl":
        d.rectangle([0, 0, W, H], fill="#7a5636")
        for i in range(24):
            d.line([0, H * i / 24, W, H * i / 24 + 6], fill="#6d4b2e", width=2)
        r = H * .44
        for k, c in ((1.04, "#3a2a1c"), (1., "#eee8dc"), (.88, "#d8cfbd"), (.84, "#b4541c"), (.80, "#c9651f")):
            d.ellipse([W / 2 - r * k, H / 2 - r * k, W / 2 + r * k, H / 2 + r * k], fill=c)
        for _ in range(60):
            a, q, z = g.uniform(0, 6.3), r * .72 * np.sqrt(g.random()), g.uniform(4, 14)
            X, Y = W / 2 + q * np.cos(a), H / 2 + q * np.sin(a)
            d.ellipse([X - z, Y - z * .7, X + z, Y + z * .7], fill=["#e8a13a", "#5f7f2c", "#f0dfb8", "#a63c18", "#e8d29a"][int(g.integers(5))])
    elif kind == "house":
        d.rectangle([0, H * .84, W, H], fill="#77766f")
        for i, c in enumerate(("#d9c7a2", "#8fa9b8", "#c98f86", "#e2e0d6", "#92a888")):
            x0, x1 = W * i / 5, W * (i + 1) / 5
            t = H * (.16 + .05 * (i % 2))
            d.rectangle([x0, t, x1 - 3, H * .86], fill=c); d.polygon([(x0, t), ((x0 + x1) / 2, t - H * .12), (x1 - 3, t)], fill=c, outline="#554c44")
            for b in range(3):
                for a in range(2):
                    X, Y = x0 + (x1 - x0) * (.14 + .42 * a), t + H * (.05 + .20 * b)
                    d.rectangle([X, Y, X + (x1 - x0) * .28, Y + H * .13], fill="#3c4650", outline="#f3f0e6", width=3)
    elif kind == "buckets":
        d.rectangle([0, 0, W, H], fill="#efe3c4"); d.rectangle([0, H * .8, W, H], fill="#cdbb92")
        for i, c in enumerate(("#2a6fb0", "#c22b22", "#3b8a4a", "#e0a51c")):
            x, y, q = W * (.16 + .225 * i), H * .84, W * .10
            d.polygon([(x - q, y - H * .5), (x + q, y - H * .5), (x + q * .76, y), (x - q * .76, y)], fill=c); d.ellipse([x - q, y - H * .55, x + q, y - H * .45], fill="#20201f")
            d.arc([x - q, y - H * .80, x + q, y - H * .28], 180, 360, fill="#55565a", width=4)
            d.rectangle([x - q * .5, y - H * .30, x + q * .5, y - H * .14], fill="#fff6dd"); words(d, "½", x, y - H * .22, H * .10, "#c22b22", "ArchivoBlack")
    elif kind == "car":
        d.rectangle([0, H * .7, W, H], fill="#6a6a68")
        d.polygon([(W * .08, H * .72), (W * .10, H * .52), (W * .28, H * .48), (W * .38, H * .28), (W * .66, H * .28), (W * .78, H * .48), (W * .93, H * .54), (W * .94, H * .72)], fill="#8c2f24")
        d.polygon([(W * .32, H * .48), (W * .40, H * .32), (W * .51, H * .32), (W * .51, H * .48)], fill="#2a333a"); d.polygon([(W * .53, H * .48), (W * .53, H * .32), (W * .64, H * .32), (W * .73, H * .48)], fill="#2a333a")
        for a in (.25, .77):
            d.ellipse([W * a - H * .14, H * .60, W * a + H * .14, H * .88], fill="#17181a"); d.ellipse([W * a - H * .07, H * .67, W * a + H * .07, H * .81], fill="#a9adb0")
    elif kind == "face":
        d.rectangle([0, 0, W, H], fill="#a8c6b0")
        d.ellipse([W * .16, H * .78, W * .84, H * 1.5], fill="#e8e4da"); d.rectangle([W * .44, H * .60, W * .56, H * .86], fill="#b98a68")
        d.ellipse([W * .36, H * .10, W * .64, H * .76], fill="#c89a76"); d.pieslice([W * .33, H * .04, W * .67, H * .74], 180, 360, fill="#3b2a20"); d.rectangle([W * .355, H * .34, W * .645, H * .40], fill="#c89a76")
        for a in (.44, .56):
            d.arc([W * a - W * .035, H * .40, W * a + W * .035, H * .48], 10, 170, fill="#3b2a20", width=4)
        d.arc([W * .455, H * .52, W * .545, H * .62], 20, 160, fill="#8c4a3c", width=5)
    elif kind == "moon":
        d.rectangle([0, 0, W, H], fill="#10131c")
        for _ in range(120):
            a, b = g.uniform(0, W), g.uniform(0, H); d.point([a, b], fill="#c8cad2")
        r = H * .38
        d.ellipse([W * .5 - r, H * .46 - r, W * .5 + r, H * .46 + r], fill="#d9d6c8")
        for _ in range(26):
            a, q, z = g.uniform(0, 6.3), r * .82 * np.sqrt(g.random()), g.uniform(5, 34)
            d.ellipse([W * .5 + q * np.cos(a) - z, H * .46 + q * np.sin(a) - z, W * .5 + q * np.cos(a) + z, H * .46 + q * np.sin(a) + z], fill=("#c2bfb1", "#b4b1a3", "#cbc8ba")[int(g.integers(3))])
    a = np.asarray(p.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(.5)), float) / 255
    y, x = np.mgrid[0:h, 0:w]
    a = a * (1 + .03 * g.standard_normal((h, w, 1))) * .90 + .05    # ink on cheap paper: no true black
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def column(d, g, x0, y0, x1, y1, dy, ink):
    """lines of small print, as words"""
    y = y0
    while y < y1:
        x, end = x0, x1 if g.random() > .16 else x0 + (x1 - x0) * g.uniform(.3, .8)
        while x < end - dy:
            w = dy * g.uniform(.6, 2.6)
            d.rectangle([x, y, min(x + w, end), y + dy * .42], fill=ink)
            x += w + dy * .42
        y += dy


def page(k, t, g, Z=4):
    """the upper half of a folded front page"""
    _, _, w, h = AREA[f"page{k}"]
    W, H = w * Z, h * Z
    free = "bg" in t
    im = Image.new("RGB", (W, H), t.get("bg", "#e6e0cf"))
    d = ImageDraw.Draw(im)
    ink = t.get("ink", t["l"] if k != 5 else "#1b4c8c") if free else "#1a1917"
    if not free:
        words(d, t["t"], W / 2, H * .115, H * .115, ink, t["f"], width=W * .88)
        d.line([W * .04, H * .205, W * .96, H * .205], fill=ink, width=Z); d.line([W * .04, H * .245, W * .96, H * .245], fill=ink, width=Z // 2)
        words(d, "LATE EDITION", W * .05, H * .226, H * .018, ink, "BarlowCondensed-Medium", at="lm"); words(d, "VOL. 88  NO. 214", W * .5, H * .226, H * .018, ink, "BarlowCondensed-Medium"); words(d, "$1.50", W * .95, H * .226, H * .018, ink, "BarlowCondensed-Bold", at="rm")
        words(d, t["head"], W / 2, H * .315, H * .075, ink, t["hf"], width=W * .92)
        x0, x1 = (W * .27, W * .73) if k != 3 else (W * .04, W * .60)
        y0, y1 = H * .39, H * .80
        im.paste(photo(t["pic"], int(x1 - x0) // 2, int(y1 - y0) // 2, g).resize((int(x1 - x0), int(y1 - y0))), (int(x0), int(y0)))
        q = "#57534a"
        column(d, g, x0, y1 + H * .012, x1, y1 + H * .035, H * .016, q)
        cols = [(W * .04, W * .25), (W * .75, W * .96)] if k != 3 else [(W * .62, W * .78), (W * .80, W * .96)]
        for a, b in cols:
            words(d, ("SMALL HOPE", "NO COMMENT", "TIDE LATE", "GULL HELD")[int(g.integers(4))], (a + b) / 2, H * .405, H * .026, ink, "BarlowCondensed-Bold", width=(b - a))
            column(d, g, a, H * .435, b, H * .97, H * .0165, q)
        for i in range(3):
            a, b = x0 + (x1 - x0) * i / 3 + Z, x0 + (x1 - x0) * (i + 1) / 3 - Z
            column(d, g, a, y1 + H * .06, b, H * .97, H * .0165, q)
    else:
        words(d, t["t"], W / 2, H * .14, H * .15, ink, t["f"], width=W * .90)
        x0, y0, x1, y1 = W * .05, H * .27, W * .95, H * .84
        im.paste(photo(t["pic"], int(x1 - x0) // 2, int(y1 - y0) // 2, g).resize((int(x1 - x0), int(y1 - y0))), (int(x0), int(y0)))
        words(d, t["head"], W / 2, H * .915, H * .075, ink, t["hf"], width=W * .84)
        words(d, "FREE", W * .06, H * .955, H * .03, ink, "BarlowCondensed-Bold", at="lm") if len(t["head"]) < 22 else None
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    a = a * (1 + .02 * noise(g, h, w, 9, "nearest")[..., None])
    return mix(a, lin("#c9b98c"), .16 if not free else .06)      # days in the sun


def card(k, t, g, Z=4):
    """the advertisement in the frame under the door"""
    _, _, w, h = AREA[f"card{k}"]
    W, H = w * Z, h * Z
    bg, fg, a, f, b = ((t["c"], t["l"], "FOG. DAILY.", "PlayfairDisplay", "delivered to your step, or near it"), ("#1b1713", "#e8b71c", "FREE SOUP", "Anton", "news. bring your own spoon"), ("#ffffff", "#2b7fa6", "sofa? sofa!", "Poppins-SemiBold", "1,140 couches this week"),
                       ("#23402f", "#efe7d0", "41 STEPS TO THE TOP", "DMSerifDisplay", "our new walking column"), ("#fff1d4", "#a8231c", "LIDS 2 FOR 1", "BebasNeue", "cut out this box and keep it"), ("#1b4c8c", "#ffffff", "SELL IT FAST", "AlfaSlabOne", "three lines, nine dollars"),
                       ("#f2f4e6", "#3f7f5b", "Have you tried sitting?", "Pacifico", "a six week course"), ("#e9c54a", "#1b1c20", "WE SAW THAT", "ArchivoBlack", "late news for late people"))[k]
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([W * .03, H * .05, W * .97, H * .95], outline=fg, width=Z * 2)
    words(d, a, W / 2, H * .40, H * .24, fg, f, width=W * .84)
    words(d, b, W / 2, H * .74, H * .085, fg, "BarlowCondensed-Medium", width=W * .84)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    N = lambda s: noise(g, h, w, s, "nearest")
    a = mix(a, lin("#cfc7b4"), .20 + .06 * N(20))                 # sun and rain have been at it
    wave = np.clip(np.linspace(0, 1, h)[:, None] * 1.5 - .7 + .16 * N((8, 30)), 0, 1)
    a = mix(a, lin("#8a7c62"), .55 * wave * np.clip(.7 + .3 * N(6), 0, 1))
    return a


STICK = [("WET\nPAINT", "#f0c419", "#141414", "Anton"), ("LOST\nGLOVE", "#f3f0e6", "#1b1b1b", "PermanentMarker"), ("DJ NAPKIN", "#c23a74", "#fff3d8", "Shrikhand"), ("HELLO\nmy name is GARY", "#c8241c", "#ffffff", "BarlowCondensed-Bold"),
         ("TOOTH", "#101010", "#e9e6da", "Bungee"), ("rent is\na feeling", "#5fb0a0", "#10201c", "CaveatBrush"), ("GULLS\n4 LIFE", "#2c4b8f", "#f4d23c", "Chango"), ("INSPECTED\n  08 21", "#e9e7df", "#2c6b3a", "ShareTechMono")]


def sticker(i, z=4):
    t, bg, fg, f = STICK[i]
    im = Image.new("RGBA", (118 * z, 82 * z), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 118 * z - 1, 82 * z - 1], (4, 1, 30, 8, 2, 16, 40, 2)[i] * z // 2, fill=bg)
    if i == 3:
        d.rectangle([6 * z, 34 * z, 112 * z, 74 * z], fill="#f5f3ec")
        words(d, "HELLO", 59 * z, 12 * z, 13 * z, fg, f); words(d, "my name is", 59 * z, 27 * z, 6 * z, fg, f); words(d, "GARY", 59 * z, 54 * z, 24 * z, "#1b1b1b", "PermanentMarker")
        return im
    r = t.split("\n")
    for j, q in enumerate(r):
        words(d, q, 59 * z, 82 * z * (j + .5 + (.12 if len(r) > 1 else 0) * (1 - 2 * j)) / len(r), 82 * z * (.30 if len(r) > 1 else .36), fg, f, width=100 * z)
    return im


def scrawl(im, g, x, y, s, col, w):
    """a tag: a name in felt pen, or one stroke"""
    kind = int(g.integers(4))
    if kind < 3:
        t, f = [("NOPE", "RockSalt"), ("moth", "SedgwickAveDisplay"), ("KELP 9", "PermanentMarker"), ("ozzo", "CaveatBrush"), ("fig", "SedgwickAveDisplay"), ("LARD", "RockSalt"), ("Q*7", "PermanentMarker"), ("doorz", "SedgwickAveDisplay")][int(g.integers(8))]
        q = Image.new("RGBA", (int(s * 1.5), int(s * .9)), (0, 0, 0, 0))
        words(ImageDraw.Draw(q), t, q.size[0] / 2, q.size[1] / 2, s * (.26 if len(t) > 3 else .36), col, f, width=s * 1.2)
        q = q.rotate(g.normal(4, 7), resample=Image.BICUBIC)
        im.alpha_composite(q, (max(int(x - s * .2), 0), max(int(y - s * .5), 0)))
        return
    n = int(g.integers(24, 40))
    t = np.linspace(0, 1, 160)
    a, b, c = g.uniform(3, 6), g.uniform(4, 8), g.uniform(0, 6)
    u, v = x + s * (t + .10 * np.sin(6.28 * a * t + c)), y + s * .24 * np.sin(6.28 * b * t) * (1 - .4 * t) + s * .06 * np.sin(6.28 * 2 * t)
    ImageDraw.Draw(im).line([tuple(q) for q in np.stack([u, v], 1)], fill=col, width=w, joint="curve")


def skin(k, t, front, g, Z=2):
    """paint of a box, seen from the front or the side: letters, sun, dirt, chips down to primer and rust, runs, scratches, what people stick on it"""
    n = f"{'front' if front else 'side'}{k}"
    _, _, w, h = AREA[n]
    W, H = w * Z, h * Z
    mw, mh = FRONT if front else SIDE
    px = lambda m: m * W / mw                      # metres -> pixels of the drawing
    top = lambda z: H - z * H / mh
    wear = t["wear"]
    im = Image.new("RGB", (W, H), t["c"])
    d = ImageDraw.Draw(im)
    if front:
        if t.get("coin"):
            words(d, t["t"], px(.155), top(.905), px(.034), t["l"], t["f"], width=px(.215))
            words(d, "DAILY · SUNDAY", px(.155), top(.862), px(.010), t["l"], "BarlowCondensed-Bold", width=px(.16))
        else:
            words(d, t["t"], px(.24), top(.875), px(.044), t["l"], t["f"], width=px(.38))
            words(d, "FREE  ·  TAKE ONE  ·  JUST ONE", px(.24), top(.825), px(.010), t["l"], "BarlowCondensed-Bold", width=px(.26))
        words(d, t["t"], px(.24), top(.105), px(.016), t["l"], t["f"], width=px(.30))
    else:
        long = len(t["t"]) > 11 and " " in t["t"]
        r = [t["t"]] if not long else [t["t"].rsplit(" ", 1)[0], t["t"].rsplit(" ", 1)[1]]
        d.rectangle([px(.03), top(.705), px(.39), top(.70)], fill=t["l"]) if k % 2 == 0 else None
        for j, q in enumerate(r):
            words(d, q, px(.21), top(.60 - .085 * j), px(.056 if len(r) > 1 else .062), t["l"], t["f"], width=px(.34))
        words(d, ("every morning, more or less", "the paper you can almost taste", "a place for your boxes", "since the third hill", "everything with a handle", "if it rolls, or did", "inhale. turn the page.", "for people still up")[k], px(.21), top(.60 - .085 * len(r)), px(.016), t["l"], "BarlowCondensed-Medium", width=px(.33))
        d.rectangle([px(.03), top(.36), px(.39), top(.355)], fill=t["l"]) if k % 2 == 0 else None
    flat = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    N = lambda s, m="nearest": noise(g, h, w, s, m)
    y = np.linspace(mh, 0, h)[:, None] * np.ones(w)                      # height over the ground
    x = np.ones((h, 1)) * np.linspace(0, mw, w)
    edge = np.minimum(np.minimum(x, mw - x), np.minimum(np.abs(y - .98), y))
    c = flat * (1 + .025 * N(40)[..., None] + .012 * N(1.1)[..., None])
    grey = c.mean(-1, keepdims=True)
    sun = np.clip(.10 + .10 * N((60, 40)) + .22 * np.clip((y - .3) / .7, 0, 1), 0, .5) * min(1, wear)
    c = mix(c, .5 * c + .5 * grey * .75 + .16, sun)                        # paint gone chalky
    H_ = np.zeros((h, w))     # smooth: what is less than a step of the picture shows as blotches in a reflection
    R = np.full((h, w), .36) + .22 * sun + .04 * N(16)
    # dust that rain has pushed down, splashes near the ground
    run = np.clip(N((70, 1.8)) - .7, 0, 2)
    c = mix(c, lin("#7d7466"), .16 * run * wear)
    low = np.clip(1 - y / .22, 0, 1) ** 1.6
    c = mix(c, lin("#5c5347"), np.clip(low * (.52 + .10 * N(7) + .12 * N(1.6) + .16 * N((14, 2))) + .05 * wear * np.clip(N(26), 0, 2), 0, .85))
    R += .3 * low
    # stickers, their glue, tags
    st = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    count = int(g.integers(1, 3) + (wear > .9))
    for _ in range(count):
        s = sticker(int(g.integers(8)))
        s = s.resize((int(px(g.uniform(.06, .10))), int(px(.055)))).rotate(g.normal(0, 14), expand=True, resample=Image.BICUBIC)
        q = (int(px(g.uniform(.02, mw - .12))), int(top(g.uniform(.20, .34) if g.random() < .5 or front else g.uniform(.74, .90))))
        if not front or q[1] > top(.12):
            st.alpha_composite(s, (max(q[0], 0), min(q[1], H - s.size[1])))
    if (k * 3 + 2 * front + k // 4) % 5 < 3:
        scrawl(st, g, px(g.uniform(.05, .14)), top(g.uniform(.24, .30)), px(g.uniform(.16, .24)), (("#0d0d10", "#e8e6df", "#b01e52", "#0d0d10")[int(g.integers(4))]), int(px(g.uniform(.005, .011))))
    st = np.asarray(st.resize((w, h), Image.LANCZOS), float) / 255
    al = st[..., 3] * np.clip(1.15 - .5 * np.clip(N(5) - 1.0, 0, 1), 0, 1)
    al = np.where(al > .5, al * np.clip(1.4 - 1.3 * np.clip(N((9, 14)) - 1.1, 0, 1), 0, 1), al)
    c = mix(c, st[..., :3] * (.92 + .03 * N(8)[..., None]), al)
    R = R * (1 - al) + .5 * al
    H_ += .35 * gaussian_filter(al, .5)
    for _ in range(2 if wear > .9 else 1):  # where another one was torn off: glue with dust in it
        q = np.exp(-(np.maximum(np.abs(x - g.uniform(.06, mw - .06)) - .03, 0) + np.maximum(np.abs(y - g.uniform(.2, .8)) - .022, 0)) * 900)
        c = mix(c, lin("#bdb6a4"), .55 * q * np.clip(.4 + .7 * N((2, 5)), 0, 1))
    # hits: most at the edges and low down
    f = N((3.4, 3.0)) + .5 * N(1.3) + .45 * N(30) + 1.1 * np.exp(-edge / .012) + .5 * np.clip(1 - y / .3, 0, 1)
    lim = 3.35 - .45 * wear
    e1, e2 = np.clip((f - lim) * 5, 0, 1), np.clip((f - lim - .32) * 5, 0, 1)
    c = mix(c, lin("#a8a69c") if k % 2 else lin("#7a4a35"), e1)                 # primer
    rust = mix(np.ones((h, w, 3)) * lin("#5a321c"), lin("#2c1a11"), .5 + .3 * N(1.6))
    c = mix(c, rust, e2)
    halo = gaussian_filter(e2, (16, 1.5)) * 2.0 + gaussian_filter(e2, 3) * .7
    down = np.roll(gaussian_filter(e2, (22, 1.2)), 20, 0) * 1.4                          # rust runs down
    c = mix(c, lin("#8a5330"), np.clip((halo + down) * .8 * wear, 0, .6) * (1 - e2))
    R = np.clip(R + .4 * e2 + .1 * e1 + .12 * halo, .18, .95)
    H_ -= .9 * e1 + .3 * e2 - .5 * e2 * N(1.2)
    sc = Image.new("L", (w * 2, h * 2), 0)
    ds = ImageDraw.Draw(sc)
    for _ in range(int(60 * wear)):
        a, b, r, l = g.uniform(0, w * 2), h * 2 * g.beta(2, 1.6), g.normal(0, .5) + (np.pi / 2 if g.random() < .2 else 0), g.uniform(8, 90)
        ds.line([a, b, a + np.cos(r) * l, b + np.sin(r) * l], fill=int(g.uniform(50, 230)), width=1)
    s = np.asarray(sc.resize((w, h), Image.BOX), float) / 255
    c = mix(c, lin("#c9c6bc") if grey.mean() < .5 else lin("#6d6a62"), s * .75)
    H_ -= .5 * s
    if front:  # what lies behind the door, for the levels without a hole there
        pass
    return c, R, 0., H_


def main(folder):
    sh = Sheet()
    g = sh.rng
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        q = slice(y, y + 50), slice(x, x + 50)
        sh.C[q], sh.R[q], sh.M[q] = lin(c), r, m
    for k, t in enumerate(T):
        sh.put(f"side{k}", *skin(k, t, False, np.random.default_rng(40 + k)))
        sh.put(f"front{k}", *skin(k, t, True, np.random.default_rng(70 + k)))
        sh.put(f"page{k}", page(k, t, np.random.default_rng(100 + k)), .88)
        sh.put(f"card{k}", card(k, t, np.random.default_rng(130 + k)), .62)
        s = np.asarray(sticker(k).convert("RGB").resize((118, 82), Image.LANCZOS), float) / 255
        sh.put(f"stick{k}", mix(s * (1 + .02 * noise(g, 82, 118, 6, "nearest")[..., None]), lin("#8d8678"), .12 + .05 * noise(g, 82, 118, 12, "nearest")), .5)
        im = Image.new("RGB", (960, 128), "#e4e1d6" if "bg" not in t else t["bg"])
        words(ImageDraw.Draw(im), t["t"], 480, 64, 70, "#1b3a2a" if "bg" not in t or k == 5 else t.get("ink", t["l"]), t["f"], width=860)
        a = np.asarray(im.resize((240, 32), Image.LANCZOS), float) / 255
        sh.put(f"strip{k}", mix(a, lin("#8d8678"), .10 + .08 * np.clip(noise(g, 32, 240, (3, 20), "nearest"), -1, 2)), .45)
    # paint without a colour of its own, and the same seen from above: dust in it, rings of cups, what gulls leave
    for n in ("coat", "top"):
        _, _, w, h = AREA[n]
        N = lambda s: noise(g, h, w, s, "wrap")
        c = np.ones((h, w, 3)) * .86 * (1 + .03 * N(34)[..., None] + .015 * N(1.2)[..., None])
        f = N(3.2) + .5 * N(1.2) + .3 * N(34)
        e1, e2 = np.clip((f - 2.9) * 5, 0, 1), np.clip((f - 3.25) * 5, 0, 1)
        c = mix(c, lin("#8d8678"), .10 * np.clip(N(12) + .4, 0, 2) + .05 * np.clip(N((50, 1.8)) - .4, 0, 2) * (n == "coat"))
        if n == "top":
            c = mix(c, lin("#7d7567"), np.clip(.30 + .16 * N(22) + .06 * N(2), 0, .7))
            y, x = np.mgrid[0:h, 0:w]
            for _ in range(3):
                q = np.hypot(x - g.uniform(40, w - 40), y - g.uniform(40, h - 40))
                c = mix(c, lin("#4a3524"), .5 * np.exp(-((q - 27) / 1.4) ** 2) * np.clip(.6 + .5 * N(14), 0, 1))
            q = np.clip((N((5, 5)) + .5 * N(2) - 3.1) * 4, 0, 1)
            c = mix(c, lin("#d8d6cc"), q * .85)
        c = mix(c, lin("#a8a69c"), e1 * .8)
        c = mix(c, lin("#5a3a28"), e2)
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        for _ in range(70):
            a, b, r, l = g.uniform(0, w), g.uniform(0, h), g.normal(0, 1.2), g.uniform(5, 50)
            d.line([a, b, a + np.cos(r) * l, b + np.sin(r) * l], fill=int(g.uniform(40, 180)), width=1)
        s = np.asarray(im, float) / 255
        c = mix(c, lin("#d5d2ca"), s * .5)
        sh.put(n, c, np.clip(.38 + .05 * N(34) + .3 * e2 + .2 * s + (.2 if n == "top" else 0), .2, .95), 0, -.8 * e1 - .4 * e2 - .4 * s)
    # the plate with the slot
    _, _, w, h = AREA["coin"]
    Z = 5
    im = Image.new("RGB", (w * Z, h * Z), "#a9acad")
    d = ImageDraw.Draw(im)
    W, H = w * Z, h * Z
    d.rounded_rectangle([W * .12, H * .05, W * .88, H * .40], 14, fill="#d7b21e"); words(d, "$1.50", W * .5, H * .15, H * .11, "#141414", "ArchivoBlack", width=W * .66)
    words(d, "QUARTERS AND DOLLAR COINS", W * .5, H * .26, H * .030, "#141414", "BarlowCondensed-Bold", width=W * .68); words(d, "SUNDAY $3.00", W * .5, H * .335, H * .045, "#8f1d1f", "BarlowCondensed-Bold", width=W * .66)
    words(d, "INSERT COINS", W * .36, H * .50, H * .035, "#1c1d1e", "BarlowCondensed-Bold"); words(d, "COIN RETURN", W * .68, H * .93, H * .030, "#1c1d1e", "BarlowCondensed-Bold")
    words(d, "NO REFUNDS ON OLD NEWS", W * .36, H * .93, H * .020, "#1c1d1e", "BarlowCondensed-Medium")
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    N = lambda s: noise(g, h, w, s, "nearest")
    metal = (np.abs(a - lin("#a9acad")).max(-1) < .06).astype(float)
    a = a * (1 + .03 * N((1, 24))[..., None])
    a = mix(a, lin("#5f5a50"), np.clip(.12 + .10 * N(14) + .08 * N((20, 2)), 0, .5))
    sh.put("coin", a, np.clip(.34 + .10 * N(10) + .1 * (1 - metal), .15, .9), .85 * metal, 0)
    _, _, w, h = AREA["inside"]
    a = np.ones((h, w, 3)) * .10 * (1 + .2 * noise(g, h, w, 20, "nearest")[..., None])
    a[::17] *= 2.6; a[1::17] *= 2.0                                                                      # wires of the rack behind the last paper
    sh.put("inside", a, .7)
    # advertisement on the back of the green row
    _, _, w, h = AREA["ad"]
    Z = 3
    W, H = w * Z, h * Z
    y, x = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    a = mix(np.ones((H, W, 3)) * lin("#f2b134"), lin("#e4572e"), np.clip(y * 1.1 + .15 * np.sin(x * 9), 0, 1))
    im = Image.fromarray((a * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    r = H * .34
    d.ellipse([W * .75 - r, H * .50 - r, W * .75 + r, H * .50 + r], fill="#fbe9c0")
    d.polygon([(W * .68, H * .30), (W * .82, H * .30), (W * .80, H * .86), (W * .70, H * .86)], fill="#ffffff"); d.rectangle([W * .665, H * .255, W * .835, H * .31], fill="#3a2418"); d.rectangle([W * .690, H * .48, W * .812, H * .66], fill="#6b3f22")
    words(d, "slowpour", W * .75, H * .57, H * .06, "#fbe9c0", "Pacifico", width=W * .10)
    words(d, "STILL WARM", W * .05, H * .30, H * .17, "#fff7e2", "Anton", at="lm", width=W * .54); words(d, "BY THE TIME", W * .05, H * .52, H * .17, "#fff7e2", "Anton", at="lm", width=W * .54); words(d, "YOU GET THERE", W * .05, H * .74, H * .17, "#fff7e2", "Anton", at="lm", width=W * .54)
    words(d, "coffee from around some corner", W * .05, H * .92, H * .05, "#3a2418", "BarlowCondensed-Medium", at="lm", width=W * .5)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    a = mix(a, lin("#9a9284"), np.clip(.08 + .06 * noise(g, h, w, 30, "nearest") + .10 * np.clip(noise(g, h, w, (60, 2), "nearest") - .6, 0, 2), 0, .5))
    sh.put("ad", a, .30, 0, 0)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    q8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
    q8(sh.C).save(folder / "news_c.png")
    q8(np.stack([np.ones((S, S)), sh.R, sh.M], -1)).resize((S // 2, S // 2), Image.BOX).save(folder / "news_orm.png")
    q8(normals(sh.H, .5) * .5 + .5).resize((S // 2, S // 2), Image.BOX).save(folder / "news_n.png")


def uv(name, u, v):
    x, y, w, h = AREA[name]
    m = 1.5
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + 25) / S, 1 - (y + 25) / S], (n, 1))


if __name__ == "__main__":
    main(sys.argv[1])
