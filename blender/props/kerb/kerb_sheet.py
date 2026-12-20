"""Texture sheet of the things along the kerb (slot `kerb`): cast iron under many coats of white, neutral coats that take the part's colour, plastic posts, concrete,
panels of meters and pay stations, flags of bus stops, labels. Every company, line and notice is made up. python kerb_sheet.py <folder>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
sys.path.append(str(Path(__file__).resolve().parents[1]))
from sheet_tools import lin, mix, noise, normals

S = 2048
AREA = {"iron": (0, 0, 768, 768), "coat": (776, 0, 512, 512), "conc": (1296, 0, 384, 384), "rubber": (1688, 0, 256, 256), "wood": (1688, 264, 352, 256),
        "post0": (0, 776, 128, 1024), "post1": (136, 776, 128, 1024), "post2": (272, 776, 128, 1024),
        "meter0": (408, 776, 300, 420), "meter1": (716, 776, 300, 420), "meterback": (408, 1204, 300, 300), "metertag": (716, 1204, 150, 90),
        "pay": (1024, 520, 400, 1000), "payside": (1432, 528, 200, 400), "pbadge": (1432, 936, 200, 200),
        "flag0": (1640, 528, 280, 400), "flag1": (1640, 936, 280, 400), "times": (1432, 1144, 200, 260), "mail": (1640, 1344, 330, 220), "alarm": (1432, 1412, 200, 150),
        "rackface": (408, 1512, 608, 288), "solar": (1024, 1528, 256, 256), "belly": (1288, 1572, 256, 300), "hyd": (716, 1302, 150, 90), "screen": (874, 1204, 142, 90), "glassface": (1552, 1572, 256, 256),
        "wcsign": (1290, 1884, 500, 150), "wcpanel": (1028, 1796, 236, 244), "bike": (0, 1808, 700, 120), "kiosk": (1816, 1572, 224, 420)}
CELL = 50
SW = {"white": ("#e2e2dd", .5, 0), "black": ("#141516", .5, 0), "grey": ("#7f8485", .5, 0), "dark": ("#070707", .95, 0), "rubber": ("#121212", .8, 0), "zinc": ("#94979a", .45, .85), "steel": ("#a3a6a8", .30, .95),
      "rusty": ("#5b3a26", .85, .1), "brass": ("#9a7a3c", .35, .9), "chrome": ("#c9cbcc", .12, 1), "lens": ("#22282b", .08, 0), "mirror": ("#eef0ee", .25, 0), "amber": ("#d9870f", .3, 0), "red": ("#a5141e", .3, 0), "gold": ("#c79a35", .3, 1), "blue": ("#1f4f94", .45, 0), "cloth": ("#e2e2dd", .92, 0), "skin": ("#e2e2dd", .60, 0)}
SWPOS = {k: (720 + (i % 6) * CELL, 1808 + (i // 6) * CELL) for i, k in enumerate(SW)}
FONTS = [Path.home() / "scratch-ref/sf-drive/raw" / d / "fonts" for d in ("items", "facades")]


def uv(name, u, v):
    x, y, w, h = AREA[name]
    m = 1.5
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + CELL / 2) / S, 1 - (y + CELL / 2) / S], (n, 1))


def font(name, size):
    return ImageFont.truetype(str(next(f for d in FONTS for f in d.glob(f"{name}*.ttf"))), int(size))


class Sheet:
    def __init__(self):
        self.rng = np.random.default_rng(77)
        self.C, self.R, self.M, self.H = np.zeros((S, S, 3)) + .3, np.full((S, S), .6), np.zeros((S, S)), np.zeros((S, S))

    def at(self, n):
        x, y, w, h = AREA[n]
        return (slice(y, y + h), slice(x, x + w)), w, h

    def put(self, n, c, r, m=0., h=0.):
        s = self.at(n)[0]
        self.C[s], self.R[s], self.M[s], self.H[s] = c, r, m, h

    def drawn(self, n, fn, z=3, dirt=.5, rough=.42, metal=0., relief=0.):
        """flat artwork: fn(draw, width, height, z) in pixels z times finer; then weather on top. fn may return a list of (box, height, roughness)"""
        s, w, h = self.at(n)
        im = Image.new("RGB", (w * z, h * z), (128, 128, 128))
        extra = fn(ImageDraw.Draw(im), w * z, h * z, z) or []
        c = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
        R, H, M = np.full((h, w), rough), np.zeros((h, w)), np.full((h, w), metal)
        for (x0, y0, x1, y1), up, ro in extra:
            q = slice(int(y0 / z), int(y1 / z) + 1), slice(int(x0 / z), int(x1 / z) + 1)
            H[q] += up
            R[q] = ro if ro is not None else R[q]
        N = lambda k: noise(self.rng, h, w, k, "nearest")
        yy = np.linspace(0, 1, h)[:, None]
        c = c * (1 + .03 * N(30)[..., None])
        c = mix(c, lin("#6f675c"), dirt * (.10 + .10 * np.clip(N((40, 2)) - .3, 0, 2) + .20 * np.clip(yy - .75, 0, 1) * 4 * np.clip(.4 + .5 * N(12), 0, 1)))
        sc = Image.new("L", (w * 2, h * 2), 0)
        d = ImageDraw.Draw(sc)
        for _ in range(int(w * h / 2600 * (.4 + dirt))):
            x, y, a, l = self.rng.uniform(0, w * 2), self.rng.uniform(0, h * 2), self.rng.normal(0, .9), self.rng.uniform(4, 36)
            d.line([x, y, x + np.cos(a) * l, y + np.sin(a) * l], fill=int(self.rng.uniform(30, 150)), width=1)
        q = np.asarray(sc.resize((w, h), Image.BOX), float) / 255
        c = mix(c, lin("#bdb9b0"), q * .5)
        self.put(n, c, np.clip(R + .10 * dirt * np.clip(N(14), -1, 2) + .2 * q, .05, .95), M, gaussian_filter(H, .7) - .4 * q)


def words(d, t, x, y, h, col, name="BarlowCondensed-Bold", at="mm", width=None):
    """height of the capitals in pixels; at as in Pillow"""
    f = font(name, h * 1.42)
    if width:
        w = d.textlength(t, font=f)
        if w > width:
            f = font(name, h * 1.42 * width / w)
    d.text((x, y), t, col, font=f, anchor=at)


def meter(k):
    def fn(d, w, h, z):
        body, ink = ("#26282a", "#d8dad8") if k == 0 else ("#5b6165", "#101214")
        d.rectangle([0, 0, w, h], fill=body)
        out = []
        sx0, sx1, sy0, sy1 = w * .16, w * .84, h * .07, h * .36  # screen
        d.rounded_rectangle([sx0 - 10, sy0 - 10, sx1 + 10, sy1 + 10], 24, fill="#0b0c0d")
        d.rounded_rectangle([sx0, sy0, sx1, sy1], 12, fill="#8f9a86")
        words(d, "2:00" if k else "1:47", w / 2, sy0 + (sy1 - sy0) * .42, h * .115, "#1d221c", "ShareTechMono")
        words(d, "HOURS  MAX 2 HR" if k else "PAID  UNTIL 6 PM", w / 2, sy0 + (sy1 - sy0) * .84, h * .030, "#1d221c", "ShareTechMono", width=(sx1 - sx0) * .9)
        out.append(((sx0 - 10, sy0 - 10, sx1 + 10, sy1 + 10), 1.2, .12)); out.append(((sx0, sy0, sx1, sy1), -1.6, .06))
        # buttons
        for i, (c, t) in enumerate((("#b3261e", "-"), ("#2f7d3a", "OK"), ("#c9cdc9", "+"))):
            x, y, r = w * (.27 + .23 * i), h * .445, w * .075
            d.ellipse([x - r, y - r * .8, x + r, y + r * .8], fill=c)
            words(d, t, x, y, r * .7, "#f4f4f2" if i < 2 else "#111111")
            out.append(((x - r * .8, y - r * .6, x + r * .8, y + r * .6), 1.4, .5))
        # slots: card and coin
        d.rounded_rectangle([w * .13, h * .55, w * .58, h * .64], 8, fill="#1f5fa8" if k == 0 else "#c9a227")
        d.rectangle([w * .17, h * .588, w * .54, h * .602], fill="#050505")
        words(d, "CARD", w * .355, h * .571, h * .020, "#ffffff" if k == 0 else "#111111")
        d.ellipse([w * .67, h * .55, w * .87, h * .55 + w * .20], fill="#a9acad")
        d.rectangle([w * .762, h * .565, w * .778, h * .565 + w * .155], fill="#050505")
        out += [((w * .13, h * .55, w * .58, h * .64), 1.2, .4), ((w * .17, h * .588, w * .54, h * .602), -3, .9), ((w * .67, h * .55, w * .87, h * .55 + w * .20), 1.0, .3), ((w * .762, h * .565, w * .778, h * .565 + w * .155), -3, .9)]
        d.rounded_rectangle([w * .08, h * .70, w * .92, h * .955], 10, fill="#f0efe9")
        d.rectangle([w * .08, h * .70, w * .92, h * .765], fill="#1c6b3c" if k == 0 else "#1b4c8c")
        words(d, "PAY TO PARK", w / 2, h * .733, h * .030, "#ffffff", width=w * .75)
        words(d, "MON - SAT  9 AM TO 6 PM", w / 2, h * .80, h * .026, "#1a1a1a", width=w * .78)
        words(d, "2 HOUR LIMIT", w / 2, h * .845, h * .026, "#b01722", width=w * .7)
        words(d, "NO SPACE  %s" % ("417-0826" if k == 0 else "208-1140"), w / 2, h * .905, h * .030, "#1a1a1a", width=w * .8)
        return out
    return fn


def pay(d, w, h, z):
    d.rectangle([0, 0, w, h], fill="#4d5b69")
    out = []
    d.rectangle([0, 0, w, h * .13], fill="#1b4c8c")
    words(d, "PAY HERE", w * .60, h * .068, h * .040, "#ffffff", width=w * .55)
    d.ellipse([w * .07, h * .022, w * .07 + h * .09, h * .112], fill="#ffffff")
    words(d, "P", w * .07 + h * .045, h * .067, h * .055, "#1b4c8c")
    d.rounded_rectangle([w * .10, h * .165, w * .90, h * .335], 20, fill="#0c0e10")
    d.rectangle([w * .16, h * .180, w * .84, h * .320], fill="#7f93a0")
    for i, t in enumerate(("ENTER SPACE NUMBER", "THEN PRESS GREEN", "14:26   SAT 12 OCT")):
        words(d, t, w * .5, h * (.208 + i * .042), h * .018, "#10161b", "ShareTechMono", width=w * .62)
    out += [((w * .10, h * .165, w * .90, h * .335), 1.2, .15), ((w * .16, h * .180, w * .84, h * .320), -2, .06)]
    for i in range(12):  # keypad
        x, y, r = w * (.18 + .15 * (i % 3)), h * (.385 + .043 * (i // 3)), w * .058
        d.rounded_rectangle([x - r, y - r * .72, x + r, y + r * .72], 8, fill="#b9bdbf")
        words(d, "123456789C0E"[i], x, y, r * .8, "#15181a")
        out.append(((x - r, y - r * .72, x + r, y + r * .72), 1.5, .3))
    for i, c in enumerate(("#2f8a3e", "#c02a24", "#d8a81d")):
        x, y, r = w * .76, h * (.392 + .055 * i), w * .085
        d.ellipse([x - r, y - r, x + r, y + r], fill=c); out.append(((x - r * .7, y - r * .7, x + r * .7, y + r * .7), 1.6, .35))
    d.rounded_rectangle([w * .12, h * .575, w * .52, h * .650], 12, fill="#d9dcdd")
    d.rectangle([w * .17, h * .612, w * .47, h * .620], fill="#050505")
    words(d, "INSERT CARD", w * .32, h * .594, h * .014, "#1b4c8c", width=w * .3)
    d.rounded_rectangle([w * .60, h * .575, w * .88, h * .650], 12, fill="#a9adaf")
    d.rectangle([w * .735, h * .588, w * .750, h * .637], fill="#050505")
    out += [((w * .12, h * .575, w * .52, h * .650), 1.4, .35), ((w * .17, h * .612, w * .47, h * .620), -3, .9), ((w * .60, h * .575, w * .88, h * .650), 1.4, .28), ((w * .735, h * .588, w * .750, h * .637), -3, .9)]
    d.rounded_rectangle([w * .16, h * .69, w * .84, h * .80], 16, fill="#15181a"); out.append(((w * .19, h * .70, w * .81, h * .79), -4, .5))
    words(d, "RECEIPT", w * .5, h * .675, h * .012, "#dfe3e5")
    d.rounded_rectangle([w * .10, h * .835, w * .90, h * .965], 10, fill="#efeee8")
    for i, (t, c) in enumerate((("MON - SAT  9 AM - 6 PM", "#14181b"), ("$3.50 PER HOUR   2 HOURS", "#b01722"), ("ZONE 6184", "#14181b"))):
        words(d, t, w * .5, h * (.862 + .036 * i), h * .017, c, width=w * .72)
    return out


def flag(k):
    lines = (("38", "OCEAN BEACH", "#8f1d1f"), ("7", "TWIN PEAKS", "#1b5e55"), ("N", "NIGHT  1 - 5 AM", "#23264d")) if k == 0 else (("22", "POTRERO HILL", "#8f1d1f"), ("14", "EXCELSIOR", "#b5642a"))

    def fn(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#efece2")
        d.rectangle([0, 0, w, h * .27], fill="#8f1d1f")
        words(d, "Fogline", w / 2, h * .125, h * .10, "#efece2", "Righteous", width=w * .82)
        d.rectangle([0, h * .27, w, h * .29], fill="#d99a2b")
        words(d, "BUS STOP", w / 2, h * .345, h * .045, "#1b1d20")
        for i, (n, t, c) in enumerate(lines):
            y = h * (.43 + .155 * i)
            d.rounded_rectangle([w * .07, y, w * .36, y + h * .125], 12, fill=c)
            words(d, n, w * .215, y + h * .0625, h * .068, "#ffffff")
            words(d, t, w * .41, y + h * .0625, h * .034, "#1b1d20", at="lm", width=w * .52)
        words(d, "STOP %s" % ("13307" if k == 0 else "16204"), w / 2, h * .945, h * .026, "#4b4f55", "BarlowCondensed-Medium")
    return fn


def times(d, w, h, z):
    d.rectangle([0, 0, w, h], fill="#f1efe8")
    d.rectangle([0, 0, w, h * .14], fill="#1f4f94")
    words(d, "38", w * .15, h * .07, h * .07, "#ffffff"); words(d, "OCEAN BEACH", w * .60, h * .07, h * .04, "#ffffff", width=w * .6)
    r = np.random.default_rng(3)
    for i in range(16):
        y = h * (.19 + .047 * i)
        words(d, f"{5 + i:02d}", w * .10, y, h * .020, "#8f1d1f")
        words(d, "  ".join(f"{int(q):02d}" for q in np.sort(r.integers(0, 60, 6))), w * .58, y, h * .018, "#26282b", "ShareTechMono", width=w * .68)
        d.line([w * .05, y + h * .023, w * .95, y + h * .023], fill="#cfcbc0", width=1)


def mail(d, w, h, z):
    d.rectangle([0, 0, w, h], fill="#1d3f7c")
    words(d, "BAY MAIL", w * .5, h * .27, h * .20, "#f2f2ee", "ArchivoBlack", width=w * .86)
    d.rectangle([w * .07, h * .44, w * .93, h * .47], fill="#d2342b")
    d.rectangle([w * .12, h * .54, w * .88, h * .93], fill="#f1efe8")
    for i, t in enumerate(("COLLECTION TIMES", "MON - FRI   11:30   16:00", "SATURDAY   12:15", "BOX 94-1182")):
        words(d, t, w * .5, h * (.595 + .09 * i), h * .040, "#15263f" if i else "#d2342b", width=w * .66)


def alarm(d, w, h, z):
    d.rectangle([0, 0, w, h], fill="#8d1219")
    d.rounded_rectangle([w * .05, h * .08, w * .95, h * .92], 20, outline="#e6e2d8", width=8)
    words(d, "FIRE ALARM", w / 2, h * .30, h * .15, "#efece2", width=w * .78)
    words(d, "PULL HOOK DOWN ONCE", w / 2, h * .55, h * .075, "#efece2", width=w * .78)
    words(d, "BOX 2417", w / 2, h * .76, h * .10, "#efece2")


def rackface(d, w, h, z):
    d.rectangle([0, 0, w, h], fill="#0e0f10")
    p = (("The Peninsula Ledger", "PlayfairDisplay", "#f3f0e6", "#141414", "Fog returns, blames travel"), ("BAY WEEKLY", "Anton", "#e8b71c", "#17171a", "THE SOUP ISSUE"), ("rentals", "Fredoka", "#2f8fbf", "#ffffff", "812 rooms, one closet"),
         ("SUNSET SHOPPER", "BebasNeue", "#c43a2a", "#fff4dc", "HALF PRICE ON BUCKETS"), ("Night Desk", "DMSerifDisplay", "#f3f0e6", "#141414", "Who moved the seventh hill?"), ("AUTOS & ENDS", "AlfaSlabOne", "#f1f1ee", "#1b4c8c", "PARTS  ·  PARTS  ·  PARTS"), ("Wellness Now", "Pacifico", "#cfe3d2", "#275c3c", "breathe, then pay"), ("CAREERS", "ArchivoBlack", "#5a3b8c", "#f1e6ff", "41 WAYS TO WAIT"))
    r = np.random.default_rng(8)
    for i, (t, f, bg, fg, sub) in enumerate(p):
        x0, y0 = w / 4 * (i % 4), h / 2 * (i // 4)
        W, H = w / 4, h / 2
        d.rectangle([x0 + W * .07, y0 + H * .10, x0 + W * .93, y0 + H * .98], fill=bg)
        words(d, t, x0 + W / 2, y0 + H * .24, H * .11, fg, f, width=W * .78)
        d.line([x0 + W * .1, y0 + H * .34, x0 + W * .9, y0 + H * .34], fill=fg, width=2)
        words(d, sub, x0 + W / 2, y0 + H * .43, H * .055, fg, "BarlowCondensed-Bold", width=W * .76)
        if i % 2 == 0:
            for a in range(3):
                for b in range(9):
                    d.rectangle([x0 + W * (.11 + .27 * a), y0 + H * (.52 + .048 * b), x0 + W * (.11 + .27 * a + .22 * r.uniform(.7, 1)), y0 + H * (.535 + .048 * b)], fill="#8a867c" if bg != "#2f8fbf" else "#cfe6f2")
        else:
            d.rectangle([x0 + W * .12, y0 + H * .52, x0 + W * .88, y0 + H * .94], fill=tuple(int(q) for q in r.integers(50, 190, 3)))
            d.ellipse([x0 + W * .32, y0 + H * .56, x0 + W * .68, y0 + H * .90], fill=tuple(int(q) for q in r.integers(90, 240, 3)))


def main(folder):
    sh = Sheet()
    rng = sh.rng
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        q = slice(y, y + CELL), slice(x, x + CELL)
        sh.C[q], sh.R[q], sh.M[q] = lin(c), r, m
    # ---- white coats on cast iron, one over the other: brush marks, chips with older coats under them, rust that runs
    s, w, h = sh.at("iron")
    N = lambda k: noise(rng, h, w, k, "wrap")
    cl = N(50)
    c = lin("#d9d7cd") * (1 + .035 * cl[..., None] + .012 * N((18, 1.2))[..., None])
    c = mix(c, lin("#a89f8e"), .30 * np.clip(N((70, 2.4)) - .5, 0, 2))
    ch = N((6, 5)) + .5 * N(1.6) + .35 * cl
    e1, e2, e3 = (np.clip((ch - t) * 5, 0, 1) for t in (2.15, 2.45, 2.75))
    halo = gaussian_filter(e3, (24, 2.6), mode="wrap") * 2.2 + gaussian_filter(e3, 5, mode="wrap") * .8
    c = mix(c, lin("#8a5a35"), np.clip(halo, 0, .62))
    c = mix(c, lin("#c3bba4"), e1); c = mix(c, lin("#7d8a63"), e2)
    c = mix(c, mix(np.ones((h, w, 3)) * lin("#6a3b20"), lin("#2f1c12"), .5 + .35 * N(2.5)), e3)
    sh.put("iron", c, np.clip(.46 + .05 * cl + .35 * e3 + .1 * halo, .2, .95), 0, .25 * N((9, 7)) + .10 * N(2.2) - .9 * e1 - .7 * e2 + .5 * e3 * N(1.5))
    # ---- neutral coat: the part's colour comes from the points
    s, w, h = sh.at("coat")
    cl, run = N(40) if False else noise(rng, h, w, 40, "wrap"), noise(rng, h, w, (50, 1.8), "wrap")
    N = lambda k: noise(rng, h, w, k, "wrap")
    c = np.ones((h, w, 3)) * .86 * (1 + .04 * cl[..., None] + .02 * N(1.2)[..., None])
    c = mix(c, lin("#9a948a"), .075 * np.clip(run - .5, 0, 2) + .05 * np.clip(N(14) + .4, 0, 1.5) + .05)  # faint: strong runs look like the grain of wood
    ch = N(3.2) + .5 * N(1.2) + .3 * cl
    e1, e2 = np.clip((ch - 3.1) * 5, 0, 1), np.clip((ch - 3.5) * 5, 0, 1)  # only where something has hit it
    c = mix(c, lin("#b9b4a8"), e1 * .6); c = mix(c, lin("#6a5040"), e2 * .8)
    sc = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(sc)
    for _ in range(80):
        x, y, a, l = rng.uniform(0, w), rng.uniform(0, h), rng.normal(0, .8), rng.uniform(5, 50)
        d.line([x, y, x + np.cos(a) * l, y + np.sin(a) * l], fill=int(rng.uniform(40, 170)), width=1)
    q = np.asarray(sc, float) / 255
    c = mix(c, lin("#d5d2ca"), q * .5)
    sh.put("coat", c, np.clip(.40 + .06 * cl + .035 * np.clip(run - .5, 0, 1) + .3 * e2 + .2 * q, .2, .95), 0, .035 * N(2) - .8 * e1 - .5 * e2 - .4 * q)
    s, w, h = sh.at("conc")
    N = lambda k: noise(rng, h, w, k, "wrap")
    ston = np.clip(N(2.2) - .55, 0, 1)
    tone = N(4)
    c = lin("#a79c88") * (1 + .05 * N(30)[..., None] + .05 * N(1)[..., None])
    c = mix(c, mix(np.ones((h, w, 3)) * lin("#7c6f5c"), lin("#c9bfae"), .5 + .5 * tone), np.clip(ston * 2.2, 0, .9))
    c = mix(c, lin("#3f3931"), .25 * np.clip(N((40, 2)) - .5, 0, 2))
    sh.put("conc", c, .90, 0, 1.1 * ston + .25 * N(1))
    s, w, h = sh.at("rubber")
    N = lambda k: noise(rng, h, w, k, "wrap")
    sh.put("rubber", lin("#1b1b1a") * (1 + .18 * N(16)[..., None] + .10 * N(1.2)[..., None]), .84, 0, .4 * N(1.6))
    s, w, h = sh.at("wood")
    N = lambda k: noise(rng, h, w, k, "wrap")
    g = N((1.6, 90)) + .7 * N((.7, 40))
    c = lin("#8a6a48") * (1 + .10 * g[..., None] + .04 * N((6, 60))[..., None])
    c = mix(c, lin("#8f8a80"), np.clip(.45 + .10 * N((20, 60)), 0, .7))
    sh.put("wood", c, .72, 0, .5 * g)
    # ---- flexible posts: bottom of the picture = road
    for k in range(3):
        s, w, h = sh.at(f"post{k}")
        N = lambda q: noise(rng, h, w, q, ("nearest", "wrap"))
        z = np.linspace(.90, 0, h)[:, None] * np.ones(w)
        age = (.25, .6, 1.)[k]
        c = lin("#e3e2da") * (1 + .03 * N(24)[..., None])
        for z0 in (.70, .56):  # reflecting bands
            b = np.clip(np.minimum(z - z0, z0 + .075 - z) * 500, 0, 1)
            yy, xx = np.mgrid[0:h, 0:w]
            hexa = ((xx // 4 + yy // 4) % 2) * .06
            c = mix(c, lin("#f4f3ee") * (1 - hexa[..., None]), b)
            c = mix(c, lin("#8f8c86"), np.clip(1 - np.abs(np.minimum(z - z0, z0 + .075 - z)) * 900, 0, 1) * .5)
        c = mix(c, lin("#777067"), age * (.12 + .35 * np.clip(1 - z / .35, 0, 1) * np.clip(.7 + .4 * N((30, 12)), 0, 1.3)))
        rub = np.clip(N((5, 20)) - 1.2 + .5 * age, 0, 1) * np.exp(-((z - .38) / .22) ** 2)  # tyres and bumpers
        c = mix(c, lin("#191919"), np.clip(rub * 1.5 * age, 0, .9))
        run = np.clip(N((70, 2)) - .6, 0, 2)
        c = mix(c, lin("#5c554b"), .22 * run * age)
        blue = np.clip(N((12, 4)) - 2.4, 0, 1) * age
        c = mix(c, lin("#2a4a7a"), blue)
        c = c * np.where(z < .022, .25, 1)[..., None]
        sh.put(f"post{k}", c, np.clip(.45 + .15 * age + .2 * rub, .2, .95), 0, -.5 * rub + .1 * N(3))
    for k in (0, 1):
        sh.drawn(f"meter{k}", meter(k), 4, .45, .42)
        sh.drawn(f"flag{k}", flag(k), 4, .45, .35)

    def tag(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#f2c51b")
        words(d, "417-0826", w / 2, h * .36, h * .30, "#111111", width=w * .86); words(d, "BROKEN?  CALL 415 555 0119", w / 2, h * .76, h * .13, "#111111", width=w * .86)

    def back(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#33373a")
        for i in range(6):
            for j in range(4):
                d.rectangle([w * (.10 + .137 * i), h * (.10 + .13 * j), w * (.225 + .137 * i), h * (.22 + .13 * j)], fill="#101a30")
                for q in range(1, 4):
                    x = w * (.10 + .137 * i + .031 * q); d.line([x, h * (.10 + .13 * j), x, h * (.22 + .13 * j)], fill="#54617c", width=z // 2)
        d.ellipse([w * .40, h * .72, w * .60, h * .92], fill="#9a9da0"); d.rectangle([w * .485, h * .77, w * .515, h * .87], fill="#101010")
        return [((w * .10, h * .10, w * .91, h * .61), .6, .08), ((w * .40, h * .72, w * .60, h * .92), 1., .3)]
    sh.drawn("metertag", tag, 4, .5); sh.drawn("meterback", back, 4, .5)
    sh.drawn("pay", pay, 3, .45); sh.drawn("times", times, 4, .3); sh.drawn("mail", mail, 4, .4); sh.drawn("alarm", alarm, 4, .6, .5); sh.drawn("rackface", rackface, 3, .3, .15)

    def side(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#4d5b69")
        d.ellipse([w * .2, h * .10, w * .8, h * .10 + w * .6], fill="#1b4c8c", outline="#ffffff", width=8); words(d, "P", w * .5, h * .10 + w * .3, w * .32, "#ffffff")
        words(d, "PAY AT ANY", w / 2, h * .53, h * .040, "#e8ecef", width=w * .8); words(d, "MACHINE", w / 2, h * .60, h * .040, "#e8ecef", width=w * .8)

    def badge(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#1b4c8c"); d.rounded_rectangle([w * .06, h * .06, w * .94, h * .94], 30, outline="#ffffff", width=10); words(d, "P", w / 2, h * .5, h * .5, "#ffffff")

    def solar(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#c6cacc")
        for i in range(4):
            for j in range(4):
                x, y, q = w * (.04 + .235 * i), h * (.04 + .235 * j), w * .215
                d.rounded_rectangle([x, y, x + q, y + q], 14, fill="#0d1730")
                for t in (.3, .7):
                    d.line([x + q * t, y, x + q * t, y + q], fill="#9aa4b4", width=3)
                for t in np.arange(.08, 1, .1):
                    d.line([x, y + q * t, x + q, y + q * t], fill="#26324e", width=1)

    def belly(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#2c5a43")
        words(d, "THROW IT IN", w / 2, h * .16, h * .085, "#f0ead8", "BebasNeue", width=w * .84); words(d, "the sun does the rest", w / 2, h * .28, h * .045, "#cfe0c8", "Pacifico", width=w * .8)
        d.ellipse([w * .33, h * .40, w * .67, h * .40 + w * .34], fill="#e8b71c")
        for a in np.arange(12) * np.pi / 6:
            cx, cy = w * .5, h * .40 + w * .17
            d.line([cx + np.cos(a) * w * .20, cy + np.sin(a) * w * .20, cx + np.cos(a) * w * .27, cy + np.sin(a) * w * .27], fill="#e8b71c", width=10)
        words(d, "NO MATTRESSES", w / 2, h * .90, h * .035, "#f0ead8", width=w * .7)

    def hyd(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#1f4f94"); words(d, "HP 12", w / 2, h / 2, h * .40, "#ffffff", width=w * .8)

    def screen(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#0f1c26"); words(d, "3 MIN", w / 2, h * .5, h * .4, "#f0a326", "ShareTechMono", width=w * .8)

    def city(d, w, h, z):  # a map with a pin
        d.rectangle([0, 0, w, h], fill="#dfe6dc")
        r = np.random.default_rng(5)
        for t in np.arange(-w, 2 * w, w / 11):
            d.line([t, 0, t + w * .25, h], fill="#ffffff", width=5); d.line([0, t, w, t - h * .18], fill="#ffffff", width=5)
        d.line([0, h * .85, w, h * .15], fill="#e8b23c", width=14); d.polygon([(0, 0), (w * .35, 0), (0, h * .4)], fill="#9cc3d6"); d.rectangle([w * .55, h * .55, w * .85, h * .75], fill="#b9d3a4")
        for _ in range(9):
            x, y = r.uniform(.1, .9) * w, r.uniform(.1, .9) * h; d.ellipse([x - 9, y - 9, x + 9, y + 9], fill="#8f1d1f")

    def bike(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#d7d9d8"); words(d, "harbor wheels", w * .30, h * .5, h * .46, "#1f4f94", "Fredoka", width=w * .5); d.rectangle([w * .60, 0, w, h], fill="#1f4f94"); words(d, "HW-20713", w * .80, h * .5, h * .40, "#ffffff", width=w * .3)

    def kiosk(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#1f4f94")
        words(d, "harbor", w / 2, h * .06, h * .05, "#ffffff", "Fredoka"); words(d, "wheels", w / 2, h * .115, h * .05, "#ffffff", "Fredoka")
        d.rectangle([w * .08, h * .17, w * .92, h * .60], fill="#dfe6dc")
        for t in np.arange(-w, 2 * w, w / 7):
            d.line([w * .08, h * .3 + t, w * .92, h * .2 + t], fill="#ffffff", width=5) if h * .2 < h * .2 + t < h * .5 else None
        d.ellipse([w * .4, h * .34, w * .5, h * .34 + w * .1], fill="#d2342b")
        for i, t in enumerate(("1  FIND A BIKE", "2  SCAN THE CODE", "3  PUSH IT BACK IN")):
            words(d, t, w * .10, h * (.68 + .07 * i), h * .028, "#ffffff", at="lm", width=w * .8)
        words(d, "$4 TO UNLOCK", w / 2, h * .93, h * .03, "#e8b23c")
    sh.drawn("payside", side, 3, .5); sh.drawn("pbadge", badge, 3, .4); sh.drawn("solar", solar, 3, .35, .10); sh.drawn("belly", belly, 3, .5); sh.drawn("hyd", hyd, 4, .5); sh.drawn("screen", screen, 4, .2, .1)
    sh.drawn("glassface", city, 3, .3, .2); sh.drawn("bike", bike, 3, .4); sh.drawn("kiosk", kiosk, 3, .4)

    def wcsign(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#0d3b2a"); d.rounded_rectangle([w * .012, h * .05, w * .988, h * .95], 24, outline="#d8c78a", width=6)
        words(d, "PUBLIC TOILET", w * .60, h * .38, h * .42, "#f3efe0", width=w * .66); words(d, "BAÑO   \u2022   FREE   \u2022   OPEN 6 TO 10", w * .60, h * .75, h * .17, "#d8c78a", width=w * .66)
        for x, skirt in ((.085, 0), (.175, 1)):
            x *= w; r = h * .085
            d.ellipse([x - r, h * .17, x + r, h * .17 + 2 * r], fill="#f3efe0")
            d.polygon([(x - r * .8, h * .36), (x + r * .8, h * .36), (x + r * 2.0, h * .66), (x - r * 2.0, h * .66)] if skirt else [(x - r * 1.5, h * .36), (x + r * 1.5, h * .36), (x + r * 1.1, h * .64), (x - r * 1.1, h * .64)], fill="#f3efe0")
            for a in (-1, 1):
                d.rectangle([x + a * r * .55 - r * .38, h * .62, x + a * r * .55 + r * .38, h * .86], fill="#f3efe0")

    def wcpanel(d, w, h, z):
        d.rectangle([0, 0, w, h], fill="#b9bdbf"); d.rounded_rectangle([w * .05, h * .05, w * .95, h * .95], 24, outline="#6d7275", width=5)
        for i, (t, c) in enumerate((("VACANT", "#2fae4e"), ("IN USE", "#5b1a17"), ("CLEANING", "#5a4712"))):
            y = h * (.16 + .115 * i); d.ellipse([w * .12, y - h * .035, w * .12 + h * .07, y + h * .035], fill=c); words(d, t, w * .27, y, h * .075, "#1b1d1e", at="lm", width=w * .6)
        d.ellipse([w * .34, h * .50, w * .66, h * .50 + w * .32], fill="#e7e9ea", outline="#4b5053", width=7); words(d, "PUSH", w * .5, h * .50 + w * .16, h * .085, "#1b1d1e")
        words(d, "DOOR OPENS BY ITSELF", w * .5, h * .88, h * .055, "#1b1d1e", width=w * .8)
        return [((w * .34, h * .50, w * .66, h * .50 + w * .32), .7, .2)]
    sh.drawn("wcsign", wcsign, 3, .4); sh.drawn("wcpanel", wcpanel, 3, .4)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    q8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
    q8(sh.C).save(folder / "kerb_c.png"); q8(np.stack([np.ones((S, S)), sh.R, sh.M], -1)).save(folder / "kerb_orm.png"); q8(normals(sh.H, .5) * .5 + .5).save(folder / "kerb_n.png")


if __name__ == "__main__":
    main(sys.argv[1])
