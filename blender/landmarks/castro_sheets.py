"""Sheets of the Castro Theatre: painted stucco, glazed tiles, the painted tin of the marquee and the blade, posters. All drawn here; film titles are invented.

  ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/castro_sheets.py [stucco stucco_rain tiles sign posters]
The rectangles on the atlases are in castro_atlas.json (name: x0, y0, x1, y1 in 0..1, v up)."""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import textures as T
from textures import np, nd, noise, blur, normal, save
from PIL import Image, ImageDraw, ImageFont, ImageFilter
T.R = np.random.default_rng(41)
R = T.R
HERE = Path(__file__).parent
ATLAS = HERE / "castro_atlas.json"
F = "/usr/share/fonts/truetype/dejavu/"
RED, GOLD, BLUE, CREAM, DARK = "#a3161b", "#d9a24a", "#4f86bd", "#efe6cf", "#54161a"


def lin(a):
    a = np.asarray(a, np.float32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def book(sheet, cells, N, M):
    d = json.loads(ATLAS.read_text()) if ATLAS.exists() else {}
    d[sheet] = {k: [round(x0 / N, 6), round(1 - y1 / M, 6), round(x1 / N, 6), round(1 - y0 / M, 6)] for k, (x0, y0, x1, y1) in cells.items()}
    ATLAS.write_text(json.dumps(d, indent=1))


class Art:
    """drawing in metres, y up, three times finer than the sheet"""

    def __init__(self, w, h, s, bg, k=3):
        self.w, self.h, self.s, self.k = w, h, s * k, k
        self.im = Image.new("RGB", (round(w * self.s), round(h * self.s)), bg)
        self.d = ImageDraw.Draw(self.im)
        self.z = Image.new("L", self.im.size, 0)      # height, 0..255
        self.dz = ImageDraw.Draw(self.z)
        self.e = Image.new("RGB", self.im.size, 0)    # light it gives off
        self.de = ImageDraw.Draw(self.e)

    def p(self, pts):
        return [(x * self.s, (self.h - y) * self.s) for x, y in pts]

    def poly(self, pts, c, z=None, e=None):
        q = self.p(pts)
        self.d.polygon(q, fill=c)
        if z is not None:
            self.dz.polygon(q, fill=z)
        if e:
            self.de.polygon(q, fill=e)

    def rect(self, x0, y0, x1, y1, c, z=None, e=None):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], c, z, e)

    def line(self, pts, w, c, z=None):
        q = self.p(pts)
        self.d.line(q, fill=c, width=max(1, round(w * self.s)), joint="curve")
        if z is not None:
            self.dz.line(q, fill=z, width=max(1, round(w * self.s)), joint="curve")

    def ell(self, x, y, rx, ry, c, w=None, z=None):
        a, b = self.p([(x - rx, y + ry), (x + rx, y - ry)])
        if w:
            self.d.ellipse([a, b], outline=c, width=max(1, round(w * self.s)))
        else:
            self.d.ellipse([a, b], fill=c)
            if z is not None:
                self.dz.ellipse([a, b], fill=z)

    def spiral(self, x, y, r, turns, a0, d, w, c, z=None):
        n = int(30 * turns)
        self.line([(x + r * (1 - .85 * i / n) * math.cos(math.radians(a0 + d * 360 * turns * i / n)), y + r * (1 - .85 * i / n) * math.sin(math.radians(a0 + d * 360 * turns * i / n))) for i in range(n + 1)], w, c, z)

    def text(self, x, y, s, h, c, font="DejaVuSansCondensed-Bold.ttf", squeeze=1.0, jitter=0.0, anchor="m", space=0.0, z=None):
        """a line with its middle (or left end) at x, foot at y, capitals h high"""
        f = ImageFont.truetype(F + font, int(h * self.s / .73))
        W = [f.getlength(q) * squeeze + space * self.s for q in s]
        px = x * self.s - (sum(W) / 2 if anchor == "m" else 0)
        for q, w in zip(s, W):
            if q != " ":
                g = Image.new("L", (int(f.getlength(q)) + 8, int(h * self.s * 1.7)), 0)
                ImageDraw.Draw(g).text((4, h * self.s * 1.25), q, font=f, fill=255, anchor="ls")
                g = g.resize((max(1, int(g.width * squeeze)), g.height), Image.LANCZOS)
                if jitter:
                    g = g.rotate(R.normal(0, jitter * 60), Image.BICUBIC)
                at = (int(px), int((self.h - y) * self.s - h * self.s * 1.25 + (R.normal(0, jitter) * self.s * h if jitter else 0)))
                self.im.paste(Image.new("RGB", g.size, c), at, g)
                self.e.paste(Image.new("RGB", g.size, (4, 4, 4)), at, g)
                if z is not None:
                    self.z.paste(Image.new("L", g.size, z), at, g)
            px += w

    def done(self):
        n = (round(self.w * self.s / self.k), round(self.h * self.s / self.k))
        return [np.asarray(i.resize(n, Image.LANCZOS)) for i in (self.im, self.z, self.e)]


def stucco(n=1024):
    """1.6 m: sand finish under many coats of paint, hairline cracks, a little dust"""
    g = nd.gaussian_filter(R.standard_normal((n, n)), 1.3, mode="wrap")
    g /= g.std()
    lump = nd.gaussian_filter(R.standard_normal((n, n)), (3.4, 4.2), mode="wrap")
    lump /= lump.std()
    slow = noise(n, 2.4)
    a = noise(n, 1.9, 2)
    crack = np.clip(1 - np.abs(a - .5) / .0045, 0, 1) * (noise(n, 2.2, 2) > .62)
    st = noise(n, 2.0, 2, 1, 7)
    c = .755 * (1 + .012 * g + .05 * (slow - .5) - .10 * np.clip(st - .55, 0, 1) - .30 * blur(crack, .7))
    c = c[..., None] * (1 + (noise(n, 2.2)[..., None] - .5) * np.array([.02, .0, -.05]))
    h = .00020 * np.tanh(g * .9) + .00036 * lump + .003 * (noise(n, 2.3, 3) - .5) - .0010 * blur(crack, .8)
    save("stucco", c, 1, np.clip(.72 + .05 * g * .3 + .08 * (slow - .5), 0, 1), 0, normal(h, n / 1.6 * 1.3), q=80, nq=82)


def stucco_rain(n=2048, m=1024):
    """3.2 m wide, 1.6 m high: soot under a ledge and what the rain draws down from it"""
    g = nd.gaussian_filter(R.standard_normal((m, n)), 1.3, mode="wrap")
    g /= g.std()
    lump = nd.gaussian_filter(R.standard_normal((m, n)), (3.4, 4.2), mode="wrap")
    lump /= lump.std()
    y = np.linspace(0, 1, m)[:, None] * 1.6
    x = np.arange(n)[None] / 640
    wob = nd.gaussian_filter1d(nd.gaussian_filter(R.standard_normal((m, n)), (50, 2), mode="wrap"), 5, axis=0)
    wob = wob / wob.std() * .005
    s = np.zeros((m, n), np.float32)
    for i in range(130):
        cx, w, L, k = R.uniform(0, 3.2), R.uniform(.004, .035), R.uniform(.15, 1.5) * R.uniform(.4, 1), R.uniform(.08, .42)
        d = np.abs((x + wob - cx + 1.6) % 3.2 - 1.6)
        s += np.exp(-(d / (w * (1 + .3 * y))) ** 2) * k * np.clip(1 - y / L, 0, 1) ** .8
    s += .30 * np.clip(1 - y / (.05 + .16 * noise(n, 1.8, 2, m=m)[0:1]), 0, 1)
    s = np.clip(s, 0, .75)
    c = .755 * (1 + .012 * g + .04 * (noise(n, 2.4, m=m) - .5))
    c = c[..., None] * (1 - s[..., None] * np.array([.62, .68, .76]))
    h = .00020 * np.tanh(g * .9) + .00036 * lump
    save("stucco_rain", c, 1, np.clip(.72 + .10 * s, 0, 1), 0, normal(h, 640 * 1.3), q=78, nq=80)


# ------------------------------------------------------------------ tiles, 1000 px per metre

def tiles(N=2048):
    S = 1000
    im, z = Image.new("RGB", (N, N), "#777"), Image.new("L", (N, N), 0)
    rough = np.full((N, N), .55, np.float32)
    cells = {}

    def put(name, art, x, y, r=.16):
        a, h, _ = art.done()
        im.paste(Image.fromarray(a), (x, y))
        z.paste(Image.fromarray(h), (x, y))
        rough[y:y + a.shape[0], x:x + a.shape[1]] = np.where(h > 90, r, .85)
        cells[name] = (x, y, x + a.shape[1], y + a.shape[0])

    def wall(w, h, q, pick, art=None, x0=0, y0=0, gap=.004):
        A = art or Art(w, h, S, "#a89e8c")
        for i in range(round(w / q)):
            for j in range(round(h / q)):
                x, y = x0 + i * q, y0 + j * q
                b = gap / 2
                A.rect(x + b, y + b, x + q - b, y + q - b, pick(i, j), 200)
        return A
    shade = lambda c, k: "#%02x%02x%02x" % tuple(int(max(0, min(255, v * k * 255))) for v in c)
    blues = [(.075, .125, .29), (.06, .10, .24), (.10, .17, .34), (.07, .16, .27), (.05, .08, .19), (.11, .20, .36)]
    put("dado", wall(1.0, .8, .1, lambda i, j: shade(blues[R.integers(len(blues))], R.uniform(.72, 1.2))), 0, 0, .13)

    def star(A, x, y, q, k):
        """one painted tile of .15 m"""
        b, m = .002, q / 2
        bg = ("#e9dcb8", "#27406f", "#7c2a24", "#d9b765")[k % 4]
        fg = ("#27406f", "#e3c777", "#e9dcb8", "#7c2a24")[k % 4]
        A.rect(x + b, y + b, x + q - b, y + q - b, bg, 200)
        c = (x + m, y + m)
        P = lambda r, a: (c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a)))
        n = (8, 4, 8, 4)[k % 4]
        A.poly([P(m * (.92 if i % 2 == 0 else .42), 360 / (2 * n) * i + (45 if n == 4 else 0)) for i in range(2 * n)], fg, 205)
        A.ell(*c, m * .34, m * .34, bg)
        A.ell(*c, m * .20, m * .20, ("#b5532b", "#7c2a24", "#27406f", "#2f6a4d")[k % 4])
        for a in (45, 135, 225, 315):
            A.ell(*P(m * 1.05, a), m * .16, m * .16, fg)
        A.rect(x + b, y + b, x + q - b, y + b + .003, fg)
        A.rect(x + b, y + q - b - .003, x + q - b, y + q - b, fg)
    A = Art(1.2, .15, S, "#a89e8c")
    for i in range(8):
        star(A, i * .15, 0, .15, i % 4)
    put("stars", A, 0, 970)
    A = Art(1.2, .16, S, "#a89e8c")  # white vine on blue
    for i in range(8):
        A.rect(i * .15 + .002, .002, i * .15 + .148, .158, shade((.86, .84, .76), R.uniform(.92, 1.02)), 200)
    A.rect(0, .012, 1.2, .022, "#27406f")
    A.rect(0, .138, 1.2, .148, "#27406f")
    A.line([(i / 200 * 1.2, .08 + .032 * math.sin(i / 200 * 1.2 / .30 * 2 * math.pi)) for i in range(201)], .007, "#27406f")
    for i in range(16):
        x = .0375 + i * .075
        s = 1 if i % 4 < 2 else -1
        A.ell(x, .08 + s * -.018, .017, .024, "#3c6ea0")
        A.ell(x + .012, .08 + s * .012, .010, .010, "#b5532b")
    put("vine", A, 0, 1130)
    A = Art(1.2, .10, S, "#a89e8c")  # rope that frames the poster cases
    for i in range(12):
        A.rect(i * .1 + .002, .002, i * .1 + .098, .098, "#1d1b1a", 200)
    for i in range(30):
        x = i * .04
        A.poly([(x + .002, .025), (x + .022, .025), (x + .038, .075), (x + .018, .075)], "#cfb27a" if i % 2 else "#8c6a3a", 235)
    put("rope", A, 0, 1300)
    # floor: red quarry tiles laid across, small painted ones at the corners
    A = Art(.96, .96, S, "#6f665b")
    for i in range(4):
        for j in range(4):
            x, y = i * .24, j * .24
            for (a, b, c, d) in ((0, 0, .16, .16), (.16, 0, .24, .16), (0, .16, .16, .24)):
                k = R.uniform(.75, 1.12)
                A.rect(x + a + .004, y + b + .004, x + c - .004, y + d - .004, shade((.44, .20, .13), k), 190)
            A.rect(x + .164, y + .164, x + .236, y + .236, ("#22406b", "#caa85a", "#2f5a4a")[(i + 2 * j) % 3], 200)
            A.ell(x + .20, y + .20, .018, .018, "#e2d6b2")
    put("floor", A, 1060, 0, .42)
    # medallion of the ticket booth and the arches over the doors
    A = Art(.62, .80, S, "#a89e8c")
    wall(.62, .80, .1, lambda i, j: shade((.80, .70, .48), R.uniform(.9, 1.05)), A)
    for r, c in ((.27, "#7c2a24"), (.245, "#e0c178"), (.20, "#27406f"), (.165, "#e9dcb8")):
        A.ell(.31, .42, r, r * 1.15, c)
    for i in range(12):
        t = math.radians(30 * i)
        A.ell(.31 + .115 * math.cos(t), .42 + .132 * math.sin(t), .024, .034, "#7c2a24" if i % 2 else "#3c6ea0")
    A.ell(.31, .42, .06, .07, "#2f6a4d")
    A.ell(.31, .42, .03, .035, "#e0c178")
    for x in (.02, .58):
        A.rect(x, .02, x + .02, .78, "#27406f")
    for y in (.02, .76):
        A.rect(.02, y, .60, y + .02, "#27406f")
    put("booth", A, 1400, 970)
    for v in range(2):  # half round: cream field, painted vase and scrolls in black and ochre
        w, h = 1.6, .82
        A = Art(w, h, 430, "#3a1512")
        c = w / 2
        ring = lambda r: [(c + r * math.cos(math.radians(a)), .02 + r * math.sin(math.radians(a))) for a in range(0, 181, 4)]
        for r, q, t in ((.79, "#1c1716", 210), (.765, "#c79a4c", 220), (.71, "#231c1a", 200), (.69, "#dcc68f", 190)):
            A.poly(ring(r), q, t)
        for i in range(19):
            a = math.radians(5 + 170 * i / 18)
            A.ell(c + .737 * math.cos(a), .02 + .737 * math.sin(a), .017, .017, "#5d2a1b", z=240)
        ink, oc = "#2a201c", "#a8702d"
        for q in (-1, 1):
            A.spiral(c + q * .38, .21, .14, 1.6, 90, q, .022, ink)
            A.spiral(c + q * .53, .12, .08, 1.4, 90, q, .015, oc)
            A.spiral(c + q * .27, .45, .10, 1.5, 200 if q < 0 else -20, -q, .018, ink)
            A.line([(c + q * .06, .08), (c + q * .20, .04), (c + q * .36, .06)], .018, oc)
            for i in range(6):
                a = 62 + i * 15
                A.ell(c + q * (.22 + .055 * i), .34 - .03 * i + .02 * (i % 2), .022, .034, oc if i % 2 else ink)
        if v == 0:  # vase
            A.poly([(c - .05, .05), (c + .05, .05), (c + .03, .13), (c + .12, .26), (c + .13, .38), (c + .07, .44), (c + .09, .50), (c - .09, .50), (c - .07, .44), (c - .13, .38), (c - .12, .26), (c - .03, .13)], ink, 200)
            A.rect(c - .115, .30, c + .115, .33, oc)
            A.ell(c, .57, .05, .06, oc)
            A.ell(c - .07, .55, .035, .04, ink)
            A.ell(c + .07, .55, .035, .04, ink)
        else:       # round shield
            A.ell(c, .33, .16, .18, ink)
            A.ell(c, .33, .125, .145, "#dcc68f")
            A.ell(c, .33, .075, .09, oc)
            A.ell(c, .33, .03, .035, ink)
        put(f"lunette{v}", A, (0, 698)[v], 1412, .34)
    # wood of the doors
    A = Art(.9, .5, S // 2, "#3b2013")
    for i in range(160):
        x = R.uniform(0, .5)
        A.line([(k * .05, x + .006 * math.sin(k / 3 + i)) for k in range(19)], R.uniform(.001, .005), shade((.24 * R.uniform(.7, 1.3), .125 * R.uniform(.7, 1.25), .07), 1), 160)
    put("wood", A, 0, 1786, .38)
    c = lin(np.asarray(im))
    h = blur(np.asarray(z, np.float32) / 255, 1.4)
    wear = noise(N, 2.0)
    fine = noise(N, 1.2, 8)
    dirt = np.clip(blur(1 - h, 6) * 1.2 - .1, 0, 1) * (.35 + .4 * wear)
    c = c * (1 + .10 * (wear[..., None] - .5)) * (1 - .45 * dirt[..., None] * np.array([.85, .95, 1.1]))
    save("tiles", c, 1, np.clip(rough + .22 * np.clip(wear - .5, 0, 1) + .30 * dirt + .06 * (fine - .5), 0, 1), 0, normal(h * .0022 + .0006 * blur(noise(N, 2.2, 6), 2), 1000 * 1.0), q=84, nq=84)
    book("tiles", cells, N, N)


# ------------------------------------------------------------------ marquee and blade

def zigzag(A, x0, x1, y0, h, n, c, w, z=None):
    s = (x1 - x0) / n
    A.line([(x0 + s * i / 2, y0 + (h if i % 2 else 0)) for i in range(2 * n + 1)], w, c, z)


def rough_paint(c, k=1.0):
    n = noise(2048, 2.1)
    return c * (1 + .14 * k * (n[..., None] - .5))


def sign(N=2048):
    S = 178
    im, z, e = Image.new("RGB", (N, N), DARK), Image.new("L", (N, N), 0), Image.new("RGB", (N, N), 0)
    cells = {}

    def put(name, A, x, y):
        a, h, g = A.done()
        for t, q in ((im, a), (z, h), (e, g)):
            t.paste(Image.fromarray(q), (x, y))
        cells[name] = (x, y, x + a.shape[1], y + a.shape[0])
    # header of the front, 9.2 m wide; the outline is cut by the mesh
    W, H = 9.2, 1.62
    A = Art(W, H, S, RED)
    c = W / 2
    A.rect(0, 0, W, .05, GOLD, 160)
    A.rect(0, .05, W, .13, BLUE, 120)
    zigzag(A, 0, W, .07, .09, 46, GOLD, .022, 170)
    for q in (-1, 1):
        for i in range(5):  # diamonds
            x, y = c + q * (2.10 + i * .52), .54
            for r, k in ((.27, GOLD), (.225, RED if i % 2 else BLUE), (.15, "#caa9b4" if i % 2 == 0 else CREAM), (.09, RED if i % 2 == 0 else GOLD)):
                A.poly([(x - r, y), (x, y - r * 1.12), (x + r, y), (x, y + r * 1.12)], k, 150)
        zigzag(A, c + q * 1.86, c + q * 4.6, .80, .16, 9, GOLD, .05, 180)
        A.spiral(c + q * 1.62, .70, .19, 1.6, 90, -q, .05, GOLD, 190)
        A.spiral(c + q * .95, 1.02, .17, 1.6, 270, q, .05, GOLD, 190)
        A.poly([(c + q * 1.30, .25), (c + q * 1.46, .30), (c + q * 1.38, .50), (c + q * 1.48, .72), (c + q * 1.30, .78), (c + q * 1.20, .52)], BLUE, 150)
        A.line([(c + q * 1.62, .88), (c + q * 1.25, .98), (c + q * .95, 1.18), (c + q * .55, 1.28), (c + q * .22, 1.50), (c, 1.56)], .055, GOLD, 200)
    A.poly([(c - .16, .98), (c + .16, .98), (c + .10, 1.18), (c + .18, 1.40), (c, 1.50), (c - .18, 1.40), (c - .10, 1.18)], BLUE, 150)
    A.line([(c, 1.0), (c, 1.45)], .03, GOLD)
    put("head", A, 0, 0)
    # header of the sides, 4.07 m
    A = Art(4.07, 1.02, S, RED)
    A.rect(0, 0, 4.07, .05, GOLD, 160)
    n = 7
    s = 4.07 / n
    for i in range(n):
        x = s * i
        A.poly([(x, .05), (x + s, .05), (x + s, .28), (x + s * .75, .52), (x + s * .62, .36), (x + s / 2, .60), (x + s * .38, .36), (x + s * .25, .52), (x, .28)], BLUE, 120)
        A.poly([(x + s * .30, .05), (x + s * .70, .05), (x + s / 2, .38)], RED, 90)
        for dy, w, k in ((.0, .06, GOLD), (-.10, .025, "#e8c98a")):
            A.line([(x, .36 + dy), (x + s / 2, .90 + dy), (x + s, .36 + dy)], w, k, 190)
    put("side", A, 0, 300)
    # hexagons and crosses under the boards: 4.6 m, seamless
    A = Art(4.6, .48, S, RED)
    A.rect(0, 0, 4.6, .035, GOLD, 170)
    A.rect(0, .445, 4.6, .48, GOLD, 170)
    n = 6
    s = 4.6 / n
    for i in range(-1, n + 1):
        x, y = s * (i + .5), .24
        for hw, hh, k in ((.27, .165, GOLD), (.215, .115, RED), (.16, .075, "#7a2a55"), (.12, .045, RED)):
            A.poly([(x - hw, y), (x - hw * .62, y - hh), (x + hw * .62, y - hh), (x + hw, y), (x + hw * .62, y + hh), (x - hw * .62, y + hh)], k, 170)
        x += s / 2
        for q in (-1, 1):
            A.line([(x - .10, y - q * .165), (x + .10, y + q * .165)], .050, BLUE, 150)
    put("band", A, 760, 300)
    # reader boards: milky glass in rails, black letters
    milk, line_ = "#e9e6d6", "#8d8877"

    def board(name, w, lines, x, y, h=.95, sq=.86, lh=None):
        A = Art(w, h, S, milk)
        A.rect(0, 0, w, h, milk, 90, (238, 232, 205))
        k = len(lines)
        for i in range(k + 1):
            yy = .035 + (h - .07) * i / k
            A.rect(0, yy - .010, w, yy + .010, line_, 150, (120, 115, 95))
        for i in range(int(w / 1.15)):  # joints of the glass, tubes behind it
            A.rect(w * (i + .5) / int(w / 1.15) - .004, 0, w * (i + .5) / int(w / 1.15) + .004, h, "#b9b4a2", None, (150, 145, 120))
        for i, t in enumerate(lines):
            lh_ = (h - .07) / k * .66
            A.text(w / 2, h - .035 - (h - .07) * (i + 1) / k + lh_ * .24, t, lh_, "#17161a", squeeze=sq, jitter=.006, space=.02, z=170)
        put(name, A, x, y)
    board("read", W, ["THE LAST CABLE CAR HOME   7:00", "MIDNIGHT ON LIBERTY STREET   9:30"], 0, 500)
    board("read_l", 4.07, ["SATURDAY MATINEE", "THE PAPER LANTERN", "2:00   ALL SEATS $6"], 0, 680, sq=.78)
    board("read_r", 4.07, ["ORGAN MUSIC", "BEFORE EVERY SHOW", "DOORS OPEN 6:15"], 740, 680, sq=.80)
    # face of the blade, 2.2 x 12.1 m, lying on its side
    W, H = 2.2, 12.1
    A = Art(W, H, 160, RED)
    A.rect(0, 0, W, H, GOLD, 120)
    A.poly([(.10, .75), (.40, .10), (1.80, .10), (2.10, .75), (2.10, 11.25), (1.75, 11.9), (.45, 11.9), (.10, 11.25)], BLUE, 130)
    A.poly([(.17, .85), (.50, .30), (1.70, .30), (2.03, .85), (2.03, 11.15), (1.70, 11.65), (.50, 11.65), (.17, 11.15)], GOLD, 140)
    A.poly([(.21, .88), (.52, .36), (1.68, .36), (1.99, .88), (1.99, 11.12), (1.68, 11.58), (.52, 11.58), (.21, 11.12)], RED, 110)
    for q in (-1, 1):
        for y, d in ((11.02, 1), (.98, -1)):
            A.spiral(1.1 + q * .62, y, .22, 1.7, 90 * d, q * d, .055, BLUE, 190)
        for i in range(17):  # small scrolls along the edge
            A.ell(1.1 + q * .935, 1.35 + i * .59, .045, .13, BLUE, z=170)
    A.poly([(1.1, 11.52), (1.38, 11.25), (1.28, 10.92), (1.1, 10.80), (.92, 10.92), (.82, 11.25)], BLUE, 170)
    A.poly([(1.1, .40), (1.36, .68), (1.1, .96), (.84, .68)], GOLD, 180)
    A.poly([(1.1, .52), (1.25, .68), (1.1, .84), (.95, .68)], RED, 190)
    a = A.done()
    for t, q in ((im, a[0]), (z, a[1]), (e, a[2])):
        t.paste(Image.fromarray(np.rot90(q).copy()), (0, 900))
    cells["blade"] = (0, 900, a[0].shape[0], 900 + a[0].shape[1])
    # corner posts: .42 x 2.35
    A = Art(.42, 2.35, S, RED)
    for x in (.03, .39):
        A.line([(x, 0), (x, 2.35)], .03, GOLD, 180)
    for i in range(5):
        A.spiral(.21, .42 + i * .40, .13, 1.5, 90, 1 if i % 2 else -1, .035, BLUE if i % 2 else GOLD, 190)
    A.spiral(.21, .19, .16, 1.7, 90, 1, .04, "#c8424a", 190)
    put("post", A, 1960, 20)
    c = lin(np.asarray(im))
    c = np.clip(rough_paint(c), 0, 1)
    h = blur(np.asarray(z, np.float32) / 255, 1.2)
    streak = noise(N, 2.0, 2, 1, 10)
    dirt = np.clip(streak - .52, 0, 1) * .8 + np.clip(blur(h, 4) - h, 0, 1) * 1.2
    lit = np.asarray(e, np.float32).max(-1) / 255
    c *= 1 - np.clip(dirt, 0, .6)[..., None] * np.array([.7, .8, .9]) * (1 - .7 * lit[..., None])
    E = lin(np.asarray(e)) * (1 + .22 * (noise(N, 2.0, 2, 6, 1)[..., None] - .5))
    save("castro_sign", c, 1, np.clip(.34 + .5 * dirt, 0, 1), 0, normal(h * .006, S * 1.0), E, q=86, nq=80)
    book("sign", cells, N, N)


# ------------------------------------------------------------------ posters, 520 px per metre and more

def posters():
    """four film posters of .69 x 1.04 m and the heads of the cases"""
    N, M, S = 2048, 1024, 720
    im = Image.new("RGB", (N, M), "#14161c")
    cells = {}

    def sky(A, stops):
        n = A.im.height
        y = np.linspace(0, 1, n)
        rgb = np.stack([np.interp(y, [s[0] for s in stops], [int(s[1][k:k + 2], 16) for s in stops]) for k in (1, 3, 5)], -1)
        a = np.repeat(rgb[:, None], A.im.width, 1)
        a = a + R.normal(0, 3.0, a.shape)
        A.im.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    w, h = .69, 1.04

    def small(A, y, c, rows):
        for i, t in enumerate(rows):
            A.text(w / 2, y - i * .026, t, .013, c, "DejaVuSansCondensed.ttf", .62, space=.0008)
    P = []
    A = Art(w, h, S, "#000", 2)  # cable car on a hill in the evening
    sky(A, [(0, "#1b2547"), (.35, "#6a3f6b"), (.62, "#e07a3f"), (.8, "#f3b45c"), (1, "#f3b45c")])
    A.ell(.47, .46, .13, .13, "#ffdf9a")
    for k, (c, y0, a) in enumerate((("#7e4a5e", .40, .05), ("#4b3157", .30, .06), ("#221b38", .16, .04))):
        x = np.linspace(0, w, 60)
        A.poly([(0, 0)] + [(float(q), y0 + a * math.sin(q * 9 + k * 2) + .10 * q * (1 - k)) for q in x] + [(w, 0)], c)
        for q in np.arange(.01, w, .045):
            hh = R.uniform(.02, .06)
            yy = y0 + a * math.sin(q * 9 + k * 2) + .10 * q * (1 - k) - .02
            A.rect(q, yy, q + .034, yy + hh + .02, c)
            if k:
                A.rect(q + .010, yy + hh * .5, q + .016, yy + hh * .5 + .010, "#ffd27a")
    A.poly([(0, 0), (w, 0), (w, .10), (0, .22)], "#0d0b18")
    A.poly([(.18, .175), (.44, .135), (.46, .285), (.20, .325)], "#7a1f1d")
    A.poly([(.17, .318), (.47, .272), (.47, .300), (.17, .346)], "#e2b255")
    for i in range(4):
        x = .205 + i * .062
        A.poly([(x, .245 - i * .0095), (x + .045, .238 - i * .0095), (x + .046, .300 - i * .0095), (x + .001, .307 - i * .0095)], "#ffd98a")
    A.text(w / 2, .925, "THE LAST", .050, "#fff1cf", "DejaVuSerifCondensed-Bold.ttf", .9, space=.006)
    A.text(w / 2, .835, "CABLE CAR HOME", .060, "#fff1cf", "DejaVuSerifCondensed-Bold.ttf", .74, space=.002)
    small(A, .075, "#e8d5b5", ["A STORY OF ONE NIGHT AND THREE HILLS", "MUSIC  I. MORENO   CAMERA  J. HALLORAN   WRITTEN BY  R. TAM"])
    P.append(A)
    A = Art(w, h, S, "#000", 2)  # rain at night: street, lamp, a figure with an umbrella
    sky(A, [(0, "#071019"), (.5, "#103042"), (.75, "#1d5160"), (1, "#0a1a24")])
    for i in range(9):
        r = .30 - i * .03
        k = i / 9
        A.ell(.50, .66, r, r, "#%02x%02x%02x" % (int(16 + 190 * k ** 2), int(48 + 130 * k ** 2), int(66 + 40 * k)))
    A.rect(.494, .16, .506, .66, "#05090c")
    A.ell(.50, .67, .030, .036, "#fff0b8")
    A.poly([(0, 0), (w, 0), (w, .15), (.42, .20), (.27, .20), (0, .14)], "#0a161d")
    A.poly([(.30, .0), (.52, .0), (.505, .18), (.495, .18)], "#8d8a5a")
    A.poly([(.20, .15), (.30, .15), (.285, .36), (.27, .41), (.235, .41), (.22, .36)], "#04070a")
    A.ell(.252, .435, .021, .026, "#04070a")
    A.poly([(.12, .46), (.16, .515), (.25, .54), (.34, .515), (.385, .46), (.34, .472), (.295, .458), (.25, .474), (.205, .458), (.165, .472)], "#a01c22")
    for i in range(240):
        x, y, l = R.uniform(0, w), R.uniform(.12, .98), R.uniform(.02, .05)
        A.line([(x, y), (x - l * .22, y - l)], .0011, "#4f8294")
    A.text(w / 2, .905, "MIDNIGHT", .078, "#e9423c", "DejaVuSansCondensed-Bold.ttf", .80, space=.004)
    A.text(w / 2, .835, "ON LIBERTY STREET", .034, "#d9ecef", "DejaVuSansCondensed-Bold.ttf", .84, space=.004)
    small(A, .075, "#9fc0c8", ["SHE KNEW EVERY DOOR.  ONE OF THEM KNEW HER.", "WITH  A. VALDEZ   P. OKAFOR   M. LINDQVIST"])
    P.append(A)
    A = Art(w, h, S, "#000", 2)  # paper lanterns over water
    sky(A, [(0, "#0f3b3a"), (.55, "#2d7a68"), (.72, "#e8c27a"), (1, "#d98b4a")])
    for x, y, r, c in ((.18, .70, .085, "#e8502f"), (.42, .60, .11, "#f2b134"), (.57, .78, .06, "#e8502f"), (.30, .84, .045, "#f7e3a1"), (.56, .47, .05, "#f7e3a1")):
        A.line([(x, y + r), (x + .01, 1.04)], .002, "#0a2524")
        A.ell(x, y, r, r * .86, c)
        for q in (-.55, 0, .55):
            A.ell(x, y, r * abs(q) + .002, r * .86, "#7b2415", .002)
        A.rect(x - r * .35, y - r * .92, x + r * .35, y - r * .80, "#0a2524")
        A.rect(x - r * .35, y + r * .80, x + r * .35, y + r * .92, "#0a2524")
    for i in range(26):
        y = .30 - i * .008
        A.line([(R.uniform(.05, .4), y), (R.uniform(.45, .65), y)], .0022, "#f2d08a" if i % 2 else "#a85a33")
    A.text(w / 2, .345, "THE PAPER", .046, "#0c2b2a", "DejaVuSerif-Bold.ttf", .8, space=.006)
    A.text(w / 2, .265, "LANTERN", .064, "#0c2b2a", "DejaVuSerif-Bold.ttf", .84, space=.004)
    small(A, .075, "#3a1a10", ["A FILM FOR CHILDREN AND THOSE WHO WERE", "SATURDAYS AT TWO"])
    P.append(A)
    A = Art(w, h, S, "#e9e0c8", 2)  # programme sheet
    A.rect(0, .86, w, h, "#7c1d20")
    A.text(w / 2, .935, "PROGRAM", .050, "#f2dfae", "DejaVuSerifCondensed-Bold.ttf", .92, space=.010)
    A.text(w / 2, .885, "DECEMBER AND JANUARY", .018, "#f2dfae", "DejaVuSansCondensed-Bold.ttf", .8, space=.003)
    names = ["THE LAST CABLE CAR HOME", "FOG AND SYCAMORES", "MIDNIGHT ON LIBERTY STREET", "THE PAPER LANTERN", "TWO KEYS FOR NOE", "AN ORCHARD IN WINTER", "THE SILENT ORGANIST", "LETTERS TO TWIN PEAKS", "HARBOR LIGHTS, PART TWO"]
    for i in range(3):
        for j in range(6):
            x, y = .035 + i * .215, .735 - j * .125
            A.rect(x, y, x + .19, y + .108, "#d8cdb0")
            c = [int(v) for v in R.integers(40, 170, 3)]
            A.rect(x + .005, y + .036, x + .185, y + .103, "#%02x%02x%02x" % tuple(c))
            A.poly([(x + .005, y + .036), (x + .185, y + .036), (x + .185, y + .036 + R.uniform(.01, .05)), (x + .10, y + .036 + R.uniform(.01, .06)), (x + .005, y + .036 + R.uniform(.01, .04))], "#%02x%02x%02x" % tuple(v // 2 for v in c))
            A.ell(x + R.uniform(.04, .15), y + .078, .012, .012, "#f1dfae")
            A.text(x + .095, y + .020, names[(i * 6 + j) % 9], .0085, "#2a1c18", "DejaVuSansCondensed-Bold.ttf", .60)
            A.text(x + .095, y + .006, f"{1 + i * 6 + j * 3} DEC   7:00  9:15", .0070, "#6a4a40", "DejaVuSansCondensed.ttf", .66)
    P.append(A)
    for i, A in enumerate(P):
        a = A.done()[0]
        im.paste(Image.fromarray(a), (i * 506, 0))
        cells[f"film{i}"] = (i * 506 + 1, 1, i * 506 + a.shape[1] - 1, a.shape[0] - 1)
    for i, t in enumerate(("Now Playing", "Coming Soon", "This Month")):
        A = Art(.90, .16, S, "#10131c", 2)
        A.rect(.0, .0, .90, .006, "#a98a4a")
        A.text(.45, .045, t, .068, "#efe7cf", "DejaVuSerifCondensed-Bold.ttf", .95, space=.004)
        a = A.done()[0]
        im.paste(Image.fromarray(a), (i * 660, 760))
        cells[f"head{i}"] = (i * 660, 760, i * 660 + a.shape[1], 760 + a.shape[0])
    for n, y, bg, fg, t, f in (("coffee", 880, "#1c4f9c", "#f4f1e6", "HARLOW & PIKE   COFFEE", "DejaVuSerifCondensed-BoldItalic.ttf"), ("nails", 951, "#17181b", "#e4d9bd", "ODETTE   NAILS & BROWS", "DejaVuSerifCondensed.ttf")):
        A = Art(2.6, .097, S, bg, 2)
        A.text(1.3, .022, t, .058, fg, f, 1.15, space=.014)
        a = A.done()[0]
        im.paste(Image.fromarray(a), (0, y))
        cells[n] = (0, y + 1, a.shape[1], y + a.shape[0] - 1)
    c = lin(np.asarray(im))
    fold = noise(M, 2.0, 2, 1, 1, m=M)
    fold = np.concatenate([fold, fold[:, ::-1]], 1)
    c = c * (1 + .05 * (fold[..., None] - .5))
    save("castro_posters", c, 1, .16 + .06 * fold, 0, normal(.0010 * fold, 300), c * .92, q=86, nq=70)
    book("posters", cells, N, M)


if __name__ == "__main__":
    J = dict(stucco=stucco, stucco_rain=stucco_rain, tiles=tiles, sign=sign, posters=posters)
    for k in sys.argv[1:] or J:
        J[k]()
