"""Painted pictures for public art among the items: the hearts (heart_sculpture), each painted by somebody else, and the bears of facets
(sculpture look 7). items.py asks for them; every picture is made once, into work/items/lib/art, and is the same for every tile.

A heart's picture is two squares side by side: the front (left) and the back (right), each 1024 pixels over 1.7 m. A corner of the heart finds its
place in it by projection along the heart's depth, pushed outwards by its normal (`PUSH`), so that the rounded sides get room of their own: there the
picture has a band of one colour, the same on both squares, so that front and back meet without a seam. All designs are invented.

  venv/bin/python -I engine/export/art.py [--sheet out.jpg]      -> every design once, side by side, to look at
"""
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

HOME = Path.home()
ART_DIR = HOME / "scratch-ref/sf-drive/work/items/lib/art"
VERSION = "a1"
N = 1024                 # pixels of one side of a square
HALF = .85               # metres from the middle of a square to its edge
PUSH = .15               # metres a corner moves outwards in the picture, times the part of its normal that lies in the picture's plane
R = .68                  # half the heart's width: the designs draw in units of it


def lin(c):
    c = c.lstrip("#")
    v = np.array([int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def mixc(a, b, t):
    a, b = (lin(x) if isinstance(x, str) else np.asarray(x, np.float32) for x in (a, b))
    return a * (1 - t) + b * t


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def noise(n, cells, g, octaves=1):
    """value noise 0..1 over n x n pixels, `cells` across at the coarsest octave"""
    out, amp, tot = np.zeros((n, n), np.float32), 1.0, 0.0
    for o in range(octaves):
        c = cells * 2 ** o
        z = ndimage.zoom(g.random((c + 3, c + 3)).astype(np.float32), n / c, order=3, prefilter=False)
        out += amp * z[:n, :n]
        tot += amp
        amp *= .5
    return out / tot


# ------------------------------------------------------------------ shapes: (signed distance in units of R, box x0, x1, t0, t1)
def circle(cx, cy, r):
    return (lambda S, T: np.hypot(S - cx, T - cy) - r), (cx - r, cx + r, cy - r, cy + r)


def ellipse(cx, cy, a, b, rot=0.0):
    c, s = math.cos(rot), math.sin(rot)
    m = max(a, b)

    def f(S, T):
        u, v = (S - cx) * c + (T - cy) * s, -(S - cx) * s + (T - cy) * c
        return (np.hypot(u / a, v / b) - 1) * min(a, b)
    return f, (cx - m, cx + m, cy - m, cy + m)


def rect(cx, cy, hw, hh, rot=0.0, r=0.0):
    c, s = math.cos(rot), math.sin(rot)
    m = math.hypot(hw, hh)

    def f(S, T):
        u, v = (S - cx) * c + (T - cy) * s, -(S - cx) * s + (T - cy) * c
        qx, qy = np.abs(u) - hw + r, np.abs(v) - hh + r
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return f, (cx - m, cx + m, cy - m, cy + m)


def seg(ax, ay, bx, by, w):
    def f(S, T):
        px, py, dx, dy = S - ax, T - ay, bx - ax, by - ay
        h = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-12), 0, 1)
        return np.hypot(px - dx * h, py - dy * h) - w
    return f, (min(ax, bx) - w, max(ax, bx) + w, min(ay, by) - w, max(ay, by) + w)


def poly(P):
    P = np.asarray(P, float)

    def f(S, T):
        d = np.full(S.shape, np.inf, np.float32)
        inside = np.zeros(S.shape, bool)
        for i in range(len(P)):
            (ax, ay), (bx, by) = P[i - 1], P[i]
            px, py, dx, dy = S - ax, T - ay, bx - ax, by - ay
            h = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-12), 0, 1)
            d = np.minimum(d, np.hypot(px - dx * h, py - dy * h))
            inside ^= ((ay > T) != (by > T)) & (S < (bx - ax) * (T - ay) / (by - ay + 1e-12) + ax)
        return np.where(inside, -d, d)
    return f, (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max())


def heart_pts(cx, cy, r, rot=0.0, q=28):
    a = np.linspace(0, 2 * math.pi, q, endpoint=False)
    x, y = 16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
    x, y = x / 17 * r, (y + 2) / 17 * r
    c, s = math.cos(rot), math.sin(rot)
    return np.column_stack([cx + x * c - y * s, cy + x * s + y * c])


def star_pts(cx, cy, r, k=5, inner=.45, rot=0.0):
    a = np.arange(2 * k) * math.pi / k + rot + math.pi / 2
    rr = np.where(np.arange(2 * k) % 2 == 0, r, r * inner)
    return np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])


class Canvas:
    """one square of a picture, in units of R: s to the right, t up, the middle of the heart at 0, 0"""

    def __init__(self, seed, n=N):
        self.n = n
        self.span = HALF / R
        c = ((np.arange(n) + .5) / n * 2 - 1) * self.span
        self.sx, self.ty = c.astype(np.float32), -c.astype(np.float32)
        self.px = 2 * self.span / n
        self.g = np.random.default_rng(seed)
        self.img = np.zeros((n, n, 3), np.float32)
        w = .0045 / R                                                  # a hand that paints: edges wander by a few millimetres
        self.ws = (noise(n, 24, self.g, 2) - .5) * 2 * w
        self.wt = (noise(n, 24, self.g, 2) - .5) * 2 * w
        self.S = self.sx[None, :] + self.ws
        self.T = self.ty[:, None] + self.wt

    def win(self, box, pad=4):
        x0, x1, t0, t1 = box
        j0 = max(0, int((x0 + self.span) / self.px) - pad)
        j1 = min(self.n, int((x1 + self.span) / self.px) + pad + 1)
        i0 = max(0, int((self.span - t1) / self.px) - pad)
        i1 = min(self.n, int((self.span - t0) / self.px) + pad + 1)
        return slice(i0, max(i0, i1)), slice(j0, max(j0, j1))

    def put(self, shape, col, a=1.0, soft=1.0, line=None):
        """paint a shape (or with `line`, only its outline that wide) in a colour: a hex, an rgb, or f(S, T, rs, cs) -> rgb"""
        f, box = shape
        rs, cs = self.win(box, 4 + int(soft))
        if rs.stop <= rs.start or cs.stop <= cs.start:
            return
        S, T = self.S[rs, cs], self.T[rs, cs]
        d = f(S, T)
        if line is not None:
            d = np.abs(d) - line
        m = (np.clip(.5 - d / (self.px * soft), 0, 1) * a)[..., None]
        c = col(S, T, rs, cs) if callable(col) else (lin(col) if isinstance(col, str) else np.asarray(col, np.float32))
        self.img[rs, cs] = self.img[rs, cs] * (1 - m) + c * m

    def fill(self, col):
        self.img[:] = col(self.S, self.T, slice(None), slice(None)) if callable(col) else (lin(col) if isinstance(col, str) else col)

    def vgrad(self, stops):
        """colours by height: [(t, hex), ...] from low to high"""
        ts = np.array([s for s, _ in stops], np.float32)
        cs = np.array([lin(c) for _, c in stops])

        def f(S, T, rs, cs_):
            return np.stack([np.interp(T, ts, cs[:, k]) for k in range(3)], -1)
        return f

    def brush(self, amount=.07, length=9, seed_dir=3):
        """strokes of a brush: light and dark streaks along a direction that turns slowly over the picture"""
        g = self.g
        wn = g.standard_normal((self.n, self.n)).astype(np.float32)
        h = ndimage.gaussian_filter(wn, (1.0, length))
        v = ndimage.gaussian_filter(wn, (length, 1.0))
        d1 = ndimage.gaussian_filter(ndimage.rotate(wn, 45, reshape=False, mode="wrap"), (1.0, length))
        d1 = ndimage.rotate(d1, -45, reshape=False, mode="wrap")
        ang = noise(self.n, seed_dir, g, 2) * math.pi * 2
        w = np.stack([np.abs(np.cos(ang)), np.abs(np.sin(ang)), np.abs(np.sin(2 * ang)) * .8], -1)
        k = (h * w[..., 0] + v * w[..., 1] + d1 * w[..., 2]) / w.sum(-1)
        k /= max(k.std(), 1e-6)
        self.img *= (1 + amount * np.clip(k, -2.5, 2.5))[..., None]
        fine = ndimage.gaussian_filter(g.standard_normal((self.n, self.n)).astype(np.float32), .7)
        self.img *= (1 + .025 * fine / max(fine.std(), 1e-6))[..., None]

    def fbm(self, cells, octaves=4):
        return noise(self.n, cells, self.g, octaves)


def P(c):
    return lin(c)


# ------------------------------------------------------------------ the designs: each paints one square; back=True paints the other side of the same heart
DESIGNS = {}


def design(name, band):
    def reg(fn):
        DESIGNS[name] = (fn, band)
        return fn
    return reg


def hills(c, base, amp, cells, seed):
    """a line of hills: heights along s"""
    g = np.random.default_rng(seed)
    xs = np.linspace(-c.span - .1, c.span + .1, 80)
    k = np.cumsum(g.standard_normal(80))
    k = ndimage.gaussian_filter1d(k, 80 / cells / 2)
    k = (k - k.min()) / max(np.ptp(k), 1e-6)
    return xs, base + amp * k


def ridge(c, xs, ys, col, bottom=-2.0):
    c.put(poly(np.vstack([np.column_stack([xs, ys]), [[xs[-1], bottom], [xs[0], bottom]]])), col)


@design("bay at dusk", "#2a2347")
def d_bay(c, back):
    c.fill(c.vgrad([(-.2, "#f6c66a"), (-.05, "#f09a5a"), (.25, "#c8607a"), (.6, "#5a3f7a"), (1.2, "#1f2a55")]))
    sx = .28 if not back else -.35
    c.put(circle(sx, .02, .15), "#fff0c4", soft=3)
    c.put(circle(sx, .02, .26), mixc("#fff0c4", "#f6b46a", .4), a=.25, soft=30)
    xs, ys = hills(c, -.16, .22, 4, 11 + back)
    ridge(c, xs, ys, "#3a2f55")
    xs, ys = hills(c, -.2, .1, 6, 21 + back)
    ridge(c, xs, ys, "#2e2848")
    sea = c.vgrad([(-1.3, "#16324f"), (-.2, "#2f5a7c")])
    c.put(rect(0, -.8, 2, .6), sea)
    g = c.g
    for i in range(140):                                   # ripples catching the sun
        y = -.22 - g.random() ** 1.4 * 1.0
        x = sx + g.normal(0, .06 + (-.22 - y) * .35)
        w = .02 + .08 * (-.22 - y)
        c.put(rect(x, y, w, .006 + .01 * (-.22 - y)), mixc("#ffd98a", "#f08a5a", g.random() * .6), a=.85)
    for i in range(90):
        y = -.22 - g.random() * 1.1
        x = g.uniform(-1.3, 1.3)
        c.put(rect(x, y, .04 + .1 * (-.22 - y), .005 + .008 * (-.22 - y)), "#4f7a9a", a=.6)
    o = "#b8402c"                                          # an orange bridge: two towers, cables, a deck
    t1, t2 = (-.62, .38) if not back else (-.38, .62)
    deck = -.1
    for tx in (t1, t2):
        c.put(rect(tx - .035, .2, .018, .5), o)
        c.put(rect(tx + .035, .2, .018, .5), o)
        for y in (.62, .4, .15):
            c.put(rect(tx, y, .06, .012), o)
    c.put(rect(0, deck, 2, .022), o)
    for a0, a1 in ((-1.4, t1), (t1, t2), (t2, 1.4)):
        xs = np.linspace(a0, a1, 40)
        if a0 == t1:
            mid, sag = (t1 + t2) / 2, .5
            ys = .68 - sag * (1 - ((xs - mid) / ((t2 - t1) / 2)) ** 2)
        else:
            far = a0 if a0 < t1 else a1
            near = a1 if a0 < t1 else a0
            ys = deck + .03 + (.68 - deck) * ((xs - far) / (near - far)) ** 1.6
        for i in range(39):
            c.put(seg(xs[i], ys[i], xs[i + 1], ys[i + 1], .007), o)
        for x, y in zip(xs[::2], ys[::2]):
            c.put(seg(x, deck, x, y, .0025), o, a=.8)
    c.brush(.06)


@design("poppies", "#2f5a2a")
def d_poppies(c, back):
    c.fill(c.vgrad([(.0, "#cfe6ee"), (1.2, "#5f9ccf")]))
    cl = c.fbm(5, 4)
    T = c.T
    m = smooth(.55, .7, cl) * smooth(.05, .5, T)
    c.img = c.img * (1 - m[..., None]) + lin("#f6f4ee") * m[..., None]
    for k, (base, amp, col) in enumerate(((.25, .2, "#8aa65a"), (.05, .2, "#6f9a48"), (-.2, .15, "#4f7f34"))):
        xs, ys = hills(c, base, amp, 3 + k, 30 + k + 7 * back)
        ridge(c, xs, ys, col)
    g = c.g
    pts = []
    for i in range(260):
        y = g.uniform(-1.25, .1)
        x = g.uniform(-1.3, 1.3)
        pts.append((y, x))
    for y, x in sorted(pts, reverse=True):
        r = .02 + .11 * ((.1 - y) / 1.35) ** 1.5
        if g.random() < .25:
            c.put(seg(x, y, x + g.normal(0, .02), y - r * 3, r * .07), "#4a7a34")
            c.put(ellipse(x, y - r * 1.5, r * .22, r * .9, g.uniform(-.4, .4)), "#5a8a3c", a=.9)
        if g.random() < .12:                              # a lupine
            for q in range(7):
                c.put(circle(x + g.normal(0, r * .05), y + q * r * .25, r * (.18 - q * .015)), mixc("#5a5ab8", "#8a7ad0", q / 7))
            continue
        o = mixc("#f07a12", "#f6a51c", g.random())
        rot = g.uniform(-.5, .5)
        for p in range(4):
            a = rot + p * math.pi / 2 + math.pi / 4
            c.put(ellipse(x + math.cos(a) * r * .45, y + math.sin(a) * r * .35, r * .55, r * .42, a), o * (.85 + .2 * (p % 2)))
        c.put(circle(x, y, r * .2), mixc(o, "#7a3a08", .5))
        c.put(circle(x, y, r * .09), "#3a4a1a")
    c.brush(.08)


@design("painted houses", "#e8e2d2")
def d_houses(c, back):
    c.fill(c.vgrad([(-.2, "#e9eef0"), (1.2, "#7fb0d6")]))
    g = c.g
    cols = ["#e9c46a", "#8ab6c9", "#d98c8c", "#9cc29a", "#c9a0d0", "#f2a65a", "#7f9fd6", "#e6dcc0"]
    g.shuffle(cols)
    x, k = -1.3, 0
    slope = -.12 if not back else .12
    while x < 1.3:
        w = g.uniform(.34, .42)
        base = -.95 + slope * (x + w / 2)
        h = g.uniform(.95, 1.15)
        col = cols[k % len(cols)]
        trim, accent = "#f6f1e6", ["#7a2f3a", "#2f4f7a", "#3f6f45", "#8a5a2a"][k % 4]
        c.put(rect(x + w / 2, base + h / 2, w / 2, h / 2), col)
        c.put(poly([(x - .02, base + h), (x + w + .02, base + h), (x + w / 2, base + h + .26)]), mixc(col, "#000000", .25))
        c.put(poly([(x + .03, base + h + .02), (x + w - .03, base + h + .02), (x + w / 2, base + h + .2)]), col)
        c.put(circle(x + w / 2, base + h + .09, .035), trim)
        c.put(circle(x + w / 2, base + h + .09, .022), accent)
        c.put(rect(x + w / 2, base + h, w / 2 + .02, .018), trim)
        for fl in range(2):
            yy = base + .25 + fl * .42
            c.put(rect(x + w * .34, yy + .12, w * .2, .16), trim)            # the bay window
            for q in (-1, 0, 1):
                c.put(rect(x + w * .34 + q * w * .12, yy + .12, w * .045, .12), "#2a3440")
                c.put(rect(x + w * .34 + q * w * .12, yy + .19, w * .04, .04), mixc("#2a3440", "#e6e0c8", .2))
            c.put(rect(x + w * .34, yy + .3, w * .22, .015), accent)
            c.put(rect(x + w * .78, yy + .12, w * .08, .13), trim)
            c.put(rect(x + w * .78, yy + .12, w * .055, .11), "#2a3440")
        c.put(rect(x + w * .78, base + .1, w * .09, .12), accent)            # the door and its steps
        for q in range(4):
            c.put(rect(x + w * .78, base - .03 * q, w * .12 + q * .01, .015), "#b8b0a0")
        x += w
        k += 1
    c.put(poly([(-1.4, -1.4), (1.4, -1.4), (1.4, -.95 + slope * 1.4 - .05), (-1.4, -.95 - slope * 1.4 - .05)]), "#8a8a86")
    c.brush(.05)


@design("a cable car", "#7a1f1a")
def d_cablecar(c, back):
    c.fill(c.vgrad([(.3, "#e6eef2"), (1.2, "#8ab8dc")]))
    c.put(rect(0, .42, 2, .12), "#3f78a8")
    xs, ys = hills(c, .52, .12, 5, 41 + back)
    ridge(c, xs, ys, "#7a8a6a", bottom=.5)
    c.put(rect(0, .42, 2, .12), "#3f78a8")
    g = c.g
    for side in (-1, 1):                                 # houses down the hill on both sides
        for q in range(7):
            y = .3 - q * .22
            w = .3 + q * .05
            x = side * (.42 + q * .09) + side * w / 2
            col = ["#e9c46a", "#d98c8c", "#8ab6c9", "#e6dcc0", "#9cc29a", "#c9a0d0", "#f2a65a"][(q * 3 + (side > 0)) % 7]
            c.put(rect(x, y - .3, w / 2, .38 + q * .05), col)
            for r_ in range(2):
                c.put(rect(x - side * w * .15, y - .25 + r_ * .2, w * .12, .06), "#2f3a48")
    c.put(poly([(-.12, .3), (.12, .3), (.95, -1.4), (-.95, -1.4)]), "#6a6a6c")
    for q in range(12):
        y = .3 - q * .15
        c.put(seg(-.04 - q * .03, y, -.02 - q * .032, y - .07, .006), "#9a9a98")
        c.put(seg(.04 + q * .03, y, .02 + q * .032, y - .07, .006), "#9a9a98")
    x0, y0 = (-.05, -.45)
    c.put(rect(x0, y0, .34, .2, -.05, .02), "#b8302a")
    c.put(rect(x0, y0 + .02, .34, .05, -.05), "#efe3c4")
    for q in range(6):
        c.put(rect(x0 - .27 + q * .11, y0 + .07 - q * .005, .04, .06), "#2a3440")
    c.put(rect(x0, y0 + .22, .3, .03, -.05, .01), "#5a2a22")
    c.put(rect(x0, y0 - .21, .36, .02, -.05), "#2a2a2a")
    for q in (-.25, .2):
        c.put(circle(x0 + q, y0 - .24, .04), "#1a1a1a")
    c.put(rect(x0, y0 - .12, .02, .03), "#e0b43c")
    c.brush(.06)


@design("fog over the hills", "#dfe4e6")
def d_fog(c, back):
    c.fill(c.vgrad([(-.5, "#d8dfe4"), (1.2, "#9ab8d0")]))
    cols = ["#8a9a88", "#6f8a6a", "#56744f", "#3f5f3a", "#2f4a2c"]
    for k in range(5):
        xs, ys = hills(c, .45 - k * .32, .25, 3 + k, 50 + k + 9 * back)
        ridge(c, xs, ys, cols[k])
        f = c.fbm(4 + k, 4)
        band = smooth(.35, .75, f) * np.exp(-((c.T - (.35 - k * .32)) / .14) ** 2)
        c.img = c.img * (1 - band[..., None] * .85) + lin("#eef1f2") * (band[..., None] * .85)
        if k == 1:
            tx, ty = xs[50], ys[50]
            for s_ in (-1, 1):
                c.put(seg(tx + s_ * .1, ty, tx + s_ * .02, ty + .55, .008), "#c0392b")
            for q in range(5):
                c.put(seg(tx - .09 + q * .016, ty + q * .11, tx + .09 - q * .016, ty + q * .11, .005), "#e8e4dc" if q % 2 else "#c0392b")
    c.brush(.05)


@design("mosaic", "#1f2a33")
def d_mosaic(c, back):
    g = c.g
    pts = g.uniform(-c.span, c.span, (420, 2))
    pal = [P(x) for x in ("#c23b2b", "#2f6da8", "#e0b43c", "#3f7a4c", "#e6dfcc", "#d9673a", "#5a3f7a", "#78b8c8", "#f0c8a0")]
    tree = cKDTree(pts)
    q = np.column_stack([c.S.ravel(), c.T.ravel()])
    d, i = tree.query(q, k=2)
    gap = (d[:, 1] - d[:, 0]).reshape(c.n, c.n)
    idx = i[:, 0].reshape(c.n, c.n)
    col = np.array([pal[(k * 7 + int(abs(p[0]) * 9)) % len(pal)] for k, p in enumerate(pts)])
    sh = g.uniform(.85, 1.12, len(pts))[:, None]
    c.img = col[idx] * sh[idx]
    m = smooth(.006, .016, gap)[..., None]
    c.img = c.img * m + lin("#3a3a38") * (1 - m)
    c.brush(.03)


@design("dots", "#d9437a")
def d_dots(c, back):
    g = c.g
    bg = ["#d9437a", "#2a6fb0", "#1f8a6f", "#f0a02a"][g.integers(4)]
    c.fill(bg)
    pal = ["#f6efe0", "#f0c23a", "#1f2a3a", "#7ad0d8"]
    pts = []
    for i in range(4000):
        r = .025 + .12 * g.random() ** 3
        x, y = g.uniform(-c.span, c.span, 2)
        if all(math.hypot(x - a, y - b) > r + rb + .015 for a, b, rb in pts):
            pts.append((x, y, r))
        if len(pts) > 400:
            break
    for x, y, r in pts:
        k = int(r * 1000) % len(pal)
        c.put(circle(x, y, r), pal[k])
        if r > .07:
            c.put(circle(x, y, r * .55), bg)
            c.put(circle(x, y, r * .3), pal[(k + 1) % len(pal)])
    c.brush(.04)


@design("stripes of a blanket", "#1f2a3a")
def d_serape(c, back):
    g = c.g
    pal = ["#c2571f", "#e0b43c", "#1f6f8a", "#e6dfcc", "#8a2a4a", "#3f7a4c", "#d9437a", "#2a2a5a"]
    t = -c.span
    T, S = c.T, c.S
    out = np.zeros_like(c.img)
    while t < c.span:
        w = g.choice([.03, .05, .08, .16])
        col = P(pal[g.integers(len(pal))])
        m = (T >= t) & (T < t + w)
        out[m] = col
        if w >= .16:                                       # a band with a zigzag in it
            z = t + w / 2 + (np.abs(((S * 6) % 2) - 1) - .5) * w * .6
            col2 = P(pal[g.integers(len(pal))])
            mz = m & (np.abs(T - z) < w * .12)
            out[mz] = col2
            md = m & (np.abs(T - z) < w * .3) & (np.abs(T - z) > w * .2)
            out[md] = P("#f2ead8")
        t += w
    c.img = out
    c.brush(.05, length=5)


@design("night over the city", "#141a33")
def d_night(c, back):
    c.fill(c.vgrad([(-.3, "#2a3a6a"), (1.2, "#0f1530")]))
    S, T = c.S, c.T
    w1, w2 = c.fbm(3, 3), c.fbm(3, 3)
    sw = np.sin((S + 1.2 * w1) * 7 + (T + 1.2 * w2) * 5)
    m = smooth(.6, .95, sw) * smooth(-.2, .3, T)
    c.img = c.img + (lin("#5a7ac8") * .35 * m[..., None])
    g = c.g
    for i in range(70):
        x, y = g.uniform(-1.3, 1.3), g.uniform(-.1, 1.3)
        r = .008 + .03 * g.random() ** 3
        c.put(circle(x, y, r * 4), "#f6e6a0", a=.18, soft=20)
        c.put(circle(x, y, r), "#fff6d0")
    mx = .5 if not back else -.5
    c.put(circle(mx, .75, .16), "#fff0b8")
    c.put(circle(mx + .07, .8, .14), mixc("#1f2a55", "#2a3a6a", .5))
    x = -1.35
    while x < 1.35:
        w = g.uniform(.08, .2)
        h = g.uniform(.1, .65) * (1.3 - abs(x) * .4)
        c.put(rect(x + w / 2, -.35 + h / 2, w / 2 - .005, h / 2), "#0c1020")
        for wy in np.arange(-.33, -.35 + h - .03, .045):
            for wx in np.arange(x + .02, x + w - .02, .035):
                if g.random() < .45:
                    c.put(rect(wx, wy, .008, .012), mixc("#f6d27a", "#f0a050", g.random()))
        x += w
    c.put(rect(0, -.9, 2, .55), c.vgrad([(-1.4, "#0a0f20"), (-.36, "#1a2448")]))
    for i in range(160):
        y = -.38 - g.random() * .9
        c.put(rect(g.uniform(-1.3, 1.3), y, .03 + .05 * g.random(), .004), mixc("#f6d27a", "#5a7ac8", g.random()), a=.6)
    c.brush(.07)


@design("waves", "#f2efe6")
def d_waves(c, back):
    c.fill(c.vgrad([(.3, "#f3e3c3"), (1.2, "#e9b47a")]))
    sx = -.4 if not back else .4
    c.put(circle(sx, .8, .2), "#d9563a")
    S, T = c.S, c.T
    blues = ["#123a5a", "#1f5a82", "#2f7aa8", "#5a9ac0", "#8ac0d8"]
    for k in range(6):
        y0 = .45 - k * .32
        amp = .08 + .03 * k
        ph = k * 1.7 + back
        f = (lambda y0, amp, ph: (lambda S_, T_: T_ - (y0 + amp * np.sin(S_ * (3 + k * .4) + ph) + .05 * np.sin(S_ * 11 + ph * 2))))(y0, amp, ph)
        c.put((f, (-2, 2, -2, y0 + amp + .1)), blues[k % 5])
        xs = np.linspace(-1.4, 1.4, 90)
        ys = y0 + amp * np.sin(xs * (3 + k * .4) + ph) + .05 * np.sin(xs * 11 + ph * 2)
        for x, y in zip(xs, ys):
            c.put(circle(x, y - .01, .018 + .01 * math.sin(x * 20)), "#f6f4ec")
        for i in range(0, 90, 6):
            c.put(seg(xs[i], ys[i] - .05, xs[i] + .08, ys[i] - .1, .006), "#e8f0f2", a=.7)
    c.brush(.06)


@design("hummingbirds", "#1f4a3a")
def d_humming(c, back):
    c.fill(c.vgrad([(-1.2, "#1f6a5a"), (1.2, "#8ad0c0")]))
    g = c.g
    for i in range(14):                                     # leaves behind
        x, y = g.uniform(-1.3, 1.3), g.uniform(-1.3, 1.3)
        c.put(ellipse(x, y, .22, .07, g.uniform(0, 3.14)), mixc("#2f7a4c", "#1f5a3a", g.random()))
    for i in range(7):                                      # fuchsias
        x, y = g.uniform(-1, 1), g.uniform(-.9, .9)
        for p in range(4):
            a = -math.pi / 2 + (p - 1.5) * .35
            c.put(ellipse(x + math.cos(a) * .08, y + math.sin(a) * .08, .1, .035, a), "#c2186a")
        c.put(ellipse(x, y - .1, .05, .09), "#6a2aa8")
        for p in range(3):
            c.put(seg(x + (p - 1) * .02, y - .17, x + (p - 1) * .035, y - .28, .004), "#f0b8d8")
    for b in range(2):
        x, y = (-.4, .3) if b == 0 else (.35, -.35)
        if back:
            x = -x
        d = 1 if b == 0 else -1
        K = 1.8                                                  # the birds, larger than life

        def at(dx, dy):
            return x + dx * K * d, y + dy * K
        c.put(ellipse(*at(0, 0), .16 * K, .06 * K, .4 * d), "#2f8a5a")
        c.put(ellipse(*at(.02, -.03), .1 * K, .04 * K, .4 * d), "#e8e0c8")
        c.put(circle(*at(.15, .07), .05 * K), "#1f7a4a")
        c.put(circle(*at(.165, .085), .012 * K), "#101010")
        c.put(seg(*at(.19, .08), *at(.38, .12), .006 * K), "#202020")
        c.put(ellipse(*at(.06, .02), .045 * K, .05 * K), "#d0284a")
        for wq in (0, 1):
            c.put(ellipse(*at(-.02, .16 + wq * .02), .2 * K, .045 * K, 1.25 * d + wq * .3), mixc("#5aa88a", "#a8d8c8", wq * .5), a=.85)
        c.put(poly([at(-.14, -.02), at(-.32, -.1), at(-.3, .02)]), "#1f5a3a")
    c.brush(.06)


@design("koi", "#0f2a3a")
def d_koi(c, back):
    c.fill("#163a52")
    S, T = c.S, c.T
    f = c.fbm(6, 3)
    c.img *= (.8 + .4 * f)[..., None]
    g = c.g
    for i in range(18):
        x, y, r = g.uniform(-1.2, 1.2), g.uniform(-1.2, 1.2), g.uniform(.05, .3)
        c.put(circle(x, y, r), "#4f8aa8", a=.35, line=.004)
    for i in range(5):                                       # lily pads
        x, y, r = g.uniform(-1.1, 1.1), g.uniform(-1.1, 1.1), g.uniform(.1, .18)
        c.put(circle(x, y, r), mixc("#3f7a3a", "#5a9a4a", g.random()))
        a = g.uniform(0, 6.28)
        c.put(poly([(x, y), (x + math.cos(a - .25) * r * 1.2, y + math.sin(a - .25) * r * 1.2), (x + math.cos(a + .25) * r * 1.2, y + math.sin(a + .25) * r * 1.2)]), "#163a52")
        c.put(circle(x, y, r), "#2f6a2f", line=.003)
    for i in range(9):
        x, y = g.uniform(-.95, .95), g.uniform(-.85, .85)
        a = g.uniform(0, 6.28)
        ca, sa = math.cos(a), math.sin(a)
        L = g.uniform(.36, .55)
        body = "#f6f0e6" if i % 3 == 2 else "#e8641c"
        c.put(poly([(x - ca * L * .4, y - sa * L * .4), (x - ca * L * .78 - sa * L * .17, y - sa * L * .78 + ca * L * .17),
                    (x - ca * L * .68, y - sa * L * .68), (x - ca * L * .78 + sa * L * .17, y - sa * L * .78 - ca * L * .17)]), mixc(body, "#ffffff", .3), a=.85)
        c.put(ellipse(x, y, L * .5, L * .14, a), body)
        for p in range(3):
            px, py = x + ca * g.uniform(-.3, .3) * L, y + sa * g.uniform(-.3, .3) * L
            c.put(ellipse(px, py, L * .12, L * .07, a + g.uniform(-.5, .5)), "#f6f0e6" if body != "#f6f0e6" else "#e8641c")
        for s_ in (-1, 1):
            c.put(ellipse(x + ca * L * .15 - s_ * sa * L * .14, y + sa * L * .15 + s_ * ca * L * .14, L * .1, L * .04, a + s_ * .8), mixc(body, "#ffffff", .4), a=.8)
        c.put(circle(x + ca * L * .38 - sa * L * .06, y + sa * L * .38 + ca * L * .06, .008), "#101010")
    c.put(circle(.55 if not back else -.55, .6, .1), "#f0a0c0")
    c.put(circle(.55 if not back else -.55, .6, .04), "#f0d050")
    c.brush(.05)


@design("triangles", "#22262a")
def d_triangles(c, back):
    g = c.g
    pal = ["#e0b43c", "#2f6da8", "#d9673a", "#3f7a4c", "#e6dfcc", "#22262a", "#c23b6a", "#78b8c8"]
    h = .22
    S, T = c.S, c.T
    row = np.floor(T / h)
    u = S / (h * 1.1547) + (row % 2) * .5
    col = np.floor(u)
    fu, fv = u - col, T / h - row
    up = fv < (1 - np.abs(fu * 2 - 1))
    key = (row * 131 + col * 2 + up).astype(np.int64)
    pick = np.array([P(pal[(k * 2654435761) % 2**31 % len(pal)]) for k in range(-4000, 4000)])
    c.img = pick[np.clip(key + 4000, 0, 7999)]
    d = np.minimum(np.minimum(fv, 1 - fv), np.abs(fv - (1 - np.abs(fu * 2 - 1))) * .5)
    m = smooth(.0, .03, d)[..., None]
    c.img = c.img * m + lin("#f2ead8") * (1 - m)
    c.brush(.04)


@design("sunflowers", "#2a4a8a")
def d_sunflowers(c, back):
    c.fill(c.vgrad([(-1, "#9ac8e8"), (1.2, "#2f6ab8")]))
    g = c.g
    for i in range(10):
        x, y = g.uniform(-1.2, 1.2), g.uniform(-1.3, -.3)
        c.put(ellipse(x, y, .3, .1, g.uniform(-.6, .6)), mixc("#3f7a2a", "#5a9a3a", g.random()))
    fl = [(g.uniform(-1.1, 1.1), g.uniform(-.8, 1.0), g.uniform(.18, .34)) for _ in range(7)]
    for x, y, r in sorted(fl, key=lambda q: q[2]):
        c.put(seg(x, y, x + g.normal(0, .05), -1.5, .025), "#4a7a2a")
        n_ = 18
        for p in range(n_):
            a = p / n_ * 6.283 + g.normal(0, .05)
            c.put(ellipse(x + math.cos(a) * r * .75, y + math.sin(a) * r * .75, r * .42, r * .11, a), mixc("#f2b81a", "#f6d040", (p % 3) / 3))
        c.put(circle(x, y, r * .42), "#5a3a1a")
        for q in range(60):
            a, rr = q * 2.39996, r * .38 * math.sqrt(q / 60)
            c.put(circle(x + math.cos(a) * rr, y + math.sin(a) * rr, r * .03), "#2a1a0a")
    c.brush(.07)


@design("monarchs", "#1f1a14")
def d_monarchs(c, back):
    c.fill(c.vgrad([(-1.2, "#a8d0c8"), (1.2, "#e8eed8")]))
    g = c.g
    for i in range(12):
        x0, y0 = g.uniform(-1.3, 1.3), g.uniform(-1.3, 1.3)
        a = g.uniform(0, 3.14)
        for q in range(6):
            c.put(ellipse(x0 + math.cos(a) * q * .09, y0 + math.sin(a) * q * .09, .1, .03, a + .6 * (q % 2 * 2 - 1)), "#8aa890", a=.6)
    for i in range(15):
        x, y, s_ = g.uniform(-1.05, 1.05), g.uniform(-.85, .85), g.uniform(.16, .3)
        a = g.uniform(-.5, .5)
        for side in (-1, 1):
            for top, (dx, dy, ww, hh) in ((1, (.5, .35, .5, .38)), (0, (.38, -.25, .34, .28))):
                cx = x + side * dx * s_ * math.cos(a) - dy * s_ * math.sin(a)
                cy = y + side * dx * s_ * math.sin(a) + dy * s_ * math.cos(a)
                rot = a + side * (.5 if top else -.4)
                c.put(ellipse(cx, cy, ww * s_, hh * s_, rot), "#16120e")
                c.put(ellipse(cx, cy, ww * s_ * .8, hh * s_ * .76, rot), mixc("#e8761a", "#f29a2a", g.random()))
                for v in range(3):
                    va = rot + (v - 1) * .5
                    c.put(seg(cx - math.cos(va) * ww * s_ * .7 * side, cy - math.sin(va) * ww * s_ * .7 * side, cx + math.cos(va) * ww * s_ * .7 * side,
                              cy + math.sin(va) * ww * s_ * .7 * side, s_ * .018), "#16120e")
                for v in range(6):
                    va = v / 6 * 6.283
                    c.put(circle(cx + math.cos(va) * ww * s_ * .9 * math.cos(rot) - math.sin(va) * hh * s_ * .88 * math.sin(rot),
                                 cy + math.cos(va) * ww * s_ * .9 * math.sin(rot) + math.sin(va) * hh * s_ * .88 * math.cos(rot), s_ * .025), "#f6f2e8")
        c.put(ellipse(x, y, s_ * .07, s_ * .45, a), "#16120e")
    c.brush(.05)


@design("little hearts", "#f2e6e6")
def d_hearts(c, back):
    g = c.g
    c.fill(["#c8283a", "#f08aa8", "#3a2a6a"][g.integers(3)])
    pal = ["#f6efe0", "#f0c23a", "#ff6a8a", "#7a1a2a", "#f6a0b8", "#2a1a3a"]
    for i in range(240):
        x, y = g.uniform(-1.3, 1.3), g.uniform(-1.3, 1.3)
        r = .04 + .1 * g.random() ** 2
        c.put(poly(heart_pts(x, y, r, g.normal(0, .35))), pal[g.integers(len(pal))])
    c.brush(.05)


@design("map of streets", "#3f78a8")
def d_map(c, back):
    c.fill("#efe6d2")
    S, T = c.S, c.T
    a = .18 if not back else -.25
    u, v = S * math.cos(a) + T * math.sin(a), -S * math.sin(a) + T * math.cos(a)
    g = c.g
    blk = .14
    bu, bv = np.floor(u / blk), np.floor(v / (blk * .6))
    park = ((bu * 7 + bv * 13) % 23 == 0) | ((bu * 3 + bv * 5) % 31 == 1)
    c.img[park] = lin("#a8c890")
    fu, fv = (u / blk) % 1, (v / (blk * .6)) % 1
    street = (np.minimum(fu, 1 - fu) < .06) | (np.minimum(fv, 1 - fv) < .1)
    c.img[street] = lin("#fbf8f0")
    diag = np.abs(S * .7 - T + .1) < .025
    c.img[diag] = lin("#f2c86a")
    w = c.fbm(3, 4)
    sea = (T + S * .4 + (w - .5) * .5) > .9
    c.img[sea] = lin("#5a98c8")
    c.img[(T + S * .4 + (w - .5) * .5 > .87) & ~sea] = lin("#e8d8a8")
    c.brush(.03)


@design("rainbow", "#4a8ad0")
def d_rainbow(c, back):
    c.fill(c.vgrad([(-1, "#cfe8f6"), (1.2, "#4a8ad0")]))
    r0 = 1.05
    cx, cy = (0 if not back else .1), -1.0
    for k, col in enumerate(["#e8402a", "#f2902a", "#f6d03a", "#4aa84a", "#2a7ac8", "#4a3aa8", "#8a3ab8"]):
        c.put(circle(cx, cy, r0 - k * .075), col)
    c.put(circle(cx, cy, r0 - 7 * .075), c.vgrad([(-1, "#cfe8f6"), (1.2, "#4a8ad0")]))
    g = c.g
    for k in range(4):
        x, y = g.uniform(-1, 1), g.uniform(-.6, .9)
        for q in range(6):
            c.put(circle(x + (q - 2.5) * .08, y + g.uniform(-.02, .05) * (q % 3), .07 + .03 * (q % 2)), "#f8f8f4")
        c.put(rect(x, y - .05, .24, .04, 0, .03), "#f8f8f4")
    xs, ys = hills(c, -.95, .15, 4, 70 + back)
    ridge(c, xs, ys, "#5a9a4a")
    c.brush(.05)


@design("succulents", "#3a4a3a")
def d_succulents(c, back):
    c.fill("#5a4a3a")
    g = c.g
    pts = []
    for i in range(400):
        x, y = g.uniform(-1.3, 1.3, 2)
        r = g.uniform(.12, .3)
        if all(math.hypot(x - a, y - b) > (r + rb) * .75 for a, b, rb in pts):
            pts.append((x, y, r))
    pal = [("#6a9a8a", "#a8c8b8"), ("#7a8ab0", "#c0c8e0"), ("#8aa85a", "#c8d890"), ("#a87a9a", "#e0b8d0"), ("#5a8a4a", "#a0c890")]
    for x, y, r in pts:
        a0, b0 = pal[g.integers(len(pal))]
        for ring in range(4, 0, -1):
            n_ = 5 + ring * 3
            for p in range(n_):
                a = p / n_ * 6.283 + ring * .4
                rr = r * ring / 4
                c.put(ellipse(x + math.cos(a) * rr * .55, y + math.sin(a) * rr * .55, rr * .5, rr * .17, a), mixc(a0, b0, 1 - ring / 4) * (.9 + .15 * (p % 2)))
                c.put(circle(x + math.cos(a) * rr * 1.0, y + math.sin(a) * rr * 1.0, rr * .03), "#a83a4a", a=.7)
    c.brush(.04)


@design("sailboats", "#f2efe6")
def d_sail(c, back):
    c.fill(c.vgrad([(.1, "#e8f0f4"), (1.2, "#7ab0d8")]))
    xs, ys = hills(c, .05, .15, 4, 80 + back)
    ridge(c, xs, ys, "#8a9a7a")
    c.put(rect(0, -.7, 2, .75), c.vgrad([(-1.4, "#1a4a7a"), (.05, "#4a8ab8")]))
    g = c.g
    for i in range(120):
        y = g.uniform(-1.4, .03)
        c.put(rect(g.uniform(-1.3, 1.3), y, .03 + .06 * (.05 - y), .004), "#a8d0e8", a=.6)
    boats = sorted([(g.uniform(-1.1, 1.1), g.uniform(-1.0, -.05)) for _ in range(6)], key=lambda q: -q[1])
    for x, y in boats:
        s_ = .12 + .35 * (-y)
        c.put(poly([(x - s_ * .5, y), (x + s_ * .5, y), (x + s_ * .38, y - s_ * .14), (x - s_ * .4, y - s_ * .14)]), ["#f6f2e6", "#1f2a3a", "#b8302a"][g.integers(3)])
        c.put(seg(x, y, x, y + s_ * 1.3, s_ * .01), "#3a3a3a")
        c.put(poly([(x + s_ * .02, y + s_ * .08), (x + s_ * .02, y + s_ * 1.25), (x + s_ * .5, y + s_ * .08)]), ["#f6f2e6", "#f6d03a", "#e8402a", "#2a7ac8"][g.integers(4)])
        c.put(poly([(x - s_ * .02, y + s_ * .12), (x - s_ * .02, y + s_ * 1.0), (x - s_ * .35, y + s_ * .12)]), "#f6f2e6")
    c.brush(.05)


@design("marbled paper", "#1f2a3a")
def d_marble(c, back):
    g = c.g
    S, T = c.S, c.T
    w1, w2 = c.fbm(2, 4), c.fbm(3, 4)
    q = S * 2.2 + 2.4 * w1 + np.sin(T * 3 + 3 * w2) * .8
    pal = [P(x) for x in [["#1f3a5a", "#e6d8b8", "#b8402a", "#2f6a5a", "#e0b43c"], ["#3a1f4a", "#f2c8d8", "#5a8ab8", "#f6efe0", "#8a2a4a"]][g.integers(2)]]
    k = (q * 1.6) % len(pal)
    i0 = np.floor(k).astype(int) % len(pal)
    i1 = (i0 + 1) % len(pal)
    f = smooth(.9, .99, k % 1)[..., None]
    c.img = np.array(pal)[i0] * (1 - f) + np.array(pal)[i1] * f
    c.brush(.03, length=4)


@design("diamonds", "#c9a03a")
def d_harlequin(c, back):
    g = c.g
    pal = [["#1f2a5a", "#c23b2b"], ["#1f5a4a", "#e6dfcc"], ["#3a1f4a", "#e0b43c"]][g.integers(3)]
    S, T = c.S, c.T
    u, v = (S + T) / .2, (S - T) / .2
    chk = ((np.floor(u) + np.floor(v)) % 2).astype(int)
    c.img = np.array([P(pal[0]), P(pal[1])])[chk]
    d = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v)))
    m = smooth(.02, .06, d)[..., None]
    c.img = c.img * m + lin("#d8b04a") * (1 - m)
    c.brush(.04)


@design("eucalyptus", "#e8dcd0")
def d_eucalyptus(c, back):
    c.fill(c.vgrad([(-1.2, "#f2d8c8"), (1.2, "#f6ece0")]))
    g = c.g
    for b in range(9):
        d = 1 if b % 2 else -1                                   # from the left or the right edge
        x0, y0 = -1.35 * d, g.uniform(-1.0, 1.0)
        a = (0 if d > 0 else math.pi) + g.uniform(-.5, .5)
        pts = [(x0, y0)]
        for q in range(20):
            a += g.normal(0, .12)
            x0, y0 = x0 + math.cos(a) * .1, y0 + math.sin(a) * .1
            pts.append((x0, y0))
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            c.put(seg(ax, ay, bx, by, .009), "#8a5a4a")
        for k, (x, y) in enumerate(pts[1:]):
            for s_ in (-1, 1):
                la = a + s_ * 1.15 + g.normal(0, .2)
                L = g.uniform(.08, .14)
                c.put(ellipse(x + math.cos(la) * L * .9, y + math.sin(la) * L * .9, L, L * .34, la), mixc("#8aa8a0", "#5a7a72", g.random()))
        for k in range(4):                                       # a few buds
            x, y = pts[g.integers(4, 20)]
            c.put(circle(x, y, .025), "#c8b07a")
    c.brush(.04)


@design("sunburst", "#e0b43c")
def d_sunburst(c, back):
    S, T = c.S, c.T
    a = np.arctan2(T, S)
    r = np.hypot(S, T)
    g = c.g
    pal = [["#e0b43c", "#c2571f"], ["#2a6fb0", "#78b8c8"], ["#8a2a4a", "#d9673a"]][g.integers(3)]
    ray = ((a / (2 * math.pi) * 32) % 1 < .5).astype(int)
    c.img = np.array([P(pal[0]), P(pal[1])])[ray]
    for k, rr in enumerate((.95, .7, .5, .3, .15)):
        col = ["#f6efe0", "#1f2a3a", "#c23b6a", "#3f7a4c", "#f0c23a"][k]
        c.put(circle(0, 0, rr), col)
        n_ = int(rr * 40)
        for q in range(n_):
            qa = q / n_ * 6.283
            c.put(circle(math.cos(qa) * (rr - .05), math.sin(qa) * (rr - .05), .02 + rr * .02), ["#c2571f", "#e0b43c", "#f6efe0", "#1f6f8a", "#8a2a4a"][k])
        c.put(circle(0, 0, rr - .1), pal[k % 2])
    c.brush(.05)


@design("stars and clouds of space", "#0a0c1a")
def d_space(c, back):
    c.fill("#0a0c1a")
    f1, f2, f3 = c.fbm(3, 5), c.fbm(4, 5), c.fbm(2, 4)
    neb = smooth(.45, .8, f1)[..., None] * lin("#8a2a8a") + smooth(.5, .85, f2)[..., None] * lin("#2a6ab8") + smooth(.55, .9, f3)[..., None] * lin("#e8803a") * .7
    c.img = c.img + neb * .9
    g = c.g
    for i in range(400):
        x, y = g.uniform(-1.3, 1.3, 2)
        r = .003 + .012 * g.random() ** 4
        c.put(circle(x, y, r), "#fffaf0")
    for i in range(6):
        x, y = g.uniform(-1, 1, 2)
        c.put(poly(star_pts(x, y, .05, 4, .2)), "#fff6e0")
        c.put(circle(x, y, .07), "#fff6e0", a=.2, soft=15)
    c.put(circle(.6 if not back else -.6, -.5, .2), "#c28a5a")
    c.put(ellipse(.6 if not back else -.6, -.5, .34, .06, .3), "#e8c8a0", line=.01)
    c.brush(.05)


@design("lemons on tiles", "#1f4a8a")
def d_lemons(c, back):
    S, T = c.S, c.T
    u, v = (S / .26) % 1, (T / .26) % 1
    c.fill("#f4f0e6")
    k = np.minimum(np.abs(u - .5), np.abs(v - .5))
    blue = (np.abs(np.abs(u - .5) + np.abs(v - .5) - .35) < .05) | (k < .04) | (np.hypot(u - .5, v - .5) < .12)
    c.img[blue] = lin("#1f4a8a")
    edge = (np.minimum(u, 1 - u) < .015) | (np.minimum(v, 1 - v) < .015)
    c.img[edge] = lin("#c8c0b0")
    g = c.g
    for i in range(12):
        x, y = g.uniform(-1.1, 1.1), g.uniform(-1.1, 1.1)
        a = g.uniform(0, 3.14)
        for s_ in (-1, 1):
            c.put(ellipse(x + math.cos(a + s_ * 1.4) * .16, y + math.sin(a + s_ * 1.4) * .16, .14, .05, a + s_ * 1.4), "#3f7a3a")
        c.put(ellipse(x, y, .15, .11, a), "#f2d01a")
        c.put(ellipse(x - .03, y + .03, .07, .04, a), "#f8e870", a=.8)
        c.put(circle(x + math.cos(a) * .15, y + math.sin(a) * .15, .02), "#d8b80a")
    c.brush(.04)


@design("birds on the wires", "#1a1420")
def d_wires(c, back):
    c.fill(c.vgrad([(-1.2, "#f6c06a"), (0, "#f08a5a"), (1.2, "#7a5a9a")]))
    c.put(circle(.3 if not back else -.3, -.5, .3), "#fff0b0", soft=3)
    g = c.g
    for k in range(4):
        y0 = .55 - k * .35
        xs = np.linspace(-1.4, 1.4, 60)
        ys = y0 - .12 * (1 - (xs / 1.4) ** 2) + k * .02 * xs
        for i in range(59):
            c.put(seg(xs[i], ys[i], xs[i + 1], ys[i + 1], .006), "#1a1420")
        for b in range(g.integers(3, 9)):
            i = g.integers(3, 57)
            x, y = xs[i], ys[i]
            d = 1 if g.random() < .5 else -1
            c.put(ellipse(x, y + .05, .04, .05), "#1a1420")
            c.put(circle(x + .02 * d, y + .11, .025), "#1a1420")
            c.put(poly([(x + .04 * d, y + .11), (x + .065 * d, y + .105), (x + .04 * d, y + .1)]), "#1a1420")
            c.put(poly([(x - .02 * d, y + .02), (x - .08 * d, y - .04), (x - .05 * d, y + .03)]), "#1a1420")
    c.put(rect(-1.05 if not back else 1.05, -.3, .03, 1.2), "#1a1420")
    for k in range(4):
        c.put(rect(-1.05 if not back else 1.05, .55 - k * .35 - .1, .14, .012), "#1a1420")
    c.brush(.06)


@design("blue flowers on white", "#1f3a8a")
def d_porcelain(c, back):
    c.fill("#f6f4ee")
    g = c.g
    b = "#1f3a8a"
    for k in range(7):
        x0, y0 = -1.4, g.uniform(-1.2, 1.2)
        pts = []
        for q in range(40):
            x0 += .075
            y0 += math.sin(q * .5 + k) * .04
            pts.append((x0, y0))
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            c.put(seg(ax, ay, bx, by, .006), b)
        for q, (x, y) in enumerate(pts[::3]):
            s_ = 1 if q % 2 else -1
            c.put(ellipse(x, y + s_ * .06, .05, .022, s_ * .8), b)
    for i in range(17):
        x, y, r = g.uniform(-1.05, 1.05), g.uniform(-.95, .95), g.uniform(.12, .26)
        for p in range(6):
            a = p / 6 * 6.283
            c.put(ellipse(x + math.cos(a) * r * .55, y + math.sin(a) * r * .55, r * .5, r * .3, a), b)
            c.put(ellipse(x + math.cos(a) * r * .55, y + math.sin(a) * r * .55, r * .35, r * .17, a), "#5a7ac8")
        c.put(circle(x, y, r * .25), "#f6f4ee")
        c.put(circle(x, y, r * .15), b)
    c.brush(.03)


@design("a light on the rocks", "#2a3a4a")
def d_light(c, back):
    c.fill(c.vgrad([(-.2, "#f2b88a"), (.4, "#8a7ab0"), (1.2, "#2a3a6a")]))
    lx = .35 if not back else -.35
    c.put(poly([(lx, .55), (-1.5, 1.0), (-1.5, .3)] if not back else [(lx, .55), (1.5, 1.0), (1.5, .3)]), "#fff4c8", a=.35)
    c.put(rect(0, -.8, 2, .62), c.vgrad([(-1.4, "#1a2a3a"), (-.2, "#3a5a78")]))
    g = c.g
    for i in range(140):
        y = g.uniform(-1.4, -.22)
        c.put(rect(g.uniform(-1.3, 1.3), y, .04 + .05 * (-.2 - y), .004), "#c8b8c8", a=.5)
    for i in range(14):
        x, y = lx + g.normal(0, .35), -.3 + g.normal(0, .08)
        c.put(ellipse(x, y, g.uniform(.1, .25), g.uniform(.06, .14), g.uniform(-.3, .3)), mixc("#3a3434", "#5a5048", g.random()))
    c.put(poly([(lx - .1, -.25), (lx + .1, -.25), (lx + .07, .45), (lx - .07, .45)]), "#f2eee6")
    for q in range(3):
        y = -.15 + q * .22
        c.put(poly([(lx - .1 + q * .009, y), (lx + .1 - q * .009, y), (lx + .1 - q * .009 - .006, y + .08), (lx - .1 + q * .009 + .006, y + .08)]), "#b8302a")
    c.put(rect(lx, .5, .09, .05), "#2a2a2a")
    c.put(rect(lx, .5, .06, .04), "#fff0a0")
    c.put(poly([(lx - .1, .55), (lx + .1, .55), (lx, .66)]), "#2a2a2a")
    c.brush(.06)


PAINTED = list(DESIGNS)          # the order in which hearts get them: the first ones go first
GOLD = "gold"                    # one heart of leaf gold: the look the recipe made (5), no picture


# ------------------------------------------------------------------ where a corner of a heart lies in its picture
def heart_frame(V, T=None):
    """the middle (x, y) of the painted part of a heart (corners V, painted triangles T), in its own frame"""
    if T is not None:
        V = V[np.unique(T)]
    return np.array([0.0, (V[:, 1].min() + V[:, 1].max()) / 2])


def heart_uv(V, Nv, T, mid):
    """corners V (x, y up, z towards the front), their normals, the painted triangles T -> (side per triangle: 0 front, 1 back;
    uv per triangle corner (len(T), 3, 2), v down)"""
    side = (Nv[T][..., 2].mean(1) < 0).astype(int)        # by the corners' normals (the engine's triangles turn the other way round)
    p = V[T] + PUSH * Nv[T] * np.array([1, 1, 0])
    u = (p[..., 0] - mid[0] + HALF) / (2 * HALF)
    v = (mid[1] + HALF - p[..., 1]) / (2 * HALF)
    u = np.where(side[:, None] == 0, u * .5, .5 + .5 * (1 - u))
    return side, np.stack([u, v], -1)


def rimness(V, Nv, T, mid, n=N):
    """for each pixel of a square: how much the painted surface there faces out of the picture (|n.z|), front and back"""
    side, uv = heart_uv(V, Nv, T, mid)
    out = []
    for s in (0, 1):
        im = Image.new("L", (n, n), 0)
        dr = ImageDraw.Draw(im)
        on = np.nonzero(side == s)[0]
        nz = np.abs(Nv[T[on]][..., 2]).mean(1)
        o = np.argsort(nz)                 # where the push folds the sides over the face (in the notch), the face is drawn last and wins
        for t, q in zip(on[o], nz[o]):
            pts = [(float((x - .5 * s) * 2 * n), float(y * n)) for x, y in uv[t]]
            dr.polygon(pts, fill=int(round(q * 255)))
        out.append(np.asarray(im, np.float32) / 255)
    return out


def heart_picture(name, V, Nv, T):
    """the picture of design `name` for a heart of corners V, normals Nv, painted triangles T -> its file (made once)"""
    ART_DIR.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in name)
    f = ART_DIR / f"heart_{VERSION}_{slug}.png"
    if f.exists():
        return f
    fn, band = DESIGNS[name]
    mid = heart_frame(V, T)
    rim = rimness(V, Nv, T, mid)
    seed = zlib.crc32(name.encode()) % 100000
    sides = []
    for back in (0, 1):
        c = Canvas(seed + 101 * back)
        fn(c, bool(back))
        w = smooth(.3, .5, rim[back])
        w = ndimage.grey_dilation(w, size=3)                    # what a corner might read a pixel out stays painted
        img = c.img * w[..., None] + lin(band) * (1 - w[..., None])
        e = np.abs(ndimage.sobel(smooth(.36, .44, rim[back])))  # a fine line where the face turns into the side, as a painter edges it
        img = img * (1 - np.clip(e * .5, 0, .35))[..., None] + lin(band) * np.clip(e * .5, 0, .35)[..., None]
        if not back:
            sign(img, np.random.default_rng(seed))
        sides.append(img)
    pic = np.concatenate(sides, 1)
    tmp = f.with_suffix(".tmp.png")
    Image.fromarray(np.rint(srgb(pic) * 255).astype(np.uint8)).save(tmp, compress_level=4)
    tmp.replace(f)                                                # whole or not at all: other processes may make it too
    return f


def sign(img, g):
    """the painter's name, a scribble low on the right of the front"""
    n = img.shape[0]
    x0, y0 = int(n * .63), int(n * .72)
    pts = []
    x = 0.0
    for i in range(70):
        x += g.uniform(.6, 1.4)
        pts.append((x0 + x, y0 + 6 * math.sin(i * g.uniform(.8, 1.6)) + g.normal(0, 1.2)))
    im = Image.fromarray(np.zeros((n, n), np.uint8))
    ImageDraw.Draw(im).line(pts, fill=255, width=2)
    m = np.asarray(im, np.float32)[..., None] / 255
    dark = img.mean(-1, keepdims=True) > .25
    col = np.where(dark, lin("#1a1a1a"), lin("#f2eee6"))
    img[:] = img * (1 - m * .85) + col * m * .85


# ------------------------------------------------------------------ which heart gets which design: every heart its own, as long as there are designs
def assign(points, names, salt):
    """points [(x, z)] in the world -> name per point: in the order of a shuffled list, the points sorted from west to east; when the designs run out,
    each further point takes the design used farthest from it"""
    order = sorted(range(len(points)), key=lambda i: (round(points[i][0], 1), round(points[i][1], 1)))
    g = np.random.default_rng(zlib.crc32(salt.encode()))
    pool = list(names)
    g.shuffle(pool)
    out = {}
    for k, i in enumerate(order):
        if k < len(pool):
            out[i] = pool[k]
        else:
            best = max(pool, key=lambda nm: min([math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]) for j, v in out.items() if v == nm] or [1e9]))
            out[i] = best
    return [out[i] for i in range(len(points))]


# ------------------------------------------------------------------ the bears of facets: every face flat, so each takes the picture straight on
BEAR_HALF, BEAR_MID = 1.6, 1.5          # metres: the square stands round the bear, its middle so high
BEAR = ["mosaic", "dots", "stripes of a blanket", "triangles", "marbled paper", "diamonds", "little hearts", "blue flowers on white", "lemons on tiles",
        "map of streets", "succulents", "stars and clouds of space", "koi", "monarchs"]


def bear_uv(V, T):
    """corners V (x, y up, z), the painted triangles T -> (axis each face looks along: 0 x, 1 y, 2 z; uv per triangle corner, v down)"""
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    ax = np.abs(fn).argmax(1)
    p = V[T]
    a = np.where(ax[:, None] == 0, p[..., 2], p[..., 0])
    b = np.where(ax[:, None] == 1, p[..., 2] + BEAR_MID, p[..., 1])
    u = (a + BEAR_HALF) / (2 * BEAR_HALF)
    v = (BEAR_MID + BEAR_HALF - b) / (2 * BEAR_HALF)
    return ax, np.stack([u, v], -1)


def bear_picture(name):
    """the picture of design `name` for a bear: one square of 2048 pixels over 3.2 m -> its file (made once)"""
    ART_DIR.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in name)
    f = ART_DIR / f"bear_{VERSION}_{slug}.png"
    if f.exists():
        return f
    fn, band = DESIGNS[name]
    c = Canvas(zlib.crc32(name.encode()) % 100000 + 7, n=2048)
    fn(c, False)
    tmp = f.with_suffix(".tmp.png")
    Image.fromarray(np.rint(srgb(c.img) * 255).astype(np.uint8)).save(tmp, compress_level=4)
    tmp.replace(f)
    return f


def heart_form(built=HOME / "scratch-ref/sf-drive/work/items/built", surf=HOME / "scratch-ref/sf-drive/work/items/engine/surf2k"):
    """the finest form of the hearts: its corners, their normals and the painted triangles"""
    import json
    names = [l["name"] for l in json.loads((surf / "layers.json").read_text())["layers"]]
    z = np.load(built / "heart_sculpture.npz", allow_pickle=True)
    V, n, T, su = (z["0.0.item." + k] for k in ("position", "normal", "index", "isurf"))
    n = n[:, :3].astype(np.float32) / 127
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    T = T.astype(np.int64)
    return V.astype(np.float64), n, T[su[T[:, 0], 0] == names.index("paint")]


def sheet(out, n=384):
    """every design once, front and back of a heart, on one sheet"""
    V, Nv, T = heart_form()
    mid = heart_frame(V, T)
    rim = rimness(V, Nv, T, mid, n)
    names = list(DESIGNS)
    tiles = []
    for nm in names:
        fn, band = DESIGNS[nm]
        row = []
        for back in (0, 1):
            c = Canvas(zlib.crc32(nm.encode()) % 100000 + 101 * back, n=n)
            fn(c, bool(back))
            w = smooth(.3, .5, rim[back])[..., None]
            row.append(c.img * w + lin(band) * (1 - w))
        tiles.append(np.concatenate(row, 1))
    cols = 6
    rows = math.ceil(len(tiles) / cols)
    h, w = tiles[0].shape[:2]
    big = np.ones((rows * h, cols * w, 3), np.float32)
    for k, t in enumerate(tiles):
        big[(k // cols) * h:(k // cols + 1) * h, (k % cols) * w:(k % cols + 1) * w] = t
    Image.fromarray(np.rint(srgb(big) * 255).astype(np.uint8)).save(out, quality=90)
    print(len(names), "designs ->", out)


if __name__ == "__main__":
    if "--sheet" in sys.argv:
        sheet(sys.argv[sys.argv.index("--sheet") + 1])
