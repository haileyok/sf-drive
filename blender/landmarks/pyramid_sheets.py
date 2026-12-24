"""Sheets for the Transamerica Pyramid and its park, own work.   venv/bin/python blender/landmarks/pyramid_sheets.py [name ...]
  -> tex/quartz_{c,m,n}.webp     precast panel of white quartz aggregate, sand-blasted: 2 m in 2048 px, grains of 1..5 mm, pits, faint clouds
     tex/pebble_{c,m,n}.webp     exposed aggregate of the low band of the belt and of the benches' bases: 1.2 m in 1024 px, river pebbles 4..14 mm
     tex/duff_{c,m,n}.webp       redwood litter: sprigs with flat needles, old ones grey-brown under fresh rust-red ones, cones, dark soil: 1 m in 1024 px
     tex/redbark_{c,m,n}.webp    redwood bark, fibrous ridges up the trunk: 1.6 m wide (round the trunk) and 1.6 m high in 1024 px
All but duff and redbark are neutral (mean albedo 0.75 linear) and take their colour from the vertex tint; duff and redbark carry their own colour."""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).parent))
from textures import blur, noise, normal, save, lin

smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def grains(n, count, r0, r1, rng, hard=1.0):
    """tileable field of round grains: id map (0 = none), and height 0..1 of each pixel inside a grain"""
    ids = np.zeros((n, n), np.int32)
    h = np.zeros((n, n), np.float32)
    cx, cy = rng.random(count) * n, rng.random(count) * n
    rr = r0 + (r1 - r0) * rng.random(count) ** 2
    ax = rng.uniform(.6, 1.0, count)
    th = rng.random(count) * math.pi
    for k in range(count):
        r = rr[k]
        m = int(r) + 2
        ys, xs = np.mgrid[-m:m + 1, -m:m + 1]
        c, s = math.cos(th[k]), math.sin(th[k])
        u, v = (xs * c + ys * s) / r, (-xs * s + ys * c) / (r * ax[k])
        d = u * u + v * v
        inside = d < 1
        Y, X = (ys + int(cy[k])) % n, (xs + int(cx[k])) % n
        hv = np.sqrt(np.clip(1 - d, 0, 1)) ** hard
        sel = inside & (hv > h[Y, X])
        h[Y[sel], X[sel]] = hv[sel]
        ids[Y[sel], X[sel]] = k + 1
    return ids, h


def quartz(n=2048):
    """2 m: white matrix, crushed quartz in it, blasted so the grains stand a little proud; dark mica and grey stone among them"""
    r = np.random.default_rng(1972)
    ids, gh = grains(n, 60000, 1.0, 4.2, r, .6)
    kind = r.random(60001)
    kind[0] = -1
    k = kind[ids]
    base = np.array([.80, .79, .76])
    c = np.broadcast_to(base, (n, n, 3)).copy()
    tone = r.uniform(.92, 1.1, 60001)[ids]
    quartz_ = (k > .18)                                  # clear and milky quartz: brighter, a little blue
    grey = (k >= 0) & (k <= .18) & (k > .04)
    dark = (k >= 0) & (k <= .04)
    c[quartz_] = (np.array([.86, .87, .88]) * tone[quartz_, None])
    c[grey] = (np.array([.52, .51, .49]) * tone[grey, None])
    c[dark] = (np.array([.16, .15, .15]) * tone[dark, None])
    cloud = noise(n, 2.4, 2)                             # the mix was not even from batch to batch
    c *= (.95 + .08 * cloud)[..., None] * (1 + (noise(n, 2.2, 3) - .5)[..., None] * np.array([.03, .0, -.04]))
    pits = (noise(n, .8, 200) > .985)
    pits = nd.binary_dilation(pits, iterations=1)
    c *= (1 - .35 * blur(pits.astype(np.float32), .8))[..., None]
    c *= (.75 / c.mean())
    h = gh * .0012 * (ids > 0) - blur(pits.astype(np.float32), .9) * .0015 + blur(noise(n, 1.4, 20), .8) * .0004
    rough = np.where(quartz_, .42, .8) - .1 * blur(cloud, 2)
    save("quartz", c, 1 - .25 * blur(pits.astype(np.float32), 1.2), np.clip(rough, .3, .9), 0, normal(blur(h, .6), n / 2.0 / 2 * 1.5))


def pebble(n=1024):
    """1.2 m of exposed aggregate: rounded river stones, cream, buff, grey and some rust, packed in a grey-beige matrix"""
    r = np.random.default_rng(5)
    ids, gh = grains(n, 26000, 2.6, 7.5, r, .5)
    m = 26001
    pal = np.array([[.82, .78, .70], [.72, .64, .52], [.62, .60, .58], [.78, .70, .60], [.55, .45, .36], [.88, .86, .82], [.40, .38, .37]])
    pick = r.choice(len(pal), m, p=[.24, .2, .18, .16, .08, .1, .04])
    tone = r.uniform(.85, 1.12, m)
    c = pal[pick][ids] * tone[ids, None]
    shade = (.75 + .25 * gh)[..., None]               # rounded tops catch the light, the sides fall into the matrix
    matrix = np.array([.58, .55, .5]) * (.9 + .2 * noise(n, 1.2, 40))[..., None]
    c = np.where((ids > 0)[..., None], c * shade, matrix)
    c *= (.94 + .1 * noise(n, 2.3, 2))[..., None]
    c *= .75 / c.mean()
    h = np.where(ids > 0, .6 + .4 * gh, 0) * .004
    ao = np.where(ids > 0, .85 + .15 * gh, .55)
    save("pebble", c, blur(ao, 1.0), np.where(ids > 0, .55, .9), 0, normal(blur(h, .7), n / 1.2 / 2 * 1.2))


def _tile_draw(draw, pts, fill, width, n):
    for ox in (-n, 0, n):
        for oy in (-n, 0, n):
            draw.line([(x + ox, y + oy) for x, y in pts], fill=fill, width=width)


def duff(n=1024):
    """1 m of the grove's floor, 1 mm a pixel: dark crumbly soil, then layer on layer of fallen sprigs (redwoods drop whole twigs with their flat needles),
    the lowest layers grey and broken, the top ones rust-red; a few cones"""
    r = np.random.default_rng(1974)
    soil = np.array([.075, .052, .036]) * (.75 + .5 * noise(n, 1.6, 30))[..., None]
    c = soil.copy()
    h = blur(noise(n, 1.2, 30), 1) * .2
    layers = 7
    for L in range(layers):
        fresh = L / (layers - 1)
        col_img = Image.new("RGB", (n, n), (0, 0, 0))
        hgt = Image.new("L", (n, n), 0)
        msk = Image.new("L", (n, n), 0)
        dc, dh, dm = ImageDraw.Draw(col_img), ImageDraw.Draw(hgt), ImageDraw.Draw(msk)
        count = int(700 * (1.4 - .8 * fresh))
        for _ in range(count):
            x, y = r.random() * n, r.random() * n
            a = r.random() * 2 * math.pi
            L_ = r.uniform(25, 85)
            bend = r.uniform(-.25, .25)
            old = r.random() < .85 - .55 * fresh
            if old:
                base = np.array([.105, .085, .07]) * r.uniform(.7, 1.3)
            else:
                base = np.array([.16, .075, .04]) * r.uniform(.6, 1.35) + np.array([.02, .02, .01]) * r.random()
            col = tuple(int(v * 255) for v in np.clip(base ** (1 / 2.2), 0, 1))
            stem = []
            steps = int(L_ / 3)
            for s in range(steps + 1):
                t = s / steps
                aa = a + bend * t
                stem.append((x + math.cos(aa) * L_ * t, y + math.sin(aa) * L_ * t))
            hv = int(120 + 120 * fresh * r.uniform(.6, 1))
            broken = old and r.random() < .7
            for s in range(1, len(stem)):
                if broken and r.random() < .4:
                    continue
                px, py = stem[s]
                aa = a + bend * s / steps
                nl = r.uniform(7, 17) * (1 - .5 * (s / len(stem)) ** 2)
                for side in (-1, 1):
                    b = aa + side * r.uniform(1.0, 1.35)
                    q = [(px, py), (px + math.cos(b) * nl, py + math.sin(b) * nl)]
                    w = 3 if not old else 2
                    _tile_draw(dc, q, col, w, n)
                    _tile_draw(dh, q, hv, w, n)
                    _tile_draw(dm, q, 255, w, n)
            _tile_draw(dc, stem, tuple(int(v * .8) for v in col), 2, n)
            _tile_draw(dh, stem, hv, 2, n)
            _tile_draw(dm, stem, 255, 2, n)
        m = np.asarray(msk, np.float32) / 255
        cc = lin(np.asarray(col_img, np.float32) / 255)
        cc *= (.8 + .4 * noise(n, 1.0, 60))[..., None]
        c = c * (1 - m[..., None]) + cc * m[..., None]
        h = np.maximum(h, m * (.3 + .7 * (L + 1) / layers) * (np.asarray(hgt, np.float32) / 255))
    # cones: 2..3 cm, egg-shaped, scales in rings
    for _ in range(14):
        x, y, a = r.random() * n, r.random() * n, r.random() * math.pi
        L_, W_ = r.uniform(18, 28), r.uniform(12, 17)
        m = int(L_) + 2
        ys, xs = np.mgrid[-m:m + 1, -m:m + 1]
        u, v = (xs * math.cos(a) + ys * math.sin(a)) / (L_ / 2), (-xs * math.sin(a) + ys * math.cos(a)) / (W_ / 2)
        d = u * u + v * v
        inside = d < 1
        Y, X = (ys + int(y)) % n, (xs + int(x)) % n
        sc = .6 + .4 * (np.sin(u * 9 + np.sign(v) * 2) * np.sin(v * 6)) ** 2
        cone = np.array([.16, .09, .05])[None, None] * sc[..., None]
        c[Y[inside], X[inside]] = cone[inside]
        h[Y[inside], X[inside]] = np.maximum(h[Y[inside], X[inside]], 1.2 * np.sqrt(1 - d[inside]) * (.8 + .2 * sc[inside]))
    ao = .55 + .45 * np.clip(blur(h, 3) * 1.2, 0, 1)
    c *= ao[..., None] ** .6
    save("duff", c, ao, .85 - .1 * np.clip(h, 0, 1), 0, normal(blur(h, .7) * .006, n / 2 * 1.2))


def redbark(n=1024):
    """1.6 x 1.6 m of redwood bark (u round the trunk, v up): long fibrous ridges that split and join, deep dark furrows, the ridge tops
    weathered grey-brown and the fresh fibre in the furrow walls cinnamon"""
    r = np.random.default_rng(1974)
    long = noise(n, 2.6, 2, .07, 1.0)                         # stretched up the trunk
    fine = noise(n, 1.6, 30, .1, 1.0)
    fib = noise(n, 1.0, 120, .05, 1.0)
    ridge = smooth(long * .7 + fine * .3, .35, .75)
    h = ridge * .9 + fib * .1
    top = np.array([.24, .17, .13])
    wall = np.array([.30, .13, .07])
    furrow = np.array([.06, .035, .025])
    t = ridge[..., None]
    c = furrow + (wall - furrow) * np.clip(t * 2, 0, 1) + (top - wall) * np.clip(t * 2 - 1, 0, 1)
    c *= (.8 + .4 * fib)[..., None] * (.9 + .2 * noise(n, 2.2, 2))[..., None]
    lichen = smooth(noise(n, 2.0, 4), .78, .9) * ridge
    c = c * (1 - .5 * lichen[..., None]) + np.array([.28, .30, .24]) * .5 * lichen[..., None]
    save("redbark", c, .4 + .6 * ridge, .9, 0, normal(blur(h, .8) * .03, n / 1.6 / 2))


ALL = dict(quartz=quartz, pebble=pebble, duff=duff, redbark=redbark)
if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()
