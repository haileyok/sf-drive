"""Sheets for buildings one can walk up to (textures.py has those for the towers). Neutral in colour, mean albedo 0.75, tinted by the vertex colours.

  ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/surfaces.py [name ...]

ashlar     3.2 m, 2048 px: dressed light granite, 1.6 mm per pixel, no joints (those are modelled)
rain       the same stone below a ledge: 3.2 m wide, 1.6 m high, soot and water marks at the top that run out into clean stone at the bottom
rooms      windows without frames: 12 x 6 cells of 1 : 2, rows 0 to 2 lit, 3 to 5 the same rooms dark (blinds, curtains, a lamp)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import textures as T
from textures import np, nd, acg, lin, neutral, noise, blur, normal, save
T.R = np.random.default_rng(23)
R = T.R


def base(n, m=None, s=640):
    """dressed granite: grains of quartz, felspar and mica of 2 to 6 mm"""
    m = m or n
    g = np.zeros((m, n), np.float32)
    for size, w, th in ((1.0, .6, .0), (1.7, .7, .3), (2.8, .4, .6)):
        a = nd.gaussian_filter(R.standard_normal((m, n)), size, mode="wrap")
        a /= a.std()
        g += w * np.tanh((a - th) * 2.2)
    g = (g - g.mean()) / g.std()
    mica = nd.gaussian_filter(R.standard_normal((m, n)), 1.2, mode="wrap")
    mica = np.clip(mica / mica.std() - 2.1, 0, 1)
    b = noise(n, 2.4, m=m)
    st = noise(n, 2.0, 2, 1, 9, m=m)
    c = .75 * (1 + .055 * g + .10 * (b - .5) - .30 * mica)
    c = c[..., None] * (1 + (noise(n, 2.2, m=m)[..., None] - .5) * np.array([.05, .0, -.07]))
    dirt = np.clip(b * .5 + st * .7 - .62, 0, 1)
    c *= 1 - .34 * dirt[..., None] * np.array([.9, 1, 1.14])
    tool = nd.gaussian_filter(R.standard_normal((m, n)), (1.0, 1.4), mode="wrap")
    h = .00035 * tool / tool.std() * .5 + .0002 * g - .0004 * mica + .0012 * (noise(n, 2.2, 3, m=m) - .5)
    return c, h, dirt, g


def ashlar(n=2048):
    c, h, dirt, g = base(n)
    chip = np.clip(noise(n, 1.4, 12) - .985, 0, 1) * 60
    h = h - .0015 * blur(np.clip(chip, 0, 1), 1.2)
    save("ashlar", c, 1, np.clip(.74 + .10 * dirt - .03 * g, 0, 1), 0, normal(h, 640 / 2 * 1.5), q=80, nq=84)


def rain(n=2048, m=1024):
    c, h, dirt, g = base(n, m)
    y = np.linspace(0, 1, m)[:, None] * 1.6  # metres below the ledge
    x = np.arange(n)[None] / 640
    s = np.zeros((m, n), np.float32)
    wob = nd.gaussian_filter1d(nd.gaussian_filter(R.standard_normal((m, n)), (40, 3), mode="wrap"), 6, axis=0)
    wob = wob / wob.std() * .006
    for i in range(150):
        cx, w, L, k = R.uniform(0, 3.2), R.uniform(.008, .06) * R.choice((1, 1, 2)), R.uniform(.15, 1.5) * R.uniform(.5, 1), R.uniform(.1, .5)
        d = np.abs((x + wob - cx + 1.6) % 3.2 - 1.6)
        s += np.exp(-(d / (w * (1 + .25 * y))) ** 2) * k * np.clip(1 - y / L, 0, 1) ** .8
    band = np.clip(1 - y / (.10 + .22 * noise(n, 1.8, 2, m=m)[0:1])[...], 0, 1) ** .7
    clean = np.zeros((m, n), np.float32)
    for i in range(26):  # where the water runs hard the stone is washed white
        cx, w, L = R.uniform(0, 3.2), R.uniform(.01, .05), R.uniform(.5, 1.6)
        d = np.abs((x + wob - cx + 1.6) % 3.2 - 1.6)
        clean += np.exp(-(d / w) ** 2) * np.clip(1 - y / L, 0, 1) * R.uniform(.3, .9)
    s = np.clip(s * .85 + band * .60 * (.55 + .9 * noise(n, 1.5, 6, m=m)), 0, 1.25) * (.7 + .5 * noise(n, 1.6, 3, m=m)) * (1 - .8 * np.clip(clean, 0, 1))
    s *= np.clip((1.6 - y) / .35, 0, 1)
    k = np.clip(s, 0, 1)[..., None]
    c = c * (1 - .74 * k * np.array([.94, 1, 1.06]))
    save("rain", c, 1, np.clip(.76 + .14 * s, 0, 1), 0, normal(h, 640 / 2 * 1.5), q=82, nq=84)


# ------------------------------------------------------------------ rooms

def room(w, h, lit, seed):
    """a room seen through a window of w x h pixels (1 : 2, 1.4 x 2.8 m) by someone below on the pavement: walls, ceiling with a lamp, a door, a
    cupboard, pictures. Straight rays, one bounce of light worked out by distance."""
    r = np.random.default_rng(seed)
    W, D, H = r.uniform(3.6, 6), r.uniform(4, 7), 3.6
    ox = r.uniform(.25, .75)
    x, y = np.meshgrid((np.arange(w) + .5) / w * 1.4 - .7, 2.95 - (np.arange(h) + .5) / h * 2.8)
    d = np.stack([(x - r.uniform(-.8, .8)) * .12 + r.uniform(-.25, .25), np.full_like(x, .42), np.ones_like(x)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.stack([x + ox * 0, y, np.zeros_like(x)], -1)
    x0, x1 = -W * ox, W * (1 - ox)
    t = np.stack([np.where(d[..., 0] < 0, (x0 - o[..., 0]) / np.minimum(d[..., 0], -1e-6), (x1 - o[..., 0]) / np.maximum(d[..., 0], 1e-6)),
                  (H - o[..., 1]) / d[..., 1], (D - o[..., 2]) / d[..., 2]], -1)
    k = t.argmin(-1)
    p = o + d * t.min(-1)[..., None]
    wall = np.array([(.66, .60, .50), (.62, .62, .58), (.55, .60, .56), (.68, .58, .46), (.72, .70, .64)][r.integers(5)])
    c = np.where((k == 1)[..., None], np.array([.80, .78, .73]), wall)
    if1 = lambda a, b: np.where(a[..., None], b, c)
    back = k == 2
    q = lambda x0, x1, y0, y1: back & (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1)
    dx = r.uniform(x0 + .3, x1 - 1.3)
    c = if1(q(dx - .1, dx + 1.1, 0, 2.35), np.array([.30, .20, .12]))
    c = if1(q(dx, dx + 1.0, 0, 2.25), np.array([.22, .13, .08]))
    c = if1(q(x0, x1, 2.95, 3.05), np.array([.42, .32, .22]))
    for i in range(r.integers(1, 4)):
        a, b = r.uniform(x0, x1 - .8), r.uniform(1.4, 1.9)
        c = if1(q(a, a + .8, b, b + .6), np.array([.12, .09, .07]))
        c = if1(q(a + .05, a + .75, b + .05, b + .55), np.array([r.uniform(.2, .6), r.uniform(.25, .5), r.uniform(.2, .45)]))
    if r.random() < .5:
        a = r.uniform(x0, x1 - 1.5)
        c = if1(q(a, a + 1.4, 0, 2.5), np.array([.20, .13, .08]) * (1 + .6 * (((p[..., 1] * 2.6) % 1) > .15))[..., None])
    L = np.array([r.uniform(-.4, .4), 3.0, r.uniform(1.6, D * .7)])
    v = L - p
    dd = np.linalg.norm(v, axis=-1)
    nr = np.where((k == 1)[..., None], np.array([0, -1, 0]), np.where(back[..., None], np.array([0, 0, -1.0]), np.stack([-np.sign(d[..., 0]), 0 * x, 0 * x], -1)))
    f = np.clip((v * nr).sum(-1) / dd, 0.12, 1) / (dd * dd + .6) + .10
    warm = np.array([(1, .74, .46), (1, .80, .56), (1, .86, .68), (.95, .97, 1)][r.integers(4)])
    e = c * f[..., None] * warm * 2.1
    # the lamp: a globe on a rod
    b = L - o
    tt = (b * d).sum(-1)
    miss = np.linalg.norm(o + d * tt[..., None] - L, axis=-1)
    g = np.clip((.17 - miss) / .02, 0, 1)
    e = e * (1 - g[..., None]) + g[..., None] * np.array([3.4, 2.9, 2.2])
    e += (np.exp(-(miss / .35) ** 2) * .25)[..., None] * warm
    day = c * (.030 + .16 * np.exp(-p[..., 2] / 1.6))[..., None]  # by day only what falls in through the window
    return day, e * (1 if lit else 0)


def rooms(N=2048, C=12, RW=6):
    cw, ch = N // C, N // RW
    A, E = np.zeros((N, N, 3), np.float32), np.zeros((N, N, 3), np.float32)
    rough = np.full((N, N), .05, np.float32)
    for j in range(3):
        for i in range(C):
            n = j * C + i
            r = np.random.default_rng(100 + n)
            day, e = room(cw, ch, True, 500 + n)
            y, x = np.mgrid[0:ch, 0:cw]
            y, x = y / ch, x / cw
            kind = ("blind", "blind", "curtain", "none", "slats", "net")[n % 6] if r.random() < .8 else "none"
            cover = np.zeros((ch, cw))
            col = np.array([.70, .66, .56])
            thru = .28
            if kind == "blind":
                cover = (y < r.choice((.18, .3, .46, .5, .62, .95))).astype(float)
                col = col * (1 + .03 * np.sin(x * 60))[..., None]
            elif kind == "slats":
                b = r.choice((.35, .6, .98))
                cover = (y < b) * (.55 + .45 * (np.sin(y * ch * .75) > -.5))
                col = np.array([.62, .61, .57]) * (.75 + .25 * np.sin(y * ch * .75))[..., None]
                thru = .10
            elif kind in ("curtain", "net"):
                g = r.uniform(.14, .26) + (0 if kind == "curtain" else .1)
                w = g + .10 * np.sin(np.pi * y) * (kind == "curtain") - .05 * y
                d = np.minimum(x, 1 - x)
                cover = np.clip((w - d) / .012, 0, 1)
                fold = .72 + .28 * np.sin(np.minimum(d, w) * cw * .42 + 1.5 * y)
                col = np.array([(.66, .61, .50), (.42, .16, .12), (.30, .34, .24), (.72, .70, .64)][r.integers(4)]) * fold[..., None]
                thru = .22 if kind == "curtain" else .4
            elif r.random() < .5:
                cover = (y < .12).astype(float)
            k = cover[..., None]
            shade = np.clip(1 - .5 * np.exp(-y / .05) - .35 * np.exp(-np.minimum(x, 1 - x) / .05), 0, 1)[..., None]
            day = day * (1 - k) + k * col * .50 * shade
            e2 = e * (1 - k) + k * col * thru * (e.mean((0, 1)) * 2.4)
            for row, on in ((j, 1), (j + 3, 0)):
                sy, sx = slice(row * ch, row * ch + ch), slice(i * cw, i * cw + cw)
                A[sy, sx] = day
                E[sy, sx] = e2 * on
    h = noise(N, 3.0, 2) * .8  # old glass is not quite flat
    save("rooms", np.clip(A, .004, 1), 1, rough + .05 * noise(N, 2.2), 0, normal(h, .9), T.expose(E, .85), q=84)


ALL = dict(ashlar=ashlar, rain=rain, rooms=rooms)
if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()
