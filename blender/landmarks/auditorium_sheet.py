"""Sheet of the Bill Graham Civic Auditorium: what is behind its three great arched windows, by day (grey shades, the floors and stairs of the lobby) and in the evening, when lamps colour
the wall behind them, each window with other colours.   tools/py.sh auditorium_sheet.py   writes tex/bgarch_{c,m,n,e}.webp; three pictures of 6.9 x 10.4 m side by side"""
import math, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

T = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive")) / "work/landmarks/public/assets/landmarks/tex"
W, H, K = 480, 720, 3           # one window
HUE = [((.55, .02, .95), (.75, .05, .85), (.04, .20, 1.0)), ((.02, .22, 1.0), (.02, .55, .95), (.12, .85, .45)), ((.75, .80, .25), (1.0, .55, .18), (1.0, .28, .07))]


def lin(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def enc(c):
    c = np.clip(c, 0, 1)
    return (np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)


def inside(k):
    """light and shade of the room: 1 = lit wall; slabs, a flight of stairs, columns before it"""
    s = 2
    im = Image.new("L", (W * s, H * s), 205)
    d = ImageDraw.Draw(im)
    X, Y = (lambda x: x / 6.9 * W * s), (lambda z: (10.4 - z) / 10.4 * H * s)      # metres
    d.rectangle([0, Y(10.4), W * s, Y(8.7)], fill=150)                              # the ceiling's shade
    for x in (-.15, 2.05, 4.35, 6.6):                                               # columns
        d.rectangle([X(x), 0, X(x + .5), H * s], fill=96)
        d.rectangle([X(x + .05), 0, X(x + .16), H * s], fill=140)
    for z, t in ((2.35, .42), (5.9, .38)):                                          # floors with their railings
        d.rectangle([0, Y(z), W * s, Y(z - t)], fill=52)
        d.rectangle([0, Y(z + 1.02), W * s, Y(z + .96)], fill=70)
        for x in np.arange(0, 6.9, .16):
            d.line([X(x), Y(z + 1.0), X(x), Y(z)], fill=120, width=s)
    q = -1 if k == 1 else 1                                                         # stairs up to the next floor
    a, b = (.6, 6.2) if q > 0 else (6.2, .6)
    d.polygon([(X(a), Y(2.35)), (X(b), Y(5.9)), (X(b), Y(5.4)), (X(a), Y(1.85))], fill=60)
    d.line([X(a), Y(3.35), X(b), Y(6.9)], fill=78, width=3 * s)
    im = im.filter(ImageFilter.GaussianBlur(1.6 * s)).resize((W, H), Image.LANCZOS)
    a = np.asarray(im).astype(float) / 255
    v = np.linspace(0, 1, H)[:, None]
    a = a * (.62 + .38 * np.abs(np.sin(v * math.pi * 3.1 + .4)))                    # light from strips at every floor
    return a


day, night = [], []
for k in range(K):
    a = inside(k)
    u, v = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    t = np.clip(u + .10 * np.sin(v * 5 + k), 0, 1)[..., None]
    c0, c1, c2 = (np.array(c) for c in HUE[k])
    hue = np.where(t < .5, c0 + (c1 - c0) * t * 2, c1 + (c2 - c1) * (t * 2 - 1))
    hue = hue ** 1.6
    e = hue * (a[..., None] ** 1.5) * 1.15
    e += hue * .10
    foot = np.exp(-((1 - v) / .10) ** 2)[..., None]                                 # strongest above the sill, where the lamps stand
    e = np.minimum(1, e * (.72 + .7 * foot))
    night.append(e)
    n = np.random.default_rng(k).normal(0, 1, (H // 24, W // 24))
    n = np.asarray(Image.fromarray(n.astype(np.float32)).resize((W, H), Image.BICUBIC))
    d = (.022 + .13 * a ** 1.5 + .006 * n)[..., None] * np.array([.93, 1.0, 1.02])
    blind = np.zeros((H, W))                                                        # pale shades let down behind some of the panes
    for col in range(9):
        z = [.25, .25, .45, .30, .55, .55, .30, .25, .40][(col + 4 * k) % 9]
        blind[:int(H * z), int(W * col / 9):int(W * (col + 1) / 9)] = 1
    fold = .93 + .07 * np.sin(np.arange(W) * 1.3)[None]
    d = d * (1 - .8 * blind[..., None]) + (blind * fold)[..., None] * .8 * np.array([.34, .355, .335])
    day.append(d)
C, E = np.concatenate(day, 1), np.concatenate(night, 1)
z = np.zeros(C.shape[:2])
M = np.stack([z + 1, z + .16, z], -1)
for q, a, w in (("c", enc(C), 82), ("e", enc(E), 86), ("m", (M * 255).astype(np.uint8), 60), ("n", np.full((*C.shape[:2], 3), (128, 128, 255), np.uint8), 60)):
    im = Image.fromarray(a)
    if q in "mn":
        im = im.resize((96, 48))
    im.save(T / f"bgarch_{q}.webp", quality=w, method=6)
    print(q, im.size, (T / f"bgarch_{q}.webp").stat().st_size // 1000, "kB")
Image.fromarray(np.concatenate([enc(C), enc(E)], 0)).save(T.parents[3] / "sheets/bgarch.jpg", quality=85)
