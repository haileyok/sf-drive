"""Pictures for the insides of shops (engine/export/houses.ts, shopInside): floors, walls, ceilings and counters, as engine/CONTRACT.md wants them:
<name>_c.webp (colour, sRGB) and <name>_d.png (r,g normal along +u and +v, v down the picture; b roughness; a metal = 0).

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_rooms_tex.py

Scans from Poly Haven (CC0; raw/ph, read only): oak veneer, concrete floor, plastered wall, red brick. The tiles, the terrazzo, the pressed tin and the marble are
drawn here. Real sizes are in ROOM_TEX of houses.ts (metres per picture, across and down). Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex.
"""
import os

import numpy as np
from PIL import Image, ImageDraw

PH = os.path.expanduser("~/scratch-ref/sf-drive/raw/ph/")
OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
rng = np.random.default_rng(7)


def smooth(shape, cells, amp=1.0):
    """Value noise that tiles: random cells scaled up smoothly (wrapped by padding before the resize)."""
    h, w = shape
    g = rng.random((cells, cells)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    im = Image.fromarray(g, "F").resize(((cells + 4) * w // cells, (cells + 4) * h // cells), Image.BICUBIC)
    a = np.asarray(im)
    oy, ox = 2 * h // cells, 2 * w // cells
    return (a[oy:oy + h, ox:ox + w] - 0.5) * amp


def blur(a, sigma):
    """Gaussian blur that wraps, separable, by rolls."""
    k = int(np.ceil(sigma * 3))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    for ax in (0, 1):
        a = sum(np.roll(a, i, ax) * w[i + k] for i in range(-k, k + 1))
    return a


def normals(height, strength):
    """Normal from a height field in pixels (wraps): x along +u (columns), y along +v (rows, down the picture)."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = np.dstack([-dx, -dy, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


def save(name, col_lin, n, rough):
    """col_lin: linear reflectance 0..1 (h, w, 3); n: unit normals; rough 0..1."""
    c = (np.clip(col_lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(c, "RGB").save(f"{OUT}{name}_c.webp", quality=92)
    d = np.dstack([(n[..., 0] * 0.5 + 0.5) * 255 + 0.5, (n[..., 1] * 0.5 + 0.5) * 255 + 0.5, np.clip(rough, 0, 1) * 255 + 0.5, np.zeros(rough.shape)]).astype(np.uint8)
    Image.fromarray(d, "RGBA").save(f"{OUT}{name}_d.png", compress_level=3)
    print(name, c.shape[1], "x", c.shape[0], "mean", np.round(col_lin.reshape(-1, 3).mean(0), 3))


def scan(src, size=2048, rot=False, res="2k"):
    """A scan's colour (linear), normal (green flipped: GL has +y up the picture) and roughness, at size."""
    def rd(kind, mode):
        im = Image.open(f"{PH}{src}/{src}_{kind}_{res}.{'png' if kind == 'disp' else 'jpg'}").convert(mode)
        if im.size[0] != size:
            im = im.resize((size, size), Image.LANCZOS)
        if rot:
            im = im.transpose(Image.Transpose.ROTATE_90)
        return np.asarray(im).astype(np.float32) / 255
    c = rd("diff", "RGB") ** 2.2
    nm = rd("nor_gl", "RGB") * 2 - 1
    if rot:
        # turned a quarter: the picture's x was its y (up), its y was -x
        nm = np.dstack([-nm[..., 1], nm[..., 0], nm[..., 2]])
    n = np.dstack([nm[..., 0], -nm[..., 1], nm[..., 2]])
    return c, n, rd("rough", "L")


def flat_n(shape):
    n = np.zeros(shape + (3,), np.float32)
    n[..., 2] = 1
    return n


def tiles(px, per, gap, bevel):
    """Height of square tiles: per tiles across a picture of px, joints gap px wide, edges rounded over bevel px. Also the tile's index."""
    y, x = np.mgrid[0:px, 0:px].astype(np.float32)
    s = px / per
    fx, fy = x % s, y % s
    e = np.minimum(np.minimum(fx, s - fx), np.minimum(fy, s - fy)) - gap / 2
    h = np.clip(e / bevel, 0, 1)
    return np.sqrt(h * (2 - h)), (x // s).astype(int), (y // s).astype(int), e


os.makedirs(OUT, exist_ok=True)
P = 2048

# --- floors -------------------------------------------------------------------------------------------------------------------------------------------------------------
# black and white marble checks, 30 cm, 3 mm joints, a picture of 1.2 m
h, ix, iy, e = tiles(P, 4, 5, 3)
black = (ix + iy) % 2 == 1
tone = 1 + smooth((P, P), 4, 0.06) + smooth((P, P), 32, 0.05)
var = rng.normal(0, 0.035, (4, 4))[iy % 4, ix % 4]
col = np.where(black[..., None], np.array([0.035, 0.034, 0.033]), np.array([0.70, 0.69, 0.66])) * (tone + var)[..., None]
col = np.where((e < 0)[..., None], np.array([0.26, 0.25, 0.23]), col)
save("in_checker", col, normals(h * 4, 1.0), np.where(e < 0, 0.9, 0.28 + smooth((P, P), 16, 0.12)))

# little white hexagons with black flowers (2.5 cm across the flats), as old cafes and bars have them: a picture of 0.5 by 0.52 m, 20 across and 24 rows
W, H = P, int(P * 0.51962 / 0.5)
cols, rows = 20, 24
y, x = np.mgrid[0:H, 0:W].astype(np.float32)
wf = W / cols                       # across the flats, pixels
r = wf / np.sqrt(3)                 # corner radius
rh = H / rows                       # row pitch = 1.5 r (nearly)
best = np.full((H, W), 1e9, np.float32)
cell = np.zeros((H, W, 2), np.int32)
for dr in (-1, 0, 1):
    rr = np.floor(y / rh).astype(int) + dr
    off = np.where(rr % 2 == 1, wf / 2, 0)
    for dc in (-1, 0, 1):
        cc = np.floor((x - off) / wf).astype(int) + dc
        cx, cy = cc * wf + off + wf / 2, rr * rh + rh / 2
        # distance in the hexagon's own metric (pointy top): max of the three directions
        ax, ay = np.abs(x - cx), np.abs(y - cy) * (1.5 * r / rh)
        hd = np.maximum(ay + ax / np.sqrt(3), ax * 2 / np.sqrt(3))
        m = hd < best
        best = np.where(m, hd, best)
        cell[..., 0] = np.where(m, cc % cols, cell[..., 0])
        cell[..., 1] = np.where(m, rr % rows, cell[..., 1])
blk = np.zeros((rows, cols), bool)
for ci, rr0 in enumerate(range(0, rows, 6)):
    for c0 in range(0 if ci % 2 == 0 else 2, cols, 5):
        nb = [(0, 0), (-1, 0), (1, 0)] + ([(-1, -1), (0, -1), (-1, 1), (0, 1)] if rr0 % 2 == 0 else [(0, -1), (1, -1), (0, 1), (1, 1)])
        for dc, dr in nb:
            blk[(rr0 + dr) % rows, (c0 + dc) % cols] = True
isb = blk[cell[..., 1], cell[..., 0]]
edge = r - best                     # pixels in from the hexagon's corner radius
gap = 3.0
hh = np.clip((edge * 0.87 - gap / 2) / 2.0, 0, 1)
var = rng.normal(0, 0.03, (rows, cols))[cell[..., 1], cell[..., 0]]
tone = 1 + smooth((H, W), 8, 0.05) + var
col = np.where(isb[..., None], np.array([0.04, 0.04, 0.04]), np.array([0.66, 0.65, 0.61])) * tone[..., None]
col = np.where((hh <= 0)[..., None], np.array([0.22, 0.21, 0.19]), col)
save("in_hex", col, normals(np.sqrt(hh * (2 - hh)) * 3, 1.0), np.where(hh <= 0, 0.92, 0.55 + smooth((H, W), 16, 0.1)))

# vinyl tiles, 30 cm, two greys by turns, specks: a picture of 1.2 m (tinted by the vertex colour)
Q = 1024
h, ix, iy, e = tiles(Q, 4, 1.2, 0.8)
alt = (ix + iy) % 2 == 1
base = np.where(alt, 0.50, 0.62) * (1 + rng.normal(0, 0.03, (4, 4))[iy % 4, ix % 4])
sp = rng.random((Q, Q))
spk = np.where(sp < 0.04, 0.55, np.where(sp > 0.97, 1.35, 1.0))
spk = blur(spk, 0.7)
col = (base * spk * (1 + smooth((Q, Q), 12, 0.06)))[..., None] * np.array([1.0, 0.98, 0.94])
col = np.where((e < 0)[..., None], col * 0.6, col)
save("in_vct", col, normals(h * 1.5, 1.0), 0.5 + smooth((Q, Q), 24, 0.15))

# oak boards, 11.4 cm wide, 0.6 to 1.8 m long, butt joints staggered: from the veneer scan (1.83 m), turned so the grain runs along u
c0, n0, r0 = scan("oak_veneer_01", rot=True)
col = np.zeros_like(c0); nn = np.zeros_like(n0); ro = np.zeros_like(r0); hgt = np.ones((P, P), np.float32)
bw = P // 16
for b in range(16):
    x0 = int(rng.integers(0, P))
    x = x0
    while x < x0 + P:
        L = min(int(rng.integers(330, 1000)), x0 + P - x)
        sy, sx, k = int(rng.integers(0, 15)) * bw, int(rng.integers(0, P)), 0.82 + 0.3 * rng.random()
        cols_ = np.arange(x, x + L) % P
        src = np.arange(sx, sx + L) % P
        col[b * bw:(b + 1) * bw, cols_] = c0[sy:sy + bw][:, src] * k * np.array([1, 0.98 + 0.04 * rng.random(), 0.94 + 0.08 * rng.random()])
        nn[b * bw:(b + 1) * bw, cols_] = n0[sy:sy + bw][:, src]
        ro[b * bw:(b + 1) * bw, cols_] = r0[sy:sy + bw][:, src]
        hgt[b * bw:(b + 1) * bw, x % P] = 0
        hgt[b * bw:(b + 1) * bw, (x + 1) % P] = 0.5
        x += L
    hgt[b * bw, :] = 0
    hgt[b * bw + 1, :] = 0.5
g = normals(hgt * 2, 1.0)
n = nn * 0.7 + g * 0.6
n /= np.linalg.norm(n, axis=2, keepdims=True)
col = col * (1 - 0.45 * (hgt < 0.6)[..., None])
save("in_oak", col, n, np.clip(ro * 0.75 + 0.08, 0, 1))

# terrazzo: grey cement with chips of marble, black, rust and green, 2 to 14 mm, polished: a picture of 0.8 m
im = Image.new("RGB", (P, P), (122, 118, 110))
dr = ImageDraw.Draw(im)
pal = [(236, 232, 222), (226, 222, 210), (40, 38, 36), (150, 84, 58), (96, 108, 92), (180, 172, 160), (200, 160, 120)]
wt = np.array([0.32, 0.18, 0.16, 0.1, 0.06, 0.12, 0.06])
for _ in range(26000):
    cx, cy, s = rng.random() * P, rng.random() * P, 2.5 + rng.gamma(1.6, 4.0)
    k = int(rng.choice(len(pal), p=wt / wt.sum()))
    m = int(rng.integers(5, 9)); a0 = rng.random() * 6.28
    pts = [(cx + np.cos(a0 + j * 6.283 / m) * s * (0.6 + 0.5 * rng.random()), cy + np.sin(a0 + j * 6.283 / m) * s * (0.6 + 0.5 * rng.random())) for j in range(m)]
    sh = 0.85 + 0.3 * rng.random()
    for ox in (-P, 0, P):
        for oy in (-P, 0, P):
            dr.polygon([(p[0] + ox, p[1] + oy) for p in pts], fill=tuple(int(min(255, v * sh)) for v in pal[k]))
col = (np.asarray(im).astype(np.float32) / 255) ** 2.2 * (1 + smooth((P, P), 6, 0.08))[..., None]
save("in_terrazzo", col, normals(smooth((P, P), 64, 0.6), 1.0), 0.2 + smooth((P, P), 8, 0.12))

# sealed concrete: the scan (2 m), smoother
c, n, rr = scan("concrete_floor_02", res="4k")
lum = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
c = c * 0.4 + lum[..., None] * np.array([0.62, 0.6, 0.56]) / 0.6 * 0.6
save("in_concrete", c, n, np.clip(rr * 0.6, 0.15, 1))

# --- walls --------------------------------------------------------------------------------------------------------------------------------------------------------------
# subway tiles 15 by 7.5 cm, 2 mm joints, rows staggered: a picture of 0.6 m, white (tinted by the vertex colour)
Q = 1024
y, x = np.mgrid[0:Q, 0:Q].astype(np.float32)
th, tw = Q / 8, Q / 4
row = (y // th).astype(int)
xs = x + np.where(row % 2 == 1, tw / 2, 0)
fx, fy = xs % tw, y % th
e = np.minimum(np.minimum(fx, tw - fx), np.minimum(fy, th - fy)) - 1.7
h = np.clip(e / 2.5, 0, 1)
h = np.sqrt(h * (2 - h)) + smooth((Q, Q), 40, 0.15) * (e > 2)
idx = (xs // tw).astype(int) % 4 + 4 * row
var = rng.normal(0, 0.02, 32)[idx]
col = np.where((e < 0)[..., None], np.array([0.42, 0.41, 0.38]), np.array([0.86, 0.86, 0.84]) * (1 + var)[..., None])
save("in_subway", col, normals(h * 3, 1.0), np.where(e < 0, 0.9, 0.1))

# plaster painted: the scan (3.2 m) made grey and even, mean 0.92, so that the vertex colour gives the paint
c, n, rr = scan("plastered_wall_04")
lum = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
g = np.clip(0.92 + (lum / lum.mean() - 1) * 0.25, 0, 1)
save("in_plaster", np.dstack([g, g, g]), n, np.clip(rr * 0.9 + 0.05, 0, 1))

# bare brick: the scan (1 m)
c, n, rr = scan("red_brick_03", res="4k")
save("in_brick", c, n, rr)

# beadboard: boards of 9.15 cm with a V at each joint and a score down the middle, standing up: from the oak veneer (1.83 m); one natural, one painted (grey, tinted)
c, n0, r0 = scan("oak_veneer_01")
y, x = np.mgrid[0:P, 0:P].astype(np.float32)
bw = P / 20
# every board a piece of its own: the scan shifted up or down, a little lighter or darker
for b in range(20):
    a0, a1, sh, k = int(b * bw), int((b + 1) * bw), int(rng.integers(0, P)), 0.86 + 0.26 * rng.random()
    c[:, a0:a1] = np.roll(c[:, a0:a1], sh, 0) * k
    n0[:, a0:a1] = np.roll(n0[:, a0:a1], sh, 0)
    r0[:, a0:a1] = np.roll(r0[:, a0:a1], sh, 0)
fx = x % bw
v = np.clip(np.minimum(fx, bw - fx) / 6, 0, 1)
hgt = np.sqrt(v * (2 - v)) - np.exp(-((fx - bw / 2) / 1.5) ** 2) * 0.4
gr = normals(hgt * 3, 1.0)
n = n0 * 0.6 + gr * 0.8
n /= np.linalg.norm(n, axis=2, keepdims=True)
save("in_bead", c * (1 - 0.3 * (v < 0.4))[..., None], n, np.clip(r0 * 0.8, 0, 1))
gp = np.clip(0.9 * (1 - 0.25 * (v < 0.4)) * (1 + smooth((P, P), 8, 0.03)), 0, 1)
save("in_beadp", np.dstack([gp, gp, gp]), gr, np.full((P, P), 0.42))

# --- ceilings and tops --------------------------------------------------------------------------------------------------------------------------------------------------
# pressed tin, squares of 61 cm (24 inches): a bead round the edge, a sunk square, a rosette in the middle and quarter fans in the corners; painted (grey, tinted)
Q = 1024
y, x = (np.mgrid[0:Q, 0:Q].astype(np.float32) + 0.5) / Q - 0.5
ax, ay = np.abs(x), np.abs(y)
sq = np.maximum(ax, ay)
rad = np.hypot(x, y)
ang = np.arctan2(y, x)
hgt = np.zeros((Q, Q), np.float32)
hgt += np.exp(-((sq - 0.47) / 0.012) ** 2) * 1.0                          # bead round the edge
hgt += np.clip((0.40 - sq) / 0.01, 0, 1) * -0.5 + np.clip((0.36 - sq) / 0.01, 0, 1) * 0.5   # a sunk ring of the square
hgt += np.exp(-((sq - 0.30) / 0.01) ** 2) * 0.6                           # a fillet inside it
petal = 0.5 + 0.5 * np.cos(ang * 8)
hgt += np.clip((0.12 + 0.07 * petal - rad) / 0.015, 0, 1) * 0.8           # the rosette
hgt += np.exp(-((rad - 0.21) / 0.01) ** 2) * 0.7                           # a ring round it
hgt += np.exp(-(rad / 0.03) ** 2) * 0.6                                    # its boss
cr = np.hypot(ax - 0.5, ay - 0.5)
hgt += np.clip((0.14 + 0.03 * (0.5 + 0.5 * np.cos(np.arctan2(ay - 0.5, ax - 0.5) * 10)) - cr) / 0.012, 0, 1) * 0.7   # fans at the corners
hgt = blur(hgt, 1.2)
g = 0.9 - 0.12 * np.clip(-hgt, 0, 1) + smooth((Q, Q), 8, 0.03)
save("in_tin", np.dstack([g, g, g]), normals(hgt * 6, 1.0), 0.38 + smooth((Q, Q), 8, 0.08))

# white marble with grey veins, for counter tops: a picture of 1 m
y, x = np.mgrid[0:P, 0:P].astype(np.float32) / P
warp = smooth((P, P), 3, 2.0) + smooth((P, P), 9, 0.7) + smooth((P, P), 27, 0.25)
s = np.sin((x * 3 + y * 2) * 2 * np.pi + warp * 6)
vein = np.exp(-(s / 0.06) ** 2) * (0.5 + smooth((P, P), 5, 1.0))
vein += 0.35 * np.exp(-(np.sin((x * 7 - y * 5) * 2 * np.pi + warp * 9) / 0.04) ** 2)
g = np.clip(0.78 - 0.42 * np.clip(vein, 0, 1) + smooth((P, P), 12, 0.04), 0.05, 1)
save("in_marble", np.dstack([g, g * 0.995, g * 0.985]), flat_n((P, P)), 0.12 + smooth((P, P), 16, 0.05))
