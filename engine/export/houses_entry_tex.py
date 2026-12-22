"""Pictures for front doors (engine/export/houses.ts, entrances), as engine/CONTRACT.md wants them:

  ent_hex_c.webp, ent_hex_d.png    unglazed white hexagon mosaic, 25 mm across the flats, grey grout gone dark with dirt; now and then a tile of another white, a cracked
                                   one, or a hole filled with cement. 22 columns by 19 rows: 0.4839 x 0.4826 m. Tiles.
  ent_sq_c.webp, ent_sq_d.png      square mosaic of 19 mm tiles on a 21.1 mm pitch, off-white with a sprinkle of tan and grey. 23 x 23: 0.4853 m. Tiles.
  ent_band_c.webp, ent_band_d.png  borders, four bands one above the other, each 0.12 m across (outer edge at the top of its quarter) and 0.48 m along, tiling along:
                                   0 a Greek key in black on white mosaic, 1 a black band with a white line, 2 a rug of red and green diamonds on cream,
                                   3 charcoal terrazzo.
  ent_mats_c.webp, ent_mats_d.png  door mats, 2 across and 4 down, each cell one whole mat (front edge at the bottom of the cell): 0 coir, 1 coir with a black printed
                                   border, 2 coir with black stripes at the ends, 3 black rubber rings, 4 grey ribbed carpet with a rubber edge, 5 faded red carpet,
                                   6 coir in panels of two shades, 7 navy carpet worn grey.

  uv run --no-project --with numpy --with pillow python -I engine/export/houses_entry_tex.py

Writes ~/scratch-ref/sf-drive/engine/cache/houses_tex. Colours are linear before saving; the detail picture holds the normal in red and green and roughness in blue.
"""
import math
import os

import numpy as np
from PIL import Image

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/")
rng = np.random.default_rng(23)


def smooth(shape, cells, amp=1.0, aspect=(1, 1)):
    """Value noise that tiles over a picture of shape (h, w): random cells scaled up smoothly; aspect stretches the cells along x, y."""
    H, W = shape
    cx, cy = max(1, cells // aspect[0]), max(1, int(cells * H / W) // aspect[1])
    g = rng.random((cy, cx)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    im = Image.fromarray(g, "F").resize(((cx + 4) * W // cx, (cy + 4) * H // cy), Image.BICUBIC)
    a = np.asarray(im)
    oy, ox = 2 * H // cy, 2 * W // cx
    return (a[oy:oy + H, ox:ox + W] - 0.5) * amp


def normals(height, strength):
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = np.dstack([-dx, -dy, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


def save(name, col_lin, n, rough):
    c = (np.clip(col_lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(c, "RGB").save(f"{OUT}{name}_c.webp", quality=92)
    d = np.dstack([(n[..., 0] * 0.5 + 0.5) * 255 + 0.5, (n[..., 1] * 0.5 + 0.5) * 255 + 0.5, np.clip(rough, 0, 1) * 255 + 0.5, np.zeros(rough.shape)]).astype(np.uint8)
    Image.fromarray(d, "RGBA").save(f"{OUT}{name}_d.png", compress_level=3)
    print(name, c.shape[1], "x", c.shape[0], "mean", np.round(col_lin.reshape(-1, 3).mean(0), 3))


def pillow(edge, r):
    """Height of a tile from the distance to its edge (mm): rounded over r mm, flat beyond."""
    e = np.clip(edge / r, 0, 1)
    return np.sqrt(np.clip(e * (2 - e), 0, 1))


def tile_colours(ids, count, base, spread, odd):
    """A colour per tile: base varied a little; odd: list of (share, colour) for tiles of other kinds."""
    k = rng.random(count)
    var = 1 + (rng.random(count) - 0.5) * spread
    col = np.tile(np.array(base, np.float32), (count, 1)) * var[:, None]
    at = 0.0
    for share, c in odd:
        sel = (k >= at) & (k < at + share)
        col[sel] = np.array(c, np.float32) * (1 + (rng.random(sel.sum()) - 0.5) * spread)[:, None]
        at += share
    return col[ids]


def grout_dirt(shape, base):
    return np.asarray(base, np.float32) * (0.75 + smooth(shape, 6, 0.5) + smooth(shape, 30, 0.3))[..., None]


# ------------------------------------------------------------------------------------------------ white hexagon mosaic

F_ = 25.4
R_ = F_ / math.sqrt(3)
NC, NR = 22, 19
WMM, HMM = NC * 1.5 * R_, NR * F_
S = 2048
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
X, Y = xx / S * WMM, yy / S * HMM
best = np.full((S, S), 1e9, np.float32)
cid = np.zeros((S, S), np.int32)
edge = np.zeros((S, S), np.float32)
ox_ = np.zeros((S, S), np.float32)
oy_ = np.zeros((S, S), np.float32)
c0 = np.round(X / (1.5 * R_)).astype(np.int32)
for dc in (-1, 0, 1):
    c = c0 + dc
    off = np.where(c % 2 == 1, F_ / 2, 0.0)
    r0 = np.round((Y - off) / F_).astype(np.int32)
    for dr in (-1, 0, 1):
        r = r0 + dr
        cx, cy = c * 1.5 * R_, r * F_ + off
        dx, dy = X - cx, Y - cy
        d2 = dx * dx + dy * dy
        sel = d2 < best
        best = np.where(sel, d2, best)
        cid = np.where(sel, (c % NC) * NR + (r % NR), cid)
        # distance to the nearest flat of a flat-topped hexagon
        e = F_ / 2 - np.maximum(np.abs(dy), np.abs(dx) * math.sqrt(3) / 2 + np.abs(dy) / 2)
        edge = np.where(sel, e, edge)
        ox_ = np.where(sel, dx, ox_)
        oy_ = np.where(sel, dy, oy_)
g = 0.9  # half the grout, mm
tile = edge - g
inside = tile > 0
cnt = NC * NR
kind = rng.random(cnt)
col = tile_colours(cid, cnt, (0.70, 0.69, 0.66), 0.08, [(0.02, (0.6, 0.6, 0.58)), (0.012, (0.74, 0.68, 0.56))])
crack = kind[cid] > 0.985
fill = (kind[cid] > 0.975) & ~crack
# a crack: a crooked line across the tile
ang = (rng.random(cnt) * math.pi)[cid]
along = ox_ * np.cos(ang) + oy_ * np.sin(ang)
across = -ox_ * np.sin(ang) + oy_ * np.cos(ang) + 1.2 * np.sin(along * 0.45 + ang * 5) + 0.4 * np.sin(along * 1.7)
crk = crack & (np.abs(across) < 0.22)
h = np.where(inside, pillow(tile, 1.4), -0.6)
h = np.where(fill & inside, -0.25 + smooth((S, S), 300, 0.2), h)
grout = grout_dirt((S, S), np.array([0.26, 0.25, 0.23], np.float32))
colour = np.where(inside[..., None], col * (1 + smooth((S, S), 200, 0.04))[..., None], grout)
colour = np.where((fill & inside)[..., None], np.array([0.34, 0.33, 0.31]) * (1 + smooth((S, S), 300, 0.2))[..., None], colour)
colour = np.where(crk[..., None], colour * 0.35, colour)
rough = np.where(inside, 0.58 + smooth((S, S), 40, 0.1), 0.95)
save("ent_hex", colour, normals(h * 2.2, 1.0), rough)

# ------------------------------------------------------------------------------------------------ square mosaic

P_ = 21.1
NS = 23
MM = NS * P_
X, Y = xx / S * MM, yy / S * MM
i, j = np.floor(X / P_).astype(np.int32) % NS, np.floor(Y / P_).astype(np.int32) % NS
ex = np.minimum(X % P_, P_ - X % P_)
ey = np.minimum(Y % P_, P_ - Y % P_)
tile = np.minimum(ex, ey) - 1.05
inside = tile > 0
cid = i * NS + j
col = tile_colours(cid, NS * NS, (0.70, 0.68, 0.63), 0.07, [(0.06, (0.52, 0.46, 0.36)), (0.04, (0.42, 0.42, 0.41)), (0.02, (0.62, 0.60, 0.55))])
h = np.where(inside, pillow(tile, 1.3), -0.6)
grout = grout_dirt((S, S), np.array([0.28, 0.27, 0.25], np.float32))
colour = np.where(inside[..., None], col * (1 + smooth((S, S), 200, 0.04))[..., None], grout)
rough = np.where(inside, 0.6 + smooth((S, S), 40, 0.1), 0.95)
save("ent_sq", colour, normals(h * 2.2, 1.0), rough)

# ------------------------------------------------------------------------------------------------ border bands

BW, BH = 2048, 2048
band_mm = 120.0
px_mm = 512 / band_mm
colour = np.zeros((BH, BW, 3), np.float32)
hgt = np.zeros((BH, BW), np.float32)
rough = np.zeros((BH, BW), np.float32)
WHITE, BLACK, CREAM = np.array([0.70, 0.69, 0.66]), np.array([0.035, 0.035, 0.037]), np.array([0.66, 0.6, 0.48])
RED, GREEN = np.array([0.36, 0.06, 0.04]), np.array([0.05, 0.16, 0.09])


def mosaic_band(top, rows, colour_of):
    """Square tiles in `rows` rows across the band from pixel row top; colour_of(col, row) gives each tile's colour."""
    pitch = band_mm / rows
    yy2, xx2 = np.mgrid[0:512, 0:BW].astype(np.float32)
    Xm, Ym = xx2 / px_mm, yy2 / px_mm
    ci, ri = np.floor(Xm / pitch).astype(np.int32), np.floor(Ym / pitch).astype(np.int32)
    ex = np.minimum(Xm % pitch, pitch - Xm % pitch)
    ey = np.minimum(Ym % pitch, pitch - Ym % pitch)
    t = np.minimum(ex, ey) - 1.0
    ins = t > 0
    ncol = int(round(BW / px_mm / pitch))
    tab = np.array([[colour_of(c, r) for c in range(ncol)] for r in range(rows)], np.float32)
    col = tab[np.clip(ri, 0, rows - 1), ci % ncol] * (1 + (rng.random((rows, ncol)) - 0.5) * 0.08)[np.clip(ri, 0, rows - 1), ci % ncol][..., None]
    gr = grout_dirt((512, BW), np.array([0.25, 0.24, 0.22], np.float32))
    colour[top:top + 512] = np.where(ins[..., None], col, gr)
    hgt[top:top + 512] = np.where(ins, pillow(t, 1.3), -0.6)
    rough[top:top + 512] = np.where(ins, 0.6 + smooth((512, BW), 40, 0.1), 0.95)


# 0: Greek key, 7 rows (17 mm tiles), period of 7 columns (28 in the picture): a line along each edge, hooks that interlock between
KEY = ["1111100", "0000100", "1110100", "1000100", "1011111"]


def key_of(c, r):
    if r == 0 or r == 6:
        return BLACK
    return BLACK if KEY[r - 1][c % 7] == "1" else WHITE


mosaic_band(0, 7, key_of)
# 1: black band with a white line, 6 rows
mosaic_band(512, 6, lambda c, r: WHITE if r in (1, 5) else BLACK)


# 2: rug of diamonds, 6 rows, period 6
def rug_of(c, r):
    if r in (0, 5):
        return GREEN
    d = abs((c % 6) - 2.5) + abs(r - 2.5)
    return RED if d < 1.6 else GREEN if d < 2.6 else CREAM


mosaic_band(1024, 6, rug_of)
# 3: charcoal terrazzo: chips of marble in a dark matrix, ground flat
yy3, xx3 = np.mgrid[0:512, 0:BW].astype(np.float32)
base = np.ones((512, BW, 3), np.float32) * np.array([0.05, 0.05, 0.052]) * (1 + smooth((512, BW), 20, 0.3))[..., None]
im = np.zeros((512, BW), np.float32)
chips = np.zeros((512, BW, 3), np.float32)
for _ in range(5200):
    cx, cy, r = rng.random() * BW, rng.random() * 512, 1.5 + rng.random() ** 2 * 7
    shade = [np.array([0.62, 0.6, 0.56]), np.array([0.3, 0.29, 0.28]), np.array([0.15, 0.14, 0.13]), np.array([0.45, 0.36, 0.3])][int(rng.random() * 4)]
    x0, x1, y0, y1 = int(cx - r - 1), int(cx + r + 2), int(cy - r - 1), int(cy + r + 2)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    a = rng.random() * math.pi
    d = (((xs - cx) * math.cos(a) + (ys - cy) * math.sin(a)) / r) ** 2 + (((ys - cy) * math.cos(a) - (xs - cx) * math.sin(a)) / (r * 0.7)) ** 2
    m = d < 1
    ys, xs = ys[m] % 512, xs[m] % BW
    im[ys, xs] = 1
    chips[ys, xs] = shade
colour[1536:2048] = np.where(im[..., None] > 0, chips, base)
hgt[1536:2048] = smooth((512, BW), 300, 0.05)
rough[1536:2048] = 0.35 + smooth((512, BW), 30, 0.08)
save("ent_band", colour, normals(hgt * 2.2, 1.0), rough)

# ------------------------------------------------------------------------------------------------ door mats

MW, MH = 2048, 2048
CW, CH = 1024, 512
colour = np.zeros((MH, MW, 3), np.float32)
hgt = np.zeros((MH, MW), np.float32)
rough = np.zeros((MH, MW), np.float32)
cy_, cx_ = np.mgrid[0:CH, 0:CW].astype(np.float32)
U, V = cx_ / CW, 1 - cy_ / CH  # V = 0 at the front edge (bottom of the cell)
# distance to the edge of the mat in mm, the mat being about 800 x 440 mm
EDGE = np.minimum(np.minimum(cx_, CW - cx_) * 0.8, np.minimum(cy_, CH - cy_) * 0.86)
# where feet go: the middle, a little toward the door (the back)
walk = np.exp(-(((U - 0.5) / 0.28) ** 2) - (((V - 0.58) / 0.36) ** 2))


def coir(shade=1.0):
    """Coir: stiff brown bristles in tufts on a 4 mm grid; returns colour, height, roughness."""
    tuft = np.sin(cx_ * 2 * math.pi / 5.2) * np.sin(cy_ * 2 * math.pi / 4.8)
    fib = smooth((CH, CW), 512, 0.5) + smooth((CH, CW), 256, 0.35, (1, 3)) + smooth((CH, CW), 256, 0.35, (3, 1))
    h = 0.6 * tuft + fib * 1.4 + smooth((CH, CW), 24, 0.3)
    tone = 1 + fib * 0.45 + smooth((CH, CW), 16, 0.12)
    c = np.dstack([0.36 * tone, 0.2 * tone, 0.075 * tone]) * shade
    # worn: dirt pressed in where feet go, bristles bent flat
    c *= (1 - 0.32 * walk)[..., None]
    h *= 1 - 0.45 * walk
    return c, h, np.full((CH, CW), 0.97)


def edged(c, h, r, binding, width=10.0, hb=0.3):
    """A bound edge `width` mm round the mat."""
    e = EDGE < width
    c = np.where(e[..., None], np.array(binding) * (1 + smooth((CH, CW), 80, 0.1))[..., None], c)
    h = np.where(e, hb + smooth((CH, CW), 200, 0.1), h)
    return c, h, r


def carpet(base, worn):
    """Cut pile carpet: fine noise, ribs along the mat, faded grey where feet go."""
    rib = 0.5 * np.sin(cy_ * 2 * math.pi / 7.0)
    fib = smooth((CH, CW), 512, 0.5)
    c = np.ones((CH, CW, 3)) * np.array(base) * (1 + fib * 0.25 + smooth((CH, CW), 12, 0.1))[..., None]
    c = c * (1 - 0.35 * walk)[..., None] + np.array(worn) * (0.35 * walk)[..., None]
    return c, rib + fib * 0.6, np.full((CH, CW), 0.92)


def cell(k, c, h, r):
    y0, x0 = (k // 2) * CH, (k % 2) * CW
    colour[y0:y0 + CH, x0:x0 + CW] = c
    hgt[y0:y0 + CH, x0:x0 + CW] = h
    rough[y0:y0 + CH, x0:x0 + CW] = r


DARK_BIND = (0.05, 0.035, 0.025)
cell(0, *edged(*coir(), DARK_BIND))
c, h, r = coir(0.95)
band = (EDGE > 28) & (EDGE < 56)
corner = (EDGE > 70) & ((np.abs(U - 0.5) > 0.38) & (np.abs(V - 0.5) > 0.27))
ink = band | corner
c = np.where(ink[..., None], c * 0.12, c)
cell(1, *edged(c, h, r, DARK_BIND))
c, h, r = coir(1.05)
stripe = ((np.abs(U - 0.08) < 0.012) | (np.abs(U - 0.13) < 0.02) | (np.abs(U - 0.92) < 0.012) | (np.abs(U - 0.87) < 0.02)) & (EDGE > 14)
c = np.where(stripe[..., None], c * 0.1, c)
cell(2, *edged(c, h, r, DARK_BIND))
# rubber rings: a honeycomb of rings, the floor dark through the holes
pitch = 30.0
Xm, Ym = cx_ * 0.8, cy_ * 0.86
rowi = np.floor(Ym / (pitch * 0.866))
xo = np.where(rowi % 2 == 1, pitch / 2, 0)
dxr = (Xm - xo) % pitch - pitch / 2
dyr = Ym % (pitch * 0.866) - pitch * 0.433
rr = np.hypot(dxr, dyr)
hole = rr < 8.5
ringh = np.where(hole, -1.0, np.where(rr < 12, 0.6, 0.2))
c = np.ones((CH, CW, 3)) * 0.03 * (1 + smooth((CH, CW), 40, 0.2))[..., None]
c = np.where(hole[..., None], 0.008, c) * (1 + 0.6 * walk)[..., None]
c, ringh, r = edged(c, ringh, np.where(hole, 0.9, 0.55), (0.03, 0.03, 0.03), 14, 0.4)
cell(3, c, ringh, r)
cell(4, *edged(*carpet((0.16, 0.16, 0.17), (0.3, 0.29, 0.27)), (0.02, 0.02, 0.02), 22, 0.0))
cell(5, *edged(*carpet((0.22, 0.05, 0.04), (0.28, 0.2, 0.17)), (0.02, 0.02, 0.02), 22, 0.0))
c, h, r = coir()
panel = ((np.floor(U * 4) + np.floor(V * 2)) % 2) == 1
c = np.where(panel[..., None], c * 0.55, c)
cell(6, *edged(c, h, r, DARK_BIND))
cell(7, *edged(*carpet((0.03, 0.045, 0.1), (0.2, 0.2, 0.21)), (0.02, 0.02, 0.02), 22, 0.0))
save("ent_mats", colour, normals(hgt * 1.6, 1.0), rough)
