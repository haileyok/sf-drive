"""Part `grass@i_j` (fine finish only): blades on the lawns and the wild grass of the hills, so that from eye height a lawn is no longer a flat green sheet.

Where: the triangles of GROUND's fine ground part of the tile with the material `grass` (or `wild`), drawn into cells of 25 cm with their heights; where
round7's ground calls the place meadow or weeds (engine/export/fine/tiles.py), it is a hill's grass, else a lawn. What: patches from a fixed library
(made here, the same in every tile, by name and content), chosen and turned by a hash of their place, tilted to the plane of the ground under them
and let down so that no blade's foot stands on air:

  lawn     squares of 4 m, 2 m, 1 m, 50 cm and 25 cm of mown blades in clumps, the biggest that lies flat enough (FLAT) and is all lawn
  edge     the lawn's band of 50 cm along its edge in 50 and 25 cm squares, a third of them taller tufts the mower missed; tufts round the trunks too
  clover, dandelions, bare spots    1 m squares where low noise over the world says so; bare more often under the trees' crowns
  ivy      the yards' and banks' ivy: lobed leaves on their stalks a hand high over the bed that the ground's program paints (wgsl/undergrowth.wgsl)
  wild     the hills' grass: bunches of tall blades, green and straw, with seed heads, in squares of 4 m down to 25 cm

Every blade is one triangle (a bent one three), its own corners; the materials' names hold "grass", "leaf" or "floret" and the flag `thin`. The part's
materials (labels "grass/...") are gone from level 1 on (engine/tools/lumps.ts, `close`): blades are drawn only in the cells near the eye, and further
off the ground's picture is the lawn; so their colours lie round the mean of that picture. The normals lean to the sky, so that a lawn takes light as one.

  SF_TILES="i,j ..." venv/bin/python -I engine/export/grass.py          -> work/items/grass/stage@i_j, then parts/grass@i_j (SF_PARTS stays in force)
  venv/bin/python -I engine/export/grass.py --library                   -> the library alone: its meshes and triangles
"""
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HOME = Path.home()
SF = HOME / "scratch-ref/sf-drive"
ORIGIN = np.array([830.0, 0.0, 2135.0])
TILE = 256.0
CELL = .25                      # metres of a cell of the masks (as GROUND's ground.bin)
N = 1024
VERSION = "g1"                  # of the library: in every mesh's name
TILE_TRIS = 400_000             # unique triangles a tile (all from the library)
SINK = .006                     # metres the patches sit below the ground, so that no blade stands on air where the ground bends
FLAT = .03                      # metres a square of lawn of 2 m or more may sink into the ground at most where the ground bends (else smaller ones)
FLAT_IVY = .06                  # one of ivy
FLAT_WILD = .15                 # and one of the hills' tall grass
EDGE_TALL = 35                  # in a hundred of the edge band's tufts: the taller grass the mower missed
LAWN_FILL = [(16, "lawn 4m"), (8, "lawn 2m"), (4, "lawn 1m"), (2, "lawn 50cm")]     # (cells a side, name), biggest first
WILD_FILL = [(16, "wild 4m"), (8, "wild 2m"), (4, "wild 1m"), (2, "wild 50cm")]
IVY_FILL = [(16, "ivy 4m"), (8, "ivy 2m"), (4, "ivy 1m"), (2, "ivy 50cm")]
LAWN, WILD, IVY = {"grass"}, {"wild"}, {"ivy"}
WORLD_SEED = 7


def srgb_bytes(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float64)


# ------------------------------------------------------------------ the library
class Mesh:
    def __init__(self):
        self.P, self.N, self.C, self.M = [], [], [], []

    def tri(self, a, b, c, na, nb, nc, ca, cb, cc, m):
        self.P += [a, b, c]
        self.N += [na, nb, nc]
        self.C += [ca, cb, cc]
        self.M.append(m)

    def arrays(self):
        P = np.array(self.P, np.float32).reshape(-1, 3)
        Nn = np.array(self.N, np.float32).reshape(-1, 3)
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        C = np.clip(np.rint(np.array(self.C, np.float64).reshape(-1, 3)), 0, 255).astype(np.uint8)
        C = np.column_stack([C, np.full(len(C), 255, np.uint8)])
        return P, Nn, C, np.arange(len(P), dtype=np.uint32).reshape(-1, 3), np.array(self.M, np.uint16)


# colours of the blades (sRGB), round the mean of GROUND's lawn picture (Grass004, sRGB 100 112 53), so that where the blades end the lawn keeps its tone
GREENS = ["#667a30", "#5c7229", "#71823a", "#5a6e2c", "#7a8a40", "#687e34", "#60762e"]
DRY = ["#a89a5e", "#8f8048", "#b4a46a"]
WILD_GREEN = ["#6e8236", "#7a8a40", "#62762f", "#86924a"]
STRAW = ["#b8a46a", "#c4b078", "#a8925a", "#cdb98a", "#9c8650"]
IVY_OLD, IVY_YOUNG = ["#3e4b2b", "#36432a", "#44522d", "#2f3c25", "#4a572e"], ["#66743a", "#5a6a35", "#717d40"]
MATS = ["grass blades", "grass blades wild", "clover leaf", "dandelion leaf", "dandelion floret", "clover floret", "ivy leaf"]
M_LAWN, M_WILD, M_CLOVER, M_DLEAF, M_DFLOWER, M_CFLOWER, M_IVY = range(7)
BASE_DARK = .6                  # a blade's foot against its tip (the traced light darkens the sward's floor besides)


def blade(m, g, base, d, s, hh, ww, ln, c, mat, segs=1):
    """one blade from `base`, leaning along d by ln of its height, s across: one triangle, or segs of them bent"""
    up = np.array([0, 1.0, 0])
    fn = np.cross(s, up * hh + d * hh * ln)
    fn = fn / max(np.linalg.norm(fn), 1e-9)
    if fn[1] < 0:
        fn = -fn
    nn = up * .7 + fn * .3
    lo, hi = c * BASE_DARK, c * 1.06
    if segs <= 1:
        tip = base + up * hh + d * hh * ln
        m.tri(base - s * ww / 2, base + s * ww / 2, tip, nn, nn, nn, lo, lo, hi, mat)
        return
    k = segs
    P = [base + up * hh * (i / k) + d * hh * ln * (i / k) ** 2 for i in range(k + 1)]
    W = [ww * (1 - i / k) ** .7 for i in range(k + 1)]
    Cc = [lo + (hi - lo) * (i / k) for i in range(k + 1)]
    for i in range(k):
        a0, a1 = P[i] - s * W[i] / 2, P[i] + s * W[i] / 2
        b0, b1 = P[i + 1] - s * W[i + 1] / 2, P[i + 1] + s * W[i + 1] / 2
        if i == k - 1:
            m.tri(a0, a1, P[i + 1], nn, nn, nn, Cc[i], Cc[i], Cc[i + 1], mat)
        else:
            m.tri(a0, a1, b1, nn, nn, nn, Cc[i], Cc[i], Cc[i + 1], mat)
            m.tri(a0, b1, b0, nn, nn, nn, Cc[i], Cc[i + 1], Cc[i + 1], mat)


def frame(a, g):
    d = np.array([math.cos(a), 0, math.sin(a)])                     # the way it leans
    s = np.array([-d[2], 0, d[0]])                                  # across it, a little turned
    t = g.uniform(-.6, .6)
    return d, s * math.cos(t) + d * math.sin(t)


def blades(m, g, pts, h, w, cols, mat, dry=0.0, drycols=DRY, bend=0, lean=(.1, .45)):
    """single blades standing at pts [(x, z)], heights h, widths w (bend: so many more segments)"""
    for (x, z), hh, ww in zip(pts, h, w):
        d, s = frame(g.uniform(0, 2 * math.pi), g)
        c = srgb_bytes(drycols[g.integers(len(drycols))] if g.random() < dry else cols[g.integers(len(cols))]) * g.uniform(.9, 1.08)
        blade(m, g, np.array([x, 0, z]), d, s, hh, ww, g.uniform(*lean), c, mat, bend + 1)


def clumps(m, g, pts, per, h, w, cols, mat, dry=0.0, drycols=DRY, tall=1.0, lean=(.12, .5), spread=.006):
    """clumps at pts: per = (least, most) blades from one foot, fanned out round it; blades taller than `tall` bend (two segments)"""
    for x, z in pts:
        k = int(g.integers(per[0], per[1] + 1))
        a0 = g.uniform(0, 2 * math.pi)
        hc = g.uniform(*h)
        c0 = srgb_bytes(drycols[g.integers(len(drycols))] if g.random() < dry else cols[g.integers(len(cols))])
        for q in range(k):
            d, s = frame(a0 + q * 2 * math.pi / k + g.normal(0, .35), g)
            hh = hc * g.uniform(.7, 1.25)
            c = c0 * g.uniform(.9, 1.08)
            base = np.array([x + g.normal(0, spread), 0, z + g.normal(0, spread)])
            blade(m, g, base, d, s, hh, g.uniform(*w), g.uniform(*lean), c, mat, 2 if hh > tall else 1)


def scatter(g, n, size, keep=None):
    """n points over a square of side `size` (jittered grid, so that blades don't clump by chance); keep(x, z) -> chance a point stays"""
    k = max(1, int(round(math.sqrt(n))))
    i, j = np.meshgrid(np.arange(k), np.arange(k))
    P = (np.column_stack([i.ravel(), j.ravel()]) + g.random((k * k, 2))) / k * size - size / 2
    if keep is not None:
        P = P[g.random(len(P)) < keep(P[:, 0], P[:, 1])]
    return P


def leaflet(m, g, c, r, a, col, mat, tilt=.25):
    """a flat round leaflet (clover): two triangles from its stalk out"""
    d = np.array([math.cos(a), 0, math.sin(a)])
    s = np.array([-d[2], 0, d[0]])
    up = np.array([0, 1.0, 0])
    tip = c + d * r + up * r * tilt
    l1, l2 = c + d * r * .55 + s * r * .5 + up * r * tilt * .6, c + d * r * .55 - s * r * .5 + up * r * tilt * .6
    n = up
    lo = col * .8
    m.tri(c, l1, tip, n, n, n, lo, col, col, mat)
    m.tri(c, tip, l2, n, n, n, lo, col, col, mat)


def ivy_leaf(m, g, c, r, a, tilt, col):
    """a leaf of ivy, its middle at c, r to its tip, pointing along a and leaning down that way by tilt: five lobes, folded a little along its rib"""
    d = np.array([math.cos(a) * math.cos(tilt), -math.sin(tilt), math.sin(a) * math.cos(tilt)])
    s = np.array([-math.sin(a), 0, math.cos(a)])
    n = np.cross(s, d)
    n = n if n[1] > 0 else -n
    fold, roll = g.uniform(.08, .28), g.normal(0, .28)
    s = s * math.cos(roll) + n * math.sin(roll)
    n = np.cross(s, d)
    n = n if n[1] > 0 else -n
    at = lambda x, y: c + d * (r * x) + s * (r * y) + n * (r * fold * abs(y))  # noqa: E731
    up = np.array([0, 1.0, 0])
    k1, k2, k3 = g.uniform(.9, 1.1, 3)
    for q in (-1, 1):
        nn = n * .75 + up * .25 - s * q * fold * .5
        rim = [(-.34, 0, .94), (-.44, .5 * k1, .92), (-.06, .82 * k2, .96), (.2, .4 * k3, 1.0), (.56, .27, .98), (1, 0, .95)]     # stem, back lobe, side lobe, bay, shoulder, tip
        pts = [(at(x, q * y), col * f) for x, y, f in rim]
        for (a_, ca), (b_, cb) in zip(pts, pts[1:]):
            m.tri(c, a_, b_, nn, nn, nn, col * 1.16, ca, cb, M_IVY)


def lawn_patch(seed, size, density=2200, kind="lawn"):
    g = np.random.default_rng(seed)
    m = Mesh()
    if kind == "lawn":                                          # mown: clumps of 2 to 5 short blades, ~1500 blades a square metre
        P = scatter(g, int(density * size * size), size)
        clumps(m, g, P, (2, 5), (.04, .07), (.0045, .0065), GREENS, M_LAWN, dry=.05)
    elif kind in ("edge", "tuft"):                              # where the mower doesn't reach: taller, some bent, a seed stalk now and then
        P = scatter(g, int(density * size * size), size)
        clumps(m, g, P, (3, 6), (.06, .13), (.004, .006), GREENS, M_LAWN, dry=.08, tall=.1, lean=(.15, .6))
        for (x, z) in P[g.random(len(P)) < .05]:
            blades(m, g, [(x, z)], [g.uniform(.16, .26)], [.0025], ["#7a8a48", "#9a9258"], M_LAWN, bend=1, lean=(.05, .2))
    elif kind == "clover":
        r0 = size * .42
        keep_b = lambda x, z: .55 + .45 * np.clip(np.hypot(x, z) / r0, 0, 1) ** 2  # noqa: E731
        P = scatter(g, int(density * size * size), size, keep_b)
        blades(m, g, P, g.uniform(.03, .065, len(P)), g.uniform(.0045, .0065, len(P)), GREENS, M_LAWN, dry=.04)
        Q = scatter(g, int(420 * size * size), size, lambda x, z: np.clip(1 - np.hypot(x, z) / r0, 0, 1) ** .7)
        for x, z in Q:
            c = np.array([x, g.uniform(.025, .05), z])
            col = srgb_bytes(["#3f6f2c", "#4a7a32", "#557f38"][g.integers(3)]) * g.uniform(.9, 1.1)
            a0 = g.uniform(0, 2 * math.pi)
            for q in range(3):
                leaflet(m, g, c, g.uniform(.008, .012), a0 + q * 2.094, col, M_CLOVER)
            blades(m, g, [(x, z)], [c[1]], [.0016], ["#5a7a38"], M_CLOVER, lean=(.0, .1))
        for x, z in Q[g.random(len(Q)) < .05]:                       # white heads
            c = np.array([x, g.uniform(.06, .09), z])
            blades(m, g, [(x, z)], [c[1]], [.002], ["#6a8a40"], M_CLOVER, lean=(.0, .1))
            for q in range(6):
                a = q * 1.047
                d = np.array([math.cos(a), 0, math.sin(a)]) * .008
                up = np.array([0, 1.0, 0])
                col = srgb_bytes("#ece8dc") * g.uniform(.9, 1.0)
                m.tri(c, c + d + up * .004, c + np.array([d[2], 0, -d[0]]) * .9 + up * .008, up, up, up, col * .85, col, col, M_CFLOWER)
    elif kind == "dandelion":
        P = scatter(g, int(density * size * size), size)
        blades(m, g, P, g.uniform(.035, .075, len(P)), g.uniform(.0045, .0065, len(P)), GREENS, M_LAWN, dry=.05)
        up = np.array([0, 1.0, 0])
        for r_ in range(g.integers(2, 4)):
            cx, cz = g.uniform(-size * .3, size * .3, 2)
            for q in range(g.integers(9, 14)):                       # a rosette of toothed leaves lying low
                a = q / 12 * 2 * math.pi + g.normal(0, .2)
                d = np.array([math.cos(a), 0, math.sin(a)])
                s = np.array([-d[2], 0, d[0]])
                L = g.uniform(.07, .13)
                col = srgb_bytes(["#4a7a2e", "#3f6e2a", "#58843a"][g.integers(3)]) * g.uniform(.9, 1.1)
                c = np.array([cx, .006, cz])
                prev_l, prev_r = c, c
                for t_ in range(1, 4):
                    t = t_ / 3
                    w = L * (.12 + .1 * (t_ % 2)) * (1 - t * .6)
                    mid = c + d * L * t + up * (.02 * t)
                    l, r = mid + s * w, mid - s * w
                    m.tri(prev_l, l, mid if t_ == 3 else r, up, up, up, col * .8, col, col, M_DLEAF)
                    if t_ < 3:
                        m.tri(prev_l, r, prev_r, up, up, up, col * .8, col, col * .8, M_DLEAF)
                    prev_l, prev_r = l, r
            for f in range(g.integers(1, 3)):                        # flowers on stalks; now and then a clock of seeds
                fx, fz = cx + g.normal(0, .03), cz + g.normal(0, .03)
                hh = g.uniform(.08, .16)
                blades(m, g, [(fx, fz)], [hh], [.003], ["#6a8a3a"], M_DLEAF, lean=(.0, .15))
                c = np.array([fx, hh, fz])
                seeds = g.random() < .3
                col = srgb_bytes("#f2efe6" if seeds else "#f2c21a")
                r = .02 if seeds else .016
                for q in range(10):
                    a, b = q * .628, (q + 1) * .628
                    p1 = c + np.array([math.cos(a) * r, (.012 if seeds else .002) * math.sin(a * 3) ** 2, math.sin(a) * r])
                    p2 = c + np.array([math.cos(b) * r, 0, math.sin(b) * r])
                    top = c + up * (.012 if seeds else .004)
                    m.tri(top, p1, p2, up, up, up, col, col * .92, col * .92, M_DFLOWER)
    elif kind == "bare":
        r0 = size * .45
        P = scatter(g, int(density * size * size), size, lambda x, z: .1 + .9 * np.clip(np.hypot(x, z) / r0, 0, 1) ** 3)
        blades(m, g, P, g.uniform(.02, .06, len(P)), g.uniform(.004, .006, len(P)), GREENS, M_LAWN, dry=.25)
    elif kind == "ivy":                                         # leaves at all heights up to a hand, in mounds; the lowest lie on the painted bed
        P = scatter(g, int(density * size * size), size)
        ph = g.uniform(0, 2 * math.pi, 4)
        for x, z in P:
            mound = .5 + .25 * math.sin(x * 7.1 + ph[0]) * math.cos(z * 6.3 + ph[1]) + .25 * math.sin((x + z) * 4.7 + ph[2])
            hh = .012 + (.03 + .1 * mound) * g.random() ** .8
            young = g.random() < .12 + .2 * mound * (hh > .06)
            col = srgb_bytes(IVY_YOUNG[g.integers(3)] if young else IVY_OLD[g.integers(5)]) * g.uniform(.88, 1.12) * (.72 + .28 * min(1, hh / .07))
            ivy_leaf(m, g, np.array([x, hh, z]), g.uniform(.022, .034) if young else g.uniform(.028, .048), g.uniform(0, 2 * math.pi), g.uniform(-.1, .75), col)
    elif kind == "wild":                                        # the hills' grass: clumps of tall blades, green and straw, oat-like heads
        P = g.uniform(-size / 2, size / 2, (int(density * size * size), 2))       # bunches strewn, not in rows
        clumps(m, g, P, (4, 8), (.14, .36), (.006, .01), WILD_GREEN, M_WILD, dry=.4, drycols=STRAW, tall=0, lean=(.3, .9), spread=.015)
        for (x, z) in P[g.random(len(P)) < .12]:
            hh = g.uniform(.4, .65)
            blades(m, g, [(x, z)], [hh], [.0025], STRAW, M_WILD, bend=1, lean=(.1, .4))
            c = np.array([x, hh, z])
            for q in range(4):
                a = g.uniform(0, 2 * math.pi)
                d = np.array([math.cos(a), -.6, math.sin(a)]) * .03
                s_ = np.array([-math.sin(a), 0, math.cos(a)]) * .004
                col = srgb_bytes(STRAW[g.integers(len(STRAW))])
                up = np.array([0, 1.0, 0])
                m.tri(c + s_, c - s_, c + d, up, up, up, col, col, col * 1.05, M_WILD)
    return m


LIBRARY = {   # name: (kind, size, density: clumps a square metre, variants)
    "lawn 4m": ("lawn", 4.0, 430, 3), "lawn 2m": ("lawn", 2.0, 430, 4), "lawn 1m": ("lawn", 1.0, 430, 4), "lawn 50cm": ("lawn", .5, 430, 4),
    "lawn 25cm": ("lawn", .25, 430, 4), "edge 50cm": ("edge", .5, 420, 4), "tuft 25cm": ("tuft", .25, 520, 4),
    "clover 1m": ("clover", 1.0, 1000, 3), "dandelion 1m": ("dandelion", 1.0, 1300, 3), "bare 1m": ("bare", 1.0, 700, 3),
    "ivy 4m": ("ivy", 4.0, 190, 2), "ivy 2m": ("ivy", 2.0, 190, 3), "ivy 1m": ("ivy", 1.0, 190, 4), "ivy 50cm": ("ivy", .5, 190, 5), "ivy 25cm": ("ivy", .25, 210, 6),
    "wild 4m": ("wild", 4.0, 75, 3), "wild 2m": ("wild", 2.0, 75, 4), "wild 1m": ("wild", 1.0, 75, 3), "wild 50cm": ("wild", .5, 80, 3), "wild 25cm": ("wild", .25, 96, 3),
}


def library():
    """every mesh of the library: name -> arrays (made once a process, the same in every one)"""
    out = {}
    for name, (kind, size, dens, nv) in LIBRARY.items():
        for v in range(nv):
            seed = zlib.crc32(f"{VERSION} {name} {v}".encode())
            out[f"grass {VERSION} {name} {v}"] = lawn_patch(seed, size, dens, kind).arrays()
    return out


def materials():
    """the library's materials (pbr: colour from the corners); through: share of light that comes through"""
    def m(name, through, rough):
        return dict(name=f"grass/{name}", family="pbr", flags=["thin"], base=[1, 1, 1], rough=rough, metal=0, bump=1, emit=[0, 0, 0],
                    p=[through, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    return [m("grass blades", .3, .55), m("grass blades wild", .28, .65), m("clover leaf", .25, .5), m("dandelion leaf", .25, .5),
            m("dandelion floret", .35, .7), m("clover floret", .35, .7), m("ivy leaf", .12, .6)]


# ------------------------------------------------------------------ a tile
def ground_dir(i, j):
    for base in ([Path(os.environ["SF_PARTS"])] if os.environ.get("SF_PARTS") else []) + [SF / "engine/parts"]:
        d = base / f"ground@{i}_{j}"
        if (d / "part.json").exists() and json.loads((d / "part.json").read_text()).get("finish", "fine") == "fine":
            return d
    return None


def raster(tris, box, H, K, k):
    """triangles (n, 3, 3) in world metres -> into the cells whose middles they cover: their height into H, k into K"""
    Q = np.stack([(tris[..., 0] - box[0]) / CELL - .5, (tris[..., 2] - box[1]) / CELL - .5], -1)      # cell units, middles at whole numbers
    lo = np.floor(Q.min(1)).astype(int) + 1
    hi = np.floor(Q.max(1)).astype(int)
    span = np.maximum(hi - lo + 1, 0).max(1)
    for w in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        sel = (span <= w) & (span > w // 2) if w > 1 else span == 1
        if not sel.any():
            continue
        q, l0 = Q[sel], lo[sel]
        y = tris[sel][..., 1]
        for part in range(0, len(q), max(1, 2_000_000 // (w * w))):
            qq, ll, yy = q[part:part + 2_000_000 // (w * w) or 1], l0[part:part + 2_000_000 // (w * w) or 1], y[part:part + 2_000_000 // (w * w) or 1]
            gx, gz = np.meshgrid(np.arange(w), np.arange(w))
            cx = ll[:, 0, None] + gx.ravel()[None]
            cz = ll[:, 1, None] + gz.ravel()[None]
            a, b_, c = qq[:, 0, None, :], qq[:, 1, None, :], qq[:, 2, None, :]
            den = (b_[..., 1] - c[..., 1]) * (a[..., 0] - c[..., 0]) + (c[..., 0] - b_[..., 0]) * (a[..., 1] - c[..., 1])
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            l1 = ((b_[..., 1] - c[..., 1]) * (cx - c[..., 0]) + (c[..., 0] - b_[..., 0]) * (cz - c[..., 1])) / den
            l2 = ((c[..., 1] - a[..., 1]) * (cx - c[..., 0]) + (a[..., 0] - c[..., 0]) * (cz - c[..., 1])) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6) & (cx >= 0) & (cx < N) & (cz >= 0) & (cz < N)
            hy = l1 * yy[:, 0, None] + l2 * yy[:, 1, None] + l3 * yy[:, 2, None]
            r_, c_ = cz[inside], cx[inside]
            H[r_, c_] = np.maximum(H[r_, c_], hy[inside])                # where two lie over each other: the upper
            K[r_, c_] = k


def masks(d, box):
    """GROUND's fine ground of the tile -> (kind per 25 cm cell: 0 none, 1 lawn, 2 wild, 3 ivy; heights of the drawn grass there, else ground.bin's),
    rows along z from the tile's corner"""
    j = json.loads((d / "part.json").read_text())
    b = (d / j["bin"]).read_bytes()
    names = [m["name"] for m in j["materials"]]
    want = {i: 1 for i, nm in enumerate(names) if nm in LAWN} | {i: 2 for i, nm in enumerate(names) if nm in WILD} | {i: 3 for i, nm in enumerate(names) if nm in IVY}
    kind = np.zeros((N, N), np.uint8)
    Hm = np.full((N, N), -np.inf)
    if want:
        for inst in j["instances"]:
            e = j["meshes"][inst["mesh"]]
            nt = e["tris"]
            mats = np.frombuffer(b, np.uint16, nt, e["mats"]) if "mats" in e else np.full(nt, e.get("mat", 0), np.uint16)
            if not np.isin(mats, list(want)).any():
                continue
            P = np.frombuffer(b, np.float32, e["verts"] * 3, e["pos"]).reshape(-1, 3).astype(np.float64)
            M = np.array(inst["m"], float).reshape(3, 4)
            P = P @ M[:, :3].T + M[:, 3] + ORIGIN
            T = np.frombuffer(b, np.uint32, nt * 3, e["idx"]).reshape(-1, 3)
            for k in (1, 2, 3):
                sel = np.isin(mats, [q for q, v in want.items() if v == k])
                if sel.any():
                    raster(P[T[sel]], box, Hm, kind, k)
    raw = (d / "ground.bin").read_bytes()
    H = np.frombuffer(raw, np.float32, N * N).reshape(N, N).astype(np.float64)
    kind[np.isnan(H)] = 0
    H = np.where(kind > 0, Hm, H)
    return kind, H


def meadows(box):
    """cells (as masks) that round7's ground calls meadow or weeds: untended grass, which GROUND's fine ground draws as `grass` too"""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fine"))
    import tiles
    im = Image.new("L", (N, N), 0)
    dr = ImageDraw.Draw(im)
    for a in range(math.floor(box[0] / TILE), math.floor((box[0] + TILE) / TILE) + 1):
        for b in range(math.floor(box[1] / TILE), math.floor((box[1] + TILE) / TILE) + 1):
            for m in tiles.load(a, b, "ground"):
                if m.name not in ("meadow", "weeds") or not len(m.F):
                    continue
                Q = np.stack([(m.V[:, 0] - box[0]) / CELL, (m.V[:, 2] - box[1]) / CELL], -1)[m.F]
                k = (Q[..., 0].max(1) > -1) & (Q[..., 0].min(1) < N + 1) & (Q[..., 1].max(1) > -1) & (Q[..., 1].min(1) < N + 1)
                for t in Q[k]:
                    dr.polygon([tuple(q) for q in t], fill=255)
    return ndimage.binary_dilation(np.asarray(im) > 0, iterations=3)


def world_noise(x, z, scale, seed):
    """smooth noise 0..1 that hangs on the world (the same in every tile): sums of sines at odd angles"""
    v = 0.0
    g = np.random.default_rng(seed)
    for _ in range(5):
        a, f, p = g.uniform(0, math.pi), g.uniform(.7, 1.4) / scale, g.uniform(0, 2 * math.pi)
        v = v + np.sin((x * math.cos(a) + z * math.sin(a)) * f * 2 * math.pi + p)
    return .5 + v / 5 * .9


def hashed(x, z, what):
    return zlib.crc32(f"{what} {x:.2f} {z:.2f}".encode())


class Tile:
    def __init__(self, i, j, lib):
        self.i, self.j = i, j
        self.box = (830 + TILE * i - 128, 2135 + TILE * j - 128)
        self.lib = lib
        self.counts = {}

    def height(self, X, Z):
        fx, fz = (np.asarray(X) - self.box[0]) / CELL - .5, (np.asarray(Z) - self.box[1]) / CELL - .5
        c0, r0 = np.clip(np.floor(fx).astype(int), 0, N - 2), np.clip(np.floor(fz).astype(int), 0, N - 2)
        tx, tz = np.clip(fx - c0, 0, 1), np.clip(fz - r0, 0, 1)
        H = self.Hf
        return (H[r0, c0] * (1 - tx) + H[r0, c0 + 1] * tx) * (1 - tz) + (H[r0 + 1, c0] * (1 - tx) + H[r0 + 1, c0 + 1] * tx) * tz

    def fit(self, X, Z, size):
        """the plane of the ground under a square, let down until no blade's foot stands on air: (height at its middle, slope x, slope z,
        how deep it lies under the ground at most)"""
        q = np.linspace(-size / 2, size / 2, max(3, int(math.ceil(size / .5)) + 1))
        gx, gz = np.meshgrid(q, q)
        h = self.height(X + gx.ravel(), Z + gz.ravel())
        A = np.column_stack([np.ones(h.size), gx.ravel(), gz.ravel()])
        c, *_ = np.linalg.lstsq(A, h, rcond=None)
        e = A @ c - h                                                   # above the ground where > 0
        return c[0] - e.max(), c[1], c[2], float(e.max() - e.min())

    def put(self, name, X, Z, size=None, fitted=None):
        """an instance of a library mesh of that kind at world X, Z (its middle): variant and quarter turn by the place"""
        kind, sz, _, nv = LIBRARY[name]
        hsh = hashed(X, Z, name)
        v, r = hsh % nv, (hsh // nv) % 4
        y, sx, sz_, _ = fitted if fitted is not None else self.fit(X, Z, sz)
        c, s = (1, 0, -1, 0)[r], (0, 1, 0, -1)[r]
        t = np.array([X, y - SINK, Z]) - ORIGIN
        m = [c, 0, s, t[0], c * sx - s * sz_, 1, s * sx + c * sz_, t[1], -s, 0, c, t[2]]
        self.inst.append((f"grass {VERSION} {name} {v}", [round(float(a), 5) for a in m]))
        self.counts[name] = self.counts.get(name, 0) + 1

    def run(self, d, trees):
        kind, H = masks(d, self.box)
        if (kind == 1).any():
            kind[(kind == 1) & meadows(self.box)] = 2                  # a hill's grass, not a lawn
        ii = ndimage.distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True)
        self.Hf = H[ii[0], ii[1]]
        self.inst = []
        lawn, wild, ivy = kind == 1, kind == 2, kind == 3
        x0, z0 = self.box
        cx = x0 + (np.arange(N) + .5) * CELL
        cz = z0 + (np.arange(N) + .5) * CELL
        # shade: inside the crowns of the tile's trees the lawn grows thin and bare more often; a ring round each trunk the mower can't reach
        shade = np.zeros((N, N), bool)
        ring = np.zeros((N, N), bool)
        for t in trees:
            r = t["crown"]
            c0, c1 = int((t["x"] - r - x0) / CELL), int((t["x"] + r - x0) / CELL) + 1
            r0, r1 = int((t["z"] - r - z0) / CELL), int((t["z"] + r - z0) / CELL) + 1
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, N), min(r1, N)
            if c1 <= c0 or r1 <= r0:
                continue
            dd = np.hypot(cx[None, c0:c1] - t["x"], cz[r0:r1, None] - t["z"])
            shade[r0:r1, c0:c1] |= dd < r * .8
            ring[r0:r1, c0:c1] |= (dd > t["trunk"]) & (dd < t["trunk"] + .45)
        for mask, names, band_w, flat in ((lawn, LAWN_FILL, 2, FLAT), (wild, WILD_FILL, 0, FLAT_WILD), (ivy, IVY_FILL, 0, FLAT_IVY)):
            if not mask.any():
                continue
            if mask is ivy:                                               # it grows level to the edge of its bed and hangs over it, not down the wall below
                rr, cc = ndimage.distance_transform_edt(~ivy, return_distances=False, return_indices=True)
                self.Hf = H[rr, cc]
            D = ndimage.distance_transform_edt(mask)                      # cells to the nearest that isn't this grass
            core = D > band_w                                             # the lawn's edge band (50 cm) gets its own
            special = np.zeros((N // 4, N // 4), object)                  # clover, dandelions, bare: decided by 2 m, laid by the metre
            if mask is lawn:
                for r in range(0, N, 8):
                    for c in range(0, N, 8):
                        if not core[r:r + 8, c:c + 8].any():
                            continue
                        X, Z = x0 + (c + 4) * CELL, z0 + (r + 4) * CELL
                        pick = self.special(X, Z, shade[r:r + 8, c:c + 8].mean() > .5)
                        if pick:
                            for q, (dr_, dc_) in enumerate(((0, 0), (0, 4), (4, 0), (4, 4))):
                                if hashed(X, Z, f"special {q}") % 100 < 65:
                                    special[(r + dr_) // 4, (c + dc_) // 4] = pick
            used = np.zeros((N, N), bool)
            for n_cells, name in names:                                  # biggest first: a square goes where it is all core, not used, flat and plain
                for r in range(0, N, n_cells):
                    for c in range(0, N, n_cells):
                        if used[r:r + n_cells, c:c + n_cells].any() or not core[r:r + n_cells, c:c + n_cells].all():
                            continue
                        X, Z = x0 + (c + n_cells / 2) * CELL, z0 + (r + n_cells / 2) * CELL
                        if n_cells > 4 and mask is lawn and any(v for v in special[r // 4:(r + n_cells) // 4, c // 4:(c + n_cells) // 4].ravel()):
                            continue
                        f = self.fit(X, Z, n_cells * CELL)
                        if f[3] > flat:                                       # where the ground bends too much: smaller ones
                            continue
                        if n_cells == 4 and mask is lawn and special[r // 4, c // 4]:
                            self.put(special[r // 4, c // 4], X, Z, fitted=f)
                        else:
                            self.put(name, X, Z, fitted=f)
                        used[r:r + n_cells, c:c + n_cells] = True
            # the band along the edge, and what the squares left: 50 cm where four cells are free (now and then a taller tuft), else 25 cm
            free = mask & ~used
            for r in range(0, N, 2):
                for c in range(0, N, 2):
                    if free[r:r + 2, c:c + 2].all():
                        X, Z = x0 + (c + 1) * CELL, z0 + (r + 1) * CELL
                        f = self.fit(X, Z, .5)
                        if f[3] > flat:
                            continue
                        if mask is lawn:
                            self.put("edge 50cm" if hashed(X, Z, "edge") % 100 < EDGE_TALL else "lawn 50cm", X, Z, fitted=f)
                        else:
                            self.put("ivy 50cm" if mask is ivy else "wild 50cm", X, Z, fitted=f)
                        free[r:r + 2, c:c + 2] = False
            for r, c in zip(*np.nonzero(free)):
                if mask is wild and not hashed(cx[c], cz[r], "wild") % 2:  # the hills' grass ends raggedly
                    continue
                f = self.fit(cx[c], cz[r], .25)
                if f[3] > flat * 2:                                       # on a kerb's edge or a step: none
                    continue
                if mask is lawn:
                    self.put("tuft 25cm" if hashed(cx[c], cz[r], "edge") % 100 < EDGE_TALL else "lawn 25cm", cx[c], cz[r], fitted=f)
                else:
                    self.put("ivy 25cm" if mask is ivy else "wild 25cm", cx[c], cz[r], fitted=f)
            if mask is lawn:                                              # round the trunks that stand in the lawn: tall tufts on top
                rr, cc = np.nonzero(ring & lawn)
                for r, c in zip(rr, cc):
                    if hashed(cx[c], cz[r], "ring") % 3 == 0:
                        self.put("tuft 25cm", cx[c], cz[r])
        return self.inst

    def special(self, X, Z, shaded):
        """clover, dandelions or a bare spot instead of plain lawn round this 2 m square: its name, or None"""
        nz = world_noise(X, Z, 9.0, WORLD_SEED)
        nd = world_noise(X, Z, 14.0, WORLD_SEED + 1)
        h = hashed(X, Z, "special") % 1000 / 1000
        if shaded and h < .3:
            return "bare 1m"
        if nz > .8 and h < .6:
            return "clover 1m"
        if nd > .82 and h < .35:
            return "dandelion 1m"
        if h < .02:
            return "bare 1m"
        return None


def trees_of(i, j):
    """the trees standing in the tile (my trees stage): place, trunk radius, crown radius"""
    base = Path(os.environ["SF_TREES_STAGE"]) if os.environ.get("SF_TREES_STAGE") else SF / "work/items/trees/stage"
    d = base / f"trees@{i}_{j}"
    if not (d / "rows.json").exists():
        return []
    rows = json.loads((d / "rows.json").read_text())
    S = json.loads((d / "stage.json").read_text())
    out = []
    for r in rows:
        m = S["meshes"][r["mesh"]]
        lo, hi = m.get("lo"), m.get("hi")
        crown = max(abs(lo[0]), abs(hi[0]), abs(lo[2]), abs(hi[2])) * r.get("scale", 1) if lo else 2.0
        out.append(dict(x=r["x"], z=r["z"], trunk=r.get("trunk", .15), crown=crown))
    return out


class Stage:
    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.f = open(out / "stage.bin", "wb")
        self.at = 0

    def put(self, a):
        b = np.ascontiguousarray(a).tobytes()
        here = self.at
        self.f.write(b)
        self.f.write(b"\0" * ((-len(b)) % 16))
        self.at += len(b) + (-len(b)) % 16
        return here


def make_tile(i, j, lib, work):
    t0 = time.time()
    d = ground_dir(i, j)
    if d is None:
        print(f"grass@{i}_{j}: no fine ground of GROUND's here: nothing", flush=True)
        return None
    T = Tile(i, j, lib)
    inst = T.run(d, trees_of(i, j))
    if not inst:
        print(f"grass@{i}_{j}: no lawn, no wild grass and no ivy in the ground: no part", flush=True)
        return None
    out = work / f"stage@{i}_{j}"
    st = Stage(out)
    used = sorted({n for n, _ in inst})
    index = {n: k for k, n in enumerate(used)}
    meshes = []
    for n in used:
        P, Nn, C, I, M = lib[n]
        meshes.append(dict(name=n, verts=len(P), tris=len(I), pos=st.put(P), nrm=st.put(Nn), uv=st.put(np.zeros((len(P), 2), np.float32)),
                           col=st.put(C), x=st.put(np.zeros(len(P), np.uint32)), idx=st.put(I), mats=st.put(M)))
    st.f.close()
    instances = [dict(mesh=index[n], m=m, x=k) for k, (n, m) in enumerate(inst)]
    tris = sum(m["tris"] for m in meshes)
    drawn = sum(meshes[q["mesh"]]["tris"] for q in instances)
    info = dict(part=f"grass@{i}_{j}", finish="fine", version=VERSION, counts=T.counts, meshes=len(meshes), tris=tris, drawn=drawn, ground=str(d), seconds=round(time.time() - t0, 1))
    (out / "stage.json").write_text(json.dumps(dict(part=f"grass@{i}_{j}", bin="stage.bin", meshes=meshes, instances=instances, materials=materials(), textures=[], lights=[], info=info)))
    if tris > TILE_TRIS:
        print(f"grass@{i}_{j}: over the budget: {tris} unique triangles", flush=True)
    t1 = time.time()
    r = subprocess.run(["node", str(Path(__file__).resolve().parent / "items.mjs"), str(out)], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
                       env=dict(os.environ, SF_FINISH="fine"))
    if r.returncode:
        raise RuntimeError(f"items.mjs: {r.stderr[-800:]}")
    (out / "stage.bin").unlink(missing_ok=True)                    # the part holds it now
    print(f"grass@{i}_{j}: {len(instances)} patches, {tris / 1e6:.3f} M unique triangles, {drawn / 1e6:.1f} M drawn, {t1 - t0:.1f} s stage, {time.time() - t1:.1f} s part; "
          + json.dumps(T.counts), flush=True)
    return info


def main():
    if os.environ.get("SF_FINISH", "fine") == "plain" and "--library" not in sys.argv:
        print("grass: the plain finish has none")
        return 0
    lib = library()
    if "--library" in sys.argv:
        tot = 0
        for n, a in lib.items():
            print(n, len(a[3]), "triangles")
            tot += len(a[3])
        print(len(lib), "meshes,", tot, "triangles")
        return 0
    words = (os.environ.get("SF_TILES") or os.environ.get("SF_TILE") or "").replace(";", " ").split()
    tiles = [tuple(int(v) for v in w.split(",")) for w in words if "," in w]
    work = Path(os.environ.get("SF_GRASS_STAGE") or SF / "work/items/grass")
    bad = []
    for i, j in tiles:
        try:
            make_tile(i, j, lib, work)
        except Exception as e:      # noqa: BLE001
            bad.append(f"{i},{j}")
            print(f"grass@{i}_{j} failed: {type(e).__name__}: {e}", flush=True)
    if bad:
        print("failed:", " ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
