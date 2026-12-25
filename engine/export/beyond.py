"""The city beyond the map, for everyone who looks out over its edge: part beyond@far.

  python -I engine/export/beyond.py            # writes the stage, items.mjs makes the part of it; and cache/far_water.sfm for ground.mjs (SF_GROUND_LAND)

Nobody ever gets there, so it is made for a distance of thirty metres and more:
- the land: the far land's own mesh (20 km round) with aerial photographs on it (NAIP, public domain; fetched by pipeline/ground_aerial.py): 1.1 m a pixel for
  2.6 km round the map, 5 m beyond
- buildings: outlines and measured heights of the city's list, and of OpenStreetMap where that ends; each a block with the photograph as its roof and rows of windows for walls,
  some of them lit at night. No wall where the next house hides it
- trees: where the photograph is dark green, single ones and woods
- street lamps as points of light (lamps.json, read by tools/glow.ts)
World: x east, z north, metres (pipeline/common.py); the part's origin is (830, 0, 2135).
"""
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import sfm  # noqa: E402
from common import E0, N0, ll_to_xz  # noqa: E402

SF = Path.home() / "scratch-ref/sf-drive"
RAW, WORK, CACHE = SF / "raw", SF / "work/beyond", SF / "engine/cache"
PHOTOS = SF / "raw_west/naip/-3584_-3328_2304_2560"             # ring_: 5 x 5 squares of 2304 m, 1.125 m a pixel; back_: 4 x 4 of 10240 m, 5 m a pixel
ORIGIN = np.array([830.0, 0.0, 2135.0])
MAP = (-3650.0, -3369.0, 2238.0, 2519.0)                        # what the tiles cover: x0, z0, x1, z1
# where ground@far has ground of its own (ground.mjs farPart): strips of the round past the map, the tiles over North Beach
HOLES = [MAP, (2238.0, -3328.0, 2304.0, 2560.0), (-3584.0, 2519.0, 2238.0, 2560.0), (0.0, 2560.0, 1536.0, 3328.0)]
X0, Z0, SIDE, N, PX = -6400, -6144, 2304, 5, 2048
CELL = SIDE / PX
BX0, BZ0, BSIDE, BN = -21120, -20864, 10240, 4
LAB = (-12000.0, -12000.0, 8400.0, 9000.0)                      # the raster of what is built
LX, LZ = int((LAB[2] - LAB[0]) / 1.5), int((LAB[3] - LAB[1]) / 1.5)
OWN = [(883, 2679, 30), (502, 2566, 45), (-600, 5570, 400)]     # landmarks that stand there already: Coit Tower, Saints Peter and Paul, Alcatraz (x, z, radius)
Image.MAX_IMAGE_PIXELS = None
rng = np.random.default_rng(1906)


# ------------------------------------------------------------------ pictures
def lin(a):
    return (np.asarray(a, np.float32) / 255) ** 2.2


def srgb(a):
    return np.clip(np.rint(np.clip(a, 0, 1) ** (1 / 2.2) * 255), 0, 255).astype(np.uint8)


def albedo(im, far=False):
    """a photograph's light to reflectance: the haze off, the sun's share out; streets come to about 0.12, white roofs to 0.7"""
    c = lin(im)
    c = np.clip(c - np.array([.010, .014, .022], np.float32), 0, 1)
    y = c @ np.array([.2126, .7152, .0722], np.float32)
    c = y[..., None] + (c - y[..., None]) * 1.12                  # a photograph from 6 km up is a little pale
    c = c * .78
    if far:                                                       # through ten kilometres of air more is blue than is: hills are olive and straw, not turquoise
        c[..., 0] = np.maximum(c[..., 0], c[..., 1] * .72)
        c[..., 2] = np.minimum(c[..., 2], c[..., 1] * .92)
    return np.clip(c, .012, .78)


def photos():
    """the squares as reflectance pictures in the stage's folder; the inner ones also as one raster (row 0 = south)"""
    tex = WORK / "stage/tex"
    tex.mkdir(parents=True, exist_ok=True)
    big = np.zeros((N * PX, N * PX, 3), np.uint8)
    for r in range(N):
        for c in range(N):
            f = tex / f"photo_{c}_{r}.png"
            if not f.exists():
                a = albedo(np.asarray(Image.open(PHOTOS / f"ring_{c}_{r}.jpg").convert("RGB")))
                Image.fromarray(srgb(a)).save(f, compress_level=1)
            big[r * PX:(r + 1) * PX, c * PX:(c + 1) * PX] = np.asarray(Image.open(f))[::-1]
    for r in range(BN):
        for c in range(BN):
            f = tex / f"back_{c}_{r}.png"
            if not f.exists():
                Image.fromarray(srgb(albedo(np.asarray(Image.open(PHOTOS / f"back_{c}_{r}.jpg").convert("RGB")), True))).save(f, compress_level=1)
    wide = np.concatenate([np.concatenate([np.asarray(Image.open(tex / f"back_{c}_{r}.png"))[::-1] for c in range(BN)], 1) for r in range(BN)])
    return big, wide


BAYS, FLOORS, FPX = 8, 6, 1536
STYLES = ("home", "flat", "office", "works")


def facades():
    """walls: white (the tint colours them), 8 bays of 2.4 m by 6 floors of 3.1 m; what shines at night (evening: every sixth window, late: few); how smooth, for the panes"""
    tex = WORK / "stage/tex"
    bw, fh = FPX / BAYS, FPX / FLOORS
    for si, style in enumerate(STYLES):
        g = np.random.default_rng(40 + si)
        im = Image.new("RGB", (FPX, FPX), (236, 236, 234))
        ro = Image.new("L", (FPX, FPX), 225)
        ev, la = Image.new("RGB", (FPX, FPX)), Image.new("RGB", (FPX, FPX))
        d, dr, de, dl = (ImageDraw.Draw(q) for q in (im, ro, ev, la))
        if style == "home":                                       # boards
            for y in range(0, FPX, 13):
                d.line([(0, y), (FPX, y)], fill=(214, 214, 212))
        for f in range(FLOORS):                                   # f = 0 is the ground floor, at the picture's foot
            y1 = FPX - f * fh
            d.rectangle([0, y1 - fh, FPX, y1 - fh + 5], fill=(205, 205, 203))
            b = 0
            while b < BAYS:
                x0 = b * bw
                if style == "home":
                    kind = g.choice(["win", "two", "none"], p=[.68, .27, .05]) if f else g.choice(["garage", "door", "win"], p=[.4, .25, .35])
                elif style == "flat":
                    kind = g.choice(["wide", "win", "none"], p=[.62, .34, .04]) if f else g.choice(["garage", "wide", "door"], p=[.4, .35, .25])
                elif style == "office":
                    kind = "pane"
                else:
                    kind = g.choice(["high", "none", "none"]) if f else g.choice(["gate", "none", "high"])
                if kind == "garage" and b == BAYS - 1:
                    kind = "door"
                w, h, sill = dict(win=(.42, .56, .27), two=(.34, .56, .27), wide=(.72, .5, .3), pane=(.8, .62, .22), high=(.7, .4, .45), garage=(1.05, .72, 0), door=(.42, .74, 0),
                                  gate=(.9, .86, 0), none=(0, 0, 0))[kind]
                if w:
                    span = 1.25 if kind == "garage" else 1
                    for cx in ((.28, .72) if kind == "two" else (.5,)):
                        X0_, X1_ = x0 + bw * span * cx - bw * w / 2, x0 + bw * span * cx + bw * w / 2
                        Y1_, Y0_ = y1 - fh * sill, y1 - fh * (sill + h)
                        if kind in ("garage", "gate"):
                            t = int(g.integers(120, 215))
                            d.rectangle([X0_, Y0_, X1_, Y1_], fill=(t, t, t - 4))
                            for q in range(1, 5):
                                yy = Y0_ + (Y1_ - Y0_) * q / 5
                                d.line([(X0_, yy), (X1_, yy)], fill=(t - 28, t - 28, t - 30), width=2)
                            d.line([(X0_, Y0_), (X1_, Y0_)], fill=(70, 70, 70), width=4)
                            continue
                        if kind == "door":
                            d.rectangle([X0_ - 7, Y0_ - 9, X1_ + 7, Y1_], fill=(246, 246, 244))
                            t = g.integers(30, 120, 3)
                            d.rectangle([X0_, Y0_, X1_, Y1_], fill=tuple(int(v) for v in t))
                            continue
                        e = 9 if style in ("home",) else 5
                        d.rectangle([X0_ - e, Y0_ - e, X1_ + e, Y1_ + e], fill=(250, 250, 248) if style != "office" else (150, 150, 150))
                        d.rectangle([X0_ - e - 3, Y1_ + e, X1_ + e + 3, Y1_ + e + 5], fill=(170, 170, 168))          # the sill's shadow
                        glass = int(g.integers(46, 82))
                        d.rectangle([X0_, Y0_, X1_, Y1_], fill=(glass, glass + 5, glass + 10))
                        dr.rectangle([X0_, Y0_, X1_, Y1_], fill=38)
                        if g.random() < .5:                       # a curtain or a blind, part of the way
                            t = int(g.integers(120, 205))
                            k = g.uniform(.25, 1)
                            d.rectangle([X0_, Y0_, X1_, Y0_ + (Y1_ - Y0_) * k], fill=(t, t - 3, t - 10))
                        d.line([(X0_, Y0_), (X1_, Y0_)], fill=(24, 26, 30), width=7)          # the reveal's shadow
                        if style != "office":
                            ym = (Y0_ + Y1_) / 2
                            d.line([(X0_, ym), (X1_, ym)], fill=(235, 235, 232), width=5)
                        else:
                            d.line([((X0_ + X1_) / 2, Y0_), ((X0_ + X1_) / 2, Y1_)], fill=(110, 110, 112), width=5)
                        warm = np.array([255, 196, 122]) if g.random() < .75 else np.array([255, 226, 188])
                        k = g.uniform(.45, 1)
                        for draw, share in ((de, .22 if style != "works" else .06), (dl, .05 if style != "office" else .12)):
                            if g.random() < share:
                                draw.rectangle([X0_, Y0_ + 6, X1_, Y1_], fill=tuple(int(v) for v in warm * k))
                b += 1
        a = np.asarray(im, np.float32)
        n = np.asarray(Image.fromarray((g.random((48, 48)) * 255).astype(np.uint8)).resize((FPX, FPX), Image.BICUBIC), np.float32) / 255
        a = np.clip(a * (.93 + .1 * n[..., None]), 0, 255).astype(np.uint8)
        Image.fromarray(a).save(tex / f"wall_{style}_c.png", compress_level=1)
        q = np.asarray(ro)
        Image.fromarray(np.dstack([np.full_like(q, 128), np.full_like(q, 128), q, np.zeros_like(q)])).save(tex / f"wall_{style}_d.png", compress_level=1)
        ev.save(tex / f"wall_{style}_e.png", compress_level=1)
        la.save(tex / f"wall_{style}_l.png", compress_level=1)
    # leaves in clumps, light over dark, for crowns
    g = np.random.default_rng(7)
    n = 512
    v = np.zeros((n, n), np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    for k in range(900):
        cx, cy, r = g.uniform(0, n), g.uniform(0, n), g.uniform(10, 26)
        dx, dy = (xx - cx + n / 2) % n - n / 2, (yy - cy + n / 2) % n - n / 2
        s = np.clip(1 - (dx * dx + (dy * 1.2) ** 2) / (r * r), 0, 1)
        v = np.maximum(v, s * g.uniform(.55, 1) + .12 * (s > 0) * (dy < 0))
    v = np.clip(v * .9 + .1, 0, 1) * (.75 + .5 * g.random((n, n)))
    c = np.stack([v * .9, v, v * .62], -1)
    Image.fromarray(srgb(np.clip(c, 0, 1))).save(tex / "crown_c.png")
    h = np.asarray(Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
    gx, gy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    Image.fromarray(np.dstack([np.clip(128 - gx * 500, 0, 255), np.clip(128 - gy * 500, 0, 255), np.full((n, n), 250), np.zeros((n, n))]).astype(np.uint8)).save(tex / "crown_d.png")


# ------------------------------------------------------------------ heights
def heights(step=4.0):
    """bare earth on a grid of 4 m over x -12000..8400, z -11300..8600 (nearest to the sea: 0)"""
    f = WORK / "ground.npy"
    box = (-12000.0, -11300.0, 8400.0, 8600.0)
    if f.exists():
        return np.load(f), box, step
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    nx, nz = int((box[2] - box[0]) / step) + 1, int((box[3] - box[1]) / step) + 1
    t = from_origin(box[0] + E0 - step / 2, box[3] + N0 + step / 2, step, step)
    out = np.full((nz, nx), np.nan, np.float32)
    for q in sorted((RAW / "dem").glob("USGS_13*.tif")) + sorted((RAW / "dem").glob("USGS_1M_*.tif")):
        with rasterio.open(q) as ds:
            tmp = np.full((nz, nx), np.nan, np.float32)
            reproject(rasterio.band(ds, 1), tmp, src_nodata=ds.nodata, dst_nodata=np.nan, dst_transform=t, dst_crs="EPSG:26910", resampling=Resampling.average)
            out = np.where(np.isfinite(tmp), tmp, out)
    out = np.nan_to_num(out[::-1], nan=0.0)                       # row 0 = south
    np.save(f, out)
    return out, box, step


class Heights:
    def __init__(self):
        self.a, self.box, self.s = heights()

    def __call__(self, x, z):
        u = np.clip((np.asarray(x, float) - self.box[0]) / self.s, 0, self.a.shape[1] - 1.001)
        v = np.clip((np.asarray(z, float) - self.box[1]) / self.s, 0, self.a.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv, a = u - i, v - j, self.a
        return (a[j, i] * (1 - fu) + a[j, i + 1] * fu) * (1 - fv) + (a[j + 1, i] * (1 - fu) + a[j + 1, i + 1] * fu) * fv


def off_map(x, z, r=MAP):
    return np.hypot(np.maximum(0, np.maximum(r[0] - x, x - r[2])), np.maximum(0, np.maximum(r[1] - z, z - r[3])))


def in_holes(x, z, e=0.0):
    k = np.zeros(np.shape(x), bool)
    for a, b, c, d in HOLES:
        k |= (x > a + e) & (x < c - e) & (z > b + e) & (z < d - e)
    return k


# ------------------------------------------------------------------ the part's arrays
class Out:
    def __init__(self):
        self.names, self.parts = [], []

    def mat(self, name):
        if name not in self.names:
            self.names.append(name)
        return self.names.index(name)

    def add(self, pos, nrm, uv, col, idx, mats):
        self.parts.append((np.asarray(pos, np.float32), np.asarray(nrm, np.float32), np.asarray(uv, np.float32), np.asarray(col, np.uint8), np.asarray(idx, np.uint32), np.asarray(mats, np.uint16)))


def photo_of(x, z):
    """which square of the photograph a place lies in, and where: (name index, u, v); inner squares first"""
    c, r = np.floor((x - X0) / SIDE).astype(int), np.floor((z - Z0) / SIDE).astype(int)
    inner = (c >= 0) & (c < N) & (r >= 0) & (r < N)
    bc, br = np.clip(np.floor((x - BX0) / BSIDE).astype(int), 0, BN - 1), np.clip(np.floor((z - BZ0) / BSIDE).astype(int), 0, BN - 1)
    return np.where(inner, r * N + c, N * N + br * BN + bc)


def photo_uv(k, x, z):
    inner = k < N * N
    c, r = np.where(inner, k % N, (k - N * N) % BN), np.where(inner, k // N, (k - N * N) // BN)
    x0, z0, s = np.where(inner, X0 + c * SIDE, BX0 + c * BSIDE), np.where(inner, Z0 + r * SIDE, BZ0 + r * BSIDE), np.where(inner, SIDE, BSIDE)
    return np.clip((x - x0) / s, 0, 1), np.clip(1 - (z - z0) / s, 0, 1)


def photo_names(out):
    return np.array([out.mat(f"land {k % N}_{k // N}") for k in range(N * N)] + [out.mat(f"land far {k % BN}_{k // BN}") for k in range(BN * BN)])


# ------------------------------------------------------------------ land
def split(T, axis, at):
    """triangles (n,3,6: place and normal) cut along a line"""
    d = T[:, :, axis] - at
    d[np.abs(d) < 1e-3] = 0
    cross = (d.min(1) < 0) & (d.max(1) > 0)
    if not cross.any():
        return T
    keep, C, D = T[~cross], T[cross], d[cross]
    # the corner that is alone on its side comes first
    s = np.sign(D)
    alone = np.where((s == 1).sum(1) == 1, np.argmax(s == 1, 1), np.argmax(s == -1, 1))
    zero = (s == 0).any(1)
    ro = (np.arange(3)[None] + alone[:, None]) % 3
    C, D = np.take_along_axis(C, ro[:, :, None], 1), np.take_along_axis(D, ro, 1)
    A, B, E = C[:, 0], C[:, 1], C[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        tb, te = D[:, 0] / (D[:, 0] - D[:, 1]), D[:, 0] / (D[:, 0] - D[:, 2])
    P, Q = A + (B - A) * tb[:, None], A + (E - A) * te[:, None]
    P[:, axis], Q[:, axis] = at, at
    new = [np.stack([A, P, Q], 1), np.stack([P, B, E], 1), np.stack([P, E, Q], 1)]
    new = np.concatenate(new)
    area = np.linalg.norm(np.cross(new[:, 1, :3] - new[:, 0, :3], new[:, 2, :3] - new[:, 0, :3]), axis=1)
    del zero
    return np.concatenate([keep, new[area > 1e-4]])


def land(out, names, lit):
    rec = sfm.read(CACHE / "far_land_plain.sfm")
    sfm.write(CACHE / "far_water.sfm", [m for m in rec if m["material"] == "water"])
    T = np.concatenate([np.concatenate([np.asarray(m["position"], float), np.asarray(m["normal"], float)[:, :3]], 1)[np.asarray(m["index"]).reshape(-1, 3)] for m in rec if m["material"] != "water"])
    for a in range(N + 1):
        T = split(split(T, 0, X0 + a * SIDE), 2, Z0 + a * SIDE)
    for a in range(1, BN):
        T = split(split(T, 0, BX0 + a * BSIDE), 2, BZ0 + a * BSIDE)
    for h in HOLES:
        T = split(split(split(split(T, 0, h[0]), 0, h[2]), 2, h[1]), 2, h[3])
    c = T[:, :, :3].mean(1)
    T = T[~in_holes(c[:, 0], c[:, 2])]
    # skirts at the holes' rims
    skirts = []
    for h in HOLES:
        for axis, at, o, lo, hi in ((0, h[0], 2, h[1], h[3]), (0, h[2], 2, h[1], h[3]), (2, h[1], 0, h[0], h[2]), (2, h[3], 0, h[0], h[2])):
            for i in range(3):
                a, b = T[:, i], T[:, (i + 1) % 3]
                k = (np.abs(a[:, axis] - at) < 2e-3) & (np.abs(b[:, axis] - at) < 2e-3) & (np.minimum(a[:, o], b[:, o]) >= lo - .01) & (np.maximum(a[:, o], b[:, o]) <= hi + .01)
                a, b = a[k], b[k]
                a2, b2 = a.copy(), b.copy()
                a2[:, 1] -= 4
                b2[:, 1] -= 4
                skirts += [np.stack([a, a2, b], 1), np.stack([b, a2, b2], 1)]
    T = np.concatenate([T, *skirts])
    c = T[:, :, :3].mean(1)
    k = photo_of(c[:, 0], c[:, 2])
    V = np.concatenate([T.reshape(-1, 6), np.repeat(k, 3)[:, None]], 1)
    key = np.concatenate([np.rint(V[:, :3] * 200), np.rint(V[:, 3:6] * 50), V[:, 6:]], 1).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = V[first]
    u, v = photo_uv(V[:, 6].astype(int), V[:, 0], V[:, 2])
    nn = V[:, 3:6] / np.maximum(np.linalg.norm(V[:, 3:6], axis=1, keepdims=True), 1e-6)
    P = V[:, :3].copy()
    P[:, 1] -= .25 * np.clip(1 - off_map(P[:, 0], P[:, 2]) / 60, 0, 1)      # a little lower at the map's edge, so that it never stands over it
    out.add(P, nn, np.column_stack([u, v]), np.column_stack([np.full((len(V), 3), 255), lit(P[:, 0], P[:, 2])]), inv.reshape(-1, 3), names[k])
    print(f"land: {len(T)} triangles, {len(V)} corners", flush=True)


# ------------------------------------------------------------------ buildings
def footprints():
    """[(polygon in x, z; height over its ground)]: the city's list where it reaches, OpenStreetMap beyond"""
    f = WORK / "footprints.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    j = json.loads((RAW / "sfgov/buildings.geojson").read_text())
    polys, hs = [], []
    for q in j["features"]:
        g = q["geometry"]
        if not g:
            continue
        p = q["properties"]
        h = float(p.get("hgt_mediancm") or 0) / 100
        for c in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            r = np.asarray(c[0], float)
            x, z = ll_to_xz(r[:, 0], r[:, 1])
            polys.append(np.column_stack([x, z]))
            hs.append(h)
    c = np.array([p.mean(0) for p in polys])
    lo, hi = c.min(0) + 40, c.max(0) - 40
    out = [(p, h) for p, h, m in zip(polys, hs, c) if off_map(m[0], m[1]) > 0]
    n = len(out)
    import osmium

    class H(osmium.SimpleHandler):
        def way(self, o):
            if "building" not in o.tags or not o.is_closed() or len(o.nodes) < 4:
                return
            try:
                r = np.array([(q.lon, q.lat) for q in o.nodes])
            except Exception:  # noqa: BLE001
                return
            x, z = ll_to_xz(r[:, 0], r[:, 1])
            m = (x.mean(), z.mean())
            if lo[0] < m[0] < hi[0] and lo[1] < m[1] < hi[1]:
                return
            t = o.tags
            try:
                h = float(str(t.get("height", "")).split()[0].rstrip("m"))
            except (ValueError, IndexError):
                try:
                    h = 3.2 * float(t.get("building:levels", "")) + .8
                except ValueError:
                    h = -1.0
            out.append((np.column_stack([x, z]), h))

    H().apply_file(str(RAW / "osm/SanFrancisco.osm.pbf"), locations=True)
    print(f"footprints: {n} of the city, {len(out) - n} of OpenStreetMap", flush=True)
    f.write_bytes(pickle.dumps(out))
    return out


WALLS = np.array([[236, 231, 220], [226, 214, 194], [240, 238, 232], [214, 205, 190], [205, 190, 160], [190, 200, 206], [222, 200, 184], [184, 190, 176], [232, 220, 178], [196, 178, 160], [172, 188, 200],
                  [214, 170, 150], [160, 150, 142], [238, 226, 206], [204, 212, 206], [150, 160, 168], [226, 206, 200], [178, 108, 88], [130, 112, 100], [246, 244, 240]], float)


def buildings(out, names, H, lit):
    F = footprints()
    x = np.array([p[:, 0].mean() for p, _ in F])
    z = np.array([p[:, 1].mean() for p, _ in F])
    d = off_map(x, z)
    polys, hs, dist = [], [], []
    for (p, h), dd in zip(F, d):
        if dd <= 0 or dd > 14000:
            continue
        g = shapely.Polygon(p)
        if not g.is_valid:
            g = shapely.make_valid(g)
            g = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
        if g.geom_type != "Polygon" or g.area < 22 + dd * .012 or any(math.hypot(p[:, 0].mean() - a, p[:, 1].mean() - b) < r for a, b, r in OWN):
            continue
        if h < 0:
            h = 5.5 if g.area < 260 else 7.0
        if h < 2.3:
            continue
        g = g.simplify(float(np.clip(dd * .0009, .3, 2.5)))
        if g.geom_type != "Polygon" or g.is_empty or len(g.exterior.coords) < 4:
            continue
        polys.append(shapely.geometry.polygon.orient(shapely.Polygon(g.exterior), 1.0))      # counter-clockwise in x, z
        hs.append(h)
        dist.append(dd)
    hs, dist = np.array(hs), np.array(dist)
    n = len(polys)
    C = np.array([[g.centroid.x, g.centroid.y] for g in polys])
    ground = H(C[:, 0], C[:, 1])
    top = ground + hs
    # which building stands where, 1.5 m a cell: what hides a wall, and what is no tree
    import rasterio.features as rf
    from affine import Affine
    lab = rf.rasterize(((g, i + 1) for i, g in enumerate(polys)), out_shape=(LZ, LX), transform=Affine(1.5, 0, LAB[0], 0, 1.5, LAB[1]), fill=0, dtype="int32")

    def label(px, pz):
        i, j_ = ((px - LAB[0]) / 1.5).astype(int), ((pz - LAB[1]) / 1.5).astype(int)
        ok = (i >= 0) & (i < LX) & (j_ >= 0) & (j_ < LZ)
        r = np.zeros(len(px), int)
        r[ok] = lab[j_[ok], i[ok]]
        return r

    pick = rng.random((n, 5))
    area = np.array([g.area for g in polys])
    # all walls at once
    A, B, own = [], [], []
    for i, g in enumerate(polys):
        c = np.asarray(g.exterior.coords)[:-1]
        A.append(c)
        B.append(np.roll(c, -1, 0))
        own.append(np.full(len(c), i))
    A, B, own = np.concatenate(A), np.concatenate(B), np.concatenate(own)
    L = np.linalg.norm(B - A, axis=1)
    k = L > .4
    A, B, own, L = A[k], B[k], own[k], L[k]
    t = (B - A) / L[:, None]
    nn = np.column_stack([t[:, 1], -t[:, 0]])                     # outwards of a counter-clockwise outline
    M = (A + B) / 2
    nb = label(M[:, 0] + nn[:, 0] * 1.4, M[:, 1] + nn[:, 1] * 1.4)
    nb[nb == own + 1] = 0
    ntop = np.where(nb > 0, top[np.maximum(nb, 1) - 1], -1e9)
    hid = ntop > top[own] - .4
    foot = np.minimum(H(A[:, 0], A[:, 1]), H(B[:, 0], B[:, 1]))
    party = (nb > 0) & ~hid
    low = np.where(party, ntop - .3, foot - 1.6)
    ya = H(M[:, 0], M[:, 1])                                       # the ground before it: floors are counted from there
    fl = np.clip(np.rint((top[own] - ya) / 3.1), 1, 60)
    style = np.where((hs > 17) | (area > 1500) & (hs > 9), 2, np.where((area > 1100) & (hs <= 9), 3, np.where(pick[:, 0] < .55, 0, 1)))
    late = pick[:, 1] < .3
    plain = out.mat("wall plain")
    wall = np.array([[out.mat(f"wall {s}"), out.mat(f"wall {s} late")] for s in STYLES])
    mat = np.where(party | (L < 1.15), plain, wall[style[own], late[own].astype(int)])
    keep = ~hid & (top[own] - low > .3)
    tint = WALLS[(pick[:, 2] * len(WALLS)).astype(int)] * (.86 + .14 * pick[:, 3])[:, None]
    grey = style >= 2
    tint[grey] = tint[grey] * .45 + np.array([196, 192, 184]) * .5 * (.7 + .5 * pick[grey, 4])[:, None]
    q = np.nonzero(keep)[0]
    bays = np.maximum(1, np.rint(L[q] / 2.4))
    u0 = np.floor(pick[own[q], 4] * 97 + q % 8) % BAYS / BAYS
    u1 = u0 + bays / BAYS
    per = fl[q] / np.maximum(top[own[q]] - ya[q], 1)               # floors per metre: so that the top row ends at the roof
    v_at = lambda y: 1 - (y - ya[q]) * per / FLOORS               # noqa: E731
    P = np.zeros((len(q), 4, 3))
    P[:, 0] = np.column_stack([A[q, 0], low[q], A[q, 1]])
    P[:, 1] = np.column_stack([B[q, 0], low[q], B[q, 1]])
    P[:, 2] = np.column_stack([B[q, 0], top[own[q]], B[q, 1]])
    P[:, 3] = np.column_stack([A[q, 0], top[own[q]], A[q, 1]])
    UV = np.zeros((len(q), 4, 2))
    UV[:, 0] = np.column_stack([u0, v_at(low[q])])
    UV[:, 1] = np.column_stack([u1, v_at(low[q])])
    UV[:, 2] = np.column_stack([u1, v_at(top[own[q]])])
    UV[:, 3] = np.column_stack([u0, v_at(top[own[q]])])
    Nn = np.repeat(np.column_stack([nn[q, 0], np.zeros(len(q)), nn[q, 1]])[:, None], 4, 1)
    col = np.concatenate([np.clip(tint, 0, 255), np.full((n, 1), 255)], 1).astype(np.uint8)
    base = np.arange(len(q))[:, None] * 4
    I = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], 1).reshape(-1, 3)
    cw = np.repeat(col[own[q]], 4, 0)
    ox, oz = np.repeat(M[q, 0] + nn[q, 0] * 2.5, 4), np.repeat(M[q, 1] + nn[q, 1] * 2.5, 4)
    cw[:, 3] = lit(ox, oz, P.reshape(-1, 3)[:, 1] - np.repeat(ya[q], 4))
    out.add(P.reshape(-1, 3), Nn.reshape(-1, 3), UV.reshape(-1, 2), cw, I, np.repeat(mat[q], 2))
    # the rows one sees from near: a cornice, 45 cm high and 30 cm out, its underside in shade
    q = np.nonzero(keep & ~party & (dist[own] < 450) & (L > .8))[0]
    o, y1 = nn[q] * .3, top[own[q]]
    a2, b2 = A[q] - t[q] * .1 + o, B[q] + t[q] * .1 + o
    p8 = lambda c, y: np.column_stack([c[:, 0], y, c[:, 1]])        # noqa: E731
    lo, up = y1 - .3, y1 + .15
    Q = np.stack([p8(a2, lo), p8(b2, lo), p8(b2, up), p8(a2, up), p8(A[q], lo), p8(B[q], lo), p8(b2, lo), p8(a2, lo), p8(a2, up), p8(b2, up), p8(B[q], up), p8(A[q], up)], 1)
    n3 = np.column_stack([nn[q, 0], np.zeros(len(q)), nn[q, 1]])
    Nq = np.stack([n3] * 4 + [np.tile([0, -1, 0], (len(q), 1))] * 4 + [np.tile([0, 1, 0], (len(q), 1))] * 4, 1)
    white = np.where((pick[own[q], 4] < .7)[:, None], [238, 236, 230, 255], col[own[q]]).astype(np.uint8)
    I = (np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [8, 9, 10], [8, 10, 11]])[None] + np.arange(len(q))[:, None, None] * 12).reshape(-1, 3)
    white[:, 3] = lit(M[q, 0] + nn[q, 0] * 2.5, M[q, 1] + nn[q, 1] * 2.5, y1 - ya[q])
    out.add(Q.reshape(-1, 3), Nq.reshape(-1, 3), np.zeros((len(q) * 12, 2)), np.repeat(white, 12, 0), I, np.full(len(I), plain))
    q = np.nonzero(keep)[0]
    # roofs: the photograph
    Rp, Ru, Ri, Rm, at = [], [], [], [], 0
    ph = photo_of(C[:, 0], C[:, 1])
    for i, g in enumerate(polys):
        c = np.asarray(g.exterior.coords)[:-1]
        tri = earcut.triangulate_float64(c, np.array([len(c)], np.uint32)).reshape(-1, 3)
        if not len(tri):
            continue
        uu, vv = photo_uv(np.full(len(c), ph[i]), c[:, 0], c[:, 1])
        Rp.append(np.column_stack([c[:, 0], np.full(len(c), top[i]), c[:, 1]]))
        Ru.append(np.column_stack([uu, vv]))
        Ri.append(tri + at)
        Rm.append(np.full(len(tri), names[ph[i]]))
        at += len(c)
    Rp = np.concatenate(Rp)
    out.add(Rp, np.tile([0, 1, 0], (len(Rp), 1)), np.concatenate(Ru), np.tile([255, 255, 255, 0], (len(Rp), 1)), np.concatenate(Ri), np.concatenate(Rm))
    print(f"buildings: {n}, {len(q)} walls of {len(own)} ({int(hid.sum())} hidden), {sum(len(r) for r in Ri)} roof triangles", flush=True)
    return lab > 0


# ------------------------------------------------------------------ trees
def dome(seed, rows=4, sides=9):
    """a crown: a lumpy ball without its underside, unit radius, its foot at y 0, the trunk left out"""
    g = np.random.default_rng(seed)
    V, I = [[0, 1, 0]], []
    for r in range(1, rows + 1):
        a = r / rows * 2.05
        for s in range(sides):
            b = (s + .5 * (r % 2)) / sides * 2 * math.pi
            V.append([math.sin(a) * math.cos(b), math.cos(a), math.sin(a) * math.sin(b)])
    for s in range(sides):
        I.append([0, 1 + (s + 1) % sides, 1 + s])
    for r in range(rows - 1):
        for s in range(sides):
            a, b = 1 + r * sides + s, 1 + r * sides + (s + 1) % sides
            c, e = a + sides, b + sides
            I += [[a, b, c], [b, e, c]] if r % 2 else [[a, b, e], [a, e, c]]
    V = np.array(V)
    V *= g.uniform(.74, 1.16, len(V))[:, None]
    V[:, 1] = V[:, 1] * .85 + .42
    I = np.array(I)
    nn = np.zeros_like(V)
    T = V[I]
    f = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    f *= np.sign((f * (T.mean(1) - [0, .42, 0])).sum(1))[:, None]
    for c in range(3):
        np.add.at(nn, I[:, c], f)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    return V, nn, I


def green_cells(c, built, group):
    """cells of about 5 m: whether a tree stands there, how much of the cell is leaf, its colour"""
    lum = c @ np.array([.2126, .7152, .0722], np.float32)
    leaf = (lum < .085) & (c[..., 1] - .5 * (c[..., 0] + c[..., 2]) > lum * .1) & (c[..., 1] > c[..., 0] * .98) & ~built
    a, b = leaf.shape[0] // group, leaf.shape[1] // group
    q = leaf[:a * group, :b * group].reshape(a, group, b, group)
    tone = (c * leaf[..., None])[:a * group, :b * group].reshape(a, group, b, group, 3).sum((1, 3)) / np.maximum(q.sum((1, 3)), 1)[..., None]
    share = q.mean((1, 3))
    return share > .55, share, tone


def stands(built, x, z):
    i, j = ((x - LAB[0]) / 1.5).astype(int), ((z - LAB[1]) / 1.5).astype(int)
    ok = (i >= 0) & (i < LX) & (j >= 0) & (j < LZ)
    return ok & built[np.clip(j, 0, LZ - 1), np.clip(i, 0, LX - 1)]


def places(c, group, x0, z0, cell, built, H, inner):
    n = c.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    t, share, tone = green_cells(c, stands(built, x0 + (xx + .5) * cell, z0 + (yy + .5) * cell), group)
    del yy, xx
    j, i = np.mgrid[0:t.shape[0], 0:t.shape[1]]
    w = cell * group
    x, z = x0 + (i + .5) * w + rng.uniform(-1.6, 1.6, t.shape), z0 + (j + .5) * w + rng.uniform(-1.6, 1.6, t.shape)
    d = off_map(x, z)
    y = H(x, z)
    ok = t & (d > 4) & (d < 7500) & (y > .8) & (z < 8000)
    if not inner:
        ok &= (x < X0) | (x > X0 + N * SIDE) | (z < Z0) | (z > Z0 + N * SIDE)
    p = np.pad(t.astype(np.int16), 2)
    round_ = sum(np.roll(np.roll(p, a, 0), b, 1) for a in range(-2, 3) for b in range(-2, 3))[2:-2, 2:-2]
    wood = round_ >= 18
    # in a wood one crown for each 10 m, tall; else one for each cell that is the fullest of its nine
    sc = share + rng.random(share.shape) * .2
    pc = np.pad(sc * t, 1)
    peak = np.all([sc >= np.roll(np.roll(pc, a, 0), b, 1)[1:-1, 1:-1] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 0)
    k = ok & np.where(wood, ((i + j // 2) % 2 == 0) & (j % 2 == 0), peak)
    k &= (d < 1300) | ((i // 2 + j // 2) % 2 == 0) | ~wood          # far off fewer, larger ones
    k &= (d < 3500) | (rng.random(d.shape) < .6)
    return x[k], z[k], y[k], wood[k], d[k], tone[k]


def trees(out, big, wide, built, H, lit):
    q = [places(lin(big), 4, X0, Z0, CELL, built, H, True), places(lin(wide), 1, BX0, BZ0, BSIDE / PX, built, H, False)]
    X, Z, Y, W, D, col = (np.concatenate([a[e] for a in q]) for e in range(6))
    n = len(X)
    r = np.where(W, rng.uniform(5.2, 7.6, n), rng.uniform(2.7, 4.6, n)) * np.where(D > 1300, np.where(W, 1.36, 1.12), 1)
    tall = np.where(W, rng.uniform(9, 17, n), rng.uniform(3.4, 6.5, n))
    print(f"trees: {n}, {int(W.sum())} of them in woods", flush=True)
    mat = out.mat("crown")
    trunk = out.mat("trunk")
    forms = [dome(q) for q in range(8)] + [dome(20 + q, 3, 7) for q in range(6)] + [dome(40 + q, 2, 5) for q in range(4)]
    which = np.where(D < 700, rng.integers(0, 8, n), np.where(D < 1300, 8 + rng.integers(0, 6, n), 14 + rng.integers(0, 4, n)))
    turn = rng.uniform(0, 2 * math.pi, n)
    tint = np.clip(srgb(np.clip(col * rng.uniform(1.0, 1.7, (n, 1)) * [1.5, 1.35, 1.25], .02, .3)), 0, 255)
    for f, (V, nn, I) in enumerate(forms):
        q = np.nonzero(which == f)[0]
        ca, sa = np.cos(turn[q])[:, None], np.sin(turn[q])[:, None]
        rr = r[q][:, None]
        P = np.stack([X[q][:, None] + (V[:, 0] * ca - V[:, 2] * sa) * rr, Y[q][:, None] + tall[q][:, None] * .62 + V[:, 1] * rr * 1.05, Z[q][:, None] + (V[:, 0] * sa + V[:, 2] * ca) * rr], -1)
        NN = np.stack([nn[:, 0] * ca - nn[:, 2] * sa, np.broadcast_to(nn[:, 1], (len(q), len(nn))), nn[:, 0] * sa + nn[:, 2] * ca], -1)
        uv = np.stack([np.arctan2(V[:, 2], V[:, 0]) / (2 * math.pi) * 3 + turn[q][:, None], V[:, 1] * .9 + np.zeros((len(q), 1))], -1) * (rr[..., None] / 4)
        idx = (I[None] + np.arange(len(q))[:, None, None] * len(V)).reshape(-1, 3)
        # the seam of the angle: leave it, the picture is clumps all over
        out.add(P.reshape(-1, 3), NN.reshape(-1, 3), uv.reshape(-1, 2), np.repeat(np.column_stack([tint[q], lit(X[q], Z[q], tall[q] * .5)]), len(V), 0), idx, np.full(len(idx), mat))
    # trunks for those one sees from near
    q = np.nonzero(D < 900)[0]
    a = np.arange(5) / 5 * 2 * math.pi
    ring = np.column_stack([np.cos(a), np.sin(a)])
    w = np.where(W[q], .32, .16)[:, None]
    lo, hi = Y[q] - .5, Y[q] + tall[q] * .62 + r[q] * .4
    P = np.concatenate([np.stack([X[q][:, None] + ring[:, 0] * w, np.repeat(lo[:, None], 5, 1), Z[q][:, None] + ring[:, 1] * w], -1),
                        np.stack([X[q][:, None] + ring[:, 0] * w * .7, np.repeat(hi[:, None], 5, 1), Z[q][:, None] + ring[:, 1] * w * .7], -1)], 1)
    I = np.array([[s_, (s_ + 1) % 5, 5 + s_] for s_ in range(5)] + [[(s_ + 1) % 5, 5 + (s_ + 1) % 5, 5 + s_] for s_ in range(5)])
    NN = np.tile(np.concatenate([np.column_stack([ring[:, 0], np.zeros(5), ring[:, 1]])] * 2), (len(q), 1))
    out.add(P.reshape(-1, 3), NN, np.zeros((len(q) * 10, 2)), np.tile([255, 255, 255, 40], (len(q) * 10, 1)), (I[None] + np.arange(len(q))[:, None, None] * 10).reshape(-1, 3), np.full(len(q) * 10, trunk))


# ------------------------------------------------------------------ lamps
def lamps(H):
    """street lamps beyond the map as points of light: every 38 m along the streets, on either side in turn (world x, y, z, candela, kelvin)"""
    import osmium
    rows = []
    kinds = {"motorway": 1.6, "trunk": 1.4, "primary": 1.3, "secondary": 1.2, "tertiary": 1.0, "residential": .8, "unclassified": .8, "motorway_link": 1.3, "living_street": .6}

    class R(osmium.SimpleHandler):
        def way(self, o):
            t = o.tags.get("highway")
            if t not in kinds or o.tags.get("tunnel") == "yes":
                return
            try:
                q = np.array([(p.lon, p.lat) for p in o.nodes])
            except Exception:  # noqa: BLE001
                return
            x, z = ll_to_xz(q[:, 0], q[:, 1])
            p = np.column_stack([x, z])
            if off_map(p[:, 0], p[:, 1]).min() > 9500 or not (off_map(p[:, 0], p[:, 1]) > 0).any():
                return
            seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
            s = np.concatenate([[0], np.cumsum(seg)])
            for k, a in enumerate(np.arange(12 + (o.id % 17), s[-1], 38.0)):
                i = min(int(np.searchsorted(s, a, "right")) - 1, len(seg) - 1)
                if seg[i] < .1:
                    continue
                t_ = (p[i + 1] - p[i]) / seg[i]
                w = p[i] + t_ * (a - s[i]) + np.array([t_[1], -t_[0]]) * (4.6 if (k + o.id) % 2 else -4.6)
                rows.append((w[0], w[1], kinds[t] * 1500, 4000 if (o.id * 7 + k) % 9 < 7 else 2700))

    R().apply_file(str(RAW / "osm/SanFrancisco.osm.pbf"), locations=True)
    a = np.array(rows)
    a = a[(off_map(a[:, 0], a[:, 1]) > 6)]
    y = H(a[:, 0], a[:, 1]) + 8.2
    (WORK / "stage").mkdir(parents=True, exist_ok=True)
    rows = [[round(float(v), 1) for v in (p[0] - ORIGIN[0], h, p[1] - ORIGIN[2])] + [int(p[2]), int(p[3])] for p, h in zip(a, y)]
    (WORK / "lamps.json").write_text(json.dumps(rows))
    print(f"lamps: {len(rows)}", flush=True)
    return Lamplight(a)


class Lamplight:
    """lux on the ground from the lamps, on a grid of 6 m: a lamp's light spread over some 14 m, and nothing of what stands between"""
    def __init__(self, a):
        from scipy.ndimage import gaussian_filter
        w, h = int((LAB[2] - LAB[0]) / 6), int((LAB[3] - LAB[1]) / 6)
        g = np.zeros((h, w), np.float32)
        i, j = ((a[:, 0] - LAB[0]) / 6).astype(int), ((a[:, 1] - LAB[1]) / 6).astype(int)
        k = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        np.add.at(g, (j[k], i[k]), (a[k, 2] * 3.4 / 36).astype(np.float32))      # lumens that go down, over a cell's square metres
        self.g = gaussian_filter(g, 1.6) * .6 + gaussian_filter(g, 4.5) * .4

    def __call__(self, x, z, up=0.0):
        """as the root of its share of 40 lux, in bytes; up: metres over the ground"""
        i, j = ((np.asarray(x) - LAB[0]) / 6).astype(int), ((np.asarray(z) - LAB[1]) / 6).astype(int)
        ok = (i >= 0) & (i < self.g.shape[1]) & (j >= 0) & (j < self.g.shape[0])
        e = np.where(ok, self.g[np.clip(j, 0, self.g.shape[0] - 1), np.clip(i, 0, self.g.shape[1] - 1)], 0) * np.exp(-np.maximum(up, 0) / 6.5)
        return np.clip(np.rint(np.sqrt(np.clip(e / 40, 0, 1)) * 255), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ all of it
def materials(names):
    out = []
    for n in names:
        m = dict(name=n, family="pbr", flags=[], base=[1, 1, 1], rough=1.0, metal=0, bump=1, emit=[0, 0, 0], p=[0] * 12)
        if n.startswith("land far"):
            m.update(color=str(WORK / f"stage/tex/back_{n.split()[-1]}.png"), family="photo")
        elif n.startswith("land"):
            m.update(color=str(WORK / f"stage/tex/photo_{n.split()[-1]}.png"), family="photo")
        elif n == "wall plain":
            m.update(base=[.8, .8, .79], rough=.95, family="photo")
        elif n.startswith("wall"):
            s = n.split()[1]
            m.update(color=str(WORK / f"stage/tex/wall_{s}_c.png"), detail=str(WORK / f"stage/tex/wall_{s}_d.png"), emissive=str(WORK / f"stage/tex/wall_{s}_{'l' if n.endswith('late') else 'e'}.png"), family="photo", flags=["lit"], emit=[26, 26, 26], when="night" if n.endswith("late") else [17.6, 23.4])
        elif n == "crown":
            m.update(color=str(WORK / "stage/tex/crown_c.png"), detail=str(WORK / "stage/tex/crown_d.png"), family="photo")
        else:
            m.update(base=[.13, .1, .08], family="photo")
        out.append(m)
    return out


def main():
    (WORK / "stage/tex").mkdir(parents=True, exist_ok=True)
    big, wide = photos()
    facades()
    H = Heights()
    out = Out()
    names = photo_names(out)
    lit = lamps(H)
    land(out, names, lit)
    built = buildings(out, names, H, lit)
    trees(out, big, wide, built, H, lit)
    meshes, inst = [], []
    at = 0
    with open(WORK / "stage/stage.bin", "wb") as f:
        def put(a):
            nonlocal at
            b = np.ascontiguousarray(a).tobytes()
            b += b"\0" * (-len(b) % 16)
            f.write(b)
            r = at
            at += len(b)
            return r

        for i, (p, n, u, c, ix, m) in enumerate(out.parts):
            meshes.append(dict(name=f"beyond {i}", verts=len(p), tris=len(ix), pos=put((p - ORIGIN).astype(np.float32)), nrm=put(n), uv=put(u), col=put(c), x=put(np.zeros(len(p), np.uint32)), idx=put(ix), mats=put(m)))
            inst.append(dict(mesh=i, m=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], x=0))
    (WORK / "stage/stage.json").write_text(json.dumps(dict(part="beyond@far", bin="stage.bin", meshes=meshes, instances=inst, materials=materials(out.names), textures=[], lights=[],
                                                           info=dict(part="beyond@far", finish="fine", version=1))))
    print(f"{sum(m['tris'] for m in meshes) / 1e6:.2f} M triangles", flush=True)
    r = subprocess.run(["node", "--max-old-space-size=16000", str(HERE / "items.mjs"), str(WORK / "stage")], cwd=HERE.parents[1], capture_output=True, text=True, env=dict(os.environ, SF_FINISH="fine"))
    print((r.stdout + r.stderr)[-600:], flush=True)
    if not r.returncode:
        (SF / "engine/parts/beyond@far/lamps.json").write_text((WORK / "lamps.json").read_text())
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
