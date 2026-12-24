"""Light of the night on the ground: public/data/lampmap.png, 1 m per pixel over the core.

  python nightlight.py          after streets.py lamps, buildings_doors.py, items_fixtures.py and the trees

Street lamps with buildings, hills and the crowns of the trees in the way, plus what belongs to the houses: porch lamps, flood lights,
lit windows and the light that falls out of shops. RGB is the square root of lux / 32. Alpha tells the shader how much of it comes from the houses:
128 none, up to 255 for shops, down to 0 for porches and windows, whichever gives more; that part doesn't climb the walls, and the light of the shops goes
with the hour (Env.shops). Row 0 is the north edge.

The corners' alpha says which kind of map it is: 255 without shops, 128 with them and the plain square root, 64 (now) with the top bent upward: a colour q stands for
32 q^2 (1 + 5 q^8) lux, 192 at most, and below 10 lux nearly the plain root (BENT, cityLight.ts). WORK/landmark_light.npz, if it is there, holds what the landmarks' own lamps throw on
the ground (blender/landmarks/groundlight.py): canopies, porches, floodlights. It counts as light of the houses. All other light stays below 64 lux (SOFT): lamps that stand close together, or
a cell right under a door lamp, would be brighter than any street is. Except the rows of WORK/fixtures.json named in BRIGHT (the lamps under the roof of a
filling station), added after that like the landmarks' light: there it is brighter than anywhere on the block. The ground under a roof on posts is open
ground here, not a house, so that light falls on it.

The shops are those of WORK/shops.json, each with the brightness, colour and hours that the game gives it (src/buildings/shopLight.ts). There is one map
for all hours: a shop counts for as much of the evening from seven to eleven as it is open.
"""
import json
import os
from types import SimpleNamespace

import numba as nb
import numpy as np
import shapely

from common import CORE, OUT, WORK
from heightfield import H
from items_place import HOMES, fronts
from streets_base import in_core, log, masks, rnd
from streets_lamps import COLOR, FULL, LENS, lens_rows
from streets_trees import CLASS

BENT = lambda q: q ** 2 * (1 + 5 * q ** 8)  # noqa: E731
SOFT = 45.0, 64.0           # lux of street lamps, doors, windows and shops: as it comes up to here, never above this
soft = lambda x: np.where(x < SOFT[0], x, SOFT[1] - (SOFT[1] - SOFT[0]) * np.exp(-np.maximum(x - SOFT[0], 0) / (SOFT[1] - SOFT[0])))  # noqa: E731
W, HH = int(CORE[2] - CORE[0]), int(CORE[3] - CORE[1])
#              candela, linear colour, 1 = only downwards
LAMPS = {"porch_lamp": (85, (1.0, .70, .40), 0), "flood_light": (260, (1.0, .92, .82), 1), "barn_lamp": (150, (1.0, .74, .45), 1),
         "string_lights": (55, (1.0, .62, .30), 0), "vending_machine": (60, (.85, .95, 1.0), 0), "patio_heater": (30, (1.0, .45, .16), 0),
         "light_block_lamp": (25, (1.0, .74, .46), 0)}                                  # a lit face of Union Square's light blocks (items_squares.lamps)

SHOP = 4.5                                                   # NIGHT.shop in src/core/accents.ts; 0.01 there is one candela per square metre
EVENING = np.arange(19, 23.1, .25)
# lamps of WORK/fixtures.json whose light is not softened (SOFT), since where they stand is the brightest place of the block: candela, linear colour, shape as in LAMPS
BRIGHT = {"canopy_lamp": (3500, (1.0, .96, .9), 1)}   # under the roof of a filling station, one for each canopy_light (items_courts.stations): some 200 lux on the forecourt


def shop_light(byte, t):
    """What a white wall in the shop sends back at the hours t (12 to 36), scene units, and its colour: the sums of shopLight.ts and roomLamps."""
    X, Y, Z, V = (byte * f % 1 for f in (.618034, .754878, .56984, .819173))
    k = min(10, byte // 23)
    dim, cool = k in (3, 8), k in (0, 4, 7)
    close = 25.6 + .5 * X if k == 8 else 21.8 + 1.8 * X if k in (3, 4, 7) else 18.5 + 3 * X if k == 2 else 18.6 + 2.6 * X * X
    is_open = np.where((t < close) | (t > (39 if k == 8 else 31.5) + 2 * Y), 1.0, .03 if Z >= .88 else .006 if Z >= .7 else 0.0)
    if k == 10:
        is_open = np.full(len(t), .02 if Z >= .88 else 0.0)
    a, b = ((1, .9, .74), (.94, .98, 1)) if cool else ((1, .63, .34), (1, .74, .48)) if dim else ((1, .7, .42), (1, .86, .68))
    return .8 * is_open * (.06 if dim else .12 if cool else .13) * 2 ** (-1.3 * (Z * 7 % 1)) * SHOP, tuple(p + (q - p) * V for p, q in zip(a, b))


def shop_rows():
    """Rows for `houses`, one for each metre and a half of glass."""
    out, lit = [], 0
    for r in (r for t in json.loads((WORK / "shops.json").read_text()).values() for r in t):
        x0, z0, x1, z1, _, lo, hi = r[2:9]
        light, c = shop_light(int(r[14]), EVENING)
        w, e = np.hypot(x1 - x0, z1 - z0), light.mean()
        if e < .004 or w < .5:
            continue
        # things in a shop are about half as bright as a white wall
        k, n = max(1, round(w / 1.5)), ((z1 - z0) / w, -(x1 - x0) / w)
        cd, lit = 100 * e * .5 * (hi - lo) * w / k, lit + 1
        for m in range(k):
            t = (m + .5) / k
            out.append((x0 + (x1 - x0) * t + n[0] * .2, (lo + hi) / 2, z0 + (z1 - z0) * t + n[1] * .2, *n, cd, *c, 2))
    return out, lit


def rows(folder):
    for f in sorted((OUT / folder).glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        yield i * 256.0, j * 256.0, json.loads(f.read_text())


def under_roofs():
    """Cells of the map under a roof on posts (all its parts hang, building.ts `raised`): open ground, not a house, for the light."""
    out = np.zeros((HH, W), bool)
    for x0, z0, d in rows("buildings"):
        for b in d["buildings"]:
            if not all(p["y0"] > b["base"] + .5 for p in b["parts"]):
                continue
            for p in b["parts"]:
                g = shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + [x0 - CORE[0], z0 - CORE[1]])
                i0, j0, i1, j1 = (int(np.floor(v)) for v in g.bounds)
                i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1 + 1, W), min(j1 + 1, HH)
                if i0 >= i1 or j0 >= j1:
                    continue
                gi, gj = np.meshgrid(np.arange(i0, i1) + .5, np.arange(j0, j1) + .5)
                out[j0:j1, i0:i1] |= shapely.contains_xy(g, gi, gj)
    return out


def save(path, write):
    """Writes beside the file and changes its name: it may be a link to somebody else's, and nobody reads half of it."""
    new = path.with_name(path.name + ".new")
    with open(new, "wb") as f:
        write(f)
    os.replace(new, path)


@nb.njit(cache=True)
def crowns(T, y, lo, hi):
    """Lower and upper side of the leaves above each square metre, as heights."""
    h, w = y.shape
    for n in range(len(T)):
        x, yb, z, height, r = T[n]
        ry, yc = height * .33, yb + height * .64
        for j in range(max(0, int(z - r)), min(h, int(z + r) + 1)):
            for i in range(max(0, int(x - r)), min(w, int(x + r) + 1)):
                d2 = ((i + .5 - x) ** 2 + (j + .5 - z) ** 2) / (r * r)
                if d2 < 1:
                    s = ry * np.sqrt(1 - d2)
                    lo[j, i] = min(lo[j, i], yc - s)
                    hi[j, i] = max(hi[j, i], yc + s)


@nb.njit(parallel=True, cache=True)
def street(L, col, globe, y, b, lo, hi, out):
    h, w = y.shape
    band = 128
    for part in range(2):                                    # bands far enough apart not to write to the same row
        for bn in nb.prange((h // band + 2) // 2 + 1):
            z0, z1 = (bn * 2 + part) * band, (bn * 2 + part + 1) * band
            for n in range(len(L)):
                x, yy, z, c, lm, hd = L[n, 0], L[n, 1], L[n, 2], int(L[n, 3]), L[n, 4], L[n, 5]
                if not (z0 <= z < z1):
                    continue
                R = 26 if globe[n] else 34
                i0, j0 = int(x), int(z)
                ax, az, fx, fz = np.cos(hd), -np.sin(hd), np.sin(hd), np.cos(hd)
                for j in range(max(0, j0 - R), min(h, j0 + R + 1)):
                    for i in range(max(0, i0 - R), min(w, i0 + R + 1)):
                        if b[j, i]:
                            continue
                        dx, dz = i + .5 - x, j + .5 - z
                        d2, up = dx * dx + dz * dz, yy - y[j, i]
                        if d2 > R * R or up < 1.0:
                            continue
                        r2 = d2 + up * up
                        if globe[n]:
                            inten = lm * 1000 / (4 * np.pi) * 1.25
                        else:
                            u, v = abs(dx * ax + dz * az) / up, (dx * fx + dz * fz) / up
                            t = np.sqrt((u / 2.3) ** 2 + ((v - .35) / (1.25 if v > .35 else .9)) ** 2)
                            inten = lm * 1000 / np.pi * .62 * np.exp(-(t ** 2.4) * .75) * (1 + .9 * min(u, 1.8))
                        e = inten * up / (r2 * np.sqrt(r2))
                        if e < .03:
                            continue
                        steps = int(np.sqrt(d2)) + 1
                        leaf, seg = 0.0, np.sqrt(r2) / steps
                        for s in range(steps):
                            f = (s + .5) / steps
                            ii, jj = int(x + dx * f), int(z + dz * f)
                            if 0 <= ii < w and 0 <= jj < h:
                                if b[jj, ii]:
                                    leaf = 1e9
                                    break
                                p = yy - up * f
                                if lo[jj, ii] < p < hi[jj, ii]:
                                    leaf += seg
                        if leaf > 20:
                            continue
                        e *= np.exp(-.42 * leaf) * (1 - (d2 / (R * R)) ** 2)
                        for k in range(3):
                            out[j, i, k] += e * col[c, k]


@nb.njit(cache=True)
def houses(S, y, b, out):
    """S: x, y, z, nx, nz, candela, r, g, b, shape (0 all round, 1 downwards, 2 a lit window)."""
    h, w = y.shape
    for n in range(len(S)):
        x, yy, z, nx, nz, cd, kind = S[n, 0], S[n, 1], S[n, 2], S[n, 3], S[n, 4], S[n, 5], S[n, 9]
        R = 10
        i0, j0 = int(x), int(z)
        for j in range(max(0, j0 - R), min(h, j0 + R + 1)):
            for i in range(max(0, i0 - R), min(w, i0 + R + 1)):
                if b[j, i]:
                    continue
                e = 0.0
                for q in range(4):                            # a pixel is large next to a doorstep
                    dx, dz = i + .25 + .5 * (q & 1) - x, j + .25 + .5 * (q >> 1) - z
                    d2, up = dx * dx + dz * dz, max(yy - y[j, i], .8)
                    front = dx * nx + dz * nz
                    if d2 > R * R or front < 0:
                        continue
                    r2 = d2 + up * up
                    r = np.sqrt(r2)
                    lobe = front / r if kind == 2 else up / r if kind == 1 else 1.0
                    e += .25 * cd * lobe * up / (r2 * r) * (1 - (d2 / (R * R)) ** 2)
                if e > .02:
                    for k in range(3):
                        out[j, i, k] += e * S[n, 6 + k]


def main():
    lamp, trees = {}, []
    for x0, z0, d in rows("props"):
        for k, v in d.items():
            if k in LENS:
                lamp.setdefault(k, []).extend((r[0] + x0, r[1], r[2] + z0, *r[3:6]) for r in v)
            if k in CLASS and k != "tree_young":
                height, wide = CLASS[k][:2]
                trees += [(r[0] + x0 - CORE[0], r[1], r[2] + z0 - CORE[1], height * r[4], wide * r[4] / 2) for r in v]
    L = lens_rows(SimpleNamespace(rows=lamp))
    L = L[in_core(L[:, [0, 2]], 40)]
    save(OUT / "lamps.bin", lambda f: f.write(L[in_core(L[:, [0, 2]])][:, :4].astype("<f4").tobytes()))
    globe = np.array([1 if h < 7 or c == 3 else 0 for h, c in L[:, [6, 3]]], np.int64)

    S, C = [], []
    fx = json.loads((WORK / "fixtures.json").read_text())
    for t, rr in fx.items():
        x0, z0 = (int(v) * 256.0 for v in t.split("_"))
        for r in rr:
            if r[0] in LAMPS:
                cd, c, shape = LAMPS[r[0]]
                n = np.sin(r[5]), np.cos(r[5])
                S.append((r[2] + x0 + n[0] * .25, r[3], r[4] + z0 + n[1] * .25, *n, cd * (.6 + .8 * rnd("cd", r[2], r[4])), *c, shape))
            elif r[0] in BRIGHT:
                cd, c, shape = BRIGHT[r[0]]
                C.append((r[2] + x0, r[3], r[4] + z0, 0.0, 0.0, cd, *c, shape))
    shop, shops = shop_rows()
    homes = 0
    for x0, z0, d in rows("buildings"):
        for b in d["buildings"]:
            if b["use"] not in HOMES:
                continue
            warm = rnd("warm", b["id"])
            c = (1.0, .62 + .16 * warm, .30 + .2 * warm)
            for q, (a, _, u, n, length, ya, yb, dist) in enumerate(fronts(b, np.array([x0, z0]))):
                for m in range(int(length // 3)):
                    if rnd("room", b["id"], q, m) < .4:
                        t = (m + .5) * 3 / length
                        p = a + u * length * t + n * .2
                        S.append((p[0], ya + (yb - ya) * t + 2.6, p[1], *n, 8 + 14 * rnd("rb", b["id"], q, m), *c, 2))
                        homes += 1
    S, shop, C = np.array(S, float), np.array(shop, float), np.array(C, float).reshape(-1, 10)
    log("lamp heads", len(L), "trees", len(trees), "house lights", len(S) + len(shop), {"shop fronts": shops, "windows": homes})

    gx, gz = np.meshgrid(np.arange(W) + CORE[0] + .5, np.arange(HH) + CORE[1] + .5)
    y = H.sample(gx, gz).astype(np.float32)
    m = masks()
    j, i = m.ij(gx, gz)
    roofs = under_roofs()
    b, road = (m.bld[j, i] > 0) & ~roofs, m.road[j, i] > 0
    log("under roofs on posts:", int(roofs.sum()), "square metres are ground for the light;", len(C), "lamps under them")
    lo, hi = np.full((HH, W), 1e6, np.float32), np.full((HH, W), -1e6, np.float32)
    crowns(np.array(trees, float), y, lo, hi)
    for A in (L, S, shop, C):
        A[:, 0] -= CORE[0]
        A[:, 2] -= CORE[1]
    E, F, G = (np.zeros((HH, W, 3), np.float32) for _ in range(3))
    street(L, COLOR, globe, y, b.astype(np.uint8), lo, hi, E)
    houses(S, y, b.astype(np.uint8), F)
    houses(shop, y, b.astype(np.uint8), G)
    top = np.maximum((E + F + G).max(2), 1e-3)
    log("bent below 64 lux:", int((top > SOFT[0]).sum()), "square metres, brightest", top.max().round())
    k = (soft(top) / top)[..., None]
    for A in (E, F, G):
        A *= k
    if len(C):
        K = np.zeros((HH, W, 3), np.float32)
        houses(C, y, b.astype(np.uint8), K)
        F += K
        log("under roofs on posts: brightest", (K @ np.array([.2126, .7152, .0722])).max().round(), "lux")
    if (WORK / "landmark_light.npz").exists():
        z = np.load(WORK / "landmark_light.npz")
        c = z["cell"] - [int(CORE[0]), int(CORE[1])]
        k = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < HH)
        c, lux = c[k], z["lux"][k]
        np.add.at(F, (c[:, 1], c[:, 0]), lux * ~b[c[:, 1], c[:, 0]][:, None])
        log("landmarks:", len(c), "square metres, brightest", lux.max().round())
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    lum = lambda a: a @ np.array([.2126, .7152, .0722])  # noqa: E731
    walk = ~b & ~road
    for name, k in (("road", road), ("elsewhere", walk)):
        log(name, "lux 5 25 50 75 95 99:", np.percentile(lum(E + F + G)[k], [5, 25, 50, 75, 95, 99]).round(1), "from homes:", np.percentile(lum(F)[k], [50, 95, 99]).round(1),
            "from shops:", np.percentile(lum(G)[k], [50, 95, 99]).round(1))
    # a little light reaches into the cells of the houses, so that the lookup at a wall isn't black
    wt = gaussian_filter((~b).astype(np.float32), 1.0)
    for A in (E, F, G):
        for c in range(3):
            A[..., c] = np.where(b, np.where(wt > .05, gaussian_filter(np.where(b, 0, A[..., c]), 1.0) / np.maximum(wt, 1e-3), 0), A[..., c])
    e = E + F + G
    f, g, all_ = lum(F), lum(G), np.maximum(lum(e), 1e-3)
    a = 128 + np.where(g > f, 127 * g, -128 * f) / all_
    a[[0, 0, -1, -1], [0, -1, 0, -1]] = 64
    v = e / FULL
    v /= np.maximum(v.max(2, keepdims=True) / 6, 1)      # too bright a spot keeps its colour
    q = np.linspace(0, 1, 4097)
    px = np.dstack([np.interp(v, BENT(q), q) * 255, np.clip(a, 0, 255)])
    save(OUT / "lampmap.png", lambda f: Image.fromarray(np.rint(px[::-1]).astype(np.uint8), "RGBA").save(f, "PNG"))
    save(WORK / "streets/lux.npy", lambda f: np.save(f, lum(e).astype(np.float16)))
    log("lampmap.png", (OUT / "lampmap.png").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
