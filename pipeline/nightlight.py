"""Light of the night on the ground: public/data/lampmap.png, 1 m per pixel over the core.

  python nightlight.py          after streets.py lamps, the buildings, items_fixtures.py and the trees

Street lamps with buildings, hills and the crowns of the trees in the way, plus what belongs to the houses: porch lamps, flood lights,
lit windows and the light that falls out of shops. RGB is the square root of lux / 32. Alpha tells the shader how much of it comes from the houses:
255 none, 55 all of it; that part doesn't climb the walls. Row 0 is the north edge.
"""
import json
from types import SimpleNamespace

import numba as nb
import numpy as np

from common import CORE, OUT, WORK
from heightfield import H
from items_place import HOMES, SHOPS, fronts
from streets_base import in_core, log, masks, rnd
from streets_lamps import COLOR, FULL, LENS, lens_rows
from streets_trees import CLASS

W, HH = int(CORE[2] - CORE[0]), int(CORE[3] - CORE[1])
#              candela, linear colour, 1 = only downwards
LAMPS = {"porch_lamp": (85, (1.0, .70, .40), 0), "flood_light": (260, (1.0, .92, .82), 1), "barn_lamp": (150, (1.0, .74, .45), 1),
         "string_lights": (55, (1.0, .62, .30), 0), "vending_machine": (60, (.85, .95, 1.0), 0), "patio_heater": (30, (1.0, .45, .16), 0)}


def rows(folder):
    for f in sorted((OUT / folder).glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        yield i * 256.0, j * 256.0, json.loads(f.read_text())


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
    L[in_core(L[:, [0, 2]])][:, :4].astype("<f4").tofile(OUT / "lamps.bin")
    globe = np.array([1 if h < 7 or c == 3 else 0 for h, c in L[:, [6, 3]]], np.int64)

    S = []
    fx = json.loads((WORK / "fixtures.json").read_text())
    for t, rr in fx.items():
        x0, z0 = (int(v) * 256.0 for v in t.split("_"))
        for r in rr:
            if r[0] in LAMPS:
                cd, c, shape = LAMPS[r[0]]
                n = np.sin(r[5]), np.cos(r[5])
                S.append((r[2] + x0 + n[0] * .25, r[3], r[4] + z0 + n[1] * .25, *n, cd * (.6 + .8 * rnd("cd", r[2], r[4])), *c, shape))
    shops = homes = 0
    for x0, z0, d in rows("buildings"):
        for b in d["buildings"]:
            shop, home = b["use"] in SHOPS, b["use"] in HOMES
            if not (shop or home):
                continue
            warm = rnd("warm", b["id"])
            c = (1.0, .74 + .18 * warm, .47 + .33 * warm) if shop else (1.0, .62 + .16 * warm, .30 + .2 * warm)
            for q, (a, _, u, n, length, ya, yb, dist) in enumerate(fronts(b, np.array([x0, z0]))):
                if shop and rnd("open", b["id"], q) < .8:
                    k = max(1, int(length * .8 / 1.5))
                    cd, shops = 25 + 95 * rnd("bright", b["id"], q) ** 1.6, shops + 1
                    for m in range(k):
                        t = .1 + .8 * (m + .5) / k
                        p = a + u * length * t + n * .2
                        S.append((p[0], ya + (yb - ya) * t + 1.5, p[1], *n, cd, *c, 2))
                elif home:
                    for m in range(int(length // 3)):
                        if rnd("room", b["id"], q, m) < .4:
                            t = (m + .5) * 3 / length
                            p = a + u * length * t + n * .2
                            S.append((p[0], ya + (yb - ya) * t + 2.6, p[1], *n, 8 + 14 * rnd("rb", b["id"], q, m), *c, 2))
                            homes += 1
    S = np.array(S, float)
    log("lamp heads", len(L), "trees", len(trees), "house lights", len(S), {"shop fronts": shops, "windows": homes})

    gx, gz = np.meshgrid(np.arange(W) + CORE[0] + .5, np.arange(HH) + CORE[1] + .5)
    y = H.sample(gx, gz).astype(np.float32)
    m = masks()
    j, i = m.ij(gx, gz)
    b, road = (m.bld[j, i] > 0), m.road[j, i] > 0
    lo, hi = np.full((HH, W), 1e6, np.float32), np.full((HH, W), -1e6, np.float32)
    crowns(np.array(trees, float), y, lo, hi)
    for A in (L, S):
        A[:, 0] -= CORE[0]
        A[:, 2] -= CORE[1]
    E, F = np.zeros((HH, W, 3), np.float32), np.zeros((HH, W, 3), np.float32)
    street(L, COLOR, globe, y, b.astype(np.uint8), lo, hi, E)
    houses(S, y, b.astype(np.uint8), F)
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    lum = lambda a: a @ np.array([.2126, .7152, .0722])  # noqa: E731
    walk = ~b & ~road
    for name, k in (("road", road), ("elsewhere", walk)):
        log(name, "lux 5 25 50 75 95 99:", np.percentile(lum(E + F)[k], [5, 25, 50, 75, 95, 99]).round(1), "from houses:", np.percentile(lum(F)[k], [50, 95, 99]).round(1))
    # a little light reaches into the cells of the houses, so that the lookup at a wall isn't black
    wt = gaussian_filter((~b).astype(np.float32), 1.0)
    for A in (E, F):
        for c in range(3):
            A[..., c] = np.where(b, np.where(wt > .05, gaussian_filter(np.where(b, 0, A[..., c]), 1.0) / np.maximum(wt, 1e-3), 0), A[..., c])
    px = np.sqrt(np.clip((E + F) / FULL, 0, 1)) * 255
    share = lum(F) / np.maximum(lum(E + F), 1e-3)
    px = np.dstack([px, 255 - 200 * np.clip(share, 0, 1)])
    Image.fromarray(np.rint(px[::-1]).astype(np.uint8), "RGBA").save(OUT / "lampmap.png")
    np.save(WORK / "streets/lux.npy", lum(E + F).astype(np.float16))
    log("lampmap.png", (OUT / "lampmap.png").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
