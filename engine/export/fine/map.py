"""The ground map: a picture that tells the `ground` surface program what the eye can't get from the scans alone, row 0 at the south edge,
linear. Either over ring A (the block and 25 m round it, 4096 x 4096, about 8 cm a pixel), or over one city tile of 256 m (4096 x 4096,
6.25 cm a pixel, worked out over the tile and 16 m round it, so that neighbours agree at the seam):

  r  tyre polish: the two wheel paths of every lane, where tyres have worn the asphalt smooth and lighter
  g  oil: the drip line down the middle of a lane, darker where cars wait at stop lines, spots in the middle of parking bays
  b  grime: dirt, leaves and grit that gather along the kerbs and in the corners; on the water how far the shore is, sqrt(metres / 16)
  a  hollow: how far the surface lies below the level water stands at when it can't run off, 0.1 mm a step (0..25.5 mm): puddles fill from it

From roadwear.py's wear strips (uv.x = metres from the middle of the lane, + 16 in parking lanes; colour = age, nearness to a stop line, seed, fade;
its `bays` strips over the car parks' bays the same, uv.y 5.7 a bay + 2.85 + 0.55 x metres from its middle towards the head)
and from the heights of the rebuilt ground. Its noise hangs on the world (a pixel's noise is the same in every picture that holds it).

For a tile also the heights for whoever walks (--bin): 1024 x 1024 cells of 25 cm over the tile, row 0 at the south edge, f32 heights (world y of
the highest flat ground in the cell's middle, bridges' decks and walls' tops left out, NaN where there is none: in buildings), then u8 kinds (0 other ground, 1 road, 2 kerb top, 3 walk,
4 water: the bay, lakes and ponds, where nobody stands; the shore is where the land, a pier or a quay ends, 255 none).

  python map.py <out.png> [fine dir] [--tile i,j [--bin ground.bin] [--pak ground.pak]]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numba
import numpy as np
import shapely
from PIL import Image
from scipy import ndimage

from tiles import R7, TILE, sfm

# ring A's map; a city tile's map instead: (702 + 256 i, 2007 + 256 j, 256) with 4096 pixels and a margin of 16 m worked out round it
X0, Z0, SIZE, N = 670.0, 1975.0, 320.0, 4096
PX = SIZE / N
CORE, MARGIN = 0, 0                    # the picture is img[MARGIN:MARGIN + CORE] of the N x N worked out (ring A: all of it)
GRID0 = (X0, Z0)                       # where pixel (0, 0) of the world's pixel grid lies: the noise hangs on it
CITY0, CITY = (702.0, 2007.0), 256.0   # city tile (i, j) covers x 702 + 256 i .. + 256, z 2007 + 256 j .. + 256


def use_tile(i, j, margin=16.0, px=CITY / 4096):
    """Work over city tile (i, j) instead of ring A, at `px` metres a pixel (a divisor of 25 cm)."""
    global X0, Z0, SIZE, N, PX, CORE, MARGIN, GRID0
    PX = px
    MARGIN = int(round(margin / PX))
    CORE = int(round(CITY / PX))
    N = CORE + 2 * MARGIN
    X0, Z0 = CITY0[0] + CITY * i - MARGIN * PX, CITY0[1] + CITY * j - MARGIN * PX
    SIZE = N * PX
    GRID0 = CITY0


@numba.njit(cache=True)
def _raster(T, A, img, cov, N, x0, z0, px, mode):
    """Plan triangles T (m, 3, 2) world xz with attributes A (m, 3, k) into img (N, N, k). mode 0: last wins, 1: keep the highest A[..., 0]."""
    for t in range(T.shape[0]):
        xa, za = (T[t, 0, 0] - x0) / px - 0.5, (T[t, 0, 1] - z0) / px - 0.5
        xb, zb = (T[t, 1, 0] - x0) / px - 0.5, (T[t, 1, 1] - z0) / px - 0.5
        xc, zc = (T[t, 2, 0] - x0) / px - 0.5, (T[t, 2, 1] - z0) / px - 0.5
        i0, i1 = max(int(np.floor(min(xa, xb, xc))), 0), min(int(np.ceil(max(xa, xb, xc))), N - 1)
        j0, j1 = max(int(np.floor(min(za, zb, zc))), 0), min(int(np.ceil(max(za, zb, zc))), N - 1)
        d = (xb - xa) * (zc - za) - (xc - xa) * (zb - za)
        if abs(d) < 1e-12:
            continue
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                l1 = ((xb - i) * (zc - j) - (xc - i) * (zb - j)) / d
                l2 = ((xc - i) * (za - j) - (xa - i) * (zc - j)) / d
                l3 = 1.0 - l1 - l2
                if l1 < -1e-6 or l2 < -1e-6 or l3 < -1e-6:
                    continue
                if mode == 1:
                    v = l1 * A[t, 0, 0] + l2 * A[t, 1, 0] + l3 * A[t, 2, 0]
                    if cov[j, i] and v <= img[j, i, 0]:
                        continue
                for k in range(A.shape[2]):
                    img[j, i, k] = l1 * A[t, 0, k] + l2 * A[t, 1, k] + l3 * A[t, 2, k]
                cov[j, i] = True


@numba.njit(cache=True)
def _flood(z, own, wall, big):
    """How high water stands on `own` (N x N): what skimage's reconstruction by erosion makes of the seed `compute` gives it (z where own
    pixels lie at the picture's edge or next to a pixel that is neither own nor wall, `big` elsewhere) under the mask (z on own, `big` on
    walls, -big elsewhere), the same to the bit on own pixels, by priority flood (Barnes, Lehman and Mulla 2014: a heap, and a plain queue for
    the pixels that lie no higher than the level that reached them), in a tenth of the time. Pixels that are not own keep `big`."""
    n0, n1 = z.shape
    fill = np.full((n0, n1), big)
    done = np.zeros((n0, n1), np.bool_)
    cap = 0
    for j in range(n0):
        for i in range(n1):
            if own[j, i]:
                cap += 1
    hk = np.empty(cap, np.float64)
    hi = np.empty(cap, np.int64)
    q = np.empty(cap, np.int64)
    hn = 0
    qh = 0
    qt = 0
    for j in range(n0):
        for i in range(n1):
            if not own[j, i]:
                continue
            s = j == 0 or i == 0 or j == n0 - 1 or i == n1 - 1
            if not s:
                for dj in range(-1, 2):
                    for di in range(-1, 2):
                        if not own[j + dj, i + di] and not wall[j + dj, i + di]:
                            s = True
            if not s:
                continue
            fill[j, i] = z[j, i]
            done[j, i] = True
            # push
            k = hn
            hn += 1
            v = z[j, i]
            while k > 0:
                p = (k - 1) >> 1
                if hk[p] <= v:
                    break
                hk[k] = hk[p]
                hi[k] = hi[p]
                k = p
            hk[k] = v
            hi[k] = j * n1 + i
    while qh < qt or hn > 0:
        if qh < qt:
            c = q[qh]
            qh += 1
            cj, ci = c // n1, c % n1
            lev = fill[cj, ci]
        else:
            c = hi[0]
            lev = hk[0]
            hn -= 1
            # pop: the last one sinks from the top
            lv, li = hk[hn], hi[hn]
            k = 0
            while True:
                a = 2 * k + 1
                if a >= hn:
                    break
                if a + 1 < hn and hk[a + 1] < hk[a]:
                    a += 1
                if hk[a] >= lv:
                    break
                hk[k] = hk[a]
                hi[k] = hi[a]
                k = a
            hk[k] = lv
            hi[k] = li
            cj, ci = c // n1, c % n1
        for dj in range(-1, 2):
            jj = cj + dj
            if jj < 0 or jj >= n0:
                continue
            for di in range(-1, 2):
                ii = ci + di
                if ii < 0 or ii >= n1 or done[jj, ii] or not own[jj, ii]:
                    continue
                done[jj, ii] = True
                v = z[jj, ii]
                if v <= lev:
                    fill[jj, ii] = lev
                    q[qt] = jj * n1 + ii
                    qt += 1
                else:
                    fill[jj, ii] = v
                    k = hn
                    hn += 1
                    while k > 0:
                        p = (k - 1) >> 1
                        if hk[p] <= v:
                            break
                        hk[k] = hk[p]
                        hi[k] = hi[p]
                        k = p
                    hk[k] = v
                    hi[k] = jj * n1 + ii
    return fill


def raster(T, A, mode=0):
    img = np.zeros((N, N, A.shape[2]), np.float32)
    cov = np.zeros((N, N), np.bool_)
    _raster(np.ascontiguousarray(T, np.float64), np.ascontiguousarray(A, np.float64), img, cov, N, X0, Z0, PX, mode)
    return img, cov


def _hash01(gi, gj, seed):
    """White noise 0..1 of the world's pixel (gi, gj): splitmix64 of the pair."""
    h = (gi.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (gj.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed * 0x165667B19E3779F9 % 2**64)
    h ^= h >> np.uint64(30); h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27); h *= np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    return ((h >> np.uint64(40)).astype(np.float32) + 0.5) / np.float32(2 ** 24)


@numba.njit(cache=True)
def _hash_grid(g0i, g0j, n, mix):
    """_hash01 over the n x n world's pixels from (g0i, g0j) on, `mix` the seed's part: the same numbers, without the arrays between."""
    out = np.empty((n, n), np.float32)
    A, B = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F)
    M1, M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
    for j in range(n):
        hj = np.uint64(g0j + j) * B
        for i in range(n):
            h = (np.uint64(g0i + i) * A) ^ hj ^ mix
            h ^= h >> np.uint64(30)
            h *= M1
            h ^= h >> np.uint64(27)
            h *= M2
            h ^= h >> np.uint64(31)
            out[j, i] = (np.float32(h >> np.uint64(40)) + np.float32(0.5)) / np.float32(16777216.0)
    return out


def _gauss(a, s, mode=None):
    """ndimage.gaussian_filter(a, s, mode=mode) of a float32 picture, by FFT where the kernel is long (s over 6 pixels), the same to a unit
    in float32's last place in a fraction of the time. mode None: the edge doesn't matter (only the middle is kept, which the kernel's reach
    of 4 s never takes past the edge)."""
    if s <= 6.0:
        return ndimage.gaussian_filter(a, s, mode=mode or "nearest")
    import scipy.fft as sf
    r = int(4.0 * s + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 / (s * s) * x ** 2)
    k /= k.sum()
    p = a.astype(np.float64)
    if mode is not None:
        p = np.pad(p, r, mode={"nearest": "edge", "reflect": "symmetric"}[mode])
    M0, M1 = sf.next_fast_len(p.shape[0], real=True), sf.next_fast_len(p.shape[1], real=True)
    k0, k1 = np.zeros(M0), np.zeros(M1)
    k0[:r + 1], k0[M0 - r:] = k[r:], k[:r]
    k1[:r + 1], k1[M1 - r:] = k[r:], k[:r]
    F = sf.rfft2(p, s=(M0, M1))
    F *= sf.fft(k0)[:, None]
    F *= sf.rfft(k1)[None, :]
    b = sf.irfft2(F, s=(M0, M1))
    o = r if mode is not None else 0
    return b[o:o + a.shape[0], o:o + a.shape[1]].astype(a.dtype)


@numba.njit(cache=True)
def _near(src, R):
    """Distance in pixels from each pixel to the nearest of `src` (exactly as distance_transform_edt(~src) gives it) where that is no more
    than R, inf elsewhere."""
    n0, n1 = src.shape
    d2 = np.full((n0, n1), np.inf)
    for j in range(n0):
        for i in range(n1):
            if not src[j, i]:
                continue
            for dj in range(max(-R, -j), min(R, n0 - 1 - j) + 1):
                for di in range(max(-R, -i), min(R, n1 - 1 - i) + 1):
                    q = float(dj * dj + di * di)
                    if q < d2[j + dj, i + di]:
                        d2[j + dj, i + di] = q
    out = np.empty((n0, n1))
    for j in range(n0):
        for i in range(n1):
            out[j, i] = np.sqrt(d2[j, i]) if d2[j, i] <= R * R else np.inf
    return out


def noise(metres, seed):
    """Smooth noise 0..1 with features of about `metres` (a gaussian of that sigma over white noise per pixel of the world's grid): the same
    value at the same place in every picture, whatever part of the world it covers."""
    s = metres / PX
    pad = int(4 * s + 0.5) + 2
    o = np.rint(np.array([X0 - GRID0[0], Z0 - GRID0[1]]) / PX).astype(np.int64)
    gi = np.arange(-pad, N + pad, dtype=np.int64) + o[0]
    gj = np.arange(-pad, N + pad, dtype=np.int64) + o[1]
    w = _hash_grid(int(gi[0]) + (1 << 20), int(gj[0]) + (1 << 20), len(gi), np.uint64(seed * 0x165667B19E3779F9 % 2**64))
    a = _gauss(w, s)[pad:pad + N, pad:pad + N]
    d = np.zeros(2 * pad + 1); d[pad] = 1
    k = ndimage.gaussian_filter1d(d, s, mode="constant")
    std = np.sqrt(1 / 12) * float((k ** 2).sum())                  # the 2-d kernel is k x k: its norm is |k|^2
    return np.clip(0.5 + (a - 0.5) / (6 * std), 0, 1)


def main(out, fine, bin_out=None, pak_out=None, tile=None):
    img, H, hcov = compute(fine)
    t0 = time.time()
    Image.fromarray(np.rint(img).astype(np.uint8), "RGBA").save(out, optimize=False, compress_level=6)
    print(f"written {out}; {time.time() - t0:.1f} s", flush=True)
    if bin_out:
        write_bin(bin_out, H, hcov)
    if pak_out:
        print(f"written {pak_out}: {write_pak(pak_out, H, hcov, *tile)}", flush=True)


def plain_tile(png, pak, i, j, size=512, extra=()):
    """A city tile's map and heights in the plain finish, from the round's near tiles as they are: worked out at 25 cm (a quarter of the time of
    12.5 cm, most of it the hollows' filling), the map given at `size` (the mean of each block of pixels), the heights packed (write_pak).
    extra: [(world triangles (m, 3, 3), kind)] of ground the round's tiles don't have (the far land west and south of them)."""
    use_tile(i, j, px=0.25)
    img, H, hcov = compute(R7 / "data/ground", quiet=True, extra=extra)
    s = img.shape[0] // size
    small = img.reshape(size, s, size, s, 4).mean((1, 3))
    Image.fromarray(np.rint(small).astype(np.uint8), "RGBA").save(png, optimize=False, compress_level=6)
    return write_pak(pak, H, hcov, i, j)


LEVEL = 2.0                   # m: a deck this far below the top one in a cell is another level (deck2.pak)


def deck_pak(pak, tops, i, j, pak2=None):
    """The decks' tops in the tile packed as the heights are (write_pak): tops [(world triangles (m, 3, 3), kind)], over the grid of the last
    use_tile. pak2: where one deck runs under another (more than LEVEL lower), the lowest of them, packed the same (255 elsewhere); written
    only where there is one (an older one removed). Returns what pak holds, and pak2's under "under"."""
    T = np.concatenate([t[:, :, [0, 2]] for t, _ in tops])
    A = np.concatenate([np.concatenate([t[:, :, 1:2], np.full((len(t), 3, 1), k)], 2) for t, k in tops])
    H, hcov = raster(T, A, mode=1)
    L, lcov = raster(T, A * np.array([-1.0, 1.0]), mode=1)          # the lowest: the highest of the heights turned over
    L[..., 0] *= -1
    if CORE:
        c = slice(MARGIN, MARGIN + CORE)
        H, hcov, L, lcov = H[c, c], hcov[c, c], L[c, c], lcov[c, c]
    res = write_pak(pak, H, hcov, i, j)
    if pak2 is not None:
        hm, kind = cells(H, hcov)
        lm, lkind = cells(L, lcov)
        two = ~np.isnan(hm) & ~np.isnan(lm) & (lm < hm - LEVEL)
        if two.any():
            res["under"] = _pak(pak2, np.where(two, lm, np.nan).astype(np.float32), np.where(two, lkind, 255).astype(np.uint8), i, j, 0.25)
        else:
            Path(pak2).unlink(missing_ok=True)
    return res


def compute(fine, quiet=False, extra=()):
    """The map (N x N x 4, 0..255, of the core) and the rastered ground (heights and kinds, and where there is any). extra: [(world triangles
    (m, 3, 3), kind)] laid in too."""
    t0 = time.time()
    say = (lambda *a, **k: None) if quiet else print
    tiles = [(i, j) for i in range(int(X0 // TILE), int((X0 + SIZE) // TILE) + 1) for j in range(int(Z0 // TILE), int((Z0 + SIZE) // TILE) + 1)]
    wear, tops = [], []
    for i, j in tiles:
        f = R7 / "data/wear" / f"{i}_{j}.sfm"
        for m in sfm.read(f) if f.exists() else []:
            if m["name"] in ("wear", "bays") and m["material"] == "wear":
                V = np.asarray(m["position"], float)[:, [0, 2]] + [i * TILE, j * TILE]
                F = np.asarray(m["index"], np.int64).reshape(-1, 3)
                A = np.column_stack([np.asarray(m["uv"], float), np.asarray(m["color"], float) / 255, np.full(len(V), float(m["name"] == "bays"))])
                T = V[F]
                k = (T[:, :, 0].max(1) >= X0) & (T[:, :, 0].min(1) <= X0 + SIZE) & (T[:, :, 1].max(1) >= Z0) & (T[:, :, 1].min(1) <= Z0 + SIZE)
                wear.append((T[k], A[F][k]))
    for f in [Path(fine) / f"{i}_{j}.sfm" for i, j in tiles] + [Path(fine) / "fine.sfm"]:
        if not f.exists():
            continue
        ij = f.stem.split("_")
        off = [int(ij[0]) * TILE, 0, int(ij[1]) * TILE] if len(ij) == 2 and f.stem != "fine" else [0, 0, 0]
        for m in sfm.read(f):
            # the floors of the boxes under ITEMS' lids hold no water that shows: the lid lies over them. Bridges' decks and the tops of walls
            # are no ground for whoever walks or drives under or beside them
            if m["material"] in ("rail",) or m["material"].startswith("paint") or m["name"] in ("box floor", "deck", "girder", "parapet", "column", "retaining"):
                continue
            V = np.asarray(m["position"], float) + off
            F = np.asarray(m["index"], np.int64).reshape(-1, 3)
            T = V[F]
            lo, hi = T.min(1), T.max(1)
            T = T[(hi[:, 0] >= X0) & (lo[:, 0] <= X0 + SIZE) & (hi[:, 2] >= Z0) & (lo[:, 2] <= Z0 + SIZE)]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            up = np.abs(n[:, 1]) > 0.5 * np.linalg.norm(n, axis=1)
            kind = 4.0 if m["material"] == "water" else 1.0 if m["material"] in ("asphalt", "tar", "patch", "gutter", "pothole") else 2.0 if m["name"] in ("curb", "kerb") \
                else 3.0 if m["material"] in ("walk", "joint", "sidewalk", "paver", "flag") else 0.0
            A = np.concatenate([T[up][:, :, 1:2], np.full((up.sum(), 3, 1), kind)], 2)
            tops.append((T[up][:, :, [0, 2]], A))
    for T, kind in extra:
        T = np.asarray(T, float)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        up = np.abs(n[:, 1]) > 0.5 * np.linalg.norm(n, axis=1)
        if up.any():
            tops.append((T[up][:, :, [0, 2]], np.concatenate([T[up][:, :, 1:2], np.full((up.sum(), 3, 1), kind)], 2)))
    say(f"{len(wear)} wear meshes, {len(tops)} ground meshes; {time.time() - t0:.1f} s", flush=True)
    W, wcov = raster(np.concatenate([w[0] for w in wear]), np.concatenate([w[1] for w in wear]))
    H, hcov = raster(np.concatenate([t[0] for t in tops]), np.concatenate([t[1] for t in tops]), mode=1)
    # pixels that no flat triangle covers, a few cm across (the steep walls of potholes, the asphalt's lip over a gutter), are no drains: they
    # take the height and the kind of the nearest pixel that is covered. Not so the kerbs' faces: the road runs off at them as it always did
    # (there are no drains in the map, and gutters would hold water from end to end)
    lab, nl = ndimage.label(~hcov)
    small = np.bincount(lab.ravel()) < 0.05 / PX / PX
    small[0] = False
    gap = small[lab]
    nextto = ndimage.grey_dilation(np.where(gap, lab, 0), size=(3, 3))
    at_kerb = np.unique(nextto[hcov & (np.rint(H[..., 1]) == 2)])
    gap &= ~np.isin(lab, at_kerb[at_kerb > 0])
    if gap.any():
        _, near = ndimage.distance_transform_edt(gap, return_indices=True)
        H = np.where(gap[..., None], H[near[0], near[1]], H)
        hcov = hcov | gap
    say(f"{gap.sum()} pixels of steep walls filled in", flush=True)
    say(f"rastered; {time.time() - t0:.1f} s", flush=True)
    lane, along, age, stop, seed, fade, inlot = (W[..., k] for k in range(7))
    park = wcov & (lane > 12)
    inlot = park & (inlot > 0.5)
    drive = wcov & ~park
    x = np.abs(lane)
    # wheel paths: a car's track is 1.55 m, so the paths lie 0.78 m either side of the middle, each some 35 cm wide, fainter at the ends of a strip
    n1 = noise(0.46875, 1)
    polish = np.exp(-((x - 0.78) / 0.20) ** 2) * (0.55 + 0.45 * n1) * (0.4 + 0.6 * age) * fade
    polish = np.where(drive, polish, 0)
    # the drip line: 25 cm either side of the middle, patchy along, much heavier where cars stand before a stop line
    n2 = noise(0.234375, 2)
    oil = np.exp(-(x / 0.28) ** 2) * np.clip(n2 * 1.6 - 0.35, 0, 1) * (0.35 + 0.65 * stop) * fade
    oil = np.where(drive, oil, 0)
    # parking: a spot of oil in the middle of each 6 m bay, where the engine stands
    q = np.abs(lane - 16.0)
    bay = np.abs(((along + seed * 6) % 6.1) - 3.0)
    spots = np.exp(-(q / 0.55) ** 2 - (bay / 1.1) ** 2) * np.clip(noise(0.15625, 3) * 2 - 0.4, 0, 1)
    oil = np.maximum(oil, np.where(park & ~inlot, spots, 0))
    # the bays of the car parks (roadwear's `bays` strips: across + 16; along 5.7 a bay + 2.85 + 0.55 x metres from its middle towards the
    # head): a band down the middle where years of cars have dripped, and the engine's spot under the nose, its place by the car
    if inlot.any():
        d = (np.mod(along, 5.7) - 2.85) / 0.55
        e0 = 1.2 + (seed - 0.5) * 0.6
        band = np.exp(-(q / 0.45) ** 2) * np.clip((d + 1.4) / 1.2, 0, 1) * np.clip((2.35 - d) / 0.4, 0, 1)
        n4 = noise(0.3125, 10)
        lot = (0.3 * band * (0.4 + 0.6 * n4) + 0.85 * np.exp(-(q / 0.4) ** 2 - ((d - e0) / 0.6) ** 2) * np.clip(n4 * 1.8 - 0.25, 0, 1)) * fade
        oil = np.where(inlot, np.maximum(oil, lot), oil)
    # grime: within some 50 cm of the kerb on the road, heavier in corners (where the kerb bends round)
    road = hcov & (H[..., 1] > 0.5) & (H[..., 1] < 1.5)
    d = ndimage.distance_transform_edt(road) * PX
    n3 = noise(0.78125, 4)
    grime = np.where(road, np.exp(-(d / 0.35) ** 1.5), 0) * (0.5 + 0.5 * n3)
    corner = _gauss((~road & hcov).astype(np.float32), 0.9375 / PX, "reflect")         # more than half of the 1 m round is kerb: a corner
    grime = np.clip(grime * (0.8 + 1.5 * np.clip(corner - 0.35, 0, 1)), 0, 1)
    # hollows: how deep water could stand. The heights of the rebuilt ground (the slabs with their settling and tipping) and some low noise
    # that no model has (the road's sags of a few mm over metres, the walk's trowelled undulation), filled the way water fills them: from the
    # places where it can run off, over the lowest rim. The road is held by its kerbs and runs off only where the map ends or into lots; the
    # walk runs off over the kerb, into beds and lots, and is held by the buildings. No pool wider than about 4 m: a closing of that size
    # bounds it (where a whole crossing lies low, drains would take the water). Edges carried a few pixels outwards, so that the picture's
    # filtering makes no steps at a kerb.
    kind = np.where(hcov, np.rint(H[..., 1]), -1)
    y = H[..., 0].astype(np.float64)
    sag = (noise(2.5 / 3, 5) - 0.5) * 0.012 + (noise(6 / 3, 6) - 0.5) * 0.012
    und = (noise(1.2 / 3, 7) - 0.5) * 0.002
    # ruts: the wheel paths pressed down by heavy wheels, most where they stand and brake before a stop line, in dips a metre or two long
    # that come and go along them, so that water stands in some
    patch = np.clip(noise(1.1 / 3, 8) * 2.2 - 0.7, 0, 1)
    rut = (0.0015 + 0.007 * stop) * np.exp(-((x - 0.78) / 0.24) ** 2) * patch * fade
    sag -= np.where(drive, rut, 0)
    # the road settled round its lids and boxes (covers.py): deepest at the frame, gone some 40 cm out
    cf = Path(fine) / "covers.json"
    for ring, depth in (json.loads(cf.read_text())["dips"] if cf.exists() else []):
        P = shapely.Polygon(ring)
        a0, b0, a1, b1 = P.bounds
        i0, i1 = max(int((a0 - 0.6 - X0) / PX), 0), min(int((a1 + 0.6 - X0) / PX) + 1, N)
        j0, j1 = max(int((b0 - 0.6 - Z0) / PX), 0), min(int((b1 + 0.6 - Z0) / PX) + 1, N)
        if i1 <= i0 or j1 <= j0:
            continue
        gx, gz = np.meshgrid(X0 + (np.arange(i0, i1) + 0.5) * PX, Z0 + (np.arange(j0, j1) + 0.5) * PX)
        d = shapely.distance(P, shapely.points(gx.ravel(), gz.ravel())).reshape(gx.shape)
        sag[j0:j1, i0:i1] -= depth * np.exp(-(d / 0.25) ** 2)
    hollow = np.zeros((N, N), np.float32)
    BIG = 1e4
    for k, walls in ((1, (2, 3)), (3, (-1,))):
        own = kind == k
        if not own.any():
            continue
        z = y + (sag if k == 1 else und)
        wall = np.isin(kind, walls)
        if os.environ.get("SF_MAP_SKIMAGE"):                                 # the old way, to compare: the same to the bit, three times as long
            from skimage.morphology import reconstruction
            out_ = ~own & ~wall
            mask = np.where(own, z, np.where(wall, BIG, -BIG))
            edge = np.zeros_like(own); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
            seed = np.where(out_ | (own & edge), mask, BIG)
            fill = reconstruction(seed, mask, method="erosion")
        else:
            fill = _flood(z, own, wall, BIG)
        q = int(round(4.0 / PX))
        zz = np.where(own, z, BIG)
        closed = ndimage.grey_erosion(ndimage.grey_dilation(zz, size=(q, q)), size=(q, q))
        d = np.minimum(fill, closed) - z
        hollow = np.where(own, np.clip(d / 1e-4, 0, 255), hollow)
    # no pool of a few pixels: what the raster's own steps make is no puddle
    lab, nl = ndimage.label(hollow > 3)
    small = np.bincount(lab.ravel()) < 0.05 / PX / PX
    small[0] = False
    hollow[small[lab]] = 0
    # the gutter carries what runs off the road and the walk: a film along the kerb's foot, deepest at it, gone some 30 cm out
    road = kind == 1
    dk = _near(kind == 2, int(np.ceil(0.3 / PX))) * PX                  # (only what lies within 30 cm counts)
    flow = 14 * np.clip(1 - dk / 0.3, 0, 1) ** 1.5 * (0.6 + 0.4 * noise(0.6 / 3, 9))
    hollow = np.where(road, np.maximum(hollow, flow), hollow)
    ground = (kind == 1) | (kind == 3)
    dist, idx = ndimage.distance_transform_edt(~ground, return_indices=True)
    hollow = np.where(~ground & (dist <= 3), hollow[idx[0], idx[1]], hollow)
    # on the water b is how far the shore is, sqrt(metres / 16) (wgsl/surfaces/water.wgsl: its colour and its foam); what no triangle covers
    # (a pier's deck, a hole) is shore as well
    wet = kind == 4
    if wet.any():
        grime = np.where(wet, np.sqrt(np.minimum(ndimage.distance_transform_edt(wet) * PX, 16.0) / 16.0), grime)
    if CORE:
        c = slice(MARGIN, MARGIN + CORE)
        hollow, kind, polish, oil, grime = hollow[c, c], kind[c, c], polish[c, c], oil[c, c], grime[c, c]
        H, hcov = H[c, c], hcov[c, c]
    lab, nl = ndimage.label(hollow > 10)
    sizes = np.bincount(lab.ravel())[1:] * PX * PX
    for k, nm in ((1, "road"), (3, "walk")):
        own = kind == k
        if not quiet and own.any():
            say(f"hollow {nm}: share over 0.5 mm {(hollow[own] > 5).mean():.4f}, over 1 mm {(hollow[own] > 10).mean():.4f}, over 3 mm {(hollow[own] > 30).mean():.4f}", flush=True)
    if nl:
        say(f"pools over 1 mm: {nl}, m2 at 50/90/99 %: {np.percentile(sizes, [50, 90, 99]).round(3)}, largest {sizes.max():.1f}; {time.time() - t0:.1f} s", flush=True)
    img = np.stack([np.clip(polish, 0, 1) * 255, np.clip(oil, 0, 1) * 255, np.clip(grime, 0, 1) * 255, hollow], -1)
    return img, H, hcov


def cells(H, hcov, cell=0.25):
    """The heights for whoever walks: per cell of 25 cm the mean height of the flat ground in its middle 2 x 2 pixels (NaN where none is) and the
    kind of the highest of them (255 where none is)."""
    s = int(round(cell / PX))
    n = H.shape[0] // s
    w = min(s, 2)                          # pixels of the middle taken each way (one where a pixel is a cell)
    m = s // 2 - w // 2
    h = H[..., 0].reshape(n, s, n, s)[:, m:m + w, :, m:m + w]
    k = np.rint(H[..., 1]).reshape(n, s, n, s)[:, m:m + w, :, m:m + w]
    c = hcov.reshape(n, s, n, s)[:, m:m + w, :, m:m + w]
    cnt = c.sum((1, 3))
    hm = np.where(cnt > 0, np.where(c, h, 0).sum((1, 3)) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    top = np.where(c, h, -np.inf).transpose(0, 2, 1, 3).reshape(n, n, w * w)
    kk = np.take_along_axis(k.transpose(0, 2, 1, 3).reshape(n, n, w * w), top.argmax(2)[..., None], 2)[..., 0]
    kind = np.where(cnt > 0, kk, 255).astype(np.uint8)
    return hm, kind


def write_bin(out, H, hcov, cell=0.25):
    """The heights as they were first given: n * n f32, then n * n u8 kinds (5 MB a tile)."""
    hm, kind = cells(H, hcov, cell)
    with open(out, "wb") as f:
        f.write(hm.tobytes())
        f.write(kind.tobytes())
    print(f"written {out}: {len(hm)} x {len(hm)} cells of {cell} m, {np.isnan(hm).mean():.3f} without ground", flush=True)


@numba.njit(cache=True)
def _residuals(q, none, n):
    """What the gradient predictor (left + below - below-left, in steps, mod 2^16) leaves of each cell, row by row from the south, zigzagged
    (0, -1, 1, -2 .. as 0, 1, 2, 3 ..). A cell without ground takes the predicted height (it leaves 0); q is changed so."""
    r = np.empty(n * n, np.uint16)
    for y in range(n):
        for x in range(n):
            if y == 0 and x == 0:
                p = 0
            elif y == 0:
                p = q[x - 1]
            elif x == 0:
                p = q[(y - 1) * n]
            else:
                p = q[y * n + x - 1] + q[(y - 1) * n + x] - q[(y - 1) * n + x - 1]
            p &= 0xFFFF
            if none[y * n + x]:
                q[y * n + x] = p
            d = (q[y * n + x] - p) & 0xFFFF
            if d >= 32768:
                d -= 65536
            r[y * n + x] = (d << 1) if d >= 0 else ((-d << 1) - 1)
    return r


PAK = """ground.pak: gzip of a header of 32 bytes ('SFG1', u32 n, f32 cell, f32 x0, f32 z0 (scene: the tile's south-west corner), f32 base, f32 step,
u32 0), then n * n u8 kinds (0 other ground, 1 road, 2 kerb top, 3 walk, 4 water, 255 none: in a building), then the heights as n * n u16 steps q
(height = base + step q), given as what a predictor leaves: d = q - p mod 2^16 as a signed number, p = left + below - below-left mod 2^16
(the first row predicts from the left only, the first column from below only, the first cell from 0), zigzagged: z = 2 d for d >= 0,
-2 d - 1 below; first all n * n low bytes of z, then all high bytes. Row k lies at z0 + (k + 0.5) cell from the south, column c at
x0 + (c + 0.5) cell from the west. A cell without ground (kind 255) holds the predicted height, which has no meaning."""


def pak_from_bin(bin_in, out, i, j):
    """The packed heights again from a bin that someone changed (floor.py lays a landmark's floor into it)."""
    n = 1024
    raw = Path(bin_in).read_bytes()
    hm = np.frombuffer(raw, np.float32, n * n).reshape(n, n)
    kind = np.frombuffer(raw, np.uint8, n * n, 4 * n * n).reshape(n, n)
    return _pak(out, hm, kind, i, j, 0.25)


def write_pak(out, H, hcov, i, j, cell=0.25):
    """The heights packed for the line (PAK); returns what it holds."""
    hm, kind = cells(H, hcov, cell)
    return _pak(out, hm, kind, i, j, cell)


def _pak(out, hm, kind, i, j, cell):
    import gzip
    n = len(hm)
    have = ~np.isnan(hm)
    if have.any():
        lo, hi = float(np.floor(hm[have].min() * 100) / 100), float(hm[have].max())
    else:
        lo, hi = 0.0, 0.0
    step = 1 / 256 if hi - lo < 255.0 else (hi - lo) / 65000
    q = np.rint((np.nan_to_num(hm, nan=lo) - lo) / step).astype(np.int64).clip(0, 65535).ravel()
    r = _residuals(q, (kind == 255).ravel(), n)
    head = b"SFG1" + np.array([n], "<u4").tobytes() + np.array([cell, CITY0[0] + CITY * i - 830.0, CITY0[1] + CITY * j - 2135.0, lo, step], "<f4").tobytes() + bytes(4)
    body = head + kind.tobytes() + (r & 0xFF).astype(np.uint8).tobytes() + (r >> 8).astype(np.uint8).tobytes()
    data = gzip.compress(body, 9, mtime=0)
    Path(out).write_bytes(data)
    return dict(pak_bytes=len(data), none=round(float((~have).mean()), 4), base=lo, range=round(hi - lo, 2), step=step,
                kinds={int(k): int(c) for k, c in zip(*np.unique(kind, return_counts=True))})


if __name__ == "__main__":
    a = sys.argv[1:]
    tile = bin_out = None
    if "--tile" in a:
        k = a.index("--tile"); tile = tuple(map(int, a[k + 1].split(","))); del a[k:k + 2]
    if "--bin" in a:
        k = a.index("--bin"); bin_out = a[k + 1]; del a[k:k + 2]
    pak_out = None
    if "--pak" in a:
        k = a.index("--pak"); pak_out = a[k + 1]; del a[k:k + 2]
    if tile:
        use_tile(*tile, px=float(os.environ.get("SF_MAP_PX", CITY / 4096)))
    main(a[0], a[1] if len(a) > 1 else str(Path.home() / "scratch-ref/sf-drive/engine/cache/fine"), bin_out, pak_out if tile else None, tile)
