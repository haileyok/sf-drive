"""The ground map of ring A: one picture over the block and 25 m round it that tells the `ground` surface program what the eye can't get from the
scans alone. 4096 x 4096, about 8 cm a pixel, row 0 at the south edge (z = Z0), linear:

  r  tyre polish: the two wheel paths of every lane, where tyres have worn the asphalt smooth and lighter
  g  oil: the drip line down the middle of a lane, darker where cars wait at stop lines, spots in the middle of parking bays
  b  grime: dirt, leaves and grit that gather along the kerbs and in the corners
  a  hollow: how far the surface lies below the level water stands at when it can't run off, 0.1 mm a step (0..25.5 mm): puddles fill from it

From roadwear.py's wear strips (uv.x = metres from the middle of the lane, + 16 in parking lanes; colour = age, nearness to a stop line, seed, fade)
and from the heights of the rebuilt ground.

  python map.py <out.png> [fine dir]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import shapely
from PIL import Image
from scipy import ndimage

from tiles import R7, TILE, sfm

X0, Z0, SIZE, N = 670.0, 1975.0, 320.0, 4096
PX = SIZE / N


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


def raster(T, A, mode=0):
    img = np.zeros((N, N, A.shape[2]), np.float32)
    cov = np.zeros((N, N), np.bool_)
    _raster(np.ascontiguousarray(T, np.float64), np.ascontiguousarray(A, np.float64), img, cov, N, X0, Z0, PX, mode)
    return img, cov


def noise(shape, scale, rng):
    """Smooth noise 0..1 with features of about `scale` pixels."""
    a = ndimage.gaussian_filter(rng.random(shape).astype(np.float32), scale, mode="wrap")
    a -= a.mean()
    return np.clip(0.5 + a / (6 * a.std() + 1e-9), 0, 1)


def main(out, fine):
    t0 = time.time()
    tiles = [(i, j) for i in range(int(X0 // TILE), int((X0 + SIZE) // TILE) + 1) for j in range(int(Z0 // TILE), int((Z0 + SIZE) // TILE) + 1)]
    wear, tops = [], []
    for i, j in tiles:
        f = R7 / "data/wear" / f"{i}_{j}.sfm"
        for m in sfm.read(f) if f.exists() else []:
            if m["name"] == "wear" and m["material"] == "wear":
                V = np.asarray(m["position"], float)[:, [0, 2]] + [i * TILE, j * TILE]
                F = np.asarray(m["index"], np.int64).reshape(-1, 3)
                A = np.column_stack([np.asarray(m["uv"], float), np.asarray(m["color"], float) / 255])
                wear.append((V[F], A[F]))
    for f in [Path(fine) / f"{i}_{j}.sfm" for i, j in tiles] + [Path(fine) / "fine.sfm"]:
        if not f.exists():
            continue
        ij = f.stem.split("_")
        off = [int(ij[0]) * TILE, 0, int(ij[1]) * TILE] if len(ij) == 2 and f.stem != "fine" else [0, 0, 0]
        for m in sfm.read(f):
            # the floors of the boxes under ITEMS' lids hold no water that shows: the lid lies over them
            if m["material"] in ("rail",) or m["material"].startswith("paint") or m["name"] == "box floor":
                continue
            V = np.asarray(m["position"], float) + off
            F = np.asarray(m["index"], np.int64).reshape(-1, 3)
            T = V[F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            up = np.abs(n[:, 1]) > 0.5 * np.linalg.norm(n, axis=1)
            kind = 1.0 if m["material"] in ("asphalt", "tar", "patch", "gutter", "pothole") else 2.0 if m["name"] in ("curb", "kerb") else 3.0 if m["material"] in ("walk", "joint", "sidewalk") else 0.0
            A = np.concatenate([T[up][:, :, 1:2], np.full((up.sum(), 3, 1), kind)], 2)
            tops.append((T[up][:, :, [0, 2]], A))
    print(f"{len(wear)} wear meshes, {len(tops)} ground meshes; {time.time() - t0:.1f} s", flush=True)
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
    print(f"{gap.sum()} pixels of steep walls filled in", flush=True)
    print(f"rastered; {time.time() - t0:.1f} s", flush=True)
    rng = np.random.default_rng(11)
    lane, along, age, stop, seed, fade = (W[..., k] for k in range(6))
    park = wcov & (lane > 12)
    drive = wcov & ~park
    x = np.abs(lane)
    # wheel paths: a car's track is 1.55 m, so the paths lie 0.78 m either side of the middle, each some 35 cm wide, fainter at the ends of a strip
    n1 = noise((N, N), 6, rng)
    polish = np.exp(-((x - 0.78) / 0.20) ** 2) * (0.55 + 0.45 * n1) * (0.4 + 0.6 * age) * fade
    polish = np.where(drive, polish, 0)
    # the drip line: 25 cm either side of the middle, patchy along, much heavier where cars stand before a stop line
    n2 = noise((N, N), 3, rng)
    oil = np.exp(-(x / 0.28) ** 2) * np.clip(n2 * 1.6 - 0.35, 0, 1) * (0.35 + 0.65 * stop) * fade
    oil = np.where(drive, oil, 0)
    # parking: a spot of oil in the middle of each 6 m bay, where the engine stands
    q = np.abs(lane - 16.0)
    bay = np.abs(((along + seed * 6) % 6.1) - 3.0)
    spots = np.exp(-(q / 0.55) ** 2 - (bay / 1.1) ** 2) * np.clip(noise((N, N), 2, rng) * 2 - 0.4, 0, 1)
    oil = np.maximum(oil, np.where(park, spots, 0))
    # grime: within some 50 cm of the kerb on the road, heavier in corners (where the kerb bends round)
    road = hcov & (H[..., 1] > 0.5) & (H[..., 1] < 1.5)
    d = ndimage.distance_transform_edt(road) * PX
    n3 = noise((N, N), 10, rng)
    grime = np.where(road, np.exp(-(d / 0.35) ** 1.5), 0) * (0.5 + 0.5 * n3)
    corner = ndimage.gaussian_filter((~road & hcov).astype(np.float32), 12)         # more than half of the 1 m round is kerb: a corner
    grime = np.clip(grime * (0.8 + 1.5 * np.clip(corner - 0.35, 0, 1)), 0, 1)
    # hollows: how deep water could stand. The heights of the rebuilt ground (the slabs with their settling and tipping) and some low noise
    # that no model has (the road's sags of a few mm over metres, the walk's trowelled undulation), filled the way water fills them: from the
    # places where it can run off, over the lowest rim. The road is held by its kerbs and runs off only where the map ends or into lots; the
    # walk runs off over the kerb, into beds and lots, and is held by the buildings. No pool wider than about 4 m: a closing of that size
    # bounds it (where a whole crossing lies low, drains would take the water). Edges carried a few pixels outwards, so that the picture's
    # filtering makes no steps at a kerb.
    from skimage.morphology import reconstruction
    kind = np.where(hcov, np.rint(H[..., 1]), -1)
    y = H[..., 0].astype(np.float64)
    sag = (noise((N, N), 2.5 / PX / 3, rng) - 0.5) * 0.012 + (noise((N, N), 6 / PX / 3, rng) - 0.5) * 0.012
    und = (noise((N, N), 1.2 / PX / 3, rng) - 0.5) * 0.002
    # ruts: the wheel paths pressed down by heavy wheels, most where they stand and brake before a stop line, in dips a metre or two long
    # that come and go along them, so that water stands in some
    patch = np.clip(noise((N, N), 1.1 / PX / 3, rng) * 2.2 - 0.7, 0, 1)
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
        out_ = ~own & ~wall
        mask = np.where(own, z, np.where(wall, BIG, -BIG))
        edge = np.zeros_like(own); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        seed = np.where(out_ | (own & edge), mask, BIG)
        fill = reconstruction(seed, mask, method="erosion")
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
    dk = ndimage.distance_transform_edt(kind != 2) * PX
    flow = 14 * np.clip(1 - dk / 0.3, 0, 1) ** 1.5 * (0.6 + 0.4 * noise((N, N), 0.6 / PX / 3, rng))
    hollow = np.where(road, np.maximum(hollow, flow), hollow)
    ground = (kind == 1) | (kind == 3)
    dist, idx = ndimage.distance_transform_edt(~ground, return_indices=True)
    hollow = np.where(~ground & (dist <= 3), hollow[idx[0], idx[1]], hollow)
    lab, nl = ndimage.label(hollow > 10)
    sizes = np.bincount(lab.ravel())[1:] * PX * PX
    for k, nm in ((1, "road"), (3, "walk")):
        own = kind == k
        print(f"hollow {nm}: share over 0.5 mm {(hollow[own] > 5).mean():.4f}, over 1 mm {(hollow[own] > 10).mean():.4f}, over 3 mm {(hollow[own] > 30).mean():.4f}", flush=True)
    if nl:
        print(f"pools over 1 mm: {nl}, m2 at 50/90/99 %: {np.percentile(sizes, [50, 90, 99]).round(3)}, largest {sizes.max():.1f}; {time.time() - t0:.1f} s", flush=True)
    img = np.stack([np.clip(polish, 0, 1) * 255, np.clip(oil, 0, 1) * 255, np.clip(grime, 0, 1) * 255, hollow], -1)
    Image.fromarray(np.rint(img).astype(np.uint8), "RGBA").save(out, optimize=False, compress_level=6)
    print(f"written {out}; {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(Path.home() / "scratch-ref/sf-drive/engine/cache/fine"))
