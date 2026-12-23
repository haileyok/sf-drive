"""The ground of an island beyond the map at its true shape, for a landmark of landmarks@far: the far land of the engine (far_land_plain.sfm) is
coarse out there (Alcatraz' top at 30 m instead of 41, its cliffs rounded off into an apron over the dock), so the landmark brings its own
ground, from the USGS 1 m elevation model. The far land must stay under it (GROUND: cut or lower it within the grid's land cells); the script
says how much of it now pokes out.

  SF_WORK=~/scratch-ref/sf-drive/work_west ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/island_terrain.py alcatraz -950 5150 -350 5650 [step]
  -> $SCRATCH/work/landmarks/far/<name>_terrain.npz: h (rows go north), x0, z0 (world, the first cell's middle), step; NaN where it is sea
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.interpolate import LinearNDInterpolator

H = Path.home()
sys.path.insert(0, str(H / "worktrees/sf-drive/landmarks/pipeline"))
import sfm  # noqa: E402

E0, N0 = 551424.0, 4181376.0                      # world = UTM 10N minus these
ORIGIN = np.array([830.0, 0.0, 2135.0])
DEM = H / "scratch-ref/sf-drive/raw/dem"
LAND = H / "scratch-ref/sf-drive/engine/cache/far_land_plain.sfm"


def main(name, x0, z0, x1, z1, step=3.0):
    xs = np.arange(x0 + step / 2, x1, step)
    zs = np.arange(z0 + step / 2, z1, step)
    h = np.full((len(zs), len(xs)), np.nan)
    for f in sorted(DEM.glob("USGS_1M_*.tif")):
        with rasterio.open(f) as d:
            b = d.bounds
            if b.left > E0 + x1 or b.right < E0 + x0 or b.bottom > N0 + z1 or b.top < N0 + z0:
                continue
            w = from_bounds(E0 + x0, N0 + z0, E0 + x1, N0 + z1, d.transform)
            a = d.read(1, window=w, boundless=True, fill_value=-9999).astype(np.float32)
            t = d.window_transform(w)
        a[a < -100] = np.nan
        # the mean of the metre cells in each step, rows of the picture go south
        X, Z = np.meshgrid(xs, zs)
        c = ((E0 + X - t.c) / t.a).astype(int)
        r = ((N0 + Z - t.f) / t.e).astype(int)
        ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
        k = int(step // 2)
        acc, n = np.zeros_like(h), np.zeros_like(h)
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                rr, cc = np.clip(r + dr, 0, a.shape[0] - 1), np.clip(c + dc, 0, a.shape[1] - 1)
                v = np.where(ok, a[rr, cc], np.nan)
                acc += np.nan_to_num(v)
                n += ~np.isnan(v)
        got = n > 0
        h[got] = (acc / np.maximum(n, 1))[got]
    land = sfm.read(LAND)
    P = np.concatenate([m["position"].reshape(-1, 3) for m in land if m["name"].startswith("terrain")]) + ORIGIN
    s = (P[:, 0] > x0 - 50) & (P[:, 0] < x1 + 50) & (P[:, 2] > z0 - 50) & (P[:, 2] < z1 + 50)
    far = LinearNDInterpolator(P[s][:, [0, 2]], P[s, 1])(*np.meshgrid(xs, zs))
    sea = ~(h > .3)
    h[sea] = np.nan
    over = np.nan_to_num(far, nan=-9) > np.nan_to_num(h, nan=0) - .3
    print(f"far land above this ground (or out of the sea where this is sea) in {over.sum()} cells of {over.size}, by up to {np.nanmax(far - np.nan_to_num(h, nan=0)):.1f} m")
    out = H / "scratch-ref/sf-drive/work/landmarks/far" / f"{name}_terrain.npz"
    np.savez_compressed(out, h=h.astype(np.float32), x0=xs[0], z0=zs[0], step=step)
    print(f"{name}: {np.isfinite(h).sum()} cells of {step} m, top {np.nanmax(h):.1f} m (far land {np.nanmax(far):.1f}) -> {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *map(float, a[1:5]), *(map(float, a[5:6])))
