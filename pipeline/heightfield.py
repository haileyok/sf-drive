"""Bare-earth heights on a 1 m grid over the core plus margin, from USGS 2023 lidar DEMs.

  python heightfield.py          # build WORK/ground_h.npy
  from heightfield import H      # H.sample(x, z) -> metres, bilinear, vectorised

This is the *base* surface. `ground.py` may write WORK/ground_h_final.npy (roads smoothed);
`H` uses that file when it exists, so everything placed later sits on the final surface.
"""
from __future__ import annotations

import sys

import numpy as np

from common import CORE, E0, MARGIN, N0, RAW, WORK

X0, Z0 = CORE[0] - MARGIN, CORE[1] - MARGIN
NX = int(CORE[2] - CORE[0] + 2 * MARGIN) + 1
NZ = int(CORE[3] - CORE[1] + 2 * MARGIN) + 1


def build():
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    from scipy.ndimage import distance_transform_edt

    # row 0 is the northernmost row for the GDAL grid; pixel centres land on whole metres
    dst_t = from_origin(X0 + E0 - 0.5, Z0 + N0 + NZ - 0.5, 1.0, 1.0)
    out = np.full((NZ, NX), np.nan, np.float32)
    for f in sorted((RAW / "dem").glob("USGS_1M_*.tif")):
        with rasterio.open(f) as ds:
            tmp = np.full((NZ, NX), np.nan, np.float32)
            reproject(rasterio.band(ds, 1), tmp, src_nodata=ds.nodata, dst_nodata=np.nan,
                      dst_transform=dst_t, dst_crs="EPSG:26910", resampling=Resampling.bilinear)
            out = np.where(np.isnan(out), tmp, out)
    miss = np.isnan(out)
    print(f"no-data cells: {miss.mean():.2%} (open bay), filled from the nearest cell")
    if miss.any():
        idx = distance_transform_edt(miss, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    out = out[::-1]  # now row k is z = Z0 + k
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "ground_h.npy", out)
    np.save(WORK / "ground_nodata.npy", miss[::-1])
    print("heights", out.shape, float(out.min()), float(out.max()))


class _H:
    _a = None

    @property
    def grid(self) -> np.ndarray:
        if self._a is None:
            final = WORK / "ground_h_final.npy"
            self._a = np.load(final if final.exists() else WORK / "ground_h.npy")
        return self._a

    def sample(self, x, z):
        g = self.grid
        fx = np.clip(np.asarray(x, float) - X0, 0, NX - 1.001)
        fz = np.clip(np.asarray(z, float) - Z0, 0, NZ - 1.001)
        i, k = fx.astype(int), fz.astype(int)
        u, v = fx - i, fz - k
        return ((g[k, i] * (1 - u) + g[k, i + 1] * u) * (1 - v)
                + (g[k + 1, i] * (1 - u) + g[k + 1, i + 1] * u) * v)


H = _H()

if __name__ == "__main__":
    build()
    from common import ll_to_xz

    for name, lon, lat, known in [
        ("Corona Heights summit", -122.43870, 37.76527, 158),
        ("City Hall steps", -122.41780, 37.77920, 16),
        ("Ferry Building", -122.39400, 37.79530, 3),
        ("Nob Hill, California & Mason", -122.41060, 37.79175, 98),
    ]:
        x, z = ll_to_xz(lon, lat)
        print(f"{name}: {float(H.sample(x, z)):.1f} m (expected about {known})", file=sys.stderr)
