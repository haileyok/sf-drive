"""How much sky the street sees: public/data/skyvis.bin, 2 m grid over the core, two bytes per cell.

  byte 0  cosine-weighted share of the sky visible from the ground, 0..255
  byte 1  height of the buildings around (m), 0..255; the shader fades the occlusion out towards it
Row 0 is the south edge. Buildings only: trees would make parks look like cellars.
"""
import numpy as np
import numba as nb

from common import CORE, OUT, RAW, WORK, geom_to_xz
from heightfield import H, NX, NZ, X0, Z0

STEP = 2


def building_mask():
    import json

    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import shape

    fs = json.loads((RAW / "sfgov/buildings.geojson").read_text())["features"]
    geoms = [geom_to_xz(shape(f["geometry"])) for f in fs if f["geometry"]]
    m = rasterize([(g, 1) for g in geoms], out_shape=(NZ, NX), transform=from_origin(X0 - 0.5, Z0 + NZ - 0.5, 1, 1), dtype="uint8")
    return m[::-1].astype(bool)


@nb.njit(parallel=True, fastmath=True)
def visibility(ground, top, x0, z0, w, h, naz, reach):
    """ground, top: 2 m grids with margin; output window starts at (x0, z0)."""
    out = np.zeros((h, w), np.float32)
    nz, nx = top.shape
    for k in nb.prange(h):
        for i in range(w):
            gi, gk = x0 + i, z0 + k
            base = ground[gk, gi] + 0.5
            acc = 0.0
            for a in range(naz):
                t = 2 * np.pi * (a + 0.5) / naz
                dx, dz = np.cos(t), np.sin(t)
                best = 0.0
                s = 1.0
                while s < reach:
                    ii, kk = int(gi + dx * s + 0.5), int(gk + dz * s + 0.5)
                    if ii < 0 or kk < 0 or ii >= nx or kk >= nz:
                        break
                    r = (top[kk, ii] - base) / (s * 2.0)
                    if r > best:
                        best = r
                    s += max(1.0, s * 0.06)
                acc += best * best / (1 + best * best)
            out[k, i] = 1 - acc / naz
    return out


def main():
    from scipy.ndimage import gaussian_filter, maximum_filter

    g1 = H.grid
    dsm = np.load(WORK / "dsm.npy")
    mask = building_mask()
    roof = np.where(mask & np.isfinite(dsm), np.maximum(dsm, g1), g1).astype(np.float32)
    n = (NZ - 1) // STEP * STEP
    pool = lambda a, f: f(a[:n, :n].reshape(n // STEP, STEP, n // STEP, STEP), axis=(1, 3))  # noqa: E731
    g, top = pool(g1, np.mean).astype(np.float32), pool(roof, np.max).astype(np.float32)
    x0, z0 = int((CORE[0] - X0) / STEP), int((CORE[1] - Z0) / STEP)
    w, h = int((CORE[2] - CORE[0]) / STEP), int((CORE[3] - CORE[1]) / STEP)
    v = visibility(g, top, x0, z0, w, h, 24, 170.0)
    # under a roof the ray starts inside the building: take the value from the street next to it instead
    m = pool(mask.astype(np.float32), np.max)[z0:z0 + h, x0:x0 + w] > 0.5
    a = gaussian_filter(np.where(m, 0, v), 3.0)
    b = gaussian_filter((~m).astype(np.float32), 3.0)
    v = np.where(m, np.where(b > 0.02, a / np.maximum(b, 0.02), 1.0), v)
    v = gaussian_filter(v, 0.7)
    rise = (top - g)[z0:z0 + h, x0:x0 + w]
    around = gaussian_filter(maximum_filter(rise, 9), 4.0)
    out = np.dstack([np.clip(v * 255, 0, 255), np.clip(around, 0, 255)]).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "skyvis.bin").write_bytes(out.tobytes())
    np.save(WORK / "skyvis.npy", v)
    print("skyvis", out.shape, "mean", v.mean().round(3), "p5", np.percentile(v, 5).round(3))


if __name__ == "__main__":
    main()
