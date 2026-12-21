"""What a window mirrors: public/data/skyline.png, 2 m grid over the core (same cells as skyvis.bin, row 0 = south edge).

  R  top of the buildings above ground: v <= 160 -> v / 2.5 m, above that 64 + (v - 160) * 2 m
  G  top of the tree crowns above ground, eighths of a metre
  B  middle of the crown over that cell, eighths of a metre (crowns are round: they end as far below the middle as above it)
Needs WORK/dsm.npy and public/data/props/*.json. Run it again when trees or buildings moved; it takes seconds.
"""
import json

import numpy as np
from PIL import Image
from scipy.ndimage import grey_closing, maximum_filter

from common import CORE, OUT, WORK
from heightfield import H, NX, NZ, X0, Z0
from skyvis import STEP, building_mask

TILE = 256


def crowns(w, h):
    """Crown tops and middles from the trees that stand in the tiles."""
    kinds = json.loads((OUT.parent / "assets/props/manifest.json").read_text())["kinds"]
    top, mid = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    n = 0
    for f in sorted((OUT / "props").glob("*.json")):
        try:
            i, k = map(int, f.stem.split("_"))
        except ValueError:
            continue
        for name, rows in json.loads(f.read_text()).items():
            if not name.startswith(("tree_", "palm_")):
                continue
            looks = [v for q, v in kinds.items() if q.startswith(name + ".v")]
            if not looks:
                continue
            for r in rows:
                s, k0 = r[4] if len(r) > 4 else 1.0, looks[int(r[5]) % len(looks) if len(r) > 5 else 0]
                rad, tall = s * 0.25 * (k0["size"][0] + k0["size"][2]) * 0.92, s * k0["max"][1]
                # palms are a head on a pole; the rest starts at a third of its height
                lo = tall * (0.72 if name.startswith("palm") else 0.12 if "cypress" in name else 0.3)
                c, half = (tall + lo) / 2, (tall - lo) / 2
                cx, cz = (i * TILE + r[0] - CORE[0]) / STEP - 0.5, (k * TILE + r[2] - CORE[1]) / STEP - 0.5
                q = rad / STEP
                a0, a1, b0, b1 = int(max(0, np.floor(cx - q))), int(min(w - 1, np.ceil(cx + q))), int(max(0, np.floor(cz - q))), int(min(h - 1, np.ceil(cz + q)))
                if a1 < a0 or b1 < b0:
                    continue
                zz, xx = np.mgrid[b0:b1 + 1, a0:a1 + 1]
                d = np.clip(1 - ((xx - cx) ** 2 + (zz - cz) ** 2) / q ** 2, 0, 1) ** 0.4
                t = np.where(d > 0, c + half * d, 0)
                W = (slice(b0, b1 + 1), slice(a0, a1 + 1))
                m = t > top[W]
                mid[W] = np.where(m, c, mid[W])
                top[W] = np.where(m, t, top[W])
                n += 1
    return top, mid, n


def shut_slits(rise):
    """Houses stand wall to wall: a slit of one or two cells between two of them is where the grid missed both, and a window that mirrors it showed the sky down to the ground."""
    shut = np.max([grey_closing(rise, footprint=f) for f in (np.ones((1, 3)), np.ones((3, 1)))], axis=0)
    return np.where(rise > 0, rise, shut)


def main():
    g1, dsm, mask = H.grid, np.load(WORK / "dsm.npy"), building_mask()
    roof = np.where(mask & np.isfinite(dsm), np.maximum(dsm, g1), g1).astype(np.float32)
    n0, n1 = (NZ - 1) // STEP * STEP, (NX - 1) // STEP * STEP
    pool = lambda a, f: f(a[:n0, :n1].reshape(n0 // STEP, STEP, n1 // STEP, STEP), axis=(1, 3))  # noqa: E731
    x0, z0 = int((CORE[0] - X0) / STEP), int((CORE[1] - Z0) / STEP)
    w, h = int((CORE[2] - CORE[0]) / STEP), int((CORE[3] - CORE[1]) / STEP)
    # a cell counts as built when most of it is; single masts and chimneys don't raise the whole cell
    share = pool(mask.astype(np.float32), np.mean)
    rise = np.where(share > 0.4, np.maximum(pool(np.where(mask, roof - g1, 0), np.sum) / np.maximum(share * STEP * STEP, 1), 2.5), 0)[z0:z0 + h, x0:x0 + w]
    rise = shut_slits(rise)
    top, mid, n = crowns(w, h)
    # the ring around a crown carries its middle with no thickness, so that filtering closes the crown sideways and not down to the ground
    ring = maximum_filter(mid, 3)
    top, mid = np.where(top > 0, top, ring), np.where(top > 0, mid, ring)
    r = np.where(rise <= 64, rise * 2.5, 160 + (rise - 64) / 2)
    im = np.dstack([r, top * 8, mid * 8])
    im = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(im).save(OUT / "skyline.png", optimize=True)
    print("skyline", im.shape, "trees", n, "built", (rise > 0).mean().round(3), "kB", (OUT / "skyline.png").stat().st_size // 1000)


if __name__ == "__main__":
    main()
