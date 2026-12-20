"""NAIP aerial colour (public domain, USGS National Map): the core at 0.3 m, the ring around it at 1.25 m, the backdrop at 10 m.

  python ground_aerial.py        # fetch what is missing, write WORK/aerial_big.jpg and public/data/aerial.jpg (1.15 m/px)

Raw chunks are cached in RAW/naip, one folder per square of the map. WORK/aerial_core.npy is the core mosaic at 0.3 m/px or finer, row 0 = south.
"""
from __future__ import annotations

import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
from PIL import Image

from ground_io import put
from common import CORE, E0, N0, OUT, RAW, WORK, open_url

URL = ("https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage"
       "?bbox={},{},{},{}&bboxSR=26910&imageSR=26910&size={},{}&format=jpg&compressionQuality=92&f=image")
SIDE = CORE[2] - CORE[0]
assert SIDE == CORE[3] - CORE[1]
CHUNKS, PX = int(np.ceil(SIDE / 608)), 2048        # core: chunks of at most 608 m
AERIAL = int(np.ceil(SIDE / 1.19 / 1024)) * 1024   # the game's picture
# Backdrop texture: a square of BACK_HALF metres around the core centre
BACK_C = ((CORE[0] + CORE[2]) / 2, (CORE[1] + CORE[3]) / 2)
BACK_HALF, BCH, BPX = 20480.0, 4, 2048
RING_HALF = np.ceil((SIDE / 2 + 2600) / 640) * 640  # the ring around the core centre: 1.25 m or finer; the backdrop's grids need multiples of 640 m
RCH = int(np.ceil(2 * RING_HALF / 2560))
BOX_ID = "_".join(f"{v:.0f}" for v in CORE)

Image.MAX_IMAGE_PIXELS = None


def get(name: str, box, w: int, h: int) -> bytes:
    f = RAW / "naip" / name
    if f.exists() and f.stat().st_size > 1000:
        return f.read_bytes()
    url = URL.format(box[0] + E0, box[1] + N0, box[2] + E0, box[3] + N0, w, h)
    for attempt in range(8):
        try:
            with open_url(url, timeout=240) as r:
                b = r.read()
            im = Image.open(BytesIO(b))
            im.load()
            assert im.size == (w, h)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".part").write_bytes(b)
            f.with_suffix(".part").rename(f)
            return b
        except (urllib.error.URLError, OSError, AssertionError) as err:
            if attempt == 7:
                raise SystemExit(f"{name}: {err}")
            time.sleep(4 * (attempt + 1))


def core_jobs():
    s = (CORE[2] - CORE[0]) / CHUNKS
    for r in range(CHUNKS):
        for c in range(CHUNKS):
            x, z = CORE[0] + c * s, CORE[1] + r * s
            yield f"{BOX_ID}/core_{c}_{r}.jpg", (x, z, x + s, z + s), PX, PX


def back_jobs():
    s = 2 * BACK_HALF / BCH
    for r in range(BCH):
        for c in range(BCH):
            x, z = BACK_C[0] - BACK_HALF + c * s, BACK_C[1] - BACK_HALF + r * s
            yield f"{BOX_ID}/back_{c}_{r}.jpg", (x, z, x + s, z + s), BPX, BPX


def ring_jobs():
    s = 2 * RING_HALF / RCH
    for r in range(RCH):
        for c in range(RCH):
            x, z = BACK_C[0] - RING_HALF + c * s, BACK_C[1] - RING_HALF + r * s
            yield f"{BOX_ID}/ring_{c}_{r}.jpg", (x, z, x + s, z + s), BPX, BPX


def mosaic(jobs, n, px) -> np.ndarray:
    out = np.zeros((n * px, n * px, 3), np.uint8)
    for name, *_ in jobs:
        c, r = map(int, name.rsplit(".", 1)[0].split("_")[-2:])
        out[r * px:(r + 1) * px, c * px:(c + 1) * px] = np.asarray(
            Image.open(RAW / "naip" / name).convert("RGB"))[::-1]
    return out  # row 0 = south


def main():
    jobs = list(core_jobs()) + list(back_jobs()) + list(ring_jobs())
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        for k, _ in enumerate(ex.map(lambda j: get(*j), jobs)):
            if k % 8 == 0:
                print(f"naip {k}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
    core = mosaic(core_jobs(), CHUNKS, PX)
    WORK.mkdir(parents=True, exist_ok=True)
    put(WORK / "aerial_core.npy", core)
    big = Image.fromarray(core[::-1]).resize((2 * AERIAL, 2 * AERIAL), Image.LANCZOS)      # row 0 = north
    put(WORK / "aerial_big.jpg", big, quality=90, subsampling=0)
    OUT.mkdir(parents=True, exist_ok=True)
    # 0.6 m would take four times the GPU memory (140 MB)
    put(OUT / "aerial.jpg", big.resize((AERIAL, AERIAL), Image.LANCZOS), quality=88, subsampling=2, progressive=True)
    print("aerial.jpg", (OUT / "aerial.jpg").stat().st_size / 1e6, "MB", file=sys.stderr)


if __name__ == "__main__":
    main()
