"""Smaller copies of the largest map files, for the download: python tools/squeeze.py <data folder>   (tools/play.sh runs it on every copy)

height.bin   -> height.z      each value as its difference to what its neighbours suggest, low and high bytes apart; gzip then makes 4.5 MB of it, not 11
skyvis.bin   -> skyvis.z      the same, a byte each
roadmap.png  -> roadmap.webp  without loss; skyline.png and surface.png too
lampmap.png  -> lampmap.webp  colours with a little loss, alpha without
The page (src/core/squeezed.ts) takes these when they are there. Results are kept in WORK/squeeze, so only what has changed is done again."""
import hashlib, json, os, shutil, sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
KEEP = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work")) / "squeeze"


def guess(a):
    """difference to left + below - below left"""
    a = a.astype(np.int32)
    e = a.copy()
    e[1:, 1:] -= a[1:, :-1] + a[:-1, 1:] - a[:-1, :-1]
    e[0, 1:] -= a[0, :-1]
    e[1:, 0] -= a[:-1, 0]
    return e


def height(src, dst):
    m = json.loads((src.parent / "height.json").read_text())
    e = guess(np.fromfile(src, "<u2").reshape(m["nz"], m["nx"])).astype(np.int16)
    z = ((e << 1) ^ (e >> 15)).astype(np.uint16)                    # small numbers of either sign become small numbers
    dst.write_bytes((z & 255).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes())


def sky(src, dst):
    a = np.fromfile(src, np.uint8)
    m = json.loads((src.parent / "height.json").read_text())
    b = a.reshape(-1, m["nx"] - 65, 2)                               # cells of 2 m; the heights reach 128 m further to all sides
    dst.write_bytes(b"".join((guess(b[..., c]) & 255).astype(np.uint8).tobytes() for c in (0, 1)))


def road(src, dst):
    Image.open(src).save(dst, "WEBP", lossless=True, quality=60, method=4, exact=True)


def lamp(src, dst):
    Image.open(src).save(dst, "WEBP", quality=90, method=4, exact=True)


JOBS = [("height.bin", "height.z", height), ("skyvis.bin", "skyvis.z", sky), ("roadmap.png", "roadmap.webp", road), ("skyline.png", "skyline.webp", road), ("surface.png", "surface.webp", road), ("lampmap.png", "lampmap.webp", lamp)]
if __name__ == "__main__":
    data = Path(sys.argv[1])
    KEEP.mkdir(parents=True, exist_ok=True)
    for a, b, make in JOBS:
        if not (data / a).exists():
            continue
        kept = KEEP / f"{hashlib.sha256((data / a).read_bytes()).hexdigest()[:16]}-{b}"
        if not kept.exists():
            t = kept.with_name(f"tmp{os.getpid()}-{b}")
            make(data / a, t)
            os.replace(t, kept)
        shutil.copyfile(kept, data / f".{b}")
        os.replace(data / f".{b}", data / b)
        print(f"{a} {(data / a).stat().st_size / 1e6:.1f} MB -> {b} {(data / b).stat().st_size / 1e6:.1f} MB")
