"""Smaller copies of the largest map files, for the download: python tools/squeeze.py <data folder>   (tools/play.sh runs it on every copy)

height.bin   -> height.z      each value as its difference to what its neighbours suggest, low and high bytes apart; gzip then makes 4.5 MB of it, not 11
skyvis.bin   -> skyvis.webp   how much sky, and north of it how high the roofs; with a little loss
roadmap.png  -> roadplanes.webp  its four values as four grey pictures one below the other, without loss where the ground looks: together they need twice as much
skyline.png, surface.png, solid.png -> .webp  without any loss
aerial.jpg, backdrop.jpg -> _small.webp  a quarter as wide: what the first street begins with
lampmap.png  -> lampmap.webp  colours with a little loss, alpha without
The page takes these when they are there. Results are kept in WORK/squeeze, so only what has changed is done again."""
import hashlib, json, os, shutil, sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WAY = b"3"                                                            # another number when a file is made in another way: what is kept is made again
KEEP = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work")) / "squeeze"


def guess(a):
    """difference to left + below - below left"""
    a = a.astype(np.int32)
    e = a.copy()
    e[1:, 1:] -= a[1:, :-1] + a[:-1, 1:] - a[:-1, :-1]
    e[0, 1:] -= a[0, :-1]
    e[1:, 0] -= a[:-1, 0]
    return e


def zigzag(e):
    """small numbers of either sign become small numbers; low bytes, then high ones"""
    e = e.astype(np.int16)
    z = ((e << 1) ^ (e >> 15)).astype(np.uint16)
    return (z & 255).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes()


def height(src, dst):
    m = json.loads((src.parent / "height.json").read_text())
    a = np.fromfile(src, "<u2").reshape(m["nz"], m["nx"])
    a = np.minimum((a.astype(np.uint32) + 1) // 2 * 2, 65534).astype(np.uint16)       # even numbers: 9 mm are fine enough, and a fifth smaller
    dst.write_bytes(zigzag(guess(a)))


def sky(src, dst):
    m = json.loads((src.parent / "height.json").read_text())
    b = np.fromfile(src, np.uint8).reshape(-1, m["nx"] - 65, 2)     # cells of 2 m; the heights reach 128 m further to all sides
    Image.fromarray(np.concatenate([b[..., 0], b[..., 1]])).save(dst, "WEBP", quality=90, method=6)


def road_values(src):
    # Green is the distance to the next wall in steps of 5 cm. The ground asks for the first 1.2 m of it, and two texels side by side are at most
    # 2.9 m apart: beyond 3.2 m one number does. Blue is an age, for which 64 steps do.
    a = np.asarray(Image.open(src)).copy()
    a[..., 1] = np.minimum(a[..., 1], 64)
    a[..., 2] = np.minimum((a[..., 2].astype(np.uint16) + 2) // 4 * 4, 255)
    return a


def planes(src, dst):
    a = road_values(src)
    Image.fromarray(np.concatenate([a[..., c] for c in range(4)])).save(dst, "WEBP", lossless=True, quality=100, method=6)


def exact(src, dst):
    Image.open(src).save(dst, "WEBP", lossless=True, quality=60, method=4, exact=True)


def small(src, dst):
    im = Image.open(src).convert("RGB")
    im.resize((im.width // 4, im.height // 4), Image.LANCZOS).save(dst, "WEBP", quality=78, method=6)


def lamp(src, dst):
    # 97: at 90 (2.4 MB less) red and green blotches lie under bright lamps, see the canopy of the Fairmont
    Image.open(src).save(dst, "WEBP", quality=97, method=4, exact=True)


JOBS = [("height.bin", "height.z", height), ("skyvis.bin", "skyvis.webp", sky), ("roadmap.png", "roadplanes.webp", planes), ("skyline.png", "skyline.webp", exact), ("surface.png", "surface.webp", exact), ("solid.png", "solid.webp", exact),
        ("aerial.jpg", "aerial_small.webp", small), ("backdrop.jpg", "backdrop_small.webp", small), ("lampmap.png", "lampmap.webp", lamp)]
if __name__ == "__main__":
    data = Path(sys.argv[1])
    KEEP.mkdir(parents=True, exist_ok=True)
    for a, b, make in JOBS:
        if not (data / a).exists():
            continue
        kept = KEEP / f"{hashlib.sha256(WAY + (data / a).read_bytes()).hexdigest()[:16]}-{b}"
        if not kept.exists():
            t = kept.with_name(f"tmp{os.getpid()}-{b}")
            make(data / a, t)
            os.replace(t, kept)
        shutil.copyfile(kept, data / f".{b}")
        os.replace(data / f".{b}", data / b)
        print(f"{a} {(data / a).stat().st_size / 1e6:.1f} MB -> {b} {(data / b).stat().st_size / 1e6:.1f} MB")
