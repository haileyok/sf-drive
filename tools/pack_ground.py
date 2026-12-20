"""Pack CC0 ground scans into web images, one set per layer: Poly Haven (RAW/ph/<name>/) and ambientCG (RAW/tex/<Name>/).

  <n>_c.webp  colour divided by its mean and scaled to 0.3, so that the shader's tint is the true average colour
  <n>_d.webp  normal x, normal y (OpenGL), roughness; and <n>_h.webp: height in one channel
The order is the layer number used by src/world/groundMaterial.ts, `metres` how much ground the picture covers.

  python tools/pack_ground.py [name ...]      $SF_GROUND_TEX: another folder, for trying things out
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import RAW, REPO  # noqa: E402

LAYERS = [("asphalt_04", 4.04), ("asphalt_02", 3.0), ("aerial_asphalt_01", 30.0), ("asphalt_06", 3.0), ("PavingStones092", 1.6), ("Grass004", 2.2),
          ("Ground037", 3.3), ("Ground103", 2.9), ("Rock061", 2.8), ("clean_asphalt", 2.1), ("worn_asphalt", 2.0), ("wood_chips", 2.0),
          ("park_dirt", 3.0), ("granular_concrete", 2.4), ("gravel_concrete", 2.12), ("concrete_floor_02", 2.0), ("red_brick_03", 1.0), ("stone_wall_05", 2.055),
          ("litter", 2.4), ("marks", 3.656), ("ivy", 1.8)]  # the last three are drawn by pipeline/ground_marks.py
OWN = {"litter", "marks", "ivy"}
S, MEAN = 2048, 0.3
FLATTEN = {"aerial_asphalt_01": 0.25, "concrete_floor_02": 0.15}  # how much of the slow brightness drift goes; the rest shows as tiling from afar
# ripples of a few centimetres that make a road look like skin from eye height: (their size in metres, how much of them goes)
RIPPLES = {"asphalt_02": (0.035, 0.85), "asphalt_04": (0.05, 0.55), "clean_asphalt": (0.05, 0.5), "gravel_concrete": (0.25, 0.4)}
out = Path(os.environ.get("SF_GROUND_TEX") or REPO / "public/assets/ground")
Image.MAX_IMAGE_PIXELS = None


def find(name: str, ph: str, acg: str):
    d = RAW / "ph" / name
    if d.is_dir():
        return next(iter(sorted(d.glob(f"{name}_{ph}_4k.*"))), None)
    return next(iter(sorted((RAW / "tex" / name).glob(f"*_{acg}.jpg"))), None)


def load(f, mode: str):
    if f is None:
        return None
    im = Image.open(f)
    if im.mode.startswith("I"):  # 16-bit grey
        a = np.asarray(im, np.float32) / 65535
        return np.asarray(Image.fromarray(a).resize((S, S), Image.LANCZOS), np.float32)
    return np.asarray(im.convert(mode).resize((S, S), Image.LANCZOS), np.float32) / 255


def soft(a, px):
    """Blur that wraps round the edges."""
    return gaussian_filter(a, (px, px, 0)[: a.ndim], mode="wrap")


def pack(n: int):
    name, metres = LAYERS[n]
    if name in OWN:
        return name, "by ground_marks.py"
    lin = load(find(name, "diff", "Color"), "RGB") ** 2.2
    k = FLATTEN.get(name, 0.7)
    mean = lin.mean((0, 1))
    slow = np.stack([np.asarray(Image.fromarray(lin[..., i]).resize((4, 4), Image.BOX).resize((S, S), Image.BICUBIC)) for i in range(3)], -1)
    lin = lin / np.maximum(slow * k + mean * (1 - k), 1e-3) * MEAN
    size, much = RIPPLES.get(name, (0, 0))
    if much:
        g = soft(lin, size / metres * S)
        lin *= (lin.mean((0, 1)) / np.maximum(g, 1e-3)) ** much
    Image.fromarray((np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(out / f"{n}_c.webp", quality=88, method=6)
    nrm, rough = load(find(name, "nor_gl", "NormalGL"), "RGB"), load(find(name, "rough", "Roughness"), "L")
    if much:
        nrm[..., :2] -= (soft(nrm[..., :2], size / metres * S) - 0.5) * much
    Image.fromarray((np.dstack([nrm[..., 0], nrm[..., 1], rough]) * 255 + 0.5).astype(np.uint8)).save(out / f"{n}_d.webp", quality=92, method=6)
    h = load(find(name, "disp", "Displacement"), "L")
    if h is None:
        h = load(find(name, "ao", "AmbientOcclusion"), "L")
    if much:
        h = h - soft(h, size / metres * S) * much
    a, b = np.percentile(h, 1), np.percentile(h, 99)
    Image.fromarray((np.clip((h - a) / max(1e-4, b - a), 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / f"{n}_h.webp", quality=86, method=6)
    return name, mean.round(3).tolist(), round(float(rough.mean()), 2)


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    todo = [n for n, (name, _) in enumerate(LAYERS) if len(sys.argv) < 2 or name in sys.argv[1:]]
    with ProcessPoolExecutor(7) as ex:
        for r in ex.map(pack, todo):
            print(*r, flush=True)
    (out / "layers.json").write_text(json.dumps({"size": S, "mean": MEAN, "layers": LAYERS}))
    print(round(sum(f.stat().st_size for f in out.glob("*")) / 1e6, 1), "MB")
