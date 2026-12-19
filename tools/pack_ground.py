"""Pack CC0 ground textures (ambientCG, unpacked in RAW/tex/<id>/) into web images, one pair per layer.

  <n>_c.webp  colour divided by its mean and scaled to 0.5, so that the shader's tint is the true average colour
  <n>_d.webp  normal x, normal y (OpenGL), roughness; and <n>_h.webp: height or ambient occlusion in one channel
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import RAW, REPO  # noqa: E402

LAYERS = ["Asphalt031", "Asphalt025C", "Asphalt026C", "Concrete042A", "PavingStones092", "Grass004", "Ground037", "Ground103", "Rock061"]
S = 1024
out = REPO / "public/assets/ground"
out.mkdir(parents=True, exist_ok=True)


def load(d: Path, kind: str, mode: str):
    f = next(iter(sorted(d.glob(f"*_{kind}.jpg"))), None)
    return None if f is None else np.asarray(Image.open(f).convert(mode).resize((S, S), Image.LANCZOS), np.float32) / 255


for n, name in enumerate(LAYERS):
    d = RAW / "tex" / name
    c = load(d, "Color", "RGB")
    lin = c ** 2.2
    # remove slow brightness drift, which shows as tiling from afar
    blur = np.stack([np.asarray(Image.fromarray((lin[..., k] * 255).astype(np.uint8)).resize((4, 4), Image.BOX).resize((S, S), Image.BICUBIC), np.float32) / 255 for k in range(3)], -1)
    mean = lin.mean((0, 1))
    lin = lin / np.maximum(blur * 0.6 + mean * 0.4, 1e-3) * 0.5
    Image.fromarray((np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(out / f"{n}_c.webp", quality=86, method=6)
    nrm = load(d, "NormalGL", "RGB")
    rough = load(d, "Roughness", "L")
    Image.fromarray((np.dstack([nrm[..., 0], nrm[..., 1], rough]) * 255).astype(np.uint8)).save(out / f"{n}_d.webp", quality=90, method=6)
    h = load(d, "Displacement", "L")
    if h is None:
        h = load(d, "AmbientOcclusion", "L")
    h = (h - np.percentile(h, 1)) / max(1e-3, np.percentile(h, 99) - np.percentile(h, 1))
    Image.fromarray((np.clip(h, 0, 1) * 255).astype(np.uint8)).save(out / f"{n}_h.webp", quality=86, method=6)
(out / "layers.json").write_text(json.dumps({"size": S, "layers": LAYERS}))
print(sum(f.stat().st_size for f in out.glob("*")) / 1e6, "MB")
