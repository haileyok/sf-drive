"""The twigs of the hills (twigs.py) as labels twig_<name>_<n>, each as large as it is in life."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from labels import LAB, label, whole

DIR = Path.home() / "scratch-ref/sf-drive/work/items/twigs"
for f in sorted(DIR.glob("*.json")):
    if f.stem.startswith("twig_"):          # the sheets as trees_leaves.py leaves them
        continue
    for n, c in enumerate(json.loads(f.read_text())):
        LAB[f"twig_{f.stem}_{n}"] = (lambda v, _, p=DIR / f"{f.stem}_{n}.png": whole(v, Image.open(p).convert("RGBA")), c["w"] * 1000, c["h"] * 1000, c["px"][0] / c["w"] / 1000, n, True)

for f in sorted((DIR.parent / "far").glob("*.json")):               # whole bushes, see farpics.py
    for n, c in enumerate(json.loads(f.read_text())):
        for v, (_, _, w, h) in enumerate(c["box"]):
            LAB[f"far_{f.stem}_{n}_{v}"] = (lambda q, _, p=f.with_name(f"{f.stem}_{n}_{v}.png"): whole(q, Image.open(p).convert("RGBA")), w * 1000, h * 1000, .056, n, True)


MASS = ("coyote", "toyon", "sage", "blackberry")


@label("scrub_mass", 700, 700, .62, len(MASS))
def mass(c, i):
    """what one sees of a bush where it is dense: twig over twig, the lower ones in the dark. Goes round the solid inside of a bush, and round all of it far away"""
    name, W = MASS[i], c.im.width
    twigs = [Image.open(DIR / f"{name}_{n}.png").convert("RGBA") for n in range({"coyote": 3, "toyon": 2}.get(name, 2))]
    size = [q["h"] for q in json.loads((DIR / f"{name}.json").read_text())]
    mean = np.mean([np.asarray(q, float)[..., :3][np.asarray(q)[..., 3] > 200].mean(0) for q in twigs], 0)
    out = Image.new("RGBA", (W, W), tuple(int(v) for v in mean * .22) + (255,))
    n = 230
    for j in range(n):
        q, k = c.r.integers(len(twigs)), (j / n)
        t = twigs[q]
        h = int(size[q] * 1000 * c.k * c.r.uniform(.75, 1.1))
        a = np.asarray(t.resize((max(2, int(t.width / t.height * h)), h), Image.LANCZOS), np.float32).copy()
        a[..., :3] *= (.34 + .66 * k ** 1.2) * c.r.uniform(.85, 1.12)
        f = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA").rotate(c.r.normal(0, 34), Image.BICUBIC, expand=True)
        x, y = int(c.r.uniform(0, W)), int(c.r.uniform(0, W))
        for dx in (-W, 0, W):                                                             # goes on at the other side
            for dy in (-W, 0, W):
                if -f.width < x + dx < W and -f.height < y + dy < W:
                    out.alpha_composite(f, (max(0, x + dx), max(0, y + dy)), (max(0, -x - dx), max(0, -y - dy)))
    c.im = out
