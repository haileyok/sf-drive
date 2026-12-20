"""The twigs of the hills (twigs.py) as labels twig_<name>_<n>, each as large as it is in life."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from labels import LAB, label, whole

DIR = Path.home() / "scratch-ref/sf-drive/work/items/twigs"


SMALL = ("coyote", "sage", "lupine", "ceanothus", "broom")          # so many leaves on a twig that they run into one from some steps away


def lively(im, ppm, small):
    """A twig as it looks among others: dark where it starts, deep in the bush, light at its ends, its leaves set off from each other, and between the branchlets of `small`-leaved ones
    gaps. Without this one sees no leaves from three steps away, only the outline of the whole twig, which looks like one big leaf. The mean stays, so the forms for far away still match. ppm: pixels per metre"""
    a = np.asarray(im, np.float32) / 255
    c, al = a[..., :3] ** 2.2, a[..., 3]
    lum = c.mean(2)
    at = lambda s: gaussian_filter(lum * al, s * ppm) / (gaussian_filter(al, s * ppm) + 1e-4)
    near, wide, leaf = at(.0045), at(.022), at(.002)
    k = np.clip((near + 1e-3) / (wide + 1e-3), .35, 1.8) ** (1.7 if small else .8) * np.clip((leaf + 1e-3) / (near + 1e-3), .4, 1.6) ** .8
    f = np.minimum(k, 1.9) * (.42 + .85 * np.linspace(1, 0, len(a))[:, None] ** .9)
    gap = np.clip(((near + 1e-3) / (wide + 1e-3) - .74) / .12, 0, 1)                        # what lies in the shade between two branchlets is left open: one looks into the bush there
    if small:
        al = al * (gap * gap * (3 - 2 * gap))
    f *= (lum * al).sum() / max(1e-6, (lum * f * al).sum())
    return Image.fromarray(np.concatenate([np.clip(c * f[..., None], 0, 1) ** (1 / 2.2) * 255, al[..., None] * 255], 2).astype(np.uint8), "RGBA")


def twig(p, w):
    im = Image.open(p).convert("RGBA")
    return im if p.stem.startswith(("deadtwig", "lupine_spike", "echium")) else lively(im, im.width / w, p.stem[:-2] in SMALL)


for f in sorted(DIR.glob("*.json")):
    if f.stem.startswith("twig_"):          # the sheets as trees_leaves.py leaves them
        continue
    for n, c in enumerate(json.loads(f.read_text())):
        LAB[f"twig_{f.stem}_{n}"] = (lambda v, _, p=DIR / f"{f.stem}_{n}.png", w=c["w"]: whole(v, twig(p, w)), c["w"] * 1000, c["h"] * 1000, c["px"][0] / c["w"] / 1000, n, True)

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
