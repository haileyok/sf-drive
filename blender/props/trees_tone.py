"""Brings the mean colour of a kind's leaves to what the species has in life: writes `tone` (a factor per channel, linear) into the materials
leaves_<kind> and impostor_<kind> of <folder>/<kind>.json. The shader puts it on what a leaf throws back, not on what comes through it.

  venv/bin/python blender/props/trees_tone.py tree_plane [...] [--folder <staging folder>]        (trees_looks.py does it by itself)
"""
import json
import sys
from pathlib import Path

import numpy as np

STAGE = Path.home() / "scratch-ref/sf-drive/work/props/trees/stage"
# mean reflectance of the leaves, linear sRGB
LEAF = {
    "tree_plane": (.055, .085, .028), "tree_ficus": (.036, .060, .027), "tree_pittosporum": (.046, .072, .030), "tree_elm": (.053, .086, .027),
    "tree_olive": (.072, .084, .052), "tree_cherry": (.054, .082, .028), "tree_brisbane": (.040, .068, .026), "tree_magnolia": (.034, .058, .022),
    "tree_metrosideros": (.045, .062, .035), "tree_eucalyptus": (.062, .080, .045), "tree_pine": (.036, .055, .026), "tree_cypress": (.028, .046, .021),
    "tree_ginkgo": (.064, .102, .026), "tree_redwood": (.032, .050, .023), "tree_young": (.055, .088, .028), "tree_plum": (.050, .026, .030),
    "palm_canary": (.044, .064, .028), "palm_fan": (.060, .086, .038), "palm_queen": (.048, .074, .029),
}


def lin(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def mean(png, box=None):
    """linear mean of what is there; `box` = [x0, y0, w, h] of what isn't leaf in the atlas, for 2048 pixels"""
    import PIL.Image as PI
    im = np.asarray(PI.open(png).convert("RGBA")) / 255.
    m = im[..., 3] > .5
    f = im.shape[0] / 2048
    for b in box or []:
        x, y, w, h = (int(v * f) for v in b)
        m[y:y + h, x:x + w] = False
    return lin(im[..., :3][m]).mean(0)


def not_leaf(sp):
    """boxes of the atlas to leave out: bark, and for palms dead leaves, stalks and fruit"""
    return [c["box"] for c in sp["sheet"]["cells"] if c["type"] in ("wood", "pad", "fruit", "rachis") or "palm" in sp and c.get("tag") == "dead"]


def apply(folder, kind, box=None):
    f = folder / f"{kind}.json"
    d = json.loads(f.read_text())
    if kind not in LEAF:
        return None
    m = d["materials"][f"leaves_{kind}"]
    got = mean(folder / m["color"], box)
    t = [round(float(np.clip(a / b, .25, 1.6)), 3) for a, b in zip(LEAF[kind], got)]
    for s in (f"leaves_{kind}", f"impostor_{kind}"):
        if s in d["materials"]:
            d["materials"][s]["tone"] = t
    f.write_text(json.dumps(d, indent=1))
    return got.round(3).tolist(), t


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from trees_looks_species import SPECIES
    a = sys.argv[1:]
    folder = Path(a.pop(a.index("--folder") + 1)) if "--folder" in a else STAGE
    for k in a:
        if k in SPECIES:
            print(k, *apply(folder, k, not_leaf(SPECIES[k])))
