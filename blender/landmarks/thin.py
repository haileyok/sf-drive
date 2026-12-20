"""Small copies of a landmark's far textures, for what loads before the first picture: python blender/landmarks/thin.py <tex/> <name>=<kB> ...
writes tex/<name>_far0_*.webp beside tex/<name>_far_*.webp; the page swaps the large ones in later, when the building is near enough to need them.
Every map gets a share of the size; for each the largest side is taken that fits its share at a quality that doesn't show blocks."""
import io
import sys
from pathlib import Path

from PIL import Image

SHARE = dict(c=.42, e=.30, n=.18, m=.10)


def fit(im, kb, k):
    for side in (1024, 896, 768, 640, 512, 384, 256, 192, 128):
        if side > max(im.size):
            continue
        q = im.resize((max(1, im.width * side // max(im.size)), max(1, im.height * side // max(im.size))), Image.LANCZOS if k in "ce" else Image.BOX)
        for quality in (74, 66, 58, 50):
            b = io.BytesIO()
            q.save(b, "WEBP", quality=quality, method=6)
            if b.tell() <= kb * 1024:
                return b.getvalue(), side, quality
    return b.getvalue(), side, quality


src = Path(sys.argv[1])
for a in sys.argv[2:]:
    name, kb = a.split("=")
    left, out = float(kb), []
    share = dict(SHARE)
    for k in "mnec":  # what the plain maps leave over goes to the colour
        f = src / f"{name}_far_{k}.webp"
        im = Image.open(f).convert("RGB")
        data, side, q = fit(im, left * share[k] / sum(share.values()), k)
        if len(data) >= f.stat().st_size:
            data = f.read_bytes()
        share.pop(k)
        left -= len(data) / 1024
        g = src / f"{name}_far0_{k}.webp"
        t = src / f".{g.name}.tmp"
        t.write_bytes(data)
        t.replace(g)
        out.append(f"{k} {max(im.size)}->{side} q{q} {len(data) / 1024:.0f}")
    print(name, f"{float(kb) - left:.0f} kB:", ", ".join(out))
