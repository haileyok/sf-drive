"""The far pictures of all trees once more, small and in one file, for the trees of the whole city (src/props-dev/woods.ts):
python woods.py <folder with trees.<hash>.json> <folder to write to>

Every look of trees_far.py gets four of its eight views, a third as large. Colour is weighed by what covers a texel and filled in behind, and alpha says how much
of the texel is covered (the large pictures are cut at an edge; here a texel is a whole clump of leaves). Writes tex/woods_c.<hash>.avif, tex/woods_n.<hash>.avif
and woods.<hash>.json {color, normal, at: {look: [x, y, w, h]}} with the place of the first view in the picture, all of them side by side.
The new name is printed: put it into WOODS of src/props-dev/woods.ts."""
import hashlib, io, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
import bundle

ROOT = Path(__file__).resolve().parents[2]
WIDE, VIEWS, ACROSS = 32, (0, 2, 4, 6), 8
light = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
paint = lambda a: np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055)


def shrink(a, w, h):
    return np.stack([np.asarray(Image.fromarray(a[..., c].astype(np.float32), "F").resize((w, h), Image.BOX)) for c in range(a.shape[2])], -1)


def fill(rgb, cover):
    """what lies behind takes the colour of what stands next to it, or edges would turn dark when the picture is made smaller"""
    levels = [(rgb * cover[..., None], cover)]
    while min(levels[-1][1].shape) > 1:
        c, a = levels[-1]
        h, w = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
        c, a = np.pad(c, ((0, h - c.shape[0]), (0, w - c.shape[1]), (0, 0))), np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])))
        levels.append((c.reshape(h // 2, 2, w // 2, 2, 3).sum((1, 3)), a.reshape(h // 2, 2, w // 2, 2).sum((1, 3))))
    c, a = levels[-1]
    out = c / np.maximum(a, 1e-6)[..., None]
    for c, a in levels[-2::-1]:
        up = out.repeat(2, 0).repeat(2, 1)[:a.shape[0], :a.shape[1]]
        k = np.clip(a * 8, 0, 1)[..., None]
        out = up * (1 - k) + c / np.maximum(a, 1e-6)[..., None] * k
    return out


def cells(src, d, far):
    c = np.asarray(Image.open(src / d["color"]).convert("RGBA")).astype(np.float32) / 255
    n = np.asarray(Image.open(src / d["normal"]).convert("RGBA")).astype(np.float32) / 255
    w, h = d["cell"][:2]
    t = round(h * WIDE / w)
    for look, row in far:
        cs, ns = [], []
        for v in VIEWS:
            p = np.s_[row * h:(row + 1) * h, v * w:(v + 1) * w]
            a = np.clip((c[p][..., 3] - d["cutoff"]) / .12 + .5, 0, 1)
            cover = shrink(a[..., None], WIDE, t)[..., 0]
            get = lambda x: shrink(x * a[..., None], WIDE, t) / np.maximum(cover, 1e-6)[..., None]
            cs.append(np.concatenate([paint(np.clip(fill(get(light(c[p][..., :3])), cover), 0, 1)), cover[..., None]], -1))
            m = get(n[p])
            ns.append(np.concatenate([fill(m[..., :3], cover), fill(np.repeat(m[..., 3:], 3, -1), cover)[..., :1]], -1))
        yield look, np.concatenate(cs, 1), np.concatenate(ns, 1)


def avif(a, q):
    out = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(out, "AVIF", quality=q, subsampling="4:4:4", speed=3)
    return out.getvalue()


if __name__ == "__main__":
    src, to = Path(sys.argv[1]), Path(sys.argv[2])
    trees = json.loads((src / re.search(r'TREE_FILES = "([^"]+)"', (ROOT / "src/props-dev/trees.ts").read_text())[1]).read_text())
    kinds, all_ = {}, []
    for k, e in trees["kinds"].items():
        if "far" in e:
            kinds.setdefault(e["family"], []).append((k, int(e["far"][0])))
    for f, far in kinds.items():
        all_ += cells(src, trees["materials"][f"impostor_{f}"], far)
    all_.sort(key=lambda q: -q[1].shape[0])
    at, y, wide = {}, 0, WIDE * len(VIEWS)
    rows = [all_[i:i + ACROSS] for i in range(0, len(all_), ACROSS)]
    high = sum(r[0][1].shape[0] for r in rows)
    high = (high + 15) // 16 * 16
    C, N = np.zeros((high, wide * ACROSS, 4), np.float32), np.full((high, wide * ACROSS, 4), .5, np.float32)
    for r in rows:
        for i, (look, c, n) in enumerate(r):
            t = c.shape[0]
            C[y:y + t, i * wide:(i + 1) * wide], N[y:y + t, i * wide:(i + 1) * wide] = c, n
            at[look] = [i * wide, y, WIDE, t]
        y += r[0][1].shape[0]
    (to / "tex").mkdir(parents=True, exist_ok=True)
    out = {"size": [wide * ACROSS, high], "at": at}
    for name, slot, a, q in (("woods_c", "color", C, 60), ("woods_n", "normal", N, 55)):
        data = avif(a, q)
        out[slot] = f"tex/{name}.{hashlib.sha256(data).hexdigest()[:8]}.avif"
        bundle.put(to / out[slot], data)
        print(out[slot], a.shape, len(data))
    data = json.dumps(out, separators=(",", ":")).encode()
    new = f"woods.{hashlib.sha256(data).hexdigest()[:8]}.json"
    bundle.put(to / new, data)
    print(f"{len(at)} looks, WOODS = \"{new}\"")
