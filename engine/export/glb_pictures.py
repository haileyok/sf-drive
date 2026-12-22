"""Pictures for engine/export/glb.mjs: finds the full-size source of each web picture and packs the `detail` picture of the contract.

Reads a JSON list of jobs on stdin, writes a JSON list of answers on stdout, one per job:
  job:    {"color": path|null, "normal": path|null, "orm": path|null, "rough": 0..1, "metal": 0..1, "cache": folder, "sources": [folders]}
  answer: {"color": path|null, "alpha": bool, "detail": path|null, "size": [w, h], "from": {"color": path, "normal": path, "orm": path}}

detail (linear): r, g = normal x, y with x along +u and y along +v, where v = 0 is the first row. Our normal pictures are baked by Blender (+y = up in the picture,
which is -v), so g is turned round. b = roughness (green of the ORM picture), a = metal (its blue). The red of the ORM picture is baked occlusion and is dropped.
Without a normal picture r, g = 0.5; without an ORM picture b, a = 1 and the material's `rough` and `metal` carry the numbers.
A source counts only if it shows the same picture as the web copy (compared at 64 x 64), so that an older atlas with another layout is never taken.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
KINDS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")
ALIAS = {"_c": ("_c", "_albedo", "_color"), "_n": ("_n", "_normal"), "_orm": ("_orm",)}


def index(roots):
    """stem -> source pictures, from the folders called tex or t2 under the roots"""
    out = {}
    for root in roots:
        for here, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [d for d in dirs if d not in ("stage", "assets", "pub", "out", "out2", "backup", "snap")]
            if Path(here).name not in ("tex", "t2"):
                continue
            for f in files:
                p = Path(here) / f
                if p.suffix.lower() in KINDS:
                    out.setdefault(p.stem, []).append(p)
    return out


def stems(path):
    s = Path(path).stem.split(".")[0]  # name.hash.webp -> name
    for tail, names in ALIAS.items():
        if s.endswith(tail):
            return [s[: -len(tail)] + n for n in names]
    return [s]


def thumb(img):
    return np.asarray(img.convert("RGB").resize((64, 64), Image.BOX), np.float32) / 255


MEMO = {}


def best(path, idx):
    """the largest source that shows the same picture as `path`, else `path`; remembered in the cache folder by name, size and time of every file"""
    if not path:
        return None
    key = json.dumps([str(path), os.path.getmtime(path), sorted((str(p), p.stat().st_mtime) for s in stems(path) for p in idx.get(s, []))])
    if key not in MEMO:
        MEMO[key] = search(path, idx)
    return MEMO[key]


def search(path, idx):
    web = Image.open(path)
    w = thumb(web)
    found = []
    for s in stems(path):
        for p in idx.get(s, []):
            try:
                img = Image.open(p)
                if abs(img.width / img.height - web.width / web.height) > 0.01 or img.width < web.width:
                    continue
                d = float(np.abs(thumb(img) - w).mean())
            except Exception:
                continue
            if d < 0.035:
                found.append((img.width * img.height, p.stat().st_mtime, str(p)))
    return max(found)[2] if found else str(path)


def load(path, size, mode):
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I"):
        img = Image.fromarray((np.asarray(img, np.float32) / 257).clip(0, 255).astype(np.uint8))
    img = img.convert(mode)
    if img.size != tuple(size):
        img = img.resize(tuple(size), Image.LANCZOS)
    return np.asarray(img)


def job(j, idx):
    src = {k: best(j.get(k), idx) for k in ("color", "normal", "orm")}
    out = {"color": src["color"], "alpha": False, "detail": None, "from": src}
    if src["color"]:
        c = Image.open(src["color"])
        out["size"] = list(c.size)
        if "A" in c.getbands():
            out["alpha"] = bool(np.asarray(c.getchannel("A")).min() < 250)
    if not (src["normal"] or src["orm"]):
        return out
    sizes = [Image.open(src[k]).size for k in ("normal", "orm") if src[k]]
    size = max(sizes, key=lambda s: s[0] * s[1])
    key = hashlib.sha1(json.dumps([src, size, [os.path.getmtime(p) for p in src.values() if p]]).encode()).hexdigest()[:16]
    path = Path(j["cache"]) / f"{key}.png"
    if not path.exists():
        d = np.empty((size[1], size[0], 4), np.uint8)
        if src["normal"]:
            n = load(src["normal"], size, "RGB")
            d[..., 0], d[..., 1] = n[..., 0], 255 - n[..., 1]
        else:
            d[..., 0] = d[..., 1] = 128
        if src["orm"]:
            o = load(src["orm"], size, "RGB")
            d[..., 2], d[..., 3] = o[..., 1], o[..., 2]
        else:
            d[..., 2] = d[..., 3] = 255
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}")
        Image.fromarray(d, "RGBA").save(tmp, format="PNG", compress_level=6)
        os.replace(tmp, path)
    out["detail"] = str(path)
    out["size"] = list(size)
    return out


def main():
    jobs = json.load(sys.stdin)
    idx = index(sorted({r for j in jobs for r in j.get("sources", [])}))
    memo = Path(jobs[0]["cache"]) / "sources.json" if jobs else None
    if memo and memo.exists():
        MEMO.update(json.loads(memo.read_text()))
    out = [job(j, idx) for j in jobs]
    if memo:
        tmp = memo.with_name(f".sources.{os.getpid()}")
        tmp.write_text(json.dumps(MEMO))
        os.replace(tmp, memo)
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
