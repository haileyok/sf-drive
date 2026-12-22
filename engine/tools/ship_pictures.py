"""The pictures of a scene for the line: scaled to their class and put together as textures.py does it, but as AVIF without colour thinning. What is small goes into one file per class
and use, so that there aren't thousands.   ship_pictures.py <scene> <parts> <engine> <out> <quality>"""
import importlib.util, io, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
scene, parts, base, out, quality = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
spec = importlib.util.spec_from_file_location("textures_shared", Path(__file__).parent / "textures_shared.py"); shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
info = json.loads((scene / "scene.json").read_text()); CLASSES = info["classes"]; cache = base / "cache/avif"; cache.mkdir(parents=True, exist_ok=True)

def make(t, size=0):
    size = size or CLASSES[t["class"]]; key = shared.key(parts, t, size, f"avif2 {quality}"); f = cache / f"{key}.avif"
    if not f.exists():
        raw = shared.raw(parts, t, size); q = {"detail": min(100, quality + 8), "linear": quality}.get(t["use"], quality)
        flat = raw[..., 3].min() == raw[..., 3].max(); im = Image.fromarray(raw[..., :3] if flat and raw[0, 0, 3] == 255 else raw)
        part = f"{f}.{os.getpid()}.{t['class']}.{t['layer']}"; b = io.BytesIO(); im.save(b, "AVIF", quality=q, subsampling="4:4:4", speed=6, max_threads=1); Path(part).write_bytes(b.getvalue()); os.replace(part, f)
    return f

def mean(b):                                  # what a picture shows until it has come: four bytes; colours weighed by how much of them is there
    a = np.asarray(Image.open(io.BytesIO(b)).convert("RGBA")).reshape(-1, 4).astype(float); w = a[:, 3:] + 1e-3; return bytes(int(round(v)) for v in (*((a[:, :3] * w).sum(0) / w.sum()), a[:, 3].mean()))

todo = info["pictures"]; pool = ThreadPoolExecutor(int(os.environ.get("SF_THREADS", "12"))); listed, bags = [], {}
if "sizes" in sys.argv[6:]:                   # for src/pictures.ts: a small one of each in a few files, and one file for each size above, named by what is in it
    steps = [[s for s in (256, 512, 1024, 2048, 4096) if s <= CLASSES[t["class"]]] for t in todo]
    small = list(pool.map(lambda t: make(t, 128), todo)); more = list(pool.map(lambda ts: [make(ts[0], s) for s in ts[1]], zip(todo, steps))); bag = [b""]
    for t, f, m, st in zip(todo, small, more, steps):
        b = f.read_bytes(); bag.append(b"") if len(bag[-1]) + len(b) > 1_000_000 else None
        listed.append({"class": t["class"], "layer": t["layer"], "use": t["use"], "small": [f"pic/small_{len(bag) - 1}.bin", len(bag[-1]), len(b)], "more": [[s, g.stat().st_size, f"pic/{g.name}"] for s, g in zip(st, m)]}); bag[-1] += b
        for g in m: (out / f"pic/{g.name}").exists() or os.link(g, out / f"pic/{g.name}")
    for i, b in enumerate(bag): (out / f"pic/small_{i}.bin").write_bytes(b)
    (out / "means.bin").write_bytes(b"".join(pool.map(lambda f: mean(f.read_bytes()), small)))
    (out / "pictures.json").write_text(json.dumps(listed)); print(f"  {len(listed)} pictures, small {sum(map(len, bag)) / 1e6:.0f} MB, all sizes {sum(x[1] for p in listed for x in p['more']) / 1e6:.0f} MB"); sys.exit()
files = list(pool.map(make, todo))
for t, f in zip(todo, files):
    b = f.read_bytes(); size = CLASSES[t["class"]]
    if size >= 1024: name = f"pic/{f.name}"; (out / name).write_bytes(b); at = 0
    else:
        bag = bags.setdefault(size, [b""])
        if len(bag[-1]) + len(b) > 4_000_000: bag.append(b"")
        at = len(bag[-1]); bag[-1] += b; name = f"pic/bag_{size}_{len(bag) - 1}.bin"
    listed.append({"class": t["class"], "layer": t["layer"], "use": t["use"], "file": name, "at": at, "bytes": len(b)})
for size, bag in bags.items():
    for i, b in enumerate(bag): (out / f"pic/bag_{size}_{i}.bin").write_bytes(b)
(out / "pictures.json").write_text(json.dumps(listed))
print(f"  {len(listed)} pictures, {sum(p['bytes'] for p in listed) / 1e6:.0f} MB")
