"""The pictures of a scene for the line: scaled to their class and put together as textures.py does it, but as AVIF without colour thinning. What is small goes into one file per class
and use, so that there aren't thousands.   ship_pictures.py <scene> <parts> <engine> <out> <quality>"""
import importlib.util, io, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
scene, parts, base, out, quality = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
spec = importlib.util.spec_from_file_location("textures_shared", Path(__file__).parent / "textures_shared.py"); shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
info = json.loads((scene / "scene.json").read_text()); CLASSES = info["classes"]; cache = base / "cache/avif"; cache.mkdir(parents=True, exist_ok=True)

def make(t):
    size = CLASSES[t["class"]]; key = shared.key(parts, t, size, f"avif2 {quality}"); f = cache / f"{key}.avif"
    if not f.exists():
        raw = shared.raw(parts, t, size); q = {"detail": min(100, quality + 8), "linear": quality}.get(t["use"], quality)
        flat = raw[..., 3].min() == raw[..., 3].max(); im = Image.fromarray(raw[..., :3] if flat and raw[0, 0, 3] == 255 else raw)
        part = f"{f}.{os.getpid()}.{t['class']}.{t['layer']}"; b = io.BytesIO(); im.save(b, "AVIF", quality=q, subsampling="4:4:4", speed=6, max_threads=1); Path(part).write_bytes(b.getvalue()); os.replace(part, f)
    return f

todo = info["pictures"]
with ThreadPoolExecutor(int(os.environ.get("SF_THREADS", "12"))) as pool: files = list(pool.map(make, todo))
listed, bags = [], {}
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
