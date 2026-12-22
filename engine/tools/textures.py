"""Scales a scene's pictures to their class, packs them (texpack.cpp) and lines them up as the layers of the arrays that the page loads: tex_<size>.bin, each layer with all
its smaller steps, one after the other. What has been packed before comes from the cache.
textures.py <scene folder> <parts folder> <engine folder>"""
import importlib.util, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("textures_shared", Path(__file__).parent / "textures_shared.py"); shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
scene, parts, base = map(Path, sys.argv[1:4])
cache = base / "cache/bc7"; cache.mkdir(parents=True, exist_ok=True)
info = json.loads((scene / "scene.json").read_text())
CLASSES = info["classes"]
VERSION = "2"

def make(t):
    size = CLASSES[t["class"]]; out = cache / f"{shared.key(parts, t, size, VERSION)}.bc7"
    if out.exists(): return out
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".rgba", delete=False) as tmp: tmp.write(shared.raw(parts, t, size).tobytes())
    part = str(out) + f".{os.getpid()}.{t['class']}.{t['layer']}.part"
    try:
        subprocess.run([base / "bin/texpack", tmp.name, str(size), t["use"], part], check=True); os.replace(part, out)
    finally: os.unlink(tmp.name)
    return out

todo = info["pictures"]; done = 0
with ThreadPoolExecutor(int(os.environ.get("SF_THREADS", "10"))) as pool: paths = list(pool.map(make, todo))
for c, size in enumerate(CLASSES):
    mine = sorted((t["layer"], p) for t, p in zip(todo, paths) if t["class"] == c)
    with open(scene / f"tex_{size}.bin", "wb") as o:
        for _, p in mine: o.write(p.read_bytes())
print(f"  {len(todo)} pictures, {sum((scene / f'tex_{s}.bin').stat().st_size for s in CLASSES) / 1e6:.0f} MB packed")
