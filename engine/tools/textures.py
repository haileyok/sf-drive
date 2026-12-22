"""Scales a scene's pictures to their class, packs them (texpack.cpp) and lines them up as the layers of the arrays that the page loads: tex_<size>.bin, each layer with all
its smaller steps, one after the other. What has been packed before comes from the cache.
textures.py <scene folder> <parts folder> <engine folder>"""
import hashlib, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
scene, parts, base = map(Path, sys.argv[1:4])
cache = base / "cache/bc7"; cache.mkdir(parents=True, exist_ok=True)
info = json.loads((scene / "scene.json").read_text())
CLASSES = info["classes"]
VERSION = "2"

def plane(im, size):                      # one channel by itself, so that an opacity of 0 doesn't wipe out the others
    return im if im.size == (size, size) else im.resize((size, size), Image.LANCZOS)

def channel(spec, size, default):
    if not spec: return Image.new("L", (size, size), default)
    f, c = (spec, 0) if isinstance(spec, str) else spec
    im = Image.open(parts / f)
    if im.mode.startswith("I;16") or im.mode == "I": im = Image.fromarray((np.asarray(im).astype(np.float64) / 257).round().astype(np.uint8))
    if im.mode == "P": im = im.convert("RGBA")
    b = im.getbands(); return plane(im.getchannel(c if c < len(b) and len(b) > 1 else 0).convert("L"), size)

def files(t):
    f = t["from"]; return [f["file"]] if "file" in f else [v[0] if isinstance(v, list) else v for v in f.values() if isinstance(v, (str, list))]

def make(t):
    size = CLASSES[t["class"]]; h = hashlib.sha256(f"{VERSION} {size} {t['use']} {json.dumps({k: v for k, v in t['from'].items() if not isinstance(v, (str, list))}, sort_keys=True)}".encode())
    for f in files(t): h.update((parts / f).read_bytes())
    h.update(json.dumps([v[1] for v in t["from"].values() if isinstance(v, list)]).encode())
    out = cache / f"{h.hexdigest()[:32]}.bc7"
    if out.exists(): return out
    f = t["from"]
    if "file" in f:
        im = Image.open(parts / f["file"])
        if im.mode.startswith("I"): im = Image.fromarray((np.asarray(im).astype(np.float64) / 257).round().astype(np.uint8))
        im = im.convert("RGBA"); bands = [plane(b, size) for b in im.split()]
    else:
        bands = [channel([f["normal"], 0] if f.get("normal") else None, size, 128), channel([f["normal"], 1] if f.get("normal") else None, size, 128), channel(f.get("rough"), size, 255), channel(f.get("metal"), size, 255 if f.get("metal") else 0)]
        if f.get("gl"): bands[1] = Image.eval(bands[1], lambda v: 255 - v)       # green up in the picture; ours grows with v, downwards
    raw = np.stack([np.asarray(b) for b in bands], -1).astype(np.uint8)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".rgba", delete=False) as tmp: tmp.write(raw.tobytes())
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
