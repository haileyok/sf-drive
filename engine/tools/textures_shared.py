"""What textures.py and ship_pictures.py share: a picture of a part, scaled to its class, its channels put together."""
import hashlib, json
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def plane(im, size):                      # one channel by itself, so that an opacity of 0 doesn't wipe out the others
    return im if im.size == (size, size) else im.resize((size, size), Image.LANCZOS)

def eight(im): return Image.fromarray((np.asarray(im).astype(np.float64) / 257).round().astype(np.uint8)) if im.mode.startswith("I") else im

def channel(parts, spec, size, default):
    if not spec: return Image.new("L", (size, size), default)
    f, c = (spec, 0) if isinstance(spec, str) else spec
    im = eight(Image.open(parts / f))
    if im.mode == "P": im = im.convert("RGBA")
    b = im.getbands(); return plane(im.getchannel(c if c < len(b) and len(b) > 1 else 0).convert("L"), size)

def files(t):
    f = t["from"]; return [f["file"]] if "file" in f else [v[0] if isinstance(v, list) else v for v in f.values() if isinstance(v, (str, list))]

def key(parts, t, size, version):
    h = hashlib.sha256(f"{version} {size} {t['use']} {json.dumps({k: v for k, v in t['from'].items() if not isinstance(v, (str, list))}, sort_keys=True)}".encode())
    for f in files(t): h.update((parts / f).read_bytes())
    h.update(json.dumps([v[1] for v in t["from"].values() if isinstance(v, list)]).encode()); return h.hexdigest()[:32]

def raw(parts, t, size):
    f = t["from"]
    if "file" in f: bands = [plane(b, size) for b in eight(Image.open(parts / f["file"])).convert("RGBA").split()]
    else:
        n = f.get("normal"); bands = [channel(parts, [n, 0] if n else None, size, 128), channel(parts, [n, 1] if n else None, size, 128), channel(parts, f.get("rough"), size, 255), channel(parts, f.get("metal"), size, 255 if f.get("metal") else 0)]
        if f.get("gl"): bands[1] = Image.eval(bands[1], lambda v: 255 - v)       # green up in the picture; ours grows with v, downwards
    return np.stack([np.asarray(b) for b in bands], -1).astype(np.uint8)
