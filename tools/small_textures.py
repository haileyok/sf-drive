"""Ground pictures with 1024 pixels a side in public/assets/ground/1k: what comes after the first picture, until the large ones are there (and all that ?tex=1024 shows);
and all of them with 512 in one file, first.bin, which a visit begins with (src/core/textures.ts, openBundle: length of the list, the list {name: [from, bytes]}, the pictures).
Every megabyte counts here, so they are packed harder. Run after the ground pictures change; delete the folder first to make all of them anew."""
import io
import json
import struct
import sys
from pathlib import Path
from PIL import Image

src = Path(sys.argv[1] if len(sys.argv) > 1 else "public/assets/ground")
out = src / "1k"
out.mkdir(exist_ok=True)
a = b = 0
for f in sorted(src.glob("*.webp")):
    t = out / f.name
    a += f.stat().st_size
    if not t.exists() or t.stat().st_mtime < f.stat().st_mtime:
        im = Image.open(f)
        im.resize((1024, 1024), Image.LANCZOS).save(t.with_suffix(".tmp"), "WEBP", quality=72, method=5)
        t.with_suffix(".tmp").replace(t)
    b += t.stat().st_size
print(f"{a / 1e6:.1f} MB -> {b / 1e6:.1f} MB")

names = sorted(src.glob("[0-9]*_[cdh].webp"), key=lambda f: (int(f.stem.split("_")[0]), f.stem))
if not (src / "first.bin").exists() or (src / "first.bin").stat().st_mtime < max(f.stat().st_mtime for f in names):
    of, data = {}, bytearray()
    for f in names:
        t = io.BytesIO()
        Image.open(f).resize((512, 512), Image.LANCZOS).save(t, "WEBP", quality=72, method=6)
        of[f.name] = [len(data), len(t.getvalue())]
        data += t.getvalue()
    head = json.dumps(of, separators=(",", ":")).encode()
    (src / "first.bin.tmp").write_bytes(struct.pack("<I", len(head)) + head + data)
    (src / "first.bin.tmp").replace(src / "first.bin")
print(f"first.bin {(src / 'first.bin').stat().st_size / 1e6:.1f} MB")
