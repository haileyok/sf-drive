"""Ground pictures with 1024 pixels a side in public/assets/ground/1k: what a visit begins with, until the large ones are there (and all that ?tex=1024 shows).
Every megabyte counts here, so they are packed harder. Run after the ground pictures change; delete the folder first to make all of them anew."""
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
