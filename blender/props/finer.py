"""The large pictures of the props once more, as AVIF: python finer.py <folder with the pictures> <list first.<hash>.json> [<other folder to write to>]
Half a street's megabytes are the large pictures that come while somebody looks around already. As AVIF they need about two thirds of the bytes of WebP for an
error that nobody sees (39 dB; what lies under alpha 0 counts for data, not for colour). Each goes into a file of its own with a piece of its hash in the name,
and the list says it as a third entry behind the small copy (`soft.of`), where src/props-dev/soft.ts finds it. A picture that gains nothing stays as it is.
Writes a new first.<hash>.json: put its name into FIRST_FILES of src/props-dev/loader.ts."""
import hashlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import bundle

WANT, ALPHA = 39.0, 45.0


def decibel(d):
    return 99.0 if not d.size else 10 * np.log10(255**2 / max(1e-9, float(np.mean(np.square(d)))))


def finer(path):
    im = Image.open(path)
    a = np.asarray(im.convert("RGBA")).astype(np.float32)
    seen = a[..., 3] > 0 if path.name.split(".")[0].endswith("_c") else np.ones(a.shape[:2], bool)
    for q in (50, 58, 66, 74, 82):
        out = io.BytesIO()
        im.save(out, "AVIF", quality=q, subsampling="4:4:4", speed=4)
        b = np.asarray(Image.open(io.BytesIO(out.getvalue())).convert("RGBA")).astype(np.float32) - a
        e = decibel(b[seen][:, :3]), decibel(b[..., 3])
        if e[0] >= WANT and e[1] >= ALPHA:
            break
    return (out.getvalue(), q, *e) if len(out.getvalue()) < .85 * path.stat().st_size else (None, q, *e)


if __name__ == "__main__":
    src, first = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    to = Path(sys.argv[3]) if len(sys.argv) > 3 else src
    (to / "tex").mkdir(exist_ok=True)
    of = first["soft"]["of"]
    before = after = 0
    with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as pool:
        for n, (data, q, rgb, alpha) in zip(of, pool.map(finer, [src / n for n in of])):
            size = (src / n).stat().st_size
            before += size
            after += len(data) if data else size
            of[n] = of[n][:2]
            if data:
                f = f"tex/{Path(n).name.split('.')[0]}.{hashlib.sha256(data).hexdigest()[:8]}.avif"
                bundle.put(to / f, data)
                of[n].append(f)
            print(f"{n} {size} -> {len(data) if data else 'stays'} q{q} {rgb:.1f} {alpha:.1f}", flush=True)
    data = json.dumps(first, separators=(",", ":")).encode()
    new = f"first.{hashlib.sha256(data).hexdigest()[:8]}.json"
    bundle.put(to / new, data)
    print(f"{before / 1e6:.1f} MB -> {after / 1e6:.1f} MB\nFIRST_FILES = \"{new}\"")
