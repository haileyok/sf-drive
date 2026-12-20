"""Every picture of the props, small, in one file: python soft.py <folder with manifest.json>
A street needs some hundred and fifty of the pictures, fifty megabytes, and none of its things can be drawn before theirs are there. So the page fetches this one
file first and draws with small pictures; the large ones take their places later, the nearest first (src/props-dev/soft.ts). Run it after new pictures were
published; a picture that isn't in the file is fetched large at once, as before."""
import fcntl, hashlib, io, json, math, os, sys
from pathlib import Path
from PIL import Image

# side of a square of the same area
SIDE = [("tex/impostor_", 512), ("tex/leaves_", {"c": 512, "n": 256, "orm": 128}), ("tex/bark_", {"c": 256, "n": 256, "orm": 128}), ("tex/pole_wood", 512), ("tex/", {"c": 512, "n": 256, "orm": 256, "coat": 256})]


def side(name):
    kind = name.split(".")[0].rsplit("_", 1)[-1]
    s = next(v for k, v in SIDE if name.startswith(k))
    return s if isinstance(s, int) else s.get(kind, 256)


def small(path, name):
    im = Image.open(path)
    k = min(1, side(name) / math.sqrt(im.width * im.height))
    size = [max(4, round(v * k / 4) * 4) for v in im.size]
    im = im.resize(size, Image.LANCZOS) if tuple(size) != im.size else im
    out = io.BytesIO()
    im.save(out, "WEBP", quality=78, method=6, exact=True)  # exact: colour counts under alpha 0 too, which is depth or an edge that leaves share
    return out.getvalue()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    f = folder / "manifest.json"
    lists = [json.loads(p.read_text()) for p in (f, *sorted(folder.glob("trees.*.json")))]
    names = sorted({t for d in lists for m in d.get("materials", {}).values() for t in m.values() if isinstance(t, str) and t.startswith("tex/")})
    data, of = bytearray(), {}
    for n in names:
        if (folder / n).exists():
            b = small(folder / n, n)
            of[n] = [len(data), len(b)]
            data += b
    file = f"soft.{hashlib.sha256(data).hexdigest()[:8]}.bin"
    if not (folder / file).exists():
        t = folder / f".{file}.{os.getpid()}.tmp"
        t.write_bytes(data)
        os.replace(t, folder / file)
    with open(f.with_name(".manifest.kit.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(f.read_text())
        old = d.get("soft", {}).get("file")
        d["soft"] = dict(file=file, of=of)
        t = f.with_name(f".manifest.{os.getpid()}.tmp")
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, f)
    print(f"{file}: {len(of)} pictures, {sum((folder / n).stat().st_size for n in of) / 1e6:.1f} MB -> {len(data) / 1e6:.2f} MB; before: {old}")
