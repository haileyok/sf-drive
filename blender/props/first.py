"""Less to fetch before anybody sees the street: python first.py <folder with manifest.json> [<other folder to write to>]
The same forms and pictures as in the files of the manifests, in smaller portions and with fewer bits. Everything goes into new files with a piece of their hash
in the name, and a list `first.<hash>.json` that src/props-dev/loader.ts names (FIRST_FILES) and lays over the manifests, kind by kind, as long as the kind is
still what it was when this ran (`was`). So nothing that others read is ever changed, and what was published anew counts at once, only larger, until this runs again.

  trees     LOD1 of each look on its own instead of all looks of a kind together
  kerb      LOD2 of everything (`light`), LOD1 by sort of thing (`mid`), LOD0 of each thing (`near`)
  cars, traffic, steel, poles     as they are, with coarser.py's fewer bits
  pictures  the small copies of soft.py as AVIF, which needs half the bytes of WebP for the same error at that size"""
import hashlib, io, json, math, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
import bundle, coarser, glbpack, soft

ROOT = Path(__file__).resolve().parents[2]
FINE, FAR = dict(step=.002, normal=10, uv=13, colour=6), dict(step=.004, normal=8, uv=12, colour=5)
# share of soft.py's side, and AVIF quality: single leaves are smaller than a texel of the small copy anyway
PICTURE = [("tex/leaves_", .8, 50), ("tex/bark_", 1, 50), ("tex/impostor_", 1, 50), ("tex/", 1, 60)]


def was(e):
    """what a kind is told by: src/props-dev/loader.ts makes the same line"""
    return "|".join([e["glb"], e.get("near", ""), e.get("light", ""), *(str(l["tris"]) for l in e["lods"])])


def picture(path, name):
    im = Image.open(path)
    share, quality = next(v[1:] for v in PICTURE if name.startswith(v[0]))
    k = min(1, soft.side(name) * share / math.sqrt(im.width * im.height))
    im = im.resize([max(4, round(v * k / 4) * 4) for v in im.size], Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "AVIF", quality=quality, speed=3)
    return out.getvalue()


def cut(job):
    path, nodes, bits = job
    data = glbpack.join(*bundle.only(*glbpack.split(glbpack.pack(path.read_bytes())), nodes)) if nodes else path.read_bytes()
    have = {n.get("name") for n in glbpack.split(data)[0]["nodes"]}
    assert not nodes or nodes <= have, f"{path.name}: {sorted(nodes - have)[:4]} missing"
    return coarser.squeeze(data, **bits)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    to = Path(sys.argv[2]) if len(sys.argv) > 2 else src
    m = json.loads((src / "manifest.json").read_text())
    trees = json.loads((src / re.search(r'TREE_FILES = "([^"]+)"', (ROOT / "src/props-dev/trees.ts").read_text())[1]).read_text())
    kinds = {k: v for k, v in m["kinds"].items() if v["family"] not in {t["family"] for t in trees["kinds"].values()}} | trees["kinds"]
    jobs = {}  # file -> (path, nodes, bits)
    out = {}

    def want(name, path, nodes, bits):
        a = jobs.setdefault(name, [src / path, set(), bits])
        assert a[0] == src / path
        a[1] |= nodes
        return name

    for k, e in kinds.items():
        n = [l["node"] for l in e["lods"]]
        base = k.split(".")[0]
        if e.get("far") and e.get("near"):
            out[k] = dict(glb=want(f"{k}.far", e["glb"], set(n[1:]), FAR))
        elif e["glb"] == "kerb.far.glb" and len(n) == 3:
            out[k] = dict(light=want("kerb.light", e["glb"], {n[2]}, FAR), mid=want(f"{base}.mid", e["glb"], {n[1]}, FAR))
            if not e.get("near"):
                out[k]["near"] = want(f"{k}.near", e["glb"], {n[0]}, FINE)
        elif e.get("light"):
            out[k] = dict(light=want("cars.light", e["light"], set(n[2:]), FAR))
        elif e["glb"] in ("traffic.first.glb", "steel.far.glb", "poles.far.glb"):
            out[k] = dict(glb=want(e["glb"][:-4], e["glb"], set(n[1:] if e.get("near") else n), FAR))
    names = [*{t: 1 for d in (m["materials"] | trees["materials"]).values() for t in d.values() if isinstance(t, str) and t.startswith("tex/")}]
    names = sorted(n for n in names if (src / n).exists())
    with ProcessPoolExecutor(6) as pool:
        made = dict(zip(jobs, pool.map(cut, [tuple(j) for j in jobs.values()], chunksize=2)))
        pics = list(pool.map(picture, [src / n for n in names], names))

    def lay(stem, data, end):
        f = f"{stem}.{hashlib.sha256(data).hexdigest()[:8]}.{end}"
        bundle.put(to / f, data)
        return f

    file = {n: lay(n, d, "glb") for n, d in made.items()}
    of, data = {}, bytearray()
    for n, b in zip(names, pics):
        of[n] = [len(data), len(b)]
        data += b
    d = dict(kinds={k: dict(was=was(kinds[k]), **{q: file[v] for q, v in o.items()}) for k, o in out.items()}, soft=dict(file=lay("soft", bytes(data), "bin"), type="image/avif", of=of))
    new = lay("first", json.dumps(d, separators=(",", ":")).encode(), "json")
    print(f"{len(file)} forms' files {sum(map(len, made.values())) / 1e6:.2f} MB, {len(of)} pictures {len(data) / 1e6:.2f} MB (before {(src / m['soft']['file']).stat().st_size / 1e6:.2f})\nFIRST_FILES = \"{new}\"")
