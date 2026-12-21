"""The pictures of the looks once more, as AVIF, beside the WebPs that export.py wrote:  py finer.py <folder> [at once] [one look …]
Made from the baked picture and not from the WebP. The first quality that is as near to it as the WebP is, in colour at least 40 dB (41 dB everywhere saved an eighth only: these WebPs
are small already); what saves less than 15 % is left out. Nothing refers to them: avif.json says which file stands for which WebP. `py finer.py <folder> --use` puts their names into people.json."""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from export import half, put, srgb
from mh import WORK


def decibel(a, b): return 10 * np.log10(255 ** 2 / max(1e-9, float(np.mean(np.square(a.astype(np.float32) - b)))))


def fine(a, b):
    """how much of the finest structure (pores, threads, single hairs) is lost, 0 to 1, every little square counting the same: a decibel only sees the big edges, and at the same number of them
    AVIF had wiped the pores off every face"""
    from scipy.ndimage import gaussian_filter, uniform_filter
    h = lambda q: q - gaussian_filter(q, (1.2, 1.2, 0)); A, B = h(a[..., :3].astype(np.float32)), h(b[..., :3].astype(np.float32)); m = lambda q: uniform_filter(np.square(q).sum(-1), 16)[8::16, 8::16]; e = m(A); on = e > .5; return float(np.minimum(m(A - B)[on] / e[on], 1).mean()) if on.any() else 0.


def finer(folder, name, pictures, k):
    z = np.load(WORK + f"baked/{name}/baked.npz"); o = []
    for what, at in pictures.items():
        if what == "bump" and k == 0: continue                                   # pores and threads: AVIF needs the same room for them as WebP, and wipes them off below that
        a = z[f"{what}{k}"]; a = srgb(a) if what == "colour" else half(a) if k and what in ("bump", "hollow") else a; a = np.asarray(Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB")); im = Image.fromarray(a); had = os.path.getsize(f"{folder}/{at}"); old = np.asarray(Image.open(f"{folder}/{at}").convert("RGB")); was = decibel(old, a); want = max(was, 40.) if what == "colour" else was
        lost = fine(a, old)
        for q in (26, 32, 38, 44, 50, 58, 66, 74, 82, 90):
            b = io.BytesIO(); im.save(b, "AVIF", quality=q, subsampling="4:4:4", speed=4); new = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")); e = decibel(new, a)
            if len(b.getvalue()) > .85 * had or e >= want and fine(a, new) <= lost + .01: break
        d = b.getvalue(); f = None
        if len(d) < .85 * had: h = put(folder, at.rsplit(".", 2)[0], "avif", d); f = h
        o.append((at, f, had, len(d), q, was, e, lost, fine(a, new)))
    return o


if __name__ == "__main__":
    folder = sys.argv[1]; d = json.load(open(folder + "/people.json"))
    if "--use" in sys.argv:
        of = json.load(open(folder + "/avif.json"))
        for p in [l["pictures"] for l in d["looks"]] + [f["pictures"] for l in d["looks"] for f in l["forms"] if f and "pictures" in f]:
            for k in p: p[k] = of.get(p[k], p[k])
        json.dump(d, open(folder + "/people.json.part", "w"), separators=(",", ":")); os.replace(folder + "/people.json.part", folder + "/people.json"); sys.exit()
    only = sys.argv[3:]; jobs = []
    for l in d["looks"]:
        if only and l["name"] not in only: continue
        jobs.append((l["name"], l["pictures"], 1)); jobs += [(l["name"], l["forms"][0]["pictures"], 0)] if l["forms"][0] and "pictures" in l["forms"][0] else []
    of = json.load(open(folder + "/avif.json")) if only and os.path.exists(folder + "/avif.json") else {}; a = b = 0          # the names are made of the contents: what was found for the other looks still holds
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
        for r in pool.map(finer, [folder] * len(jobs), *zip(*jobs)):
            for at, f, had, now, q, was, e, l0, l1 in r:
                a += had; b += now if f else had; print(f"{at} {had} -> {now if f else 'stays'} q{q} webp {was:.1f} dB, avif {e:.1f} dB, lost {l0:.2f} and {l1:.2f}", flush=True)
                if f: of[at] = f
    json.dump(of, open(folder + "/avif.json", "w"), separators=(",", ":")); print(f"{len(of)} pictures, {a / 1e6:.1f} MB -> {b / 1e6:.1f} MB")
