"""Built things of the kerb -> the game: python kerb_export.py <folder of the npz files> <public/assets/props> [kind ...] [--textures]
Kinds whose near forms are heavy get a file for each look, the others one file with everything."""
import re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glb

TEX = Path.home() / "scratch-ref/sf-drive/work/props/kerb/tex"
NEWS = TEX.parent / "news"
T = lambda n: dict(color=f"tex/{n}_c.webp", normal=f"tex/{n}_n.webp", orm=f"tex/{n}_orm.webp")
MATERIALS = {"kerb": T("kerb") | dict(mirror=True), "steel_skin": T("steel_skin"), "steel_bits": T("steel_bits"), "lamp_glow": T("steel_bits"),
             "kerb_glass": dict(color="#1a2223", alpha=.22, roughness=.04, mirror=True), "roof_red": dict(color="#8e1420", alpha=.72, roughness=.18, mirror=True), "kerb_ad": dict(color="tex/kerb_ad_c.webp", roughness=.22), "flags": dict(color="tex/flags_c.webp", roughness=.85),
             "news": T("news") | dict(mirror=True),
             "kerb_lit": dict(color="tex/kerb_c.webp", roughness=.4, emissive="#8a8a86"),
             "kerb_deep": T("kerb") | dict(mirror=True, emissive="#130f0c")}
HEAVY = 40000


def part(npz):
    d = np.load(npz)
    return {m: tuple(d[f"{m}|{x}"] for x in "vfnqc") for m in dict.fromkeys(k.split("|")[0] for k in d.files)}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, out, want = Path(args[0]), Path(args[1]), args[2:]
    if "--textures" in sys.argv:
        (out / "tex").mkdir(parents=True, exist_ok=True)
        for k in ("c", "n", "orm"):
            f = out / "tex" / f"kerb_{k}.webp"
            Image.open(TEX / f"kerb_{k}.png").convert("RGB").save(f, **(dict(quality=90, use_sharp_yuv=True, method=6) if k == "n" else dict(quality=90, method=6)))
            print(f.name, f.stat().st_size)
        for k in ("c", "n", "orm"):
            f = out / "tex" / f"news_{k}.webp"
            Image.open(NEWS / f"news_{k}.png").convert("RGB").save(f, quality=90, method=6, **(dict(use_sharp_yuv=True) if k == "n" else {}))
            print(f.name, f.stat().st_size)
        for k in ("kerb_ad", "flags"):
            f = out / "tex" / f"{k}_c.webp"
            Image.open(TEX / f"{k}_c.png").save(f, quality=88, method=6)
            print(f.name, f.stat().st_size)
    by = {}
    for p in src.glob("*.l0.npz"):
        k, v, i = re.match(r"(\w+)\.v(\d+)\.v(\d+)\.l0", p.name).groups()
        if not want or k in want:
            by.setdefault(k, {}).setdefault(int(v), []).append(int(i))
    for k, vs in sorted(by.items()):
        ents, looks, far, near = {}, {}, [], {}
        for v, ix in sorted(vs.items()):
            for i in sorted(ix):
                name = f"{k}.v{v}.v{i}" if len(ix) > 1 else f"{k}.v{v}"
                near[name] = [(f"{name}.l{q}", part(src / f"{k}.v{v}.v{i}.l{q}.npz")) for q in (0, 1, 2)]
            if len(ix) > 1:
                looks[f"{k}.v{v}"] = len(ix)
        heavy = sum(len(q[1]) for l in near.values() for q in l[0][1].values()) > HEAVY
        total = 0
        for name, l in near.items():
            if heavy:
                total += glb.write(out / f"{name}.glb", l[:1])[1]
            far += l[1:] if heavy else l
            ents[name] = glb.entry(f"{k}.far.glb" if heavy else f"{k}.glb", l, **({"near": f"{name}.glb"} if heavy else {}))
        total += glb.write(out / (f"{k}.far.glb" if heavy else f"{k}.glb"), far)[1]
        slots = {s for e in ents.values() for l in e["lods"] for s in l["slots"]}
        glb.publish(out, "kerb", ents, looks, {m: MATERIALS[m] for m in slots}, drop=(k + ".",))
        print(f"{k}: {len(ents)} looks, {[x['tris'] for x in next(iter(ents.values()))['lods']]}, {total / 1e6:.2f} MB gzipped", flush=True)
