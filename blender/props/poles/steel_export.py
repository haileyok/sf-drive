"""Built steel poles, lamps, lights -> the game: python steel_export.py <folder of the npz files> <public/assets/props> [--textures]"""
import json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glb

TEX = Path.home() / "scratch-ref/sf-drive/work/props/poles/tex"
T = lambda n: dict(color=f"tex/{n}_c.webp", normal=f"tex/{n}_n.webp", orm=f"tex/{n}_orm.webp")
MATERIALS = {"steel_skin": T("steel_skin"), "steel_bits": T("steel_bits"), **{n: T("steel_bits") for n in ("lamp_glow", "lens_red", "lens_yellow", "lens_green")},
             **{n: dict(color="#151413", roughness=.4) for n in ("ped_hand", "ped_walk", "ped_count")}}


def part(npz):
    d = np.load(npz)
    return {m: tuple(d[f"{m}|{x}"] for x in "vfnqc") for m in dict.fromkeys(k.split("|")[0] for k in d.files)}


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if "--textures" in sys.argv:
        (out / "tex").mkdir(parents=True, exist_ok=True)
        for n in ("steel_skin", "steel_bits"):
            for k in ("c", "n", "orm"):
                f = out / "tex" / f"{n}_{k}.webp"
                im = Image.open(TEX / f"{n}_{k}.png").convert("RGB")
                if k != "c":
                    im = im.resize((1024, 1024), Image.LANCZOS)
                im.save(f, **(dict(quality=90, use_sharp_yuv=True, method=6) if k == "n" else dict(quality=90, method=6)))
                print(f.name, im.size, f.stat().st_size)
    by = {}
    for p in src.glob("*.l0.npz"):
        k, v, i = re.match(r"(\w+)\.v(\d+)\.v(\d+)\.l0", p.name).groups()
        by.setdefault((k, int(v)), []).append(int(i))
    ents, looks, total = {}, {}, 0
    for (k, v), ix in sorted(by.items()):
        key, far = f"{k}.v{v}", []
        for i in sorted(ix):
            name = f"{key}.v{i}" if len(ix) > 1 else key  # the game asks for a look only where there are two or more
            l = [(f"{name}.l{q}", part(src / f"{key}.v{i}.l{q}.npz")) for q in (0, 1, 2)]
            size, _ = glb.write(out / f"{name}.glb", l[:1])
            total += size
            far += l[1:]
            ents[name] = glb.entry(f"{key}.far.glb", l, near=f"{name}.glb")
        total += glb.write(out / f"{key}.far.glb", far)[0]
        if len(ix) > 1:
            looks[key] = len(ix)
    glb.publish(out, "steel", ents, looks, MATERIALS)
    print(len(ents), "looks of", len(looks), f"kinds, {total / 1e6:.2f} MB")
