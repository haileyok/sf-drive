"""Built poles -> the game: python export.py <folder of the npz files> <public/assets/props> [--textures]
utility_pole.v0: plain, v1: with transformers. One far file with LOD1 and 2 of every look, one near file each."""
import re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glb

TEX = Path.home() / "scratch-ref/sf-drive/work/props/poles/tex"
MATERIALS = {n: dict(color=f"tex/{n}_c.webp", normal=f"tex/{n}_n.webp", orm=f"tex/{n}_orm.webp") for n in ("pole_wood", "pole_bits")}


def part(npz):
    d = np.load(npz)
    return {m: tuple(d[f"{m}|{x}"] for x in "vfnqc") for m in dict.fromkeys(k.split("|")[0] for k in d.files)}


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if "--textures" in sys.argv:
        (out / "tex").mkdir(parents=True, exist_ok=True)
        for n in MATERIALS:
            for k in ("c", "n", "orm"):
                f = out / "tex" / f"{n}_{k}.webp"
                im = Image.open(TEX / f"{n}_{k}.png").convert("RGB")
                if k != "c":
                    im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
                im.save(f, **(dict(quality=90, use_sharp_yuv=True, method=6) if k == "n" else dict(quality=90, method=6)))
                print(f.name, f.stat().st_size)
    ents, looks = {}, {}
    for v in (0, 1):
        key, far = f"utility_pole.v{v}", []
        names = sorted({m[1] for p in src.glob(f"v{v}.v*.l0.npz") if (m := re.match(r"(v\d+\.v\d+)\.l0", p.name))}, key=lambda s: int(s.split("v")[-1]))
        for i, s in enumerate(names):
            l = [(f"{key}.v{i}.l{k}", part(src / f"{s}.l{k}.npz")) for k in (0, 1, 2)]
            size, gz = glb.write(out / f"{key}.v{i}.glb", l[:1])
            far += l[1:]
            ents[f"{key}.v{i}"] = glb.entry(f"{key}.far.glb", l, near=f"{key}.v{i}.glb")
            print(f"{key}.v{i}: {[x['tris'] for x in ents[f'{key}.v{i}']['lods']]} triangles, near {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB")
        size, gz = glb.write(out / f"{key}.far.glb", far)
        print(f"{key}.far.glb: {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB")
        looks[key] = len(names)
    glb.publish(out, "poles", ents, looks, MATERIALS)
