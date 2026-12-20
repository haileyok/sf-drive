"""Built cars -> the game: python export.py <folder of the npz files> <public/assets/props> <body> ... [--textures]
Every body gets parked_car.v<n>.far.glb (LOD1 and 2 of all its looks) and one parked_car.v<n>.v<look>.glb with LOD0."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glb
from looks import VARIANT

TEX = Path.home() / "scratch-ref/sf-drive/work/props/cars/tex"
SLOT = {"parts": "car_parts", "head_light": "head_light", "tail_light": "tail_light"}
MATERIALS = {
    "paint": dict(color="#ffffff", orm="tex/car_paint_orm.webp", coat="tex/car_paint_coat.webp", mirror=True),  # the game multiplies the car's colour in
    "car_parts": dict(color="tex/car_parts_c.webp", normal="tex/car_parts_n.webp", orm="tex/car_parts_orm.webp", mirror=True),
    "car_glass": dict(color="#0c1010", alpha=.42, roughness=.03, mirror=True),
    "car_glass_dark": dict(color="#060707", alpha=.86, roughness=.03, mirror=True),
    "lamp_clear": dict(color="#0a0c0d", alpha=.05, roughness=.03, mirror=True),
    "lamp_red": dict(color="#3a0204", alpha=.50, roughness=.03, mirror=True),
    "head_light": dict(color="tex/car_parts_c.webp", roughness=.15),
    "tail_light": dict(color="tex/car_parts_c.webp", normal="tex/car_parts_n.webp", roughness=.15),
}


def textures(out):
    (out / "tex").mkdir(parents=True, exist_ok=True)
    for n in ("car_paint_orm", "car_paint_coat", "car_parts_c", "car_parts_n", "car_parts_orm"):
        im = Image.open(TEX / f"{n}.png").convert("RGB")
        im.save(out / "tex" / f"{n}.webp", **(dict(lossless=True, method=6) if n.endswith("_n") else dict(quality=90, method=6)))
        print(n, im.size, (out / "tex" / f"{n}.webp").stat().st_size)


def part(npz, half):
    d = np.load(npz)
    return {SLOT.get(m, m): (d[f"{m}|v"] - [0, half, 0], *(d[f"{m}|{x}"] for x in "fnqc")) for m in dict.fromkeys(k.split("|")[0] for k in d.files)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path); ap.add_argument("out", type=Path); ap.add_argument("bodies", nargs="*"); ap.add_argument("--textures", action="store_true")
    a = ap.parse_args()
    if a.textures:
        textures(a.out)
    for b in a.bodies:
        n = VARIANT.index(b)
        key = f"parked_car.v{n}"
        stems = sorted((p.with_suffix("") for p in a.folder.glob(f"{b}*.json") if re.fullmatch(b + r"\d+", p.stem)), key=lambda p: int(p.name[len(b):]))
        far, ents = [], {}
        for i, s in enumerate(stems):
            info = json.loads(s.with_suffix(".json").read_text())
            l = [(f"{key}.v{i}.l{k}", part(f"{s}{f'.l{k}' if k else ''}.npz", info["length"] / 2)) for k in (0, 1, 2)]
            size, gz = glb.write(a.out / f"{key}.v{i}.glb", l[:1])
            far += l[1:]
            ents[f"{key}.v{i}"] = glb.entry(f"{key}.far.glb", l, near=f"{key}.v{i}.glb")
            print(f"{key}.v{i} {s.name}: {[x['tris'] for x in ents[f'{key}.v{i}']['lods']]} triangles, near {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB", flush=True)
        size, gz = glb.write(a.out / f"{key}.far.glb", far)
        print(f"{key}.far.glb: {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB")
        glb.publish(a.out, "cars", ents, {key: len(ents)}, MATERIALS, drop=(key + ".",))
