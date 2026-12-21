"""The cable cars -> the game: python cable_export.py <folder of the npz files> <folder with cable_c.png> <public/assets/props>
A file for each close-up form, one for all others together."""
import sys
from pathlib import Path
from PIL import Image
P_ = Path(__file__).resolve().parents[1]
sys.path += [str(P_), str(P_ / "kerb")]
import glb
from cable import LOOKS
from kerb_export import MATERIALS, part

if __name__ == "__main__":
    src, tex, out = map(Path, sys.argv[1:4])
    f = out / "tex/cable_c.webp"
    Image.open(tex / "cable_c.png").save(f, quality=90, method=6)
    ents, far, total = {}, [], f.stat().st_size
    for v in range(len(LOOKS)):
        n = f"cable_car.v{v}"
        l = [(f"{n}.l{q}", part(src / f"{n}.l{q}.npz")) for q in (0, 1, 2)]
        total += glb.write(out / f"{n}.glb", l[:1])[1]
        far += l[1:]
        ents[n] = glb.entry("cable_car.far.glb", l, near=f"{n}.glb")
        print(n, [e["tris"] for e in ents[n]["lods"]], ents[n]["size"], ents[n]["lods"][0]["slots"])
    l = [(f"cable_table.v0.l{q}", part(src / f"cable_table.v0.l{q}.npz")) for q in (0, 1, 2)]
    far += l
    ents["cable_table.v0"] = glb.entry("cable_car.far.glb", l)
    a = glb.write(out / "cable_car.far.glb", far)[1]
    lamp = lambda n: dict(color="tex/car_parts_c.webp", roughness=.15) | (dict(normal="tex/car_parts_n.webp") if n == "tail_light" else {})
    mats = {"cable": dict(color="tex/cable_c.webp", roughness=.26, mirror=True), "kerb": MATERIALS["kerb"], "kerb_glass": MATERIALS["kerb_glass"], "lamp_glow": MATERIALS["lamp_glow"], "head_light": lamp("head_light"), "tail_light": lamp("tail_light")}
    glb.publish(out, "rail", ents, {}, mats, drop=("cable_car.", "cable_table."))
    print(f"far {a / 1e6:.2f} MB, all {(total + a) / 1e6:.2f} MB gzipped, sheet {f.stat().st_size / 1e6:.2f} MB")
