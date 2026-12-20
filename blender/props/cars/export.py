"""Built cars -> the game: python export.py <folder of the npz files> <public/assets/props> <body> ... [--textures] [--drive]
Every body gets parked_car.v<n>.far.glb (LOD1 and 2 of all its looks) and one parked_car.v<n>.v<look>.glb with LOD0.
With --drive: car.v<n>.glb, the ones in the traffic (src/world/traffic): body with its driver, one wheel as a kind of its own, lamps in slots of their own."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glb
import tex as sheet
from looks import DRIVE, PLAIN, VARIANT, WALK_IN

TEX = Path.home() / "scratch-ref/sf-drive/work/props/cars/tex"
SLOT = {"parts": "car_parts", "head_light": "head_light", "tail_light": "tail_light"}
MATERIALS = {
    "paint": dict(color="#ffffff", orm="tex/car_film_orm.webp", coat="tex/car_film_coat.webp", mirror=True),  # the game multiplies the car's colour in
    "car_parts": dict(color="tex/car_parts_c.webp", normal="tex/car_parts_n.webp", orm="tex/car_parts_orm.webp", mirror=True),
    "car_glass": dict(color="#0c1010", alpha=.42, roughness=.03, mirror=True),
    "car_glass_dark": dict(color="#060707", alpha=.86, roughness=.03, mirror=True),
    "lamp_clear": dict(color="#0a0c0d", alpha=.05, roughness=.03, mirror=True),
    "lamp_red": dict(color="#3a0204", alpha=.50, roughness=.03, mirror=True),
    "head_light": dict(color="tex/car_parts_c.webp", roughness=.15),
    "tail_light": dict(color="tex/car_parts_c.webp", normal="tex/car_parts_n.webp", roughness=.15),
    "cab_light": dict(color="tex/car_parts_c.webp", roughness=.3, emissive="#97855f"),  # lit day and night: the box on a cab, the strips in a bus
    "car_cover": dict(color="tex/car_cover_c.webp", normal="tex/car_cover_n.webp", orm="tex/car_cover_orm.webp"),
    "sign_led": dict(color="#40200a", roughness=.5, emissive="#e07f1c"),
}

MATERIALS.update({n: MATERIALS["tail_light" if n[0] in "tb" else "head_light"] for n in ("head", "tail", "brake", "blink_l", "blink_r", "reverse")})


def materials(parts_):
    """what the manifest needs, with the fixed paints of companies"""
    own = {m: dict(MATERIALS["paint"], color="#" + m[6:]) for _, p in parts_ for m in p if m.startswith("paint_")}
    return {**MATERIALS, **own}


def textures(out):
    (out / "tex").mkdir(parents=True, exist_ok=True)
    for n in ("car_film_orm", "car_film_coat", "car_parts_c", "car_parts_n", "car_parts_orm", "car_cover_c", "car_cover_n", "car_cover_orm"):
        im = Image.open(TEX / f"{n}.png").convert("RGB")
        im.save(out / "tex" / f"{n}.webp", **(dict(lossless=True, method=6) if n.endswith("_n") else dict(quality=86 if "cover" in n else 90, method=6)))
        print(n, im.size, (out / "tex" / f"{n}.webp").stat().st_size)


def part(npz, mid, dirt=.5):
    """one mesh per slot, with its origin on the ground `mid` metres behind the front end"""
    d = np.load(npz)
    q = lambda m: sheet.paint_uv(d[f"{m}|q"], dirt) if m.startswith("paint") else d[f"{m}|q"]
    return {SLOT.get(m, m): (d[f"{m}|v"] - [0, mid, 0], d[f"{m}|f"], d[f"{m}|n"], q(m), d[f"{m}|c"]) for m in dict.fromkeys(k.split("|")[0] for k in d.files)}


def fewer(p, lod, traffic=False):
    """The far forms in as few draws as they can do with. LOD1: paint, car_parts, car_glass. LOD2: paint, car_parts, the panes as something dark and glossy.
    Cars in the traffic keep `head` and `tail` in both, or the streets would be dark at night; a bus keeps its lit signs."""
    if not lod:
        return p
    to = {"lamp_clear": (None, None), "lamp_red": ("car_parts", "redlens"), "car_glass_dark": ("car_parts", "gloss"), "cab_light": ("head" if traffic else "car_parts", None), "brake": ("tail", None)}
    to.update({k: ("car_parts", None) for k in ("head_light", "tail_light", "reverse", "blink_l", "blink_r")})  # they share the sheet with car_parts
    if lod == 2:
        to["car_glass"] = ("car_parts", "gloss")
    out = {}
    for slot, (v, f, n, q, c) in p.items():
        slot, sw = to.get(slot, (slot, None))
        if slot:
            out.setdefault(slot, []).append((v, f, n, sheet.swatch(sw, len(v)) if sw else q, np.ones_like(c) if sw else c))
    join = lambda l: (np.concatenate([x[0] for x in l]), np.concatenate([x[1] + o for x, o in zip(l, np.cumsum([0] + [len(x[0]) for x in l]))]), *(np.concatenate([x[i] for x in l]) for i in (2, 3, 4)))
    return {k: join(l) for k, l in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path); ap.add_argument("out", type=Path); ap.add_argument("bodies", nargs="*"); ap.add_argument("--textures", action="store_true"); ap.add_argument("--drive", action="store_true")
    a = ap.parse_args()
    if a.textures:
        textures(a.out)
    for b in a.bodies if a.drive else ():
        key, s = f"car.v{DRIVE.index(b)}", a.folder / b
        info = json.loads(s.with_suffix(".json").read_text())
        mid = sum(info["axles"]) / 2
        body = [(f"{key}.l{k}", fewer(part(f"{s}{f'.l{k}' if k else ''}.npz", mid, info["look"]["dirt"]), k, True)) for k in (0, 1, 2)]
        wheel = [(f"{key}.wheel.l{k}", part(f"{s}.wheel{f'.l{k}' if k else ''}.npz", 0)) for k in (0, 1)]
        size, gz = glb.write(a.out / f"{key}.far.glb", body[1:] + wheel[1:])  # what the streets are filled with first
        size0, gz0 = glb.write(a.out / f"{key}.near.glb", body[:1] + wheel[:1])  # fetched when one of them comes close
        r = lambda *q: [round(float(x), 4) for x in q]
        e = glb.entry(f"{key}.far.glb", body, near=f"{key}.near.glb", wheels=[r(-x, z, mid - y) for x, y, z in info["hubs"]], radius=round(info["radius"], 4))
        e["min"][1], e["size"][1] = 0, e["max"][1]
        if b in WALK_IN or b == "coupe":
            e["share"] = .15 if b in WALK_IN else .35  # how often it drives by, unless traffic.ts says so itself
        glb.publish(a.out, "traffic", {key: e, f"{key}.wheel": glb.entry(f"{key}.far.glb", wheel, near=f"{key}.near.glb")}, None, materials(body), drop=(key + ".wheel",))
        print(key, b, [x["tris"] for x in e["lods"]], "wheel", [len(p["car_parts"][1]) for _, p in wheel], "wheels", e["wheels"], e["radius"], e["size"], f"far {size / 1e6:.2f} MB, near {size0 / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} and {gz0 / 1e6:.2f} MB", flush=True)
    for b in () if a.drive else a.bodies:
        n = VARIANT.index(b)
        key = f"parked_car.v{n}"
        stems = sorted((p.with_suffix("") for p in a.folder.glob(f"{b}*.json") if re.fullmatch(b + r"\d+", p.stem)), key=lambda p: (int(p.name[len(b):]) != PLAIN[b], int(p.name[len(b):])))  # beyond 70 m the game draws all looks as .v0
        far, ents = [], {}
        for i, s in enumerate(stems):
            info = json.loads(s.with_suffix(".json").read_text())
            l = [(f"{key}.v{i}.l{k}", fewer(part(f"{s}{f'.l{k}' if k else ''}.npz", info["length"] / 2, info["look"].get("dirt", .5)), k)) for k in (0, 1, 2)]
            size, gz = glb.write(a.out / f"{key}.v{i}.glb", l[:1])
            far += l[1:]
            ents[f"{key}.v{i}"] = glb.entry(f"{key}.far.glb", l, near=f"{key}.v{i}.glb", **({"own": True} if info["look"].get("cover") or info["body"] != b else {}))  # own: keeps its own form in the distance, where the others share one
            print(f"{key}.v{i} {s.name}: {[x['tris'] for x in ents[f'{key}.v{i}']['lods']]} triangles, near {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB", flush=True)
        size, gz = glb.write(a.out / f"{key}.far.glb", far)
        print(f"{key}.far.glb: {size / 1e6:.2f} MB, gzipped {gz / 1e6:.2f} MB")
        glb.publish(a.out, "cars", ents, {key: len(ents)}, materials(far), drop=(key + ".",))
