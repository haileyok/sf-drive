"""Pictures out of a GLB: python unbox.py <folder with manifest.json> <file.glb> ...
For files that bring materials of their own (signs, street). Their textures go to tex/, their materials into the manifest, the models are packed: then the page
unpacks them in its worker like all others, and the pictures can wait their turn."""
import fcntl, json, os, sys
from pathlib import Path
import glbpack

srgb = lambda c: round(255 * (12.92 * c if c <= .0031308 else 1.055 * c ** (1 / 2.4) - .055))


def unbox(data, tex):
    """GLB -> (packed GLB without pictures, {slot: material of the manifest})"""
    J, B = glbpack.split(data)
    if not J.get("images"):
        return glbpack.pack(data), {}
    name = {}
    for i, im in enumerate(J["images"]):
        v = J["bufferViews"][im["bufferView"]]
        name[i] = f"{im['name'].replace('_albedo', '_c')}.{im['mimeType'].split('/')[1]}"
        tex.mkdir(exist_ok=True)
        (tex / name[i]).write_bytes(B[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])
    pic = lambda t: "tex/" + name[J["textures"][t["index"]].get("extensions", {}).get("EXT_texture_webp", J["textures"][t["index"]])["source"]]
    mats = {}
    for m in J["materials"]:
        p = m.get("pbrMetallicRoughness", {})
        c = p.get("baseColorFactor", [1, 1, 1, 1])
        d = dict(color=pic(p["baseColorTexture"]) if "baseColorTexture" in p else "#" + "".join(f"{srgb(x):02x}" for x in c[:3]))
        if "normalTexture" in m:
            d["normal"] = pic(m["normalTexture"])
        if "metallicRoughnessTexture" in p:
            d["orm"] = pic(p["metallicRoughnessTexture"])
        else:
            d.update(roughness=round(p.get("roughnessFactor", 1), 3), metallic=round(p.get("metallicFactor", 1), 3))
        mats[m["name"]] = d
        for k in [k for k in m if k != "name"]:
            del m[k]
        m["pbrMetallicRoughness"] = {}
    for k in ("images", "textures", "samplers"):
        J.pop(k, None)
    for k in ("extensionsUsed", "extensionsRequired"):
        J[k] = [x for x in J.get(k, []) if x != "EXT_texture_webp"]
    # only what the models still name, in the order they name it
    used = sorted({a["bufferView"] for a in J["accessors"]})
    out, views = bytearray(), []
    for i in used:
        v = dict(J["bufferViews"][i])
        o = v.get("byteOffset", 0)
        while len(out) % 4:
            out.append(0)
        v["byteOffset"] = len(out)
        out += B[o:o + v["byteLength"]]
        views.append(v)
    for a in J["accessors"]:
        a["bufferView"] = used.index(a["bufferView"])
    J["bufferViews"], J["buffers"] = views, [dict(byteLength=len(out))]
    return glbpack.pack(glbpack.join(J, out)), mats


if __name__ == "__main__":
    folder, files = Path(sys.argv[1]), sys.argv[2:]
    f = folder / "manifest.json"
    with open(folder / ".manifest.kit.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(f.read_text())
        for g in files:
            old = (folder / g).read_bytes()
            new, mats = unbox(old, folder / "tex")
            t = folder / f".{g}.{os.getpid()}.tmp"
            t.write_bytes(new)
            os.replace(t, folder / g)
            for k, v in mats.items():
                d.setdefault("materials", {}).setdefault(k, v)  # what is there already stays: other kinds use it too
            print(f"{g}: {len(old) / 1e3:.0f} -> {len(new) / 1e3:.0f} k,", mats)
        t = folder / f".manifest.{os.getpid()}.tmp"
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, f)
