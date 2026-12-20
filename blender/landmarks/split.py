"""Takes the landmarks that hold all forms in one GLB apart: <name>.glb keeps the hull, <name>_near.glb gets the near form (docs/LANDMARKS.md).

  python blender/landmarks/split.py <landmarks folder> [name ...]      plain JSON and bytes, no Blender; entries that are split already stay as they are"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "props"))
import glbpack


def only(data, node):
    """the GLB with nothing but this node"""
    J, blob = glbpack.split(data)
    n = next(q for q in J["nodes"] if q.get("name") == node)
    mesh = J["meshes"][n["mesh"]]
    maps = {k: {} for k in ("materials", "accessors", "bufferViews", "textures", "images")}
    out = {k: [] for k in maps}
    body = bytearray()
    plain = [0]  # bytes in the buffer the unpacked views pretend to lie in

    def take(kind, i, fix):
        if i not in maps[kind]:
            q = json.loads(json.dumps(J[kind][i]))
            fix(q)
            maps[kind][i] = len(out[kind])
            out[kind].append(q)
        return maps[kind][i]

    def view(q):
        x = q.get("extensions", {}).get(glbpack.EXT)
        if x:
            q["byteOffset"] = plain[0]
            plain[0] += q["byteLength"] + -q["byteLength"] % 4
            a, q = x.get("byteOffset", 0), x
        else:
            a = q.get("byteOffset", 0)
        body.extend(b"\0" * (-len(body) % 4))
        q["byteOffset"] = len(body)
        body.extend(blob[a:a + q["byteLength"]])

    def acc(q):
        q["bufferView"] = take("bufferViews", q["bufferView"], view)

    def img(q):
        if "bufferView" in q:
            q["bufferView"] = take("bufferViews", q["bufferView"], view)

    def tex(q):
        if "source" in q:
            q["source"] = take("images", q["source"], img)
        for e in q.get("extensions", {}).values():
            if "source" in e:
                e["source"] = take("images", e["source"], img)

    def mat(q):
        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k.endswith("Texture"):
                        v["index"] = take("textures", v["index"], tex)
                    walk(v)
        walk(q)
    for p in mesh["primitives"]:
        p["attributes"] = {k: take("accessors", v, acc) for k, v in p["attributes"].items()}
        p["indices"] = take("accessors", p["indices"], acc)
        if "material" in p:
            p["material"] = take("materials", p["material"], mat)
    n = dict(n, mesh=0)
    n.pop("children", None)
    K = {k: v for k, v in J.items() if k in ("asset", "extensionsUsed", "extensionsRequired", "samplers")}
    K |= dict(scene=0, scenes=[dict(nodes=[0])], nodes=[n], meshes=[mesh], buffers=[dict(byteLength=len(body))] + ([dict(byteLength=plain[0], extensions={glbpack.EXT: dict(fallback=True)})] if plain[0] else []), **{k: v for k, v in out.items() if v})
    return glbpack.join(K, bytes(body))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    man = json.loads((d / "manifest.json").read_text())
    for k, e in man["kinds"].items():
        if e.get("forms") or len(e["lods"]) != 2 or (sys.argv[2:] and k not in sys.argv[2:]):
            continue
        data = (d / e["glb"]).read_bytes()
        near, hull = e["lods"]
        for f, node in ((f"{k}_near.glb", near["node"]), (e["glb"], hull["node"])):
            t = d / (f + ".tmp")
            t.write_bytes(only(data, node))
            t.write_bytes(glbpack.pack(t.read_bytes()))
            t.replace(d / f)
            print(f, (d / f).stat().st_size)
        e["forms"] = [dict(near, glb=f"{k}_near.glb", to=near.get("to", 350))]
        e["lods"] = [hull]
    t = d / "manifest.json.tmp"
    t.write_text(json.dumps(man, separators=(",", ":")))
    t.replace(d / "manifest.json")
