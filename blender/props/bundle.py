"""Fewer files at the start: python bundle.py <folder with manifest.json> [family ...]
Every kind keeps its far form in a file of its own when it is published; a page then asks for dozens of small files at once, which a slow line or a tunnel
with a limit doesn't like. This joins them, a few files for each family, and points the manifest there. Close-up files stay as they are: they are fetched one by
one. Publishing a kind again takes it out of its bundle; run this again afterwards. Old files that nothing names any more are listed, not deleted (--clean does)."""
import fcntl, json, os, re, sys
from pathlib import Path
import glbpack

EXT = glbpack.EXT
# what stands in every second street; the rest of the family is fetched where it occurs
COMMON = r"(meter|hydrant|hydrant_awss|bench|bin|bike_rack|mailbox|fire_alarm_box|bus_stop_pole|bikeshare|delineator|paystation|news_rack|scooter|bollard|lamp_acorn|bus_shelter)\."
FAMILIES = ("traffic", "kerb", "steel", "poles", "cars")


def groups(family, kinds):
    """{bundle: [kinds]}"""
    if family == "traffic":  # the three bodies that stand in for all others until those are here (src/world/traffic/traffic.ts)
        cls = lambda e: "bus" if e["size"][2] > 8 else "van" if e["size"][1] > 2.2 else "car"
        first = {}
        for k in sorted(kinds):
            if re.fullmatch(r"car\.v\d+", k):
                first.setdefault(cls(kinds[k]), k)
        first = {n for k in first.values() for n in (k, k + ".wheel")}
        return {"traffic.first": [k for k in kinds if k in first], "traffic.far": [k for k in kinds if k not in first]}
    if family == "kerb":
        return {"kerb.far": [k for k in kinds if re.match(COMMON, k)]}
    return {f"{family}.far": list(kinds)}


def merge(datas):
    """packed GLBs -> one with all their nodes; materials of one name become one"""
    J = dict(asset=dict(version="2.0", generator="sf-drive props"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
    out, room, mats, used = bytearray(), 0, {}, {}
    for data in datas:
        G, B = glbpack.split(glbpack.pack(data))
        if G.get("images") or G.get("skins") or G.get("animations"):
            raise ValueError("pictures, skins and animations aren't joined")
        while len(out) % 4:
            out.append(0)
        room = -(-room // 4) * 4
        o0, r0, v0, a0, m0, n0 = len(out), room, len(J["bufferViews"]), len(J["accessors"]), len(J["meshes"]), len(J["nodes"])
        for v in G["bufferViews"]:
            e = v["extensions"][EXT]
            e["byteOffset"] = e.get("byteOffset", 0) + o0
            v["byteOffset"] = v.get("byteOffset", 0) + r0
            J["bufferViews"].append(v)
        out.extend(B[:G["buffers"][0]["byteLength"]])
        room += G["buffers"][1]["byteLength"]
        for a in G["accessors"]:
            a["bufferView"] += v0
            J["accessors"].append(a)
        name = [m.get("name") for m in G.get("materials", [])]
        for m in G.get("materials", []):
            mats.setdefault(m["name"], len(mats))
        for m in G["meshes"]:
            for p in m["primitives"]:
                p["attributes"] = {k: i + a0 for k, i in p["attributes"].items()}
                p["indices"] += a0
                if "material" in p:
                    p["material"] = mats[name[p["material"]]]
            J["meshes"].append(m)
        for n in G["nodes"]:
            if "mesh" in n:
                n["mesh"] += m0
            if "children" in n:
                n["children"] = [c + n0 for c in n["children"]]
            J["nodes"].append(n)
        J["scenes"][0]["nodes"] += [i + n0 for i in G["scenes"][G.get("scene", 0)]["nodes"]]
        for k in ("extensionsUsed", "extensionsRequired"):
            used.setdefault(k, {}).update(dict.fromkeys(G.get(k, [])))
    J.update({k: list(v) for k, v in used.items()})
    J["materials"] = [dict(name=m, pbrMetallicRoughness={}) for m in mats]
    J["buffers"] = [dict(byteLength=-(-len(out) // 4) * 4), dict(byteLength=room, extensions={EXT: dict(fallback=True)})]
    return glbpack.join(J, out)


def put(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    t = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    t.write_bytes(data)
    os.replace(t, path)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder, want = Path(args[0]), args[1:] or FAMILIES
    f = folder / "manifest.json"
    with open(f.with_name(".manifest.kit.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(f.read_text())
        before = {g for v in d["kinds"].values() for g in (v["glb"], v.get("near")) if g}
        for fam in want:
            kinds = {k: v for k, v in d["kinds"].items() if v["family"] == fam}
            for name, ks in groups(fam, kinds).items():
                files = sorted({kinds[k]["glb"] for k in ks})
                if len(files) < 2:
                    continue
                shared = {k for k, v in d["kinds"].items() if v["glb"] in files} - set(ks)
                nodes = {l["node"] for k in ks for l in kinds[k]["lods"]}
                data = merge([(folder / g).read_bytes() for g in files])
                have = {n["name"] for n in glbpack.split(data)[0]["nodes"] if "name" in n}
                lost = {l["node"] for k in ks for l in kinds[k]["lods"][1 if kinds[k].get("near") else 0:]} - have
                if lost or shared:
                    sys.exit(f"{name}: not joined, missing {sorted(lost)[:4]}, also used by {sorted(shared)[:4]}")
                put(folder / f"{name}.glb", data)
                for k in ks:
                    d["kinds"][k]["glb"] = f"{name}.glb"
                print(f"{name}: {len(files)} files, {sum((folder / g).stat().st_size for g in files if g != name + '.glb') / 1e6:.2f} MB -> {len(data) / 1e6:.2f} MB, {len(nodes)} forms")
        t = f.with_name(f".manifest.{os.getpid()}.tmp")
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, f)
        after = {g for v in d["kinds"].values() for g in (v["glb"], v.get("near")) if g}
        idle = sorted(g for g in before - after if (folder / g).exists())
        print("no longer named:", len(idle), " ".join(idle))
        if "--clean" in sys.argv:
            for g in idle:
                (folder / g).unlink()
