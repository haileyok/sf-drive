"""Fewer files at the start: python bundle.py <folder with manifest.json> [family ...]
Every kind keeps its far form in a file of its own when it is published; a page then asks for dozens of small files at once, which a slow line or a tunnel
with a limit doesn't like. This joins them, a few files for each family, and points the manifest there. Close-up files stay as they are: they are fetched one by
one. Publishing a kind again takes it out of its bundle; run this again afterwards. Old files that nothing names any more are listed, not deleted (--clean does)."""
import fcntl, hashlib, json, os, re, sys
from pathlib import Path
import glbpack

EXT = glbpack.EXT
# what stands in every second street; the rest of the family is fetched where it occurs. The second file comes after the first picture (LATE in src/world/props.ts)
COMMON = r"(meter|hydrant|hydrant_awss|bench|bin|bike_rack|mailbox|fire_alarm_box|bus_stop_pole|bikeshare)\."
LATER = r"(delineator|paystation|news_rack|bollard|lamp_acorn|bus_shelter)\."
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
        return {"kerb.far": [k for k in kinds if re.match(COMMON, k)], "street.far": [k for k in kinds if re.match(LATER, k)]}
    return {f"{family}.far": list(kinds)}


def only(G, B, names):
    """a packed GLB with these nodes alone: a bundle still holds the old forms of what was published again"""
    nodes = [i for i in G["scenes"][G.get("scene", 0)]["nodes"] if G["nodes"][i].get("name") in names]
    if len(nodes) == len(G["nodes"]):
        return G, B
    if any("children" in G["nodes"][i] for i in nodes):
        raise ValueError("nodes with children aren't taken apart")
    G["nodes"] = [G["nodes"][i] for i in nodes]
    G["scenes"][G.get("scene", 0)]["nodes"] = list(range(len(nodes)))
    new = lambda used: {i: k for k, i in enumerate(sorted(used))}
    meshes = new({n["mesh"] for n in G["nodes"]})
    G["meshes"] = [G["meshes"][i] for i in meshes]
    prims = [q for m in G["meshes"] for q in m["primitives"]]
    accs = new({i for q in prims for i in (q["indices"], *q["attributes"].values())})
    views = new({G["accessors"][i]["bufferView"] for i in accs})
    for n in G["nodes"]:
        n["mesh"] = meshes[n["mesh"]]
    for q in prims:
        q["indices"], q["attributes"] = accs[q["indices"]], {k: accs[i] for k, i in q["attributes"].items()}
    G["accessors"] = [dict(G["accessors"][i], bufferView=views[G["accessors"][i]["bufferView"]]) for i in accs]
    out, room, kept = bytearray(), 0, []
    for i in views:
        v = G["bufferViews"][i]
        e = v["extensions"][EXT]
        while len(out) % 4:
            out.append(0)
        room = -(-room // 4) * 4
        a = e.get("byteOffset", 0)
        data = B[a:a + e["byteLength"]]
        e["byteOffset"], v["byteOffset"] = len(out), room
        out.extend(data)
        room += v["byteLength"]
        kept.append(v)
    G["bufferViews"] = kept
    while len(out) % 4:
        out.append(0)
    G["buffers"][0]["byteLength"], G["buffers"][1]["byteLength"] = len(out), room
    return G, bytes(out)


def merge(datas, names):
    """packed GLBs -> one with the nodes of these names (one set for each file); materials of one name become one"""
    J = dict(asset=dict(version="2.0", generator="sf-drive props"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
    out, room, mats, used = bytearray(), 0, {}, {}
    for data, own in zip(datas, names):
        G, B = only(*glbpack.split(glbpack.pack(data)), own)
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


def halves(folder, kinds):
    """Parked cars once more in two files: LOD2 and LOD3 (`light`), which a street needs before anything is drawn, and LOD1 (`mid`, from 16 to 45 m, 70 % of the
    bytes), which may come later. `glb` still has all three, for pages that don't know this."""
    ks = [k for k, v in kinds.items() if len(v["lods"]) == 4 and v.get("near")]
    files = sorted({kinds[k]["glb"] for k in ks})
    packs = [(folder / f).read_bytes() for f in files]
    for key, lods in (("mid", slice(1, 2)), ("light", slice(2, 4))):
        want = [{l["node"] for k in ks if kinds[k]["glb"] == f for l in kinds[k]["lods"][lods]} for f in files]
        data = merge(packs, want)
        lost = set().union(*want) - {n["name"] for n in glbpack.split(data)[0]["nodes"]}
        if lost:
            sys.exit(f"cars.{key}: not split, missing {sorted(lost)[:4]}")
        yield key, ks, data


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
        before = {g for v in d["kinds"].values() for g in (v["glb"], v.get("light"), v.get("mid"), v.get("near")) if g}
        shrunk = []  # bundles that others still read until the new manifest is there: written after it
        for fam in want:
            kinds = {k: v for k, v in d["kinds"].items() if v["family"] == fam}
            for name, ks in groups(fam, kinds).items():
                files = sorted({kinds[k]["glb"] for k in ks})
                shared = {k for k, v in d["kinds"].items() if v["glb"] in files} - set(ks)
                if len(files) < 2 and not (shared and files):
                    continue
                nodes = {l["node"] for k in ks for l in kinds[k]["lods"]}
                data = merge([(folder / g).read_bytes() for g in files], [{l["node"] for k in ks if kinds[k]["glb"] == g for l in kinds[k]["lods"]} for g in files])
                have = [n["name"] for n in glbpack.split(data)[0]["nodes"] if "name" in n]
                if len(have) != len(set(have)):
                    sys.exit(f"{name}: not joined, a form is in it twice")
                have = set(have)
                lost = {l["node"] for k in ks for l in kinds[k]["lods"][1 if kinds[k].get("near") else 0:]} - have
                if lost:
                    sys.exit(f"{name}: not joined, missing {sorted(lost)[:4]}")
                if f"{name}.glb" in files and any(d["kinds"][k]["glb"] == f"{name}.glb" for k in shared):
                    shrunk.append((name, data))
                else:
                    put(folder / f"{name}.glb", data)
                for k in ks:
                    d["kinds"][k]["glb"] = f"{name}.glb"
                print(f"{name}: {len(files)} files, {sum((folder / g).stat().st_size for g in files if g != name + '.glb') / 1e6:.2f} MB -> {len(data) / 1e6:.2f} MB, {len(nodes)} forms")
        if "cars" in want:
            for key, ks, data in halves(folder, {k: v for k, v in d["kinds"].items() if v["family"] == "cars"}):
                file = f"cars.{key}.{hashlib.sha256(data).hexdigest()[:8]}.glb"
                put(folder / file, data)
                for k in ks:
                    d["kinds"][k][key] = file
                print(f"{file}: {len(data) / 1e6:.2f} MB, {len(ks)} kinds")
        t = f.with_name(f".manifest.{os.getpid()}.tmp")
        t.write_text(json.dumps(d, indent=1))
        still = {n: {l["node"] for v in d["kinds"].values() if v["glb"] == f"{n}.glb" for l in v["lods"][1 if v.get("near") else 0:]} for n, _ in shrunk}
        for name, data in shrunk:
            if still[name] - {n.get("name") for n in glbpack.split(data)[0]["nodes"]}:
                sys.exit(f"{name}: not joined, others need forms that would go")
        os.replace(t, f)
        for name, data in shrunk:
            put(folder / f"{name}.glb", data)
        after = {g for v in d["kinds"].values() for g in (v["glb"], v.get("light"), v.get("mid"), v.get("near")) if g}
        idle = sorted(g for g in before - after if (folder / g).exists())
        print("no longer named:", len(idle), " ".join(idle))
        if "--clean" in sys.argv:
            for g in idle:
                (folder / g).unlink()
