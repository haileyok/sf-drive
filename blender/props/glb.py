"""GLB files and manifest entries straight from meshes, without Blender: small files, no waiting for the GPU.

A part is {slot: (v, f, n, uv, colour)}, modelled Z up with its front at -Y, uv with v up, colour 0..1 linear. Positions are stored as
16 bit numbers (KHR_mesh_quantization): 0.1 mm on a 6 m car; normals as octahedra (NORMAL_BITS), and all of it is packed with meshopt (glbpack.py). Materials carry
only their name; `materials` in manifest.json holds the rest (docs/VARIETY.md)."""
import fcntl, gzip, json, os
from pathlib import Path
import numpy as np
import glbpack

NORMAL_BITS = 14  # 0.005 degrees: no steps in reflections


def weld(cols, f):
    """joins vertices that are the same in every column; drops unused ones and triangles that became lines"""
    a = np.concatenate([np.ascontiguousarray(c).view(np.uint8).reshape(len(c), -1) for c in cols], 1)
    k = np.ascontiguousarray(a).view([("", a.dtype, a.shape[1])]).ravel()
    _, i, inv = np.unique(k, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    used, g = np.unique(f, return_inverse=True)
    # in the order the triangles use them: kinder to the vertex cache and to gzip
    first = np.full(len(used), len(g))
    np.minimum.at(first, g.ravel(), np.arange(g.size))
    o = np.argsort(first)
    rank = np.empty(len(o), int)
    rank[o] = np.arange(len(o))
    return [c[i][used][o] for c in cols], rank[g].reshape(-1, 3)


def write(path, nodes):
    """nodes: [(name, part)]; returns bytes, gzipped bytes"""
    J = dict(asset=dict(version="2.0", generator="sf-drive props"), extensionsUsed=["KHR_mesh_quantization"], extensionsRequired=["KHR_mesh_quantization"],
             scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
    buf, mats, octs = bytearray(), {}, set()

    def view(data, target, stride=None):
        while len(buf) % 4:
            buf.append(0)
        J["bufferViews"].append(dict(buffer=0, byteOffset=len(buf), byteLength=len(data), target=target, **({"byteStride": stride} if stride else {})))
        buf.extend(data)
        return len(J["bufferViews"]) - 1

    def acc(a, kind, ctype, **kw):
        J["accessors"].append(dict(bufferView=view(a.tobytes(), 34962, a.strides[0]), componentType=ctype, count=len(a), type=kind, **kw))
        return len(J["accessors"]) - 1
    for name, part in nodes:
        P = np.concatenate([p[0] for p in part.values()])
        P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
        lo, hi = P.min(0), P.max(0)
        mid, half = (lo + hi) / 2, float((hi - lo).max()) / 2 + 1e-6
        prims = []
        for slot, (v, f, n, uv, c) in part.items():
            v, n = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1)
            q = np.zeros((len(v), 4), np.int16)
            q[:, :3] = np.round((v - mid) / half * 32767)
            m = glbpack.oct_encode(np.nan_to_num(n), NORMAL_BITS)  # triangles without an area have no normal
            t = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
            flat = t.min(initial=0) >= 0 and t.max(initial=1) <= 1
            t = np.round(t * 65535).astype(np.uint16) if flat else (np.round(t * 32768) / 32768 + 0).astype(np.float32)
            k = np.full((len(v), 4), 255, np.uint8)
            k[:, :np.shape(c)[1]] = np.round(np.clip(c, 0, 1) * 255)  # three columns, or four with the opacity
            (q, m, t, k), f = weld([q, m, t, k], np.asarray(f))
            if not len(f):
                continue
            i = f.astype(np.uint16 if len(q) < 65535 else np.uint32).ravel()
            at = dict(POSITION=acc(q, "VEC3", 5122, normalized=True, min=q[:, :3].min(0).tolist(), max=q[:, :3].max(0).tolist()), NORMAL=acc(m, "VEC3", 5122, normalized=True),
                      TEXCOORD_0=acc(t, "VEC2", *((5123,) if flat else (5126,)), **({"normalized": True} if flat else {})))
            octs.add(at["NORMAL"])
            if (k != 255).any():
                at["COLOR_0"] = acc(k, "VEC4", 5121, normalized=True)
            J["accessors"].append(dict(bufferView=view(i.tobytes(), 34963), componentType=5123 if i.dtype == np.uint16 else 5125, count=len(i), type="SCALAR"))
            mats.setdefault(slot, len(mats))
            prims.append(dict(attributes=at, indices=len(J["accessors"]) - 1, material=mats[slot]))
        J["meshes"].append(dict(name=name, primitives=prims))
        J["nodes"].append(dict(name=name, mesh=len(J["meshes"]) - 1, translation=mid.tolist(), scale=[half] * 3))
        J["scenes"][0]["nodes"].append(len(J["nodes"]) - 1)
    J["materials"] = [dict(name=s, pbrMetallicRoughness={}) for s in mats]
    while len(buf) % 4:
        buf.append(0)
    J["buffers"] = [dict(byteLength=len(buf))]
    data = glbpack.pack(glbpack.join(J, buf), octs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data), len(gzip.compress(data, 6))


def entry(glb, lods, near=None, **extra):
    """manifest entry; lods: [(node, part)]. Sizes are in the game's axes: x, y up, z"""
    v = np.concatenate([p[0] for p in lods[0][1].values()])
    mn, mx = v.min(0), v.max(0)
    r = lambda *a: [round(float(x), 3) for x in a]
    return dict(glb=glb, **({"near": near} if near else {}), lods=[dict(node=n, tris=int(sum(len(p[1]) for p in part.values())), slots=sorted(part)) for n, part in lods],
                size=r(mx[0] - mn[0], mx[2] - mn[2], mx[1] - mn[1]), min=r(-mx[0], mn[2], -mx[1]), max=r(-mn[0], mx[2], -mn[1]), **extra)


def publish(folder, family, kinds, looks=None, materials=None, drop=()):
    """kinds, looks and materials into manifest.json. Everything of the family that isn't in `kinds` goes, except where `drop` names
    what goes instead: prefixes such as "parked_car.v3." """
    f = Path(folder) / "manifest.json"
    with open(f.with_name(".manifest.kit.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(f.read_text()) if f.exists() else {"kinds": {}}
        old = {k for k, v in d["kinds"].items() if v.get("family") == family and (not drop or k.startswith(tuple(drop)))}
        d["kinds"] = dict(sorted({**{k: v for k, v in d["kinds"].items() if k not in old}, **{k: {"family": family, **v} for k, v in kinds.items()}}.items()))
        d["looks"] = dict(sorted({**d.get("looks", {}), **(looks or {})}.items()))
        d["materials"] = dict(sorted({**d.get("materials", {}), **(materials or {})}.items()))
        tmp = f.with_name(f".manifest.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, f)
