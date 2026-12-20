"""Packs the vertices and triangles of GLB files with meshopt (EXT_meshopt_compression): about 40 % less to load after gzip, the same picture. `glb.write` does it by
itself; for files of other exporters: python glbpack.py <file.glb> ...  (in place; files that are packed already stay as they are).

Vertices and triangles change their order. Normals of 16 bits or more become 14 bit octahedra (0.016 degrees off at most) and texture coordinates
within 0..1 become 16 bit numbers; everything else stays bit for bit. The page unpacks with node_modules/meshoptimizer (src/props-dev/loader.ts)."""
import json, os, struct, sys
from pathlib import Path
import meshoptimizer as mo
import numpy as np

EXT = "EXT_meshopt_compression"
TYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def split(data):
    """GLB bytes -> its JSON, its binary part"""
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n]), data[28 + n:]


def join(J, blob):
    j = json.dumps(J, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    blob = bytes(blob) + b"\0" * (-len(blob) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + blob


def oct_encode(n, bits=12):
    """unit normals -> what the OCTAHEDRAL filter turns back into 16 bit normals (stride 8)"""
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-12)
    u = np.where(n[:, 2:] >= 0, n[:, :2], (1 - np.abs(n[:, 1::-1])) * np.where(n[:, :2] >= 0, 1, -1))
    one = (1 << (bits - 1)) - 1
    out = np.zeros((len(n), 4), np.int16)
    out[:, :2], out[:, 2] = np.round(u * one), one
    return out


def pack(data, octs=()):
    """octs: accessors that oct_encode has been through already"""
    J, B = split(data)
    if EXT in J.get("extensionsUsed", []):
        return data
    mo.encode_vertex_version(0)
    mo.encode_index_version(1)
    A, V = J["accessors"], J["bufferViews"]
    col = {}

    def get(i):
        a = A[i]
        v = V[a["bufferView"]]
        t = np.dtype(TYPE[a["componentType"]])
        w = WIDE[a["type"]] * t.itemsize
        s = v.get("byteStride") or w
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.lib.stride_tricks.as_strided(np.frombuffer(B, np.uint8, s * (a["count"] - 1) + w, o), (a["count"], w), (s, 1))
        out = np.zeros((a["count"], w if a["type"] == "SCALAR" else -(-w // 4) * 4), np.uint8)
        out[:, :w] = raw
        return out
    used = {}
    prims = [p for m in J["meshes"] for p in m["primitives"]]
    for p in prims:
        for i in [*p["attributes"].values(), p["indices"]]:
            used[i] = used.get(i, 0) + 1
    octs = set(octs)
    for p in prims:
        for name, i in p["attributes"].items():
            a, t = A[i], TYPE[A[i]["componentType"]]
            if i in col or i in octs:
                continue
            if name == "NORMAL" and t in (np.int16, np.float32):
                n = get(i).view(t)[:, :3].astype(float)
                col[i] = oct_encode(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), 14).view(np.uint8)
                a.update(componentType=5122, normalized=True)
                a.pop("min", None), a.pop("max", None)
                octs.add(i)
            elif name.startswith("TEXCOORD") and t is np.float32:
                q = get(i).view(t)
                if q.min() >= 0 and q.max() <= 1:
                    col[i] = np.ascontiguousarray(np.round(q * 65535).astype(np.uint16)).view(np.uint8)
                    a.update(componentType=5123, normalized=True)
                    a.pop("min", None), a.pop("max", None)
    index = {}
    for p in prims:
        at, i = p["attributes"], p["indices"]
        for q in at.values():
            if q not in col:
                col[q] = get(q)
        if i not in index:
            index[i] = get(i).copy().view(TYPE[A[i]["componentType"]]).astype(np.uint32).ravel()
        n = A[at["POSITION"]]["count"]
        if used[i] == 1 and p.get("mode", 4) == 4 and "targets" not in p:
            f = np.empty_like(index[i])
            mo.optimize_vertex_cache(f, index[i], len(f), n)
            index[i] = f
            if all(used[q] == 1 for q in at.values()):  # vertices in the order the triangles ask for them
                rank = np.full(n, n)
                np.minimum.at(rank, f, np.arange(len(f)) if len(f) > n else np.arange(len(f)))
                o = np.argsort(rank, kind="stable")
                r = np.empty(n, np.uint32)
                r[o] = np.arange(n)
                index[i] = r[f]
                for q in at.values():
                    col[q] = col[q][o]
    out, views, room = bytearray(), [], 0

    def room_for(b):
        while len(out) % 4:
            out.append(0)
        o = len(out)
        out.extend(b)
        return o
    keep = {a["bufferView"] for i, a in enumerate(A) if i not in used and "bufferView" in a} | {im["bufferView"] for im in J.get("images", []) if "bufferView" in im}
    moved = {}
    for k in sorted(keep):  # pictures and the like, as they are
        v = V[k]
        moved[k] = len(views)
        views.append({**v, "byteOffset": room_for(B[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])})
    for i, a in enumerate(A):
        if i not in used:
            if "bufferView" in a:
                a["bufferView"] = moved[a["bufferView"]]
            continue
        if i in col:
            c = np.ascontiguousarray(col[i])
            b, stride, mode, more = mo.encode_vertex_buffer(c, len(c), c.shape[1]), c.shape[1], "ATTRIBUTES", {"filter": "OCTAHEDRAL"} if i in octs else {}
            view = dict(byteStride=stride, target=34962)
        else:
            f = index[i]
            wide = 2 if len(f) and f.max() < 65535 else 4
            a["componentType"] = 5123 if wide == 2 else 5125
            b, stride, mode, more = mo.encode_index_buffer(f, len(f), int(f.max()) + 1), wide, "TRIANGLES", {}
            view = dict(target=34963)
        room = -(-room // 4) * 4
        views.append(dict(buffer=1, byteOffset=room, byteLength=a["count"] * stride, **view, extensions={EXT: dict(buffer=0, byteOffset=room_for(b), byteLength=len(b), byteStride=stride, count=a["count"], mode=mode, **more)}))
        room += a["count"] * stride
        a["bufferView"] = len(views) - 1
        a.pop("byteOffset", None)
    for im in J.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = moved[im["bufferView"]]
    J["bufferViews"] = views
    J["buffers"] = [dict(byteLength=-(-len(out) // 4) * 4), dict(byteLength=room, extensions={EXT: dict(fallback=True)})]
    for k in ("extensionsUsed", "extensionsRequired"):
        J[k] = list(dict.fromkeys([*J.get(k, []), "KHR_mesh_quantization", EXT]))
    return join(J, out)


def unpack(J, B, i):
    """numbers of accessor i, from a packed or a plain file"""
    a = J["accessors"][i]
    v = J["bufferViews"][a["bufferView"]]
    t, w = TYPE[a["componentType"]], WIDE[a["type"]]
    e = v.get("extensions", {}).get(EXT)
    if not e:
        s, o = v.get("byteStride") or w * np.dtype(t).itemsize, v.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(B, np.uint8, s * (a["count"] - 1) + w * np.dtype(t).itemsize, o)
        q = np.lib.stride_tricks.as_strided(raw, (a["count"], w * np.dtype(t).itemsize), (s, 1)).copy().view(t).reshape(-1, w)
    else:
        src = np.frombuffer(B, np.uint8, e["byteLength"], e["byteOffset"])
        if e["mode"] == "TRIANGLES":
            q = mo.decode_index_buffer(e["count"], 4, src.tobytes())  # (the binding always makes room for 4 bytes each)
            return np.asarray(q).reshape(-1, 1)
        q = np.asarray(mo.decode_vertex_buffer(e["count"], e["byteStride"], src.tobytes()))
        q = np.ascontiguousarray(q).view(np.uint8).reshape(e["count"], e["byteStride"]).copy()
        if e.get("filter") == "OCTAHEDRAL":
            d = q.view(np.int16).reshape(-1, 4).astype(float)
            x, y = d[:, 0], d[:, 1]
            z = d[:, 2] - np.abs(x) - np.abs(y)
            k = np.minimum(z, 0)
            n = np.stack([x + np.where(x >= 0, k, -k), y + np.where(y >= 0, k, -k), z], 1)
            return np.round(n / np.linalg.norm(n, axis=1, keepdims=True) * 32767).astype(np.int16)
        q = q[:, :w * np.dtype(t).itemsize].copy().view(t).reshape(-1, w)
    return q


if __name__ == "__main__":
    for p in map(Path, sys.argv[1:]):
        old = p.read_bytes()
        new = pack(old)
        if new is not old:
            t = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            t.write_bytes(new)
            os.replace(t, p)
        print(p.name, f"{len(old) / 1e6:.2f} -> {len(new) / 1e6:.2f} MB")
