"""Fewer bits for forms that are only seen from afar: coarser.squeeze(<bytes of a packed GLB>, step=.004, ...) -> bytes. The same triangles and the same format, about half the size
after brotli. Meshopt and brotli gain nothing from a sixteenth bit that is noise: places keep `step` metres, normals `normal` bits, places on the picture 1 / 2^uv, colours `colour` bits."""
import json
import numpy as np
import meshoptimizer as mo
import glbpack
from glbpack import EXT, TYPE, WIDE


def squeeze(data, step=.004, normal=8, uv=12, colour=5):
    """`step`: metres, or a function of the node's name"""
    J, B = glbpack.split(data)
    A, V = J["accessors"], J["bufferViews"]
    fresh, seen = {}, {}
    for n in J["nodes"]:
        if "mesh" not in n:
            continue
        s = n.get("scale", [1, 1, 1])
        want = step(n.get("name", "")) if callable(step) else step
        k = None
        for p in J["meshes"][n["mesh"]]["primitives"]:
            a = A[p["attributes"]["POSITION"]]
            if a["componentType"] != 5122 or n["mesh"] in seen:
                k = None
                break
            one = max(s) / (32767 if a.get("normalized") else 1)
            k = max(0, int(np.floor(np.log2(max(want / one, 1)))))
        seen[n["mesh"]] = 1
        for p in J["meshes"][n["mesh"]]["primitives"]:
            for name, i in p["attributes"].items():
                a = A[i]
                e = V[a["bufferView"]]["extensions"][EXT]
                if i in fresh:
                    continue
                q = np.asarray(mo.decode_vertex_buffer(e["count"], e["byteStride"], B[e["byteOffset"]:e["byteOffset"] + e["byteLength"]]))
                q = np.ascontiguousarray(q).view(np.uint8).reshape(e["count"], e["byteStride"]).copy()
                t = TYPE[a["componentType"]]
                if name == "POSITION" and k:
                    v = q.view(np.int16)
                    v[:] = np.round(v / 2. ** k)
                    for m in ("min", "max"):
                        if m in a:
                            a[m] = [int(x) for x in (v[:, :3].min(0) if m == "min" else v[:, :3].max(0))]
                elif name == "NORMAL" and e.get("filter") == "OCTAHEDRAL":
                    v = q.view(np.int16)
                    f = ((1 << (normal - 1)) - 1) / v[:, 2:3].astype(float)
                    v[:, :3] = np.round(v[:, :3] * f)
                elif name == "NORMAL" and t is np.int8 and normal < 8:
                    v = q.view(np.int8); g = 1 << (8 - normal)
                    v[:, :3] = np.clip(np.round(v[:, :3] / g) * g, -127, 127)
                elif name.startswith("TEXCOORD") and t is np.uint16:
                    v = q.view(np.uint16); g = 1 << (16 - uv)
                    v[:] = np.minimum(np.round(v / g) * g, 65535)
                elif name.startswith("COLOR") and t is np.uint8:
                    g = 255 / ((1 << colour) - 1)
                    q[:] = np.round(np.round(q / g) * g)
                fresh[i] = q
        if k:
            n["scale"] = [x * 2. ** k for x in s]
    out, used = bytearray(), {}
    for i, a in enumerate(A):
        v = V[a["bufferView"]]
        e = v["extensions"][EXT]
        b = mo.encode_vertex_buffer(fresh[i], len(fresh[i]), fresh[i].shape[1]) if i in fresh else B[e["byteOffset"]:e["byteOffset"] + e["byteLength"]]
        while len(out) % 4:
            out.append(0)
        used[a["bufferView"]] = (len(out), len(b))
        out.extend(b)
    assert len(used) == len(V), "a view that several accessors read isn't squeezed"
    for i, (o, n) in used.items():
        V[i]["extensions"][EXT].update(byteOffset=o, byteLength=n)
    while len(out) % 4:
        out.append(0)
    J["buffers"][0]["byteLength"] = len(out)
    return glbpack.join(J, bytes(out))
