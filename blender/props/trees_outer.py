"""Parts the leaves of a tree's finest form in two: the outermost ones and the rest.

In the game LOD0 ends at about 25 m. The outermost leaves stay on top of LOD1 up to about 55 m: the outline against the sky and the light on single leaves
remain, for a third of the triangles. The outer ones are the LAST primitive with the leaf material; nothing else changes, and no triangle is there twice.
trees_publish.py calls it, so the page has nothing to work out (Chrome without its compiler needs a tenth of a second for that, per tree)."""
import numpy as np

import glbpack

OUTER, SHARE = 9000, .6                                              # triangles at most, and share of all leaves at most


def pieces(n, tri):
    """for each corner the lowest one it hangs together with"""
    up = np.arange(n)
    while True:
        low = up[tri].min(1)
        new = up.copy()
        for k in range(3):
            np.minimum.at(new, tri[:, k], low)
        new = new[new]
        if (new == up).all():
            return up
        up = new


def split(data, outer=OUTER):
    J, B = glbpack.split(data)
    if glbpack.EXT in J.get("extensionsUsed", []):
        raise ValueError("already packed")
    A, V, out = J["accessors"], J["bufferViews"], bytearray(B)

    def raw(i):
        a = A[i]
        v = V[a["bufferView"]]
        w = glbpack.WIDE[a["type"]] * np.dtype(glbpack.TYPE[a["componentType"]]).itemsize
        s = v.get("byteStride") or w
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.lib.stride_tricks.as_strided(np.frombuffer(B, np.uint8, s * (a["count"] - 1) + w, o), (a["count"], w), (s, 1)).copy()

    def put(i, bytes_, new=False):
        """accessor i (or a copy of it) with these rows"""
        w = bytes_.shape[1]
        s = w if A[i]["type"] == "SCALAR" else -(-w // 4) * 4
        wide = np.zeros((len(bytes_), s), np.uint8)
        wide[:, :w] = bytes_
        out.extend(b"\0" * (-len(out) % 4))
        V.append({"buffer": 0, "byteOffset": len(out), "byteLength": wide.size, **({"byteStride": s} if A[i]["type"] != "SCALAR" else {})})
        out.extend(wide.tobytes())
        a = {**A[i], "bufferView": len(V) - 1, "count": len(bytes_)}
        a.pop("byteOffset", None)
        if "min" in a:
            t = np.frombuffer(bytes_.tobytes(), glbpack.TYPE[a["componentType"]]).reshape(len(bytes_), -1)
            a["min"], a["max"] = [x.item() for x in t.min(0)], [x.item() for x in t.max(0)]
        if new:
            A.append(a)
            return len(A) - 1
        A[i] = a
        return i
    n = 0
    for m in J["meshes"]:
        leaf = [p for p in m["primitives"] if J["materials"][p["material"]]["name"].startswith("leaves_")]
        if len(leaf) != 1:                                           # parted already, or no leaves
            continue
        inner = leaf[0]
        at, i = inner["attributes"], inner["indices"]
        tri = raw(i).view(glbpack.TYPE[A[i]["componentType"]]).reshape(-1, 3).astype(np.int64)
        rows = {k: raw(q) for k, q in at.items()}
        t = glbpack.TYPE[A[at["COLOR_0"]]["componentType"]]
        c = rows["COLOR_0"].view(t).astype(float) / {np.uint8: 255, np.uint16: 65535}.get(t, 1)
        root = pieces(len(c), tri)
        size = np.bincount(root[tri[:, 0]], minlength=len(c))
        some = np.flatnonzero(size)
        rank = some[np.argsort(-(c[some, 3] + .3 * np.random.default_rng(len(c)).random(len(some))), kind="stable")]  # how open to the sky; no hard edge
        keep = np.zeros(len(c), bool)
        keep[rank[np.cumsum(size[rank]) <= min(outer, SHARE * len(tri))]] = True
        far = keep[root[tri[:, 0]]]
        if far.sum() < 200:
            continue

        def part(some, new):
            use, to = np.unique(some), np.zeros(len(c), np.uint32)
            to[use] = np.arange(len(use))
            f = to[some].astype(glbpack.TYPE[A[i]["componentType"]]).reshape(-1, 1)
            return {"attributes": {k: put(q, rows[k][use], new) for k, q in at.items()}, "indices": put(i, f.view(np.uint8).reshape(len(f), -1), new)}
        last = {**inner, **part(tri[far], True)}                     # first the copies, then what they are copies of
        inner.update(part(tri[~far], False))
        m["primitives"].append(last)
        n += 1
    J["buffers"][0]["byteLength"] = len(out)
    return glbpack.join(J, out) if n else data
