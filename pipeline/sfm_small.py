"""Small forms of large meshes for the SFM1 container (docs/ARCHITECTURE.md): numbers that follow each other are close to each other, only the
differences are written, low and high bytes apart. That makes a third of what gzip or brotli make of the plain form. Reader: src/core/sfmSmall.ts,
in a worker.

  sfm.write(path, [small(m) for m in meshes])         # any mesh: positions to 10 cm, normals that point up, first-used order of the vertices
  sfm.write(path, [tight(m) for m in meshes])         # any mesh with whatever else it has: nothing moves by more than a few millimetres
"""
from __future__ import annotations

from collections import deque

import numpy as np


def zigzag(a, bits=16, starts=()):
    """Differences between the rows of whole numbers (n, k), folded so that small ones of either sign are small; planes of bytes. At `starts` there is
    none: the reader is told where they are."""
    a = np.asarray(a, np.int64)
    a = a[:, None] if a.ndim == 1 else a
    d = np.diff(a, axis=0, prepend=np.zeros((1, a.shape[1]), np.int64))
    d[list(starts)] = 0
    if bits == 8:
        d = (d + 128) % 256 - 128
    z = (d << 1) ^ (d >> 63)
    assert z.max(initial=0) < 1 << bits, f"a step of {np.abs(d).max()} does not fit"
    if bits == 8:
        return z.T.astype(np.uint8).tobytes()
    return b"".join(((z[:, k] >> s) & 255).astype(np.uint8).tobytes() for k in range(a.shape[1]) for s in range(0, bits, 8))


def in_order(index, n, cache=32):
    """The triangles so that each uses corners of the ones just before it ("tipsify"), for small differences and for the card's vertex cache."""
    T = np.asarray(index).reshape(-1, 3)
    ends = np.zeros(n + 1, int)
    np.add.at(ends, T.ravel() + 1, 1)
    ends = np.cumsum(ends)
    around = np.argsort(T.ravel(), kind="stable") // 3
    ends, around, tri = ends.tolist(), around.tolist(), T.tolist()
    live = [ends[v + 1] - ends[v] for v in range(n)]
    stamp, done, out, dead, now, cursor, f = [0] * n, [False] * len(tri), [], deque(maxlen=4 * cache), cache + 1, 0, 0
    while f >= 0:
        near = []
        for t in around[ends[f]:ends[f + 1]]:
            if done[t]:
                continue
            done[t] = True
            out.append(t)
            for v in tri[t]:
                dead.append(v)
                near.append(v)
                live[v] -= 1
                if now - stamp[v] > cache:
                    stamp[v] = now
                    now += 1
        best, f = -1, -1
        for v in near:
            if live[v] > 0:
                p = now - stamp[v] if now - stamp[v] + 2 * live[v] <= cache else 0
                if p > best:
                    best, f = p, v
        while f < 0 and dead:
            v = dead.pop()
            if live[v] > 0:
                f = v
        while f < 0 and cursor < n:
            if live[cursor] > 0:
                f = cursor
            cursor += 1
    return T[out]


def renumber(T):
    """Vertices in the order of their first use, each triangle turned so that its newest corner comes last. Returns the triangles and the order."""
    order = None
    for _ in (0, 1):
        used, first = np.unique(T.ravel(), return_index=True)
        o = used[np.argsort(first)]
        new = np.empty(T.max() + 1, int)
        new[o] = np.arange(len(o))
        T, order = new[T], o if order is None else order[o]
        if _ == 0:
            T = T[np.arange(len(T))[:, None], (T.argmax(1)[:, None] + np.array([1, 2, 3])) % 3]
    return T, order


def corners(index, bits=16):
    """How far each corner lies behind the highest one so far (0: a new one). The vertices must be in the order of their first use."""
    i = np.asarray(index, np.int64).ravel()
    top = np.maximum.accumulate(np.concatenate([[-1], i]))[:-1]
    z = top + 1 - i
    assert z.min() >= 0 and z.max() < 1 << bits, "vertices are not in the order of their use"
    return b"".join(((z[k::3] >> s) & 255).astype(np.uint8).tobytes() for s in range(0, bits, 8) for k in range(3))


def small(m, step=0.1, keep=()):
    """A mesh in its small form. Normals must not point down; attributes other than position and normal must be named in `keep`, with a rule for the
    reader: {"uv": {"type": "stretch", ...}}."""
    T = in_order(m["index"], len(m["position"]))
    T, order = renumber(T)
    p = np.rint(np.asarray(m["position"], float)[order] / step).astype(int)
    n = np.asarray(m["normal"], float)[order]
    assert (n[:, 1] > -1e-6).all(), f"{m['name']}: a normal points down"
    q = np.rint(n[:, [0, 2]] * 63 / np.linalg.norm(n, axis=1)[:, None]).astype(int) * 2
    return {"name": m["name"], "material": m["material"], "vertices": len(p), "indices": T.size,
            "box": (p.min(0) * step, p.max(0) * step), "index": ({"type": "z16"}, corners(T)),
            "attributes": {"position": ({"type": "z16", "size": 3, "from": p[0].tolist(), "step": step}, zigzag(p, 16, [0])),
                           "normal": ({"type": "up", "size": 4}, zigzag(q, 8)), **{k: (v, b"") for k, v in dict(keep).items()}}}


def _chain():
    """`in_order` as machine code, for whole maps: the same rule, the last corners kept in a ring."""
    import numba

    @numba.njit(cache=True)
    def run(T, n, cache):
        m = len(T)
        ends = np.zeros(n + 1, np.int64)
        for v in T.ravel():
            ends[v + 1] += 1
        ends = np.cumsum(ends)
        fill, around = ends[:-1].copy(), np.empty(m * 3, np.int64)
        for t in range(m):
            for v in T[t]:
                around[fill[v]] = t
                fill[v] += 1
        live, stamp, done = ends[1:] - ends[:-1], np.zeros(n, np.int64), np.zeros(m, np.bool_)
        out, ring, at, held, size = np.empty(m, np.int64), np.empty(4 * cache, np.int64), 0, 0, 4 * cache
        now, cursor, f, k, near = cache + 1, 0, 0, 0, np.empty(3 * m + 3, np.int64)
        while f >= 0:
            c = 0
            for t in around[ends[f]:ends[f + 1]]:
                if done[t]:
                    continue
                done[t] = True
                out[k] = t
                k += 1
                for v in T[t]:
                    ring[at] = v
                    at = (at + 1) % size
                    held = min(held + 1, size)
                    near[c] = v
                    c += 1
                    live[v] -= 1
                    if now - stamp[v] > cache:
                        stamp[v] = now
                        now += 1
            best, f = -1, -1
            for v in near[:c]:
                if live[v] > 0:
                    p = now - stamp[v] if now - stamp[v] + 2 * live[v] <= cache else 0
                    if p > best:
                        best, f = p, v
            while f < 0 and held:
                at = (at - 1) % size
                held -= 1
                if live[ring[at]] > 0:
                    f = ring[at]
            while f < 0 and cursor < n:
                if live[cursor] > 0:
                    f = cursor
                cursor += 1
        return out
    return run


_run = None


def tight(m, xz=1 / 256, y=1 / 512, rest=1 / 256, sort=True):
    """A mesh in its small form with all its attributes. `xz`, `y`, `rest`: steps of the positions and of everything that isn't bytes. `sort`: triangles in
    another order, not for what is laid over each other and lets something through."""
    global _run
    T, keys = np.asarray(m["index"]).reshape(-1, 3).astype(np.int64), [k for k in m if k not in ("name", "material", "index")]
    step = {"position": np.array([xz, y, xz])}
    A = {}
    for k in keys:
        a = np.asarray(m[k])
        a = a[:, None] if a.ndim == 1 else a
        A[k] = a[:, :3].astype(np.int64) if k == "normal" and a.dtype == np.int8 else a.astype(np.int64) if a.dtype == np.uint8 else np.rint(a / step.get(k, rest)).astype(np.int64)
    # corners that have become the same one
    _, first, same = np.unique(np.concatenate([A[k] for k in keys], axis=1), axis=0, return_index=True, return_inverse=True)
    T = first[same.ravel()][T]
    if sort:
        _run = _run or _chain()
        T = T[_run(T, len(A["position"]), 32)]
    T, order = renumber(T)
    out, n = {}, len(order)
    for k in keys:
        a, plain = A[k][order], np.asarray(m[k])
        size = 4 if k == "normal" else a.shape[1]
        kind, by = ("i8n" if plain.dtype == np.int8 else "u8n" if plain.dtype == np.uint8 else "f32"), step.get(k, rest)
        if (a == a[0]).all():
            v = a[0].tolist() + [0] * (size - a.shape[1]) if kind != "f32" else (a[0] * by).tolist()
            out[k] = ({"type": "same", "size": size, "of": kind, "value": v}, b"")
        elif k == "normal" and kind == "i8n" and a[:, 1].min() >= 64:      # y comes out of x and z, where that is exact enough
            out[k] = ({"type": "up", "size": 4}, zigzag(a[:, [0, 2]], 8))
        elif kind != "f32":
            out[k] = ({"type": "z8", "size": size, "of": kind, "given": a.shape[1]}, zigzag(a, 8))
        else:
            wide = int(np.abs(np.diff(a, axis=0)).max(initial=0)) >= 1 << 15
            out[k] = ({"type": "z24" if wide else "z16", "size": size, "from": a[0].tolist(), "step": by.tolist() if k == "position" else by}, zigzag(a, 24 if wide else 16, [0]))
    p = A["position"][order] * step["position"]
    return {"name": m["name"], "material": m["material"], "vertices": n, "indices": T.size, "box": (p.min(0), p.max(0)), "attributes": out,
            "index": ({"type": "z16"}, corners(T)) if n < 1 << 16 else ({"type": "z24"}, corners(T, 24))}


def flat(a, bits=16):
    """Whole numbers as they are, low and high bytes apart."""
    a = np.asarray(a, np.int64).ravel()
    assert a.min(initial=0) >= 0 and a.max(initial=0) < 1 << bits
    return (a & 255).astype(np.uint8).tobytes() + ((a >> 8).astype(np.uint8).tobytes() if bits == 16 else b"")


def blocks(name, material, cells, step=0.1):
    """Plain houses as outlines; the reader makes the walls and roofs. cells: lists of houses, one list per square of the map, drawn together:
    (rings [(n, 2)], the outer one counter-clockwise from above; foot of each wall, nan: none; top; roof triangles, corners counted through all
    rings; colour of the walls, of the roof, bytes)."""
    B = [b for c in cells for b in c]
    pts = [np.rint(np.concatenate(b[0]) / step).astype(int) for b in B]
    tops = np.rint(np.array([b[2] for b in B]) / step).astype(int)
    foot = [np.where(np.isnan(b[1]), 0, np.maximum(1, 1 + t - np.rint(np.nan_to_num(b[1]) / step))).astype(int) for b, t in zip(B, tops)]
    P, foot, tris = np.concatenate(pts), np.concatenate(foot), [np.asarray(b[3]).reshape(-1, 3) for b in B]
    walls, roof = int((foot > 0).sum()), sum(len(t) for t in tris)
    first = np.concatenate([[0], np.cumsum([sum(len(r) for b in c for r in b[0]) for c in cells])])[:-1]
    data = {"rings": flat([len(b[0]) for b in B], 8), "size": flat([len(r) for b in B for r in b[0]]), "point": zigzag(P, 16, first), "top": zigzag(tops),
            "foot": flat(foot), "tris": flat([len(t) for t in tris]), "corner": flat(np.concatenate(tris)), "wall": zigzag([b[4] for b in B], 8), "roof": zigzag([b[5] for b in B], 8)}
    box = [(f(P[:, 0]), y, f(P[:, 1])) for f, y in ((np.min, 0), (np.max, tops.max()))]
    return {"name": name, "material": material, "box": np.array(box) * step, "vertices": 4 * walls + len(P), "indices": 6 * walls + 3 * roof,
            "blocks": {"cells": [[len(c), *P[k].tolist()] for c, k in zip(cells, first)], "points": len(P), "rings": sum(len(b[0]) for b in B), "tris": roof, "step": step}, "data": data}


# --- reading them back, for other scripts and for checks -------------------------------------------------------------------------------------------

def _sums(b, n, k, bits=16):
    a = np.frombuffer(b, np.uint8, n * k * bits // 8).reshape(k, bits // 8, n).astype(np.int64)
    z = sum(a[:, i] << (8 * i) for i in range(bits // 8))
    s = np.cumsum((z >> 1) ^ -(z & 1), 1).T
    return s if bits > 8 else (s + 128) % 256 - 128


def unfold(m, raw, base):
    """The plain form of a mesh written by `small`: {name, material, position, normal, uv, index}, as sfm.read returns them."""
    n, out = m["vertices"], {"name": m["name"], "material": m["material"]}
    for k, a in m["attributes"].items():
        b = raw[base + a["offset"]:]
        if a["type"] in ("z16", "z24"):
            out[k] = ((_sums(b, n, a["size"], int(a["type"][1:])) + a["from"]) * a["step"]).astype(np.float32)
        elif a["type"] == "same":
            out[k] = np.tile(np.array(a["value"], {"f32": np.float32, "i8n": np.int8, "u8n": np.uint8}[a["of"]]), (n, 1))
        elif a["type"] == "z8":
            q = _sums(b, n, a["given"], 8)
            out[k] = np.column_stack([q] + [0 * q[:, 0]] * (a["size"] - a["given"])).astype(np.int8 if a["of"] == "i8n" else np.uint8)
        elif a["type"] == "up":
            q = _sums(b, n, 2, 8)
            out[k] = np.column_stack([q[:, 0], np.sqrt(16129 - (q * q).sum(1)), q[:, 1], 0 * q[:, 0]]).astype(np.int8)
        elif a["type"] == "stretch":
            d = out["position"][:, [0, 2]].astype(float) - a["middle"]
            s = a["share"] / 2
            out[k] = (0.5 + np.where(np.abs(d) <= a["near"], d / a["near"] * s, np.sign(d) * (s + (np.abs(d) - a["near"]) * (0.5 - s) / (a["far"] - a["near"])))).astype(np.float32)
    t = m["indices"] // 3
    k = int(m["index"]["type"][1:]) // 8
    z = np.frombuffer(raw, np.uint8, 3 * k * t, base + m["index"]["offset"]).reshape(k, 3, t).astype(np.int64)
    z = sum(z[i] << (8 * i) for i in range(k)).T.ravel()
    fresh = np.cumsum(z == 0)
    out["index"] = np.where(z == 0, fresh - 1, fresh - z).astype(np.uint32).reshape(-1, 3)
    return out
