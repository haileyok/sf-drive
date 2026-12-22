"""Cuts the skin of a car into panels, trims and panes, with rolled edges and open gaps between them."""
import ctypes
import numpy as np
import meshoptimizer as mo
from outline import flat, sd
from surf import split


class Piece:
    """v, f, n plus the finish and the panel it belongs to; X >= 0 half unless full"""

    def __init__(self, name, fin, v, f, n, **k):
        self.name, self.fin, self.v, self.f, self.n = name, fin, v, f, n
        self.uv, self.col, self.full = None, None, False
        self.__dict__.update(k)

    def copy(self, **k):
        q = Piece(self.name, self.fin, self.v.copy(), self.f.copy(), self.n.copy())
        q.uv, q.col, q.full = self.uv, self.col, self.full
        q.__dict__.update(k)
        return q


def refine(v, f, n, times=1):
    """each triangle into four"""
    for _ in range(times):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        a, b, c = (inv.ravel() + len(v)).reshape(3, -1)
        v, n = np.concatenate([v, v[u].mean(1)]), np.concatenate([n, n[u].mean(1)])
        f = np.concatenate([np.stack(t, 1) for t in ((f[:, 0], a, c), (a, f[:, 1], b), (c, b, f[:, 2]), (a, b, c))])
    return v, f, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def compact(v, f, *more):
    used, inv = np.unique(f, return_inverse=True)
    return (v[used], inv.reshape(-1, 3), *[m[used] for m in more])


_f, _u, _z = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint), ctypes.c_size_t
_simp = mo._loader.lib.meshopt_simplifyWithAttributes  # called directly: the Python wrapper passes sizes and floats without types
_simp.restype = _z
_simp.argtypes = [_u, _u, _z, _f, _z, _z, _f, _z, _f, _z, ctypes.POINTER(ctypes.c_ubyte), _z, ctypes.c_float, ctypes.c_uint, _f]


def simplify(v, f, n, err=.0004, tris=0, nw=.02):
    """fewer triangles on the same vertices; err in metres, nw = metres of error for a normal that is off by 1, tris = stop there"""
    if len(f) < 4:
        return compact(v, f, n)
    idx = np.ascontiguousarray(f, np.uint32).ravel()
    dst = np.zeros(len(idx), np.uint32)
    P, N = np.ascontiguousarray(v, np.float32), np.ascontiguousarray(n, np.float32)
    ext = float((v.max(0) - v.min(0)).max())  # errors count against the size of the mesh
    w = np.full(3, nw / ext, np.float32)
    k = _simp(dst.ctypes.data_as(_u), idx.ctypes.data_as(_u), len(idx), P.ctypes.data_as(_f), len(P), 12, N.ctypes.data_as(_f), 12,
              w.ctypes.data_as(_f), 3, None, tris * 3, err / ext, 0, None)
    return compact(v, dst[:k].reshape(-1, 3).astype(np.int64), n)


def region(r, v):
    """signed distance of the points to a region (several outlines are united); far away where its box doesn't reach"""
    out = np.full(len(v), 9.0)
    for q in [r] + r.get("also", []):
        d = sd(flat(q["view"], v), q["poly"])
        for ax, key in ((1, "y"), (2, "z"), (0, "x")):
            if key in q:
                lo, hi = q[key]
                d = np.where((v[:, ax] < lo) | (v[:, ax] > hi), 9.0, d)
        out = np.minimum(out, d)
    return out


def boundary(f):
    """directed border edges (as in their triangle)"""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    M = f.max() + 1
    a, b = e[:, 0] * M + e[:, 1], e[:, 1] * M + e[:, 0]
    return e[~np.isin(a, b)]


def islands(v, f, area=1.5e-4):
    """drops loose scraps smaller than `area`"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i, j = np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]])
    _, l = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(v), len(v))), False)
    P = v[f]
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    big = np.bincount(l[f[:, 0]], a, len(v)) > area
    return f[big[l[f[:, 0]]]]


def flat_odd(v, f, n, lim=.75, more=()):
    """gives triangles that disagree with their vertex normals their own flat normal, so none of them shows as a dark spike"""
    P = v[f]
    g = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(g, axis=1)
    g = g / np.maximum(a, 1e-14)[:, None]
    m = n[f].mean(1)
    c = (g * m).sum(1) / np.maximum(np.linalg.norm(m, axis=1), 1e-9)
    f, g, c = f[a > 1e-9], g[a > 1e-9], c[a > 1e-9]
    E = np.linalg.norm(v[f] - v[f[:, [1, 2, 0]]], axis=2).max(1)
    thin = a[a > 1e-9] / np.maximum(E, 1e-9) < .0012  # a needle would show as a line: it keeps its smooth normals
    back = thin & (c < 0)
    f = f.copy()
    f[back] = f[back][:, ::-1]
    odd = (c < lim) & ~thin
    k = len(v)
    V = np.concatenate([v, v[f[odd]].reshape(-1, 3)])
    # turned over: keep the direction of the vertex normals, so that light still falls on it
    G = np.where((c[odd] < 0)[:, None], -g[odd], g[odd])
    N = np.concatenate([n, np.repeat(G, 3, 0)])
    F = f.copy()
    F[odd] = np.arange(odd.sum() * 3).reshape(-1, 3) + k
    turn = np.where(odd)[0][c[odd] < 0]
    F[turn] = F[turn][:, ::-1]
    return compact(V, F, N, *[np.concatenate([q, q[f[odd]].reshape(-1, q.shape[1])]) for q in more])


def rolled(v, f, n, r, depth, steps=2, keep=None, apart=False):
    """adds a rounded edge of radius r and a flange going `depth` inward along every border; returns v, f, n
    apart: the flange comes separately, as a second (v, f, n)"""
    e = boundary(f)
    e = e[~((np.abs(v[e[:, 0], 0]) < 1e-6) & (np.abs(v[e[:, 1], 0]) < 1e-6))]
    if keep is not None:
        e = e[keep(v[e].mean(1))]
    if len(e):  # where two colours meet in one panel the points are there twice: no edge
        _, w = np.unique(np.round(v[e.ravel()], 6), axis=0, return_inverse=True)
        w = w.reshape(-1, 2)
        e = e[~np.isin(w[:, 0] * len(v) + w[:, 1], w[:, 1] * len(v) + w[:, 0])]
    if len(e) == 0:
        return v, f, n
    d = v[e[:, 1]] - v[e[:, 0]]
    L = np.linalg.norm(d, axis=1, keepdims=True)
    t = np.cross(d / np.maximum(L, 1e-9), n[e].mean(1))
    ids, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    T = np.zeros((len(ids), 3))
    np.add.at(T, inv[:, 0], t)
    np.add.at(T, inv[:, 1], t)
    N = n[ids]
    T -= (T * N).sum(1, keepdims=True) * N
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    on = np.abs(v[ids, 0]) < 1e-6
    T[on, 0] = 0
    P = v[ids]
    V, Nn, F = [v], [n], [f]
    prev, base = ids, len(v)
    m = len(ids)
    rings = [(r * np.sin(a), r * (1 - np.cos(a)), a) for a in np.linspace(0, np.pi / 2, steps + 1)[1:]] if r > 0 else []
    rings += [(r, r + depth, np.pi / 2)]
    if r <= 0:
        rings = [(0, 0, np.pi / 2)] + rings
    flange = None
    for x, y, a in rings:
        if apart and y > r:
            A = P + T * r - N * r
            B = P + T * x - N * y
            i, j = inv[:, 0], inv[:, 1]
            flange = (np.concatenate([A, B]), np.concatenate([np.stack([i, i + m, j + m], 1), np.stack([i, j + m, j], 1)]), np.concatenate([T, T]))
            break
        V.append(P + T * x - N * y)
        Nn.append(N * np.cos(a) + T * np.sin(a))
        cur = np.arange(m) + base
        base += m
        if r <= 0 and y == 0:
            prev = cur
            continue
        A, B = prev[inv[:, 0]], prev[inv[:, 1]]
        C, D = cur[inv[:, 0]], cur[inv[:, 1]]
        F += [np.stack([A, C, D], 1), np.stack([A, D, B], 1)]
        prev = cur
    out = np.concatenate(V), np.concatenate(F), np.concatenate(Nn)
    return (out, flange) if apart else out


EDGE = .0028  # radius of the rolled edge of every panel: with it the shut lines read as dark lines from 10 m, as on a real car (4 to 5 mm)


def cut(body, v, f, regs):
    """regs: {name: region}; returns {(panel, finish): (v, f)} pieces of the raw skin, and the holes"""
    R = EDGE
    todo_v, todo_f, G, _, _ = split(v, f, v[:, 2] - body.bottom(v[:, 1]) - .010)  # no underside: it is a plate of its own
    todo_v, todo_f = compact(todo_v, todo_f[G[todo_f].mean(1) > 0])
    parts = []
    for name, r in regs.items():
        if r.get("fin") and not r.get("panel"):
            continue
        gap = r.get("gap", .0045) / 2 + r.get("edge", R)
        g = region(r, todo_v)
        V, F, G, _, _ = split(todo_v, todo_f, g - gap)
        G = G + gap
        V, F, G, _, _ = split(V, F, G + gap)
        G = G - gap
        c = G[F].mean(1)
        ins, out = c < -gap, c > gap
        if r.get("hole"):  # only the outside is moved back by the edge radius
            ins = c < gap
        if ins.any():
            Fi = F[ins] if r.get("hole") else islands(V, F[ins])
            if len(Fi):
                parts.append((name, r.get("fin", "paint"), *compact(V, Fi)))
        todo_v, todo_f = compact(V, F[out])
    parts.append(("shell", "paint", *compact(todo_v, islands(todo_v, todo_f, 1e-3))))
    # finishes inside panels
    out = []
    for name, fin, V, F in parts:
        rest = [(fin, V, F)]
        if name in regs and regs[name].get("solid"):
            out.append((name, fin, V, F))
            continue
        for fn, r in regs.items():
            if not r.get("fin") or r.get("panel"):
                continue
            if "only" in r and name not in r["only"]:
                continue
            nxt = []
            for fi, V1, F1 in rest:
                g = region(r, V1)
                if g.min() >= -1e-4:
                    nxt.append((fi, V1, F1))
                    continue
                V2, F2, G, _, _ = split(V1, F1, g)
                ins = G[F2].mean(1) < 0
                for lab, m in ((r["fin"], ins), (fi, ~ins)):
                    if m.sum() > 2:
                        nxt.append((lab, *compact(V2, F2[m])))
            rest = nxt
        by = {}
        for fi, V1, F1 in rest:
            by.setdefault(fi, []).append((V1, F1))
        for fi, L in by.items():
            k, vs, fs = 0, [], []
            for V1, F1 in L:
                vs.append(V1); fs.append(F1 + k); k += len(V1)
            V1, F1 = np.concatenate(vs), np.concatenate(fs)
            F1 = islands(V1, F1)
            if len(F1):
                out.append((name, fi, *compact(V1, F1)))
    return out
