"""What the game needs of a tree besides its looks, worked out when it is published (trees_publish.py), so that the page has nothing to compute: Chrome
without its compiler is ten times slower at that.

split()  LOD0: its leaves in two meshes. LOD0 ends at about 25 m, but the outermost leaves, the LAST primitive with the leaf material, stay on top of LOD1 up to
         about 57 m: the outline against the sky and the light on single leaves remain, for a third of the triangles.
finish() LOD1 of all looks: leaf cards that reach over the outline of LOD0 have an odd COLOR_0.b (the phase of the flutter; one step in 255 is not
         seen); src/props-dev/trees.ts shows them only where the outermost leaves go. And for each look a node "shade <look>", the form that throws its shadow
         (as treeForm() in src/props-dev/shadeForms.ts makes it)."""
import numpy as np

import glbpack

OUTER, SHARE = 9000, .6                                              # triangles at most, and share of all leaves at most
LEAVES, WOOD = 1400, 420                                             # triangles of the shadow form
STICKS, HIDE = .05, .28                                              # share of the views in which a pad may reach over the outline; share of all pads that wait at most
CELL, DEEP = .22, .30                                                # m: how finely a crown is looked at, how far behind the first leaf one still counts as seen


class Glb:
    def __init__(self, data):
        self.J, self.B = glbpack.split(data)
        if glbpack.EXT in self.J.get("extensionsUsed", []):
            raise ValueError("already packed")
        self.A, self.V, self.out, self.changed = self.J["accessors"], self.J["bufferViews"], bytearray(self.B), False

    def type(self, i):
        return glbpack.TYPE[self.A[i]["componentType"]]

    def read(self, i):
        """accessor i as rows of numbers"""
        a = self.A[i]
        v = self.V[a["bufferView"]]
        w = glbpack.WIDE[a["type"]] * np.dtype(self.type(i)).itemsize
        s = v.get("byteStride") or w
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.lib.stride_tricks.as_strided(np.frombuffer(self.B, np.uint8, s * (a["count"] - 1) + w, o), (a["count"], w), (s, 1)).copy().view(self.type(i))

    def put(self, rows, like=None, at=None, **more):
        """a new accessor with these rows (or accessor `at` anew); returns its number"""
        a = {**(self.A[like] if like is not None else {}), **more}
        a.update(count=len(rows), bufferView=len(self.V))
        a.pop("byteOffset", None)
        b = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), -1)
        s = b.shape[1] if a["type"] == "SCALAR" else -(-b.shape[1] // 4) * 4
        wide = np.zeros((len(b), s), np.uint8)
        wide[:, :b.shape[1]] = b
        self.out.extend(b"\0" * (-len(self.out) % 4))
        self.V.append({"buffer": 0, "byteOffset": len(self.out), "byteLength": wide.size, **({} if a["type"] == "SCALAR" else {"byteStride": s})})
        self.out.extend(wide.tobytes())
        if "min" in a:
            a["min"], a["max"] = [x.item() for x in rows.min(0)], [x.item() for x in rows.max(0)]
        self.changed = True
        if at is None:
            self.A.append(a)
            return len(self.A) - 1
        self.A[at] = a
        return at

    def bytes(self):
        self.J["buffers"][0]["byteLength"] = len(self.out)
        return glbpack.join(self.J, self.out)

    def leaves(self, m):
        return [p for p in m["primitives"] if self.J["materials"][p["material"]]["name"].startswith("leaves_")]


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


def seen(card, others=None):
    """for each card (its middle, metres, y up) in how many of 36 views from around, a little below to well above, no other hides it"""
    all_ = card if others is None else np.concatenate([card, others])
    s = np.zeros(len(card))
    for a in np.arange(12) * np.pi / 6:
        for e in (-.35, .0, .5):                                     # the street looks up into a crown, windows and hills look down on it
            d = np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)])  # to the eye
            r = np.array([-np.sin(a), 0, np.cos(a)])
            u = np.cross(r, d)
            c = np.floor(np.stack([all_ @ r, all_ @ u], 1) / CELL).astype(np.int64)
            key = c[:, 0] * 100003 + c[:, 1]
            _, cell = np.unique(key, return_inverse=True)
            z = all_ @ d
            top = np.full(cell.max() + 1, -1e9)
            np.maximum.at(top, cell, z)
            s += (z > top[cell] - DEEP)[:len(card)]
    return s / 36


def cards(g, p, node):
    """pieces of a primitive: tri, piece of each corner, the pieces that are leaves, their triangles, their middles in metres"""
    tri = g.read(p["indices"]).reshape(-1, 3).astype(np.int64)
    P = g.read(p["attributes"]["POSITION"]).astype(float) * node.get("scale", [1, 1, 1]) + node.get("translation", [0, 0, 0])
    root = pieces(len(P), tri)
    size = np.bincount(root[tri[:, 0]], minlength=len(P))
    n = np.maximum(np.bincount(root, minlength=len(P)), 1)[:, None]
    mid = np.stack([np.bincount(root, P[:, k], len(P)) for k in range(3)], 1) / n
    some = np.flatnonzero((size > 0) & (g.read(p["attributes"]["COLOR_0"])[:, 1] > 0))
    return tri, P, root, some, size, mid


def split(data):
    g = Glb(data)
    for node in g.J["nodes"]:
        leaf = g.leaves(g.J["meshes"][node["mesh"]]) if "mesh" in node else []
        if len(leaf) != 1:                                           # parted already, or no leaves
            continue
        inner = leaf[0]
        tri, P, root, some, size, mid = cards(g, inner, node)
        score = seen(mid[some]) + g.read(inner["attributes"]["COLOR_0"])[some, 3] / 2550  # of two seen equally often the one more open to the sky
        rank = some[np.argsort(-score, kind="stable")]
        keep = np.zeros(len(P), bool)
        keep[rank[np.cumsum(size[rank]) <= min(OUTER, SHARE * len(tri))]] = True
        far = keep[root[tri[:, 0]]]
        if far.sum() < 200:
            continue

        def part(some, new):
            use, to = np.unique(some), np.zeros(len(P), np.uint32)
            to[use] = np.arange(len(use))
            i = inner["indices"]
            return {"attributes": {k: g.put(rows[k][use], q, None if new else q) for k, q in inner["attributes"].items()},
                    "indices": g.put(to[some].reshape(-1, 1).astype(g.type(i)), i, None if new else i)}
        rows = {k: g.read(q) for k, q in inner["attributes"].items()}
        last = {**inner, **part(tri[far], True)}                     # first the copies, then what they are copies of
        inner.update(part(tri[~far], False))
        g.J["meshes"][node["mesh"]]["primitives"].append(last)
    return g.bytes() if g.changed else data


def all_cards(near):
    """middles of all leaf cards of a LOD0, metres"""
    g, out = Glb(near), []
    for node in g.J["nodes"]:
        for p in g.leaves(g.J["meshes"][node["mesh"]]) if "mesh" in node else []:
            _, _, _, some, _, mid = cards(g, p, node)
            out.append(mid[some])
    return np.concatenate(out) if out else None


def sticks_out(pad, half, card, cell=.10):
    """for each pad of LOD1 (its middle, half its size) in how many of 36 views it reaches over the outline of the finest form, or into a gap of it"""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    s = np.zeros(len(pad))
    for a in np.arange(12) * np.pi / 6:
        for e in (-.35, .0, .3):
            d = np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)])
            r = np.array([-np.sin(a), 0, np.cos(a)])
            u = np.cross(r, d)
            c, p = np.stack([card @ r, card @ u], 1), np.stack([pad @ r, pad @ u], 1)
            lo = np.minimum(c.min(0), p.min(0)) - .6
            m = np.zeros(np.ceil((np.maximum(c.max(0), p.max(0)) + .6 - lo) / cell).astype(int), bool)
            m[tuple(((c - lo) / cell).astype(int).T)] = True
            m = binary_dilation(m, iterations=2)                     # a card is about 0.4 m wide
            s += distance_transform_edt(m)[tuple(((p - lo) / cell).astype(int).T)] * cell < half
    return s / 36


def shade(P, N, U, tri, root, leaf):
    """treeForm(): every k-th card, larger; the thickest wood, a little thinner than it is"""
    ids, inv = np.unique(root, return_inverse=True)
    corner = [[] for _ in ids]
    for i, r in enumerate(inv):
        corner[r].append(i)
    face = [[] for _ in ids]
    for t, r in enumerate(inv[tri[:, 0]]):
        face[r].append(t)
    area = np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1) / 2
    some = [q for q in range(len(ids)) if face[q]]
    card, wood = [q for q in some if leaf[ids[q]]], sorted((q for q in some if not leaf[ids[q]]), key=lambda q: -area[face[q]].sum())
    k = max(1, round(sum(len(face[q]) for q in card) / LEAVES)) if all(len(corner[q]) <= 4 for q in card) else 1  # the fronds of a palm are no cards
    pos, uv, idx, n, thick = [], [], [], 0, 0

    def put(q, p):
        nonlocal n
        to = {i: n + j for j, i in enumerate(corner[q])}
        pos.append(p), uv.append(U[corner[q]])
        idx.extend(to[i] for t in face[q] for i in tri[t])
        n += len(p)
    for q in wood:
        if thick and thick + len(face[q]) > WOOD:
            continue
        thick += len(face[q])
        p = P[corner[q]]
        r = area[face[q]].sum() / (6.28 * max(.1, np.linalg.norm(p.max(0) - p.min(0))))
        put(q, p - N[corner[q]] * min(.045, .18 * r))
    kept = card[k >> 1::k]
    c = np.array([P[corner[q]].mean(0) for q in kept])
    heart, big = c.mean(0), np.sqrt(len(card) / max(1, len(kept)))
    for q, m in zip(kept, c):
        p, d = P[corner[q]], m - heart
        half = np.linalg.norm(p - m, axis=1).max()
        put(q, m - d * min(.4, half * .7 * (big - 1) / max(.3, np.linalg.norm(d))) + (p - m) * big)
    return np.concatenate(pos), np.concatenate(uv), np.array(idx)


def finish(data, near):
    """near(look) -> its parted LOD0"""
    g = Glb(data)
    J = g.J
    if any(m["name"] == "shade" for m in J["materials"]):
        return data
    J["materials"].append({"name": "shade", "pbrMetallicRoughness": {}})
    for node in list(J["nodes"]):
        if "mesh" not in node:
            continue
        p, = J["meshes"][node["mesh"]]["primitives"]
        at, look = p["attributes"], node["name"].rsplit(".", 1)[0]
        tri, P, root, some, size, mid = cards(g, p, node)
        C = g.read(at["COLOR_0"])
        leaf = C[:, 1] > 0
        b = C[:, 2] & 0xfe
        fine = near(look)
        fine = all_cards(fine) if fine is not None and size[some].max() <= 2 else None  # the fronds of a palm stay whole
        if fine is not None:
            half = np.zeros(len(P))
            np.maximum.at(half, root, np.linalg.norm(P - mid[root], axis=1))
            hide = np.zeros(len(P), bool)
            score = sticks_out(mid[some], half[some], fine)
            hide[some[score > max(STICKS, np.quantile(score, 1 - HIDE))]] = True  # not more, or one looks through the crown
            b |= hide[root] & leaf
        C[:, 2] = b
        g.put(C, at["COLOR_0"], at["COLOR_0"])
        N = g.read(at["NORMAL"]).astype(float)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        q, u, i = shade(P, N, g.read(at["TEXCOORD_0"]), tri, root, leaf)
        lo, hi = q.min(0), q.max(0)
        half = float((hi - lo).max() / 2 / 32766)
        q = np.round((q - (lo + hi) / 2) / half).astype(np.int16)
        J["meshes"].append({"name": f"shade {look}", "primitives": [{"material": len(J["materials"]) - 1, "indices": g.put(i.reshape(-1, 1).astype(np.uint16), None, componentType=5123, type="SCALAR"),
                            "attributes": {"POSITION": g.put(q, None, componentType=5122, type="VEC3", min=[], max=[]), "TEXCOORD_0": g.put(u, at["TEXCOORD_0"])}}]})
        J["nodes"].append({"name": f"shade {look}", "mesh": len(J["meshes"]) - 1, "translation": ((lo + hi) / 2).tolist(), "scale": [half] * 3})
        J["scenes"][0]["nodes"].append(len(J["nodes"]) - 1)
    return g.bytes()
