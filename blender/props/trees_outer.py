"""What the game needs of a tree besides its looks, worked out when it is published (trees_publish.py), so that the page has nothing to compute: Chrome
without its compiler is ten times slower at that.

split()  LOD0: its leaves in two meshes. LOD0 ends at about 25 m, but the outermost leaves, the LAST primitive with the leaf material, stay on top of LOD1 up to
         about 57 m: the outline against the sky and the light on single leaves remain, for a third of the triangles.
finish() LOD1 of all looks: leaf cards that cover sky which LOD0 leaves open, over its outline or in the gaps of the crown, have an odd COLOR_0.b (the
         phase of the flutter; one step in 255 is not seen); src/props-dev/trees.ts shows them only where the outermost leaves go. As many as it takes for
         as much light through the crown as in LOD0. And for each look a node "shade <look>", the form that throws its shadow (as treeForm() in
         src/props-dev/shadeForms.ts makes it)."""
import numpy as np

import glbpack

OUTER, SHARE = 9000, .6                                              # triangles at most, and share of all leaves at most
LEAVES, WOOD = 1400, 420                                             # triangles of the shadow form
FINE, HIDE = 20., .6                                                 # points a metre when the light through a crown is measured; share of all pads that wait at most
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


def points(g, node, prims, hole, rng):
    """points spread over what one sees of these primitives, metres, and the corner they are next to (as in cards(); one primitive only)"""
    out, of = [], []
    for p in prims:
        at = p["attributes"]
        tri = g.read(p["indices"]).reshape(-1, 3).astype(np.int64)
        P = (g.read(at["POSITION"]).astype(float) * node.get("scale", [1, 1, 1]) + node.get("translation", [0, 0, 0]))[tri]
        n = np.ceil(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2 * FINE * FINE * 2 + 1).astype(int)
        t = np.repeat(np.arange(len(tri)), n)
        b = rng.random((len(t), 2))
        far = b.sum(1) > 1
        b[far] = 1 - b[far]
        b = np.c_[1 - b.sum(1), b]
        if g.J["materials"][p["material"]]["name"].startswith("leaves_"):
            uv = np.einsum("ij,ijk->ik", b, g.read(at["TEXCOORD_0"]).astype(float)[tri[t]])
            if g.type(at["TEXCOORD_0"]) == np.uint16:
                uv /= 65535
            h, w = hole.shape
            ok = ~hole[(uv[:, 1] % 1 * h).astype(int) % h, (uv[:, 0] % 1 * w).astype(int) % w]
            t, b = t[ok], b[ok]
        out.append(np.einsum("ij,ijk->ik", b, P[t]))
        of.append(tri[t, 0])
    return np.concatenate(out), np.concatenate(of)


def waits(all_, outer, wood, pad, of, n):
    """which of n pads (points `pad` of pad `of`) wait while the outermost leaves are there: those that cover the most sky seen through LOD0 for what
    they fill, until the crown lets through as much as LOD0"""
    from scipy.ndimage import binary_closing, binary_erosion
    bad, good, views = np.zeros(n), np.zeros(n), []
    top = all_[:, 1].max()
    for a in np.arange(5) * np.pi / 5 + .3:
        for e in (-.3, .05):
            d = np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)])
            r = np.array([-np.sin(a), 0, np.cos(a)])
            u = np.cross(r, d)
            q = [np.stack([x @ r, x @ u], 1) for x in (all_, outer, wood, pad)]
            lo = np.min([x.min(0) for x in q], 0) - .5
            size = np.ceil((np.max([x.max(0) for x in q], 0) + .5 - lo) * FINE).astype(int)
            cell = [((x - lo) * FINE).astype(int) @ [size[1], 1] for x in q]
            m, still = np.zeros(size.prod(), bool), np.zeros(size.prod(), bool)
            m[cell[0]] = True
            still[cell[1]] = still[cell[2]] = True
            pair = np.unique(cell[3] * n + of)
            c, k = pair // n, pair % n
            free = ~still[c]                                         # only what no outer leaf and no limb covers anyway
            c, k = c[free], k[free]
            bad += np.bincount(k[~m[c]], minlength=n)
            good += np.bincount(k[m[c]], minlength=n)
            crown = binary_erosion(binary_closing(m.reshape(size), iterations=8), iterations=5).ravel()  # without its frayed rim
            views.append((c, k, still | ~crown, (crown & ~m).sum()))
    rank = np.argsort(-(bad / np.maximum(bad + good, 1)), kind="stable")
    rank = rank[bad[rank] > 0]
    place = np.full(n, n)
    place[rank] = np.arange(len(rank))
    hi = min(len(rank), int(HIDE * n))
    lo = min(hi, int((bad > good).sum()))                            # these reach over the outline, or hang in a gap
    while lo < hi:                                                   # the fewest that leave as much open as LOD0
        mid = (lo + hi) // 2
        open_ = want = 0
        for c, k, shut, w in views:
            f = shut.copy()
            f[c[place[k] >= mid]] = True
            open_ += (~f).sum()
            want += w
        lo, hi = (lo, mid) if open_ >= want else (mid + 1, hi)
    return place < lo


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


def holes(picture, cutoff):
    """where a picture of leaves lets one through; a quarter of its size, as from 25 m"""
    from PIL import Image
    im = Image.open(picture).convert("RGBA").getchannel("A")
    return np.asarray(im.resize((im.width // 4, im.height // 4), 3)) < cutoff * .8 * 255


def finish(data, near, hole):
    """near(look) -> its parted LOD0; hole: where the picture of the leaves lets one through"""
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
        if fine is not None and size[some].max() <= 2:                # the fronds of a palm stay whole
            rng = np.random.default_rng(1)
            f = Glb(fine)
            seen_, last = [], []
            for q in f.J["nodes"]:
                if "mesh" in q:
                    prims = f.J["meshes"][q["mesh"]]["primitives"]
                    seen_.append(points(f, q, prims, hole, rng)[0])
                    last += [points(f, q, l[-1:], hole, rng)[0] for l in [f.leaves(f.J["meshes"][q["mesh"]])] if len(l) > 1]
            if last:
                q, of = points(g, node, [p], hole, rng)
                l = leaf[of]
                number = np.zeros(len(P), np.int64)
                number[some] = np.arange(len(some))
                hide = np.zeros(len(P), bool)
                hide[some[waits(np.concatenate(seen_), np.concatenate(last), q[~l], q[l], number[root[of[l]]], len(some))]] = True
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
