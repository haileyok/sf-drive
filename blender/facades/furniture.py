"""The furniture of the shops as geometry, for panes that one looks through from close by: what stands or hangs in the rooms of rooms.py, with its light in the vertices.

  python blender/facades/furniture.py <outdir> [room ...]          no Blender: the rooms are built by rooms.py itself, with a stand-in for bpy that only takes notes

A picture tells how far things are, but not what they hide: from the side a bench ends in rags. So here are the things that reach further than a hand into the room, a few thousand
corners for each room, and once more (far_{room}.npy) how far everything else is from the camera of the pictures. Light: paths from every corner, once for the day behind the window
and once for the lamps, in the units of the pictures (radiance of a white surface). pack_rooms.py writes both for the game.
"""
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
WHITE = np.array([0.2126, 0.7152, 0.0722])


# ------------------------------------------------------------------------------------------------ rooms.py without Blender

class Mat:
    def __init__(self, c, rough=0.7, emit=0.0, wood=False, metal=0.0, grp=""):
        self.c, self.rough, self.emit, self.wood, self.metal, self.grp = np.clip(np.array(c, float), 0, 1), rough, emit, wood, metal, grp if emit else ""


class Thing:
    """One object: what it is made from (so that it can be drawn with fewer corners), and its box."""
    def __init__(self, kind, p, m, seen=True):
        self.kind, self.p, self.m, self.seen = kind, p, m, seen
        V = self.fine()[0]; self.lo, self.hi = V.min(0), V.max(0)

    def fine(self):
        """Corners and triangles for the paths of light."""
        k, p = self.kind, self.p
        if k == "box":
            x0, x1, y0, y1, z0, z1 = p[:6]; V = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
            return V, tri([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
        if k == "cyl":
            x, y, z0, z1, r0, r1, n = p; a = np.arange(n) * 2 * math.pi / n; V = np.concatenate([np.stack([x + r * np.cos(a), y + r * np.sin(a), a * 0 + z], 1) for r, z in ((r0, z0), (r1, z1))])
            return V, tri([(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))])
        if k == "ball":
            V, _, F = globe(*p, 14, 8); return V, F
        return np.array(p[0], float), tri(p[1])


def inner(V, N, F, most=0.06):
    """Where the light of each corner is measured: a little further in on its face. In the corner itself, where things touch, it is dark, and all between two dark corners would be."""
    n = len(V); par = np.arange(n)
    for f in F:
        for a, b in ((f[0], f[1]), (f[1], f[2])):
            if N[a] @ N[b] < 0.3: continue
            while par[a] != a: a = par[a]
            while par[b] != b: b = par[b]
            par[a] = b
    for a in range(n):
        b = a
        while par[b] != b: b = par[b]
        par[a] = b
    out = V.copy()
    for g in np.unique(par):
        i = np.flatnonzero(par == g); lo, hi = V[i].min(0), V[i].max(0); size = hi - lo; thin = np.sort(size)[1] < 0.03; step = size * 0.25 if thin else np.minimum(size * 0.2, most); out[i] += np.where(V[i] < lo + size * 0.02 + 1e-6, step, 0) - np.where(V[i] > hi - size * 0.02 - 1e-6, step, 0)
    return out


def tri(faces):
    return np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)], int).reshape(-1, 3)


def globe(x, y, z, r, sz, n, m):
    a = np.linspace(0, 2 * math.pi, n + 1); b = np.linspace(-math.pi / 2, math.pi / 2, m + 1); a, b = np.meshgrid(a, b)
    N = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1).reshape(-1, 3); V = N * (r, r, r * sz) + (x, y, z); N = N / (1, 1, sz); N /= np.linalg.norm(N, axis=1, keepdims=True)
    F = [t for j in range(m) for i in range(n) for q in ((j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i),) for t in (([q[0], q[1], q[2]],) if j else ()) + (([q[0], q[2], q[3]],) if j < m - 1 or not j else ())]
    return V, N, np.array(F)


def rooms():
    """The names of rooms.py, with a Room that takes notes."""
    src = (HERE / "rooms.py").read_text(); src = src[:src.rindex("for i in ONLY")]
    bpy, mu = types.ModuleType("bpy"), types.ModuleType("mathutils"); mu.Vector = tuple; sys.modules.update(bpy=bpy, mathutils=mu)
    was, sys.argv = sys.argv, ["rooms.py", "--", "."]; ns = {"__name__": "rooms", "__file__": str(HERE / "rooms.py")}
    ops = types.SimpleNamespace(wm=types.SimpleNamespace(read_factory_settings=lambda **k: None)); bpy.ops = ops
    exec(compile(src, "rooms.py", "exec"), ns); sys.argv = was; Room = ns["Room"]

    class Notes(Room):
        def __init__(self, *a, **k):
            self.things, self.lamps, self.shell = [], [], 5; super().__init__(*a, **k)

        def mat(self, c, rough=0.7, emit=0.0, wood=False, metal=0.0): m = Mat(c, rough, emit, wood, metal, self.grp); m.pr = self.pr; return m

        def add(self, verts, faces, m, smooth=False):
            t = Thing("mesh", (verts, faces, smooth), m); self.things.append(t); return t

        def box(self, x0, x1, y0, y1, z0, z1, c, rough=0.7, emit=0.0, wood=False, metal=0.0, bevel=0.0):
            t = Thing("box", (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), min(z0, z1), max(z0, z1), bevel), self.mat(c, rough, emit, wood, metal)); self.things.append(t); return t

        def cyl(self, x, y, z0, z1, r0, c, r1=None, rough=0.6, emit=0.0, n=24, metal=0.0):
            t = Thing("cyl", (x, y, z0, z1, r0, r0 if r1 is None else r1, n), self.mat(c, rough, emit, False, metal)); self.things.append(t); return t

        def ball(self, x, y, z, r, c, emit=0.0, sz=1.0): self.things.append(Thing("ball", (x, y, z, r, sz), self.mat(c, 0.6, emit)))

        def light(self, x, y, z, power, size=0.25, c=(1, 1, 1)): self.lamps.append((np.array([x, y, z], float), power, size, float(np.dot(c, WHITE)), None, 0.0, 0.0, self.grp))

        def spot(self, x, y, z, at, power, cone=52, c=(0.06, 0.06, 0.06), arm=0.0, e=60):
            d = np.subtract(at, (x, y, z)); d = d / np.linalg.norm(d); u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); o = np.array([x, y, z], float)
            ring = lambda q, r: [tuple(o + d * q + (u * math.cos(2 * math.pi * k / 14) + v * math.sin(2 * math.pi * k / 14)) * r) for k in range(14)]
            self.add(ring(0, 0.045) + ring(-0.13, 0.038), [(k, (k + 1) % 14, 14 + (k + 1) % 14, 14 + k) for k in range(14)] + [tuple(range(14, 28))], self.mat(c, 0.4), True)
            self.add(ring(-0.004, 0.042), [tuple(range(14))[::-1]], self.mat((1, 1, 1), 0.5, e))
            if arm: self.cyl(x, y, z, z + arm, 0.008, c)
            self.lamps.append((o + d * 0.02, power * 6, 0.03, 1.0, d, math.cos(math.radians(cone) / 2), 0.7, self.grp))

        def sheet(self, v, e, grp, seen=False):
            t = Thing("mesh", (v, [(0, 1, 2, 3)], False), Mat((1, 1, 1), 0.9, e, grp=grp), seen); self.things.append(t)

        def render(self): pass
    ns["Room"] = Notes; bunch = ns["bunch"]

    def plainer(r, *a, **k):
        """Flowers: every other head, a cap of eleven corners instead of a ball of 35, and every fourth leaf, all of them a little larger."""
        bunch(r, *a, **k); leaves, heads = r.things[-2:]; v, f, _ = leaves.p; keep = f[::4]; leaves.p = ([tuple(np.array(v[q[0]]) + (np.array(v[c]) - v[q[0]]) * 1.35) for q in keep for c in q], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(keep))], False)
        V = np.array(heads.p[0]).reshape(-1, 35, 3)[::2]; lo, hi = V.min(1), V.max(1); c, h = (lo + hi) / 2, (hi - lo) / 2; t = np.arange(5) * 0.4 * math.pi; o = np.vstack([[[0, 0, 1]], np.stack([np.cos(t) * 0.72, np.sin(t) * 0.72, t * 0 + 0.66], 1), np.stack([np.cos(t + 0.63), np.sin(t + 0.63), t * 0 - 0.25], 1)]); W = c[:, None] + h[:, None] * o[None] * 1.25
        F = [q for i in range(5) for j in [(i + 1) % 5] for q in ((0, 1 + i, 1 + j), (1 + i, 6 + i, 1 + j), (1 + j, 6 + i, 6 + j))]; heads.p = (W.reshape(-1, 3).tolist(), [tuple(11 * i + q for q in f_) for i in range(len(V)) for f_ in F], True)
    ns["bunch"] = plainer; return ns


def make(ns, i):
    r = ns[f"r{i}"]()
    if i in ns["WINDOWS"]:
        for k in range(4): x = (k - 1.5) * r.W * 0.24; r.spot(x, 0.16, r.H - 0.22, (x * 1.05, 1.5, 0.5), ns["WINDOWS"][i], 62, arm=0.1)
    r.sheet([(-r.W * 0.45, 0.02, 0.4), (r.W * 0.45, 0.02, 0.4), (r.W * 0.45, 0.02, r.H - 0.3), (-r.W * 0.45, 0.02, r.H - 0.3)], 1.0, "day")
    return r


# ------------------------------------------------------------------------------------------------ what becomes geometry

def standing(r, reach=0.6):
    """Which things leave the picture: whatever hangs together with something that reaches further than `reach` into the room from its walls. Lists of places in r.things."""
    T = r.things; n = len(T); lo, hi = np.array([t.lo for t in T]), np.array([t.hi for t in T]); W, D, H = r.W, r.D, r.H
    from_wall = np.minimum(np.minimum(hi[:, 0] + W / 2, W / 2 - lo[:, 0]), D - lo[:, 1])
    flat = (from_wall < 0.07) | (hi[:, 2] < 0.031) | ((lo[:, 2] > H - 0.08) & (hi[:, 2] - lo[:, 2] < 0.08)); flat[:r.shell] = True; flat |= ~np.array([t.seen for t in T])
    parent = np.arange(n)
    def root(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    use = np.flatnonzero(~flat); e = 0.006
    for q, a in enumerate(use):
        b = use[q + 1:]; hit = b[np.all((lo[b] - e < hi[a]) & (hi[b] + e > lo[a]), 1)]
        for c in hit: parent[root(c)] = root(a)
    groups = {}
    for a in use: groups.setdefault(root(a), []).append(a)
    # benches along the walls, too, but no shelves full of goods
    return [g for g in groups.values() if from_wall[g].max() > reach or (from_wall[g].max() > 0.3 and len(g) < 13 and hi[g][:, 2].max() < 1.4 and (hi[g] - lo[g])[:, :2].max() > 0.5)], from_wall


CUBE = ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))       # axis and side of each face of a box


def buried(P, boxes, but):
    """Is each point inside one of the boxes?"""
    lo, hi = boxes; return np.array([bool(np.any(np.all((lo < p) & (hi > p), 1) & but)) for p in P])


def drawn(t, solid, own, D):
    """Corners, normals and triangles of a thing as the game draws it: round things with as many sides as their size needs, edges of boxes a little blunt (at no cost: the strips
    along them lie between corners that are there anyway), without the faces that nobody can see from before the window."""
    k, p = t.kind, t.p; but = np.ones(len(solid[0]), bool); but[own] = False
    if k == "box":
        lo, hi = np.array(p[0:6:2]), np.array(p[1:6:2]); size = hi - lo; b = min(max(p[6], 0.006) if size.max() > 0.25 else 0.003, size.min() * 0.3); V, N, F, at = [], [], [], {}
        for f, (ax, s) in enumerate(CUBE):
            o = [a for a in range(3) if a != ax]; c = np.zeros((4, 3))
            for q, (i, j) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): c[q, ax] = hi[ax] if s > 0 else lo[ax]; c[q, o[0]] = hi[o[0]] - b if i else lo[o[0]] + b; c[q, o[1]] = hi[o[1]] - b if j else lo[o[1]] + b
            n = np.zeros(3); n[ax] = s
            if (ax == 1 and s > 0) or (ax == 2 and s < 0 and (hi[2] < 1.0 or lo[2] < 0.01)) or buried(np.vstack([c, c.mean(0)]) + n * 0.002, solid, but).all(): continue
            cells = [max(1, round(size[a] / 0.45)) if size[a] > 0.8 else 1 for a in o]; g = np.array([[c[0] + (c[1] - c[0]) * i / cells[0] + (c[3] - c[0]) * j / cells[1] for i in range(cells[0] + 1)] for j in range(cells[1] + 1)]).reshape(-1, 3); m = cells[0] + 1
            flip = (np.cross(c[1] - c[0], c[2] - c[0]) @ n) < 0; base = sum(map(len, V)); V.append(g); N.append(np.tile(n, (len(g), 1)))
            for j in range(cells[1]):
                for i in range(cells[0]): q = [j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i]; q = q[::-1] if flip else q; F += [[base + q[0], base + q[1], base + q[2]], [base + q[0], base + q[2], base + q[3]]]
            at[ax, s] = (base, m, cells, o)
        # the blunt edges between two faces that are both there
        for (a, s), (base, m, cells, o) in at.items():
            for (a2, s2), (base2, m2, cells2, o2) in at.items():
                if a2 <= a: continue
                along = 3 - a - a2; row = lambda B, M, C, O, ax2, side: [B + (j * M + (C[0] if side > 0 else 0) if O[0] == ax2 else (C[1] if side > 0 else 0) * M + j) for j in range((C[1] if O[0] == ax2 else C[0]) + 1)]
                u, v = row(base, m, cells, o, a2, s2), row(base2, m2, cells2, o2, a, s)
                if len(u) != len(v): u, v = [u[0], u[-1]], [v[0], v[-1]]
                P = np.vstack(V); mid = np.zeros(3); mid[a], mid[a2] = s, s2
                for i in range(len(u) - 1):
                    q = [u[i], u[i + 1], v[i + 1], v[i]]; q = q[::-1] if np.cross(P[q[1]] - P[q[0]], P[q[2]] - P[q[0]]) @ mid < 0 else q; F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
        P = np.vstack(V) if V else None
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    if not all((a, s) in at for a, s in ((0, sx), (1, sy), (2, sz))): continue
                    q = [b_ + (c_[1] if S[o_[1]] > 0 else 0) * m_ + (c_[0] if S[o_[0]] > 0 else 0) for S in ((sx, sy, sz),) for b_, m_, c_, o_ in (at[0, sx], at[1, sy], at[2, sz])]; F.append(q[::-1] if np.cross(P[q[1]] - P[q[0]], P[q[2]] - P[q[0]]) @ (sx, sy, sz) < 0 else q)
        return (P, np.vstack(N), np.array(F)) if V else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int))
    if k == "ball":
        r = p[3]
        if r < 0.06:      # fruit in a heap: a cap
            a = np.arange(6) * math.pi / 3; d = np.stack([np.cos(a), np.sin(a), a * 0], 1); N = np.vstack([d * 0.94 + (0, 0, -0.34), d * 0.77 + (0, 0, 0.64), [[0, 0, 1]]]); F = [t_ for i in range(6) for j in [(i + 1) % 6] for t_ in ([i, j, 6 + j], [i, 6 + j, 6 + i], [6 + i, 6 + j, 12])]
            return N * (r * 1.04, r * 1.04, r * p[4] * 1.04) + p[:3], N, np.array(F)
        return globe(*p, *((12, 7) if r < 0.1 else (18, 10)))
    if k == "cyl":
        x, y, z0, z1, r0, r1, _ = p; r = max(r0, r1); n = 4 if r < 0.008 else 5 if r < 0.015 else 7 if r < 0.03 else 9 if r < 0.05 else 12 if r < 0.12 else 18 if r < 0.3 else 24; a = (np.arange(n) + 0.5) * 2 * math.pi / n; s = (r0 - r1) / max(z1 - z0, 1e-6); d = np.stack([np.cos(a), np.sin(a), a * 0], 1)
        m = max(1, round((z1 - z0) / 0.45)) if z1 - z0 > 0.8 and r > 0.03 else 1; V = [d * (r0 + (r1 - r0) * j / m) + (x, y, z0 + (z1 - z0) * j / m) for j in range(m + 1)]; N = [(d + (0, 0, s)) / math.hypot(1, s)] * (m + 1)
        F = [t_ for j in range(m) for i in range(n) for t_ in ([j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n], [j * n + i, (j + 1) * n + (i + 1) % n, (j + 1) * n + i])]
        for z, q, up in ((z0, r0, -1), (z1, r1, 1)):
            c = d * q + (x, y, z)
            if q < 0.006 or (up < 0 and (z1 < 1.0 or z0 < 0.01)) or buried(np.vstack([c * 0.98 + np.array([x, y, z]) * 0.02, [[x, y, z]]]) + (0, 0, up * 0.002), solid, but).all(): continue
            base = sum(map(len, V)); V.append(c); N.append(np.tile([0, 0, up], (n, 1))); F += [[base, base + i, base + i + 1] if up > 0 else [base, base + i + 1, base + i] for i in range(1, n - 1)]
        return np.vstack(V), np.vstack(N), np.array(F)
    # anything else: normals of the faces around a corner that don't differ by more than 40 degrees
    V, F = t.fine(); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); size = np.linalg.norm(n, axis=1); ok = size > 1e-9; F, n = F[ok], n[ok] / size[ok, None]; of = {}
    for f, tr in enumerate(F):
        for c in tr: of.setdefault(tuple(np.round(V[c], 5)), []).append(f)
    new, out, W, M = {}, [], [], []
    for f, tr in enumerate(F):
        q = []
        for c in tr:
            key = tuple(np.round(V[c], 5)); g = [e for e in of[key] if n[e] @ n[f] > (0.25 if t.p[2] else 0.76)]; m = n[g].sum(0); m = m / max(np.linalg.norm(m), 1e-9); w = (key, tuple(np.round(m, 2)))
            if w not in new: new[w] = len(W); W.append(V[c]); M.append(m)
            q.append(new[w])
        out.append(q)
    W, M, out = np.array(W).reshape(-1, 3), np.array(M).reshape(-1, 3), np.array(out, int).reshape(-1, 3)
    # what isn't closed (leaves, shades of lamps) is seen from both sides
    edge = {}
    for f in F:
        for a, b in ((0, 1), (1, 2), (2, 0)): e = tuple(sorted((tuple(np.round(V[f[a]], 5)), tuple(np.round(V[f[b]], 5))))); edge[e] = edge.get(e, 0) + 1
    return W, M, np.vstack([out, out[:, ::-1]]) if sum(v == 1 for v in edge.values()) > 0 else out


# strokes of letters in a cell one wide and one high (x0, x1, y0, y1): T H M W, then I O A U. Every second shop is the mirror image of its room, so there are only letters that stay
# themselves in a mirror, and names that are nothing real read from either end (never put them together at random: words come out that nobody wants on a box)
NAMES = "TAMIWO WUMATI MUTIHA TOMAWI HITUMA OWATIM MITOWA WATUHI AMIWUT TIWOMA UMATOH IWATOM TAWO MITU WIMA HUMI UTAWI MIHUT".split()
LETTERS = (((0, 1, 0.74, 1), (0.36, 0.64, 0, 0.74)), ((0, 0.28, 0, 1), (0.72, 1, 0, 1), (0.28, 0.72, 0.38, 0.62)), ((0, 0.24, 0, 1), (0.76, 1, 0, 1), (0.24, 0.76, 0.78, 1), (0.4, 0.6, 0.36, 0.78)),
           ((0, 0.24, 0, 1), (0.76, 1, 0, 1), (0.24, 0.76, 0, 0.22), (0.4, 0.6, 0.22, 0.64)), ((0.36, 0.64, 0, 1),), ((0, 0.28, 0, 1), (0.72, 1, 0, 1), (0.28, 0.72, 0.76, 1), (0.28, 0.72, 0, 0.24)),
           ((0, 0.28, 0, 1), (0.72, 1, 0, 1), (0.28, 0.72, 0.76, 1), (0.28, 0.72, 0.34, 0.54)), ((0, 0.28, 0, 1), (0.72, 1, 0, 1), (0.28, 0.72, 0, 0.24)))
STROKES = dict(zip("THMWIOAU", LETTERS))


def printed(t, solid, own):
    """What is printed on a carton that stands about, as `printed` in rooms.py has it for those on the shelves, but as flat pieces a millimetre before its faces: [corners, normals,
    triangles, colour of each corner]. On the sides, which one only sees aslant, there are no letters, just where they would be."""
    lo, hi, c = np.array(t.p[0:6:2]), np.array(t.p[1:6:2]), t.m.c; size = hi - lo; but = np.ones(len(solid[0]), bool); but[own] = False; V, N, F, C = [], [], [], []
    q = np.random.default_rng([int(v * 1000) for v in c]); pick = lambda a: np.array(a[q.integers(len(a))]); light = c.mean() > 0.33
    dark = ((0.5, 0.04, 0.03), (0.03, 0.08, 0.26), (0.04, 0.17, 0.08), (0.05, 0.05, 0.055), (0.62, 0.3, 0.03)); pale = ((0.78, 0.75, 0.66), (0.78, 0.75, 0.66), (0.76, 0.55, 0.1), (0.7, 0.74, 0.76)); d, e = pick(dark if light else pale), pick(pale if light else dark); kind, word = q.integers(5), NAMES[q.integers(len(NAMES))]
    for ax, s in ((1, -1), (0, -1), (0, 1)):
        o = 1 - ax; w, h = size[o], size[2]; g = np.array([[(lo + hi)[o] / 2 + a * w * 0.4, lo[2] + h * b] for a in (-1, 0, 1) for b in (0.15, 0.85)]); P = np.zeros((6, 3)); P[:, ax] = (hi if s > 0 else lo)[ax] + s * 0.024; P[:, o], P[:, 2] = g[:, 0], g[:, 1]
        if min(w, h) < 0.07 or buried(P, solid, but).all(): continue
        n = np.zeros(3); n[ax] = s; lift = 0.001; right = s if ax == 0 else 1; many = max(1, round(w / h * 0.8)) if w > 0.45 else 1; w = w / many       # which way one reads; packs side by side in a wide pile
        def piece(x0, x1, y0, y1, col, up=1, corners=None):
            p = np.array(corners if corners is not None else ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), float); X = np.zeros((len(p), 3)); X[:, ax] = (hi if s > 0 else lo)[ax] + s * lift * up; X[:, o] = (lo + hi)[o] / 2 + right * ((p[:, 0] - 0.5) * (w - 0.012) + (pack - (many - 1) / 2) * w); X[:, 2] = lo[2] + 0.004 + p[:, 1] * (h - 0.01)
            f = np.array([(0, i, i + 1) for i in range(1, len(p) - 1)]); f = f[:, ::-1] if np.cross(X[1] - X[0], X[2] - X[0]) @ n < 0 else f; b = sum(map(len, V)); V.append(X); N.append(np.tile(n, (len(p), 1))); F.append(f + b); C.append(np.tile(col, (len(p), 1)))
        def name(y0, y1, col, up=2, a=0.14, b=0.86):
            k = len(word); W = (b - a) / k
            if ax == 0: piece(a, b - W * 0.4, y0 + (y1 - y0) * 0.15, y1 - (y1 - y0) * 0.15, col, up); return
            for i, l in enumerate(word):
                for x0, x1, z0, z1 in STROKES[l]: piece(a + W * (i + x0 * 0.76), a + W * (i + x1 * 0.76), y0 + (y1 - y0) * z0, y0 + (y1 - y0) * z1, col, up)
        ink = np.array((0.05, 0.05, 0.06))
        for pack in range(many):
            if kind == 0: piece(0, 1, 0.33, 0.69, d); name(0.42, 0.6, c); piece(0.16, 0.7, 0.12, 0.16, d)
            elif kind == 1: piece(0.1, 0.9, 0.16, 0.84, (0.76, 0.74, 0.68)); name(0.58, 0.74, c if c.mean() < 0.45 else ink, a=0.17, b=0.83); piece(0.17, 0.74, 0.42, 0.45, ink, 2); piece(0.17, 0.6, 0.33, 0.36, ink, 2)
            elif kind == 2: piece(0, 1, 0.6, 1, d); name(0.68, 0.87, c); r = 0.2 * min(w, h); piece(0, 0, 0, 0, e, 1, [(0.5 + r / w * math.cos(k * math.pi / 4), 0.31 + r / h * math.sin(k * math.pi / 4)) for k in range(8)])
            elif kind == 3:
                for k in range(3): piece(0, 0, 0, 0, d, 1, [(0.04 + 0.32 * k, 0.06), (0.18 + 0.32 * k, 0.06), (0.3 + 0.32 * k, 0.4), (0.16 + 0.32 * k, 0.4)])
                name(0.55, 0.78, d, 1)
            else: piece(0, 1, 0.1, 0.16, d); piece(0, 1, 0.86, 0.92, d); name(0.44, 0.68, d, 1); piece(0.18, 0.76, 0.28, 0.32, d)
            if pack: piece(-0.012, 0.004, 0, 1, c * 0.25)
    return [np.vstack(a) for a in (V, N, F, C)] if V else None


# ------------------------------------------------------------------------------------------------ light

class Light:
    """What a white surface sends back at a place in the room (radiance), for one group of lamps: paths of a few bounces, at each a look at one of the lamps."""
    def __init__(self, r, grp, seed=1):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        V, A, E = [], [], []
        for t in r.things:
            v, f = t.fine(); V.append(v[f]); A += [float(t.m.c @ WHITE)] * len(f); E += [t.m.emit * float(t.m.c @ WHITE) if t.m.grp == grp else 0.0] * len(f)
        V = np.concatenate(V); self.albedo = np.array(A) * 0.98; n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); size = np.linalg.norm(n, axis=1); self.n = n / np.maximum(size, 1e-12)[:, None]
        self.scene = rtcore_scene.EmbreeScene(); TriangleMesh(self.scene, V.astype(np.float32)); self.rng = np.random.default_rng(seed)
        lit = np.flatnonzero((np.array(E) > 0) & (size > 1e-10)); L = [q for q in r.lamps if q[7] == grp and q[1] > 0]
        # lamps: places, then triangles that glow. `at`, two edges (none for a lamp), strength, the cone of a spot
        z = np.zeros((len(L), 3)); self.at = np.concatenate([np.array([q[0] for q in L]).reshape(-1, 3), V[lit, 0]]); self.e1 = np.concatenate([z, V[lit, 1] - V[lit, 0]]); self.e2 = np.concatenate([z, V[lit, 2] - V[lit, 0]]); self.nl = np.concatenate([z, self.n[lit]])
        self.soft = np.concatenate([[q[2] for q in L], np.zeros(len(lit))]); self.is_lamp = np.arange(len(self.at)) < len(L); area = size[lit] / 2; self.I = np.concatenate([[q[1] * q[3] / (4 * math.pi) for q in L], np.array(E)[lit] * area])
        self.dir = np.concatenate([np.array([q[4] if q[4] is not None else (0, 0, 0) for q in L]).reshape(-1, 3), np.zeros((len(lit), 3))]); self.cone = np.concatenate([[q[5] if q[4] is not None else -9 for q in L], np.full(len(lit), -9.0)]); self.blend = np.concatenate([[max(q[6], 1e-3) for q in L], np.ones(len(lit))])
        power = np.concatenate([[q[1] * (0.15 if q[4] is not None else 1) for q in L], np.array(E)[lit] * area * 2 * math.pi]); self.p = power / power.sum() if len(power) and power.sum() > 0 else None

    def direct(self, x, n, many=8):
        if self.p is None: return np.zeros(len(x))
        N = len(x); R = self.rng; j = np.searchsorted(np.cumsum(self.p), R.random((N, many)) * 0.999999); u, v = R.random((2, N, many)); f = u + v > 1; u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
        y = self.at[j] + self.e1[j] * u[..., None] + self.e2[j] * v[..., None]; b = R.normal(size=(N, many, 3)); y += b / np.linalg.norm(b, axis=-1, keepdims=True) * self.soft[j][..., None]
        d = y - x[:, None]; q = np.maximum((d * d).sum(-1), 0.0016); l = np.sqrt(q); w = d / l[..., None]; g = np.maximum((w * n[:, None]).sum(-1), 0) * self.I[j] / (math.pi * q)
        g *= np.where(self.is_lamp[j], 1.0, np.abs((w * self.nl[j]).sum(-1))); c = -(w * self.dir[j]).sum(-1); c0 = self.cone[j]; s = np.clip((c - c0) / np.maximum((1 - c0) * self.blend[j], 1e-6), 0, 1); g *= np.where(c0 > -5, s * s * (3 - 2 * s), 1.0); g /= self.p[j]
        tot = g.sum(1); k = (np.cumsum(g, 1) < R.random(N)[:, None] * tot[:, None]).sum(1).clip(0, many - 1); i = np.arange(N); on = tot > 1e-9; seen = np.zeros(N, bool)
        if on.any(): dist = l[i, k][on].astype(np.float32); seen[on] = self.first(x[on], w[i, k][on])[1] > dist - np.maximum(0.004, 0.02 * self.soft[j[i, k]][on])
        return np.where(seen, tot / many, 0)

    def first(self, x, d):
        h = self.scene.run(x.astype(np.float32), d.astype(np.float32), output=1); t = h["tfar"]; return h["primID"], np.where(h["primID"] < 0, 1e9, t)

    def at_(self, P, N, paths=384, bounces=4):
        out = np.zeros(len(P)); step = max(1, 300000 // paths)
        for a in range(0, len(P), step):
            m = len(P[a:a + step]); x = np.repeat(P[a:a + step], paths, 0); n = np.repeat(N[a:a + step], paths, 0); who = np.repeat(np.arange(m), paths); k = np.ones(len(x)); L = np.zeros(m); x = x + n * 0.0015
            for b in range(bounces):
                L += np.bincount(who, k * self.direct(x, n), m)
                if b == bounces - 1: break
                u, v = self.rng.random((2, len(x))); r, f = np.sqrt(u), 2 * math.pi * v; t = np.cross(n, np.where(np.abs(n[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True); d = t * (r * np.cos(f))[:, None] + np.cross(n, t) * (r * np.sin(f))[:, None] + n * np.sqrt(1 - u)[:, None]
                i, far = self.first(x, d); on = i >= 0; x, d, i, far, k, who = x[on], d[on], i[on], far[on], k[on], who[on]; m_ = self.n[i]; n = np.where((m_ * d).sum(1)[:, None] > 0, -m_, m_); x = x + d * far[:, None] + n * 0.0015; k = k * self.albedo[i]
                # those that carry little stop, the others stand for them
                live = np.clip(k * 1.5, 0.1, 1); on = self.rng.random(len(k)) < live; x, n, k, who = x[on], n[on], (k / live)[on], who[on]
            out[a:a + step] = L / paths
        return out


def girdled(T, of, V, N, F):
    """Corners half way up something round that lie in what is wrapped around it, a barrel's under its hoop: no light comes there, and it is dark as far as the next corner."""
    P = V + N * 0.004; bad = np.zeros(len(V), bool)
    for a in set(of.tolist()):
        if T[a].kind != "cyl": continue
        z0, z1 = T[a].p[2:4]; own = np.flatnonzero((of == a) & (V[:, 2] > z0 + 0.01) & (V[:, 2] < z1 - 0.01))
        for b, t in enumerate(T):
            if b == a or t.kind != "cyl" or not len(own): continue
            x, y, w0, w1, r0, r1, _ = t.p; q = P[own]; bad[own] |= (q[:, 2] > w0) & (q[:, 2] < w1) & (np.hypot(q[:, 0] - x, q[:, 1] - y) < r0 + (r1 - r0) * (q[:, 2] - w0) / max(w1 - w0, 1e-6))
    return bad


def passed_on(L, bad, F):
    """The light of the corners around them for those that are `bad`."""
    L, left = L.copy(), bad.copy(); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); E = np.concatenate([E, E[:, ::-1]])
    while left.any():
        e = E[left[E[:, 0]] & ~left[E[:, 1]]]
        if not len(e): break
        n = np.bincount(e[:, 0], minlength=len(L)); got = n > 0; L[got] = np.bincount(e[:, 0], L[e[:, 1]], len(L))[got] / n[got]; left &= ~got
    return L


def far(r, gone, n=1024, m=640):
    """How far what stays in the pictures is from their camera, along the view (metres), one ray in the middle of each pixel. The first row is the floor."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    V = np.concatenate([v[f] for v, f in (t.fine() for k, t in enumerate(r.things) if t.seen and k not in gone)]); sc = rtcore_scene.EmbreeScene(); TriangleMesh(sc, V.astype(np.float32))
    x, z = np.meshgrid(((np.arange(n) + 0.5) / n * 2 - 1) * r.W / 2, ((np.arange(m) + 0.5) / m * 2 - 1) * r.H / 2); d = np.stack([x, x * 0 + r.D, z], -1).reshape(-1, 3); l = np.linalg.norm(d, axis=1); d /= l[:, None]
    # no farther in front of the window than that things right behind it are there, too
    o = np.array([0, -r.D, r.H / 2]) + d * (l * 1.0002)[:, None]; h = sc.run(o.astype(np.float32), d.astype(np.float32), output=1); t = np.where(h["primID"] < 0, r.D * 2, l * 1.0002 + h["tfar"]); return (t / l * r.D).reshape(m, n)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); ns = rooms(); only = [int(a) for a in sys.argv[2:]] or [12, 13, 14, *range(20, 39)]
    for i in only:
        r = make(ns, i); G, fw = standing(r, 0.85 if i == 33 else 0.6); T = r.things; no = np.cumsum([t.kind == "box" for t in T]) - 1
        solid = (np.array([t.lo for t in T if t.kind == "box"]), np.array([t.hi for t in T if t.kind == "box"])); parts = []
        # right behind the pane stand the things of pipeline/items_windows.py; an optician has his own there
        gone = np.array(sorted(a for g in G for a in g)); G = [g for g in G if i == 30 or max(T[a].hi[1] for a in g) > 1.35]
        # what is left out for them neither hides lamps nor lies in the dark itself
        drop = np.setdiff1d(gone, [a for g in G for a in g]); np.save(out / f"drop_{i:02d}.npy", drop); there = types.SimpleNamespace(things=[t for a, t in enumerate(T) if a not in set(drop.tolist())], lamps=r.lamps)
        for q, g in enumerate(G):
            for a in g:
                V, N, F = drawn(T[a], solid, no[a:a + 1] if T[a].kind == "box" else [], r.D)
                if not len(F): continue
                # on round things only up and down, or the places would lie inside
                Q, Q2 = inner(V, N, F), inner(V, N, F, 0.012)
                if T[a].kind in ("cyl", "ball") or (T[a].kind == "mesh" and T[a].p[2]): Q[:, :2], Q2[:, :2] = V[:, :2], V[:, :2]
                if T[a].kind != "box" and T[a].kind != "cyl": Q, Q2 = V, V
                parts.append((V, N, F, np.full(len(V), q), np.full(len(V), a), Q, np.tile(T[a].m.c, (len(V), 1)), Q2))
                if T[a].kind != "box" or not T[a].m.pr: continue
                p = printed(T[a], solid, no[a:a + 1])
                if p: parts.append((*p[:3], np.full(len(p[0]), q), np.full(len(p[0]), a), p[0], p[3], p[0]))
        at = np.cumsum([0] + [len(p[0]) for p in parts]); V, N, group, of, Q, tint, Q2 = (np.concatenate([p[c] for p in parts]) for c in (0, 1, 3, 4, 5, 6, 7)); F = np.concatenate([p[2] + o for p, o in zip(parts, at)])
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); m = [T[a].m for a in of]; light = {}
        for grp in ("day", "ceil"):
            lamp = Light(there, grp); L = light[grp] = lamp.at_(Q, N); most = np.zeros(len(T)); np.maximum.at(most, of, L); dim = np.flatnonzero((L < most[of] * 0.3) & np.any(Q != Q2, axis=1))
            # something stands there: right at the edge it may be light all the same
            if len(dim): L[dim] = np.maximum(L[dim], lamp.at_(Q2[dim], N[dim]))
            print(i, grp, "mean", light[grp].mean().round(4), flush=True)
        hidden = girdled(T, of, V, N, F)
        for grp in light: light[grp] = passed_on(light[grp], hidden, F)
        if hidden.any(): print(i, "corners under a hoop", hidden.sum(), "on", len(set(of[hidden].tolist())), flush=True)
        np.savez(out / f"room_{i:02d}.npz", V=V, N=N, F=F, group=group, of=of, c=tint, rough=np.array([q.rough for q in m]), metal=np.array([q.metal for q in m]), glow=np.array([q.emit if q.grp == "ceil" else 0 for q in m]), day=light["day"], ceil=light["ceil"], box=np.array([r.W, r.H, r.D]), gone=gone, taken=np.array(sorted(a for g in G for a in g)))
        np.save(out / f"gone_{i:02d}.npy", gone); np.save(out / f"far_{i:02d}.npy", far(r, set(gone.tolist())).astype(np.float32))
        print(i, "things", len(T), "taken", sum(map(len, G)), "corners", len(V), "triangles", len(F), flush=True)
