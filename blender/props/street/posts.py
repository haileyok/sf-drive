"""Sign posts, stop signs and the clamps between them. Every seed gives another post: skin, lean, bend, dents, foot, stickers, spare clamps.
python posts.py <folder>   writes <name>.l<k>.npz"""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "cars"))
import sheet
from model import Model
from parts import iso, lathe, rbox, rot, soft, sweep, weld
from surf import smax

M = "street"


def up(v):
    """lathe axis X -> up"""
    return np.stack([v[:, 1], v[:, 2], v[:, 0]], 1)


class Post(Model):
    tex = sheet

    def __init__(self, seed, height, lod=0, **k):
        self.out, self.h, self.lod, self.k = [], height, lod, k
        self.rng = np.random.default_rng(seed)
        g = np.random.default_rng(seed + 1000)  # shape numbers, the same for all levels
        self.lean = np.radians(g.normal(0, k.get("lean", .7), 2))
        self.bow = g.normal(0, k.get("bow", .012), 2)
        self.kink = (g.uniform(.5, 1.1), g.normal(0, k.get("kink", 0), 2))
        self.skin = k.get("skin", int(g.integers(4)))

    def axis(self, z):
        """centre of the post at height z"""
        z = np.asarray(z, float)
        t = z / self.h
        p = np.stack([np.tan(self.lean[0]) * z + self.bow[0] * 4 * t * (1 - t), np.tan(self.lean[1]) * z + self.bow[1] * 4 * t * (1 - t)], -1)
        zk, d = self.kink
        return p + np.maximum(z - zk, 0)[..., None] * np.radians(d)

    def bend(self, v):
        """moves a part made for a straight post onto the bent one"""
        v = v.copy()
        z = np.clip(v[:, 2], 0, None)
        v[:, :2] += self.axis(z)
        return v

    def fin(self, v, f, deg=40):
        """normals, turned outward"""
        V, F, N = weld(*soft(v, f, deg))
        P = V[F]
        c = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        vol = (c * (P.mean(1) - V.mean(0))).sum()
        return (V, F, N) if vol > 0 else (V, F[:, ::-1], -N)

    def tube(self, r=.030):
        seg = (20, 10, 6)[self.lod]
        zs = np.unique(np.round(np.concatenate([[0, self.h], np.arange(.25, self.h, (.30, .7, 9)[self.lod]), [self.kink[0]] * bool(self.kink[1].any())]), 3))
        a = np.linspace(0, 2 * np.pi, seg + 1)
        V = np.array([[(r * np.cos(t), r * np.sin(t), z) for t in a] for z in zs]).reshape(-1, 3)
        N = np.array([[(np.cos(t), np.sin(t), 0) for t in a] for z in zs]).reshape(-1, 3)
        Q = sheet.uv(f"post{self.skin}", np.tile(np.linspace(0, 1, seg + 1), len(zs)), np.repeat(zs / sheet.LEN, seg + 1))
        i, j = np.meshgrid(np.arange(len(zs) - 1), np.arange(seg), indexing="ij")
        A = (i * (seg + 1) + j).ravel()
        F = np.concatenate([np.stack([A, A + 1, A + seg + 2], 1), np.stack([A, A + seg + 2, A + seg + 1], 1)])
        self.add("post", M, self.bend(V), F, N, Q)

    def cap(self, r=.030, kind="dome"):
        if self.lod == 2:
            return
        n = (16, 8)[self.lod]
        p = [(0, .016), (r * .6, .014), (r * .95, .008), (r + .003, 0), (r + .003, -.022), (r, -.023)] if kind == "dome" else [(0, -.004), (r - .003, -.004), (r - .003, .0), (r, 0)]
        if self.lod:
            p = [p[0], p[2], p[-1]]
        v, f = lathe(p, n)
        v, f, N = self.fin(up(v) + [0, 0, self.h], f)
        self.add("cap", M, self.bend(v), f, N, sheet.swatch("zinc" if kind == "dome" else "dark", len(v)), (.8, .8, .8))

    def foot(self, kind):
        """how it leaves the sidewalk: a collar of mortar, a sleeve with a bolt, or straight into the slab with a dark joint"""
        if self.lod == 2:
            return
        g = self.rng
        n = (28, 12)[self.lod]
        a = np.linspace(0, 2 * np.pi, n + 1)
        if kind in ("mortar", "sleeve"):
            R = .085 + .02 * np.sin(a * 2 + g.uniform(0, 6)) * g.uniform(.3, 1) + .008 * np.sin(a * 5 + g.uniform(0, 6)) + .004 * np.sin(a * 9 + g.uniform(0, 6))
            R[-1] = R[0]
            prof = ((.030, .016), (.045, .014), (.80, .007), (1.0, -.004))
            V = np.array([[((R[i] if s > .1 else 1) * s * np.cos(t), (R[i] if s > .1 else 1) * s * np.sin(t), z) for s, z in prof] for i, t in enumerate(a)]).reshape(-1, 3)
            m = len(prof)
            i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
            A = (i * m + j).ravel()
            F = np.concatenate([np.stack([A, A + 1, A + m + 1], 1), np.stack([A, A + m + 1, A + m], 1)])
            V_, F_, N_ = weld(*soft(V, F, 60))
            if (np.cross(V_[F_[:, 1]] - V_[F_[:, 0]], V_[F_[:, 2]] - V_[F_[:, 0]])[:, 2]).sum() < 0:
                F_, N_ = F_[:, ::-1], -N_
            q = sheet.uv("grout", V_[:, 0] / .24 + .5, V_[:, 1] / .24 + .5)
            r = np.hypot(V_[:, 0], V_[:, 1])
            self.add("foot", M, V_, F_, N_, q, (.55 + .45 * np.clip((r - .03) / .03, 0, 1))[:, None] * np.ones(3))
        if kind == "sleeve":
            v, f = lathe([(.030, .098), (.0375, .100), (.0385, .097), (.0385, -.01)], (20, 10)[self.lod])
            v, f, N = self.fin(up(v), f)
            c = np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) + .5
            self.add("foot", M, self.bend(v), f, N, sheet.uv("post3", c, v[:, 2] / sheet.LEN * 1.0), (.85, .85, .85))
            if self.lod == 0:
                self.bolt((0, -.0385, .055), (0, -1, 0), .009)
        if kind == "joint" and self.lod == 0:
            v, f = lathe([(.030, .001), (.041, .0012)], 20)
            v, f, N = self.fin(up(v), f)
            N[:] = [0, 0, 1]
            if (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 2]).sum() < 0:
                f = f[:, ::-1]
            self.add("foot", M, v, f, N, sheet.swatch("dark", len(v)))

    def bolt(self, c, d, r=.0085, washer=True, sw="bolt"):
        """hexagon head with a washer, standing on a surface at c with outward direction d"""
        d = np.asarray(d, float) / np.linalg.norm(d)
        prof = [(0, .0072), (r * .80, .0072), (r, .0058), (r, .0014)]
        parts_ = [(lathe(prof, 6), sw)]
        if washer:
            parts_.append((lathe([(0, .0016), (r * 1.55, .0016), (r * 1.7, .0006), (r * 1.7, -.001)], 14), "nylon" if washer == "nylon" else sw))
        h_ = np.array([0, 0, 1.]) if abs(d[2]) < .9 else np.array([1., 0, 0])
        e2 = np.cross(h_, d); e2 /= np.linalg.norm(e2)
        B = np.stack([d, e2, np.cross(d, e2)])
        for (v, f), s in parts_:
            v, f, N = self.fin(v @ B + np.asarray(c, float), f, 30)
            self.add("bolt", M, v, f, N, sheet.swatch(s, len(v)))

    def clamp(self, z, sign_y=-.030 - .0135, width=.030, sw="zinc", r=.030):
        """band round the post with the channel the sign bolts to; front of the post = -Y"""
        if self.lod == 2:
            return
        if self.lod == 0:
            v, f = lathe([(r, width / 2), (r + .0016, width / 2 - .0005), (r + .0016, -width / 2 + .0005), (r, -width / 2)], 24)
            v, f, N = self.fin(up(v) + [0, 0, z], f, 30)
            self.add("clamp", M, self.bend(v), f, N, sheet.swatch(sw, len(v)), (.9, .9, .9))
            # ears and their bolt at the back
            for s in (-1, 1):
                b = iso(lambda P: rbox(P, (s * .0045, r + .009, z), (.0012, .010, width / 2 - .001), .0008), (s * .0045 - .003, r - .002, z - width / 2), (s * .0045 + .003, r + .021, z + width / 2), .0024, .0004) if False else self.block((s * .0045, r + .009, z), (.0012, .010, width / 2 - .001))
                self.add("clamp", M, self.bend(b[0]), b[1], b[2], sheet.swatch(sw, len(b[0])), (.9, .9, .9))
            n0 = len(self.out)
            self.bolt((.0057, r + .012, z), (1, 0, 0), .0065, False)
            self.shift(n0)
        depth = -r - sign_y
        if depth > .002:
            b = self.block((0, -r - depth / 2 + .001, z), (.022, depth / 2, width / 2 - .002))
            self.add("clamp", M, self.bend(b[0]), b[1], b[2], sheet.swatch(sw, len(b[0])), (.75, .75, .75))

    def shift(self, n0):
        for i in range(n0, len(self.out)):
            t = self.out[i]
            self.out[i] = (t[0], t[1], self.bend(t[2]), *t[3:])

    def block(self, c, s):
        """box with a fine bevel"""
        c, s = np.array(c, float), np.array(s, float)
        b = min(.0008, s.min() * .4)
        v, f = [], []
        for ax in range(3):
            for sg in (-1, 1):
                i, j = (ax + 1) % 3, (ax + 2) % 3
                q = []
                for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[ax], p[i], p[j] = sg * s[ax], a_ * (s[i] - b), b_ * (s[j] - b)
                    q.append(p + c)
                k = len(v)
                v += q
                f += [[k, k + 1, k + 2], [k, k + 2, k + 3]] if sg > 0 else [[k, k + 2, k + 1], [k, k + 3, k + 2]]
        v = np.array(v)
        # the bevels: join the edges of neighbouring faces
        from scipy.spatial import ConvexHull
        h = ConvexHull(v)
        F = h.simplices.copy()
        P = v[F]
        o = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * h.equations[:, :3]).sum(1) < 0
        F[o] = F[o][:, ::-1]
        return weld(*soft(v, F, 25))

    def sticker(self, z, ang, size, i, tilt=0, r=.0303):
        """wrapped round the post; i = design"""
        n = 8 if self.lod == 0 else 3
        w, h = size
        a = np.linspace(-.5, .5, n + 1)
        V, N, Q = [], [], []
        x0, y0 = (i % 4) / 4, 1 - (i // 4 + 1) / 4
        for s in (0, 1):
            for t in a:
                th = ang + (t * w - (s - .5) * h * np.tan(tilt)) / r
                V.append((r * np.cos(th), r * np.sin(th), z + (s - .5) * h + t * w * np.tan(tilt)))
                N.append((np.cos(th), np.sin(th), 0))
                Q.append((x0 + (t + .5) / 4 * .98 + .0025, y0 + s / 4 * .98 + .0025))
        V, N, Q = map(np.array, (V, N, Q))
        j = np.arange(n)
        F = np.concatenate([np.stack([j, j + 1, j + n + 2], 1), np.stack([j, j + n + 2, j + n + 1], 1)])
        self.add("sticker", M, self.bend(V), F, N, sheet.uv("stickers", Q[:, 0], Q[:, 1]))

    def stickers(self, n):
        for _ in range(n):
            w = self.rng.uniform(.045, .085)
            i = int(self.rng.integers(16))
            self.sticker(self.rng.normal(1.45, .28), self.rng.uniform(0, 2 * np.pi), (w, w * self.rng.uniform(.7, 1.0)), i, self.rng.normal(0, .10))


def post(seed, height, lod, stickers=2, foot="mortar", cap="dome", spare=0, **k):
    p = Post(seed, height, lod, **k)
    p.tube()
    p.cap(kind=cap)
    p.foot(foot)
    if lod < 2:
        p.stickers(stickers if lod == 0 else min(stickers, 1))
    for _ in range(spare):  # clamps left from signs that are gone
        p.clamp(p.rng.uniform(1.7, height - .1), sign_y=-.030, sw="stainless", width=.019)
    return p


def octagon(a, r=.028, n=5):
    from outline import rnd
    b = a * np.tan(np.pi / 8)
    return rnd([(x, y, r) for x, y in ((a, -b), (a, b), (b, a), (-b, a), (-a, b), (-a, -b), (-b, -a), (b, -a))], n)


def plate(name, lod, seed=0):
    """stop sign (762 mm) or all-way plaque, origin = centre, front = -Y, with bolts, and the clamp behind it"""
    p = Post(seed, 3.3, lod, lean=0, bow=0)
    p.lean[:] = 0
    p.bow[:] = 0
    t = .0016
    if name == "stop":
        o, wd, hh = octagon(.381, n=(6, 3, 2)[lod]), .762, .762
        bz = (.305, -.305)
        warp = lambda x, z: .0022 * np.sin(x * 5 + 1.1) * np.cos(z * 4) + .003 * (z / .38) ** 2 * (x / .38)
    else:
        from outline import rnd
        o, wd, hh = rnd([(.23, -.075, .02), (.23, .075, .02), (-.23, .075, .02), (-.23, -.075, .02)], (6, 3, 2)[lod]), .46, .15
        bz = (.0535, -.0535)
        warp = lambda x, z: .0008 * np.sin(x * 9)
    # a grid inside the outline so that the plate can be slightly out of true
    from shapely.geometry import Polygon
    import mapbox_earcut as earcut
    pts = [o]
    if lod == 0 and name == "stop":
        g = np.stack(np.meshgrid(np.linspace(-.3, .3, 7), np.linspace(-.3, .3, 7)), -1).reshape(-1, 2)
        pts.append(np.array([q for q in g if Polygon(o).buffer(-.04).contains(__import__("shapely").geometry.Point(q))]))
    q = np.concatenate(pts)
    from scipy.spatial import Delaunay
    F = Delaunay(q).simplices
    e = q[F]
    area = (e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 1, 1] - e[:, 0, 1]) * (e[:, 2, 0] - e[:, 0, 0])
    F = np.where((area < 0)[:, None], F[:, ::-1], F)[np.abs(area) > 1e-9]
    y = warp(q[:, 0], q[:, 1])
    y = y - np.interp(0, [0], [warp(0, bz[0])]) * 0
    dy = np.stack([(warp(q[:, 0] + .001, q[:, 1]) - y) / .001, (warp(q[:, 0], q[:, 1] + .001) - y) / .001], 1)
    fr = np.stack([q[:, 0], y - t / 2, q[:, 1]], 1)
    n_ = np.stack([dy[:, 0], -np.ones(len(q)), dy[:, 1]], 1)
    n_ /= np.linalg.norm(n_, axis=1, keepdims=True)
    # reader's right is +X when looking along +Y with z up
    p.add("face", M, fr, F, n_, sheet.uv("stop" if name == "stop" else "allway", q[:, 0] / wd + .5, q[:, 1] / hh + .5))
    p.add("back", M, fr + [0, t, 0], F[:, ::-1], -n_, sheet.uv("back", q[:, 0] / .77 + .5, q[:, 1] / .77 + .5))
    if lod < 2:
        m = len(o)
        i = np.arange(m)
        j = (i + 1) % m
        a, b = fr[:m], fr[:m] + [0, t, 0]
        d = np.roll(o, -1, 0) - o
        en = np.stack([d[:, 1], 0 * d[:, 0], -d[:, 0]], 1)
        en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
        V = np.concatenate([a, a[j], b[j], b])
        N = np.concatenate([en] * 4)
        E = np.concatenate([np.stack([i, i + m, i + 2 * m], 1), np.stack([i, i + 2 * m, i + 3 * m], 1)])
        P = V[E]
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * N[E[:, 0]]).sum() < 0:
            E = E[:, ::-1]
        p.add("edge", M, V, E, N, sheet.swatch("alu", len(V)))
    if lod == 0:
        for z in bz:
            p.bolt((0, float(warp(0, z)) - t / 2, z), (0, -1, 0), .0085, "nylon")
    # the clamps hang on the post, whose axis is 45 mm behind the plate
    k = Post(seed, 3.3, lod, lean=0, bow=0)
    k.lean[:] = 0; k.bow[:] = 0; k.kink = (9, np.zeros(2))
    for z in (bz if name == "stop" else (0,)):
        k.clamp(z, sign_y=-.045 + t / 2)
    k.out = [(a_, b_, v + [0, .045, 0], *r) for a_, b_, v, *r in k.out]
    p.out += k.out
    return p


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"stop": lambda l: plate("stop", l), "allway": lambda l: plate("allway", l),
            "post_v0": lambda l: post(5, 3.05, l, 2, "joint"), "post_v1": lambda l: post(3, 3.30, l, 3, "mortar", spare=1, skin=1), "post_v2": lambda l: post(8, 2.40, l, 1, "sleeve")}
    for nm, fn in jobs.items():
        r = []
        for l in (0, 1, 2):
            m = fn(l)
            info = m.save(out / f"{nm}.l{l}.npz")
            r.append(sum(n for n, _ in info.values()))
        print(nm, r)
