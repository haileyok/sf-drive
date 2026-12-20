"""Parts of classical buildings one can walk up to: rusticated walls, fluted columns, windows with frames, balustrades, carved and gilt ornament.

Works like lkit.LM. A front is drawn as if it looked to -Y (u = x to the right, d = out of the wall) and put in its place with `with B.put(x, y, angle, flip)`.
Carving comes from reliefs.py (`carve`): its faces keep the normal of the wall, the normal map holds the whole shape, the mesh gives outline and parallax.
"""
from contextlib import contextmanager
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa
import lkit

Lib.T |= dict(ashlar=3.2, rain=3.2, relief=1.0, gilt=1.0, stucco=2.4, stucco_rain=2.4, tiles=1.0)
_REL = SCRATCH / "work/landmarks/reliefs.npz"
_rel = {}


def rel(name):
    if not _rel:
        z = np.load(_REL)
        for k in z.files:
            _rel[k] = z[k]
    return tuple(_rel[f"{name}_{k}"] for k in "vfus")


def rooms_mat():
    return sheet_mat("lm_rooms_windows", 1.0, emissive=True, base="rooms")


class Rooms:
    """cells of the sheet `rooms`: 12 x 6, rows 0 to 2 lit"""

    def __init__(self, seed, lit=.4):
        self.r, self.lit = random.Random(seed), lit

    def __call__(self, lit=None, col=None, w=1.0, top=0.0, bottom=1.0):
        c = self.r.randrange(12) if col is None else col
        row = self.r.randrange(3) + (0 if self.r.random() < (self.lit if lit is None else lit) else 3)
        k = 170 / 2048
        kh = 341 / 2048
        a, b = c * k + .0012, (c + 1) * k - .0012
        m = (a + b) / 2
        a, b = m + (a - m) * w, m + (b - m) * w
        t, u = 1 - (row + top) * kh - .0012, 1 - (row + bottom) * kh + .0012
        return [(a, u), (b, u), (b, t), (a, t)]


class CM(LM):
    def __init__(self, name):
        super().__init__(name)
        self.nn = []  # per face: a fixed normal, or None
        self.fine = True  # False: the middle form, for 110 m and more: no carving, no flutes, no joints

    # the middle form takes rounder things with fewer sides
    def lathe(self, prof, mat, seg=16, *a, **k):
        if not self.fine:
            seg = max(4, round(seg * .6))
            if len(prof) > 5:
                prof = [prof[0]] + [p for i, p in enumerate(prof[1:-1]) if i % 2 or p[0] >= max(q[0] for q in prof)] + [prof[-1]]
        return super().lathe(prof, mat, seg, *a, **k)

    def tube(self, path, radius, mat, seg=8, *a, **k):
        if not self.fine:
            seg = max(3, seg // 2)
            if len(path) > 4 and not isinstance(radius, (list, tuple, np.ndarray)):
                path = list(path[:-1:2]) + [path[-1]]
        return super().tube(path, radius, mat, seg, *a, **k)

    def raw(self, verts, faces, uvs, mat, islands=None, normal=None):
        n = len(self.f)
        r = super().raw(verts, faces, uvs, mat, islands)
        if normal is not None:
            normal = tuple((self.at.to_3x3().inverted().transposed() @ Vector(normal)).normalized())
        self.nn += [normal] * (len(self.f) - n)
        return r

    @contextmanager
    def put(self, x=0.0, y=0.0, angle=0.0, z=0.0, flip=False):
        """angle in degrees, counter-clockwise from above; flip mirrors x first"""
        was = self.at
        self.at = was @ Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(angle), 4, "Z") @ (Matrix.Diagonal((-1, 1, 1, 1)) if flip else Matrix.Identity(4))
        yield
        self.at = was

    @contextmanager
    def paint(self, tint, vary=None):
        a, b = self.tint, self.vary
        self.tint = tint
        if vary is not None:
            self.vary = vary
        yield
        self.tint, self.vary = a, b

    # ---------------- carving
    def carve(self, w, cell, u, z, width=None, d=0.0, depth=1.0, height=None, flip=False, mat=None):
        """a carved cell on the wall w, middle of its foot at (u, z)"""
        if not self.fine:
            if cell not in ("rail", "crest", "bull", "tympanum", "giant"):
                return self.lozenge(w, cell, u, z, width, d, height) if rel(cell)[3][2] else self.plate(w, cell, u, z, width, d, height, flip, mat)
            cell += "_lo" if f"{cell}_lo_v" in _rel else ""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        kz = height / s[1] if height else k
        g = -1 if flip else 1
        V = [w.P(u + g * (p[0] - s[0] / 2) * k, z + p[1] * kz, d + .002 + p[2] * k * depth) for p in v.tolist()]
        t = t.tolist()
        F = [(q if not flip else q[::-1]) for q in f.tolist()]
        self.raw(V, F, [[t[i] for i in q] for q in F], mat or (M.gilt if s[2] else M.relief), normal=(w.n.x, w.n.y, 0) if hasattr(w, "n") else None)

    def lozenge(self, w, cell, u, z, width=None, d=0.0, height=None):
        """a gilt flower far away: four corners round its middle"""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        a, b = s[0] * k * .40, (height or s[1] * k) * (.44 if s[1] > 1.6 * s[0] else .40)
        zc = z + (height or s[1] * k) / 2
        c = t.mean(0)
        q = [(c[0], c[1] - .004), (c[0] + .004, c[1]), (c[0], c[1] + .004), (c[0] - .004, c[1])]
        self.raw([w.P(u, zc - b, d + .02), w.P(u + a, zc, d + .02), w.P(u, zc + b, d + .02), w.P(u - a, zc, d + .02)], [[0, 1, 2, 3]], [q], M.gilt)

    def plate(self, w, cell, u, z, width=None, d=0.0, height=None, flip=False, mat=None):
        """the same as a flat plate, for what is high up"""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        kz = height / s[1] if height else k
        i, j = int(np.argmin(v[:, 0])), int(np.argmax(v[:, 0]))
        a, b = int(np.argmin(v[:, 1])), int(np.argmax(v[:, 1]))
        ux = (t[j, 0] - t[i, 0]) / (v[j, 0] - v[i, 0])
        uy = (t[b, 1] - t[a, 1]) / (v[b, 1] - v[a, 1])
        U0, V0 = t[i, 0] - v[i, 0] * ux, t[a, 1] - v[a, 1] * uy
        q = [(U0, V0), (U0 + s[0] * ux, V0), (U0 + s[0] * ux, V0 + s[1] * uy), (U0, V0 + s[1] * uy)]
        if flip:
            q = [q[1], q[0], q[3], q[2]]
        w.rect(u - s[0] * k / 2, u + s[0] * k / 2, z, z + s[1] * kz, mat or (M.gilt if s[2] else M.relief), d, q)

    # ---------------- columns, in local coordinates
    def shaft(self, x, y, z0, z1, r0, r1, mat, fl=20, a0=0.0, a1=360.0, rings=3, fine=False, deep=.17):
        """fluted, with entasis; angles counter-clockwise from +x (270 = to the front)"""
        if not self.fine:
            return self.lathe([(r0, z0), (r0 * .985 + r1 * .015, z0 + (z1 - z0) * .3), (r1, z1)], mat, max(5, round(16 * (a1 - a0) / 360)), (x, y, 0), a0, a1)
        n = max(1, round(fl * (a1 - a0) / 360))
        st = [(0, 0), (.3, 1), (.7, 1)] if fine else [(0, 0), (.5, 1)]
        ang = [(a0 + (i + s) * (a1 - a0) / n, k) for i in range(n) for s, k in st] + [(a1, 0)]
        w = math.pi * 2 * r0 / fl * deep
        T = [0, .02, *[.02 + .96 * (i + 1) / rings for i in range(rings)], 1] if fine else [i / rings for i in range(rings + 1)]
        V, F, U = [], [], []
        for j, t in enumerate(T):
            r = r0 - (r0 - r1) * t ** 1.7
            g = w * r / r0 * (0 if fine and j in (0, len(T) - 1) else 1)
            for a, k in ang:
                q = math.radians(a)
                V.append((x + (r - g * k) * math.cos(q), y + (r - g * k) * math.sin(q), z0 + (z1 - z0) * t))
        m = len(ang)
        for j in range(len(T) - 1):
            for i in range(m - 1):
                F.append([j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i])
                za, zb = z0 + (z1 - z0) * T[j], z0 + (z1 - z0) * T[j + 1]
                ua, ub = math.radians(ang[i][0]) * r0, math.radians(ang[i + 1][0]) * r0
                U.append([(ua, za), (ub, za), (ub, zb), (ua, zb)])
        self.raw(V, F, U, mat)

    def doric(self, x, y, z0, h, r, mat, half=False, fl=20, seg=20, fine=False, k=.84, arc=None, base=True, plinth=True):
        """column on an attic base with an echinus and abacus; half: only its front half is there"""
        a0, a1 = (180.0, 360.0) if half else (0.0, 360.0)
        a0, a1 = arc or (a0, a1)
        if not self.fine:
            rt = r * k
            self.box((x, y + (r * .35 if half else 0), z0 + r * .13), (r * 2.76, r * (2.76 if not half else 2.06), r * .26), mat, faces="xXyZ") if base and plinth else None
            p = ([(r * 1.36, r * .3), (r * 1.18, r * .7), (r, r * .86)] if base else [(r, 0)]) + [(r * .985, h * .4), (rt, h - r * .6), (rt * 1.42, h - r * .24)]
            super().lathe(p, mat, max(5, round(12 * (a1 - a0) / 360)), (x, y, z0), a0, a1)
            o = rt * 1.55
            self.box((x, y if not half else y + (r * .35 - o) / 2, z0 + h - r * .12), (o * 2, o * 2 if not half else o + r * .35, r * .24), mat, faces="xXyYz" if not half else "xXyz")
            return
        s = max(6, round(seg * (a1 - a0) / 360))
        L = lambda p, q=s: self.lathe(p, mat, q, (x, y, z0), a0, a1)
        b = r * .72 if base else 0
        if base:
            if plinth:
                self.box((x, y + (r * .35 if half else 0), z0 + r * .13), (r * 2.76, r * (2.76 if not half else 2.06), r * .26), mat, faces="xXyYZ" if not half else "xXyZ")
            L([(r * 1.30, r * .26), (r * 1.38, r * .34), (r * 1.36, r * .44), (r * 1.26, r * .50), (r * 1.17, r * .53), (r * 1.14, r * .60), (r * 1.21, r * .64), (r * 1.20, r * .70), (r * 1.08, r * .74), (r * 1.0, r * .86)] if fine else
              [(r * 1.33, r * .26), (r * 1.36, r * .44), (r * 1.15, r * .54), (r * 1.21, r * .67), (r * 1.0, r * .86)])
            b = r * .86
        t = h - r * .92
        rt = r * k
        self.shaft(x, y, z0 + b, z0 + t, r, rt, mat, fl, a0, a1, 2, fine)
        L([(rt, t), (rt * 1.09, t + r * .04), (rt * 1.09, t + r * .09), (rt, t + r * .12), (rt, t + r * .34), (rt * 1.10, t + r * .37), (rt * 1.10, t + r * .42), (rt * 1.20, t + r * .48), (rt * 1.40, t + r * .62), (rt * 1.44, t + r * .68)] if fine else [(rt * 1.08, t), (rt * 1.02, t + r * .12), (rt, t + r * .34), (rt * 1.12, t + r * .40), (rt * 1.42, t + r * .68)])
        o = rt * 1.5
        yb = y + (r * .35 if half else 0)
        dy = o * 2 if not half else o + r * .35
        ym = y if not half else y + (r * .35 - o) / 2
        self.box((x, ym, z0 + t + r * .75), (o * 2, dy, r * .15), mat, faces="xXyYz" if not half else "xXyz")
        self.box((x, ym - (.0 if not half else r * .03), z0 + t + r * .87), (o * 2 + r * .12, dy + r * .06, r * .10), mat, faces="xXyYz" if not half else "xXyz")

    def baluster(self, x, y, z0, h, r, mat, seg=6):
        if not self.fine:
            return super().lathe([(.60 * r, 0), (.9 * r, h * .3), (.5 * r, h)], mat, 3, (x, y, z0))
        p = [(.62, 0), (.62, .07), (.50, .10), (.92, .27), (1.0, .36), (.48, .66), (.40, .80), (.62, .86), (.62, 1.0)] if seg > 5 else [(.60, 0), (1.0, .33), (.42, .74), (.62, 1.0)]
        self.lathe([(a * r, b * h) for a, b in p], mat, seg, (x, y, z0), phase=45)

    def balustrade(self, w, u0, u1, z0, h, mat, n=None, r=.10, d=0.0, posts=(.28, .28), seg=6, t=.34, rail=.17):
        """plinth, balusters and a rail along the wall line; t = thickness, the middle at d"""
        w.slab(u0, u1, z0, z0 + rail, d - t / 2, d + t / 2, mat, "FLRT")
        w.rect(u0, u1, z0 + h - rail, z0 + h, mat, d + t / 2 + .04)
        w.slab(u0, u1, z0 + h - rail, z0 + h, d - t / 2 - .04, d + t / 2 + .04, mat, "LRTB")
        a, b = u0 + posts[0], u1 - posts[1]
        for p, q in ((u0, a), (b, u1)):
            if q - p > .01:
                w.slab(p, q, z0 + rail, z0 + h - rail, d - t / 2 + .02, d + t / 2 - .02, mat, "FLR")
        n = n or max(1, int((b - a) / (r * 2.6)))
        for i in range(n):
            q = w.P(a + (b - a) * (i + .5) / n, 0, d)
            self.baluster(q[0], q[1], z0 + rail, h - 2 * rail, r, mat, seg)

    # ---------------- walls
    def rustic(self, w, u0, u1, z0, z1, mat, holes=(), n=9, gap=.05, deep=.05, d=0.0, top=False, vert=0.0):
        """blocks in n courses with sunk joints; holes = (ua, ub, za, zb); top: rain marks on the uppermost course
        vert: length of a block, joints between them"""
        H = (z1 - z0) / n
        for i in range(n):
            a, b = z0 + H * i, z0 + H * (i + 1)
            cut = sorted((q[0], q[1]) for q in holes if q[2] < b - .02 and q[3] > a + .02)
            runs, x = [], u0
            for p, q in cut:
                if p > x + 1e-3:
                    runs.append((x, p))
                x = max(x, q)
            if u1 > x + 1e-3:
                runs.append((x, u1))
            for p, q in runs:
                c = gap * .5
                bl = [(p, q)]
                if vert and self.fine and q - p > vert * 1.2:
                    k = max(1, round((q - p) / vert))
                    s = (q - p) / k
                    o = s / 2 if i % 2 else 0
                    e = [p] + [p + o + s * j for j in range(0 if o else 1, k)] + [q]
                    e = [v for j, v in enumerate(e) if j == 0 or v - e[j - 1] > .05]
                    bl = list(zip(e, e[1:]))
                tone = self.tint
                for j, (s, t) in enumerate(bl):
                    kk = 1 + self.rng.uniform(-.09, .06)
                    self.tint = tuple(v * kk for v in tone)
                    l, r = (0 if j == 0 else c), (0 if j == len(bl) - 1 else c)
                    e = b - c if self.fine else b
                    if top and i == n - 1:
                        rain_band(self, w, s + l, t - r, e, H - 2 * c, d)
                    else:
                        w.rect(s + l, t - r, a + c, e, mat, d)
                    P = w.P
                    lo, hi = a + c, b - c
                    uv = [(s, 0), (t, 0), (t, .06), (s, .06)]
                    self.raw([P(s, a, d - deep), P(t, a, d - deep), P(t - r, lo, d), P(s + l, lo, d)], [[0, 1, 2, 3]], [uv], mat)
                    if not self.fine:
                        continue
                    self.raw([P(s + l, hi, d), P(t - r, hi, d), P(t, b, d - deep), P(s, b, d - deep)], [[0, 1, 2, 3]], [uv], mat)
                    if r:
                        self.raw([P(t - r, lo, d), P(t, a, d - deep), P(t, b, d - deep), P(t - r, hi, d)], [[0, 1, 2, 3]], [[(0, a), (.06, a), (.06, b), (0, b)]], mat)
                    if l:
                        self.raw([P(s, a, d - deep), P(s + l, lo, d), P(s + l, hi, d), P(s, b, d - deep)], [[0, 1, 2, 3]], [[(0, a), (.06, a), (.06, b), (0, b)]], mat)
                self.tint = tone

    def plinth(self, w, u0, u1, z0, zs, d, mat, L=2.0, back=0.0):
        """plain base of big blocks in rows zs (from z0 up), each block its own tone; more rows near the ground take the dirt of the street"""
        z = z0
        for r, zt in enumerate(zs if self.fine else zs[-1:]):
            k = max(1, round((u1 - u0) / L)) if self.fine else 1
            s = (u1 - u0) / k
            t = self.tint
            for i in range(k):
                self.tint = tuple(v * (1 + self.rng.uniform(-.07, .05)) for v in t)
                w.rect(u0 + s * i, u0 + s * (i + 1), z, zt, mat, d)
            self.tint = t
            z = zt

    def voussoirs(self, w, c, half, z0, z1, mat, n=7, d=0.0, out=.05, key=.09, splay=.34, gap=.045):
        """flat arch over an opening of 2 x half: wedge blocks standing out of the wall, the keystone further"""
        W = lambda i, t: c + (i / n - .5) * 2 * (half + .06 + splay * t * half * 1.15)
        for i in range(n):
            k = i == n // 2
            e = d + (key if k else out)
            hi = z1 + (.0 if not k else .06)
            lo = z0 - (0 if not k else .10)
            a, b = W(i, 0) + gap / 2, W(i + 1, 0) - gap / 2
            p, q = W(i, 1) + gap / 2, W(i + 1, 1) - gap / 2
            P = w.P
            self.raw([P(a, lo, e), P(b, lo, e), P(q, hi, e), P(p, hi, e)], [[0, 1, 2, 3]], [[(a, lo), (b, lo), (q, hi), (p, hi)]], mat)
            if not self.fine and not k:
                continue
            bk = d - .03
            for (x0, y0), (x1, y1) in (((b, lo), (q, hi)), ((p, hi), (a, lo)), ((a, lo), (b, lo)), ((q, hi), (p, hi))):
                self.raw([P(x0, y0, e), P(x0, y0, bk), P(x1, y1, bk), P(x1, y1, e)], [[0, 1, 2, 3]], [[(0, y0 + x0), (.1, y0 + x0), (.1, y1 + x1), (0, y1 + x1)]], mat)

    def surround(self, w, u0, u1, z0, z1, mat, b=.22, out=.07, sill=.14, d=0.0, ears=0.0, head=0.0, foot=True, two=True):
        """moulded frame round an opening: two steps; a sill on it; head = height of a small cornice above"""
        if not self.fine:
            two = False
            for a in ((u0 - b, u0, z0, z1 + b), (u1, u1 + b, z0, z1 + b), (u0, u1, z1, z1 + b)):
                w.rect(*a, mat, d + out)
            w.reveal(u0, u1, z0, z1, d + out, d, mat, "LRT")
            if sill:
                w.slab(u0 - b - .06, u1 + b + .06, z0 - sill, z0, d, d + out + .13, mat, "FTB")
            if head:
                w.slab(u0 - b - .15, u1 + b + .15, z1 + b, z1 + b + head, d, d + .2, mat, "FTBLR")
            return
        for q, e0, e1 in ((b, 0, out * .62), (b * .45, out * .62, out)) if two else ((b, 0, out),):
            o = b if q == b else b
            a = o - q if q != b else 0
            w.slab(u0 - o + a * 0, u0 - (0 if q == b else o - q), z0, z1 + (o if q == b else q), d + e0, d + e1, mat, "FLR") if q == b else w.slab(u0 - o, u0 - o + q, z0, z1 + o, d + e0, d + e1, mat, "FLRT")
            if q == b:
                w.slab(u1, u1 + o, z0, z1 + o, d + e0, d + e1, mat, "FLR")
                w.slab(u0, u1, z1, z1 + o, d + e0, d + e1, mat, "FTB")
            else:
                w.slab(u1 + o - q, u1 + o, z0, z1 + o, d + e0, d + e1, mat, "FLRT")
                w.slab(u0 - o + q, u1 + o - q, z1 + o - q, z1 + o, d + e0, d + e1, mat, "FTB")
        if sill:
            w.slab(u0 - b - .06, u1 + b + .06, z0 - sill, z0, d, d + out + .13, mat)
            w.slab(u0 - b, u1 + b, z0 - sill * 1.7, z0 - sill, d, d + out + .03, mat, "FLRB")
        if head:
            z = z1 + b
            self.ledge(w, u0 - b - .05, u1 + b + .05, z, [(0, 0), (.03, 0), (.03, head * .45), (.07, head * .5), (.09, head * .62), (.20, head * .66), (.20, head * .86), (.25, head * .92), (.25, head), (0, head * 1.12)], mat, d)

    def ledge(self, w, u0, u1, z, prof, mat, d=0.0):
        """a moulding with returned ends"""
        a, b = w.P(u0, 0, d), w.P(u1, 0, d)
        bk = [w.P(u1, 0, d - .02), w.P(u0, 0, d - .02)]
        path = [bk[1][:2], a[:2], b[:2], bk[0][:2]]
        self.band(path, [(q, z + h) for q, h in prof], mat, closed=False)

    def window(self, w, u0, u1, z0, z1, d, uv, frame, tint, bars=(), rails=(), fw=.07, deep=.07, glass=None, bar=.045):
        """frame, muntins at u fractions, rails at z fractions, and the pane behind them, d = plane of the pane"""
        w.rect(u0, u1, z0, z1, glass or rooms_mat(), d, uv)
        t, vr = self.tint, self.vary
        self.tint, self.vary = tint, 0
        e = d + deep
        if not self.fine:  # fronts of the bars only
            e = d + .03
            for a in ((u0, u0 + fw, z0, z1), (u1 - fw, u1, z0, z1), (u0 + fw, u1 - fw, z1 - fw, z1), (u0 + fw, u1 - fw, z0, z0 + fw * 1.3)):
                w.rect(*a, frame, e)
            for f in rails:
                z = z0 + (z1 - z0) * f
                w.rect(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, frame, e)
            for q in bars:
                f, a, b = q if isinstance(q, tuple) else (q, 0, 1)
                u = u0 + (u1 - u0) * f
                w.rect(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b, frame, e)
            self.tint, self.vary = t, vr
            return
        w.slab(u0, u0 + fw, z0, z1, d, e, frame, "FR")
        w.slab(u1 - fw, u1, z0, z1, d, e, frame, "FL")
        w.slab(u0 + fw, u1 - fw, z1 - fw, z1, d, e, frame, "FB")
        w.slab(u0 + fw, u1 - fw, z0, z0 + fw * 1.3, d, e, frame, "FT")
        for f in rails:
            z = z0 + (z1 - z0) * f
            w.slab(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, d, e - .015, frame, "FTB")
        for q in bars:
            f, a, b = q if isinstance(q, tuple) else (q, 0, 1)
            u = u0 + (u1 - u0) * f
            w.slab(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a + (fw if a == 0 else 0), z0 + (z1 - z0) * b - (fw if b == 1 else 0), d, e - .02, frame, "FLR")
        self.tint, self.vary = t, vr

    def opening(self, w, U, Z, holes, mat, d=0.0, depth=.45, sides=None):
        """flat wall U = (u0, u1), Z = (z0, z1) with rectangular holes (ua, ub, za, zb): the wall between them, and their reveals"""
        us = sorted({U[0], U[1], *[h[0] for h in holes], *[h[1] for h in holes]})
        for a, b in zip(us, us[1:]):
            if b - a < 1e-4:
                continue
            z = Z[0]
            for h in sorted((h for h in holes if h[0] < b - 1e-5 and h[1] > a + 1e-5), key=lambda h: h[2]):
                w.rect(a, b, z, h[2], mat, d)
                z = h[3]
            w.rect(a, b, z, Z[1], mat, d)
        for h in holes:
            w.reveal(h[0], h[1], h[2], h[3], d, d - depth, sides or mat)

    def steps(self, w, u0, u1, z0, z1, d0, run, n, mat, nose=.03, side=True):
        """n steps from z1 (at d0) down to z0, each `run` deep"""
        h = (z1 - z0) / n
        for i in range(n):
            z = z1 - h * i
            a = d0 + run * i
            w.rect(u0, u1, z - h, z - .045, mat, a + run - nose)
            w.slab(u0, u1, z - .045, z, a + run - nose, a + run, mat, "FB")
            P = w.P
            self.raw([P(u0, z, a + run), P(u1, z, a + run), P(u1, z, a - .02), P(u0, z, a - .02)], [[0, 1, 2, 3]], [[(u0, a + run), (u1, a + run), (u1, a), (u0, a)]], mat)
            if side:
                for u, k in ((u0, 0), (u1, 1)):
                    q = [P(u, z0 - .5, a), P(u, z0 - .5, a + run), P(u, z, a + run), P(u, z, a)]
                    self.raw(q if k == 0 else q[::-1], [[0, 1, 2, 3]], [[(a, 0), (a + run, 0), (a + run, z), (a, z)] if k == 0 else [(a, z), (a + run, z), (a + run, 0), (a, 0)]], mat)

    # ---------------- end
    def finish(self, sharp=32.0, merge=2e-4, collection=None):
        """as in lkit, and faces with a normal of their own keep it"""
        nn = self.nn + [None] * (len(self.f) - len(self.nn))
        ob = super().finish(sharp, merge, collection)
        if any(n is not None for n in nn):
            me = ob.data
            at = np.empty(len(me.polygons), np.int32)
            me.attributes["fid"].data.foreach_get("value", at)
            nn = [nn[i] for i in at]
            tot = np.array([p.loop_total for p in me.polygons])
            c = np.empty(len(me.loops) * 3, np.float32)
            me.corner_normals.foreach_get("vector", c)
            c = c.reshape(-1, 3)
            has = np.repeat(np.array([n is not None for n in nn]), tot)
            fix = np.repeat(np.array([n or (0, 0, 0) for n in nn], np.float32), tot, 0)
            c[has] = fix[has]
            me.normals_split_custom_set(c.tolist())
        return ob


class Round(Wall):
    """a wall on a circle: u = length along the arc at radius r, from the angle a0 (degrees, counter-clockwise from +x), outside"""

    def __init__(self, B, cx, cy, r, a0, a1, step=1.0, inside=False):
        self.B, self.c, self.r, self.a0, self.a1, self.step, self.uo, self.s = B, (cx, cy), r, math.radians(a0), math.radians(a1), step, 0.0, -1 if inside else 1
        self.L = abs(self.a1 - self.a0) * r

    def P(self, u, z, d=0.0):
        t = self.a0 + (self.a1 - self.a0) * u / self.L
        k = self.r + d * self.s
        return (self.c[0] + k * math.cos(t), self.c[1] + k * math.sin(t), z)

    def _cut(self, u0, u1):
        n = max(1, math.ceil((u1 - u0) / self.step - 1e-6))
        return [u0 + (u1 - u0) * i / n for i in range(n + 1)]

    def rect(self, u0, u1, z0, z1, mat, d=0.0, uv=None):
        if u1 - u0 < 1e-4 or z1 - z0 < 1e-4:
            return
        q = self._cut(u0, u1)
        for a, b in zip(q, q[1:]):
            f, g = (a - u0) / (u1 - u0), (b - u0) / (u1 - u0)
            t = [(a, z0), (b, z0), (b, z1), (a, z1)] if not uv else [(uv[0][0] + (uv[1][0] - uv[0][0]) * k, uv[0][1] if j < 2 else uv[2][1]) for j, k in enumerate((f, g, g, f))]
            self.B.raw([self.P(a, z0, d), self.P(b, z0, d), self.P(b, z1, d), self.P(a, z1, d)], [[0, 1, 2, 3]], [t], mat)

    def slab(self, u0, u1, z0, z1, d0, d1, mat, faces="FLRTB"):
        if "F" in faces:
            self.rect(u0, u1, z0, z1, mat, d1)
        lr = "".join(k for k in faces if k in "LR")
        if lr:
            Wall.slab(self, u0, u1, z0, z1, d0, d1, mat, lr)
        tb = "".join(k for k in faces if k in "TB")
        if tb:
            q = self._cut(u0, u1)
            for a, b in zip(q, q[1:]):
                Wall.slab(self, a, b, z0, z1, d0, d1, mat, tb)

    def reveal(self, u0, u1, z0, z1, d0, d1, mat, faces="LRTB"):
        lr = "".join(k for k in faces if k in "LR")
        if lr:
            Wall.reveal(self, u0, u1, z0, z1, d0, d1, mat, lr)
        q = self._cut(u0, u1)
        for a, b in zip(q, q[1:]):
            Wall.reveal(self, a, b, z0, z1, d0, d1, mat, "".join(k for k in faces if k in "TB"))


def ring_path(B, cx, cy, r, prof, mat, seg=64, z=0.0):
    """moulding round a circle, u in metres"""
    B.lathe([(r + d, z + h) for d, h in prof], mat, seg, (cx, cy, 0))


def arcpts(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def tube_path(B, pts, r, mat, seg=6):
    B.tube(pts, r, mat, seg)


def rain_band(B, w, u0, u1, z1, h, d=0.0, start=0.0):
    """the wall below a ledge: h metres (at most 1.6) down from z1, with soot and water marks"""
    o = B.rng.uniform(0, 3.2)
    lo, hi = (1.6 - start - h) * 2, (1.6 - start) * 2  # the sheet is half as high as wide
    w.rect(u0, u1, z1 - h, z1, M.rain, d, [(u0 + o, lo), (u1 + o, lo), (u1 + o, hi), (u0 + o, hi)])


def raw(h, k=1.0):
    """tint for a material without a sheet: the colour itself"""
    return tuple(min(1.0, c * k) for c in srgb(h)[:3])


GOLD = col("#e9b44c", 1.25)


def counted(names, space):
    """for looking where the triangles go: counts what the named functions draw"""
    seen = {}

    def wrap(n, f):
        def g(B, *a, **k):
            t = len(B.f)
            r = f(B, *a, **k)
            q = seen.setdefault(n + " " + a[1] if n in ("carve", "plate") else n, [0, 0])
            q[0] += 1
            q[1] += sum(len(x) - 2 for x in B.f[t:])
            return r
        return g
    for n in names:
        if n in space:
            space[n] = wrap(n, space[n])
        elif hasattr(CM, n):
            setattr(CM, n, wrap(n, getattr(CM, n)))
    return seen


# ------------------------------------------------------------------ pictures where it stands

def ground_tree(name):
    from mathutils.bvhtree import BVHTree
    z = np.load(SCRATCH / f"work/landmarks/ctx/{name}.npz")
    V = np.concatenate([z[k].reshape(-1, 3) for k in z.files])
    return BVHTree.FromPolygons(V.tolist(), np.arange(len(V)).reshape(-1, 3).tolist())


def grime(ob, name, k=.42, high=.16, low=.10):
    """splashes and dust at the foot of the walls: darker towards the ground of the game, by corners"""
    me = ob.data
    tree = ground_tree(name)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    f = np.ones(len(co))
    for i in np.nonzero(co[:, 2] < 9)[0]:
        x, y, z = co[i].tolist()
        h = tree.ray_cast(Vector((x, y, 90)), Vector((0, 0, -1)))[0]
        if h:
            t = max(0.0, z - h.z)
            f[i] = 1 - k * math.exp(-t / low) - high * math.exp(-t / .7)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    c = np.empty(len(me.loops) * 4, np.float32)
    ca = me.color_attributes["Col"].data
    ca.foreach_get("color", c)
    c = c.reshape(-1, 4)
    c[:, :3] *= f[lv][:, None] ** np.array([.92, 1, 1.12])
    ca.foreach_set("color", c.ravel())


def built(site, build, ao=5.0, k=.55, fine=True):
    """the near form alone, for looking at"""
    B = CM(f"{site.name}.l0")
    B.fine = fine
    build(B)
    ob = B.finish()
    log(ob.name, tris(ob))
    if ao:
        vertex_ao(ob, 5.0, k)
        grime(ob, site.name)
    return ob


GROUND = dict(road="#4a4a4c", sidewalk="#9a978f", curb="#a5a29a", grass="#4d5a2c", lot="#8f8c84", path="#98958c", yard="#77705f", dirt="#6d5d48", stairs="#a8a59c")


def look(ob, name, eyes, size=(1100, 720), samples=40, sun=(-35, 34), only=None, cols=2):
    """ob on the game's own ground ($SF_SCRATCH/work/landmarks/ctx/<name>.npz). eyes: (eye x, y, z above the ground there or None, target, fov, night)
    sun = (azimuth seen from the front, height); writes sheets/<name>_<n>.png and one sheet of all"""
    s = bpy.context.scene
    W = SCRATCH / "work/landmarks"
    (W / "sheets").mkdir(exist_ok=True)
    z = np.load(W / f"ctx/{name}.npz")
    objs = []
    from mathutils.bvhtree import BVHTree
    Vs, Fs = [], []
    for k in z.files:
        t = z[k]
        m = bpy.data.materials.new("_g_" + k)
        b = bsdf(m) or _nt(m)
        b = bsdf(m)
        b.inputs["Base Color"].default_value = srgb(GROUND.get(k, "#8a877f"))
        b.inputs["Roughness"].default_value = .9
        me = bpy.data.meshes.new("_g_" + k)
        me.from_pydata(t.reshape(-1, 3).tolist(), [], np.arange(len(t) * 3).reshape(-1, 3).tolist())
        me.materials.append(m)
        o = bpy.data.objects.new("_g_" + k, me)
        s.collection.objects.link(o)
        objs.append(o)
        Fs.append(np.arange(len(t) * 3).reshape(-1, 3) + sum(len(v) for v in Vs))
        Vs.append(t.reshape(-1, 3))
    tree = BVHTree.FromPolygons(np.concatenate(Vs).tolist(), np.concatenate(Fs).tolist())
    s.view_settings.view_transform = "AgX"
    lt = bpy.data.lights.new("_sun", "SUN")
    lo = bpy.data.objects.new("_sun", lt)
    s.collection.objects.link(lo)
    lt.angle = math.radians(.6)
    lo.rotation_euler = (math.radians(90 - sun[1]), 0, math.radians(sun[0]))
    tmp, lab = [], []
    for i, (eye, tgt, fov, night) in enumerate(eyes):
        if only is not None and i not in only:
            continue
        world(polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), .8 if not night else .012, 60)
        lt.energy = 0 if night else 3.2
        glow(night)
        x, y, h = eye
        hit = tree.ray_cast(Vector((x, y, 200)), Vector((0, 0, -1)))[0]
        e = Vector((x, y, (hit.z if hit else 0) + h))
        d = Vector(tgt) - e
        p = W / f"sheets/{name}_{i}.png"
        dist = d.length
        az, el = math.degrees(math.atan2(e.x - tgt[0], tgt[1] - e.y)), math.degrees(math.asin((e.z - tgt[2]) / dist))
        shoot(p, tgt, az, el, dist, fov, size, samples, exposure=0.0 if not night else 1.0)
        tmp.append(p)
        lab.append(f"{name} {tris(ob)} tris  view {i}")
    glow(True)
    for o in objs + [lo]:
        bpy.data.objects.remove(o)
    if len(tmp) > 1:
        montage(tmp, W / f"sheets/{name}.png", cols, lab)
