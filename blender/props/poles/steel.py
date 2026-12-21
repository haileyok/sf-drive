"""Metal and concrete street poles: street lamps, trolley poles, traffic light posts, masts, their heads and cabinets.
python steel.py <folder> [name ...]   writes <kind>.v<variant>.v<look>.l<k>.npz

Front = -Y here (+z in the game), x here = minus the game's x. Where lenses hang is fixed in docs/PROPS.md (lamps.bin uses the same numbers)."""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "cars"))
import steel_sheet as sheet
from parts import lathe, rot, soft, sweep, weld
from pole import Pole, ring, up

BITS, SKIN = "steel_bits", "steel_skin"
LOW, TILE = sheet.LOW, sheet.TILE


def rrect(w, h, r, n=4):
    """rounded rectangle, counter-clockwise"""
    r = min(r, w / 2 - 1e-5, h / 2 - 1e-5)
    a = np.linspace(0, np.pi / 2, n + 1)
    return np.concatenate([np.stack([cx + r * np.cos(a + t), cy + r * np.sin(a + t)], 1) for cx, cy, t in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, np.pi / 2), (-w / 2 + r, -h / 2 + r, np.pi), (w / 2 - r, -h / 2 + r, 1.5 * np.pi))])


def bez(p, n):
    """smooth curve through points"""
    from scipy.interpolate import CubicSpline
    p = np.asarray(p, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(t, p)(np.linspace(0, t[-1], n))


class Steel(Pole):
    tex, bits = sheet, BITS

    def __init__(self, look, lod):
        super().__init__({"lean": .22, "tone": (1, 1, 1), **look}, lod)
        self.bow = np.zeros(2)
        self.metal = self.k.get("skin", "galv0")
        # tags and glue sit somewhere else on every pole
        self.turn = self.k.get("turn", (look["seed"] * .37) % 1)

    # everything is straight: tilt about the ground
    def axis(self, z):
        z = np.asarray(z, float)
        return np.stack([np.tan(self.lean[i]) * z for i in (0, 1)], -1)

    def tint(self, z=None):
        return self.tone

    def shaft(self, z0, z1, rf, n=(24, 12, 7), dz=(1.0, 3, 9), low=True, skin=None, col=1., tag="shaft"):
        """turned pole with radius rf(z)"""
        n, dz, skin = self.seg(*n), self.seg(*dz), skin or self.metal
        t0 = LOW if low else z0
        cut = [t0 + TILE * i for i in range(20) if z0 < t0 + TILE * i < z1 - .02]
        zs = np.unique(np.round(np.r_[z0, cut, z1, np.arange(z0 + .3, z1, dz), 0 if z0 < 0 else z0, self.k.get("rings", []) if self.lod == 0 else []], 4))
        zs = np.array([q for q in zs if q in np.round(np.r_[z0, cut, z1], 4) or np.abs(np.r_[z0, cut, z1] - q).min() > .05])
        a = np.linspace(0, 2 * np.pi, n + 1)
        edges = [z0] + cut + [z1]
        for i in range(len(edges) - 1):
            p, q = edges[i], edges[i + 1]
            z = zs[(zs >= p - 1e-6) & (zs <= q + 1e-6)]
            r = np.array([rf(x) for x in z])
            V = np.concatenate([np.stack([R * np.cos(a), R * np.sin(a), np.full(n + 1, x)], 1) for x, R in zip(z, r)])
            sl = -np.gradient(r, z) if len(z) > 1 else np.zeros(1)
            N = np.concatenate([np.stack([np.cos(a), np.sin(a), np.full(n + 1, s)], 1) / np.hypot(1, s) for s in sl])
            I, J = np.meshgrid(np.arange(len(z) - 1), np.arange(n), indexing="ij")
            A = (I * (n + 1) + J).ravel()
            F = np.concatenate([np.stack([A, A + 1, A + n + 2], 1), np.stack([A, A + n + 2, A + n + 1], 1)])
            zz = np.repeat(z, n + 1)
            lowband = low and q <= LOW + 1e-6
            sz = np.maximum(zz, 0) if lowband else LOW + (zz - p) + (0 if q - p > TILE - .01 or low or i else 0)
            u = np.tile(a / (2 * np.pi), len(z))
            self.skin_add(tag, skin, V, F, N, u, sz, col)

    def skin_add(self, tag, skin, V, F, N, u, sz, col):
        """u turned by self.turn; the seam of the picture gets its own row of points, so split triangles there"""
        from surf import split
        U = u + self.turn
        V, F, _, A, _ = split(V, F, U - 1.0, [N, U[:, None], sz[:, None]])
        N, U, sz = A[0], A[1][:, 0], A[2][:, 0]
        over = U[F].mean(1) > 1
        P = np.concatenate([V[F[~over]].reshape(-1, 3), V[F[over]].reshape(-1, 3)])
        Nn = np.concatenate([N[F[~over]].reshape(-1, 3), N[F[over]].reshape(-1, 3)])
        uu = np.concatenate([U[F[~over]].ravel(), U[F[over]].ravel() - 1])
        ss = np.concatenate([sz[F[~over]].ravel(), sz[F[over]].ravel()])
        P, Fw, Nn, q = weld(P, np.arange(len(P)).reshape(-1, 3), Nn, sheet.skin_uv(skin, uu, ss))
        Nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        self.add(tag, SKIN, self.bend(P), Fw, Nn, q, np.clip(self.tone * np.asarray(col), 0, 1))

    def pipe(self, tag, path, r0, r1=None, skin=None, n=(14, 8, 5), col=1., close=True):
        """tapered tube with the skin's texture along it"""
        p = np.asarray(path, float)
        r1 = r0 if r1 is None else r1
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        cuts = np.arange(TILE, s[-1] - .03, TILE)
        S = np.unique(np.round(np.r_[s, cuts], 5))
        p = np.stack([np.interp(S, s, p[:, i]) for i in range(3)], 1)
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        side = np.array([1., 0, 0]) if np.abs(t[:, 0]).max() < .9 else np.array([0, 1., 0])
        e1 = np.cross(t, side); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(t, e1)
        n = self.seg(*n)
        a = np.linspace(0, 2 * np.pi, n + 1)
        r = np.interp(S, [0, S[-1]], [r0, r1])
        N = e1[:, None] * np.cos(a)[None, :, None] + e2[:, None] * np.sin(a)[None, :, None]
        V = p[:, None] + N * r[:, None, None]
        ed = [0, *cuts, S[-1]]
        for i in range(len(ed) - 1):
            k = np.where((S >= ed[i] - 1e-6) & (S <= ed[i + 1] + 1e-6))[0]
            v, m = V[k].reshape(-1, 3), N[k].reshape(-1, 3)
            I, J = np.meshgrid(np.arange(len(k) - 1), np.arange(n), indexing="ij")
            A = (I * (n + 1) + J).ravel()
            F = np.concatenate([np.stack([A, A + 1, A + n + 2], 1), np.stack([A, A + n + 2, A + n + 1], 1)])
            g = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
            if (g * m[F[:, 0]]).sum() < 0:
                F = F[:, ::-1]
            sz = LOW + np.repeat(S[k] - ed[i], n + 1)
            q = sheet.skin_uv(skin or self.metal, np.tile(a / (2 * np.pi), len(k)), sz)
            self.add(tag, SKIN, self.bend(v), F, m, q, np.clip(self.tone * np.asarray(col), 0, 1))
        if close:
            for i, sg in ((0, -1), (-1, 1)):
                v = np.concatenate([[p[i]], V[i][:-1]])
                j = np.arange(1, n + 1)
                F = np.stack([np.zeros(n, int), j, np.roll(j, -1)], 1)
                if np.cross(v[F[0, 1]] - v[F[0, 0]], v[F[0, 2]] - v[F[0, 0]]) @ (t[i] * sg) < 0:
                    F = F[:, ::-1]
                self.add(tag, BITS, self.bend(v), F, np.tile(t[i] * sg, (len(v), 1)), sheet.swatch("steel", len(v)), self.tone)

    def loft(self, tag, area, secs, deg=35, col=None, sw=None, mat=None):
        """closed skin through sections that have the same number of points; texture from above/below (x, y of the whole)"""
        S_ = np.asarray(secs, float)
        k, m, _ = S_.shape
        v = np.concatenate([S_.reshape(-1, 3), [S_[0].mean(0), S_[-1].mean(0)]])
        i, j = np.meshgrid(np.arange(k - 1), np.arange(m), indexing="ij")
        A, B = i * m + j, i * m + (j + 1) % m
        f = np.concatenate([np.stack([A, B, B + m], -1).reshape(-1, 3), np.stack([A, B + m, A + m], -1).reshape(-1, 3)])
        q = np.arange(m)
        f = np.concatenate([f, np.stack([np.full(m, k * m), np.roll(q, -1), q], 1), np.stack([np.full(m, k * m + 1), q + (k - 1) * m, np.roll(q, -1) + (k - 1) * m], 1)])
        if sw:
            return self.put(tag, sw, v, f, deg, col)
        lo, hi = v.min(0), v.max(0)
        ax = np.argsort(hi - lo)[::-1][:2]
        self.skin2(tag, area, v, f, lambda V, N: ((V[:, ax[1]] - lo[ax[1]]) / (hi - lo)[ax[1]], (V[:, ax[0]] - lo[ax[0]]) / (hi - lo)[ax[0]]), deg, col)

    def skin2(self, tag, area, v, f, uvf, deg=35, col=None):
        V, F, N = self.fin(v, f, deg)
        u, w = uvf(V, N)
        self.add(tag, BITS, self.bend(V), F, N, sheet.uv(area, u, w), self.tone if col is None else col)

    def flat(self, tag, mat, pts, normal, area=None, uvs=None, sw=None, col=None):
        """flat polygon (convex, or a shapely shape in its own plane through `pts` as function)"""
        v = np.asarray(pts, float)
        F = np.array([[0, i, i + 1] for i in range(1, len(v) - 1)])
        n = np.asarray(normal, float)
        if (np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]]) @ n).sum() < 0:
            F = F[:, ::-1]
        q = sheet.swatch(sw, len(v)) if sw else sheet.uv(area, np.asarray(uvs, float)[:, 0], np.asarray(uvs, float)[:, 1])
        self.add(tag, mat, self.bend(v), F, np.tile(n, (len(v), 1)), q, col)

    # ---- parts of poles
    def strap(self, z, r, h=.019, sw="zinc", ears=True):
        """stainless band"""
        if self.lod:
            return
        v, f = lathe([(r - .002, h / 2), (r + .0014, h / 2), (r + .0014, -h / 2), (r - .002, -h / 2)], 24)
        self.put("strap", sw, up(v) + [0, 0, z], f, 30, (.9, .9, .9))
        if ears:
            a = self.rng.uniform(0, 6.28)
            self.boxat("strap", sw, np.r_[np.array([np.cos(a), np.sin(a)]) * (r + .004), z], (np.cos(a), np.sin(a)), (.005, .010, h / 2 + .002))

    def door(self, z, ang, r, w=.10, h=.19, col=None):
        """hand hole with its cover"""
        if self.lod == 2:
            return
        a = np.radians(ang) + np.linspace(-.5, .5, 5) * w / r
        c = lambda zz, d: np.stack([(r + d) * np.cos(a), (r + d) * np.sin(a), np.full(5, zz)], 1)
        V = np.concatenate([c(z - h / 2, .001), c(z - h / 2 + .004, .006), c(z + h / 2 - .004, .006), c(z + h / 2, .001)])
        F = []
        for i in range(3):
            for j in range(4):
                k = i * 5 + j
                F += [[k, k + 1, k + 6], [k, k + 6, k + 5]]
        F = np.array(F)
        V, F, N = weld(*soft(V, F, 30))
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0])
        if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) @ d).sum() < 0:
            F, N = F[:, ::-1], -N
        u = np.arctan2(V[:, 1], V[:, 0])
        q = sheet.skin_uv(self.metal, .3 + .2 * (V @ np.array([-d[1], d[0], 0])) / w, LOW + .4 + V[:, 2] * .5)
        self.add("door", SKIN, self.bend(V), F, N, q, self.tone * .93)
        for s in (-1, 1):
            self.bolt(d * (r + .006) + [0, 0, z + s * h * .38], d, .006, "steel")

    def footing(self, kind, r):
        """how it stands on the sidewalk"""
        g = np.random.default_rng(self.k["seed"] + 3)
        n = self.seg(30, 12, 0)
        if kind == "joint" and self.lod < 2:  # straight into the slab, a ring of patching round it
            a = np.linspace(0, 2 * np.pi, n + 1)
            R = r + .06 + sum(g.normal(0, .010) * np.cos(m * a + g.uniform(0, 7)) for m in (2, 3, 5, 8))
            self.patch(a, R, r - .004, ((0, .020), (.12, .010), (.7, .006), (1, -.006)))
        elif kind == "plate":  # square base plate with four anchor bolts on grout
            s = r * 1.55
            if self.lod < 2:
                a = np.linspace(0, 2 * np.pi, n + 1)
                e = np.minimum(1 / np.maximum(np.abs(np.cos(a)), 1e-6), 1 / np.maximum(np.abs(np.sin(a)), 1e-6))
                R = (s + .05) * np.minimum(e, 1.28) + sum(g.normal(0, .006) * np.cos(m * a + g.uniform(0, 7)) for m in (3, 5, 8))
                self.patch(a, R, r * .8, ((0, .034), (.72, .034), (.80, .028), (1, -.008)))
            self.box("base", "zinc", (0, 0, .044), (s, s, .012), .003, area="cast")
            if self.lod < 2:
                v, f = lathe([(r + .001, .105), (r + .010, .100), (r + .034, .064), (r + .036, .055), (r, .055)], self.seg(24, 10, 6))
                self.skin2("base", "cast", up(v), f, lambda V, N: (V[:, 0] / .6 + .5, V[:, 1] / .6 + .5))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        b = np.array([sx * s * .74, sy * s * .74, .056])
                        self.spin("anchor", "rusty" if g.random() < .5 else "zinc", [(0, .052), (.010, .052), (.0115, .048), (.0115, .020), (.021, .020), (.021, 0)], b, (6, 6, 4))
        elif kind == "bell":  # cast shoe of the corner signal posts
            p = [(r + .001, .305), (r + .012, .300), (r + .014, .285), (r + .016, .24), (r + .030, .17), (r + .062, .10), (r + .094, .055), (r + .108, .040), (r + .110, .012), (r + .118, .008), (r + .118, -.02)]
            if self.lod:
                p = [p[0], p[2], p[4], p[6], p[8], p[10]]
            v, f = lathe(p, self.seg(28, 12, 7))
            self.skin2("bell", "cast", up(v), f, lambda V, N: (np.abs(np.arctan2(V[:, 1], V[:, 0]) / np.pi), np.clip(V[:, 2] / .32, 0, 1)), 30, self.tone * np.array(self.k.get("shoe", (.95, .95, .93))))
            for i in range(4):
                a = np.pi / 4 + i * np.pi / 2
                self.bolt((np.cos(a) * (r + .075), np.sin(a) * (r + .075), .090), (np.cos(a) * .55, np.sin(a) * .55, .84), .012)
            if self.lod < 2:
                a = np.linspace(0, 2 * np.pi, n + 1)
                self.patch(a, r + .150 + .008 * np.sin(3 * a + 1) + .005 * np.sin(7 * a), r + .10, ((0, .010), (.5, .008), (1, -.006)))

    def patch(self, a, R, r, prof):
        n, m = len(a) - 1, len(prof)
        R = np.r_[R[:-1], R[0]]
        V = np.array([[((r + (R[i] - r) * s) * np.cos(t), (r + (R[i] - r) * s) * np.sin(t), z) for s, z in prof] for i, t in enumerate(a)]).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
        A = (i * m + j).ravel()
        F = np.concatenate([np.stack([A, A + 1, A + m + 1], 1), np.stack([A, A + m + 1, A + m], 1)])
        V, F, N = weld(*soft(V, F, 70))
        if np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2].sum() < 0:
            F, N = F[:, ::-1], -N
        w = np.abs(V[:, :2]).max() * 2.02
        self.add("foot", BITS, V, F, N, sheet.uv("grout", V[:, 0] / w + .5, V[:, 1] / w + .5), np.clip(.5 + (np.hypot(V[:, 0], V[:, 1]) - r) * 7, 0, 1)[:, None] * np.ones(3))

    def ball(self, z, r, kind="ball", sw=None):
        sw = sw or {"brown": "brownp", "green": "greenp"}.get(self.metal, "zinc")
        if kind == "ball":
            a = np.linspace(np.pi / 2, -.95, 9 if self.lod == 0 else 4)
            R = r * .92
            p = [(R * np.cos(t) if i else 0, .03 + R * .80 + R * np.sin(t)) for i, t in enumerate(a)] + [(r * .55, .028), (r + .012, .022), (r + .014, -.03), (r, -.032)]
        else:
            p = [(0, .040), (r * .5, .036), (r * .85, .022), (r + .004, .004), (r + .005, -.028), (r, -.030)]
            if self.lod:
                p = [p[0], p[2], p[4]]
        self.spin("cap", sw, p, (0, 0, z), (20, 10, 6))

    def stickers(self, n, r, z=(1.1, 1.95)):
        if self.lod == 2:
            return
        g = np.random.default_rng(self.k["seed"] + 77)
        for i in range(n if self.lod == 0 else min(n, 2)):
            j, w = int(g.integers(16)), g.uniform(.055, .11)
            m = .006
            x, y = (j % 4) / 4, 1 - (j // 4 + 1) / 4
            self.card("sticker", "stickers", x + m, x + .25 - m, y + m, y + .25 - m, float(g.uniform(*z)), g.uniform(0, 360), w, w * g.uniform(.72, 1), g.normal(0, .10), .0012 + .0004 * i, 0, int(g.integers(1 << 20)))

    def paper(self, i, z, ang, r):
        """temporary parking sign, taped on"""
        if self.lod == 2:
            return
        self.card("paper", "paper", i / 2 + .002, i / 2 + .498, .003, .997, z, ang, .216, .285, .03, .003, .012, self.k["seed"] + 5)
        if self.lod == 0:
            for s in (-1, 1):
                for q in (0, 90, 180, 270):
                    self.card("tape", "tape", 0, 1, 0, 1, z + s * .105, ang + q, np.pi / 2 * (r + .004), .045, 0, .0045)

    def plateid(self, z, ang):
        if self.lod < 2:
            self.card("plate", "plate", 0, 1, 0, 1, z, ang, .11, .074, 0, .003)

    # ---- street light
    def cobra(self, y, zl, tilt=3., kind=0):
        """LED street light: neck towards the pole, lens centre at (0, -y, zl)"""
        n = self.seg(5, 2, 1)
        s = [(-.34, .058, .056, .028, .010), (-.24, .062, .060, .029, .010), (-.17, .15, .078, .030, .012), (-.09, .27, .092, .034, .010), (.10, .345, .098, .036, .008), (.24, .325, .082, .032, .006), (.31, .26, .058, .026, .004), (.325, .20, .034, .015, .002)]
        if kind == 1:  # a squarer make
            s = [(-.34, .06, .058, .028, .012), (-.21, .066, .062, .029, .012), (-.19, .24, .080, .012, .010), (.0, .30, .084, .012, .006), (.27, .30, .078, .012, .004), (.30, .27, .050, .010, .004)]
        if self.lod == 2:
            s = [s[0], s[3], s[-2]]
        secs = []
        for d, w, h, r, z0 in s:
            q = rrect(w, h, r, n)
            secs.append(np.stack([q[:, 0], np.full(len(q), -d), q[:, 1] + h / 2 + z0], 1))
        n0 = len(self.out)
        lean, self.lean = self.lean, np.zeros(2)
        self.loft("lamp", "alu", secs, 32, self.k.get("lampcol", (1, 1, 1)))
        if self.lod == 0:
            for i in range(-3, 4):  # cooling fins
                self.box("lamp", "grey", (i * .036, -.06, .103), (.0035, .12, .012), .001, (.95, .97, 1))
            self.spin("photocell", "black" if self.k["seed"] % 2 else "grey", [(0, .072), (.028, .070), (.037, .060), (.038, .010), (.044, .008), (.044, -.01)], (0, .015, .108), (14, 8, 5))
            for sx in (-1, 1):
                self.box("lamp", "zinc", (sx * .165, .02, .045), (.004, .022, .010))
                self.bolt((sx * .017, .30, .012), (0, 0, -1), .006, "zinc")
        w, l = (.125, .150) if kind == 0 else (.12, .135)
        yc = -.10
        for mat, sw, z, k in ((BITS, "grey", .0035, 1.12), ("lamp_glow", None, .0005, 1.0)):
            p = np.array([[-w * k, yc - l * k, z], [w * k, yc - l * k, z], [w * k, yc + l * k, z], [-w * k, yc + l * k, z]])
            if sw and self.lod == 0:
                v = np.concatenate([p, p + [0, 0, .02]])
                f = np.array([[0, 2, 1], [0, 3, 2]] + [x for i in range(4) for x in ([i, (i + 1) % 4, (i + 1) % 4 + 4], [i, (i + 1) % 4 + 4, i + 4])])
                self.put("lamp", sw, v, f, 30, (.8, .8, .8))
            elif not sw:
                self.flat("lens", mat, p - [0, 0, .001 if self.lod else 0], (0, 0, -1), "led", [(0, 0), (1, 0), (1, 1), (0, 1)])
        self.lean = lean
        t = np.radians(tilt)
        for i in range(n0, len(self.out)):  # tip the head up a little, put its lens where the light comes from
            o = self.out[i]
            v = o[2] - [0, yc, 0]
            M = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T
            self.out[i] = (o[0], o[1], self.bend(v @ M.T + [0, -y, zl]), o[3], o[4] @ M.T, *o[5:])
        return np.array([0, -y + .34 - .10 - .02, zl + .036 - np.sin(t) * .0])

    def arm(self, z0, y, zl, r0=.030, rise=None, skin=None, truss=True, rp=.09, col=1., top=99.):
        """bracket from the pole out to the lamp's neck"""
        end = self.cobra(y, zl, self.k.get("tilt", 3), self.k.get("head", 0))
        rise = end[2] - z0
        p0, p3 = np.array([0, -rp + .01, z0]), end + [0, -.10, .004]
        L = p0[1] - p3[1]
        pts = [p0, p0 + [0, -.12 * L, rise * .30], p0 + [0, -.32 * L, rise * .66], p0 + [0, -.62 * L, rise * .93], p3 + [0, .16, .0], p3] if rise > .15 else [p0, p0 + [0, -L * .5, rise * .7], p3]
        self.pipe("arm", bez(pts, self.seg(20, 8, 4)), r0, r0 * .82, skin or self.metal, (12, 7, 4), col)
        if self.lod < 2:
            for zz, h in ((z0, .11),):
                self.box("armclamp", "zinc", (0, -rp - .004, zz + .01), (.045, .012, h), .003, (.85, .86, .86), "cast")
                for s in (-1, 1):
                    self.bolt((.026, -rp - .016, zz + .01 + s * h * .72), (0, -1, 0), .009)
                    self.bolt((-.026, -rp - .016, zz + .01 + s * h * .72), (0, -1, 0), .009)
            if truss:
                q = bez(pts, 40)
                i = int(np.abs((p0[1] - q[:, 1]) - .52 * L).argmin())
                zt = min(z0 + rise + .16, top - .09)
                self.rod("tie", "zinc", [(0, -rp + .01, zt), q[i] + [0, 0, r0]], .008)
                self.strap(zt, rp + .001, .05)

    def span(self, z, r, ang=-90, eye=True):
        """clamp of the trolley span wire"""
        if self.lod == 2:
            return
        v, f = lathe([(r, .045), (r + .008, .044), (r + .008, -.044), (r, -.045)], self.seg(24, 10, 6))
        self.put("span", "rusty" if self.k["seed"] % 2 else "zinc", up(v) + [0, 0, z], f, 30, (.8, .78, .75))
        a = np.radians(ang)
        d = np.array([np.cos(a), np.sin(a), 0])
        for s in (-1, 1):
            e = np.array([-d[1], d[0], 0]) * s
            self.boxat("span", "zinc", e * (r + .022) + [0, 0, z], e, (.018, .007, .040))
            self.bolt(e * (r + .024) + d * .007 + [0, 0, z], d, .009)
        if eye:
            self.rod("span", "zinc", [d * (r + .004) + [0, 0, z], d * (r + .10) + [0, 0, z]], .010)
            self.spin("span", "brownp", [(0, .055), (.022, .05), (.034, .02), (.034, -.02), (.022, -.05), (0, -.055)], d * (r + .15) + [0, 0, z], (12, 6, 4), "y")


# ---------------------------------------------------------------------------------------------- poles

def lamp_cobra(m, v):
    k, g = m.k, np.random.default_rng(m.k["seed"] + 50)
    if v == 0:
        H, rf = 8.5, lambda z: .128 - .0052 * max(z, 0)
        m.shaft(-.3, H, rf); m.footing("joint", rf(0)); m.ball(H, rf(H), "dome", "grey")
        z0 = 7.95
    elif v == 1:
        H, rf = 9.1, lambda z: .100 - .0040 * max(z, 0)
        m.shaft(.05, H, rf); m.footing("plate", rf(0)); m.ball(H, rf(H), "dome")
        z0 = 8.1
    else:
        H, rf = 8.2, lambda z: .1365 if z < 2.4 else .1355 - .0015 * (z - 2.4)
        m.shaft(-.3, H, rf); m.footing("joint", rf(0)); m.ball(H, rf(H), "ball")
        m.span(6.6, rf(6.6))
        if m.lod == 0:
            m.strap(2.42, rf(2.42), .03, "brownp" if m.metal == "brown" else "zinc", False)
        z0 = 7.55
    m.arm(z0, 2.5, 8.6, .034 if v else .031, rp=rf(z0) + .001, skin="galv1" if v != 1 else m.metal, truss=k.get("truss", v != 1), top=H)
    if v == 0 or k.get("feed"):  # the cable that comes with a clamp from the pole top
        m.door(.62, 90, rf(.6))
    else:
        m.door(.55, 90, rf(.55))
    extras(m, rf)


def lamp_cobra_tall(m, v, y=3.1, both=False):
    H, rf = 10.7, lambda z: .125 - .0050 * max(z, 0)
    m.shaft(.05, H, rf); m.footing("plate", rf(0)); m.ball(H, rf(H), "dome")
    m.arm(9.95, y, 10.4, .036, rp=rf(9.9) + .001, truss=False)
    if both:
        n0 = len(m.out)
        m.arm(9.95, y, 10.4, .036, rp=rf(9.9) + .001, truss=False)
        for i in range(n0, len(m.out)):
            o = m.out[i]
            m.out[i] = (o[0], o[1], o[2] * [-1, -1, 1], o[3], o[4] * [-1, -1, 1], *o[5:])
    m.door(.55, 90, rf(.55))
    extras(m, rf)


def stadium_mast(m, v, H=30.6):
    """Floodlights of a playing field: a pole in three flanged lengths, a ladder in a cage at the back, three arms with six lamps each that look down at the field (front)"""
    rf = lambda z: .40 - .0077 * max(z, 0)
    m.shaft(.05, H, rf, n=(30, 14, 7), dz=(4, 8, 12)); m.footing("plate", rf(0)); m.ball(H, rf(H), "dome", "grey")
    m.box("pier", "grey", (0, 0, -.35), (.78, .78, .36), .02, (1.25, 1.22, 1.15), "cast")
    with_rad(m, rf)
    if m.lod < 2:
        for z in (10.8, 20.6):                                    # flanges, bolted
            r = rf(z)
            m.spin("flange", "zinc", [(r, .07), (r + .012, .07), (r + .015, .032), (r + .085, .030), (r + .085, -.030), (r + .015, -.032), (r + .012, -.07), (r, -.07)], (0, 0, z), (30, 14, 6))
            for a in np.arange(12) * np.pi / 6:
                m.bolt((np.cos(a) * (r + .052), np.sin(a) * (r + .052), z + .031), (0, 0, 1), .015)
        # ladder: two rails, rungs, hoops
        rail = lambda sx, z: np.array([sx * .21, rf(z) + .20, z])
        for sx in (-1, 1):
            m.rod("ladder", "zinc", [rail(sx, 3.2), rail(sx, 15), rail(sx, H - .6)], .020, n=(6, 4, 3), up_=(1, 0, 0))
        for z in np.arange(3.4, H - .7, .30) if m.lod == 0 else ():
            m.rod("rung", "zinc", [rail(-1, z), rail(1, z)], .011, n=(5, 3, 3))
        for z in np.arange(3.6, H - 1, 2.4 if m.lod == 0 else 4.8):
            for sx in (-1, 1):
                m.rod("stay", "zinc", [rail(sx, z), [sx * .10, rf(z) - .03, z]], .014, n=(5, 3, 3))
        a = np.linspace(-.12 * np.pi, 1.12 * np.pi, m.seg(9, 5, 3))
        hoop = lambda z: np.stack([.36 * np.cos(a), rf(z) + .34 + .40 * np.sin(a), np.full(len(a), z)], 1)
        for z in np.arange(5.6, H - .6, 1.2 if m.lod == 0 else 3.6):
            m.rod("cage", "zinc", hoop(z), .012, n=(4, 3, 3), up_=(0, 0, 1))
        for i in (0, len(a) // 4, len(a) // 2, 3 * len(a) // 4, len(a) - 1)[::1 if m.lod == 0 else 2]:
            m.rod("cage", "zinc", [hoop(5.6)[i], hoop(15)[i], hoop(H - 1)[i]], .010, n=(4, 3, 3), up_=(1, 0, 0))
        m.rod("conduit", "grey", [[.0 + rf(z) * .8, rf(z) * .8, z] for z in (.0, 12, H - 3.4)], .032, n=(8, 4, 3), up_=(1, 0, 0))
        m.box("switch", "grey", (0, -rf(1.5) - .13, 1.55), (.24, .13, .42), .012, (1.1, 1.12, 1.1))
        m.door(.75, 180, rf(.75), .16, .32)
    # the lamps
    tilt = np.radians(32)
    look = np.array([0, -np.cos(tilt), -np.sin(tilt)])
    for j, z in enumerate((H - 3.1, H - 1.85, H - .6)):
        y = -rf(z) - .10
        m.box("arm", "zinc", (0, y, z), (2.85, .055, .055), .006, (.95, .96, .97))
        if m.lod < 2:
            m.box("arm", "zinc", (0, -rf(z) * .5, z), (.17, rf(z) * .5 + .12, .012), .003)
            for sx in (-1, 1):
                m.rod("brace", "zinc", [(sx * 1.35, y, z - .04), (sx * .10, -rf(z) * .8, z - .62)], .022, n=(6, 4, 3))
        for i in range(6):
            x = (i - 2.5) * 1.02
            turn = np.radians(-9 * (i - 2.5))                     # the outer ones look outwards
            d = np.array([look[0] * np.cos(turn) - look[1] * np.sin(turn), look[0] * np.sin(turn) + look[1] * np.cos(turn), look[2]])
            c = np.array([x, y - .16, z - .36])
            e1 = np.cross(d, [0, 0, 1.]); e1 /= np.linalg.norm(e1)
            e2 = np.cross(d, e1)
            M = np.stack([e1, e2, d], 1)
            prof = [(0, -.30), (.075, -.30), (.09, -.27), (.10, -.16), (.17, -.08), (.235, .05), (.262, .16), (.272, .165), (.272, .18), (.250, .18)] if m.lod == 0 else [(0, -.30), (.09, -.28), (.10, -.15), (.235, .05), (.272, .18)] if m.lod == 1 else [(0, -.30), (.10, -.2), (.272, .18)]
            f_, g_ = lathe(prof, m.seg(18, 9, 5))
            m.put("flood", "zinc", up(f_) @ M.T + c, g_, 40, (.92, .93, .95))
            f_, g_ = lathe([(.272 if m.lod else .252, .175), (.15, .186), (0, .190)], m.seg(18, 9, 5))
            m.put("glass", "grey", up(f_) @ M.T + c, g_, 60, (1.25, 1.3, 1.35))
            if m.lod < 2:
                for sx in (-1, 1):
                    m.rod("yoke", "zinc", [c + e1 * sx * .285, c + e1 * sx * .285 + [0, .05, .25], [x + sx * .12, y, z - .05]], .013, n=(5, 3, 3), up_=(1, 0, 0))
                if m.lod == 0:
                    m.box("gear", "grey", (x, y + .13, z + .16), (.13, .10, .11), .008, (.9, .9, .92))
    if m.lod == 0:
        m.box("deck", "steel", (0, .02, H - 3.62), (1.5, .52, .016), .003, (.7, .7, .7))
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.rod("rail", "zinc", [(sx * 1.46, .02 + sy * .5, H - 3.6), (sx * 1.46, .02 + sy * .5, H - 2.5)], .019, n=(6, 4, 3))
        for z in (H - 3.05, H - 2.5):
            m.rod("rail", "zinc", [(-1.46, -.48, z), (-1.46, .52, z), (1.46, .52, z), (1.46, -.48, z)], .019, n=(6, 4, 3), up_=(0, 0, 1))
    m.stickers(m.k.get("stickers", 2), float(rf(1.5)))
    m.plateid(2.35, -90)


def lamp_wood_arm(m, v):
    """hangs on a wooden pole (radius .125 at this height)"""
    m.lean[:] = 0
    m.metal = "galv1"
    m.arm(7.05, 2.0, 7.6, .030, rp=.128, truss=False)
    if m.lod < 2:
        m.box("armclamp", "zinc", (0, -.128, 7.62), (.03, .010, .05), .002, (.8, .8, .8), "cast")
        m.rod("tie", "zinc", [(0, -.13, 7.60), (0, -.95, 7.60)], .008)
        m.cable("feed", [(.0, -.13, 7.05), (.05, -.14, 7.3), (.06, -.05, 7.8), (.03, -.02, 8.6)], .008, "cable", 12)


def muni_pole(m, v):
    H, rf = 8.2, lambda z: .1365 if z < 2.4 else .1355 - .0015 * (z - 2.4)
    m.shaft(-.3, H, rf); m.footing("joint", rf(0)); m.ball(H, rf(H), "ball"); m.span(6.6, rf(6.6))
    if m.lod == 0:
        m.strap(2.42, rf(2.42), .03, "brownp" if m.metal == "brown" else "zinc", False)
    if m.k.get("double"):
        m.span(7.2, rf(7.2), 90)
    m.door(.55, 90, rf(.55))
    extras(m, rf)


def signal_post(m, v, H=3.4, taper=0.):
    rf = lambda z: (.057 if not taper else .075) - taper * max(z, 0)
    m.shaft(.05, H, rf, (20, 10, 6)); m.footing("bell", rf(0)); m.ball(H, rf(H), "dome", "zinc")
    m.door(.95 if H > 4 else .60, 90, rf(.6), .07, .15)
    extras(m, rf)


def signal_pole(m, v):
    signal_post(m, v, 5.5, .02 / 5.5)


def signal_mast(m, v, lamp=False):
    L = (6., 9., 12.)[v]
    H = 9.1 if lamp else 6.4
    r0, r1 = .125 + .012 * v, .090 + .008 * v
    rf = lambda z: r0 - (r0 - r1) * max(z, 0) / 6.4 * (1 if not lamp else .85)
    m.shaft(.05, H, rf); m.footing("plate", rf(0)); m.ball(H, rf(H), "dome")
    ra = .072 + .014 * v
    rp = rf(5.9)
    p = np.array([(-rp * .6 - L * t, 0, 5.9 + .2 * (1 - (1 - t) ** 2)) for t in np.linspace(0, 1, m.seg(12, 5, 3))])  # the game's +x is -x here
    m.pipe("mast", p, ra, .045, None, (18, 9, 5))
    if m.lod < 2:
        m.box("mastflange", "zinc", (-rp - .02, 0, 5.90), (.014, ra + .055, ra + .055), .003, area="cast")
        m.box("mastflange", "zinc", (-rp - .045, 0, 5.90), (.010, ra + .055, ra + .055), .003, area="cast")
        for sy in (-1, 1):
            for sz in (-1, 1):
                m.bolt((-rp - .055, sy * (ra + .03), 5.90 + sz * (ra + .03)), (-1, 0, 0), .013)
    if lamp:  # the light's arm runs along with the mast
        n0 = len(m.out)
        lean, m.lean = m.lean, np.zeros(2)
        m.arm(8.45, 2.5, 9.0, .034, rp=rf(8.4) + .001, truss=False)
        m.lean = lean
        for i in range(n0, len(m.out)):
            o = m.out[i]
            R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]).T  # -y -> -x
            m.out[i] = (o[0], o[1], m.bend(o[2] @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.]]) * [1, -1, 1]), o[3], o[4] @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.]]) * [1, -1, 1], *o[5:])
    m.door(.55, 90, rf(.55), .11, .22)
    extras(m, rf)


def extras(m, rf):
    k = m.k
    m.stickers(k.get("stickers", 2), float(rf(1.5)))
    if k.get("paper") is not None:
        m.paper(k["paper"], 1.62, k.get("face", 40), float(rf(1.6)))
    if k.get("id", True):
        m.plateid(2.35, -90)
    g = np.random.default_rng(k["seed"] + 8)
    for _ in range(k.get("spare", 1)):  # bands left from signs that are gone
        z = g.uniform(1.9, 3.0)
        m.strap(z, float(rf(z)), .019)
    if k.get("conduit") and m.lod < 2:
        a = np.radians(k["conduit"])
        d = np.array([np.cos(a), np.sin(a)])
        z = np.linspace(-.05, 3.2, 4)
        R = np.array([float(rf(q)) for q in z]) + .017
        m.rod("conduit", "grey", np.stack([d[0] * R, d[1] * R, z], 1), .014, up_=(d[1], -d[0], 0))
        for q in (.5, 1.6, 2.7):
            m.strap(q, float(rf(q)) + .0, .019)


# rad() is what card() asks for: the pole's own radius
def with_rad(m, rf):
    m.rad = lambda z: np.vectorize(lambda q: float(rf(q)))(np.asarray(z, float))


# ---------------------------------------------------------------------------------------------- cabinet

def signal_cabinet(m, v):
    m.lean[:] = 0
    w, d, h, z0 = .38, .215, 1.30, .15
    m.box("plinth", "grey", (0, 0, z0 / 2 - .1), (w + .05, d + .05, z0 / 2 + .1), .008, (1, 1, 1), "grout")
    area = ("cab0", "cab1", "art")[v]
    if v == 2:  # the picture goes round three sides
        for (x0, y0), (x1, y1), n, u0, u1 in (((-w, d), (-w, -d), (-1, 0, 0), 0, .26), ((-w, -d), (w, -d), (0, -1, 0), .26, .74), ((w, -d), (w, d), (1, 0, 0), .74, 1)):
            m.flat("cabinet", BITS, [(x0, y0, z0), (x1, y1, z0), (x1, y1, z0 + h), (x0, y0, z0 + h)], n, area, [(u0, 0), (u1, 0), (u1, 1), (u0, 1)])
        m.flat("cabinet", BITS, [(w, d, z0), (-w, d, z0), (-w, d, z0 + h), (w, d, z0 + h)], (0, 1, 0), "cab2", [(0, 0), (1, 0), (1, 1), (0, 1)])
    else:
        m.box("cabinet", "grey", (0, 0, z0 + h / 2), (w, d, h / 2), .006, None if v else (1.06, 1.06, 1.05), ("alu", "dgreen")[v])
    m.box("cabinet", "grey", (0, 0, z0 + h + .018), (w + .018, d + .018, .018), .006, (.95, .95, .95) if v != 1 else (.30, .40, .34), "alu")
    if m.lod < 2:
        t = "art" if v == 2 else area
        m.flat("door", BITS, [(-w + .025, -d - .012, z0 + .04), (w - .025, -d - .012, z0 + .04), (w - .025, -d - .012, z0 + h - .05), (-w + .025, -d - .012, z0 + h - .05)], (0, -1, 0), t, [(.27, .03), (.73, .03), (.73, .96), (.27, .96)] if v == 2 else [(.03, .03), (.97, .03), (.97, .96), (.03, .96)])
        q = np.array([(-w + .025, z0 + .04), (w - .025, z0 + .04), (w - .025, z0 + h - .05), (-w + .025, z0 + h - .05)])
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            e = b - a
            n = np.array([e[1], 0, -e[0]]) / np.hypot(*e)
            m.flat("door", BITS, [(a[0], -d - .012, a[1]), (b[0], -d - .012, b[1]), (b[0], -d, b[1]), (a[0], -d, a[1])], n, sw="grey", col=(.8, .8, .8) if v != 1 else (.25, .34, .29))
    if m.lod == 0:
        m.box("lock", "zinc", (-w + .075, -d - .020, z0 + h * .52), (.022, .008, .055), .003)
        m.rod("lock", "zinc", [(-w + .075, -d - .026, z0 + h * .52 + .02), (-w + .075, -d - .050, z0 + h * .52 + .02), (-w + .075, -d - .054, z0 + h * .52 - .07)], .007, up_=(1, 0, 0))
        for z in (.12, .5, .88):
            m.rod("hinge", "zinc", [(w - .012, -d - .008, z0 + h * z - .04), (w - .012, -d - .008, z0 + h * z + .04)], .007)


# ---------------------------------------------------------------------------------------------- heads

def disc(m, slot, area, c, r, bulge, n):
    """lens, a shallow dome facing -Y"""
    p = [(0, bulge), (r * .35, bulge * .88), (r * .68, bulge * .55), (r * .9, bulge * .2), (r, 0)] if m.lod == 0 else [(0, bulge * .8), (r, 0)]
    v, f = lathe(p, n)
    v = np.stack([v[:, 1], -v[:, 0], v[:, 2]], 1)
    V, F, N = weld(*soft(v, f, 70))
    if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 1]).sum() > 0:
        F, N = F[:, ::-1], -N
    m.add("lens", slot, V + c, F, N, sheet.uv(area, V[:, 0] / r / 2 + .5, V[:, 2] / r / 2 + .5))


def visor(m, c, r, L, col, cut="tunnel"):
    """black hood round a lens, open below; both sides are seen"""
    if m.lod == 2:
        return
    n = m.seg(20, 7, 0)
    a = np.radians(np.linspace(-52, 232, n + 1))
    # longest on top, cut away towards its lower ends
    l = L * (.30 + .70 * np.clip((np.sin(a) + .79) / 1.35, 0, 1) ** .7)
    t = .0022
    o, i_ = [], []
    for q, ll in zip(a, l):
        d = np.array([np.cos(q), 0, np.sin(q)])
        o.append([c + d * (r + t), c + d * (r + t * 1.6) + [0, -ll, 0]])
        i_.append([c + d * r, c + d * (r + t * .6) + [0, -ll, 0]])
    o, i_ = np.array(o), np.array(i_)
    N = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    k = np.arange(n) * 2
    F = np.concatenate([np.stack([k, k + 2, k + 3], 1), np.stack([k, k + 3, k + 1], 1)])
    v = o.reshape(-1, 3)
    g = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    if (g * np.repeat(N, 2, 0)[F[:, 0]]).sum() < 0:
        F = F[:, ::-1]
    uu = np.repeat(np.linspace(0, 1, n + 1), 2)
    q = sheet.uv(col, uu, np.tile([.55, .25], n + 1))
    m.add("visor", BITS, v, F, np.repeat(N, 2, 0), q)
    m.add("visor", BITS, i_.reshape(-1, 3), F[:, ::-1], -np.repeat(N, 2, 0), sheet.swatch("black", len(v)))
    if m.lod == 0:  # rim
        e = np.stack([o[:, 1], i_[:, 1]], 1).reshape(-1, 3)
        F2 = np.concatenate([np.stack([k, k + 2, k + 3], 1), np.stack([k, k + 3, k + 1], 1)])
        if np.cross(e[F2[:, 1]] - e[F2[:, 0]], e[F2[:, 2]] - e[F2[:, 0]])[:, 1].sum() > 0:
            F2 = F2[:, ::-1]
        m.add("visor", BITS, e, F2, np.tile([0, -1., 0], (len(e), 1)), sheet.swatch("black", len(e)), (1.6, 1.6, 1.6) if False else (1, 1, 1))


def bracket(m, H, D, w, arm=False):
    """pipe loop out of the back"""
    if m.lod == 2:
        return
    back = .22
    if arm:  # clamp round the mast arm, which runs along x at y = .22 + its radius
        m.rod("bracket", "zinc", [(0, D / 2 + .035, -H * .36), (0, D / 2 + .035, H * .36)], .021, (10, 6, 4))
        for z in (-.34, .34):
            m.box("bracket", "zinc", (0, D / 2 + .02, H * z), (.035, .022, .020), .003)
        m.box("bracket", "zinc", (0, back - .035, 0), (.050, .030, .050), .004, area="cast")
        for s in (-1, 1):
            m.rod("bracket", "zinc", bez([(s * .03, back - .02, .062), (s * .03, back + .10, .075), (s * .03, back + .165, 0), (s * .03, back + .10, -.075), (s * .03, back - .02, -.062)], m.seg(12, 5, 4)), .006)
        return
    r = .020
    for s in (-1, 1):
        z = s * (H / 2 + .055)
        m.rod("bracket", "black" if m.k.get("body", "black") == "black" else "greenp", bez([(0, 0, s * (H / 2 - .005)), (0, 0.008, s * (H / 2 + .035)), (0, .040, z), (0, back - .02, z)], m.seg(9, 5, 3)), r, (10, 6, 4), up_=(1, 0, 0))
        m.spin("bracket", "zinc", [(0, .012), (.028, .012), (.028, -.0), (.0, -.0)], (0, 0, s * (H / 2 + .006)), (8, 6, 4))
        m.box("bracket", "zinc", (0, back - .012, z), (.045, .016, .030), .004, area="cast")
        for sx in (-1, 1):
            m.bolt((sx * .032, back - .030, z), (0, -1, 0), .007)
    m.rod("bracket", "black", bez([(.03, D / 2 - .01, H * .2), (.035, D / 2 + .05, H * .16), (.02, back - .03, H * .02), (0, back - .01, -.05)], m.seg(9, 4, 3)), .007, up_=(1, 0, .1))


def three(m, w, h, D, r, vis, arrow=None, plate=False, arm=False, slots=("lens_red", "lens_yellow", "lens_green")):
    """three sections on top of each other"""
    body = m.k.get("body", "black")
    sec = h / 3
    dents = np.random.default_rng(m.k["seed"])
    m.lean[:] = 0
    for i, (slot, area) in enumerate(zip(slots, ("lens_r", "lens_y", "lens_g"))):
        zc = (1 - i) * sec
        if m.lod < 2:
            q = rrect(w, sec - .003, .022, m.seg(4, 1, 1))
            y = [D / 2, D / 2 - .008, -D / 2 + .040, -D / 2 + .032]
            k = [.96, 1, 1, .985]
            sc = [np.stack([q[:, 0] * s, np.full(len(q), yy), q[:, 1] * s + zc], 1) for yy, s in zip(y, k)]
            # door: proud frame with rounded edge
            q2 = rrect(w + .006, sec - .006, .024, m.seg(4, 1, 1))
            sc += [np.stack([q2[:, 0] * s, np.full(len(q2), yy), q2[:, 1] * s + zc], 1) for yy, s in ((-D / 2 + .030, 1), (-D / 2 + .008, 1), (-D / 2, .972))]
            v = np.concatenate(sc)
            z_, x_ = v[:, 2], v[:, 0]
            S_ = np.array(sc)
            n_ = len(q)
            f = []
            for a in range(len(sc) - 1):
                j = np.arange(n_)
                A, B = a * n_ + j, a * n_ + (j + 1) % n_
                f += [np.stack([A, B, B + n_], 1), np.stack([A, B + n_, A + n_], 1)]
            v = np.concatenate([v, [[0, D / 2, zc], [0, -D / 2, zc]]])
            j = np.arange(n_)
            f += [np.stack([np.full(n_, len(v) - 2), np.roll(j, -1), j], 1), np.stack([np.full(n_, len(v) - 1), j + n_ * (len(sc) - 1), np.roll(j, -1) + n_ * (len(sc) - 1)], 1)]
            m.skin2("housing", body, v, np.concatenate(f), lambda V, N: (np.where(np.abs(N[:, 0]) > .7, V[:, 1] / D * .5 + .5, V[:, 0] / w * .9 + .5), np.where(np.abs(N[:, 2]) > .7, .97, (V[:, 2] / h + .5) * .94)), 35)
        elif i == 0:
            m.box("housing", "black", (0, 0, 0), (w / 2, D / 2, h / 2), 0, None, body)
        c = np.array([0, -D / 2 - .001, zc])
        disc(m, slot if not arrow else BITS, area, c, r, .020, m.seg(24, 9, 6))
        if m.lod == 0:  # rubber ring
            v, f = lathe([(r - .001, .004), (r + .004, .008), (r + .010, .006), (r + .011, -.002)], 24)
            m.put("ring", "rubber", np.stack([v[:, 1], -v[:, 0], v[:, 2]], 1) + c, f, 50)
            for sz in (-1, 1):
                m.box("latch", "zinc", (w / 2 + .006, -D / 2 + .030, zc + sz * sec * .30), (.005, .014, .010), .002)
                m.box("latch", body == "black" and "black" or "greenp", (-w / 2 - .005, -D / 2 + .034, zc + sz * sec * .30), (.006, .010, .016), .002)
        if arrow:  # the arrow itself lights up, the rest of the lens stays dark
            s = arrow  # +1 points to the reader's left (+x here is the reader's right when looking along +Y)
            A = np.array([(-.115, 0), (-.02, .095), (.02, .065), (-.018, .028), (.115, .028), (.115, -.028), (-.018, -.028), (.02, -.065), (-.02, -.095)]) * [s, 1]
            from shapely.geometry import Polygon
            import shapely
            P = Polygon(A)
            T = [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(P).geoms] if hasattr(shapely, "constrained_delaunay_triangles") else [np.array(t.exterior.coords)[:3] for t in shapely.ops.triangulate(P) if P.contains(t.representative_point())]
            for t in T:
                m.flat("lens", slot, [(x, c[1] - .0225, zc + z) for x, z in t], (0, -1, 0), area, [(x / r / 2 + .5, z / r / 2 + .5) for x, z in t])
        visor(m, c + [0, .002, .002], r + .006, vis, body)
    if plate:
        pw, ph, e = .30, .665, .050
        y = -D / 2 + .028
        for (x0, x1, z0, z1) in ((-pw, -w / 2 - .004, -ph, ph), (w / 2 + .004, pw, -ph, ph), (-w / 2 - .004, w / 2 + .004, h / 2 + .002, ph), (-w / 2 - .004, w / 2 + .004, -ph, -h / 2 - .002)):
            for sg, yy in ((-1, y), (1, y + .003)):
                m.flat("plate", BITS, [(x0, yy, z0), (x1, yy, z0), (x1, yy, z1), (x0, yy, z1)], (0, sg, 0), "louvre", [((x + pw) / 2 / pw, (z + ph) / 2 / ph) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])
        for x0, x1, z0, z1 in ((-pw, -pw + e, -ph, ph), (pw - e, pw, -ph, ph), (-pw + e, pw - e, ph - e, ph), (-pw + e, pw - e, -ph, -ph + e)):
            m.flat("plate", BITS, [(x0, y - .0015, z0), (x1, y - .0015, z0), (x1, y - .0015, z1), (x0, y - .0015, z1)], (0, -1, 0), "edge", [(0, 0), (0, 1), (1, 1), (1, 0)] if z1 - z0 > .2 else [(0, 0), (1, 0), (1, 1), (0, 1)])
    bracket(m, h, D, w, arm)


def ped(m):
    """walking person, hand, and the seconds left, behind a crate of thin slats"""
    from shapely.geometry import Point
    m.lean[:] = 0
    w, h, D = .47, .42, .20
    body = m.k.get("body", "black")
    n = m.seg(4, 1, 1)
    q = rrect(w, h, .03, n)
    y0 = -D / 2 + .045
    if m.lod < 2:
        sc = [np.stack([q[:, 0] * s, np.full(len(q), yy), q[:, 1] * s], 1) for yy, s in ((D / 2, .95), (D / 2 - .012, 1), (y0, 1))]
        m.loft_skin(sc, body, w, h, D)
        # frame in front: outer side, rim, inner side
        o, i_ = rrect(w + .008, h + .008, .032, n), rrect(w - .030, h - .030, .02, n)
        rings = [np.stack([o[:, 0], np.full(len(o), y0 + .004), o[:, 1]], 1), np.stack([o[:, 0], np.full(len(o), -D / 2 + .004), o[:, 1]], 1), np.stack([o[:, 0] * .99, np.full(len(o), -D / 2), o[:, 1] * .99], 1), np.stack([i_[:, 0], np.full(len(o), -D / 2), i_[:, 1]], 1), np.stack([i_[:, 0], np.full(len(o), y0), i_[:, 1]], 1)]
        k, f = len(o), []
        for a in range(4):
            j = np.arange(k)
            A, B = a * k + j, a * k + (j + 1) % k
            f += [np.stack([A, B, B + k], 1), np.stack([A, B + k, A + k], 1)]
        v, f = np.concatenate(rings), np.concatenate(f)
        V, F, N = weld(*soft(v, f, 35))
        g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        out = V[F].mean(1)
        side = np.abs(N[F[:, 0], 1]) > .7
        if g[side][:, 1].sum() > 0:
            F, N = F[:, ::-1], -N
        m.add("housing", BITS, V, F, N, sheet.uv(body, V[:, 0] / w * .9 + .5, V[:, 2] / h * .9 + .5))
    else:
        m.box("housing", "black", (0, 0, 0), (w / 2, D / 2, h / 2), 0, None, body)
        y0 = -D / 2 - .001
    a, b = w / 2 - .015, h / 2 - .015
    m.flat("window", BITS, [(-a, y0, -b), (a, y0, -b), (a, y0, b), (-a, y0, b)], (0, -1, 0), "ped", [(0, 0), (1, 0), (1, 1), (0, 1)])
    s = .27
    # -x here is the reader's left
    shapes = [("ped_hand", [sheet.hand(-.112, 0, s)]), ("ped_walk", [sheet.man(-.112, 0, s)]), ("ped_count", [sheet.digit("0", .055, 0, .062, .17), sheet.digit("9", .155, 0, .062, .17)])]
    p = .0088
    for slot, gs in shapes:
        for g in gs:
            if m.lod == 0:  # single diodes
                x0, z0, x1, z1 = g.bounds
                P = [(x, z) for x in np.arange(x0, x1, p) for z in np.arange(z0, z1, p) if g.buffer(-.0015).contains(Point(x, z))]
                t = np.pi / 4 + np.arange(4) * np.pi / 2
                V = np.array([(x + .0042 * np.cos(u), y0 - .002, z + .0042 * np.sin(u)) for x, z in P for u in t])
                k = np.arange(len(P)) * 4
                F = np.concatenate([np.stack([k, k + 1, k + 2], 1), np.stack([k, k + 2, k + 3], 1)])
            else:
                import shapely
                T = [np.array(t.exterior.coords)[:3] for t in shapely.ops.triangulate(g.simplify(.006)) if g.buffer(.002).contains(t.representative_point())]
                V = np.array([(x, y0 - .003, z) for t in T for x, z in t])
                F = np.arange(len(V)).reshape(-1, 3)
            if len(F) == 0:
                continue
            c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 1]
            F[c > 0] = F[c > 0][:, ::-1]
            m.add("symbol", slot, V, F, np.tile([0, -1., 0], (len(V), 1)), sheet.swatch("dark", len(V)))
    if m.lod < 2:  # slats, both sides seen
        y1, dep = -D / 2 + .006, .034
        for i in range(m.seg(13, 0, 0)):
            z = -b + (i + .5) * 2 * b / 13
            for sg in (-1, 1):
                m.flat("slat", BITS, [(-a, y1, z), (a, y1, z), (a, y1 + dep, z + .004), (-a, y1 + dep, z + .004)], (0, 0, sg), sw="black", col=(.8, .8, .8))
        for i in range(m.seg(15, 0, 0)):
            x = -a + (i + .5) * 2 * a / 15
            for sg in (-1, 1):
                m.flat("slat", BITS, [(x, y1, -b), (x, y1, b), (x, y1 + dep, b), (x, y1 + dep, -b)], (sg, 0, 0), sw="black", col=(.8, .8, .8))
    if m.lod == 0:
        for sz in (-1, 1):
            m.box("latch", "zinc", (w / 2 + .008, -D / 2 + .035, sz * h * .3), (.005, .014, .010), .002)
    bracket(m, h, D, w)


def loft_skin(self, sc, body, w, h, D):
    n = len(sc[0])
    v = np.concatenate(sc + [[[0, D / 2, 0]]])
    f, j = [], np.arange(n)
    for a in range(len(sc) - 1):
        A, B = a * n + j, a * n + (j + 1) % n
        f += [np.stack([A, B, B + n], 1), np.stack([A, B + n, A + n], 1)]
    f += [np.stack([np.full(n, len(v) - 1), np.roll(j, -1), j], 1)]
    self.skin2("housing", body, v, np.concatenate(f), lambda V, N: (np.where(np.abs(N[:, 0]) > .7, V[:, 1] / D * .5 + .5, V[:, 0] / w * .9 + .5), np.where(np.abs(N[:, 2]) > .7, .97, (V[:, 2] / h + .5) * .94)), 35)


Steel.loft_skin = loft_skin

HEADS = {
    "signal_head_12": lambda m, v: three(m, .34, 1.07, .20, .1525, .25),
    "signal_head_12bp": lambda m, v: three(m, .34, 1.07, .20, .1525, .25, plate=True, arm=True),
    "signal_head_8": lambda m, v: three(m, .25, .76, .17, .1015, .18),
    "signal_head_arrow": lambda m, v: three(m, .34, 1.07, .20, .1525, .25, arrow=1 if v == 0 else -1),
    "signal_head_ped": lambda m, v: ped(m),
}
RF = {"lamp_cobra": (lambda z: .128 - .0052 * max(z, 0), lambda z: .100 - .0040 * max(z, 0), lambda z: .1365 if z < 2.4 else .1355 - .0015 * (z - 2.4)), "muni_pole": (lambda z: .1365 if z < 2.4 else .1355 - .0015 * (z - 2.4),), "lamp_cobra_tall": (lambda z: .125 - .0050 * max(z, 0),),
      "lamp_cobra_double": (lambda z: .125 - .0050 * max(z, 0),), "signal_post": (lambda z: .057,), "signal_pole": (lambda z: .075 - .02 / 5.5 * max(z, 0),)}
for i in range(3):
    r0, r1 = .125 + .012 * i, .090 + .008 * i
    RF[f"signal_mast{i}"] = (lambda z, r0=r0, r1=r1: r0 - (r0 - r1) * max(z, 0) / 6.4,)
    RF[f"signal_mast_lamp{i}"] = (lambda z, r0=r0, r1=r1: r0 - (r0 - r1) * max(z, 0) / 6.4 * .85,)
MAKE = {"lamp_cobra": lamp_cobra, "lamp_cobra_tall": lamp_cobra_tall, "lamp_cobra_double": lambda m, v: lamp_cobra_tall(m, v, 2.6, True), "lamp_wood_arm": lamp_wood_arm, "muni_pole": muni_pole, "signal_post": signal_post, "signal_pole": signal_pole,
        "signal_mast": signal_mast, "signal_mast_lamp": lambda m, v: signal_mast(m, v, True), "signal_cabinet": signal_cabinet, **HEADS, "stadium_mast": stadium_mast}

W_, G_ = (1, 1, 1), (.90, .92, .93)
LOOKS = {
    ("lamp_cobra", 0): [dict(skin="conc", stickers=2, paper=0), dict(skin="conc", stickers=4, tone=(.90, .88, .84), spare=3), dict(skin="conc", tone=(1, .97, .90), stickers=0, head=1, conduit=60), dict(skin="conc", tone=(.80, .79, .77), stickers=3, spare=2, tilt=5), dict(skin="green", stickers=2, tone=(1.0, 1.0, .96), spare=2)],
    ("lamp_cobra", 1): [dict(skin="galv0", stickers=2), dict(skin="galv1", stickers=6, paper=1, spare=2), dict(skin="galv0", tone=(.86, .88, .90), stickers=1, head=1), dict(skin="galv1", tone=(.92, .90, .86), stickers=3, spare=3, tilt=6)],
    ("lamp_cobra", 2): [dict(skin="brown", stickers=3), dict(skin="green", stickers=2, spare=2), dict(skin="brown", tone=(1, .92, .86), stickers=5, paper=1, head=1), dict(skin="galv1", tone=(.80, .79, .76), stickers=1)],
    ("lamp_cobra_tall", 0): [dict(skin="galv0", stickers=1), dict(skin="galv1", stickers=4, head=1)],
    ("lamp_cobra_double", 0): [dict(skin="galv0", stickers=1)],
    ("lamp_wood_arm", 0): [dict(), dict(head=1, tilt=7)],
    ("muni_pole", 0): [dict(skin="brown", stickers=4), dict(skin="green", stickers=2, double=1), dict(skin="brown", tone=(1, .94, .88), stickers=1, paper=0), dict(skin="galv1", tone=(.78, .77, .74), stickers=6, spare=3)],
    ("signal_post", 0): [dict(skin="galv0", stickers=3), dict(skin="galv1", stickers=7, spare=2), dict(skin="galv1", tone=(.88, .88, .85), stickers=2, lean=.7), dict(skin="green", stickers=4, shoe=(.52, .60, .55)), dict(skin="galv0", tone=(.92, .94, .95), stickers=0, spare=0)],
    ("signal_pole", 0): [dict(skin="galv0", stickers=2), dict(skin="galv1", stickers=6, spare=2), dict(skin="green", stickers=3, shoe=(.52, .60, .55))],
    **{("signal_mast", v): [dict(skin="galv0", stickers=2), dict(skin="galv1", stickers=5, spare=2)] for v in range(3)},
    **{("signal_mast_lamp", v): [dict(skin="galv0", stickers=3), dict(skin="galv1", stickers=1, head=1)] for v in range(3)},
    ("signal_cabinet", 0): [dict()], ("signal_cabinet", 1): [dict()], ("signal_cabinet", 2): [dict()],
    ("signal_head_12", 0): [dict(), dict(body="dgreen")], ("signal_head_12bp", 0): [dict()], ("signal_head_8", 0): [dict(), dict(body="dgreen")],
    ("stadium_mast", 0): [dict(skin="galv1", stickers=2)],
    ("signal_head_arrow", 0): [dict()], ("signal_head_arrow", 1): [dict()], ("signal_head_ped", 0): [dict(), dict(body="dgreen")],
}


def build(kind, v, i, lod):
    look = {"id": kind.startswith("lamp"), "seed": 100 + 37 * list(MAKE).index(kind) + 11 * v + i, "h": 9., **LOOKS[kind, v][i]}
    m = Steel(look, lod)
    rf = RF.get(f"{kind}{v}" if kind.startswith("signal_mast") else kind)
    if rf:
        with_rad(m, rf[min(v, len(rf) - 1)])
    MAKE[kind](m, v)
    return m


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for (kind, v), looks in LOOKS.items():
        if len(sys.argv) > 2 and kind not in sys.argv[2:]:
            continue
        for i in range(len(looks)):
            r = []
            for l in (0, 1, 2):
                info = build(kind, v, i, l).save(out / f"{kind}.v{v}.v{i}.l{l}.npz")
                r.append(sum(n for n, _ in info.values()))
                if l == 0:
                    top = {k: n for k, (n, _) in sorted(info.items(), key=lambda t: -t[1][0])[:6]}
            print(kind, v, i, r, top, flush=True)
