"""Wooden utility poles. Every look is another pole: height of its parts, crossarms, insulators, transformers, risers, cable coils, boxes, flyers.
python pole.py <folder> [look ...]   writes <look>.l<k>.npz and <look>.json

What hangs where is fixed by pipeline/wires.py (metres above the ground; x here is minus the game's x, the wires run along y):
  conductors 11.35 at x = 1.05, -.30, -1.05; neutral 9.4 and house drops 8.9 at x = 0; telephone 7.4, 7.12, 6.84, 6.56 at x = -.16."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "cars"))
import sheet
from model import Model
from parts import iso, lathe, rbox, rot, soft, sweep, weld

WOOD, BITS = "pole_wood", "pole_bits"
WIRE, SPOTS = 11.35, (1.05, -.30, -1.05)
TEL = [7.4 - .28 * k for k in range(4)]
ALL = sheet.LOW + sheet.TILE


def up(v):
    """lathe axis X -> up"""
    return np.stack([v[:, 1], v[:, 2], v[:, 0]], 1)


def ring(r, n):
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def smooth(rng, n, amp, m):
    """m full waves at most, closed over n steps"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return sum(amp * rng.normal() / k * np.cos(k * t + rng.uniform(0, 7)) for k in range(1, m + 1))


class Pole(Model):
    tex, bits = sheet, BITS

    def __init__(self, look, lod):
        super().__init__()
        self.k, self.lod = look, lod
        self.rng = np.random.default_rng(look["seed"])      # placing; the same for all levels
        g = np.random.default_rng(look["seed"] + 9)
        self.h = look.get("h", 11.75)
        self.r0, self.r1 = look.get("r", (.152, .108))
        self.lean = np.radians(g.normal(0, look.get("lean", .45), 2))
        self.bow = g.normal(0, .022, 2)
        self.tone = np.array(look.get("tone", (1, 1, 1)), float)

    # ---- shape of the trunk
    def rad(self, z):
        t = np.clip(np.asarray(z, float) / self.h, 0, 1)
        return self.r0 + (self.r1 - self.r0) * t + .010 * np.exp(-np.maximum(z, 0) / .25)

    def axis(self, z):
        """centre at height z: true at the wires, or they would miss their insulators"""
        t = np.clip(np.asarray(z, float) / self.h, 0, 1)
        k = np.clip((7.0 - np.asarray(z, float)) / 7.0, 0, 1)
        return np.stack([-np.tan(self.lean[i]) * 7 * k + self.bow[i] * np.sin(np.pi * np.clip(t * self.h / 7, 0, 1)) for i in (0, 1)], -1)

    def bend(self, v):
        v = v.copy()
        v[:, :2] += self.axis(v[:, 2])
        return v

    # ---- adding
    def fin(self, v, f, deg=40):
        V, F, N = weld(*soft(v, f, deg))
        P = V[F]
        vol = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (P.mean(1) - V.mean(0))).sum()
        return (V, F, N) if vol > 0 else (V, F[:, ::-1], -N)

    def put(self, tag, sw, v, f, deg=40, col=None):
        V, F, N = self.fin(v, f, deg)
        self.add(tag, self.bits, self.bend(V), F, N, self.tex.swatch(sw, len(V)), col)

    def skin(self, tag, area, v, f, uvf, deg=40, col=None, size=None):
        """texture area over a closed part; uvf(V, N) -> 0..1"""
        V, F, N = self.fin(v, f, deg)
        u, w = uvf(V, N)
        self.add(tag, self.bits, self.bend(V), F, N, self.tex.uv(area, u, w), col)

    def seg(self, *n):
        return n[self.lod]

    def spin(self, tag, sw, prof, at, n=(16, 8, 6), axis="z", deg=40, col=None):
        """turned part; profile [(r, along the axis)]"""
        v, f = lathe(prof, self.seg(*n))
        v = up(v) if axis == "z" else np.stack([v[:, 1], v[:, 0], v[:, 2]], 1) if axis == "y" else v
        self.put(tag, sw, v + np.asarray(at, float), f, deg, col)

    def rod(self, tag, sw, path, r, n=(8, 5, 4), col=None, up_=(0, .12, 1)):
        p = np.asarray(path, float)
        if len(p) == 2:
            u = np.array([0, 1., 0]) if abs((p[1] - p[0])[2]) > .9 * np.linalg.norm(p[1] - p[0]) else up_
        else:
            u = up_
        v, f = sweep(p, ring(r, self.seg(*n)), up=u)
        self.put(tag, sw, v, f, 60, col)

    def cable(self, tag, pts, r, sw="cable", n=12):
        """slack wire through points"""
        from scipy.interpolate import CubicSpline
        p = np.asarray(pts, float)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = CubicSpline(t, p)(np.linspace(0, t[-1], self.seg(n, max(4, n // 2), 4)))
        d = np.gradient(q, axis=0)
        u = np.array([.31, .87, .2]) if np.abs(d[:, 2]).max() > .7 * np.linalg.norm(d, axis=1).max() else np.array([.1, .1, 1.])
        v, f = sweep(q, ring(r, self.seg(6, 4, 3)), up=u)
        self.put(tag, sw, v, f, 70)

    def box(self, tag, sw, c, s, bev=.0015, col=None, area=None):
        c, s = np.asarray(c, float), np.asarray(s, float)
        b = min(bev, s.min() * .4) if self.lod == 0 else 0
        from scipy.spatial import ConvexHull
        v = []
        for ax in range(3):
            i, j = (ax + 1) % 3, (ax + 2) % 3
            for sg in (-1, 1):
                for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[ax], p[i], p[j] = sg * s[ax], a_ * (s[i] - b), b_ * (s[j] - b)
                    v.append(p)
        v = np.unique(np.round(v, 6), axis=0)
        F = ConvexHull(v).simplices.copy()
        P = v[F]
        o = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * P.mean(1)).sum(1) < 0
        F[o] = F[o][:, ::-1]
        if area:
            def uvf(V, N):
                q = V - c
                m = np.abs(N).argmax(1)
                a = np.where(m == 0, q[:, 1] / s[1], q[:, 0] / s[0])
                w = np.where(m == 2, q[:, 1] / s[1], q[:, 2] / s[2])
                return a / 2 + .5, w / 2 + .5
            self.skin(tag, area, v + c, F, uvf, 25, col)
        else:
            self.put(tag, sw, v + c, F, 25, col)

    def bolt(self, c, d, r=.010, sw="rusty"):
        """hexagon head on a square washer"""
        if self.lod:
            return
        d = np.asarray(d, float) / np.linalg.norm(d)
        h_ = np.array([0, 0, 1.]) if abs(d[2]) < .9 else np.array([1., 0, 0])
        e = np.cross(h_, d)
        e /= np.linalg.norm(e)
        B = np.stack([d, e, np.cross(d, e)])
        for prof, n in (([(0, .012), (r * .8, .012), (r, .010), (r, .003)], 6), ([(0, .003), (r * 2.3, .003), (r * 2.4, -.001)], 4)):
            v, f = lathe(prof, n)
            self.put("bolt", sw, v @ B + np.asarray(c, float), f, 30)

    # ---- the pole
    def trunk(self):
        n = self.seg(28, 12, 7)
        T = sheet.TILE
        cut = [sheet.LOW + T * i for i in range(7) if sheet.LOW + T * i < self.h - .02]
        dz = self.seg(.38, 1.9, 4)
        zs = np.unique(np.round(np.r_[-.35, 0, .12 if self.lod == 0 else 0, sheet.LOW, cut, self.h, np.arange(.5, self.h, dz) if self.lod < 2 else 5.0], 4))
        keep = [z for z in zs if z in np.round(np.r_[-.35, 0, cut, self.h], 4) or np.abs(np.r_[cut, self.h] - z).min() > .08]
        zs = np.array(keep)
        a = np.linspace(0, 2 * np.pi, n + 1)
        g = np.random.default_rng(self.k["seed"] + 5)
        lump = [(m, g.normal(0, .0030), g.uniform(0, 7), g.uniform(-.35, .35)) for m in (2, 3, 4, 5, 7)]
        tw = g.uniform(-.045, .045)

        def surf(z):
            r = self.rad(z) + sum(k * np.cos(m * a + p + w * z) for m, k, p, w in lump) * (1 if self.lod == 0 else 0)
            return np.stack([r * np.cos(a), r * np.sin(a), np.full(n + 1, z)], 1)
        top = self.h
        bands = [(-.35, cut[0], 0)] + [(z0, min(z0 + T, top), 1) for z0 in cut]
        for z0, z1, tile in bands:
            z = zs[(zs >= z0 - 1e-6) & (zs <= z1 + 1e-6)]
            V = np.concatenate([surf(q) for q in z])
            m = len(z)
            i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
            A = (i * (n + 1) + j).ravel()
            F = np.concatenate([np.stack([A, A + 1, A + n + 2], 1), np.stack([A, A + n + 2, A + n + 1], 1)])
            N = np.tile(np.stack([np.cos(a), np.sin(a), np.full(n + 1, .004)], 1), (m, 1))
            zz = np.repeat(z, n + 1)
            u = np.tile(a / (2 * np.pi), m) + self.k.get("turn", 0) + tw * zz
            v = (np.maximum(zz, 0) + .004) / ALL if not tile else (sheet.LOW + .002 + (zz - z0) * (1 - .004 / T)) / ALL
            # greyer and paler where the sun and rain have worked longest, darker under the arms
            c = self.tone * (1 + .05 * np.sin(zz * 1.7 + self.k["seed"]))[:, None]
            c = c * (1 - .28 * np.clip(1 - zz / .5, 0, 1) ** 2 * self.k.get("wetfoot", 1))[:, None]
            self.add("trunk", WOOD, self.bend(V), F, N, np.stack([u, v], 1), np.clip(c, 0, 1))
        # sawn top, a little roof
        rim_ = surf(top)[:-1]
        slope = np.array([0, .16 if self.k.get("roof", 1) else 0])
        rim_[:, 2] += rim_[:, :2] @ slope - .0
        c = np.array([[0, 0, top + (.012 if self.lod == 0 else 0)]])
        V = np.concatenate([c, rim_])
        i = np.arange(1, n + 1)
        F = np.stack([np.zeros(n, int), i, np.roll(i, -1)], 1)
        q = V[:, :2] / self.rad(top) / 2.3 + .5
        self.add("top", self.bits, self.bend(V), F, np.tile(np.array([0, -.15, 1]) / 1.011, (len(V), 1)), self.tex.uv("endwood", q[:, 0], q[:, 1]), self.tone * .8)
        if self.k.get("cap"):
            r = self.rad(top) + .006
            self.spin("cap", "alu", [(0, .035), (r * .6, .028), (r, .012), (r + .001, -.05), (r - .003, -.05)], (0, 0, top + .006), (18, 8, 6))

    def foot(self):
        """where it leaves the sidewalk: tar, dirt and a worn patch round it"""
        if self.lod == 2:
            return
        n = self.seg(30, 12, 0)
        a = np.linspace(0, 2 * np.pi, n + 1)
        g = np.random.default_rng(self.k["seed"] + 3)
        R = .235 + sum(g.normal(0, .010) * np.cos(m * a + g.uniform(0, 7)) for m in (2, 3, 5, 8)) + .01
        ax = self.axis(0.)
        prof = ((.0, .026), (.02, .017), (.55, .010), (1., -.006))
        r = float(self.rad(0)) - .004
        V = np.array([[((r + (R[i] - r) * s) * np.cos(t), (r + (R[i] - r) * s) * np.sin(t), z) for s, z in prof] for i, t in enumerate(a)]).reshape(-1, 3)
        m = len(prof)
        i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
        A = (i * m + j).ravel()
        F = np.concatenate([np.stack([A, A + 1, A + m + 1], 1), np.stack([A, A + m + 1, A + m], 1)])
        V, F, N = weld(*soft(V, F, 70))
        if np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2].sum() < 0:
            F, N = F[:, ::-1], -N
        q = V[:, :2] / .56 + .5
        d = np.hypot(V[:, 0], V[:, 1])
        self.add("foot", self.bits, V + [*ax, 0], F, N, self.tex.uv("grout", q[:, 0], q[:, 1]), np.clip(.45 + (d - r) * 6, 0, 1)[:, None] * np.ones(3))

    def plank(self, c, half, tag="arm", sag=0., dirt=1.):
        """crossarm along x: weathered timber with its grain along the arm"""
        c = np.asarray(c, float)
        L, D, H = half
        b = .006
        sec = [(-D + b, -H), (D - b, -H), (D, -H + b), (D, H - b), (D - b, H), (-D + b, H), (-D, H - b), (-D, -H + b)] if self.lod < 2 else [(-D, -H), (D, -H), (D, H), (-D, H)]
        sec = np.array(sec)
        n = len(sec)
        x = np.linspace(-L, L, self.seg(9, 3, 2))
        x = np.unique(np.round(np.r_[x, min(L, -L + sheet.TILE)], 4))
        g = np.random.default_rng(self.k["seed"] + int(c[2] * 31) + int(c[1] * 77))
        tw, u0 = g.normal(0, .012), g.uniform(0, .5)
        per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(sec, -1, 0) - sec, axis=1))]
        for x0, x1, k in ((-L, -L + sheet.TILE, 0), (-L + sheet.TILE, L, 1)):
            xs = x[(x >= x0 - 1e-6) & (x <= x1 + 1e-6)]
            if len(xs) < 2:  # shorter than one tile
                continue
            for e in range(n):
                p, q = sec[e], sec[(e + 1) % n]
                V, Q = [], []
                for X in xs:
                    t = tw * X / L
                    for s_, w in ((p, per[e]), (q, per[e + 1])):
                        V.append((X, s_[0] - s_[1] * t, s_[1] + s_[0] * t - sag * (X / L) ** 2))
                        Q.append((u0 + w / .9, (sheet.LOW + .003 + (X - x0) * (1 - .006 / sheet.TILE)) / ALL))
                V, Q = np.array(V) + c, np.array(Q)
                i = np.arange(len(xs) - 1) * 2
                F = np.concatenate([np.stack([i, i + 2, i + 3], 1), np.stack([i, i + 3, i + 1], 1)])
                nn = np.array([0, q[1] - p[1], -(q[0] - p[0])])
                nn = nn / np.linalg.norm(nn)
                P = V[F]
                if (np.cross(P[0, 1] - P[0, 0], P[0, 2] - P[0, 0]) * nn).sum() < 0:
                    F = F[:, ::-1]
                shade = 1.0 if nn[2] > .5 else .62 if nn[2] < -.5 else .84
                self.add(tag, WOOD, self.bend(V), F, np.tile(nn, (len(V), 1)), Q, np.clip(self.tone * 1.05 * shade * dirt, 0, 1))
        for sg in (-1, 1):
            t = tw * sg
            V = np.stack([np.full(n, sg * L), sec[:, 0] - sec[:, 1] * t, sec[:, 1] + sec[:, 0] * t - sag], 1) + c
            F = np.array([[0, i, i + 1] for i in range(1, n - 1)])
            if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])[0] * sg < 0:
                F = F[:, ::-1]
            self.add(tag, self.bits, self.bend(V), F, np.tile([sg, 0, 0.], (n, 1)), self.tex.uv("endwood", sec[:, 0] / .13 + .5, sec[:, 1] / .13 + .5), self.tone * .8)

    def insulator(self, x, y, z0, kind):
        """stands on the arm at z0 and holds the conductor at WIRE"""
        top = WIRE - .006
        h = top - z0
        if kind == "pin":
            p = [(0, h), (.021, h - .002), (.024, h - .010), (.017, h - .019), (.017, h - .026), (.030, h - .034), (.047, h - .058), (.050, h - .070), (.044, h - .071), (.030, h - .062), (.028, h - .075), (.038, h - .098), (.036, h - .104), (.014, h - .092), (.0, h - .092)]
            if self.lod:
                p = [p[0], p[2], p[4], p[7], p[8], p[11], p[13]]
            self.spin("insulator", self.k.get("glaze", "brown"), p, (x, y, z0), (18, 7, 5), deg=50)
            self.rod("pin", "rusty", [(x, y, z0 - .002), (x, y, z0 + h - .09)], .0085)
        elif kind == "post":  # a tall ribbed one
            p, z = [(0, h), (.016, h), (.024, h - .014)], h - .026
            while z > .035:
                p += [(.024, z), (.042, z - .010), (.043, z - .015), (.024, z - .018)]
                z -= .030
            p += [(.024, .02), (.030, .018), (.030, 0), (0, 0)]
            if self.lod:
                p = [(0, h), (.024, h), (.036, h * .6), (.036, .02), (.03, 0)]
            self.spin("insulator", self.k.get("glaze", "sky"), p, (x, y, z0), (16, 7, 5), deg=50)
        if self.lod == 0 and kind in ("pin", "post"):  # tie wire round the conductor
            for s in (-1, 1):
                self.rod("tie", "alu", [(x - .010, y + s * .018, WIRE - .010), (x + .010, y + s * .050, WIRE + .006), (x - .008, y + s * .085, WIRE - .006)], .0028, up_=(.3, .2, 1))

    def strain(self, x, y, s, r=.030, L=.34):
        """dead end: an insulator lying along the conductor, s = -1 or 1 the way it goes"""
        if self.lod == 2:
            return
        k, p = self.seg(8, 3, 2), []
        p += [(0, 0), (.012, .001), (.012, .03)]
        for i in range(k):
            u = .05 + i * (L - .10) / max(k - 1, 1)
            p += [(.013, u - .008), (r if i % 2 else r * 1.35, u), (.013, u + .008)]
        p += [(.012, L - .03), (.012, L), (0, L)]
        v, f = lathe(p, self.seg(14, 7, 5))
        v = np.stack([v[:, 1], v[:, 0] * s, v[:, 2]], 1) + [x, y, WIRE - .012]
        self.put("insulator", self.k.get("glaze", "polymer"), v, f, 50)

    def arms(self):
        k = self.k
        half = (1.22, .045, .058)
        style = k.get("arm", "single")
        zt = WIRE - (.135 if k.get("ins", "pin") == "pin" else .22)  # top of the arm
        z = zt - half[2]
        r = float(self.rad(z))
        side = k.get("side", -1)
        ys = [side * (r + half[1] - .008)] if style == "single" else [-(r + half[1] - .008), r + half[1] - .008]
        for y in ys:
            self.plank((0, y, z), half, sag=.004)
            s = np.sign(y)
            self.bolt((0, y + s * half[1], z), (0, s, 0), .012)
            # flat braces down to the pole
            for sx in (-1, 1):
                a, b = np.array([sx * .62, y + s * (half[1] + .003), z - .02]), np.array([sx * .02, s * (float(self.rad(z - .56)) + .004), z - .56])
                if self.lod < 2:
                    d = b - a
                    v, f = sweep(np.stack([a, a + d * .5, b]), [(-.003, -.016), (.003, -.016), (.003, .016), (-.003, .016)], up=np.cross(d, [0, 1., 0]))
                    self.put("brace", "zinc", v, f, 30, (.75, .73, .70))
                self.bolt(a + [0, s * .003, 0], (0, s, 0), .008)
            self.bolt((0, s * (float(self.rad(z - .56)) + .008), z - .56), (0, s, 0), .009)
        ins = k.get("ins", "pin")
        if style == "double":
            for x in SPOTS:
                if ins == "strain":
                    for y in ys:
                        self.strain(x, y + np.sign(y) * half[1], np.sign(y))
                    self.cable("jumper", [(x, ys[0] - .40, WIRE - .012), (x + .03, ys[0] - .22, WIRE - .13), (x + .05, 0, WIRE - .10 if abs(x) > .2 else WIRE + .1), (x + .03, ys[1] + .22, WIRE - .13), (x, ys[1] + .40, WIRE - .012)], .0055, "copper", 14)
                else:
                    self.insulator(x, ys[0], zt, ins)
                    self.insulator(x, ys[1], zt, ins)
            for x in (-.9, .9):  # spacer bolts
                self.rod("spacer", "rusty", [(x, ys[0], z), (x, ys[1], z)], .008)
        else:
            for x in SPOTS:
                self.insulator(x, ys[0], zt, ins)
            if k.get("spare"):
                self.insulator(.45, ys[0], zt, ins)
        self.zarm, self.yarm = z, ys[0]
        if k.get("arm2"):  # a second, older arm lower down with nothing much on it
            z2 = k["arm2"]
            y = -ys[0] / abs(ys[0]) * (float(self.rad(z2)) + .038)
            self.plank((k.get("off2", 0), y, z2), (k.get("len2", .75), .040, .050), sag=.008)
            for x in (-.6, -.3, .3, .6):
                if self.rng.random() < .7:
                    self.spin("insulator", ["brown", "glass", "white"][int(self.rng.integers(3))], [(0, .115), (.022, .112), (.026, .098), (.018, .088), (.034, .062), (.030, .030), (.010, .028)], (x + k.get("off2", 0), y, z2 + .05), (12, 6, 4), deg=50)
            s = np.sign(y)
            for sx in (-1, 1):
                self.rod("brace", "rusty", [(k.get("off2", 0) + sx * .42, y + s * .044, z2 - .02), (sx * .02, s * (float(self.rad(z2 - .4)) + .006), z2 - .40)], .008)

    def rack(self):
        """clevises with spools for the neutral and the drops"""
        for z in (9.4, 8.9):
            r = float(self.rad(z))
            for s in (-1, 1):
                self.spin("spool", "white" if z > 9 else self.k.get("glaze2", "brown"), [(0, .040), (.026, .038), (.034, .024), (.022, .006), (.022, -.006), (.034, -.024), (.026, -.038), (0, -.040)], (0, s * (r + .055), z), (14, 6, 5), deg=50)
                if self.lod < 2:
                    for dz in (-.048, .048):
                        self.box("clevis", "zinc", (0, s * (r + .038), z + dz), (.016, .044, .003), col=(.8, .8, .78))
                self.bolt((0, s * (r + .092), z), (0, s, 0), .007)
        if self.lod < 2:
            self.box("clevis", "rusty", (0, 0, 9.15), (.012, float(self.rad(9.15)) + .010, .30))

    def telecom(self):
        k = self.k
        for i, z in enumerate(TEL):
            r = float(self.rad(z))
            if self.lod < 2:
                self.rod("telbolt", "zinc", [(-r + .02, 0, z + .035), (-.205, 0, z + .035)], .008)
                self.box("telclamp", "zinc", (-.172, 0, z + .012), (.006, .055, .034), col=(.8, .8, .8))
                self.bolt((-.180, -.035, z + .018), (-1, 0, 0), .007, "zinc")
                self.bolt((-.180, .035, z + .018), (-1, 0, 0), .007, "zinc")
        g = np.random.default_rng(k["seed"] + 21)
        for (i, s, y0, L) in k.get("closures", []):  # splices hang under the cable
            z = TEL[i] - .075 - .030 * y0
            p = [(0, 0), (.030, .004), (.042, .03), (.062, .06), (.066, .075), (.066, L - .075), (.062, L - .06), (.042, L - .03), (.030, L - .004), (0, L)]
            v, f = lathe(p, self.seg(16, 8, 5))
            v = np.stack([v[:, 1], v[:, 0] * s, v[:, 2]], 1) + [-.17, s * y0, z]
            self.put("closure", "black", v, f, 40)
            if self.lod == 0:
                for q in (.12, L - .12):
                    self.box("closure", "zinc", (-.17, s * (y0 + q), z + .055), (.004, .010, .045))
        if k.get("coil"):  # spare fibre, wound on a frame and tied to the pole
            zc, s = k["coil"]
            y = s * (float(self.rad(zc)) + .035)
            t = np.linspace(0, 2 * np.pi * self.seg(4, 2, 1), self.seg(80, 24, 8))
            R = .21 + .012 * np.sin(t * .37 + 1)
            q = np.stack([R * np.sin(t) * (1 - .30 * np.cos(t)), y + .010 * np.sin(t * .83), zc - .02 + (R + .08) * np.cos(t)], 1)
            v, f = sweep(q, ring(.0085, self.seg(6, 4, 3)), up=(0, 1, 0))
            self.put("coil", "cable", v, f, 70)
            if self.lod == 0:
                for a in (.6, 2.5, 3.8, 5.6):
                    self.box("coil", "white", (.21 * np.sin(a) * (1 - .3 * np.cos(a)), y, zc - .02 + .29 * np.cos(a)), (.020, .014, .006))
        # drop wires leaving through rings, and a tangle between the cables
        if self.lod < 2:
            for _ in range(k.get("tangle", 2)):
                i, j = g.choice(4, 2, replace=False)
                y0, y1 = g.uniform(-.5, -.1), g.uniform(.1, .6)
                self.cable("tangle", [(-.17, y0, TEL[i] - .02), (-.20 - g.uniform(0, .05), g.uniform(-.1, .1), min(TEL[i], TEL[j]) - g.uniform(.12, .35)), (-.17, y1, TEL[j] - .02)], .0055, n=12)
        for (z, s, w, h, d, sw) in k.get("boxes", []):
            r = float(self.rad(z))
            self.box("cabinet", sw, (0, s * (r + d + .012), z), (w, d, h), .006, area="pvc" if sw == "grey" else "galv" if sw == "galv" else None)
            if self.lod == 0:
                self.box("cabinet", "zinc", (0, s * (r + .010), z + h * .6), (w * .5, .012, .014))
                self.box("cabinet", "zinc", (0, s * (r + .010), z - h * .6), (w * .5, .012, .014))
                self.box("cabinet", sw if sw not in ("galv",) else "zinc", (0, s * (r + d * 2 + .012), z), (w * .94, .003, h * .95), .002)
                self.box("cabinet", "zinc", (w * .75, s * (r + d * 2 + .018), z), (.010, .006, .020))
                self.cable("tangle", [(-.03, s * (r + d), z + h), (-.10, s * (r + d * .6), z + h + .18), (-.17, .04 * s, min(TEL, key=lambda q: abs(q - z - h - .5)) - .02)], .007)

    def transformer(self, ang, z, r=.245, h=.80, cans=1):
        """grey oil can on a bracket at angle `ang` (0 = +x)"""
        a = np.radians(ang)
        d = np.array([np.cos(a), np.sin(a), 0])
        rp = float(self.rad(z + h / 2))
        c = d * (rp + .065 + r) + [0, 0, z]
        prof = [(0, 0), (r * .90, 0), (r * .93, .008), (r * .93, .03), (r, .038), (r, h * .16), (r + .008, h * .165), (r + .008, h * .175), (r, h * .18), (r, h - .04), (r + .012, h - .036), (r + .014, h - .012), (r + .006, h), (r * .6, h + .035), (0, h + .045)]
        if self.lod:
            prof = [prof[1], prof[4], prof[9], prof[11], prof[13], prof[14]]
        v, f = lathe(prof[::-1], self.seg(36, 14, 8))
        v = up(v) + c
        ph = self.rng.uniform(0, 1)

        n = self.seg(36, 14, 8)
        V, F, N = soft(v, f, 40)
        P = V[F]
        q = P.mean(1) - c - [0, 0, h / 2]
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * q).sum() < 0:
            F, N = F[:, ::-1], -N
        u = (np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]) - a) / (2 * np.pi) + .5
        tri = u[F]
        lo = tri.min(1, keepdims=True)
        tri = np.where(tri - lo > .5, tri - 1, tri)
        u2 = np.empty(len(V))
        u2[F.ravel()] = tri.ravel()
        u2 = np.clip(u2, 0, 1)
        V, F, N, U = weld(V, F, N, np.stack([u2, np.clip((V[:, 2] - z) / (h + .05), 0, 1)], 1))
        self.add("can", self.bits, self.bend(V), F, N, self.tex.uv("can", U[:, 0], U[:, 1]), self.k.get("cancol", (.80, .81, .82)))
        side = np.array([-d[1], d[0], 0])
        if self.lod < 2:
            for zz in (h * .22, h * .78):
                self.boxat("canlug", "zinc", d * (rp + .035) + [0, 0, z + zz], d, (.040, .05, .035))
                self.bolt(d * (rp + .012) + side * .03 + [0, 0, z + zz + .05], d, .010)
        for sx in (-1, 1) if cans < 3 else (0,):  # high-voltage bushings on the lid
            b = c + side * sx * r * .45 + d * .02 + [0, 0, h + .03]
            p, zz = [(0, .27), (.011, .27), (.012, .24), (.022, .235)], .215
            while zz > .03:
                p += [(.024, zz), (.044, zz - .013), (.045, zz - .018), (.024, zz - .020)]
                zz -= .038
            p += [(.030, .012), (.036, 0)]
            if self.lod:
                p = [(0, .27), (.022, .235), (.036, .12), (.036, 0)]
            self.spin("bushing", self.k.get("glaze", "brown"), p, b, (14, 6, 4), deg=50)
            if self.lod < 2:
                x = min(SPOTS, key=lambda q: abs(q - b[0] - .3 * sx))
                e = np.array([x, self.yarm, self.zarm - .10])
                self.cable("jumper", [b + [0, 0, .265], b + [0, 0, .36], (b + [0, 0, .5]) * .4 + e * .6 + [0, 0, .05], e], .0055, "copper", 12)
        for i in (-1, 0, 1):  # low side
            b = c + (side * i * .5 + d * .866 * np.sqrt(1 - (i * .5) ** 2) * 0 - d * .0) * r + side * i * .02 + np.array([0, 0, h * .74])
            o = side * i * .55 + (d if cans < 2 else d) * -.0
            q = c + (side * i * .35 + np.array([0, 0, 0]) + d * np.sqrt(1 - (i * .35) ** 2)) * r + [0, 0, h * .72]
            n_ = (q - c) * [1, 1, 0]
            n_ /= np.linalg.norm(n_)
            if self.lod == 0:
                self.rod("lowbush", self.k.get("glaze", "brown"), [q - n_ * .01, q + n_ * .05], .020)
                self.rod("lowbush", "zinc", [q + n_ * .05, q + n_ * .085], .008)
            if self.lod < 2:
                t = np.array([.03 * i, .05 * i, 9.02 + .06 * i])
                self.cable("lowlead", [q + n_ * .08, q + n_ * .12 + [0, 0, -.16], (q + n_ * .05) * .6 + t * .4 + [0, 0, -.42], t + side * (.13 + .02 * i), t], .010, n=24)

    def boxat(self, tag, sw, c, d, s):
        """box whose first axis points along d (level)"""
        n0 = len(self.out)
        self.box(tag, sw, (0, 0, 0), s)
        e = np.array([d[0], d[1], 0]) / np.hypot(d[0], d[1])
        M = np.array([e, [-e[1], e[0], 0], [0, 0, 1.]])
        for i in range(n0, len(self.out)):
            t = self.out[i]
            V = (t[2] - np.c_[self.axis(t[2][:, 2]), np.zeros(len(t[2]))]) @ M + c
            V = self.bend(V)
            self.out[i] = (t[0], t[1], V, t[3], t[4] @ M, *t[5:])

    def cutouts(self, n):
        """fuses under the arm"""
        for i in range(n):
            x = (-.62, .62, -.42)[i]
            y, z = self.yarm + np.sign(self.yarm) * .075, self.zarm - .16
            if self.lod == 2:
                continue
            p, u = [(0, .17), (.014, .17)], .15
            while u > -.13:
                p += [(.015, u), (.030, u - .010), (.015, u - .014)]
                u -= .028
            p += [(.014, -.15), (0, -.15)]
            v, f = lathe(p if self.lod == 0 else [(0, .17), (.024, .15), (.024, -.14), (0, -.15)], self.seg(12, 6, 4))
            v = rot(up(v), "x", 18 * np.sign(self.yarm)) + [x, y, z]
            self.put("cutout", self.k.get("glaze", "sky"), v, f, 50)
            s = np.sign(self.yarm)
            self.rod("cutout", "fiber", [(x, y + s * .115, z + .10), (x, y + s * .015 + s * .13, z - .19)], .011)
            self.box("cutout", "zinc", (x, y + s * .055, z + .145), (.012, .065, .005))
            self.box("cutout", "zinc", (x, y + s * .075, z - .150), (.012, .065, .005))
            self.box("cutout", "zinc", (x, y - s * .045, z), (.014, .035, .006))

    def riser(self, ang, r, top, kind, off=None):
        """pipe up the pole, strapped every so often"""
        a = np.radians(ang)
        d = np.array([np.cos(a), np.sin(a)])
        z = np.unique(np.r_[-.12, np.arange(.5, top, self.seg(1.2, 3, 6)), top])
        off = off if off is not None else (.004 if r < .03 else .03)
        R = self.rad(z) + r + off
        p = np.stack([d[0] * R, d[1] * R, z], 1)
        n = self.seg(12, 7, 4)
        sec = ring(r, n)
        v, f = sweep(p, sec, up=(d[1], -d[0], 0))
        V, F, N = self.fin(v, f, 60)
        area = {"pvc": "pvc", "steel": "galv", "rust": "rust"}[kind]
        L = .5
        # tile the area up the pipe
        t = V[F].mean(1)[:, 2]
        k = np.floor(t / L)
        P, Nn = V[F].reshape(-1, 3), N[F].reshape(-1, 3)
        c = np.stack([np.interp(P[:, 2], z, p[:, 0]), np.interp(P[:, 2], z, p[:, 1])], 1)
        u = np.arctan2(P[:, 1] - c[:, 1], P[:, 0] - c[:, 0]) / (2 * np.pi) % 1
        w = (P[:, 2] + .2) / (top + .4)
        V, F, N, q = weld(P, np.arange(len(P)).reshape(-1, 3), Nn, np.stack([np.abs(u * 2 - 1) * .3 + .1 + .5 * ((ang * 7) % 1), w], 1))
        g = np.clip(.62 + .38 * np.clip(V[:, 2] / .5, 0, 1), 0, 1)[:, None] * np.ones(3)
        self.add("riser", self.bits, self.bend(V), F, N, self.tex.uv(area, q[:, 0], q[:, 1]), g)
        if self.lod == 0:
            for zz in np.arange(.55, top - .1, 1.45):
                rr = float(self.rad(zz)) + off + r
                b = np.linspace(-np.pi / 2 - .2, np.pi / 2 + .2, 9)
                e = np.array([-d[1], d[0]])
                q = np.stack([d[0] * (rr + (r + .002) * np.cos(b)) + e[0] * (r + .002) * np.sin(b), d[1] * (rr + (r + .002) * np.cos(b)) + e[1] * (r + .002) * np.sin(b), np.full(9, zz)], 1)
                q = np.concatenate([[q[0] + np.r_[-d * (r + off) - e * .018, 0]], [q[0] + np.r_[-d * (r + off), 0]], q, [q[-1] + np.r_[-d * (r + off), 0]], [q[-1] + np.r_[-d * (r + off) + e * .018, 0]]])
                v, f = sweep(q, [(-.0012, -.011), (.0012, -.011), (.0012, .011), (-.0012, .011)], up=(0, 0, 1))
                self.put("strap", "zinc" if kind != "rust" else "rusty", v, f, 40, (.85, .85, .83))
        if self.lod < 2:  # cables come out at the top and join what they feed
            e = np.r_[d * (float(self.rad(top)) + off + r), top]
            t = np.array([-.17, .08, min(TEL, key=lambda q: abs(q - top - .3))]) if top < 7.6 else np.array([0, .05, 9.3])
            self.cable("riserlead", [e + [0, 0, -.1], e + [0, 0, .10], (e + t) / 2 + np.r_[d * .06, .14], t], min(r * .55, .016), n=12)
            self.spin("riserhead", "black", [(0, .03), (r * .8, .028), (r + .006, .012), (r + .006, -.05), (r, -.05)], e, (12, 6, 4))

    def ground(self, ang, top=8.8):
        """earth wire under a wooden or plastic strip"""
        if self.lod == 2:
            return
        a = np.radians(ang)
        d, e = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        z = np.r_[-.05, np.arange(.6, top, self.seg(1.2, 3, 6)), top]
        R = self.rad(z) + .001
        w, t = .016, .011
        sec = [(-w, -.004), (w, -.004), (w, t * .5), (w * .6, t), (-w * .6, t), (-w, t * .5)]
        v, f = sweep(np.stack([d[0] * R, d[1] * R, z], 1), [(p, q) for p, q in sec], up=np.r_[d, 0])
        self.put("earth", self.k.get("earth", "fiber"), v, f, 40, (.62, .58, .52))
        if self.lod == 0:
            for zz in np.arange(.4, top, .85):
                r = float(self.rad(zz)) + t + .002
                self.boxat("earth", "rusty", np.r_[d * r, zz], d, (.0015, .020, .0025))

    def steps(self, z0, z1):
        if self.lod == 2:
            return
        for i, z in enumerate(np.arange(z0, z1, .42)):
            s = 1 if i % 2 else -1
            r = float(self.rad(z))
            q = [(s * (r - .03), 0, z), (s * (r + .125), 0, z + .004), (s * (r + .140), 0, z + .012), (s * (r + .143), 0, z + .035)]
            y = (.09 if s > 0 else -.05)
            v, f = sweep(np.array(q) + [0, y, 0] if self.lod == 0 else np.array([q[0], q[2]]) + [0, y, 0], ring(.0085, self.seg(7, 4, 3)), up=(0, 1, 0))
            self.put("step", "zinc" if self.k["seed"] % 2 else "rusty", v, f, 60, (.8, .78, .75))

    # ---- things nailed and stapled to it
    def card(self, tag, area, u0, u1, v0, v1, z, ang, w, h, tilt=0., lift=.0016, curl=0., seed=0):
        """flat thing bent round the pole; ang = where its middle is; curl = metres the free corners stand off"""
        nx, nz = (8, 5) if self.lod == 0 else (3, 1)
        a, b = np.meshgrid(np.linspace(-.5, .5, nx + 1), np.linspace(-.5, .5, nz + 1))
        x, y = a * w, b * h
        X, Y = x * np.cos(tilt) - y * np.sin(tilt), x * np.sin(tilt) + y * np.cos(tilt)
        zz = z + Y
        r = self.rad(zz) + lift
        g = np.random.default_rng(seed)
        c = g.uniform(0, 1, 4)
        cor = c[0] * np.clip(a + b - .55, 0, 1) + c[1] * np.clip(-a + b - .55, 0, 1) + c[2] * np.clip(a - b - .5, 0, 1) + c[3] * np.clip(-a - b - .5, 0, 1)
        r = r + curl * (cor / .45) ** 1.5 + (.0012 * np.sin(a * 9 + c[0] * 6) * np.sin(b * 7 + c[1] * 6) if self.lod == 0 else 0)
        th = np.radians(ang) + X / (self.rad(zz) + lift)
        P = np.stack([r * np.cos(th), r * np.sin(th), zz], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij")
        A = (i * (nx + 1) + j).ravel()
        F = np.concatenate([np.stack([A, A + 1, A + nx + 2], 1), np.stack([A, A + nx + 2, A + nx + 1], 1)])
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        N = np.zeros_like(P)
        for k in range(3):
            np.add.at(N, F[:, k], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        q = self.tex.uv(area, u0 + (a.ravel() + .5) * (u1 - u0), v0 + (b.ravel() + .5) * (v1 - v0))
        self.add(tag, self.bits, self.bend(P), F, N, q)
        if curl > .004 and self.lod == 0:  # the back shows where it has come loose
            self.add(tag, self.bits, self.bend(P - N * .0004), F[:, ::-1], -N, self.tex.swatch("white", len(P)), (.8, .78, .74))

    def papers(self):
        if self.lod == 2:
            return
        g = np.random.default_rng(self.k["seed"] + 77)
        n = self.k.get("papers", 3)
        used, sheets = [], g.permutation(16)
        for i in range(n):
            j = int(sheets[i % 16])
            for _ in range(20):
                ang, z = self.k.get("face", -90) + g.normal(0, 75), float(np.clip(g.normal(1.50, .20), 1.05, 2.0))
                if all(abs((ang - p + 180) % 360 - 180) > 62 or abs(z - q) > .23 for p, q in used) or g.random() < .06:
                    break
            used.append((ang, z))
            w, h = (.216, .279) if g.random() < .75 else (.14, .216)
            x, y = (j % 4) / 4, 1 - (j // 4 + 1) / 4
            part = 1.0 if g.random() < .7 else float(g.uniform(.3, .75))  # torn off from below
            m = .002
            self.card("paper", "flyers", x + m, x + .25 - m, y + (1 - part) * .25 + m, y + .25 - m, z + (1 - part) * h / 2, ang, w, h * part, g.normal(0, .06), .0016 + .0007 * i, float(g.choice([.0, .006, .016, .030])), int(g.integers(1 << 20)))

    def plates(self):
        k = self.k
        f = k.get("face", -90)
        if self.lod == 2:
            return
        self.card("tag", "tag" if k["seed"] % 3 else "tag2", 0, 1, 0, 1, k.get("tagz", 2.25), f + 12, .050, .265, .01, .003)
        self.card("tag", "plate", 0, 1, 0, 1, 1.86, f - 48, .062, .040, .02, .003)
        self.card("tag", "volts", 0, 1, 0, 1, 7.95, f, .075, .40, .0, .003)
        if k.get("band"):
            for i in range(3):
                for a in (0, 120, 240):
                    self.card("band", "band", 0, 1, 0, 1, .75 + i * .22, a, 2.08 * np.pi * (float(self.rad(.75 + i * .22)) + .002) / 3, .10, 0, .002)

    def build(self):
        k = self.k
        self.trunk(); self.foot(); self.arms(); self.rack(); self.telecom()
        for t in k.get("cans", []):
            self.transformer(*t, cans=len(k["cans"]))
        if k.get("fuses"):
            self.cutouts(k["fuses"])
        for r in k.get("risers", []):
            self.riser(*r)
        if k.get("earthwire") is not None:
            self.ground(k["earthwire"])
        if k.get("steps"):
            self.steps(*k["steps"])
        self.papers(); self.plates()
        return self


GREY, CREOSOTE, PALE, GREEN, RED = (1, 1, 1), (.60, .50, .43), (1, .97, .90), (.84, .87, .72), (.92, .76, .62)
LOOKS = {  # v0: plain; v1: with transformers. seeds only move small things
    "v0.v0": dict(seed=11, tone=GREY, papers=5, risers=[(200, .030, 6.3, "pvc")], earthwire=120, closures=[(0, 1, .35, .52)], coil=(6.05, -1), spare=1),
    "v0.v1": dict(seed=12, tone=CREOSOTE, arm="double", ins="pin", papers=2, risers=[(25, .055, 6.9, "steel"), (62, .024, 6.2, "pvc")], steps=(2.7, 10.6), boxes=[(5.6, 1, .16, .24, .075, "grey")], glaze="brown"),
    "v0.v2": dict(seed=13, tone=PALE, ins="post", glaze="sky", papers=7, earthwire=30, arm2=10.35, closures=[(1, -1, .40, .46)], band=1),
    "v0.v3": dict(seed=14, tone=RED, side=1, h=11.6, papers=1, risers=[(150, .040, 7.0, "rust")], boxes=[(4.7, -1, .19, .34, .10, "galv"), (6.05, 1, .11, .15, .05, "black")], coil=(5.5, 1), lean=.9),
    "v0.v4": dict(seed=15, tone=GREEN, arm="double", ins="strain", glaze="polymer", papers=3, earthwire=200, risers=[(-30, .030, 6.4, "pvc"), (-62, .030, 6.4, "pvc")], cap=1, closures=[(0, 1, .5, .5), (2, -1, .35, .4)], h=11.9),
    "v0.v5": dict(seed=16, tone=(.80, .74, .68), ins="pin", glaze="white", papers=4, arm2=10.2, off2=.35, len2=.62, steps=(3.0, 9.0), tangle=4, r=(.140, .098), lean=.8),
    "v0.v6": dict(seed=17, tone=(.70, .62, .55), ins="pin", glaze="glass", side=1, papers=6, risers=[(170, .060, 3.0, "steel"), (205, .030, 6.8, "pvc"), (232, .018, 6.8, "pvc")], fuses=1, tangle=3, r=(.165, .115)),
    "v1.v0": dict(seed=21, tone=GREY, papers=4, cans=[(0, 9.62)], fuses=1, earthwire=100, risers=[(210, .030, 6.3, "pvc")], coil=(6.0, -1)),
    "v1.v1": dict(seed=22, tone=CREOSOTE, arm="double", papers=2, cans=[(0, 9.60, .225, .72), (180, 9.60, .225, .72), (-90, 9.66, .225, .72)], fuses=3, steps=(2.7, 9.0), risers=[(120, .055, 8.6, "steel")], glaze="brown", r=(.170, .122)),
    "v1.v2": dict(seed=23, tone=PALE, ins="post", glaze="sky", papers=3, cans=[(180, 9.55, .27, .92)], cancol=(.62, .68, .63), fuses=2, earthwire=60, boxes=[(5.4, 1, .17, .26, .08, "grey")], closures=[(0, -1, .4, .5)]),
}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or LOOKS:
        r = []
        for l in (0, 1, 2):
            m = Pole(LOOKS[name], l).build()
            info = m.save(out / f"{name}.l{l}.npz")
            r.append(sum(n for n, _ in info.values()))
            if l == 0:
                parts_ = {k: n for k, (n, _) in sorted(info.items(), key=lambda t: -t[1][0])}
        print(name, r, parts_, flush=True)
