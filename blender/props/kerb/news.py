"""Boxes for papers. v0: the green row of eight on two posts, with an advertisement on its back. v1: loose boxes side by side, folded from sheet metal, each with its
door, the paper behind the pane, slot or no slot, card, hinges, dents, and a chain round a pole or through its neighbour. Built from faces, not from a solid: edges
have to be a few millimetres wide or they look like cushions. Front = -Y (see kerb.py). Slots: news (own sheet) and kerb_glass (only near by)."""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1] / "poles"))
import news_sheet as sheet
from parts import lathe, sweep
from pole import ring, up
from steel import rrect

M = "news"


def line(h, r, seg, more):
    """where a rounded box of half length h is cut: close together at the edges"""
    e = h - r + r * np.tan(np.linspace(0, np.pi / 4, seg + 1)) if seg else np.array([h])
    inner = [q for q in more if abs(q) < h - r - 1e-4]
    return np.unique(np.round(np.r_[-e, e, inner], 5))


class News:
    """collects parts of one box in its own axes and hands them to the model, dented and set down where the box stands"""

    def __init__(self, m, x=0., y=0., yaw=0., dents=(), slope=0., H=1., warp=0., seed=0):
        self.m, self.o, self.a, self.dents, self.slope, self.H, self.warp = m, np.array([x, y, 0.]), np.radians(yaw), dents, slope, H, warp if m.lod == 0 else 0
        self.ph = np.random.default_rng(seed).uniform(0, 6.28, 12)

    # ---- shape
    def bent(self, P):
        Q = P.copy()
        if self.slope:   # the lid falls towards the front
            Q[:, 2] -= self.slope * np.clip(.5 - P[:, 1] / .42, 0, 1) * np.clip((P[:, 2] - .72) / (self.H - .72), 0, 1)
        if self.m.lod < 2:
            for c, r, d in self.dents:
                Q += np.exp(-((P - np.asarray(c, float)) ** 2).sum(1) / r ** 2)[:, None] * np.asarray(d, float)
        if self.warp:    # thin sheets are never quite flat
            p, w = self.ph, self.warp
            k = np.clip(1 - np.abs(P[:, 0]) / .24, 0, 1) * np.clip(1 - np.abs((P[:, 2] - .5) / .5), 0, 1)
            Q[:, 1] += w * np.sqrt(k) * np.sin(P[:, 0] * 14 + p[0]) * np.sin(P[:, 2] * 9 + p[1]) * np.sign(P[:, 1])
            k = np.clip(1 - np.abs(P[:, 1]) / .21, 0, 1) * np.clip(1 - np.abs((P[:, 2] - .5) / .5), 0, 1)
            Q[:, 0] += 1.6 * w * np.sqrt(k) * np.sin(P[:, 1] * 15 + p[2]) * np.sin(P[:, 2] * 7 + p[3]) * np.sign(P[:, 0])
        return Q

    def add(self, tag, V, F, N, q, col=None, mat=M):
        V, N = np.asarray(V, float), np.asarray(N, float)
        if self.dents or self.slope or self.warp:
            a = np.where(np.abs(N[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]])
            t = np.cross(a, N); t /= np.linalg.norm(t, axis=1, keepdims=True)
            b, e = np.cross(N, t), .002
            B = self.bent(V)
            N = np.cross(self.bent(V + e * t) - B, self.bent(V + e * b) - B)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            V = B
        c, s = np.cos(self.a), np.sin(self.a)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.m.add(tag, mat, self.m.bend(V @ R.T + self.o), F, N @ R.T, q, col)

    def world(self, p):
        c, s = np.cos(self.a), np.sin(self.a)
        p = np.asarray(p, float)
        return np.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c, p[..., 2]], -1) + self.o

    # ---- parts
    def rbox(self, tag, c, h, r, uv, seg=(3, 1, 0), lines=((), (), ()), hole=None, col=None, skip=(), step=.075):
        """box with rounded edges. uv(P, N, face) -> points of the sheet; lines = further cuts along x, y, z; hole = (x0, x1, z0, z1) left open in the front"""
        c, h = np.asarray(c, float), np.asarray(h, float)
        k, r = seg[self.m.lod], min(r, h.min() * .98)
        ax = []
        for i in range(3):
            fine = np.arange(-h[i] + step, h[i] - step * .5, step) if self.m.lod == 0 and h[i] > .15 and step else []
            hole_ = [q for q in lines[i]]
            fine = [q for q in fine if not hole_ or np.abs(np.array(hole_) - c[i] - q).min() > .02]
            ax.append(line(h[i], r, k, [*(np.array(hole_) - c[i]), *fine] if hole_ or len(fine) else []))
        for i, sg, name in ((1, -1, "-y"), (1, 1, "+y"), (0, 1, "+x"), (0, -1, "-x"), (2, 1, "+z"), (2, -1, "-z")):
            if name in skip:
                continue
            a, b = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[i]
            A, B = np.meshgrid(ax[a], ax[b], indexing="ij")
            P = np.zeros((A.size, 3))
            P[:, a], P[:, b], P[:, i] = A.ravel(), B.ravel(), sg * h[i]
            n, w = A.shape
            I, J = np.meshgrid(np.arange(n - 1), np.arange(w - 1), indexing="ij")
            f = (I * w + J).ravel()
            if hole is not None and name == "-y":
                mx, mz = (ax[0][:-1] + ax[0][1:]) / 2 + c[0], (ax[2][:-1] + ax[2][1:]) / 2 + c[2]
                X, Z = np.meshgrid(mx, mz, indexing="ij")
                f = f[~((X > hole[0]) & (X < hole[1]) & (Z > hole[2]) & (Z < hole[3])).ravel()]
            F = np.concatenate([np.stack([f, f + w, f + w + 1], 1), np.stack([f, f + w + 1, f + 1], 1)])
            core = np.clip(P, -(h - r), h - r)
            N = P - core
            if k == 0:
                N = np.zeros_like(P); N[:, i] = sg
                V = P
            else:
                N /= np.linalg.norm(N, axis=1, keepdims=True)
                V = core + r * N
            g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            if (g[:, i] * sg).sum() < 0:
                F = F[:, ::-1]
            self.add(tag, V + c, F, N, uv(V + c, N, name), col)

    def quad(self, tag, area, c, w, h, face="-y", col=None, tilt=0., n=1, bulge=0., crop=(0, 0, 1, 1), mat=M, sw=None):
        """a picture that stands upright; n > 1: bent a little, like paper"""
        d, right = {"-y": ((0, -1, 0), (1, 0, 0)), "+y": ((0, 1, 0), (-1, 0, 0)), "+x": ((1, 0, 0), (0, 1, 0)), "-x": ((-1, 0, 0), (0, -1, 0)), "+z": ((0, 0, 1), (1, 0, 0))}[face]
        d, right = np.array(d, float), np.array(right, float)
        u_ = np.array([0, 1., 0]) if face == "+z" else np.array([0, 0, 1.])
        t = np.radians(tilt)
        d, u_ = d * np.cos(t) + u_ * np.sin(t), u_ * np.cos(t) - d * np.sin(t)
        a, b = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
        a, b = a.ravel(), b.ravel()
        z = bulge * (np.sin(np.pi * a) * .7 + .3 * np.sin(5 * a + 3 * b))
        V = np.asarray(c, float) + (a - .5)[:, None] * w * right + (b - .5)[:, None] * h * u_ + z[:, None] * d
        I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        f = (I * (n + 1) + J).ravel()
        F = np.concatenate([np.stack([f, f + n + 1, f + n + 2], 1), np.stack([f, f + n + 2, f + 1], 1)])
        if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]) @ d < 0:
            F = F[:, ::-1]
        N = np.tile(d, (len(V), 1))
        if bulge:
            dz = bulge * (np.pi * np.cos(np.pi * a) * .7 + 1.5 * np.cos(5 * a + 3 * b)) / w
            N = N - dz[:, None] * right
            N /= np.linalg.norm(N, axis=1, keepdims=True)
        q = sheet.swatch(sw, len(V)) if sw else sheet.uv(area, crop[0] + a * (crop[2] - crop[0]), crop[1] + b * (crop[3] - crop[1]))
        self.add(tag, V, F, N, q, col, mat)

    def frame(self, tag, c, w, h, W, H, prof, uv, r=(.012, .008), col=None, sharp=True):
        """a ring round an opening w x h, outside W x H, in the plane y = c[1]; prof = [(0 outside .. 1 inside, metres in front of the plane)]"""
        n = (3, 1, 1)[self.m.lod]
        A, B = rrect(W, H, r[0], n), rrect(w, h, r[1], n)
        L = np.array([np.c_[A[:, 0] * (1 - t) + B[:, 0] * t, np.full(len(A), -y), A[:, 1] * (1 - t) + B[:, 1] * t] for t, y in prof]) + np.asarray(c, float)
        m = len(A)
        P, F, N = [], [], []
        for i in range(len(L) - 1):
            for j in range(m):
                q = np.array([L[i, j], L[i, (j + 1) % m], L[i + 1, (j + 1) % m], L[i + 1, j]])
                g = np.cross(q[1] - q[0], q[2] - q[0]) + np.cross(q[2] - q[0], q[3] - q[0])
                if np.linalg.norm(g) < 1e-12:
                    continue
                k = len(P)
                P += list(q); N += [g / np.linalg.norm(g)] * 4; F += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
        P, F, N = np.array(P), np.array(F), np.array(N)
        if (N[:, 1]).sum() > 0:
            F, N = F[:, ::-1], -N
        self.add(tag, P, F, N, uv(P, N, "-y"), col)

    def tube(self, tag, path, r, sw, n=(8, 5, 4), col=None):
        p = np.asarray(path, float)
        w = np.linalg.svd(p - p.mean(0))[2]
        u = w[2] if len(p) > 2 else np.cross(w[0], np.eye(3)[np.abs(w[0]).argmin()])
        v, f = sweep(p, ring(r, self.m.seg(*n)), up=u)
        V, F, N = self.m.fin(v, f, 60)
        self.add(tag, V, F, N, sheet.swatch(sw, len(V)), col)

    def turned(self, tag, prof, at, sw, n=(14, 8, 5), axis="z", col=None, deg=35):
        v, f = lathe(prof, self.m.seg(*n))
        v = up(v) if axis == "z" else np.stack([v[:, 0], -v[:, 1], v[:, 2]], 1) if axis == "y" else np.stack([v[:, 1], v[:, 0], v[:, 2]], 1)
        V, F, N = self.m.fin(v, f, deg)
        self.add(tag, V + np.asarray(at, float), F, N, sheet.swatch(sw, len(V)), col)


def plain(sw):
    return lambda P, N, f: sheet.swatch(sw, len(P))


def picture(area, c, w, h):
    """front face of a small part gets a picture, its sides the edge of it"""
    return lambda P, N, f: sheet.uv(area, (P[:, 0] - c[0]) / w + .5, (P[:, 2] - c[2]) / h + .5)


def tile(name, col=None, size=.5):
    x, y, w, h = sheet.AREA[name]
    return lambda P, N, f: sheet.uv(name, *((P[:, i] / size + o) for i, o in {"-y": ((0, .5), (2, 0)), "+y": ((0, .5), (2, 0)), "+x": ((1, .5), (2, 0)), "-x": ((1, .5), (2, 0)), "+z": ((0, .5), (1, .5)), "-z": ((0, .5), (1, .5))}[f]))


def skin(k, W, D):
    """front, sides and back of the box from its own picture; from above plain paint, dusty"""
    a, b = sheet.FRONT, sheet.SIDE
    def uv(P, N, f):
        z = P[:, 2] / a[1]
        if f == "-y":
            return sheet.uv(f"front{k}", P[:, 0] / a[0] + .5, z)
        if f == "+y":
            return sheet.uv(f"side{(k + 0) % 8}", -P[:, 0] / (2 * W) + .5, z)
        if f in ("+x", "-x"):
            return sheet.uv(f"side{k}", (P[:, 1] if f == "+x" else -P[:, 1]) / b[0] + .5, z)
        return sheet.uv("top", P[:, 0] / .8 + .5, P[:, 1] / .8 + .5)
    return uv


def tint(k):
    """points that show the plain coat take the paint of the box"""
    return (sheet.lin(sheet.T[k]["c"]) ** 2.2) / .86 ** 2.2


def box(m, k, x, y=0., yaw=0., gone=False, cup=0, dents=(), open_=0., seed=0):
    """one box; k = its title. gone: sold out"""
    t, L = sheet.T[k], m.lod
    coin = bool(t.get("coin"))
    W, D, H = (.235, .205, 1.0) if coin else (.225, .195, .93)
    b = News(m, x, y, yaw, dents, 0 if coin else .055, H, .0022 * t["wear"], seed + k)
    uv = skin(k, W, D)
    paint = tint(k)
    # the opening
    ox, z0, z1 = (.165, .445, .730) if coin else (.170, .440, .735)
    z0b = .075
    side = dict(lines=((-ox, ox), (), (z0, z1)), hole=(-ox, ox, z0, z1)) if L == 0 else {}

    def body(P, N, f):
        return uv(P, N, f)
    r = .007 if k != 2 else .022
    keep = [i for i in range(1)]
    b.rbox("body", (0, 0, (z0b + H) / 2), (W, D, (H - z0b) / 2), r, body, (3, 1, 0), skip=("-z", "+z"), **side)
    b.rbox("lid", (0, 0, (z0b + H) / 2), (W, D, (H - z0b) / 2), r, body, (3, 1, 0), skip=("-z", "-y", "+y", "+x", "-x"), col=paint)
    # plinth, set back, on a plate bolted to the ground
    b.rbox("plinth", (0, .01, .042), (W - .03, D - .03, .040), .004, plain("black"), (1, 0, 0), skip=("-z", "+z"), col=(1.6, 1.6, 1.6)) if L < 2 else None
    if L == 0:
        b.rbox("under", (0, 0, z0b), (W - .006, D - .006, .004), .002, plain("dark"), (0, 0, 0), skip=("+z", "-x", "+x", "-y", "+y"))
        for sx in (-1, 1):
            b.rbox("lug", (sx * (W - .01), .05, .005), (.035, .030, .004), .002, plain("rusty" if t["wear"] > .9 else "zinc"), (1, 0, 0), skip=("-z",))
            b.turned("bolt", [(0, .012), (.008, .012), (.009, .009), (.009, 0)], (sx * (W + .010), .05, .009), "rusty", (6, 6, 6))
    page = (f"page{k}", 2 * ox - .008, (2 * ox - .008) * 216 / 256)
    zc = (z0 + z1) / 2
    if L == 0:
        # inside: five dark walls, a pile of papers, and one of them against the pane
        dep = .13
        for f_, c, w, h in (("-y", (0, -D + dep, zc), 2 * ox, z1 - z0), ("+x", (-ox, -D + dep / 2, zc), dep, z1 - z0), ("-x", (ox, -D + dep / 2, zc), dep, z1 - z0)):
            b.quad("inside", "inside", c, w, h, f_)
        b.quad("inside", None, (0, -D + dep / 2, z0 + .001), 2 * ox, dep, "+z", sw="black")
        V = np.array([(-ox, -D, z1), (ox, -D, z1), (ox, -D + dep, z1), (-ox, -D + dep, z1)])
        b.add("inside", V, np.array([[0, 2, 1], [0, 3, 2]]), np.tile([0, 0, -1.], (4, 1)), sheet.swatch("dark", 4))
        if not gone:
            b.quad("page", page[0], (.002, -D + .026, z0 + page[2] / 2 + .002), page[1], page[2], "-y", n=5, bulge=.006, tilt=3.)
            b.rbox("pile", (0, -D + .075, z0 + .060), (ox - .012, .036, .058), .006, lambda P, N, f: sheet.swatch("paper", len(P)) , (1, 0, 0), skip=("-z", "-y"), step=0)
    else:
        b.quad("page", page[0] if not gone else "inside", (0, -D - .0015, zc), 2 * ox, z1 - z0, "-y")
    # the door: a frame of sheet metal, a rubber lip, the pane
    if L < 2:
        e = .034
        dw, dh, dz = 2 * ox + 2 * e, z1 - z0 + 2 * e, zc
        b.frame("door", (0, -D, dz), 2 * ox, z1 - z0, dw, dh, ((0, -.001), (0, .009), (.10, .012), (.86, .012), (1, .009), (1, -.004)) if L == 0 else ((0, -.001), (.03, .012), (1, .010)), uv, col=None)
        if L == 0:
            b.frame("lip", (0, -D, dz), 2 * ox - .014, z1 - z0 - .014, 2 * ox + .004, z1 - z0 + .004, ((0, .0095), (.35, .0125), (1, .0105), (1, .002)), plain("rubber"), r=(.008, .012))
            b.quad("pane", None, (0, -D - .0065, dz), 2 * ox - .01, z1 - z0 - .01, "-y", sw="white", mat="kerb_glass", n=3, bulge=.0008)
            for sx in (-1, 1):     # hinges under the door, so that it falls open
                b.turned("hinge", [(0, -.026), (.006, -.026), (.006, .026), (0, .026)], (sx * .12, -D - .010, dz - dh / 2 - .002), "steel", (10, 6, 4), "x")
        # handle
        zt = dz + dh / 2 - .014
        if coin or k == 5:
            q = np.array([(-.055, -D - .008, zt), (-.055, -D - .034, zt - .004), (-.045, -D - .042, zt - .006), (.045, -D - .042, zt - .006), (.055, -D - .034, zt - .004), (.055, -D - .008, zt)])
            b.tube("handle", q, .0055, "steel", (8, 5, 4))
        else:
            b.rbox("handle", (0, -D - .026, zt), (.060, .014, .007), .004, plain("black"), (2, 0, 0), step=0)
    # the slot for coins
    if coin:
        c = (.120, -D - .012, .875)
        b.rbox("coin", c, (.074, .026, .082), .006, lambda P, N, f: sheet.uv("coin", (P[:, 0] - c[0]) / .15 + .5, (P[:, 2] - c[2]) / .166 + .5), (2, 1, 0), step=0, skip=("+y",))
        if L == 0:
            f = c[1] - .026
            b.rbox("slot", (.098, f - .002, .866), (.018, .004, .006), .002, plain("steel"), (1, 0, 0), step=0, skip=("+y",))
            b.quad("slot", None, (.098, f - .0065, .866), .026, .0035, "-y", sw="dark")
            b.turned("button", [(0, .010), (.008, .009), (.010, .006), (.010, 0)], (.150, f, .866), "steel", (12, 8, 6), "y")
            b.rbox("cup", (.150, f - .003, .822), (.018, .006, .014), .003, plain("steel"), (1, 0, 0), step=0, skip=("+y",))
            b.quad("cup", None, (.150, f - .0095, .820), .026, .018, "-y", sw="dark")
            b.turned("lock", [(0, .006), (.009, .006), (.010, .004), (.010, 0)], (.180, f, .925), "brass", (12, 8, 6), "y")
    # card in its rail
    zk, cw, ch = .262, .330, .2165
    if L < 2:
        b.quad("card", f"card{k}", (0, -D - (.004 if L == 0 else .002), zk), cw, ch, "-y", n=4 if L == 0 else 1, bulge=.0035 if L == 0 else 0)
        if L == 0:
            for c, h in (((0, -D - .003, zk - ch / 2), (cw / 2 + .010, .0045, .007)), ((-cw / 2 - .003, -D - .003, zk + .01), (.007, .0045, ch / 2)), ((cw / 2 + .003, -D - .003, zk + .01), (.007, .0045, ch / 2))):
                b.rbox("rail", c, h, .002, plain("zinc"), (1, 0, 0), step=0, skip=("+y",))
    else:
        b.quad("card", f"card{k}", (0, -D - .002, zk), cw, ch, "-y")
    top = H - (.055 * .5 if not coin else 0)
    if cup and L == 0:            # somebody's coffee, left on top
        o = np.array([.09 * cup, .04, H - .055 * .40 if not coin else H])
        s = b.slope; b.slope = 0
        b.turned("cup", [(.0385, .108), (.0385, .104), (.028, .0), (0, .0)], o, "cup", (18, 8, 5))
        b.turned("cup", [(0, .117), (.026, .117), (.034, .114), (.0405, .110), (.0405, .102), (.038, .101)], o, "lid", (18, 8, 5))
        b.turned("sleeve", [(.0365, .078), (.0315, .032)], o, "rusty", (18, 8, 5), col=(2.2, 2., 1.7))
        b.slope = s
    return b


def chain(m, pts, r=.0032, sag=.0):
    """links of a chain along a way; only near by"""
    if m.lod:
        return
    p = np.asarray(pts, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    pitch = .026
    n = max(int(s[-1] / pitch), 2)
    at = lambda t: np.stack([np.interp(t, s, p[:, i]) for i in range(3)], -1)
    # one link: long ring of round wire
    a = np.linspace(0, 2 * np.pi, 9)[:-1]
    ringp = np.stack([.0125 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .5 + .0040 * np.cos(a), .0085 * np.sin(a)], 1)
    k = 4
    for i in range(n):
        c, d = at((i + .5) * s[-1] / n), at(min((i + 1) * s[-1] / n, s[-1])) - at(i * s[-1] / n)
        d /= np.linalg.norm(d)
        e = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); e /= np.linalg.norm(e)
        g = np.cross(d, e)
        q = (i % 2) * np.pi / 2 + .35 * np.sin(i * 1.7)
        e, g = e * np.cos(q) + g * np.sin(q), g * np.cos(q) - e * np.sin(q)
        V, N = [], []
        for j in range(len(a)):
            o = c + d * ringp[j, 0] + e * ringp[j, 1]
            out = d * np.cos(a[j]) + e * np.sin(a[j])
            for h in range(k):
                w = 2 * np.pi * h / k
                nn = out * np.cos(w) + g * np.sin(w)
                V.append(o + r * nn); N.append(nn)
        J = len(a)
        F = [[[j * k + h, ((j + 1) % J) * k + h, ((j + 1) % J) * k + (h + 1) % k], [j * k + h, ((j + 1) % J) * k + (h + 1) % k, j * k + (h + 1) % k]] for j in range(J) for h in range(k)]
        F, V, N = np.array(F).reshape(-1, 3), np.array(V), np.array(N)
        if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * N[F[:, 0]]).sum() < 0:
            F = F[:, ::-1]
        m.add("chain", M, m.bend(V), F, N, sheet.swatch("zinc", len(V)), (.8, .78, .74) if i % 5 else (.55, .42, .32))


def slack(a, b, drop, n=9):
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t
    p[:, 2] -= drop * 4 * (t * (1 - t))[:, 0]
    return p


def pole(m, x, y, h):
    """stub of a sign post that the boxes are chained to"""
    b = News(m, x, y)
    b.turned("post", [(0, h), (.0302, h - .001), (.0302, -.02)] if m.lod else [(.026, h - .05), (.026, h), (.0302, h), (.0302, -.02)], (0, 0, 0), "zinc", (18, 9, 5), col=(.92, .93, .92))
    if m.lod == 0:
        b.turned("post", [(0, h - .03), (.026, h - .03)], (0, 0, 0), "dark", (18, 9, 5))
        b.turned("foot", [(.030, .014), (.050, .010), (.066, .002), (.070, -.01)], (0, 0, 0), "rusty", (16, 8, 5), col=(1.8, 2.0, 2.2))


def loop(m, x, y, z, r=.040, n=17):
    """chain round a pole"""
    a = np.linspace(0, 2 * np.pi, n)
    chain(m, np.stack([x + r * np.cos(a), y + r * np.sin(a), z + .012 * np.sin(a * 2)], 1))


def padlock(m, p, yaw=0.):
    if m.lod:
        return
    b = News(m, p[0], p[1], yaw)
    b.rbox("padlock", (0, 0, p[2] - .032), (.019, .009, .016), .003, plain("brass"), (1, 0, 0), step=0)
    a = np.linspace(0, np.pi, 7)
    b.tube("padlock", [(.012, 0, p[2] - .018), *[(.012 * np.cos(q), 0, p[2] - .004 + .012 * np.sin(q)) for q in a], (-.012, 0, p[2] - .018)], .0032, "steel", (6, 4, 4))


def loose(m, k):
    """v1: several boxes in a line, 1.5 m at the most"""
    g = m.rng
    n = len(k["set"])
    pitch = .505
    post = k.get("post")
    boxes = []
    for i, d in enumerate(k["set"]):
        x = (i - (n - 1) / 2) * pitch + g.normal(0, .010)
        coin = "coin" in sheet.T[d]
        hits = []
        for _ in range(int(g.integers(1, 4))):
            s = g.integers(3)
            z = g.uniform(.15, .85)
            if s == 0:
                hits.append(((g.uniform(-.15, .15), -.2, g.uniform(.12, .36)), g.uniform(.05, .09), (0, g.uniform(.004, .012), 0)))
            else:
                hits.append((((-.23, .23)[s - 1], g.uniform(-.12, .12), z), g.uniform(.05, .10), ((1, -1)[s - 1] * g.uniform(.005, .016), 0, 0)))
        if g.random() < .6:          # a corner that something has backed into
            hits.append((((-.23, .23)[int(g.integers(2))], -.2, .92 if coin else .84), .07, (0, .010, -.012)))
        boxes.append(box(m, d, x, g.normal(0, .015) + k.get("dy", (0,) * 9)[i], g.normal(0, 2.0) + k.get("yaw", (0,) * 9)[i], gone=i == k.get("gone", -1), cup=(1 if i % 2 else -1) if i == k.get("cup", -1) else 0, dents=hits, seed=int(m.k["seed"])))
    if m.lod == 2:
        return
    y = .215
    if post is not None:
        px, py = (post - (n - 1) / 2) * pitch, .262
        pole(m, px, py, k.get("ph", 1.02))
        z = .62
        loop(m, px, py, z)
        for i, b in enumerate(boxes):
            e = b.world([0, .215, .56])
            chain(m, slack((px + np.sign(e[0] - px) * .035, py, z), e, .05 + .05 * g.random())) if abs(e[0] - px) > .06 else None
            if m.lod == 0:
                o = News(m, *b.o[:2], np.degrees(b.a))
                o.rbox("hasp", (0, .212, .56), (.022, .010, .016), .003, plain("zinc"), (1, 0, 0), step=0)
        padlock(m, (px + .045, py - .01, z))
    elif n > 1:
        for a, b in zip(boxes[:-1], boxes[1:]):
            p, q = a.world([.12, .212, .74]), b.world([-.12, .212, .74])
            chain(m, slack(p, q, .11))
            for c, s in ((a, .12), (b, -.12)):
                if m.lod == 0:
                    o = News(m, *c.o[:2], np.degrees(c.a))
                    o.rbox("hasp", (s, .208, .74), (.014, .012, .012), .003, plain("steel"), (1, 0, 0), step=0)
        padlock(m, slack(boxes[0].world([.12, .212, .74]), boxes[1].world([-.12, .212, .74]), .11)[4] + [0, .006, 0], 20)


def row(m, k):
    """v0: eight doors on two posts"""
    L = m.lod
    W, D, z0, z1 = .95, .205, .415, 1.315
    b = News(m, dents=[((g_x, -.2, g_z), .07, (0, .006, 0)) for g_x, g_z in ((-.93, .5), (.92, 1.22))] + [((.95, .05, .60), .10, (-.010, 0, 0))], warp=.0012, seed=5)
    col = sheet.lin("#1c3a2b") ** 2.2 / .86 ** 2.2 * np.array(k.get("tone", (1, 1, 1)))
    coat = tile("coat")
    cw, ch = 2 * W / 4, (z1 - z0 - .05) / 2
    ow, oh = .345, .291
    cells = [((i - 1.5) * (cw - .008), z0 + .025 + ch * (j + .5) + .012) for j in range(2) for i in range(4)]
    if L == 0:   # one face with eight openings
        xs = sorted({q for x, _ in cells for q in (x - ow / 2, x + ow / 2)}); zs = sorted({q for _, z in cells for q in (z - oh / 2, z + oh / 2)})
        c, h, r = np.array([0, 0, (z0 + z1) / 2]), np.array([W, D, (z1 - z0) / 2]), .010
        b.rbox("body", c, h, r, coat, skip=("-y",), col=col, step=.12)
        X, Z = line(W, r, 3, xs), line(h[2], r, 3, np.array(zs) - c[2]) + c[2]
        A, B = np.meshgrid(X, Z, indexing="ij")
        P = np.c_[A.ravel(), np.full(A.size, -D), B.ravel()] - c
        w = len(Z)
        I, J = np.meshgrid(np.arange(len(X) - 1), np.arange(w - 1), indexing="ij")
        mx, mz = np.meshgrid((X[:-1] + X[1:]) / 2, (Z[:-1] + Z[1:]) / 2, indexing="ij")
        f = (I * w + J).ravel()[~np.any([(np.abs(mx - x) < ow / 2) & (np.abs(mz - z) < oh / 2) for x, z in cells], 0).ravel()]
        F = np.concatenate([np.stack([f, f + w, f + w + 1], 1), np.stack([f, f + w + 1, f + 1], 1)])
        core = np.clip(P, -(h - r), h - r)
        N = P - core; N /= np.linalg.norm(N, axis=1, keepdims=True)
        V = core + r * N + c
        b.add("body", V, F, N, coat(V, N, "-y"), col)
    else:
        b.rbox("body", (0, 0, (z0 + z1) / 2), (W, D, (z1 - z0) / 2), .010, coat, (3, 1, 0), col=col)
    # a lid that stands over, with a rounded front edge
    b.rbox("lid", (0, -.004, z1 + .010), (W + .015, D + .020, .012), .008, lambda P, N, f: tile("top", size=.8)(P, N, f) if f == "+z" else coat(P, N, f), (2, 1, 0), col=col * .95, step=.2)
    for i, (x, z) in enumerate(cells):
        t = k["set"][i]
        if L == 0:
            for f_, c, w, h in (("-y", (x, -D + .12, z), ow, oh), ("+x", (x - ow / 2, -D + .06, z), .12, oh), ("-x", (x + ow / 2, -D + .06, z), .12, oh)):
                b.quad("inside", "inside", c, w, h, f_)
            b.quad("inside", None, (x, -D + .06, z - oh / 2 + .001), ow, .12, "+z", sw="black")
            if t is not None:
                b.quad("page", f"page{t}", (x + .002, -D + .022, z - .006), .336, .284, "-y", n=4, bulge=.005, tilt=2.5)
            b.frame("door", (x, -D, z), ow, oh, ow + .076, oh + .080, ((0, -.001), (0, .006), (.10, .009), (.86, .009), (1, .007), (1, -.004)), coat, col=col * 1.12)
            b.frame("lip", (x, -D, z), ow - .012, oh - .012, ow + .004, oh + .004, ((0, .007), (.35, .010), (1, .008), (1, .002)), plain("rubber"), r=(.008, .012))
            b.quad("pane", None, (x, -D - .0045, z), ow - .008, oh - .008, "-y", sw="white", mat="kerb_glass")
            b.rbox("handle", (x, -D - .022, z + oh / 2 + .021), (.045, .014, .006), .003, plain("black"), (1, 0, 0), step=0)
            for sx in (-1, 1):
                b.turned("hinge", [(0, -.020), (.005, -.020), (.005, .020), (0, .020)], (x + sx * .12, -D - .007, z - oh / 2 - .041), "steel", (8, 6, 4), "x")
        else:
            b.quad("page", f"page{t}" if t is not None else "inside", (x, -D - .0015, z), ow, oh, "-y")
        if L < 2 and t is not None:
            b.quad("strip", f"strip{t}", (x, -D - (.0100 if L == 0 else .002), z - oh / 2 - .020), .20, .0265, "-y")
    if L < 2:
        # the back earns money too
        b.quad("ad", "ad", (0, D + .006, (z0 + z1) / 2), 1.60, .80, "+y")
        for c, h in (((0, D + .004, z1 - .040), (.812, .008, .010)), ((0, D + .004, z0 + .040), (.812, .008, .010)), ((-.806, D + .004, (z0 + z1) / 2), (.010, .008, .40)), ((.806, D + .004, (z0 + z1) / 2), (.010, .008, .40))):
            b.rbox("rail", c, h, .003, plain("zinc"), (1, 0, 0), step=0, skip=("-y",))
        for i in range(3 if L == 0 else 0):
            g = m.rng
            b.quad("sticker", f"stick{int(g.integers(8))}", ((-1, 1)[i % 2] * (W + .0008), g.uniform(-.1, .1), g.uniform(.6, 1.2)), .085, .059, ("-x", "+x")[i % 2])
    for x in (-.62, .62):
        b.rbox("leg", (x, 0, z0 / 2 + .005), (.045, .045, z0 / 2), .005, coat, (2, 0, 0), col=col * .85, step=0, skip=("+z", "-z"))
        if L < 2:
            b.rbox("foot", (x, 0, .008), (.115, .115, .008), .003, coat, (1, 0, 0), col=col * .8, step=0, skip=("-z",))
            for a in (-1, 1):
                for c in (-1, 1):
                    b.turned("bolt", [(0, .016), (.008, .016), (.010, .012), (.010, 0)], (x + a * .085, c * .085, .016), "rusty", (6, 6, 6)) if L == 0 else None


def news_rack(m, v):
    m.lean = m.lean * 0
    (loose if v == 1 else row)(m, m.k)


LOOKS = {("news_rack", 0): [dict(set=(0, 1, 2, 3, 4, 5, 6, 7)), dict(set=(5, 7, None, 1, 6, 2, 0, None), tone=(1.25, 1.1, 1.15)), dict(set=(3, None, 4, 2, 7, 0, 5, 1), tone=(.75, .8, .85))],
         ("news_rack", 1): [dict(set=(1, 0, 4), post=1.5, cup=0), dict(set=(3, 2, 5), yaw=(0, 7, -3)), dict(set=(7, 1), post=.5, ph=.92, dy=(0, .03)), dict(set=(6, 0, 2), gone=1, cup=2), dict(set=(4, 5, 7), post=.5, yaw=(-2, 0, 9)),
                            dict(set=(3, 6), yaw=(3, -5), cup=1), dict(set=(2, 3, 1), post=1.5, ph=1.9, gone=0), dict(set=(0, 7, 6), yaw=(1, -2, 12), dy=(0, 0, .03))]}
