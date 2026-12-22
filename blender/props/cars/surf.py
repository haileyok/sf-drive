"""Car bodies as smooth analytic surfaces (runs in the pipeline's Python, not in Blender).

Axes while modelling: X to the car's left, Y backwards from the front bumper, Z up, metres; half a car (X >= 0), mirrored later.
A body is the smooth intersection of side, top, front and rear functions joined with a cabin made the same way. Curves are given
as control polygons of cubic B-splines: C2, no overshoot, the way a drafting spline behaves.
"""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline


FOLD = .008  # rounding of the folds pressed into the sides, metres


def crv(pts, n=600):
    """control polygon [(x, v), ...] -> smooth function v(x); a doubled point makes a tighter bend"""
    p = np.asarray(pts, float)
    m = len(p)
    k = min(3, m - 1)
    t = np.concatenate([np.zeros(k), np.linspace(0, 1, m - k + 1), np.ones(k)])
    q = BSpline(t, p, k)(np.linspace(0, 1, n))
    x, i = np.unique(np.round(q[:, 0], 6), return_index=True)
    keep = np.concatenate([[True], np.diff(x) > 1e-4])
    x, v = x[keep], q[i][keep, 1]
    s = CubicSpline(x, v)
    a, b, va, vb, da, db = x[0], x[-1], v[0], v[-1], s(x[0], 1), s(x[-1], 1)

    def f(u):
        u = np.asarray(u, float)
        return np.where(u < a, va + (u - a) * da, np.where(u > b, vb + (u - b) * db, s(np.clip(u, a, b))))
    return f


def smax(a, b, k):
    """smooth maximum; k is the width of the blend and may vary along the car"""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h ** 3 * k / 6


def smin(a, b, k):
    return -smax(-a, -b, k)


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def bump(x, w):
    """1 at 0, smooth to 0 at |x| = w"""
    t = np.clip(1 - (x / w) ** 2, 0, 1)
    return t ** 3


class Body:
    """s: dict of dimensions and curves, see bodies.py"""

    def __init__(self, s, side="L"):
        self.s = s
        g = s.get
        self.wp, self.sec = crv(s["plan"]), crv(s["section"])
        self.zc, self.zt = crv(s["hood"]), crv(s["roof"])
        self.fr, self.rr = crv([(z, y) for y, z in s["front"]]), crv([(z, y) for y, z in s["rear"]])
        self.gp = crv(s["cabin_plan"])
        self.belt = crv(s["belt"])
        self.lines = [(crv(l["path"]), crv(l["amp"]), l["up"], l["down"]) for l in g("lines", [])]
        self.bottom = crv(s["bottom"])
        self.sh = crv(s["shoulder_r"])
        from outline import Field
        if "cab_rear" in s:
            self.cr = crv([(z, y) for y, z in s["cab_rear"]])
        self.backs = [([crv([(q[0], q[i]) for q in b["path"]]) for i in (1, 2, 3)], b) for b in g("backs", [])]
        self.emb = [(e, Field(np.asarray(e["poly"], float), pad=max(.12, e.get("soft", .02) * 1.5))) for e in g("emboss", []) if e.get("side", side) == side]

    def side(self, Y, Z):
        s = self.s
        w = self.wp(Y) + self.sec(Z)
        for path, amp, up, dn in self.lines:  # a fold: rounded on its line, fading above and below
            d = Z - path(Y)
            a = amp(Y)
            q = np.sqrt(d * d + FOLD ** 2)
            w = w + a * np.exp(-q / np.where(d > 0, up, dn))
        for yw, r in ((s["axle_f"], s["arch_r"]), (s["axle_r"], s["arch_r"] + s.get("arch_dr", 0))):
            d = np.hypot(Y - yw, Z - s["wheel_r"]) - r
            w = w + s["flare"] * bump(np.maximum(d, 0), .13) * step(Z, .15, .35)
        return w

    def lower(self, X, Y, Z):
        s = self.s
        f = X - self.side(Y, Z)
        top = Z - (self.zc(Y) - s["hood_crown"] * X ** 2 - s.get("hood_edge", 0) * np.maximum(X, 0) ** 6)
        if "hood_fold" in s:  # raised centre of the hood
            h = s["hood_fold"]
            wx = h["x0"] + (h["x1"] - h["x0"]) * step(Y, h["y0"], h["y1"])  # eased at both ends: a straight ramp leaves a crease in the reflection where it stops
            top = top - h["amp"] * (1 - step(X, wx - h["soft"], wx + h["soft"])) * step(Y, h["y0"] - .1, h["y0"] + .25)
        f = smax(f, top, self.sh(Y))
        front = self.fr(Z) + s["front_plan"][0] * (np.abs(X) / s["w"]) ** s["front_plan"][1] - Y
        f = smax(f, front, s["corner_f"])
        rear = Y - (self.rr(Z) - s["rear_plan"][0] * (np.abs(X) / s["w"]) ** s["rear_plan"][1])
        f = smax(f, rear, s["corner_r"])
        return smax(f, self.bottom(Y) - Z, .03)

    def cabin(self, X, Y, Z):
        s = self.s
        zb = self.belt(Y)
        d = Z - zb
        u = np.maximum(d, 0)
        f = X - (self.gp(Y) - s["lean"] * u - s["lean2"] * u ** 2)
        c0, c1 = s["glass_plan"]
        mid = step(Y, s["header"], s["header"] + .9)
        ye = Y - c0 * X ** 2 * (1 - mid) + c1 * X ** 2 * mid
        top = Z - (self.zt(ye) - s["roof_crown"] * X ** 2)
        sl = np.abs(self.zt(ye + .01) - self.zt(ye - .01)) / .02
        f = smax(f, top / np.sqrt(1 + sl ** 2), s["cant_r"])
        if "cab_rear" in s:  # the cab of a pickup ends before the bed
            rear = Y - (self.cr(Z) - .05 * (np.abs(X) / s["w"]) ** 4)
        else:
            rear = Y - (self.rr(Z) - s["rear_plan"][0] * (np.abs(X) / s["w"]) ** s["rear_plan"][1])
        f = smax(f, rear, .06)
        return smax(f, zb - s.get("sink", .10) - Z, .03)  # ends just inside the lower body

    def f(self, P):
        from outline import flat
        X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
        lo = self.lower(X, Y, Z)
        for (cx, cz, cr), b in self.backs:  # round fenders laid on the body, cut off by the face of a lamp
            d = np.hypot(X - cx(Y), Z - cz(Y)) - cr(Y)
            if "face" in b:
                o, n, k = b["face"]
                q = P - o
                h = q @ n
                d = smax(d, h + k * ((q * q).sum(-1) - h * h), b["corner"])
            lo = smin(lo, d, b["blend"])
        for e, F in self.emb:  # raised (amp > 0) or sunk areas with soft edges, drawn as outlines
            y0, y1 = e.get("y", (-9, 9))
            m = (Y > y0) & (Y < y1)
            if m.any():
                d = F(flat(e["view"], P[m]))
                k = step(Y[m], *e["fade"]) if "fade" in e else 1  # grows in along the car
                lo[m] -= e["amp"] * k * (1 - step(d, -e.get("soft", .02), 0))
        f = smin(lo, self.cabin(X, Y, Z), self.s.get("join", .02))
        if "bed" in self.s:
            b = self.s["bed"]
            (y0, y1), (wx, wy, wz) = b["y"], b["well"]
            hole = smax(smax(np.abs(X) - b["x"], np.abs(Y - (y0 + y1) / 2) - (y1 - y0) / 2, .04), b["z"] - Z, .04)
            house = smax(smax(wx - np.abs(X), np.abs(Y - self.s["axle_r"]) - wy, .05), Z - wz, .05)
            f = smax(f, -smax(hole, -house, .03), .012)
        return f

    def grad(self, P, h=1.5e-3):
        g = np.empty(P.shape)
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            g[..., i] = (self.f(P + e) - self.f(P - e)) / (2 * h)
        return g

    def project(self, P, it=4, lock=None):
        """move points onto the surface along the gradient; lock = array of axes that must not change (bool, n x 3)"""
        P = P.copy()
        for _ in range(it):
            g = self.grad(P)
            if lock is not None:
                g = np.where(lock, 0, g)
            P -= g * (self.f(P) / np.maximum((g * g).sum(-1), 1e-6))[..., None]
        return P

    def normal(self, P):
        g = self.grad(P)
        g[np.abs(P[..., 0]) < 1e-6, 0] = 0  # smooth across the mirror plane
        return g / np.linalg.norm(g, axis=-1, keepdims=True)


def mesh(body, h=0.012):
    """dense half mesh with outward (counter-clockwise) triangles"""
    from skimage.measure import marching_cubes
    s = body.s
    x = np.arange(-h, s["w"] + .1, h)
    y = np.arange(-.08, s["l"] + .08, h)
    z = np.arange(.06, s["h"] + .08, h)
    vol = np.empty((len(x), len(y), len(z)), np.float32)
    for i, xi in enumerate(x):
        Y, Z = np.meshgrid(y, z, indexing="ij")
        vol[i] = body.f(np.stack([np.full_like(Y, abs(xi)), Y, Z], -1))
    v, f, _, _ = marching_cubes(vol, 0.0)
    v = v * h + [x[0], y[0], z[0]]
    f = f.astype(np.int64)
    P = v[f]
    c = P.mean(1)
    gn = body.grad(np.abs(c * [1, 0, 0]) + c * [0, 1, 1])
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    if (n * gn).sum() < 0:
        f = f[:, ::-1]
    f, v = clip(v, f, v[:, 0])  # keep X >= 0
    v[np.abs(v[:, 0]) < 1e-7, 0] = 0
    lock = np.zeros(v.shape, bool)
    lock[v[:, 0] == 0, 0] = True
    v = body.project(v, lock=lock)
    return features(body, v, f)


def features(body, v, f):
    """puts mesh edges on the folds and along the soft edges of raised and sunk areas, so that few triangles keep them clean"""
    from outline import flat
    n0 = len(v)
    for path, amp, up, dn in body.lines:
        for d in (-2 * FOLD, -FOLD, 0, FOLD, 2 * FOLD):
            m = (np.abs(amp(v[:, 1])) > 1e-4) & (v[:, 0] > .5 * body.s["w"])
            v, f, _, _, _ = split(v, f, np.where(m, v[:, 2] - path(v[:, 1]) - d, 9.0))
    for e, F in body.emb:
        y0, y1 = e.get("y", (-9, 9))
        so = e.get("soft", .02)
        for k in (0, .25, .5, .75, 1):
            g = np.where((v[:, 1] > y0) & (v[:, 1] < y1), F(flat(e["view"], v)) + so * k, 9.0)
            v, f, _, _, _ = split(v, f, g)
    lock = np.zeros(v.shape, bool)
    lock[np.abs(v[:, 0]) < 1e-6, 0] = True
    v[n0:] = body.project(v[n0:], 2, lock[n0:])
    return v, f


def split(v, f, g, attrs=(), eps=1e-5):
    """cut triangles along g = 0 (values at the vertices); returns v, f, g, attrs, parent triangle"""
    g = np.where(np.abs(g) < eps, 0.0, g)
    a, b = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).T
    cross = g[a] * g[b] < 0
    e = np.unique(np.stack([a[cross], b[cross]], 1), axis=0)
    if len(e) == 0:
        return v, f, g, list(attrs), np.arange(len(f))
    t = (g[e[:, 0]] / (g[e[:, 0]] - g[e[:, 1]]))[:, None]
    nv = v[e[:, 0]] * (1 - t) + v[e[:, 1]] * t
    N = len(v)
    key = {}
    code = e[:, 0] * (N + 1) + e[:, 1]
    V = np.concatenate([v, nv])
    G = np.concatenate([g, np.zeros(len(e))])
    A = [np.concatenate([q, q[e[:, 0]] * (1 - t if q.ndim > 1 else 1 - t[:, 0]) + q[e[:, 1]] * (t if q.ndim > 1 else t[:, 0])]) for q in attrs]

    def mid(p, q):
        c = np.minimum(p, q) * (N + 1) + np.maximum(p, q)
        return N + np.searchsorted(code, c)
    s = np.sign(g[f])
    ncross = sum((s[:, i] * s[:, (i + 1) % 3] < 0).astype(int) for i in range(3))
    out, par = [f[ncross == 0]], [np.where(ncross == 0)[0]]
    for i in range(3):  # one crossed edge: opposite vertex lies on the line
        m = (ncross == 1) & (s[:, i] * s[:, (i + 1) % 3] < 0)
        if m.any():
            A0, B0, C0 = f[m, i], f[m, (i + 1) % 3], f[m, (i + 2) % 3]
            M = mid(A0, B0)
            out += [np.stack([A0, M, C0], 1), np.stack([M, B0, C0], 1)]
            par += [np.where(m)[0]] * 2
        # two crossed edges: vertex i is alone on its side
        m = (ncross == 2) & (s[:, i] * s[:, (i + 1) % 3] < 0) & (s[:, i] * s[:, (i + 2) % 3] < 0)
        if m.any():
            A0, B0, C0 = f[m, i], f[m, (i + 1) % 3], f[m, (i + 2) % 3]
            M, K = mid(A0, B0), mid(A0, C0)
            out += [np.stack([A0, M, K], 1), np.stack([M, B0, C0], 1), np.stack([M, C0, K], 1)]
            par += [np.where(m)[0]] * 3
    return V, np.concatenate(out), G, A, np.concatenate(par)


def clip(v, f, g):
    """keep the part with g >= 0"""
    v, f, g, _, _ = split(v, f, g)
    keep = g[f].sum(1) > 0
    f = f[keep]
    used, inv = np.unique(f, return_inverse=True)
    v[:] = v
    f = inv.reshape(-1, 3)
    return f, v[used]
