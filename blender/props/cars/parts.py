"""Everything that isn't skin: wheels, seats, dashboard, mirrors, handles, wipers, lamp insides, plates.
Shapes are small implicit solids (soft unions, so castings and upholstery get natural fillets) or lathes and sweeps."""
import numpy as np
from surf import smax, smin, step
from panels import Piece, simplify, compact


# ---- making meshes -------------------------------------------------------------------------------------------------
def iso(fn, lo, hi, h, err=.0004, tris=0, nw=.02, it=3):
    """surface fn(P) = 0 inside a box, simplified, with exact normals"""
    from skimage.measure import marching_cubes
    lo, hi = np.array(lo, float), np.array(hi, float)
    ax = [np.arange(lo[i] - 2 * h, hi[i] + 2 * h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    v, f, _, _ = marching_cubes(fn(G).astype(np.float32), 0.0)
    v = v * h + [a[0] for a in ax]

    def grad(P, e=h * .1):
        g = np.empty(P.shape)
        for i in range(3):
            d = np.zeros(3)
            d[i] = e
            g[:, i] = (fn(P + d) - fn(P - d)) / (2 * e)
        return g
    for _ in range(it):
        g = grad(v)
        v = v - g * np.clip(fn(v) / np.maximum((g * g).sum(1), 1e-3), -h, h)[:, None]
    n = grad(v)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    P = v[f]
    if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * n[f].mean(1)).sum() < 0:
        f = f[:, ::-1]
    return simplify(v, f.astype(np.int64), n, err, tris, nw)


def rbox(P, c, s, r):
    """signed distance of a rounded box: centre, half sizes, edge radius"""
    q = np.abs(P - np.asarray(c, float)) - (np.asarray(s, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def rot(P, axis, deg, c=(0, 0, 0)):
    """turn points about an axis through c (use the opposite angle to turn a solid)"""
    a, i = np.radians(deg), "xyz".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    Q = P - np.asarray(c, float)
    R = Q.copy()
    R[..., j] = Q[..., j] * np.cos(a) - Q[..., k] * np.sin(a)
    R[..., k] = Q[..., j] * np.sin(a) + Q[..., k] * np.cos(a)
    return R + c


def soft(v, f, deg=35):
    """vertex normals, split where faces meet at more than `deg`"""
    P = v[f]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ar = np.linalg.norm(fn, axis=1, keepdims=True)
    fu = fn / np.maximum(ar, 1e-12)
    key = np.round(v, 6)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.ravel()
    corner = vid[f].ravel()
    face = np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner, kind="stable")
    co, fa = corner[order], face[order]
    st = np.searchsorted(co, np.arange(co.max() + 2))
    cosl = np.cos(np.radians(deg))
    N = np.empty((len(f) * 3, 3))
    for c in range(len(st) - 1):
        a = fa[st[c]:st[c + 1]]
        U = fu[a]
        W = (U @ U.T >= cosl)
        N[order[st[c]:st[c + 1]]] = W @ fn[a]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    V = v[f].reshape(-1, 3)
    return V, np.arange(len(V)).reshape(-1, 3), N


def weld(v, f, n, *more):
    k = np.concatenate([np.round(v, 5), np.round(n, 3)] + [np.round(m, 5) for m in more], 1)
    _, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return (v[i], f, n[i], *[m[i] for m in more])


def lathe(prof, seg=48, deg=35, closed=False, a0=0., a1=360.):
    """profile [(r, x)] turned about the X axis; seen with x to the right and r up, the solid is to the RIGHT of the walk direction"""
    p = np.asarray(prof, float)
    full = a1 - a0 >= 360
    a = np.radians(np.linspace(a0, a1, seg + 1))
    m = len(p)
    v = np.stack([np.repeat(p[None, :, 1], seg + 1, 0), p[None, :, 0] * np.cos(a)[:, None], p[None, :, 0] * np.sin(a)[:, None]], -1)
    if full:
        v[-1] = v[0]
    v = v.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(seg), np.arange(m - 1 if not closed else m), indexing="ij")
    A, B = i * m + j, i * m + (j + 1) % m
    C, D = A + m, B + m
    f = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, C], -1).reshape(-1, 3)])
    P = v[f]
    f = f[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 1e-12]
    return v, f


def quad(P, uv=None):
    """grid of points (a, b, 3) -> v, f; front = P[a+] x P[b+]"""
    a, b = P.shape[:2]
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
    A = i * b + j
    f = np.concatenate([np.stack([A, A + b, A + b + 1], -1).reshape(-1, 3), np.stack([A, A + b + 1, A + 1], -1).reshape(-1, 3)])
    return P.reshape(-1, 3), f


def sweep(path, sec, up=(0, 0, 1), caps=True, scale=None):
    """section [(a, b)] (counter-clockwise, a sideways, b up) along a path"""
    p, s = np.asarray(path, float), np.asarray(sec, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    u = np.broadcast_to(np.asarray(up, float), p.shape)
    a = np.cross(t, u)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, t)
    k = np.ones(len(p)) if scale is None else np.asarray(scale, float)
    v = p[:, None] + a[:, None] * s[None, :, :1] * k[:, None, None] + b[:, None] * s[None, :, 1:] * k[:, None, None]
    m = len(s)
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(m), indexing="ij")
    A, B = i * m + j, i * m + (j + 1) % m
    f = np.concatenate([np.stack([A, B, B + m], -1).reshape(-1, 3), np.stack([A, B + m, A + m], -1).reshape(-1, 3)])[:, ::-1]
    if caps:
        c = np.array([[0, i, i + 1] for i in range(1, m - 1)])
        f = np.concatenate([f, c, (c + m * (len(p) - 1))[:, ::-1]])
    v = v.reshape(-1, 3)
    P = v[f]
    vol = (P[:, 0] * np.cross(P[:, 1], P[:, 2])).sum()
    if vol < 0 and caps:
        f = f[:, ::-1]
    return v, f


def move(v, t):
    return v + np.asarray(t, float)


# ---- wheels --------------------------------------------------------------------------------------------------------
RIMS = {  # n spokes; pairs = tangential half spread at hub and rim; w = half widths at hub and rim; dish = how far the face falls in toward the hub
    "split5": dict(n=5, pair=(.010, .034), w=(.0095, .0085), dish=.012, k=.012),
    "five": dict(n=5, pair=(0, 0), w=(.022, .017), dish=.018, k=.016),
    "seven": dict(n=7, pair=(0, 0), w=(.013, .013), dish=.014, k=.012),
    "ten": dict(n=10, pair=(0, 0), w=(.0095, .008), dish=.020, k=.010),
    "six": dict(n=6, pair=(0, 0), w=(.021, .023), dish=.008, k=.016),
    "multi": dict(n=14, pair=(0, 0), w=(.0075, .0065), dish=.016, k=.007),
    "yspoke": dict(n=5, pair=(.004, .058), w=(.012, .0085), dish=.014, k=.012),
    "cover": dict(n=8, disc="cover", pair=(0, 0), w=(0, 0), dish=.004, k=.01),  # plastic trim of a steel wheel
    "cover2": dict(n=15, disc="cover", pair=(0, 0), w=(0, 0), dish=.010, k=.01, slot=(.70, .125, .010)),
    "steel": dict(n=12, disc="steel", pair=(0, 0), w=(0, 0), dish=.030, k=.01),
    "fan": dict(n=10, pair=(.0030, .0175), w=(.0058, .0050), dish=.024, k=.007),
    "turbine": dict(n=9, pair=(0, 0), w=(.012, .016), dish=.010, k=.010, twist=.035),
}


def rim(kind, R, width, err=.0012, tris=2400):
    """alloy wheel, axis = X, outer face towards +X, centre of the wheel at the origin; R = rim edge radius"""
    d = RIMS[kind]
    n = d["n"]
    xo = width / 2 - .004  # outer lip
    face = xo - .012

    def disc(P):
        """pressed steel or a plastic cover: one shell with slots or holes"""
        x, r = P[..., 0], np.hypot(P[..., 1], P[..., 2])
        a = np.arctan2(P[..., 2], P[..., 1])
        t = r / R
        w = 2 * np.pi / n
        a = (a + w / 2) % w - w / 2
        if d["disc"] == "steel":
            z = face - .036 + .024 * np.exp(-((t - .52) / .17) ** 2) - .010 * np.exp(-(t / .22) ** 2) + .020 * np.clip((t - .80) / .2, 0, 1) ** 2
            hole = np.hypot(r * np.cos(a) - .66 * R, r * np.sin(a)) - .0145
        else:
            m, lr, lt = d.get("slot", (.76, .10, .024))
            z = face - .004 - d["dish"] * (1 - t) + .006 * np.sin(np.clip(t, 0, 1) * np.pi) + .0022 * np.cos(a * n) * np.clip(t * 2 - .5, 0, 1)
            hole = np.minimum(smax(np.abs(r * np.cos(a) - m * R) - lr * R, np.abs(r * np.sin(a)) - lt * (r / (m * R)), .012), 1)
        f = smax(np.abs(x - z) - .0035, r - (R - .012), .003)
        f = smin(f, smax(r - .030, np.abs(x - z) - .007, .006), .006)
        return smax(f, -hole, .004)

    def fn(P):
        if "disc" in d:
            return disc(P)
        x, r = P[..., 0], np.hypot(P[..., 1], P[..., 2])
        a = np.arctan2(P[..., 2], P[..., 1]) - d.get("twist", 0) / np.maximum(r, .03) * 0 - d.get("twist", 0) * (r / R) * 6
        w = 2 * np.pi / n
        a = (a + w / 2) % w - w / 2
        t = np.abs(np.sin(a)) * r if d["pair"][1] else np.sin(a) * r
        u = np.clip((r - .055) / (R - .075), 0, 1)
        zf = face - d["dish"] * (1 - u) ** 2 + .006 * np.sin(u * np.pi)
        th = .030 - .010 * u
        t0 = d["pair"][0] + (d["pair"][1] - d["pair"][0]) * u
        hw = d["w"][0] + (d["w"][1] - d["w"][0]) * u
        spoke = smax(np.abs(t - t0) - hw, np.abs(x - (zf - th / 2)) - th / 2, .010)
        spoke = smax(spoke, r - (R - .013), .004)
        hub = smax(r - .068, np.abs(x - (face - d["dish"] - .018)) - .020, .012)
        f = smin(spoke, hub, d["k"])
        # nut holes and the centre cap
        an = np.arctan2(P[..., 2], P[..., 1])
        an = (an + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5
        nut = np.hypot(r * np.cos(an) - .052, r * np.sin(an)) - .0115
        return smax(f, -smax(nut, -(x - (face - d["dish"] - .022)), .003), .004)
    v, f, nn = iso(fn, (xo - .05, -R - .004, -R - .004), (xo + .006, R + .004, R + .004), .0032, err, tris, nw=.1)
    return v, f, nn


def tyre_profile(R, r0, w, grooves=()):
    """closed section [(r, x)] from the inner bead over the tread to the outer bead; grooves: (x of the middle, width, depth) of channels round the tread"""
    h = w / 2
    half = [(r0 - .003, h - .012), (r0 + .008, h - .008), (r0 + .020, h - .0035), (r0 + (R - r0) * .52, h + .0015), (R - .026, h - .004), (R - .013, h - .011), (R - .005, h - .019), (R - .0016, h - .034)]
    for x, gw, d in sorted(grooves, reverse=True):  # square channels with a slight draft
        half += [(R, x + gw / 2), (R - d, x + gw / 2 - .0012), (R - d, x - gw / 2 + .0012), (R, x - gw / 2)]
    return half + [(R, 0)]


def tyre(R, r0, w, seg=64, grooves=()):
    """v, f, n, uv, kind: sidewall strips use the wall texture, the tread its own; both repeat around"""
    half = tyre_profile(R, r0, w, grooves)
    p = np.array([(r, -x) for r, x in half[:1] + half[3:4] + half[5:]] + [(r, x) for r, x in half[-2::-1]])  # inner wall coarser: hidden
    v, f = lathe(p, seg, 180)
    m = len(p)
    # normals along the section, smooth
    t = np.gradient(p, axis=0)
    N2 = np.stack([t[:, 1], -t[:, 0]], 1)  # (nr, nx)
    N2 /= np.linalg.norm(N2, axis=1, keepdims=True)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    n = np.stack([np.repeat(N2[None, :, 1], seg + 1, 0), N2[None, :, 0] * np.cos(a)[:, None], N2[None, :, 0] * np.sin(a)[:, None]], -1).reshape(-1, 3)
    P = v[f]
    if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * n[f].mean(1)).sum() < 0:
        n = -n if (n * (v * [0, 1, 1])).sum() < 0 else n
        P = v[f]
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * n[f].mean(1)).sum() < 0:
            f = f[:, ::-1]
    return v, f, n, a, p, m


def squash(v, zc, n=None):
    """weight on the tyre: flat on the ground, bulging above it; v relative to the wheel centre at height zc"""
    v = v.copy()
    z = v[:, 2] + zc
    k = np.clip(1 - z / .07, 0, 1) ** 2
    v[:, 0] += np.sign(v[:, 0]) * .009 * k * np.clip(np.abs(v[:, 0]) / .06, 0, 1)
    v[:, 2] = np.maximum(z, .0005) - zc
    return v
