"""The larger things along the kerb: ornamental lamps, shelters, shared bicycles, flags, advertising columns. Loaded by kerb.py, which builds them."""
import numpy as np
import kerb_sheet
import steel_sheet
from bicycle import bicycle
from panels import simplify
from parts import iso, lathe, rbox, rot
from pole import ring, up
from steel import rrect
from surf import smax, smin

GLOW, GLASS, AD = "lamp_glow", "kerb_glass", "kerb_ad"


# ================================================================ parts
def column(m, tag, prof, flutes=0, area="coat", col=None, at=(0, 0, 0), size=.5, deg=72, relief=None, sw=None, n=None):
    """turned iron with flutes: prof = [(z, r, how deep the flutes are here)], from the ground up"""
    p = np.array([(*q, 0)[:3] for q in prof], float)
    n = n or (max(flutes * 4, 26) if m.lod == 0 else m.seg(0, 13, 7))
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    c = np.cos(a * flutes) if flutes and m.lod == 0 else 0 * a
    r = p[:, 1:2] * (1 - p[:, 2:3] * (.5 - .5 * c))
    if m.lod:
        r = p[:, 1:2] * (1 - p[:, 2:3] * .5) * np.ones(n)
    if relief is not None and m.lod == 0:
        r = r + relief(np.meshgrid(a, p[:, 0])[0], p[:, :1] * np.ones(n))
    V = np.stack([r * np.cos(a), r * np.sin(a), p[:, :1] * np.ones(n)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(n), indexing="ij")
    A, B = i * n + j, i * n + (j + 1) % n
    F = np.concatenate([np.stack([A, B, B + n], -1).reshape(-1, 3), np.stack([A, B + n, A + n], -1).reshape(-1, 3)])
    P = V[F]
    F = F[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 1e-10]
    V, F, N = m.fin(V, F, deg)
    m.mesh(tag, area, V + np.asarray(at, float), F, N, size, col, sw)


def swell(m, prof, corner=50, k=4):
    """a profile with its curves filled in, for close by; corners that turn by more than `corner` degrees stay sharp"""
    if m.lod:
        return prof
    p = np.array(prof, float); d = np.diff(p, axis=0); t = d / np.linalg.norm(d, axis=1, keepdims=True)
    sharp = np.r_[True, (t[1:] * t[:-1]).sum(1) < np.cos(np.radians(corner)), True]
    tan = np.stack([t[0], *(t[1:] + t[:-1]), t[-1]]); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    out = []
    for i in range(len(d)):
        L = np.linalg.norm(d[i]); u = np.linspace(0, 1, k + 1)[:-1, None]
        a, b = (t[i] if sharp[i] else tan[i]) * L, (t[i] if sharp[i + 1] else tan[i + 1]) * L
        out.append((2 * u ** 3 - 3 * u ** 2 + 1) * p[i] + (u ** 3 - 2 * u ** 2 + u) * a + (3 * u ** 2 - 2 * u ** 3) * p[i + 1] + (u ** 3 - u ** 2) * b)
    return [tuple(q) for q in np.concatenate(out + [p[-1:]])]


def shade(m, tag, prof, at, ribs=0, col=(1, 1, 1), n=(40, 14, 7), deep=.03):
    """frosted glass that is lit at night; prof = [(z, r)] from below"""
    p = np.array(prof, float)
    k = m.seg(*n) if not (ribs and m.lod == 0) else ribs * 3
    a = np.linspace(0, 2 * np.pi, k + 1)[:-1]
    c = 1 - deep * (.5 - .5 * np.cos(a * ribs)) * (1 if m.lod == 0 else .5) if ribs else np.ones(k)
    V = np.stack([p[:, 1:] * c * np.cos(a), p[:, 1:] * c * np.sin(a), p[:, :1] * np.ones(k)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(k), indexing="ij")
    A, B = i * k + j, i * k + (j + 1) % k
    F = np.concatenate([np.stack([A, B, B + k], -1).reshape(-1, 3), np.stack([A, B + k, A + k], -1).reshape(-1, 3)])
    P = V[F]
    F = F[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 1e-10]
    V, F, N = m.fin(V, F, 80)
    m.add(tag, GLOW, m.bend(V + np.asarray(at, float)), F, N, steel_sheet.swatch("white", len(V)), col)


def leaves(m, tag, z, r, n, h, w, out, col, down=False, turn=0.):
    """ring of cast leaves that curl away at the tip"""
    if m.lod:
        return
    t = np.linspace(0, 1, 5)
    wid = np.array([.55, .95, 1., .72, .10]) * w / 2
    zz = (np.array([0, .32, .62, .88, .94]) * h) * (-1 if down else 1)
    rr = r + np.array([.0, .10, .28, .72, 1.]) * out
    V, F = [], []
    for i in range(n):
        a = 2 * np.pi * i / n + turn
        e, s = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        b = len(V)
        for k in range(5):
            for q, lift in ((-1, 0), (0, .10 * w), (1, 0)):
                V.append(np.r_[e * (rr[k] + lift) + s * q * wid[k], z + zz[k]])
        for k in range(4):
            for q in (0, 1):
                x = b + k * 3 + q
                F += [[x, x + 1, x + 4], [x, x + 4, x + 3]]
    V, F = np.array(V), np.array(F)
    if down:
        F = F[:, ::-1]
    for f in (F, F[:, ::-1]):
        P = V[f]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        N = np.zeros(V.shape)
        for k in range(3):
            np.add.at(N, f[:, k], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        m.mesh(tag, "coat", V, f, N, .5, col)


def scroll(p0, p1, turns=1.1, r=.10, n=22, side=1):
    """a volute that ends at p1, coming from p0: points in the x-z plane"""
    a = np.linspace(0, turns * 2 * np.pi, n)
    q = np.stack([np.cos(a), np.sin(a) * side], 1) * (r * (1 - .72 * a / a[-1]))[:, None]
    q = q - q[0]
    d = np.array([p1[0] - p0[0], p1[1] - p0[1]])
    s = np.linspace(0, 1, 8)[:-1, None]
    body = np.array(p0) + d * s + np.array([0, 1.]) * np.sin(np.pi * s) * .06 * side
    return np.concatenate([body, np.array(p1) + q])


def xz(p, y=0.):
    p = np.asarray(p, float)
    return np.stack([p[:, 0], np.full(len(p), y), p[:, 1]], 1)


def lathed(m, tag, prof, at, col=None, sw=None, n=(20, 9, 5), area="coat"):
    """prof = [(z, r)] from below, any slot of the sheet"""
    m.turned_(tag, None if sw else area, [(r, z) for z, r in prof[::-1]], at, n, .5, col, sw, 42)


# ================================================================ lamps
def lamp_acorn(m, v):
    k = m.k
    c = np.array(k.get("paint", (.016, .042, .030)))
    if v == 2:
        m.shaft(0, 3.74, lambda z: .052 - .004 * z, (16, 9, 5), (1., 3, 9), low=False)
        m.footing("plate", .055)
        m.turned_("head", "coat", [(0, .075), (.10, .070), (.27, .035), (.300, .012), (.300, -.012), (.285, -.020), (.262, -.020)], (0, 0, 3.80), (36, 16, 8), .5, (.33, .35, .36))
        m.turned_("neck", "coat", [(.06, .02), (.09, -.01), (.050, -.10)], (0, 0, 3.80), (20, 9, 0), .5, (.33, .35, .36)) if m.lod < 2 else None
        n = m.seg(36, 16, 8)
        a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
        V = np.concatenate([np.stack([R * np.cos(a), R * np.sin(a), np.full(n, 3.779)], 1) for R in (.264, .085)])
        i, j = np.arange(n), (np.arange(n) + 1) % n
        F = np.concatenate([np.stack([i, i + n, j + n], 1), np.stack([i, j + n, j], 1)])
        m.add("lens", GLOW, m.bend(V), F, np.tile([0, 0, -1.], (len(V), 1)), steel_sheet.swatch("white", len(V)), (1, 1, 1))
        m.stickers(k.get("paper", 1), .0465)
        return
    base = [(0, .185), (.05, .185), (.058, .172), (.10, .165), (.24, .150, .05), (.40, .125, .06), (.44, .140), (.47, .140), (.50, .112), (.56, .098), (.60, .104), (.63, .104), (.66, .078)]
    column(m, "column", base, 8, col=c, deg=50)
    column(m, "column", [(.655, .066, .10), (.9, .064, .16), (2.4, .053, .16), (3.10, .047, .10)], 10, col=c)
    column(m, "column", [(3.08, .050), (3.11, .066), (3.15, .066), (3.18, .050), (3.26, .056), (3.34, .088), (3.42, .118), (3.45, .126), (3.48, .118), (3.49, .100)], 0, col=c, deg=50)
    leaves(m, "leaf", 3.19, .050, 8, .20, .046, .050, c * 1.15)
    leaves(m, "leaf", .60, .076, 8, .16, .060, .012, c * 1.1)
    if v == 1:
        a = np.linspace(-.42 * np.pi, .5 * np.pi, m.seg(13, 7, 5))
        shade(m, "globe", [(3.80 + .215 * np.sin(x) + .0, max(.215 * np.cos(x), 0)) for x in a], (0, 0, -.015 + .0), 0, (.97, .97, .95), (30, 14, 7))
        lathed(m, "collar", [(3.46, .112), (3.55, .120), (3.60, .108), (3.605, .098)], (0, 0, 0), c)
    else:
        shade(m, "globe", [(3.48, .095), (3.52, .130), (3.60, .165), (3.70, .186), (3.82, .194), (3.92, .186), (3.99, .168)], (0, 0, 0), 26, (.96, .97, .95), deep=.045)
        lathed(m, "cap", [(3.965, .182), (3.975, .188), (3.990, .186), (4.05, .150), (4.12, .085), (4.15, .040), (4.17, .026), (4.19, .040), (4.215, .034), (4.25, .010), (4.27, 0)], (0, 0, 0), c, n=(26, 12, 6))
        for i in range(4 if m.lod == 0 else 0):  # straps that hold the glass
            a = i * np.pi / 2 + .4
            p = np.array([(3.47, .120), (3.55, .160), (3.70, .196), (3.84, .203), (3.98, .186)])
            m.tube("strap", np.stack([p[:, 1] * np.cos(a), p[:, 1] * np.sin(a), p[:, 0]], 1), .0040, (5, 3, 3), "coat", c)
    m.stickers(k.get("paper", 0), .0585, (1.2, 1.9))
    m.footing("joint", .185)


def lamp_golden_triangle(m, v):
    k = m.k
    c = np.array(k.get("paint", (.030, .060, .040)))
    g = c * np.array(k.get("hi", (1.5, 1.35, 1.0)))
    column(m, "base", [(0, .285), (.07, .285), (.08, .262), (.14, .255), (.17, .232), (.58, .205, .05), (.63, .222), (.67, .222), (.70, .190), (.78, .158), (.84, .165), (.87, .150), (.95, .112)], 8, col=c, deg=48)
    leaves(m, "leaf", .20, .222, 8, .34, .120, .014, g)
    leaves(m, "leaf", .88, .108, 10, .24, .062, .030, g)
    column(m, "column", [(.94, .098, .10), (1.2, .095, .15), (2.6, .080, .15), (3.95, .066, .15), (4.02, .066)], 14, col=c)
    column(m, "column", [(2.30, .086), (2.33, .100), (2.37, .100), (2.40, .086)], 0, col=g, deg=48)
    column(m, "column", [(4.0, .068), (4.03, .088), (4.07, .088), (4.10, .070), (4.24, .080), (4.33, .115), (4.37, .118), (4.40, .085), (4.52, .056), (4.80, .046), (4.86, .070), (4.90, .070), (4.94, .040), (5.02, .030), (5.08, .052), (5.14, .058), (5.20, .044), (5.27, .012), (5.33, 0)], 0, col=c, deg=48)
    leaves(m, "leaf", 4.10, .070, 10, .22, .050, .060, g)
    for s in (-1, 1):
        for y in ((0,) if m.lod else (-.018, .018)):
            m.tube("arm", xz(scroll((0, 4.42), (s * .30, 4.36), 1.25, .10 * s, m.seg(22, 8, 4), 1), y), .020, (8, 5, 3), "coat", c)
        t = np.linspace(0, 1, m.seg(12, 6, 3))
        p = np.array([(0, 4.30), (s * .22, 4.18), (s * .50, 4.20), (s * .55, 4.60)])
        b = (1 - t)[:, None] ** 3 * p[0] + 3 * ((1 - t) ** 2 * t)[:, None] * p[1] + 3 * ((1 - t) * t ** 2)[:, None] * p[2] + t[:, None] ** 3 * p[3]
        m.tube("arm", xz(b), .026, (10, 6, 3), "coat", c)
        lathed(m, "cup", [(4.52, .030), (4.56, .044), (4.59, .044), (4.62, .034), (4.68, .075), (4.72, .108), (4.745, .112), (4.75, .095)], (s * .55, 0, 0), c, n=(22, 10, 5))
        leaves(m, "leaf", 4.60, .034, 6, .12, .045, .060, g) if False else None
        shade(m, "globe", [(4.74, .092), (4.78, .140), (4.85, .172), (4.93, .180), (5.02, .160), (5.09, .115), (5.13, .060)], (s * .55, 0, 0), 20, (.96, .96, .93), deep=.05)
        lathed(m, "finial", [(5.115, .075), (5.13, .080), (5.145, .060), (5.17, .024), (5.20, .032), (5.23, .020), (5.26, 0)], (s * .55, 0, 0), g, n=(14, 7, 4))
    m.stickers(k.get("paper", 0), .092, (1.3, 2.1))
    m.footing("joint", .285)


class Relief:
    """Low relief as heights over a sheet of X x Z metres, made from limbs, plates and rings that swell like clay."""

    def __init__(self, X, Z, px=.00165):
        self.px, self.w, self.h = px, int(X / px), int(Z / px)
        self.a = np.zeros((self.h, self.w))

    def put(self, x0, x1, z0, z1, fn):
        """fn(x, z) -> height, in the window x0..x1, z0..z1; it goes round the column"""
        i, k = np.arange(int(x0 / self.px), int(x1 / self.px) + 1), np.arange(max(0, int(z0 / self.px)), min(self.h, int(z1 / self.px) + 1))
        if not len(k):
            return
        q = np.ix_(k, i % self.w)
        self.a[q] = np.maximum(self.a[q], fn(i * self.px + 0 * k[:, None], k[:, None] * self.px + 0. * i))

    def limb(self, a, b, ra, rb, lift=.35, k=.65):
        (ax, az), (bx, bz) = a, b
        r = max(ra, rb)

        def fn(x, z):
            t = np.clip(((x - ax) * (bx - ax) + (z - az) * (bz - az)) / max((bx - ax) ** 2 + (bz - az) ** 2, 1e-9), 0, 1)
            d = np.hypot(x - ax - t * (bx - ax), z - az - t * (bz - az)) / (ra + (rb - ra) * t)
            return np.where(d < 1, lift + k * np.sqrt(np.clip(1 - d * d, 0, 1)), 0)
        self.put(min(ax, bx) - r, max(ax, bx) + r, min(az, bz) - r, max(az, bz) + r, fn)

    def path(self, P, r, lift=.35, k=.65):
        for i in range(len(P) - 1):
            self.limb(P[i], P[i + 1], r[i], r[i + 1], lift, k)

    def ring(self, c, r, t, lift=.5):
        self.put(c[0] - r - t, c[0] + r + t, c[1] - r - t, c[1] + r + t, lambda x, z: np.where((e := np.abs(np.hypot(x - c[0], z - c[1]) - r) / t) < 1, lift + .4 * np.sqrt(np.clip(1 - e * e, 0, 1)), 0))

    def plate(self, P, lift=.45, soft=.03, fold=None):
        """a filled outline with rounded edges; fold(x, z) lays folds on it"""
        P = np.asarray(P, float)

        def fn(x, z):
            d, inside = np.full(x.shape, 9.), np.zeros(x.shape, bool)
            for (ax, az), (bx, bz) in zip(P, np.roll(P, -1, 0)):
                t = np.clip(((x - ax) * (bx - ax) + (z - az) * (bz - az)) / max((bx - ax) ** 2 + (bz - az) ** 2, 1e-9), 0, 1)
                d = np.minimum(d, np.hypot(x - ax - t * (bx - ax), z - az - t * (bz - az)))
                inside ^= ((az > z) != (bz > z)) & (x < (bx - ax) * (z - az) / (bz - az + 1e-12) + ax)
            e = 1 - np.clip(d / soft, 0, 1)
            return np.where(inside, lift * .55 + lift * .45 * np.sqrt(np.clip(1 - e * e, 0, 1)) + (fold(x, z) if fold else 0), 0)
        self.put(P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), fn)


def walker(R, x, z, s, g, far=0.):
    """somebody on foot, bent forward, hat on, a rifle or a staff in the hand; goes towards -x"""
    q = lambda a, b: (x + a * s, z + b * s)
    p = g.uniform(-.03, .03); L = .42 - far
    R.path([q(.02, .46), q(-.07 + p, .25), q(-.10 + p, .03)], [.052 * s, .040 * s, .028 * s], L)
    R.path([q(.03, .46), q(.08 - p, .25), q(.17 - p, .05)], [.050 * s, .038 * s, .026 * s], L - .10)
    R.limb(q(-.13 + p, .015), q(-.08 + p, .02), .018 * s, .022 * s, L); R.limb(q(.12 - p, .02), q(.18 - p, .03), .018 * s, .022 * s, L - .1)
    fold = lambda u, w: .05 * np.sin((u - x) * 150 / s + 6 * np.sin(w * 9)) * np.clip((z + .5 * s - w) * 6, 0, 1)
    R.plate([q(-.075, .72), q(.075, .74), q(.105, .50), q(.12, .34), q(-.095, .34), q(-.075, .52)], L + .22, .035 * s, fold)
    R.path([q(-.03, .70), q(-.12, .56), q(-.16, .62)], [.034 * s, .028 * s, .020 * s], L + .30)
    R.limb(q(-.035, .80), q(-.03, .84), .042 * s, .042 * s, L + .15); R.limb(q(-.085, .865), q(.035, .885), .013 * s, .013 * s, L + .25); R.limb(q(-.03, .89), q(-.02, .905), .034 * s, .030 * s, L + .2)
    if g.random() < .6:
        R.limb(q(-.20, .54), q(.13, .80), .011 * s, .014 * s, L + .35, .3)
    else:
        R.limb(q(-.165, .02), q(-.16, .86), .009 * s, .010 * s, L + .1, .4)


def beast(R, x, z, s, g, ox=False, rider=False, far=0.):
    """an ox under the yoke or a horse, with somebody on it"""
    q = lambda a, b: (x + a * s, z + b * s)
    L, p = .45 - far, g.uniform(-.04, .04)
    for (ax, ph, back) in ((-.20, p, 0), (.21, -p, 0), (-.16, -p - .05, .14), (.25, p + .05, .14)):
        k = .02 if ax > 0 else -.02
        R.path([q(ax, .42), q(ax + ph + k, .22), q(ax + ph * 1.6 - k * .5, .03)], [(.070 if ox else .062) * s, .030 * s, .019 * s], L - back)
        R.limb(q(ax + ph * 1.6 - k * .5 - .015, .015), q(ax + ph * 1.6 - k * .5 + .012, .018), .020 * s, .022 * s, L - back)
    R.path([q(-.22, .48), q(0, .46), q(.22, .50)], [(.125 if ox else .112) * s, (.130 if ox else .108) * s, (.112 if ox else .118) * s], L + .10, .5)
    if ox:
        R.path([q(-.26, .54), q(-.36, .52)], [.085 * s, .070 * s], L + .12); R.path([q(-.38, .52), q(-.47, .42)], [.056 * s, .036 * s], L + .2)
        R.path([q(-.38, .57), q(-.44, .62), q(-.45, .69)], [.016 * s, .013 * s, .006 * s], L + .3); R.limb(q(-.31, .66), q(-.27, .38), .020 * s, .018 * s, L + .4, .3)
    else:
        R.path([q(-.24, .54), q(-.34, .68), q(-.39, .78)], [.088 * s, .058 * s, .046 * s], L + .12); R.path([q(-.40, .78), q(-.50, .67)], [.044 * s, .026 * s], L + .2)
        R.limb(q(-.375, .82), q(-.37, .86), .013 * s, .006 * s, L + .2)
        for i in range(6):
            R.limb(q(-.36 + .026 * i, .80 - .045 * i), q(-.31 + .026 * i, .73 - .045 * i), .013 * s, .007 * s, L + .34, .3)
    R.path([q(.31, .54), q(.37, .42), q(.36, .22)], [.022 * s, .026 * s, .010 * s], L)
    if rider:
        R.path([q(-.02, .56), q(-.10, .40), q(-.07, .24)], [.044 * s, .034 * s, .022 * s], L + .38)
        R.plate([q(-.07, .84), q(.06, .85), q(.085, .56), q(-.06, .55)], L + .36, .035 * s, lambda u, w: .04 * np.sin((u - x) * 130 / s))
        R.limb(q(-.02, .92), q(-.015, .955), .040 * s, .040 * s, L + .3)
        R.limb(q(-.075, .985), q(.045, 1.0), .013 * s, .013 * s, L + .4); R.limb(q(-.02, 1.0), q(-.01, 1.015), .034 * s, .030 * s, L + .35)
        R.path([q(-.03, .80), q(-.13, .70), q(-.19, .72)], [.028 * s, .022 * s, .016 * s], L + .42); R.limb(q(-.27, .42), q(-.12, 1.02), .009 * s, .009 * s, L + .45, .3)


def wagon(R, x, z, s, g):
    """a covered wagon: canvas over hoops, box, wheels with spokes, the pole in front"""
    q = lambda a, b: (x + a * s, z + b * s)
    t = np.linspace(0, np.pi, 26)
    top = [q(-.44 * np.cos(a) * (1 + .10 * np.sin(a)), .40 + .52 * np.sin(a) ** .62) for a in t]
    R.plate(top + [q(.44, .38), q(-.44, .38)], .62, .06 * s, lambda u, w: .10 * np.abs(np.cos((u - x) / s * np.pi / .22 * (1 - .25 * np.clip((w - z) / s - .4, 0, .5)))) ** 6 + .03 * np.sin((w - z) * 60 / s))
    R.plate([q(-.46, .42), q(.46, .42), q(.42, .27), q(-.42, .27)], .75, .012 * s, lambda u, w: .05 * (np.abs(((w - z) / s * 20) % 1 - .5) < .06) * -1)
    R.limb(q(-.42, .24), q(-.72, .22), .016 * s, .012 * s, .6, .3)
    for c, r in (((-.29, .165), .155), ((.27, .19), .180)):
        R.ring(q(*c), r * s, .021 * s, .80); R.limb(q(*c), q(*c), .036 * s, .036 * s, .9, .3)
        o = g.uniform(0, 1)
        for i in range(10):
            a = i * np.pi / 5 + o
            R.limb(q(*c), q(c[0] + r * np.cos(a), c[1] + r * np.sin(a)), .010 * s, .009 * s, .72, .25)


def frieze(seed, X, Z):
    """The march to the west round the foot of the lamp: people on foot, oxen, a wagon, riders, hills behind; heights 0 .. 1.3 over (z, x)"""
    from scipy.ndimage import gaussian_filter
    g = np.random.default_rng(seed)
    R = Relief(X, Z)
    x = np.arange(R.w) * R.px / X * 2 * np.pi
    hill = .52 + .10 * np.sin(2 * x + g.uniform(0, 6)) + .07 * np.sin(5 * x + g.uniform(0, 6)) + .03 * np.sin(11 * x)
    z = np.arange(R.h)[:, None] * R.px / Z
    R.a = np.maximum(R.a, .16 * np.clip((hill - z) * 9, 0, 1) + .05 * np.clip((hill - .16 + .05 * np.sin(3 * x) - z) * 12, 0, 1))
    s, z0 = Z * .84, Z * .07
    order = [("walker", .24), ("ride", .64), ("ox", .80), ("wagon", .88), ("walker", .22)]
    k = X / (sum(w for _, w in order) * s); s_ = s * min(k, 1.12); at = g.uniform(0, X)
    for what, w in order:
        c = at + w * s_ / 2
        if what == "walker":
            walker(R, c, z0, s_ * g.uniform(.90, 1.0), g)
        elif what == "ride":
            beast(R, c, z0, s_ * .86, g, rider=True)
        elif what == "ox":
            beast(R, c + .13 * s_, z0 + .02 * s, s_ * .80, g, ox=True, far=.22); beast(R, c, z0, s_ * .84, g, ox=True)
        else:
            wagon(R, c, z0, s_ * .92, g)
        at += w * s_ * k / min(k, 1.12)
    ground = Z * .07 + .012 * np.sin(4 * x) + .008 * np.sin(13 * x + 1)
    R.a = np.maximum(R.a, np.where(z * Z < ground, .55 + .3 * np.sqrt(np.clip(1 - (z * Z / ground) ** 2, 0, 1)), 0))
    pad = np.concatenate([R.a[:, -16:], R.a, R.a[:, :16]], 1)
    return gaussian_filter(pad, 1.1)[:, 16:-16]


def lamp_path_of_gold(m, v):
    k = m.k
    c = np.array(k.get("paint", (.112, .080, .043)))
    d = c * .72
    fine = 56 if m.lod == 0 else None
    column(m, "base", swell(m, [(0, .43), (.10, .43), (.115, .41), (.16, .40), (.20, .375), (.30, .365), (.34, .385), (.40, .385), (.43, .350), (.52, .330)]), 0, col=d, deg=48, n=fine)
    z0, z1 = .51, 1.35
    if m.lod == 0:
        r0 = lambda z: .318 - .02 * (z - .52)
        fr = frieze(5 + k["seed"] % 3, 2 * np.pi * .31, z1 - z0)
        n, h = 420, 150
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1)[:-1], np.linspace(z0, z1, h))
        from scipy.ndimage import map_coordinates
        up_ = map_coordinates(np.pad(fr, ((0, 0), (0, 2)), mode="wrap"), [(z - z0) / (z1 - z0) * (fr.shape[0] - 1), a / (2 * np.pi) * fr.shape[1]], order=1)
        r = r0(z) + .026 * up_
        V = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
        N = np.cross((np.roll(V, -1, 1) - np.roll(V, 1, 1)).reshape(-1, 3), np.gradient(V, axis=0).reshape(-1, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
        i, j = np.meshgrid(np.arange(h - 1), np.arange(n), indexing="ij"); A, B = i * n + j, i * n + (j + 1) % n
        F = np.concatenate([np.stack([A, B, B + n], -1).reshape(-1, 3), np.stack([A, B + n, A + n], -1).reshape(-1, 3)])
        V, F, N = simplify(V.reshape(-1, 3), F, N, .001, 0, .02)
        # what lies deep holds the dirt, what stands out is rubbed
        m.mesh("relief", "coat", V, F, N, .5, lambda P: c * (.58 + .52 * np.clip((np.hypot(P[:, 0], P[:, 1]) - r0(P[:, 2])) / .026, 0, 1.15))[:, None])
    else:
        column(m, "relief", [(z, .328 - .02 * (z - .52)) for z in np.linspace(z0, z1, 2)], 0, col=c, n=m.seg(0, 13, 7), deg=80)
    column(m, "base", swell(m, [(1.325, .290), (1.33, .325), (1.35, .335), (1.40, .345), (1.44, .335), (1.47, .300), (1.55, .265), (1.62, .232), (1.66, .245), (1.70, .245), (1.73, .205)]), 0, col=d, deg=48, n=fine)
    leaves(m, "leaf", 1.72, .186, 12, .42, .095, .030, c * 1.15)
    column(m, "column", [(1.70, .176, .06), (1.9, .172, .13), (4.5, .148, .13), (7.6, .118, .13), (7.75, .118)], 16, col=c)
    column(m, "column", [(7.7, .120), (7.74, .150), (7.80, .150), (7.84, .125), (8.02, .135), (8.16, .185), (8.21, .190), (8.25, .150), (8.32, .110), (8.75, .082), (8.80, .115), (8.86, .115), (8.90, .080), (9.02, .070), (9.12, .120), (9.17, .135), (9.20, .120)], 0, col=c, deg=48)
    leaves(m, "leaf", 7.84, .124, 12, .30, .072, .080, c * 1.2)
    glass = (1., .74, .40)

    def urn(x, z0, s=1.):
        P = lambda q: [(z0 + z * s, r * s) for z, r in q]
        lathed(m, "cup", P([(-.30, .045), (-.27, .075), (-.24, .075), (-.21, .045), (-.12, .090), (-.05, .150), (-.02, .158), (0, .140)]), (x, 0, 0), c, n=(24, 10, 5))
        shade(m, "globe", P([(-.01, .136), (.04, .180), (.13, .215), (.24, .218), (.36, .185), (.45, .140), (.50, .120)]), (x, 0, 0), 12, glass, deep=.035)
        lathed(m, "crown", P([(.485, .135), (.50, .146), (.52, .138), (.56, .100), (.62, .058), (.66, .026), (.69, .040), (.73, .036), (.78, .010), (.84, 0)]), (x, 0, 0), c, n=(22, 9, 5))
        if m.lod == 0:
            for i in range(6):
                a = i * np.pi / 3
                p = np.array(P([(-.02, .152), (.05, .188), (.14, .222), (.25, .225), (.37, .191), (.50, .140)]))
                m.tube("rib", np.stack([x + p[:, 1] * np.cos(a), p[:, 1] * np.sin(a), p[:, 0]], 1), .0065, (5, 3, 3), "coat", c)
    for s in (-1, 1):
        t = np.linspace(0, 1, m.seg(14, 6, 3))[:, None]
        p = np.array([(0, 8.42), (s * .34, 8.14), (s * .74, 8.02), (s * .75, 8.42)])
        b = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]
        m.tube("arm", xz(b), .040, (10, 6, 3), "coat", c)
        if m.lod < 2:
            m.tube("arm", xz(scroll((s * .02, 8.62), (s * .36, 8.50), 1.3, .13 * s, m.seg(22, 9, 4))), .024, (8, 5, 3), "coat", c)
        urn(s * .75, 8.70, .92)
    urn(0, 9.36, 1.05)
    k.update(r=.152)
    if m.lod < 2:  # what the trolley wires hang on
        lathed(m, "band", [(6.56, .134), (6.565, .140), (6.635, .140), (6.64, .134)], (0, 0, 0), None, "zinc")
        m.box("eye", "zinc", (0, -.155, 6.60), (.014, .030, .020), .003)
    m.stickers(k.get("paper", 2), .175, (1.95, 2.5))
    m.footing("joint", .43)


def lamp_dragon(m, v):
    k = m.k
    c, gold = np.array((.018, .075, .045)), (1., .95, .85)
    column(m, "base", [(0, .26), (.10, .26), (.12, .235), (.50, .200), (.54, .222), (.60, .222), (.63, .170), (.72, .120)], 8, col=c, deg=48)
    column(m, "column", [(.70, .100), (4.05, .070), (4.10, .095), (4.16, .095), (4.20, .075), (4.34, .120), (4.38, .120)], 0, col=c, deg=48)
    for w in (0, np.pi):  # two dragons up the pole
        t = np.linspace(0, 1, m.seg(64, 18, 8))
        a = w + t * 2 * np.pi * 1.75
        z = .80 + t * 2.95
        R = np.interp(z, (.7, 4.05), (.100, .070)) + .032
        b = np.interp(t, (0, .10, .75, .90, 1), (.008, .030, .036, .026, .034))
        r_ = R + .010 * np.sin(t * 40) * (m.lod == 0)
        p = np.stack([r_ * np.cos(a), r_ * np.sin(a), z], 1)
        from parts import sweep
        q = p[:, :2] / np.linalg.norm(p[:, :2], axis=1, keepdims=True)
        V, F = sweep(p, ring(1., m.seg(10, 5, 3)), up=np.c_[q, 0 * t], scale=b)
        V, F, N = m.fin(V, F, 70)
        m.mesh("dragon", None, V, F, N, col=gold, sw="gold")
        if m.lod == 0:  # crest, legs, head
            for i in range(4, 60, 2):
                e = np.r_[q[i], 0]
                m.box("dragon", "gold", tuple(p[i] + e * (b[i] + .010)), (.006, .006, .016), .002)
            for i in (16, 24, 40, 48):
                s = np.array([-q[i, 1], q[i, 0], 0]) * .07
                m.tube("dragon", [p[i], p[i] + s + [0, 0, -.05], p[i] + s * 1.3 + [0, 0, -.12]], .012, (6, 4, 3), sw="gold")
            e, o = np.r_[q[-1], 0], p[-1]
            T = np.array([-q[-1, 1], q[-1, 0], 0])

            def head(P):
                x, y, z = (P - o) @ T, (P - o) @ e, P[..., 2] - o[2]
                h = smin(np.linalg.norm(np.stack([x / 1.2, y, z], -1), axis=-1) - .044, rbox(np.stack([x, y, z], -1), (.075, .012, -.004), (.045, .022, .013), .010), .02)
                h = smin(h, rbox(np.stack([x, y, z], -1), (.066, .010, -.040), (.036, .018, .007), .006), .008)
                return h
            m.solid("dragon", None, head, o - .14, o + .14, .009, .0008, sw="gold", col=gold)
            for s in (-1, 1):
                m.tube("dragon", [o + [0, 0, .03], o - T * .05 + [0, 0, .09] + e * s * .02, o - T * .10 + [0, 0, .11] + e * s * .04], .007, (5, 3, 3), sw="gold")
    # lantern
    a = np.arange(6) * np.pi / 3
    hexa = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(6, z)], 1)
    red = (.50, .030, .022)

    def ringband(z0, r0, z1, r1, col=None, sw=None, slot=None):
        A, B = hexa(r0, z0), hexa(r1, z1)
        for i in range(6):
            j = (i + 1) % 6
            V = np.array([A[i], A[j], B[j], B[i]])
            n = np.cross(V[1] - V[0], V[3] - V[0]); n /= np.linalg.norm(n)
            if slot:
                m.add("lantern", slot, m.bend(V), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)), steel_sheet.swatch("white", 4), col)
            else:
                m.add("lantern", "kerb", m.bend(V), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)), kerb_sheet.swatch(sw, 4), col)
    ringband(4.38, .12, 4.48, .30, red, "white"); ringband(4.48, .30, 4.53, .31, gold, "gold")
    ringband(4.53, .285, 5.12, .305, (1., .42, .22), slot=GLOW)
    ringband(5.12, .315, 5.17, .325, gold, "gold")
    if m.lod < 2:
        for i in range(6):
            p, q = hexa(.292, 4.53)[i], hexa(.312, 5.12)[i]
            m.tube("lantern", [p, q], .013, (6, 4, 3), sw="gold")
            for t in (.30, .70):
                u = [hexa(.290, 4.53)[z] * (1 - t) + hexa(.310, 5.12)[z] * t for z in (i, (i + 1) % 6)]
                m.tube("lantern", u, .006, (4, 3, 3), sw="gold")
    for z0, r0, h in ((5.17, .46, .20), (5.40, .26, .16)):  # roofs with turned-up corners
        n = m.seg(8, 3, 1)
        ringband(z0 - .02, r0 * .62, z0, r0 * .97, red, "white")
        for i in range(6):
            t = np.linspace(0, 1, n + 1)
            e0, e1 = hexa(r0, z0)[i], hexa(r0, z0)[(i + 1) % 6]
            s = np.linspace(0, 1, 5 if m.lod == 0 else 3)
            G = []
            for x in s:
                e = e0 * (1 - x) + e1 * x
                e = e + [0, 0, .075 * (2 * x - 1) ** 4 * (r0 / .46)]
                G.append(np.stack([e * [1 - y * .72, 1 - y * .72, 1] + [0, 0, h * y ** 1.7 - (e[2] - z0) * y] for y in t]))
            G = np.array(G)
            V = G.reshape(-1, 3)
            w = n + 1
            F = np.array([f for x in range(len(s) - 1) for y in range(n) for f in ([x * w + y, (x + 1) * w + y, (x + 1) * w + y + 1], [x * w + y, (x + 1) * w + y + 1, x * w + y + 1])])
            V_, F_, N_ = m.fin(np.concatenate([V]), F, 50)
            if (N_[:, 2]).sum() < 0:
                F_, N_ = F_[:, ::-1], -N_
            m.mesh("roof", "coat", V_, F_, N_, .5, c * 1.2)
            if m.lod == 0:
                m.tube("roof", G[0], .012, (6, 4, 3), sw="gold")
                lathed(m, "bell", [(-.075, .024), (-.07, .026), (-.03, .017), (-.01, .006), (0, 0)], G[0][0] - [0, 0, .01], gold, "gold", n=(10, 6, 4))
    lathed(m, "finial", [(5.54, .08), (5.57, .085), (5.60, .045), (5.64, .035), (5.70, .055), (5.75, .040), (5.82, .006), (5.86, 0)], (0, 0, 0), gold, "gold")
    m.footing("joint", .26)


# ================================================================ bus shelter
def bus_shelter(m, v):
    L, D, H = (4.3, 1.5, 2.6) if v < 2 else (2.9, 1.5, 2.6)
    yb = .52
    grey = (.36, .38, .40)
    n_ = 3 if v < 2 else 2
    xs = np.linspace(-L / 2 + .12, L / 2 - .12, n_ + 1)
    for x in xs:
        m.box("frame", "grey", (x, yb, 1.20), (.030, .030, 1.20), .004, grey)
        m.box("frame", "grey", (x, yb, .010), (.085, .085, .010), .002, grey)
        for a in (-1, 1):
            m.nut((x + a * .06, yb - .06, .020), (0, 0, 1), .009, "rusty")
        # curved arm that carries the roof out over the sidewalk
        t = np.linspace(0, 1, m.seg(10, 5, 2))[:, None]
        p = np.array([(yb, 2.30), (yb - .05, 2.52), (yb - .70, 2.56), (yb - 1.42, 2.60)])
        b = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]
        m.tube("frame", np.stack([np.full(len(b), x), b[:, 0], b[:, 1]], 1), .024, (10, 6, 4), "coat", grey)
    for z in (.36, 2.30):
        m.box("frame", "grey", (0, yb, z), (L / 2 - .10, .018, .022), .003, grey)
    for y, z in ((yb + .10, 2.50), (yb - 1.40, 2.62)):
        m.tube("frame", [(-L / 2, y, z), (L / 2, y, z)], .028, (10, 6, 4), "coat", grey)
    # wavy red roof
    nx, ny = m.seg(96, 20, 8), m.seg(5, 2, 1)
    X, Y = np.meshgrid(np.linspace(-L / 2 - .05, L / 2 + .05, nx + 1), np.linspace(yb + .12, yb - 1.45, ny + 1), indexing="ij")
    w = .022 if m.lod < 2 else 0
    Z = np.interp(Y, (yb - 1.45, yb - .5, yb + .12), (2.665, 2.640, 2.56)) + w * np.sin(X * 2 * np.pi / .36) + .010 * np.sin(X * 1.3 + Y)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    I = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)).ravel()
    F = np.concatenate([np.stack([I, I + 1, I + ny + 2], 1), np.stack([I, I + ny + 2, I + ny + 1], 1)])
    P = V[F]
    if np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2].sum() < 0:
        F = F[:, ::-1]
    N = np.zeros(V.shape)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    q = kerb_sheet.swatch("white", len(V))
    m.add("roof", "roof_red", V, F, N, q, (1, 1, 1))
    m.add("roof", "roof_red", V - [0, 0, .008], F[:, ::-1], -N, q, (1, 1, 1))
    m.box("film", "dark", (0, yb - .66, 2.662), (L / 2 - .4, .30, .002), .0005, (3, 3, 4))
    # panes at the back
    for i in range(n_):
        x0, x1 = xs[i] + .045, xs[i + 1] - .045
        c, w_ = (x0 + x1) / 2, (x1 - x0) / 2
        g = np.array([(x0, yb, .42), (x1, yb, .42), (x1, yb, 2.24), (x0, yb, 2.24)])
        for s in (-1, 1):
            f = np.array([[0, 1, 2], [0, 2, 3]])
            m.add("glass", GLASS, g + [0, s * .004, 0], f if s < 0 else f[:, ::-1], np.tile([0, s, 0.], (4, 1)), kerb_sheet.swatch("white", 4), (1, 1, 1))
        if m.lod == 0:
            for z in (.70, 1.96):
                for x in (x0 - .008, x1 + .008):
                    m.box("clip", "steel", (x, yb, z), (.020, .012, .028), .002)
            q = np.arange(x0 + .04, x1 - .03, .05)  # two rows of etched dots, so that nobody walks into the pane
            for z, o in ((1.02, 0), (1.06, .025), (1.60, 0), (1.64, .025)):
                V = np.concatenate([np.array([(x + o - .007, yb - .0048, z - .007), (x + o + .007, yb - .0048, z - .007), (x + o + .007, yb - .0048, z + .007), (x + o - .007, yb - .0048, z + .007)]) for x in q])
                F = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * j for j in range(len(q))])
                m.mesh("etch", None, V, F, np.tile([0, -1., 0], (len(V), 1)), col=(.42, .44, .44), sw="white")
        if i == 0:
            m.box("map", "grey", (c, yb - .022, 1.45), (.40, .012, .50), .004, grey)
            m.panel("map", "glassface", (c, yb - .0348, 1.45), .74, .94, "-y")
        if i == 1:
            m.box("map", "grey", (c, yb - .022, 1.55), (.24, .012, .30), .004, grey)
            m.panel("map", "times", (c, yb - .0348, 1.55), .42, .55, "-y")
    # seats: a bent sheet of steel on two brackets
    w_ = L / 2 - .55
    if m.lod < 2:
        s = [(.34, .74), (.30, .52), (.27, .475), (.20, .455), (-.04, .465), (-.075, .455), (-.085, .43)]
        for i in range(len(s) - 1):
            (a, za), (b, zb) = s[i], s[i + 1]
            V = np.array([(-w_, a, za), (w_, a, za), (w_, b, zb), (-w_, b, zb)])
            m.quadsheet("seat", "steel", V, (.55, .57, .58))
        for x in np.linspace(-w_ + .35, w_ - .35, 2 if v == 2 else 3):
            m.box("seat", "grey", (x, .32, .44), (.012, .19, .035), .002, grey)
        for x in np.linspace(-w_, w_, 4 if v < 2 else 3)[1:-1]:  # so that nobody lies down
            m.tube("seat", [(x, .27, .47), (x, .23, .62), (x, .0, .63), (x, -.06, .455)], .009, (8, 5, 3), sw="steel")
    if v == 0:  # advertisement at the end
        x = -L / 2 - .02
        m.solid("ad", "coat", lambda P: smax(rbox(P, (x, -.16, 1.30), (.085, .66, 1.00), .020), -rbox(P, (x, -.16, 1.33), (.2, .585, .875), .010) if False else -1 - 0 * P[..., 0], .001), (x - .12, -.86, .27), (x + .12, .54, 2.33), .022, .0010, .5, (.20, .21, .22), nw=.05)
        for s, f in ((-1, "-x"), (1, "+x")):
            i = (m.k.get("ad", 0) + (s > 0)) % 4
            c = np.array([x + s * .0868, -.16, 1.33])
            r = np.array([0, -s, 0.]) if False else np.array([0, 1., 0]) * s
            q = np.array([(-.585, -.870), (.585, -.870), (.585, .870), (-.585, .870)])
            V = c + q[:, :1] * r + q[:, 1:] * [0, 0, 1]
            F = np.array([[0, 1, 2], [0, 2, 3]])
            if np.cross(V[1] - V[0], V[2] - V[0])[0] * s < 0:
                F = F[:, ::-1]
            u = (q / [1.17, 1.74] + .5)
            m.add("ad", AD, V, F, np.tile([s, 0, 0.], (4, 1)), np.stack([(i + .004 + .992 * u[:, 0]) / 4, u[:, 1]], 1), (1, 1, 1))
            m.box("ad", "black", (x + s * .087, -.16, 2.215), (.0015, .60, .012), .0005) if m.lod == 0 else None
            m.box("ad", "black", (x + s * .087, -.16, .447), (.0015, .60, .012), .0005) if m.lod == 0 else None
        for y in (-.62, .30):
            m.box("ad", "grey", (x, y, .15), (.035, .035, .15), .003, grey)


# ================================================================ shared bicycles
def bikeshare(m, v):
    m.box("rail", "grey", (0, .02, .022), (.375, .30, .022), .006, (.60, .61, .62))
    m.box("rail", "rubber", (0, .02, .0452), (.36, .26, .001), .0004, (1.5, 1.5, 1.5))
    if v == 2:
        def fn(P):
            return smin(rbox(P, (0, .02, 1.0), (.26, .085, .95), .03), rbox(P, (0, .02, .06), (.30, .16, .05), .02), .03)
        m.solid("kiosk", "coat", fn, (-.34, -.18, 0), (.34, .22, 1.98), .020, .0010, .5, (.26, .28, .30), nw=.08)
        if m.lod < 2:
            for f, y in (("+y", .1058), ("-y", -.0658)):
                m.panel("kiosk", "kiosk", (0, y, 1.12), .44, .825 * 1.5, f)
        return

    def dock(P):
        b = smax(rbox(P, (0, .10, .42), (.085, .11, .40), .035), (P[..., 2] - .80) - .5 * (P[..., 1] - .10), .02)
        b = smax(b, -rbox(P, (0, .26, .56), (.030, .14, .10), .012), .010)  # where the wheel goes in
        return smin(b, rbox(P, (0, .08, .07), (.14, .20, .035), .025), .03)
    m.solid("dock", "coat", dock, (-.18, -.16, .02), (.18, .32, .92), .0125, .0009, .5, (.48, .50, .52), nw=.10)
    if m.lod < 2:
        m.box("dock", "blue", (0, -.012, .52), (.055, .003, .14), .001)
        m.box("dock", "lens", (0, .10, .815), (.030, .022, .004), .001)
        m.box("dock", "white" if v else "amber", (.045, .06, .800), (.007, .007, .004), .001, (.2, .9, .3) if v else None)
    if v == 0:
        b = {"kind": "share", "col": (.045, .13, .36), "seed": m.k["seed"], "rim": "dark", **m.k.get("bike", {})}
        # nose first into the dock: the front of the bicycle looks away from the street
        bicycle(m, b, at=(0, .16 - .66 - .33 + .30, 0) if False else (0, -.86, 0), yaw=90)


# ================================================================ flags, columns
def flagpole(m, v):
    m.shaft(0, 8.86, lambda z: .085 - .0050 * z, (18, 10, 6), (1.5, 4, 9), low=False, skin="galv0", col=(1.1, 1.1, 1.12))
    m.footing("plate", .09)
    lathed(m, "ball", [(8.84, .040), (8.86, .055), (8.885, .040), (8.89, .030), (8.92, .078), (8.97, .100), (9.03, .098), (9.08, .072), (9.11, .030), (9.12, 0)], (0, 0, 0), None, "gold", n=(20, 10, 5))
    m.tube("rope", [(0, -.075, 1.3), (0, -.050, 8.75)], .004, (4, 3, 3), sw="white")
    m.box("cleat", "steel", (0, -.092, 1.35), (.010, .012, .070), .003)
    W, H = 1.83, 1.22
    nx, ny = m.seg(26, 12, 5), m.seg(12, 6, 3)
    s = np.linspace(0, 1, nx + 1)
    t = np.linspace(0, 1, ny + 1)
    S, T = np.meshgrid(s, t, indexing="ij")
    ph = m.k["seed"] * .7
    lift = m.k.get("wind", .75)  # 0 hangs down, 1 stands out
    ang = (1 - lift) * 1.45 * (.35 + .65 * S)
    x = .045 + W * S * np.cos(ang) * .97
    z = 8.62 - H * T - W * S * np.sin(ang) * .8 - .10 * S * (1 - T)
    y = (.02 + .16 * S) * np.sin(S * 7.5 + T * 1.8 + ph) + .05 * S * np.sin(S * 15 - T * 3 + ph)
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    I = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)).ravel()
    F = np.concatenate([np.stack([I, I + 1, I + ny + 2], 1), np.stack([I, I + ny + 2, I + ny + 1], 1)])
    N = np.zeros(V.shape)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    q = np.stack([(S.ravel() * .992 + .004), (v + .994 - .988 * T.ravel()) / 3], 1)
    m.add("flag", "flags", m.bend(V), F, N, q, (1, 1, 1))
    m.add("flag", "flags", m.bend(V - N * .0015), F[:, ::-1], -N, q, (1, 1, 1))


def ad_column(m, v):
    c = np.array(m.k.get("paint", (.018, .050, .032)))
    column(m, "base", [(0, .70), (.10, .70), (.13, .675), (.42, .650), (.46, .690), (.52, .690), (.55, .655), (.60, .640), (.605, .600)], 0, col=c, deg=48, n=m.seg(48, 18, 9))
    column(m, "drum", [(.60, .620), (3.62, .620)], 0, col=c * 1.2, n=m.seg(48, 18, 9))
    for i in range(3):  # three posters round it, behind glass
        a0 = i * 2 * np.pi / 3 + .10
        n = m.seg(14, 5, 3)
        a = np.linspace(a0, a0 + 2 * np.pi / 3 - .20, n + 1)
        V = np.concatenate([np.stack([.634 * np.cos(a), .634 * np.sin(a), np.full(n + 1, z)], 1) for z in (.86, 2.66)])
        I = np.arange(n)
        F = np.concatenate([np.stack([I, I + 1, I + n + 2], 1), np.stack([I, I + n + 2, I + n + 1], 1)])
        u = np.linspace(0, 1, n + 1)
        k = (i + m.k.get("ad", 0)) % 4
        m.add("ad", AD, m.bend(V), F, V * [1, 1, 0] / .634, np.concatenate([np.stack([(k + .004 + .992 * u) / 4, np.full(n + 1, w)], 1) for w in (0, 1)]), (1, 1, 1))
        if m.lod < 2:
            for z in (.83, 2.69):
                b = np.linspace(a[0] - .03, a[-1] + .03, m.seg(16, 6, 3))
                m.tube("frame", np.stack([.636 * np.cos(b), .636 * np.sin(b), np.full(len(b), z)], 1), .018, (6, 4, 3), "coat", c)
            for b in (a[0] - .035, a[-1] + .035):
                m.tube("frame", [(.636 * np.cos(b), .636 * np.sin(b), .83), (.636 * np.cos(b), .636 * np.sin(b), 2.69)], .018, (6, 4, 3), "coat", c)
    column(m, "crown", [(2.795, .600), (2.80, .640), (2.86, .690), (2.94, .690), (2.98, .650), (3.50, .650), (3.55, .700), (3.62, .780), (3.70, .800), (3.76, .790), (3.80, .740)], 0, col=c, deg=48, n=m.seg(48, 18, 9))
    column(m, "dome", [(3.79, .735, .02), (3.95, .720, .03), (4.12, .650, .035), (4.28, .530, .035), (4.42, .360, .03), (4.50, .200), (4.54, .13), (4.60, .11), (4.64, .15), (4.68, .15), (4.72, .07), (4.84, .045), (4.90, .075), (4.96, .055), (5.05, .008), (5.08, 0)], 16, col=c, deg=55)
    leaves(m, "leaf", 3.62, .70, 24, .20, .13, .075, c * 1.4)


# ================================================================ public toilet
def oval(m, tag, prof, half, R, n, col, flutes=None, deg=40, area="coat"):
    """a ring with straight sides: prof = [(z, how far out of the line)], from the ground up; flutes = (z from, z to, deep, wide)"""
    q = m.seg(*n)
    a = np.linspace(-np.pi / 2, np.pi / 2, q + 1)
    s = np.linspace(-half, half, max(m.seg(int(2 * half / .011), 9, 2), 2))[1:-1]
    x = np.concatenate([half + R * np.cos(a), s[::-1], -half - R * np.cos(a), s])
    y = np.concatenate([R * np.sin(a), 0 * s + R, -R * np.sin(a), 0 * s - R])
    nx = np.concatenate([np.cos(a), 0 * s, -np.cos(a), 0 * s]); ny = np.concatenate([np.sin(a), 0 * s + 1, -np.sin(a), 0 * s - 1])
    p = np.array(prof, float)
    if flutes and m.lod == 0:  # six columns of points for each: the ridge, the slope, the ground, the slope
        L = 4 * half + 2 * np.pi * R
        k = int(round(L / flutes[3]))
        t = ((np.arange(k)[:, None] + [-.30, 0, .30, .40, .50, .60]) / k).ravel() * L % L
        t = np.sort(t)
        c = 1 - np.interp(np.abs((t / L * k + .5) % 1 - .5), [.30, .40], [1, 0])
        g, l, r = (t - np.pi * R / 2) % L, 2 * half, np.pi * R  # from the start of the straight side behind
        q = np.select([g < l, g < l + r, g < 2 * l + r], [0, 1, 2], 3)
        b = np.select([q == 1, q == 3], [np.pi / 2 + (g - l) / R, -np.pi / 2 + (g - 2 * l - r) / R], np.where(q == 0, np.pi / 2, -np.pi / 2))
        nx, ny = np.cos(b), np.sin(b)
        nx[(q == 0) | (q == 2)] = 0
        ex = np.select([q == 0, q == 1, q == 2], [half - g, -half, -half + (g - l - r)], half)
        x, y = ex + R * nx, R * ny
        out = p[:, 1:2] * np.ones(len(x)) - flutes[2] * c * ((p[:, :1] > flutes[0]) & (p[:, :1] < flutes[1]))
    else:
        out = p[:, 1:2] * np.ones(len(x))
    V = np.stack([x + nx * out, y + ny * out, p[:, :1] * np.ones(len(x))], -1).reshape(-1, 3)
    k = len(x)
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(k), indexing="ij")
    A, B = i * k + j, i * k + (j + 1) % k
    F = np.concatenate([np.stack([A, B, B + k], -1).reshape(-1, 3), np.stack([A, B + k, A + k], -1).reshape(-1, 3)])
    P = V[F]
    F = F[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 1e-10]
    V, F, N = m.fin(V, F, deg)
    m.mesh(tag, area, V, F, N, .5, col)


def street_toilet(m, v):
    c = np.array(m.k.get("paint", (.016, .052, .034)))
    gold = (.62, .46, .17)
    half, R = .65, 1.10
    n = (56, 16, 7)
    oval(m, "base", [(0, .05), (.16, .05), (.18, .035), (.30, .030), (.32, .010)], half, R, n, (.30, .29, .27), area="conc")
    oval(m, "wall", [(.30, .012), (.33, .012), (.335, 0), (.56, 0), (.58, .010), (.60, .010), (.605, 0), (.64, 0), (2.26, 0), (2.30, 0), (2.305, .010), (2.33, .010), (2.335, 0), (2.42, 0)], half, R, (150, 16, 7), c, (.61, 2.29, .010, .078), 30)
    oval(m, "band", [(2.42, .0), (2.42, .035), (2.46, .045), (2.48, .030), (2.72, .030), (2.75, .05), (2.80, .085), (2.86, .10), (2.89, .095), (2.90, .05)], half, R, n, c * 1.15)
    oval(m, "gilt", [(2.735, .034), (2.742, .046), (2.752, .046), (2.758, .046)], half, R, n, gold) if m.lod == 0 else None
    # shallow lead-coloured roof with ribs, and a skylight on it
    lead = (.16, .20, .19)
    a = np.linspace(0, 1, m.seg(12, 5, 3))
    oval(m, "roof", [(2.895 + .30 * np.sin(q * np.pi / 2), .055 - 1.13 * (1 - np.cos(q * np.pi / 2))) for q in a], half, R, n, lead, deg=70)
    if m.lod < 2:
        oval(m, "light", [(3.12, -.62), (3.24, -.63), (3.26, -.66), (3.34, -.80), (3.36, -1.05), (3.362, -1.09)], half * .8, R, (30, 10, 5), (.55, .58, .58), deg=30)
        for x in np.linspace(-half, half, 5):
            for s in (-1, 1):
                m.tube("rib", [(x, s * (R + .055 - 1.13 * (1 - np.cos(q * np.pi / 2))), 2.900 + .30 * np.sin(q * np.pi / 2)) for q in np.linspace(.05, .62, 7)], .011, (6, 4, 3), "coat", lead)
    # the door: slides into the wall
    y = -R
    w, h0, h1 = .50, .20, 2.27
    m.box("frame", "dark", (0, y - .004, (h0 + h1) / 2), (w + .055, .012, (h1 - h0) / 2 + .02), .001)
    m.box("door", "steel", (0, y - .012, (h0 + h1) / 2), (w - .008, .014, (h1 - h0) / 2 - .012), .003, (.50, .52, .53)) if m.lod else m.solid("door", None, lambda P: smax(rbox(P, (0, y - .012, (h0 + h1) / 2), (w - .008, .014, (h1 - h0) / 2 - .012), .003), -rbox(P, (0, y - .030, 1.55), (w - .10, .008, .56), .003), .002), (-w, y - .04, h0), (w, y + .01, h1), .02, .0008, sw="steel", col=(.50, .52, .53))
    for s in (-1, 1):
        m.box("frame", "steel", (s * (w + .030), y - .016, (h0 + h1) / 2), (.026, .026, (h1 - h0) / 2 + .03), .006, (.62, .64, .65))
    m.box("frame", "steel", (0, y - .016, h1 + .035), (w + .056, .030, .022), .006, (.62, .64, .65))
    m.box("sill", "steel", (0, y - .10, .185), (w + .06, .13, .010), .003, (.42, .43, .44))
    if m.lod == 0:
        m.box("grip", "chrome", (-w + .09, y - .034, 1.05), (.014, .012, .13), .005)
        for i in range(5):
            m.box("vent", "dark", (0, y - .0265, .36 + i * .035), (.30, .0008, .008), .0002)
    m.panel("panel", "wcsign", (0, y - .0325, 2.60), .86, .235, "-y")
    # what to press, on a steel plate right of the door as one stands before it
    b = np.radians(20)
    if m.lod < 2:
        k0 = len(m.out)
        m.box("panel", "steel", (0, 0, 0), (.115, .012, .15), .006, (.62, .64, .65))
        m.panel("panel", "wcpanel", (0, -.0126, .015), .20, .21, "-y")
        for x in (-.095, .095):
            m.nut((x, -.012, -.125), (0, -1, 0), .006, "chrome", .004)
        r = np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]])
        for i in range(k0, len(m.out)):
            q = m.out[i]
            m.out[i] = (*q[:2], q[2] @ r + [half + (R + .012) * np.sin(b), -(R + .012) * np.cos(b), 1.22], q[3], q[4] @ r, *q[5:])
    # posters at both ends and a town map behind
    for i, a0 in enumerate((0., np.pi)):
        k = m.seg(16, 6, 3)
        t = np.linspace(a0 - .50, a0 + .50, k + 1)
        ex = half * (1 if i == 0 else -1)
        r = R + .022
        V = np.concatenate([np.stack([ex + r * np.cos(t), r * np.sin(t), np.full(k + 1, z)], 1) for z in (.72, 2.20)])
        I = np.arange(k)
        F = np.concatenate([np.stack([I, I + 1, I + k + 2], 1), np.stack([I, I + k + 2, I + k + 1], 1)])
        u, j = np.linspace(0, 1, k + 1), (2 * i + 1 + m.k.get("ad", 0)) % 4
        m.add("ad", AD, m.bend(V), F, np.tile(np.stack([np.cos(t), np.sin(t), 0 * t], 1), (2, 1)), np.concatenate([np.stack([(j + .004 + .992 * u) / 4, np.full(k + 1, w_)], 1) for w_ in (0, 1)]), (1, 1, 1))
        if m.lod < 2:
            e = np.linspace(t[0] - .03, t[-1] + .03, m.seg(16, 6, 3))
            for z in (.695, 2.225):
                m.tube("frame", np.stack([ex + r * np.cos(e), r * np.sin(e), np.full(len(e), z)], 1), .024, (8, 5, 3), "coat", c * 1.2)
            for q in (e[0], e[-1]):
                m.tube("frame", [(ex + r * np.cos(q), r * np.sin(q), .695), (ex + r * np.cos(q), r * np.sin(q), 2.225)], .024, (8, 5, 3), "coat", c * 1.2)
    m.box("map", "steel", (0, R + .006, 1.45), (.47, .016, .47), .006, (.62, .64, .65))
    m.panel("map", "glassface", (0, R + .0225, 1.45), .86, .86, "+y")


MAKE2 = {"lamp_acorn": lamp_acorn, "lamp_golden_triangle": lamp_golden_triangle, "lamp_path_of_gold": lamp_path_of_gold, "lamp_dragon": lamp_dragon, "bus_shelter": bus_shelter, "bikeshare": bikeshare,
         "flagpole": flagpole, "ad_column": ad_column}
LOOKS2 = {
    ("lamp_acorn", 0): [dict(), dict(paint=(.018, .020, .022), paper=2), dict(paint=(.020, .050, .034), knock=(.7, .3), paper=1)], ("lamp_acorn", 1): [dict(), dict(paint=(.018, .020, .022), paper=1)], ("lamp_acorn", 2): [dict(skin="galv0"), dict(skin="galv1", paper=3)],
    ("lamp_golden_triangle", 0): [dict(), dict(paint=(.040, .062, .050), hi=(1.3, 1.2, 1.0), paper=1)],
    ("lamp_path_of_gold", 0): [dict(), dict(paint=(.098, .074, .045), paper=4)],
    ("lamp_dragon", 0): [dict()],
    ("bus_shelter", 0): [dict(lean=0), dict(ad=2, lean=0)], ("bus_shelter", 1): [dict(lean=0)], ("bus_shelter", 2): [dict(lean=0)],
    ("bikeshare", 0): [dict(), dict(bike=dict(crank=1.2, col=(.05, .15, .40)))], ("bikeshare", 1): [dict()], ("bikeshare", 2): [dict()],
    ("flagpole", 0): [dict()], ("flagpole", 1): [dict()], ("flagpole", 2): [dict()],
    ("ad_column", 0): [dict(), dict(ad=1)],
}
MAKE5, LOOKS5 = {"street_toilet": street_toilet}, {("street_toilet", 0): [dict(lean=0)]}  # last in the list, as the place in it is the seed of all others
