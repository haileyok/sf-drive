"""Motorcycles and scooters on their stands: python moto.py <folder>  writes scooter.v<0 scooter, 1 motorcycle>.v<look>.l<k>.npz
python moto.py <folder> --export <public/assets/props>  puts them into the game.
Modelled with the front at +x and turned at the end (front -Y). Painted parts are in the slot `paint`, which takes the colour of the instance; everything else is on the sheet of the cars."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from kerb import Kerb, cyl, ell  # first: it sets the paths
from parts import rbox, rot
from rider import cap, smooth
from surf import smax, smin
import tex as sheet

A = lambda *q: np.array(q, float)
_table = {}


def itp(x, xs, ys):
    """like np.interp, without the kinks"""
    key = tuple(np.ravel(xs)), tuple(np.ravel(ys))
    if key not in _table:
        t = np.linspace(xs[0], xs[-1], 500)
        _table[key] = t, PchipInterpolator(xs, ys)(t)
    return np.interp(x, *_table[key])


def onto(fn, p, d, sink=.0):
    """from p along d until the surface of fn, `sink` metres into it"""
    p, d = A(*p), A(*d) / np.linalg.norm(d)
    t = np.linspace(0, .5, 2001)
    e = fn(p + t[:, None] * d)
    k = np.argmax(e < 0)
    return p + d * (t[k] + sink)


class Moto(Kerb):
    """like the things of the kerb, on the sheet of the cars"""
    tex, bits = sheet, "car_parts"

    def bend(self, v):
        return np.asarray(v, float)

    def mesh(self, tag, area, v, f, n, size=.5, col=None, sw=None, cut=None):
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        if area == "paint":
            self.add(tag, "paint", v, f, n, sheet.paint_uv(np.stack([v[:, 0] / 2 + v[:, 1] * .3 + .5, v[:, 2] / 1.6], 1), self.k.get("dirt", .4)), col)
        else:
            self.add(tag, "car_parts", v, f, n, sheet.swatch(sw or area, len(v)), col)

    def rod_(self, tag, sw, path, r, n=(10, 6, 3), col=None):
        self.tube(tag, path, r, n, None, col, sw)

    def spring(self, a, b, r, w, turns):
        a, b = A(*a), A(*b)
        self.rod_("damper", "alloy", [a, b], r * .42, (8, 5, 3))
        if self.lod:
            return self.rod_("spring", self.k.get("coil", "chrome"), [a + (b - a) * .1, a + (b - a) * .72], r * .9, (8, 5, 3)) if self.lod == 1 else None
        d = (b - a) / np.linalg.norm(b - a)
        e = np.cross(d, [0, 1., 0]); e /= np.linalg.norm(e); g = np.cross(d, e)
        t = np.linspace(0, 1, turns * 10 + 1)[:, None]
        p = a + (b - a) * (.08 + .66 * t) + r * (np.cos(t * turns * 2 * np.pi) * e + np.sin(t * turns * 2 * np.pi) * g)
        from parts import sweep
        s = np.linspace(0, 2 * np.pi, 5)[:-1]
        v, f = sweep(p, np.stack([w * np.cos(s), w * np.sin(s)], 1), up=d)
        self.mesh("spring", None, *self.fin(v, f, 60), sw=self.k.get("coil", "chrome"))


def wheel(m, x, R, w, rim, spokes=5, disc=0., sw="gunmetal", sides=(1,), drum=0., tag="wheel"):
    """tyre of half width w around a rim of radius `rim`; spokes 0 = wire"""
    n = (m.seg(56, 26, 14),) * 3
    a = np.linspace(-1.25, 1.25, m.seg(13, 7, 4))
    out = [(rim + .004, -w * .72)] + [(R - w * .92 * (1 - np.cos(t)) - .004 * (abs(t) > 1), w * np.sin(t) * 1.04) for t in a] + [(rim + .004, w * .72)]
    m.turned_("tyre", None, out[::-1], (x, 0, R), n, sw="rubber", axis="y", deg=50)
    if m.lod == 0:  # grooves show as darker bands
        for s in (-1, 1):
            for i in range(26):
                t = 2 * np.pi * i / 26 + s * .06
                p = [(x + (R - w * .92 * (1 - np.cos(q)) - .0014) * np.cos(t + abs(q) * .22), w * np.sin(q) * 1.03, R + (R - w * .92 * (1 - np.cos(q)) - .0014) * np.sin(t + abs(q) * .22)) for q in np.linspace(.18, .92, 5) * s]
                m.rod_("groove", "dark", p, .0028, (4, 3, 3))
    d = w * .70
    m.turned_("rim", None, [(rim - .030, .010), (rim - .016, d * .75), (rim + .008, d), (rim + .008, -d), (rim - .016, -d * .75), (rim - .030, -.010), (rim - .030, .010)], (x, 0, R), n, sw=sw, deg=40, axis="y")
    if m.lod == 2:
        return m.turned_("rim", None, [(0, .02), (rim - .03, .008), (rim - .03, -.008), (0, -.02)], (x, 0, R), (8, 8, 8), sw="dark", axis="y") if not spokes else m.turned_("rim", None, [(0, .02), (rim * .5, .01), (rim * .5, -.01), (0, -.02)], (x, 0, R), (8, 8, 6), sw=sw, axis="y")
    h = .052
    m.turned_("hub", None, [(0, h + .012), (.016, h + .012), (.018, h), (.040, h - .006), (.044, .012), (.044, -.012), (.040, -h + .006), (.018, -h), (.016, -h - .012), (0, -h - .012)], (x, 0, R), (20, 10, 5), sw=sw, axis="y")
    if spokes:
        def star(P):
            q = P - A(x, 0, R)
            r, t = np.hypot(q[..., 0], q[..., 2]), np.arctan2(q[..., 2], q[..., 0]) + .3
            u = 2 * np.pi / spokes
            t = (t + u / 2) % u - u / 2
            y = np.abs(r * np.sin(t)) - .034 * np.clip(r / rim, .35, 1)          # each spoke forks towards the rim
            s = smax(np.abs(y) - itp(r, (.03, rim), (.012, .0085)), np.abs(q[..., 1]) - itp(r, (.03, rim), (.022, .013)), .008)
            return smax(s, np.abs(r - rim / 2) - rim / 2 + .012, .004)
        m.solid("spokes", None, star, (x - rim, -.04, R - rim), (x + rim, .04, R + rim), .0075, .0008, sw=sw, nw=.05)
    elif m.lod < 2:
        for i in range(m.seg(36, 18, 0)):
            s, t = (1 if i % 2 else -1), 2 * np.pi * i / m.seg(36, 18, 1)
            b = t + (.75 if (i // 2) % 2 else -.75)
            m.rod_("spoke", "chrome", [(x + .036 * np.cos(b), s * .040, R + .036 * np.sin(b)), (x + (rim - .018) * np.cos(t), s * .006, R + (rim - .018) * np.sin(t))], .0019 if m.lod == 0 else .003, (4, 3, 3))
    for s in sides if disc else ():
        m.turned_("disc", None, [(disc - .036, .0024), (disc, .0024), (disc, -.0024), (disc - .036, -.0024), (disc - .036, .0024)], (x, s * .066, R), (40, 20, 6), sw="alloy", axis="y")
        for i in range(5):
            t = 2 * np.pi * i / 5
            m.rod_("disc", "gunmetal", [(x + .032 * np.cos(t - .3), s * .056, R + .032 * np.sin(t - .3)), (x + (disc - .030) * np.cos(t), s * .066, R + (disc - .030) * np.sin(t))], .0060, (6, 4, 3))
    if drum:
        m.turned_("drum", None, [(0, .060), (drum * .8, .056), (drum, .046), (drum, -.046), (drum * .8, -.056), (0, -.060)], (x, 0, R), (28, 14, 6), sw="alloy", axis="y")


def mudguard(m, x, R, off, w, a0, a1, area="paint", sw=None, thick=.004, deep=.55):
    """bent sheet over a wheel, from angle a0 to a1 (0 = forwards, 90 = up)"""
    h = w * deep
    n, k = m.seg(30, 14, 6), m.seg(15, 9, 5)
    t = np.linspace(-1, 1, k)
    q = np.abs(t) * (1 + .035 / h)                                  # beyond 1: straight down at the sides
    y = np.sign(t) * w * np.sin(np.minimum(q, 1) * np.pi / 2)
    r = R + off - h + h * np.cos(np.minimum(q, 1) * np.pi / 2) ** .8 - np.maximum(q - 1, 0) * h
    u = np.linspace(-1, 1, n)
    ang = np.radians((a0 + a1) / 2 + (a1 - a0) / 2 * u[:, None] * (1 - .045 * (np.abs(t) ** 6)))       # round corners
    grid = lambda e: np.stack([x + (r - e) * np.cos(ang), np.tile(y * (1 - e / w), (n, 1)), R + (r - e) * np.sin(ang)], -1).reshape(-1, 3)
    i = np.arange(n * k).reshape(n, k)
    F = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
    ring_ = np.concatenate([i[0], i[1:, -1], i[-1, -2::-1], i[-2:0:-1, 0]])
    V, W = grid(0), grid(thick * 2)
    if (np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]) * (V[F[0]].mean(0) - [x, 0, R])).sum() < 0:
        F = F[:, ::-1]
    e, g = ring_, np.roll(ring_, -1)
    o = len(V)
    F = np.concatenate([F, F[:, ::-1] + o, np.stack([e, g, g + o], 1), np.stack([e, g + o, e + o], 1)] if m.lod < 2 else [F, F[:, ::-1] + o])
    from parts import soft, weld
    v, f, nn = weld(*soft(np.concatenate([V, W]), F, 45))
    P = v[f]
    d = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    m.mesh("guard", area, v, f, nn, sw=sw)


def mirror(m, foot, top, s, round_=True, sw="gloss"):
    foot, top = A(*foot), A(*top)
    m.rod_("mirror", "chrome" if sw == "chrome" else "black", smooth([foot, foot + (top - foot) * .5 + [0, -s * .010, .012], top], m.seg(8, 5, 3)), .0055, (8, 5, 3))
    rr = A(.018, .060, .048) if round_ else A(.018, .072, .038)
    m.solid("mirror", None, lambda P: smax(ell(P, top + [.006, s * .02, .02], rr), -(P[..., 0] - top[0]) - .003, .003), top - [.03, .09, .06], top + [.05, .11, .09], .0060, .0006, sw=sw, nw=.05)
    if m.lod < 2:
        m.turned_("glass", None, [(0, .0), (.86, .0), (.9, -.10)], (0, 0, 0), (18, 10, 5), sw="mirror") if False else None
        a = np.linspace(0, 2 * np.pi, m.seg(20, 10, 6), endpoint=False)
        V = np.concatenate([[top + [-.0042, s * .02, .02]], top + np.stack([0 * a - .0042, s * .02 + np.cos(a) * rr[1] * .88, .02 + np.sin(a) * rr[2] * .88], 1)])
        F = np.array([[0, (i + 1) % len(a) + 1, i + 1] for i in range(len(a))])
        m.add("glass", "car_parts", V, F, np.tile([-1., 0, 0], (len(V), 1)), sheet.swatch("mirror", len(V)), None)


def lamp(m, c, r, d=.10, shell="chrome", tilt=0.):
    """round headlight looking forwards"""
    c = A(*c)
    n = (28, 14, 7)
    prof = [(0, -d), (r * .45, -d * .92), (r * .82, -d * .55), (r, -d * .1), (r * 1.04, 0), (r * 1.02, .010), (r * .93, .012)]
    m.turned_("lamp", None if shell != "paint" else "paint", prof[::-1], c, n, sw=None if shell == "paint" else shell, axis="x_", deg=40)
    if m.lod < 2:
        m.turned_("ring", None, [(r * .92, .008), (r * .95, .017), (r * 1.05, .014), (r * 1.07, .002), (r * 1.03, -.006)], c, n, sw="chrome", axis="x_", deg=50)
    m.turned_("lens", None, [(0, .021), (r * .5, .018), (r * .93, .010), (r * .93, .004)], c, n, sw="bucket" if m.lod < 2 else "alloy", axis="x_", deg=70)
    if m.lod == 0:
        m.turned_("bulb", None, [(0, .0235), (r * .22, .022), (r * .24, .017)], c, (14, 8, 4), sw="bulb", axis="x_")


def _turned(self, tag, area, prof, at=(0, 0, 0), n=(24, 12, 7), size=.5, col=None, sw=None, deg=35, axis="z", cut=None):
    if axis != "x_":
        return Kerb.turned_(self, tag, area, prof, at, n, size, col, sw, deg, axis, cut)
    from parts import lathe
    from pole import up
    v, f = lathe(prof, self.seg(*n))
    v = up(v)
    v = np.stack([v[:, 2], v[:, 0], v[:, 1]], 1)
    self.mesh(tag, area, *[q + np.asarray(at, float) if i == 0 else q for i, q in enumerate(self.fin(v, f, deg))], size, col, sw)


Moto.turned_ = _turned


def blinker(m, c, s, sw="black"):
    c = A(*c)
    m.rod_("blinker", sw, [c * [1, .2, 1], c + [0, s * .060, 0]], .0065, (7, 4, 3))
    if m.lod < 2:
        m.solid("blinker", None, lambda P: ell(P, c + [0, s * .078, 0], (.022, .026, .018)), c + [-.03, min(s * .04, s * .11), -.03], c + [.03, max(s * .04, s * .11), .03], .0060, .0008, sw="amber", nw=.05)


def plate(m, c, tilt=20.):
    """number plate of a motorcycle, without a number that anybody has"""
    c = A(*c)
    t = np.radians(tilt)
    u = A(-np.sin(t), 0, np.cos(t)); d = A(-np.cos(t), 0, -np.sin(t))
    for sgn, sw in ((1, "white"), (-1, "alloy")):
        q = np.array([c + d * .002 * sgn + y * A(0, 1, 0) + z * u for y, z in ((-.089, -.05), (.089, -.05), (.089, .05), (-.089, .05))])
        F = np.array([[0, 1, 2], [0, 2, 3]])
        if np.cross(q[1] - q[0], q[2] - q[0]) @ (d * sgn) < 0: F = F[:, ::-1]
        m.add("plate", "car_parts", q, F, np.tile(d * sgn, (4, 1)), sheet.swatch(sw, 4), None)
    if m.lod == 0:
        for i, y in enumerate((-.062, -.040, -.018, .004, .026, .048, .070)[:7]):
            e = c + d * .0032 + A(0, y - .004, 0) - u * .004
            g = np.random.default_rng(m.k["seed"] * 7 + i)
            for a, b in [((-.006, -.020), (-.006, .020)), ((.006, -.020), (.006, .020)), ((-.006, .020), (.006, .020)), ((-.006, 0), (.006, 0)), ((-.006, -.020), (.006, -.020))]:
                if g.random() < .72:
                    m.rod_("plate", "black", [e + a[0] * A(0, 1, 0) + a[1] * u, e + b[0] * A(0, 1, 0) + b[1] * u], .0016, (3, 3, 3), col=(1, 1.6, 4))


# ================================================================ motorcycle
def engine(m, c, fins=8, lean=14., w=.150, twin=False, sw="alloy"):
    """crankcase with round covers, finned cylinders and head; c = the crankshaft"""
    c = A(*c)

    def case(P):
        q = P - c
        d = rbox(q, (.02, 0, 0), (.115, w * .72, .085), .035)
        d = smin(d, rbox(q, (-.150, 0, .015), (.095, w * .62, .080), .035), .02)       # gearbox
        d = smin(d, rbox(q, (-.02, 0, -.095), (.120, w * .52, .030), .020), .02)      # sump
        for y, r, x in ((1, .083, .035), (-1, .092, -.015), (-1, .058, .105), (1, .052, -.120)):
            d = smin(d, cyl(q, (x, y * w * .80, .0), "y", r, w * .20, .012), .010)
        return d
    m.solid("case", None, case, c - [.27, w + .06, .15], c + [.19, w + .06, .13], .0090, .0008, sw=sw, nw=.05)
    if m.lod == 0:
        for y, r, x in ((1, .083, .035), (-1, .092, -.015)):  # screws around the covers
            for i in range(6):
                t = i * np.pi / 3 + .3
                m.turned_("screw", None, [(0, .004), (.0055, .004), (.0065, 0)], c + [x + (r - .010) * np.cos(t), y * w * 1.0, (r - .010) * np.sin(t)], (7, 4, 3), sw="steel", axis="y") if y > 0 else None
    leans = (lean,) if not twin else (28., -19.)
    for L in leans:
        def block(P):
            q = rot(P - c, "y", L) if False else P - c
            t = np.radians(L)
            x, z = q[..., 0] * np.cos(t) - q[..., 2] * np.sin(t), q[..., 0] * np.sin(t) + q[..., 2] * np.cos(t)
            Q = np.stack([x, q[..., 1], z], -1)
            ww = w * (.86 if not twin else .56)
            top = .305 if not twin else .345
            rib = .5 + .5 * np.cos((z - .085) / .0150 * 2 * np.pi)                    # a fin every 15 mm
            f = rbox(Q, (0, 0, .070 + top * .38), (.090, ww, top * .33), .022) + (.0085 * (rib > .5) if m.lod == 0 else 0)
            h = rbox(Q, (0, 0, top - .02), (.074, ww * .92, .034), .020)
            if not twin:
                h = smin(h, np.minimum(cyl(Q, (-.034, 0, top + .012), 'y', .030, ww * .95, .008), cyl(Q, (.034, 0, top + .012), 'y', .030, ww * .95, .008)), .008)  # camshafts
            return smin(f, h, .004)
        o = 0.32
        m.solid("fins", None, block, c - [o, w + .02, .05], c + [o, w + .02, o + .05], .0050 if m.lod == 0 else .0075, .0007, sw=m.k.get("block", "gunmetal"), nw=.05)
    return c


def pipes(m, heads, path, r=.020, can=None, sw="chrome", ends=.047):
    """header pipes along `path` (for y > 0, mirrored when there are two) and silencers from can[0] to can[1]"""
    for s in heads:
        p = smooth([(x, y * s, z) for x, y, z in path], m.seg(26, 12, 6))
        m.rod_("header", sw, p, r, (12, 7, 4))
        a, b = (A(x, y * s, z) for x, y, z in can)
        m.solid("silencer", None, lambda P: smax(cap(P, a, b, ends * .72, ends), -smax(cap(P, b, b + (b - a) * .15, ends * .55, ends * .55), .0, .001) if m.lod == 0 else -1., .003), np.minimum(a, b) - .07, np.maximum(a, b) + .07, .0085, .0008, sw=m.k.get("can", sw), nw=.06)


def fork(m, axle, top, half=.098, r=.0205, chrome="chrome", low="alloy", inverted=False):
    axle, top = A(*axle), A(*top)
    d = top - axle
    for s in (-1, 1):
        o = A(0, s * half, 0)
        a, b = axle + o - d / np.linalg.norm(d) * .02, top + o
        if inverted:
            m.rod_("fork", "gunmetal", [a + d * .42, b], r * 1.35, (14, 7, 4)); m.rod_("fork", chrome, [a, a + d * .45], r, (12, 6, 4))
        else:
            m.rod_("fork", chrome, [a + d * .40, b], r, (12, 6, 4)); m.rod_("fork", low, [a, a + d * .52], r * 1.38, (14, 7, 4))
        if m.lod < 2:
            m.rod_("fork", "rubber", [a + d * (.50 if not inverted else .40), a + d * (.535 if not inverted else .43)], r * 1.55, (12, 6, 4))
    for t in (.80, .985):
        c = axle + d * t
        m.box("clamp", "gunmetal", tuple(c + [-.018, 0, 0]), (.040, half + .026, .013), .008)


def bars(m, c, half, rise, back, r=.0112, sw="chrome", drop=False, clocks=2, brake=1):
    c = A(*c)
    for s in (-1, 1):
        if drop:
            q = [c + [.0, s * .10, -.02], c + [-.03, s * .19, -.025], c + [-back, s * half, -.04]]
        else:
            q = [c, c + [0, s * .055, 0], c + [.0, s * .13, rise * .8], c + [-back * .45, s * (half - .12), rise], c + [-back, s * half, rise * .92]]
        p = smooth(q, m.seg(14, 8, 4)) if not drop else np.array(q)
        m.rod_("bar", sw, p, r, (10, 6, 3))
        e = p[-1] - p[-2]; e /= np.linalg.norm(e)
        m.rod_("grip", "rubber", [p[-1] - e * .125, p[-1] + e * .004], r * 1.55, (12, 7, 4))
        if m.lod < 2:
            g = p[-1] - e * .15
            m.box("switch", "black", tuple(g), (.020, .022, .020), .007)
            m.rod_("lever", "alloy", smooth([g + [.030, 0, -.004], g + [.050, s * .03, -.006], g + e * .09 + [.052, 0, -.012], g + e * .16 + [.046, 0, -.016]], m.seg(8, 5, 3)), .0050, (6, 4, 3))
            if s * brake > 0:
                m.box("tank", "black", tuple(g + [.028, 0, .028]), (.018, .026, .014), .006)
        if m.lod == 0:
            h = g + [.03, 0, -.01]
            m.rod_("cable", "black", smooth([h, h + [.07, -s * .10, -.02], c + [.06, s * .05, -.13], c + [.0, s * .03, -.26]], 12), .0038, (5, 4, 3))
    return c


def seat(m, spine, w, thick=.045, sw="black", col=(1.1, 1.05, 1.0)):
    """padded bench along `spine` [(x, z of its top, half width)]"""
    s = np.array(spine)[np.argsort([q[0] for q in spine])]

    def fn(P):
        x = P[..., 0]
        z, h = itp(x, s[:, 0], s[:, 1]), itp(x, s[:, 0], s[:, 2]) * w
        y = np.abs(P[..., 1])
        d = smax(smax(y - h, P[..., 2] - z + (y / .14) ** 2 * .018, .030), z - 2 * thick - P[..., 2], .010)
        return smax(d, np.maximum(s[0, 0] - x, x - s[-1, 0]), .035)
    m.solid("seat", None, fn, (s[0, 0] - .02, -.19, s[:, 1].min() - .12), (s[-1, 0] + .02, .19, s[:, 1].max() + .03), .0095, .0008, sw="rubber" if sw == "black" else sw, col=col, nw=.08)
    if m.lod == 0:  # piping along the edge
        for q in (-1, 1):
            x = np.linspace(s[0, 0] + .03, s[-1, 0] - .03, 22)
            z, h = itp(x, s[:, 0], s[:, 1]), itp(x, s[:, 0], s[:, 2]) * w
            k = np.clip(1 - ((x - x.mean()) / (np.ptp(x) / 2)) ** 8, .0, 1) * .5 + .5
            m.rod_("piping", "black", np.stack([x, q * (h * k + .001), z - .034], 1), .0032, (4, 3, 3))


def tank_(m, x0, x1, z0, z1, w, nose=.5, tag="tank"):
    """fuel tank: widest near the front, pinched where the knees go"""
    def fn(P):
        t = np.clip((P[..., 0] - x0) / (x1 - x0), 0, 1)
        h = w * itp(t, (0, .22, .48, .78, 1), (.52, .64, .90, 1.0, .80))
        top = z0 + (z1 - z0) * itp(t, (0, .2, .55, .85, 1), (.55, .80, 1.0, .97, .72))
        y = np.abs(P[..., 1])
        mid = (z0 + top) / 2
        e = ((y / h) ** 2.6 + (np.abs(P[..., 2] - mid) / ((top - z0) / 2 + 1e-6)) ** 2.8) ** (1 / 2.7) - 1
        d = smax(e * h * .8, np.maximum(x0 - P[..., 0], P[..., 0] - x1), .050)
        return smax(d, -(rbox(P, (0, 0, z0 - .02), (1., .035, .055), .02)), .012)
    m.solid(tag, "paint", fn, (x0 - .02, -w - .03, z0 - .02), (x1 + .02, w + .03, z1 + .03), .0100, .0006, nw=.10)
    if m.lod < 2:
        xc = x0 + .62 * (x1 - x0)
        m.turned_("filler", None, [(0, .012), (.020, .012), (.026, .008), (.028, 0), (.028, -.012)], (xc, 0, z1 - .001), (20, 10, 5), sw="chrome")


def shape(m, tag, area, fn, lo, hi, h=.0095, err=.0007, sw=None, col=None, nw=.08):
    m.solid(tag, area, fn, lo, hi, h, err, sw=sw, col=col, nw=nw)


def classic(m, k):
    """roadster with two cylinders, bench seat and two silencers"""
    xr, xf, R = -.68, .74, .318
    top = A(.455, 0, .985)
    wheel(m, xr, R, .062, .235, 0 if k.get("wire") else 5, .0, "chrome" if k.get("wire") else "gunmetal", drum=.085)
    wheel(m, xf, R, .052, .240, 0 if k.get("wire") else 5, .150, "chrome" if k.get("wire") else "gunmetal", sides=(-1,))
    fork(m, (xf, 0, R), top)
    engine(m, (.055, 0, .395), w=.150)
    T = lambda tag, *p, r=.0155, sw="black": m.rod_(tag, sw, smooth(p, m.seg(12, 6, 3)) if len(p) > 2 else p, r, (10, 6, 3))
    hd = A(.425, 0, .86)
    T("frame", hd + [0, 0, .06], hd - [.0, 0, .06], r=.028)
    T("frame", hd, (.10, 0, .80), (-.22, 0, .755), r=.020)
    for s in (-1, 1):
        T("frame", hd - [0, 0, .04], (.315, s * .055, .62), (.245, s * .095, .33), (.12, s * .105, .245), (-.16, s * .105, .245), (-.26, s * .105, .36), (-.245, s * .095, .74))
        T("frame", (-.22, s * .07, .745), (-.50, s * .098, .745), (-.80, s * .098, .775))
        T("frame", (-.24, s * .10, .52), (-.50, s * .112, .72), r=.012)
        T("swing", (-.23, s * .075, .385), (xr + .02, s * .098, R + .004), r=.0185)
        m.spring((-.475, s * .128, .715), (xr + .035, s * .128, .355), .0265, .0045, 9)
        T("peg", (-.12, s * .11, .315), (-.12, s * .235, .315), r=.0130, sw="rubber")
        T("peg", (-.42, s * .12, .345), (-.42, s * .225, .345), r=.0110, sw="rubber")
        blinker(m, (.475, s * .10, .865), s, "chrome"); blinker(m, (-.885, s * .030, .640), s, "chrome")
        if m.lod < 2:
            shape(m, "carb", None, lambda P: smin(cap(P, A(-.045, s * .062, .655), A(-.135, s * .062, .675), .030, .036), rbox(P, (-.085, s * .062, .625), (.022, .022, .035), .008), .01), (-.18, min(0, s * .115), .57), (.0, max(0, s * .115), .73), .0085, .0008, sw="alloy")
        shape(m, "side", "paint", lambda P: smax(rbox(P, (-.275, s * .112, .610), (.105, .014, .085), .012), .55 * (P[..., 0] + .275) - (P[..., 2] - .610) * -1 - .085, .01), (-.40, min(s * .09, s * .14), .50), (-.15, max(s * .09, s * .14), .71), .0070, .0006)
    m.box("airbox", "black", (-.255, 0, .640), (.105, .088, .085), .025)
    m.box("battery", "black", (-.33, 0, .52), (.060, .075, .070), .012)
    m.box("coil", "black", (.16, 0, .775), (.060, .030, .018), .008)
    if m.lod == 0:
        for s in (-1, 1):  # plug leads, throttle cables, hoses
            m.rod_("lead", "black", smooth([(.15, s * .02, .775), (.20, s * .05, .74), (.175, s * .06, .69)], 9), .0042, (5, 4, 3))
            m.rod_("cable", "black", smooth([(-.09, s * .062, .70), (-.06, s * .06, .765), (.12, s * .035, .790), (.40, s * .03, .93)], 12), .0035, (5, 4, 3))
        m.turned_("horn", None, [(0, .012), (.030, .010), (.040, .002), (.041, -.014), (.02, -.022), (0, -.022)], (.385, .0, .665), (20, 10, 5), sw="chrome", axis="x_")
    calliper(m, (xf, 0, R), top, -.098, .150)
    pipes(m, (-1, 1), [(.150, .062, .665), (.225, .064, .650), (.285, .080, .50), (.240, .108, .290), (.10, .132, .235), (-.20, .145, .255)], .0195, [(-.22, .147, .262), (-.86, .172, .345)])
    tank_(m, -.135, .405, .785, .985, k.get("tank", .128))
    seat(m, [(-.80, .845, .92), (-.55, .835, 1.05), (-.32, .815, 1.0), (-.12, .820, .72)], .125)
    mudguard(m, xr, R, .042, .078, 38, 178, "paint")
    mudguard(m, xf, R, .024, .066, 40, 150, None if k.get("wire") else "paint", "chrome" if k.get("wire") else None)
    for s in (-1, 1):
        T("stay", (xf, s * .078, R + .01), (xf - .05, s * .066, R + .30), r=.0055, sw="chrome")
        T("rail", (-.52, s * .125, .815), (-.80, s * .112, .84), (-.895, s * .03, .835), (-.895, 0, .835), r=.0085, sw="chrome")
    lamp(m, (.545, 0, .895), .088, .115, "chrome")
    T("ear", (.47, -.09, .89), (.53, -.092, .89), r=.012, sw="chrome"); T("ear", (.47, .09, .89), (.53, .092, .89), r=.012, sw="chrome")
    for s in (-1, 1):  # speedometer and revolution counter
        m.turned_("clock", None, [(0, .032), (.036, .032), (.040, .026), (.040, -.010), (.026, -.030), (0, -.034)], (.500, s * .050, 1.020), (22, 11, 6), sw="chrome")
        if m.lod < 2:
            m.turned_("clock", None, [(0, .0335), (.034, .0335), (.034, .030)], (.500, s * .050, 1.020), (18, 9, 5), sw="gloss")
    c = bars(m, (.430, 0, 1.015), .385, .055, .135)
    for s in (-1, 1):
        mirror(m, (.335, s * .27, 1.085), (.345, s * .315, 1.215), s, True, "chrome")
    m.box("tail", "chrome", (-.925, 0, .655), (.045, .040, .028), .010); m.box("tail", "red", (-.968, 0, .655), (.014, .036, .024), .009)
    T("bracket", (-.93, 0, .63), (-1.00, 0, .56), r=.009)
    plate(m, (-1.005, 0, .545))
    drive(m, xr, R, (-.12, .385))
    stand(m, (-.16, .115, .265))


def drive(m, xr, R, eng, r=.082, y=.052):
    """chain with its guard"""
    a, b = A(xr, y, R), A(eng[0], y, eng[1])
    m.turned_("sprocket", None, [(.02, .003), (r, .003), (r, -.003), (.02, -.003)], a, (36, 14, 6), sw="steel", axis="y")
    if m.lod < 2:
        for q in (r, -r):
            m.rod_("chain", "steel", [a + [0, 0, q], b + [0, 0, q * .42]], .0062, (5, 4, 3))
        d = b - a
        m.box("chainguard", "black", tuple(a + d * .45 + [0, .006, r * .86]), (np.linalg.norm(d) * .42, .016, .010), .004)


def stand(m, at, reach=.17):
    a = A(*at)
    e = A(a[0] + .03, a[1] + reach * .92, .012)
    m.rod_("stand", "black", [a, e], .0105, (8, 5, 3))
    m.box("stand", "black", tuple(e), (.030, .022, .006), .004)


def sport(m, k):
    """full fairing, clip-on bars, a seat for one and a half"""
    xr, xf, R = -.68, .72, .308
    top = A(.440, 0, .930)
    wheel(m, xr, R, .088, .218, 5, .105, "blackrim", sides=(-1,))
    wheel(m, xf, R, .060, .218, 5, .158, "blackrim", sides=(-1, 1))
    fork(m, (xf, 0, R), top, .100, .0215, "chrome", "gunmetal", True)
    for s in (-1, 1): calliper(m, (xf, 0, R), top, s * .100, .158)
    engine(m, (.05, 0, .400), w=.165, sw="gunmetal")
    T = lambda tag, *p, r=.0155, sw="black": m.rod_(tag, sw, smooth(p, m.seg(12, 6, 3)) if len(p) > 2 else p, r, (10, 6, 3))
    for s in (-1, 1):
        # beam of cast aluminium from the steering head down to the pivot of the swingarm
        shape(m, "beam", None, lambda P: smin(cap(P * [1, 1.9, 1], A(.40, s * .095, .80), A(.02, s * .245, .70), .050, .050), cap(P * [1, 1.9, 1], A(.02, s * .245, .70), A(-.22, s * .215, .42), .050, .058), .03), (-.32, min(s * .02, s * .20), .32), (.48, max(s * .02, s * .20), .88), .0095, .0008, sw="gunmetal")
        shape(m, "swing", None, lambda P: cap(P * [1, 1.5, 1], A(-.20, s * .120, .390), A(xr, s * .165, R), .044, .030), (-.76, min(s * .02, s * .17), .22), (-.12, max(s * .02, s * .17), .48), .0095, .0008, sw="gunmetal")
        T("peg", (-.20, s * .13, .345), (-.22, s * .235, .350), r=.0120, sw="alloy")
        blinker(m, (-.862, s * .040, .725), s)
    # fairing: a shell around the engine and the headlights, open behind and above the front wheel
    def body(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        nose = ((np.clip(x - .42, 0, 1) / .42) ** 2 + (y / .205) ** 2.2 + ((z - .82 + .10 * np.clip(x - .42, 0, 1)) / .20) ** 2) ** .5 - 1
        nose = nose * .17
        w = itp(z, (.20, .34, .55, .78, .95), (.115, .190, .232, .205, .10))
        lx = itp(z, (.20, .32, .55, .72, .95), (-.16, -.27, -.12, .06, .20))
        hx = itp(z, (.20, .32, .50, .72, .95), (.24, .40, .43, .56, .56))
        side = smax(smax(y - w, np.abs(z - .55) - .345, .05), smax(lx - x, x - hx, .03), .035)
        return smin(nose, side, .045)

    def fair(P):
        d = body(P)
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        d = smax(d, -(d + .0125) if m.lod < 2 else -1., .003)
        d = smax(d, -smax(np.hypot(x - xf, z - R) - .355, y - .30, .01), .008)           # room for the front wheel
        d = smax(d, -smax(y - .150, .985 - x * .30 - z, .012), .008) if False else d
        d = smax(d, z - (.985 - .52 * np.clip(x - .40, -.2, .5)) + .0, .010)               # rim below the screen
        d = smax(d, (z - .845) + .9 * (.335 - x), .015)                                     # towards the tank
        vent = smax(rbox(np.stack([x + .55 * (z - .52), y, z], -1), (.115, .225, .535), (.095, .10, .040), .012), -99., .001)
        return smax(d, -vent, .008)
    shape(m, "fairing", "paint", fair, (-.32, -.26, .17), (.88, .26, 1.06), .0098, .0006, nw=.10)
    shape(m, "inner", None, lambda P: smax(body(P) + .020, -(smax(np.hypot(P[..., 0] - xf, P[..., 2] - R) - .345, -99., .001)), .01), (-.30, -.24, .19), (.84, .24, .86), .0160, .0015, sw="undercoat")
    for s in (-1, 1):  # two slanted headlights
        o = A(.735, s * .078, .835)
        shape(m, "light", None, lambda P: smax(np.abs(body(P) + .001) - .0045, smax(np.abs(P[..., 1] - o[1]) - .060, np.abs(P[..., 2] - o[2] - .25 * (np.abs(P[..., 1]) - .078)) - .026, .014), .002), o - [.10, .08, .06], o + [.12, .08, .07], .0060, .0005, sw="gloss")
        if m.lod == 0:
            shape(m, "lens", None, lambda P: smax(np.abs(body(P) - .0035) - .0020, np.hypot(P[..., 1] - o[1], P[..., 2] - o[2]) - .019, .002), o - [.10, .05, .05], o + [.12, .05, .05], .0045, .0004, sw="bucket")
    if m.lod < 2:  # tinted screen
        a, t = np.meshgrid(np.linspace(-1, 1, m.seg(19, 9, 3)), np.linspace(0, 1, m.seg(15, 7, 3)), indexing="ij")
        x = .660 - .300 * t - .05 * np.abs(a) ** 3 * (1 - t)
        y = a * itp(t, (0, .35, .75, .93, 1), (.120, .140, .118, .085, .050))
        z = .885 + .235 * t ** .82 - 1.9 * y ** 2 * (1 - .5 * t)
        V = np.stack([x, y, z], -1).reshape(-1, 3)
        q = np.arange(len(V)).reshape(a.shape)
        F = np.concatenate([np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:]], -1).reshape(-1, 3), np.stack([q[:-1, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 3)])
        N = np.zeros_like(V)
        fn_ = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for j in range(3): np.add.at(N, F[:, j], fn_)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        if N[:, 2].mean() < 0: F, N = F[:, ::-1], -N
        m.add("screen", "car_glass_dark", V, F, N, np.zeros((len(V), 2)), None)
        m.add("screen", "car_glass_dark", V - N * .003, F[:, ::-1], -N, np.zeros((len(V), 2)), None)
    tank_(m, -.165, .335, .755, .985, .148)
    seat(m, [(-.44, .840, .95), (-.32, .815, 1.05), (-.15, .815, .70)], .135, .030)

    def tail(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        t = np.clip((x + .92) / .55, 0, 1)
        c, h, w = itp(t, (0, 1), (.895, .775)), itp(t, (0, 1), (.016, .070)), itp(t, (0, .35, 1), (.030, .085, .135))
        return smax(smax(np.hypot(y / w, (z - c) / h) * .05 - .05, np.maximum(-.93 - x, x + .36), .02), -99., .001)
    shape(m, "tail", "paint", tail, (-.96, -.17, .68), (-.33, .17, .94), .0095, .0006, nw=.10)
    seat(m, [(-.80, .915, .60), (-.62, .900, .92), (-.47, .872, .95)], .105, .020)
    m.box("tail", "red", (-.918, 0, .885), (.014, .032, .012), .006)
    mudguard(m, xf, R, .016, .070, 60, 150, "paint")
    mudguard(m, xr, R, .020, .085, 62, 118, None, "black")
    pipes(m, (-1,), [(.16, .02, .60), (.24, .02, .50), (.22, .03, .30), (.05, .05, .215), (-.20, .09, .235), (-.34, .135, .30)], .024, [(-.36, .142, .315), (-.74, .205, .520)], "gunmetal", .056)
    for s in (-1, 1):
        o = A(.395, s * .235, .905)
        m.rod_("bar", "black", [(.42, s * .10, .915), (.345, s * .330, .885)], .0110, (10, 6, 3))
        m.rod_("grip", "rubber", [(.385, s * .215, .902), (.345, s * .335, .884)], .0175, (12, 7, 4))
        if m.lod < 2:
            m.rod_("lever", "alloy", [(.435, s * .19, .905), (.425, s * .27, .893), (.385, s * .335, .880)], .0050, (6, 4, 3))
            m.box("switch", "black", (.392, s * .200, .905), (.020, .018, .022), .006)
        mirror(m, (.565, s * .135, .955), (.520, s * .275, 1.075), s, False)
    shape(m, "hugger", None, lambda P: smax(cap(P * [1, .55, 1], A(-.775, 0, .860), A(-.945, 0, .600), .024, .015), -99., .001), (-1.0, -.09, .55), (-.72, .09, .92), .0080, .0008, sw="black"); plate(m, (-.968, 0, .595), 28)
    drive(m, xr, R, (-.12, .385))
    stand(m, (-.18, .13, .285))


def calliper(m, axle, top, y, disc):
    a, t = A(*axle), A(*top)
    d = (t - a) / np.linalg.norm(t - a)
    c = a + d * disc * .72 + A(-.045, 0, 0)
    m.box("calliper", "gunmetal", (c[0], y * .74, c[2]), (.038, .030, .048), .012)
    if m.lod == 0:
        m.rod_("hose", "black", smooth([c + [0, y * .8, .04], a + d * .36 + [-.05, y * 1.15, 0], a + d * .62 + [-.03, y * 1.0, 0], t + [-.02, y * .6, 0]], 12), .0042, (5, 4, 3))


def cruiser(m, k):
    """long and low, two cylinders in a V, bars that come back to the rider"""
    xr, xf, R = -.76, .90, .322
    top = A(.500, 0, .985)
    wheel(m, xr, R, .078, .215, 0 if k.get("wire", 1) else 5, .115, "chrome", sides=(-1,))
    wheel(m, xf, R + .004, .052, .250, 0 if k.get("wire", 1) else 5, .150, "chrome", sides=(1,))
    fork(m, (xf, 0, R), top, .105, .0225)
    calliper(m, (xf, 0, R), top, .105, .150)
    m.k["block"] = "gloss"
    engine(m, (.045, 0, .375), w=.135, twin=True, sw="alloy")
    m.k["block"] = "gunmetal"
    T = lambda tag, *p, r=.0165, sw="black": m.rod_(tag, sw, smooth(p, m.seg(12, 6, 3)) if len(p) > 2 else p, r, (10, 6, 3))
    hd = A(.475, 0, .85)
    T("frame", hd + [-.02, 0, .07], hd + [.03, 0, -.07], r=.030)
    T("frame", hd, (.10, 0, .775), (-.30, 0, .600), r=.021)
    for s in (-1, 1):
        T("frame", hd - [-.02, 0, .04], (.40, s * .06, .55), (.33, s * .10, .28), (.18, s * .11, .205), (-.22, s * .11, .205), (-.36, s * .11, .34), (-.33, s * .10, .60))
        T("frame", (-.32, s * .09, .595), (-.55, s * .118, .640), (-.82, s * .118, .650))
        T("swing", (-.33, s * .085, .345), (xr + .02, s * .118, R), r=.0200)
        m.spring((-.560, s * .148, .615), (xr + .06, s * .148, .345), .0280, .0048, 8)
        m.box("board", "rubber", (.265, s * .235, .275), (.120, .050, .010), .008); T("peg", (.265, s * .10, .235), (.265, s * .235, .262), r=.013)
        blinker(m, (.49, s * .12, .80), s, "chrome"); blinker(m, (-.93, s * .06, .60), s, "chrome")
    m.turned_("air", None, [(0, .050), (.060, .050), (.082, .040), (.086, .012), (.060, 0)], (.075, -.165, .640), (30, 14, 7), sw="chrome", axis="y") if False else shape(m, "air", None, lambda P: cyl(P, (.070, -.175, .640), "y", .085, .030, .014), (-.03, -.23, .54), (.18, -.12, .74), .0085, .0007, sw="chrome")
    pipes(m, (-1,), [(.225, .06, .640), (.290, .11, .590), (.295, .155, .40), (.10, .170, .240), (-.20, .172, .225)], .0225, [(-.20, .172, .225), (-1.02, .180, .285)])
    pipes(m, (-1,), [(-.030, .06, .660), (.030, .13, .600), (.050, .172, .44), (-.04, .176, .335), (-.24, .176, .315)], .0225, [(-.24, .176, .315), (-1.02, .182, .375)])
    tank_(m, -.18, .400, .735, .935, .150)
    seat(m, [(-.80, .800, .72), (-.60, .795, .86), (-.52, .770, 1.10), (-.34, .690, 1.18), (-.14, .735, .75)], .145, .040, col=(1.6, 1.15, .85) if k.get("tan") else (1, 1, 1))
    mudguard(m, xr, R, .050, .098, 20, 172, "paint", deep=.75)
    mudguard(m, xf, R, .030, .078, 25, 165, "paint", deep=.70)
    for s in (-1, 1):
        T("stay", (xf, s * .085, R + .01), (xf - .03, s * .080, R + .31), r=.0060, sw="chrome")
        T("rail", (-.42, s * .135, .66), (-.62, s * .128, .700), (-.86, s * .115, .720), r=.0110, sw="chrome")
    lamp(m, (.625, 0, .885), .090, .125, "chrome")
    for s in (-1, 1): T("ear", (.53, s * .10, .88), (.60, s * .094, .88), r=.012, sw="chrome")
    m.turned_("clock", None, [(0, .024), (.046, .024), (.052, .016), (.052, -.012), (0, -.030)], (.13, 0, .940), (24, 12, 6), sw="chrome")
    for s in (-1, 1): T("riser", (.462, s * .05, .985), (.452, s * .05, 1.035), r=.014, sw="chrome")
    bars(m, (.455, 0, 1.030), .415, .120, .270, .0127)
    for s in (-1, 1):
        mirror(m, (.275, s * .31, 1.145), (.290, s * .365, 1.265), s, False, "chrome")
    m.box("tail", "chrome", (-1.045, 0, .590), (.026, .040, .028), .010); m.box("tail", "red", (-1.070, 0, .590), (.012, .036, .023), .009)
    plate(m, (-1.090, 0, .490), 15)
    if k.get("bags") and m.lod < 2 or k.get("bags"):
        for s in (-1, 1):
            shape(m, "bag", None, lambda P: smax(rbox(P, (-.80, s * .235, .500), (.190, .070, .130), .040), -(np.abs(P[..., 2] - .575) - .0022) if m.lod == 0 else -1., .003), (-1.02, min(s * .14, s * .33), .34), (-.58, max(s * .14, s * .33), .66), .0110, .0008, sw="rubber", col=(1.7, 1.2, .9) if k.get("tan") else (1.2, 1.15, 1.1))
    drive(m, xr, R, (-.15, .37))
    stand(m, (-.14, .12, .225), .19)


# ================================================================ scooter
def scooter(m, k):
    """pressed steel body, leg shield, flat floor, small wheels"""
    new = k.get("new")
    xr, xf, R = -.585, .685, .232
    wheel(m, xr, R, .056, .158, 5, .0, "alloy", drum=.075)
    wheel(m, xf, R, .053, .158, 5, .100, "alloy", sides=(-1,))
    T = lambda tag, *p, r=.0155, sw="black": m.rod_(tag, sw, smooth(p, m.seg(12, 6, 3)) if len(p) > 2 else p, r, (10, 6, 3))
    d = A(-.27, 0, .74); d /= np.linalg.norm(d)
    T("column", (.585, 0, .46), (.385, 0, .97), r=.026)
    if new:
        for s in (-1, 1):
            T("fork", (xf, s * .074, R), (.60, s * .074, .56), r=.0190, sw="alloy")
    else:
        T("fork", (xf, -.085, R), (xf - .035, -.085, .40), (.605, -.055, .50), (.605, 0, .54), r=.0230, sw="alloy")

    def shield(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        xc = itp(z, (.24, .32, .55, .95), (.36, .455, .455, .375)) + .03 - .85 * y ** 2 * itp(z, (.3, .6, .95), (1.1, 1.0, .5))
        w = itp(z, (.25, .40, .62, .82, .95), (.175, .235, .262, .215, .110) if not new else (.175, .225, .240, .220, .135))
        e = smax(np.abs(x - xc) - .009, smax(y - w, np.abs(z - .60) - .355, .06), .006)
        e = smin(e, smax(np.hypot(x - xc, y - w) - .0125, np.abs(z - .58) - .28, .01), .006)                  # rolled edge
        h = cap(P, A(.560, 0, .505), A(.425, 0, .93), .058, .042)                                         # housing of the steering
        if new:
            h = smin(h, rbox(np.stack([x + .34 * (z - .7), y, z], -1), (.475, 0, .70), (.055, .115, .135), .045), .03)
        return smin(e, h, .035)
    shape(m, "shield", "paint", shield, (.18, -.30, .22), (.62, .30, 1.02), .0085, .0006, nw=.10)

    def inside(P):  # glove box behind the shield
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        return smax(rbox(np.stack([x + .20 * (z - .6), y, z], -1), (.360, 0, .665), (.060, .200, .150), .035), -99., .001)
    shape(m, "glove", None if new else "paint", inside, (.22, -.23, .48), (.48, .23, .86), .0095, .0007, sw="black" if new else None)

    def fender(P):
        x, y, z = P[..., 0] - xf, np.abs(P[..., 1]), P[..., 2] - R
        o = ((np.maximum(np.abs(x + .01), 0) / .300) ** 2 + (y / .118) ** 2.6 + (np.maximum(z, 0) / .302) ** 2) ** .5 - 1
        o = o * .11
        g = smax(smax(o, -(o + .012), .003), .030 + .10 * np.clip(x, -.3, .3) - z, .012)
        return smax(g, -smax(y - .060, np.hypot(x, z) - R - .010, .005), .004)
    shape(m, "fender", "paint", fender, (xf - .34, -.15, R - .02), (xf + .33, .15, R + .33), .0078, .0006, nw=.10)

    def floor(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        return smax(rbox(P, (.13, 0, .262), (.33, .178, .024), .018), -99., .001)
    shape(m, "floor", "paint", floor, (-.22, -.20, .22), (.48, .20, .30), .0085, .0006)
    if m.lod < 2:
        for y in (-.125, -.075, -.025, .025, .075, .125):
            m.box("mat", "rubber", (.13, y, .2875), (.235, .010, .0030), .002)

    def hull(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        t = np.clip((x + .92) / .74, 0, 1)
        w = itp(t, (0, .25, .6, 1), (.075, .135, .150, .125))
        top = itp(t, (0, .3, .8, 1), (.735, .755, .745, .735))
        low = itp(t, (0, .25, .5, .9, 1), (.600, .470, .400, .270, .250))
        b = smax(smax(y - w, np.maximum(z - top, low - z), .045), np.maximum(-.935 - x, x + .175), .045)
        if new:
            f_ = rbox(np.stack([x - .25 * (z - .55), y, z], -1), (-.54, 0, .565), (.330, .186, .105), .055)
            b = smin(b, f_, .030)
        else:
            for s in (1,):
                c = ell(P * [1, 1, 1] if False else np.stack([x, y, z], -1), (-.535, .150, .478), (.335, .088, .172))        # the cheeks
                b = smin(b, c, .012)
        b = smax(b, -smax(np.hypot(x - xr, z - R) - .262, y - .088, .010), .008)
        b = smax(b, -smax(np.hypot(x - xr, z - R) - .205, y - .5, .010), .012)
        return b
    shape(m, "hull", "paint", hull, (-.96, -.27, .23), (-.14, .27, .80), .0092, .0006, nw=.10)
    # engine and gearbox beside the wheel, exhaust on the other side
    shape(m, "engine", None, lambda P: smin(rbox(P, (-.45, .085, .275), (.165, .055, .070), .030), cyl(P, (xr, .095, R), "y", .088, .035, .015), .02), (-.70, 0, .12), (-.26, .17, .38), .0100, .0009, sw="alloy")
    shape(m, "silencer", None, lambda P: smax(cap(P * [1, 1, 1], A(-.40, -.150, .215), A(-.80, -.155, .275), .050, .058), -99., .001), (-.90, -.23, .14), (-.33, -.07, .36), .0100, .0009, sw="gunmetal" if new else "steel")
    if new and m.lod < 2:
        m.box("heatshield", "alloy", (-.60, -.212, .262), (.115, .006, .030), .005)
    m.spring((-.70, .098, .56), (xr - .02, .098, .30), .0260, .0050, 7)
    seat(m, [(-.85, .842, .74), (-.60, .845, 1.0), (-.42, .818, 1.05), (-.16, .822, .74)], .150, .045, "tan" if k.get("tan") else "black")
    # handlebars in their housing
    hz = 1.015

    def headset(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        a = ell(P, (.375, 0, hz), (.105, .125, .062))
        b = cap(np.stack([x, y, z * 1.25], -1), A(.365, .05, hz * 1.25), A(.315, .235, (hz + .012) * 1.25), .038, .026)
        return smin(a, b, .03)
    shape(m, "headset", "paint", headset, (.22, -.28, .92), (.50, .28, 1.10), .0075, .0006, nw=.10)
    lamp(m, (.468, 0, hz - .004), .066, .07, "chrome")
    for s in (-1, 1):
        g = A(.315, s * .235, hz + .012); e = A(-.10, s, .02); e /= np.linalg.norm(e)
        m.rod_("grip", "rubber", [g - e * .01, g + e * .120], .0175, (12, 7, 4))
        if m.lod < 2:
            m.rod_("lever", "alloy", smooth([g + [.035, 0, .0], g + e * .04 + [.052, 0, -.004], g + e * .12 + [.046, 0, -.008]], m.seg(7, 4, 3)), .0050, (6, 4, 3))
        mirror(m, (.335, s * .180, hz + .040), (.330, s * .255, hz + .205), s, not new, "gloss" if new else "chrome")
        q = onto(shield, (.8, s * (.160 if not new else .165), .775 if not new else .72), (-1, 0, 0), .004)
        m.box("blinker", "chrome", tuple(q), (.014, .034, .018), .007); m.box("blinker", "amber", tuple(q + [.008, 0, 0]), (.014, .029, .013), .008)
        m.box("blinker", "amber", tuple(onto(hull, (-1.2, s * .068, .655), (1, 0, 0), .006)), (.016, .017, .019), .007)
    if m.lod < 2:
        m.turned_("clock", None, [(0, .006), (.040, .006), (.046, 0), (.046, -.02)], (.345, 0, hz + .058), (22, 11, 6), sw="chrome")
    m.box("tail", "red", (-.930, 0, .665), (.020, .046, .026), .012)
    plate(m, (-.955, 0, .535), 12)
    T("bracket", (-.90, 0, .62), (-.95, 0, .545), r=.010)
    if k.get("rack") or k.get("case"):
        for s in (-1, 1):
            T("rack", (-.76, s * .075, .760), (-.90, s * .085, .820), (-1.06, s * .080, .825), (-1.09, 0, .825), r=.0075, sw="chrome")
        for x in (-.92, -1.0):
            T("rack", (x, -.083, .823), (x, .083, .823), r=.0060, sw="chrome")
    if k.get("case"):
        shape(m, "case", None, lambda P: smax(smax(rbox(np.stack([P[..., 0] + .0, P[..., 1], P[..., 2]], -1), (-1.00, 0, .985), (.165, .195, .150), .065), -(np.abs(P[..., 2] - .965) - .0025) if m.lod == 0 else -1., .004), -99., .001), (-1.20, -.23, .80), (-.80, .23, 1.17), .0110, .0008, sw="rubber", col=(1.3, 1.3, 1.35))
        m.box("case", "red", (-1.168, 0, .925), (.006, .10, .016), .004)
    if k.get("screen") and m.lod < 2:
        def pane(P):
            x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
            return smax(np.abs(x - (.470 - .30 * (z - 1.05) - .9 * y ** 2)) - .0028, smax(y - itp(z, (1.06, 1.2, 1.44), (.15, .235, .185)), np.abs(z - 1.25) - .19, .07), .003)
        v, f, n = __import__("parts").iso(pane, (.24, -.27, 1.04), (.52, .27, 1.47), .0085, .0006, nw=.05)
        m.add("screen", "car_glass", v, f, n / np.linalg.norm(n, axis=1, keepdims=True), np.zeros((len(v), 2)), None)
        for s in (-1, 1): T("screen", (.40, s * .10, hz + .03), (.445, s * .10, 1.15), r=.0055, sw="chrome")
    stand(m, (-.10, .12, .235), .13)


def covered(m, k):
    """under a cover of grey cloth: only the feet of the wheels show"""
    long = k.get("long", 1)
    xr, xf, R = (-.68, .74, .318) if long else (-.585, .685, .232)
    for x in (xr, xf):
        wheel(m, x, R, .058, R - .080, 5, sw="gunmetal")
    S = np.array([(-1.02, .62, .11), (-.90, .80, .15), (-.60, .87, .165), (-.20, .88, .17), (.02, .97, .20), (.20, 1.06, .29), (.38, 1.14, .375), (.50, 1.10, .33), (.66, .94, .20), (.86, .72, .12), (1.08, .50, .09)]) if long else \
        np.array([(-.98, .66, .12), (-.85, .84, .16), (-.55, .87, .175), (-.20, .86, .18), (.02, .84, .21), (.18, .95, .28), (.34, 1.09, .355), (.45, 1.05, .31), (.58, .88, .20), (.75, .62, .13), (.96, .42, .10)])
    low = .17

    def raw(P):
        x, y, z = P[..., 0], np.abs(P[..., 1]), P[..., 2]
        top, w = (itp(x, S[:, 0], S[:, i]) for i in (1, 2))
        # it hangs from the bars and the seat: wide where it rests, gathered by the band in its hem below, with folds that run down
        v = np.clip((top - z) / (top - low), 0, 1)
        hang = w + (.215 + .3 * (w - .2) - w) * v ** .85 + .035 * np.sin(np.pi * v) * np.clip((.30 - w) / .10, 0, 1) - .30 * w * np.clip(1 - v / .12, 0, 1) ** 2
        a = x * 9 + .8 * np.sin(x * 5.3 + np.sign(P[..., 1]) * 1.4) + .9 * v
        fold = (.013 * np.sin(a * 3.1) + .007 * np.sin(a * 7.1 + 1.3)) * np.clip(v * 2.2, .05, 1) + .004 * np.sin(z * 13 + x * 11)
        d = smax(y - hang - fold, z - top - .006 * np.sin(x * 15 + y * 9), .060)
        d = smax(d, np.maximum(S[0, 0] - x, x - S[-1, 0]) + .010 * np.sin(z * 15), .06)
        hem = low + .030 * np.sin(x * 7 + np.sign(P[..., 1])) + .008 * np.sin(x * 29)
        return smax(d, hem - z, .010)

    def cloth(P):  # a true distance near the surface, or steep places tear
        e, d = .004, raw(P)
        g = np.sqrt(sum(((raw(P + np.eye(3)[i] * e) - d) / e) ** 2 for i in range(3)))
        return d / np.maximum(g, .8)
    c = np.array(k.get("cloth", (.36, .37, .39))) / .7
    shape(m, "cover", None, cloth, (-1.10, -.47, .08), (1.15, .47, 1.20), .0135, .0012, sw="headliner", col=c, nw=.06)
    if m.lod < 2 and k.get("strap", 1):
        for x in (-.35, .30):  # straps under the belly
            q = np.linspace(-1, 1, 9)
            w = float(itp(x, S[:, 0], S[:, 2])) * .3 + .175
            m.rod_("strap", "black", np.stack([x + 0 * q, q * (w + .006), .30 - .10 * (1 - q ** 2)], 1), .008, (5, 4, 3))


LOOKS = {0: [dict(fn=scooter), dict(fn=scooter, new=1, case=1, screen=1, dirt=.6), dict(fn=scooter, tan=1, rack=1, screen=0, dirt=.2), dict(fn=scooter, new=1, dirt=.5, rack=1), dict(fn=covered, long=0, cloth=(.30, .31, .34))],
         1: [dict(fn=classic), dict(fn=sport, dirt=.3, can="gunmetal"), dict(fn=cruiser, bags=1, dirt=.4), dict(fn=classic, wire=1, tank=.120, dirt=.2, coil="gloss"), dict(fn=covered, long=1), dict(fn=cruiser, tan=1, dirt=.2)]}


def build(v, i, lod):
    k = LOOKS[v][i]
    m = Moto(dict(seed=900 + 20 * v + i, h=1.2, lean=0, **{q: x for q, x in k.items() if q != "fn"}), lod)
    k["fn"](m, m.k)
    a = 9. if k["fn"] is not covered else 7.
    for j, q in enumerate(m.out):  # on the side stand, to its left; then the front from +x to -Y
        x, n = (rot(z, "x", -a) if False else np.stack([z[:, 0], z[:, 1] * np.cos(np.radians(a)) + z[:, 2] * np.sin(np.radians(a)), z[:, 2] * np.cos(np.radians(a)) - z[:, 1] * np.sin(np.radians(a))], 1) for z in (np.asarray(q[2], float), np.asarray(q[4], float)))
        if q[0] in ("stand",):
            x[:, 2] = np.maximum(x[:, 2], .002)
        x, n = (np.stack([z[:, 1], -z[:, 0], z[:, 2]], 1) for z in (x, n))
        m.out[j] = (*q[:2], x, q[3], n, *q[5:])
    return m


def export(src, out):
    import glb
    sys.path.append(str(Path(__file__).resolve().parents[1] / "cars"))
    from export import MATERIALS
    from kerb_export import part
    ents, looks, far = {}, {f"scooter.v{v}": len(l) for v, l in LOOKS.items()}, []
    for v, l in LOOKS.items():
        for i, k in enumerate(l):
            n = f"scooter.v{v}.v{i}"
            L = [(f"{n}.l{q}", part(src / f"{n}.l{q}.npz")) for q in (0, 1, 2)]
            size, gz = glb.write(out / f"{n}.glb", L[:1])
            far += L[1:]
            ents[n] = glb.entry("scooter.far.glb", L, near=f"{n}.glb", own=True)
            print(n, [x["tris"] for x in ents[n]["lods"]], ents[n]["size"], f"{size / 1e6:.2f} MB")
    print("far", glb.write(out / "scooter.far.glb", far)[0] / 1e6, "MB")
    slots = {s for e in ents.values() for l in e["lods"] for s in l["slots"]}
    glb.publish(out, "scooters", ents, looks, {m: MATERIALS[m] for m in slots}, drop=("scooter.",))


if __name__ == "__main__":
    if "--export" in sys.argv:
        sys.exit(export(Path(sys.argv[1]), Path(sys.argv[3])))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for v, l in LOOKS.items():
        for i in range(len(l)):
            if len(sys.argv) > 2 and f"{v}.{i}" not in sys.argv[2:]:
                continue
            r = []
            for lod in (0, 1, 2):
                info = build(v, i, lod).save(out / f"scooter.v{v}.v{i}.l{lod}.npz")
                r.append(sum(n for n, _ in info.values()))
                if lod == 0:
                    top = {k: n for k, (n, _) in sorted(info.items(), key=lambda t: -t[1][0])[:9]}
            print(v, i, r, top, flush=True)
