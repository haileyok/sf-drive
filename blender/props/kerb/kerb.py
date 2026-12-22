"""Things along the kerb: parking meters, hydrants, plastic posts, racks for bicycles, pay stations, bus stops, benches, bins, letter boxes, paper boxes, fire alarms, bollards.
python kerb.py <folder> [kind ...]   writes <kind>.v<variant>.v<look>.l<k>.npz

Front = -Y here (+z in the game: the street), x here = minus the game's x. Sizes are in docs/PROPS.md. Posts wear the skins of the lamp posts (slot steel_skin)."""
import sys
from pathlib import Path
import numpy as np
P_ = Path(__file__).resolve().parents[1]
sys.path += [str(P_), str(P_ / "cars"), str(P_ / "poles")]
import kerb_sheet
import news
import steel_sheet
from panels import compact, simplify
from parts import iso, lathe, rbox, rot, sweep
from pole import ring, up
from steel import Steel, rrect
from surf import smax, smin, split

KERB = "kerb"
CAPS = {0: (.42, .44, .45), 1: (.86, .60, .05), 2: (.62, .05, .05), 3: (.07, .33, .14), 4: (.06, .18, .52), 5: (.03, .03, .035), 6: (.22, .11, .05)}
rnd3 = lambda *a: np.array(a, float)


def ell(P, c, r):
    r = np.asarray(r, float)
    q = (P - np.asarray(c, float)) / r
    return (np.linalg.norm(q, axis=-1) - 1) * r.min()


def cyl(P, c, axis, r, half, k=.004):
    """cylinder along an axis with a rounded edge"""
    q = P - np.asarray(c, float)
    i = "xyz".index(axis)
    d = np.sqrt(sum(q[..., j] ** 2 for j in range(3) if j != i))
    return smax(d - r, np.abs(q[..., i]) - half, k)


class Kerb(Steel):
    tex, bits = kerb_sheet, KERB

    def __init__(self, look, lod):
        super().__init__(look, lod)
        # a knock from a car: everything leans about the ground
        self.lean = self.lean + np.radians(np.array(look.get("knock", (0, 0)), float))

    def steel(self, what, *a, **k):
        """stickers, straps, patches in the sidewalk: from the sheet of the lamp posts; only near by"""
        if self.lod:
            return
        self.tex, self.bits = steel_sheet, "steel_bits"
        getattr(super(), what)(*a, **k)
        self.tex, self.bits = kerb_sheet, KERB

    def rad(self, z):
        return np.full(np.shape(z), self.k.get("r", .0303))

    def stickers(self, n, r=.0303, z=(1.1, 1.95), at=0):
        self.k["r"], k = r, len(self.out)
        self.steel("stickers", n, r, z)
        self.out[k:] = [(t, m, v + [at, 0, 0], *q) for t, m, v, *q in self.out[k:]]

    def strap(self, *a, **k):
        self.steel("strap", *a, **k)

    def footing(self, *a, **k):
        self.steel("footing", *a, **k)

    def save(self, path):
        """one draw from the second level on: posts wear plain zinc or paint there"""
        if self.lod:
            tone = {"galv0": ("zinc", 1), "galv1": ("zinc", .8), "brown": ("rusty", .6), "green": ("white", (.05, .13, .09)), "conc": ("white", (.45, .44, .42))}
            sw, col = tone.get(self.metal, ("zinc", 1))
            self.out = [(t, KERB, v, f, n, kerb_sheet.swatch(sw, len(v)), np.ones((len(v), 3)) * col, *r) if mt.startswith('steel') else (t, mt, v, f, n, q, c, *r) for t, mt, v, f, n, q, c, *r in self.out]
        return super().save(path)

    # ---- adding
    def bent(self, v, n):
        """whole parts turn with the post"""
        return self.bend(v), n

    def solid(self, tag, area, fn, lo, hi, h, err, size=.5, col=None, nw=.10, sw=None, cut=None):
        """soft solid; area = tiled texture, or sw = plain swatch; h and err for the three levels; cut = [(axis, value, col below, col above)]"""
        k = self.lod
        h, err = (h, h * 1.6, h * 2.6)[k], (err, err * 4, err * 14)[k]
        v, f, n = iso(fn, lo, hi, h, err, nw=(nw, .03, .01)[k])
        return self.mesh(tag, area, v, f, n, size, col(v) if callable(col) else col, sw, cut)

    def mesh(self, tag, area, v, f, n, size=.5, col=None, sw=None, cut=None):
        if cut:
            ax, at, lo, hi = cut
            v, f, g, (n,), _ = split(v, f, v[:, ax] - at, [n])
            up_ = v[f][:, :, ax].mean(1) > at
            for ok, c in ((~up_, lo), (up_, hi)):
                if ok.any():
                    V, F, N = compact(v, f[ok], n)
                    self.mesh(tag, area, V, F, N, size, c, sw)
            return
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        if sw:
            self.add(tag, KERB, self.bend(v), f, n, kerb_sheet.swatch(sw, len(v)), col)
        elif self.lod == 2:  # one tone far off: the middle of the tile
            self.add(tag, KERB, self.bend(v), f, n, kerb_sheet.uv(area, np.clip(v[:, 0] / 9 + .5, .3, .7), np.clip(v[:, 2] / 9 + .4, .3, .7)), col)
        else:
            k = len(self.out)
            self.tiled(tag, area, size, v, f, n, mat=KERB, col=col)
            for i in range(k, len(self.out)):
                q = self.out[i]
                self.out[i] = (q[0], q[1], self.bend(q[2]), *q[3:])

    def turned_(self, tag, area, prof, at=(0, 0, 0), n=(24, 12, 7), size=.5, col=None, sw=None, deg=35, axis="z", cut=None):
        """lathe part: profile [(r, along the axis)], walked from the top down"""
        v, f = lathe(prof, self.seg(*n))
        v = up(v) if axis == "z" else np.stack([-v[:, 1], v[:, 0], v[:, 2]], 1) if axis == "y" else v
        V, F, N = self.fin(v, f, deg)
        self.mesh(tag, area, V + np.asarray(at, float), F, N, size, col, sw, cut)

    def tube(self, tag, path, r, n=(12, 7, 4), area=None, col=None, sw="zinc", size=.5):
        p = np.asarray(path, float)
        # square to the plane the path lies in, so that the tube never twists
        w = np.linalg.svd(p - p.mean(0))[2]
        u = w[2] if len(p) > 2 else np.cross(w[0], np.eye(3)[np.abs(w[0]).argmin()])
        v, f = sweep(p, ring(r, self.seg(*n)), up=u)
        V, F, N = self.fin(v, f, 60)
        self.mesh(tag, area, V, F, N, size, col, None if area else sw)

    def panel(self, tag, area, c, w, h, face="-y", col=None, tilt=0., n=1, lift=0., rounded=0., both=None):
        """picture on a flat face; c = its middle; face = the way it looks. The reader sees it the right way round"""
        d = {"-y": (0, -1, 0), "+y": (0, 1, 0), "+x": (1, 0, 0), "-x": (-1, 0, 0), "+z": (0, 0, 1)}[face]
        d = np.array(d, float)
        right = np.array([0, 1., 0]) if face == "+x" else np.array([0, -1., 0]) if face == "-x" else np.array([1., 0, 0]) if face in ("-y", "+z") else np.array([-1., 0, 0])
        upv = np.array([0, 1., 0]) if face == "+z" else np.array([0, 0, 1.])
        if tilt:  # leans back by so many degrees
            t = np.radians(tilt)
            d, upv = d * np.cos(t) + upv * np.sin(t), upv * np.cos(t) - d * np.sin(t)
        if rounded and self.lod == 0:
            q = rrect(w, h, rounded, 4)
        else:
            q = np.array([(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)])
        V = np.asarray(c, float) + q[:, :1] * right + q[:, 1:] * upv + d * lift
        F = np.array([[0, i, i + 1] for i in range(1, len(q) - 1)])
        if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]) @ d < 0:
            F = F[:, ::-1]
        self.add(tag, KERB, self.bend(V), F, np.tile(d, (len(V), 1)), kerb_sheet.uv(area, q[:, 0] / w + .5, q[:, 1] / h + .5), col)

    def nut(self, c, d, r=.010, sw="zinc", h=.008):
        """hexagon on a washer"""
        if self.lod:
            return
        d = np.asarray(d, float) / np.linalg.norm(d)
        a = np.array([0, 0, 1.]) if abs(d[2]) < .9 else np.array([1., 0, 0])
        e = np.cross(a, d); e /= np.linalg.norm(e)
        B = np.stack([d, e, np.cross(d, e)])
        for prof, n in (([(0, h), (r * .85, h), (r, h * .8), (r, 0)], 6), ([(0, .0022), (r * 1.7, .0022), (r * 1.8, -.001)], 12)):
            v, f = lathe(prof, n)
            V, F, N = self.fin(v @ B + np.asarray(c, float), f, 30)
            self.add("nut", KERB, self.bend(V), F, N, kerb_sheet.swatch(sw, len(V)))

    def plate4(self, r, s=.06, z=.008, sw="zinc"):
        """round foot plate with four bolts"""
        self.turned_("foot", None, [(r, z), (s * .97, z), (s, z - .002), (s, -.02)], sw=sw, n=(20, 10, 6))
        for i in range(4):
            a = np.pi / 4 + i * np.pi / 2
            self.nut((np.cos(a) * s * .76, np.sin(a) * s * .76, z), (0, 0, 1), .007, "rusty" if self.rng.random() < .5 else sw)

    def quadsheet(self, tag, sw, pts, col=None, area=None, uvs=None):
        """flat double-sided polygon"""
        v = np.asarray(pts, float)
        F = np.array([[0, i, i + 1] for i in range(1, len(v) - 1)])
        n = np.cross(v[1] - v[0], v[2] - v[0]); n /= np.linalg.norm(n)
        q = kerb_sheet.swatch(sw, len(v)) if sw else kerb_sheet.uv(area, *np.asarray(uvs, float).T)
        self.add(tag, KERB, self.bend(v), F, np.tile(n, (len(v), 1)), q, col)
        self.add(tag, KERB, self.bend(v), F[:, ::-1], np.tile(-n, (len(v), 1)), q, col)


# ================================================================ parking meter
def head(m, x, v, turn=0., face=0, body=(.16, .17, .18)):
    """single-space head on a post at x: a housing that narrows to the neck, a round top with the screen"""
    z0 = 1.135
    cap = np.array(CAPS[v]) * m.k.get("fade", 1)
    T = lambda P: rot(P - [x, 0, z0], "z", -turn)

    def fn(P):
        Q = T(P)
        d = smin(rbox(Q, (0, 0, .125), (.080, .058, .105), .018), cyl(Q, (0, 0, .236), "y", .089, .058, .022), .012)
        d = smin(d, cyl(Q, (0, 0, .0), "z", .043, .060, .010), .030)
        d = smin(d, rbox(Q, (0, .045, .126), (.0745, .0175, .0995), .005), .004)  # frame of the panel
        return smin(d, smax(d - .0022, .2325 - Q[..., 2], .0012), .0008)  # the cap laps over the body
    m.solid("head", "coat", fn, (x - .10, -.10, z0 - .07), (x + .10, .10, z0 + .335), .0058, .0005, .5, nw=.12, cut=(2, z0 + .2300, body, cap))
    if m.lod < 2:
        k = len(m.out)
        m.panel("panel", f"meter{face}", (x, .0628, z0 + .126), .137, .187, "+y", rounded=.006)
        m.panel("panel", "meterback", (x, -.0592, z0 + .212), .110, .110, "-y")
        m.panel("panel", "metertag", (x, -.0592, z0 + .105), .078, .044, "-y")
        if turn:
            for i in range(k, len(m.out)):
                q = m.out[i]
                m.out[i] = (*q[:2], rot(q[2] - [x, 0, 0], "z", turn) + [x, 0, 0], q[3], rot(q[4], "z", turn), *q[5:])
    if m.lod == 0:
        m.box("lock", "chrome", (x + .080, 0, z0 + .085), (.004, .010, .010), .001)


def meter(m, v):
    k = m.k
    two = k.get("two")
    m.shaft(0, 1.09 if not two else .97, lambda z: .030, (14, 8, 5), (.6, 2, 9), low=False)
    m.footing("joint", .030)
    if two:
        m.turned_("yoke", "coat", [(.0305, .070), (.036, .064), (.036, -.050), (.0305, -.056)], (0, 0, .97), col=(.35, .36, .37))
        for s in (-1, 1):
            m.tube("yoke", [(0, 0, 1.01), (s * .06, 0, 1.012), (s * .125, 0, 1.03), (s * .15, 0, 1.075), (s * .15, 0, 1.13)], .021, (12, 7, 4), "coat", (.35, .36, .37))
            head(m, s * .15, v, k.get("turn_", 0) * s, k.get("face", 0), k.get("body", (.16, .17, .18)))
    else:
        m.turned_("neck", "coat", [(.031, .055), (.0405, .050), (.0405, -.060), (.031, -.066)], (0, 0, 1.10), col=(.30, .31, .32))
        head(m, 0, v, k.get("turn_", 0), k.get("face", 0), k.get("body", (.16, .17, .18)))
    m.stickers(k.get("paper", 1), .0303, (.75, 1.0) if not two else (.55, .85))


# ================================================================ hydrants
def hydrant(m, v):
    """cast iron barrel with a flange below the domed bonnet, one large outlet towards the street and one small on each side"""
    k = m.k
    base = np.array(k.get("tint", (1, 1, 1)), float)
    top = np.array(k.get("top", base), float)
    prof = np.array([(.0, .124), (.055, .118), (.10, .108), (.16, .106), (.46, .102), (.52, .108), (.56, .108)])

    def barrel(P):
        r = np.hypot(P[..., 0], P[..., 1])
        z = P[..., 2]
        d = smax(r - np.interp(z, prof[:, 0], prof[:, 1]), z - .57, .004)
        d = smin(d, cyl(P, (0, 0, .060), "z", .166, .015, .006), .014)       # breaking flange
        d = smin(d, cyl(P, (0, 0, .125), "z", .118, .012, .006), .012)
        d = smin(d, cyl(P, (0, 0, .548), "z", .146, .013, .006), .014)       # bonnet flange
        d = smin(d, cyl(P, (0, -.095, .395), "y", .072, .085, .006), .030)     # large outlet
        d = smin(d, cyl(P, (0, -.170, .395), "y", .084, .016, .006), .008)
        for s in (-1, 1):
            d = smin(d, cyl(P, (s * .095, 0, .425), "x", .047, .070, .005), .026)
            d = smin(d, cyl(P, (s * .150, 0, .425), "x", .057, .012, .005), .006)
        return smax(d, .001 - z, .002)

    def bonnet(P):
        r, z = np.hypot(P[..., 0], P[..., 1]), P[..., 2]
        d = smax(np.hypot(r / .134, (z - .575) / .150) * .134 - .134, .560 - z, .006)
        a = np.arctan2(P[..., 1], P[..., 0])
        d = d - .004 * np.clip(np.cos(a * 8) * 4 - 2.6, 0, 1) * np.clip((.70 - z) / .06, 0, 1) * np.clip((z - .575) / .02, 0, 1)  # ribs
        d = smin(d, cyl(P, (0, 0, .735), "z", .036, .016, .005), .014)
        q = np.maximum.reduce([P[..., 0] * np.cos(t) + P[..., 1] * np.sin(t) for t in np.arange(5) * 2 * np.pi / 5])
        return smin(d, smax(q - .0185, np.abs(z - .772) - .026, .003), .003)
    m.solid("barrel", "iron", barrel, (-.19, -.22, 0), (.19, .19, .60), .0095, .0008, .62, base, nw=.10)
    m.solid("bonnet", "iron", bonnet, (-.16, -.16, .55), (.16, .16, .81), .0080, .0007, .62, top, nw=.10)
    capc = np.array(k.get("caps", base), float)

    def capf(axis, c, r, L):
        i = "xyz".index(axis)
        s = np.sign(c[i])

        def fn(P):
            q = P - np.asarray(c, float)
            u = q[..., i] * s
            j, l = [w for w in range(3) if w != i]
            rr = np.hypot(q[..., j], q[..., l])
            a = np.arctan2(q[..., l], q[..., j])
            d = smax(rr - r - .003 * np.cos(a * 12) * (r > .06), np.abs(u) - L, .006)
            d = smin(d, smax(np.hypot(rr / (r * .8), u / (L + .012)) * .03 - .03, -u, .004), .01)
            p = np.maximum.reduce([q[..., j] * np.cos(t) + q[..., l] * np.sin(t) for t in np.arange(5) * 2 * np.pi / 5])
            return smin(d, smax(p - .0165, np.abs(u - L - .016) - .018, .003), .004)
        w = r + .02
        lo, hi = np.array(c, float) - w, np.array(c, float) + w
        lo[i], hi[i] = min(c[i] - .04, c[i] + s * .06), max(c[i] + .04, c[i] + s * .06)
        return fn, lo, hi
    for ax, c, r, L in (("y", (0, -.202, .395), .080, .019), ("x", (.176, 0, .425), .053, .016), ("x", (-.176, 0, .425), .053, .016)):
        fn, lo, hi = capf(ax, c, r, L)
        m.solid("cap", "iron", fn, lo, hi, .0062, .0007, .62, capc, nw=.10)
    if m.lod == 0:
        for i in range(8):
            a = (i + .5) * np.pi / 4
            for z, R, d in ((.562, .131, 1), (.076, .149, 1)):
                m.nut((np.cos(a) * R, np.sin(a) * R, z), (0, 0, d), .0095, "rusty", .010)
                m.nut((np.cos(a) * R, np.sin(a) * R, z - .030), (0, 0, -d), .0085, "rusty", .008)
        for s in (-1, 1):  # chains of the caps
            t = np.linspace(0, 1, 15)
            p = np.stack([s * (.172 + (.115 - .172) * t), -.055 * t, .372 - .060 * np.sin(np.pi * t) - .02 * t], 1)
            m.tube("chain", p, .0036, (5, 4, 3), None, (.7, .6, .5), "rusty")
    m.turned_("foot", "conc", [(.10, .030), (.20, .026), (.235, .006), (.24, -.02)], n=(24, 10, 6), col=(.8, .8, .8), size=.4)


AWSS = {0: (.045, .16, .47), 1: (.50, .035, .035), 2: (.03, .03, .032)}


def hydrant_awss(m, v):
    """high-pressure hydrant: a fat barrel, three large outlets with their valves on top, a coloured bonnet"""
    k = m.k
    base, top = np.array(k.get("tint", (1, 1, 1)), float), np.array(AWSS[v]) * k.get("fade", 1)
    dirs = [np.radians(a) for a in (-90, 30, 150)]

    def barrel(P):
        r, z = np.hypot(P[..., 0], P[..., 1]), P[..., 2]
        d = smax(r - np.interp(z, (0, .10, .16, .60, .70), (.155, .150, .138, .138, .150)), z - .70, .006)
        for zz, R, h_ in ((.045, .215, .018), (.690, .185, .017), (.17, .150, .012)):
            d = smin(d, cyl(P, (0, 0, zz), "z", R, h_, .006), .016)
        for a in dirs:
            Q = rot(P, "z", -np.degrees(a))
            d = smin(d, cyl(Q, (.16, 0, .46), "x", .074, .10, .006), .035)
            d = smin(d, cyl(Q, (.245, 0, .46), "x", .094, .016, .006), .010)
            d = smin(d, cyl(Q, (.185, 0, .56), "z", .030, .06, .006), .020)
        return smax(d, .001 - z, .002)

    def bonnet(P):
        r, z = np.hypot(P[..., 0], P[..., 1]), P[..., 2]
        d = smax(np.hypot(r / .172, (z - .715) / .175) * .172 - .172, .702 - z, .006)
        d = smin(d, cyl(P, (0, 0, .895), "z", .044, .014, .005), .016)
        q = np.maximum.reduce([P[..., 0] * np.cos(t) + P[..., 1] * np.sin(t) for t in np.arange(5) * 2 * np.pi / 5])
        return smin(d, smax(q - .023, np.abs(z - .925) - .028, .003), .003)
    m.solid("barrel", "iron", barrel, (-.32, -.32, 0), (.32, .26, .73), .0125, .0010, .62, base, nw=.10)
    m.solid("bonnet", "iron", bonnet, (-.19, -.19, .69), (.19, .19, .96), .0100, .0008, .62, top, nw=.10)
    for a in dirs:
        u = np.array([np.cos(a), np.sin(a), 0])

        def capf(P, a=a):
            Q = rot(P, "z", -np.degrees(a))
            t = np.arctan2(Q[..., 2] - .46, Q[..., 1])
            r = np.hypot(Q[..., 1], Q[..., 2] - .46)
            d = smax(r - .088 - .0035 * np.cos(t * 8), np.abs(Q[..., 0] - .283) - .020, .008)
            p = np.maximum.reduce([Q[..., 1] * np.cos(s) + (Q[..., 2] - .46) * np.sin(s) for s in np.arange(5) * 2 * np.pi / 5])
            return smin(d, smax(p - .020, np.abs(Q[..., 0] - .318) - .022, .003), .006)
        c = u * .30 + [0, 0, .46]
        m.solid("cap", "iron", capf, c - .115, c + .115, .0068, .0007, .62, base, nw=.12)
        m.turned_("valve", "iron", [(0, .052), (.012, .052), (.012, .020), (.026, .016), (.030, 0), (.030, -.02)], u * .185 + [0, 0, .625], (10, 6, 4), .62, top)
    if m.lod == 0:
        for i in range(10):
            a = (i + .5) * np.pi / 5
            m.nut((np.cos(a) * .166, np.sin(a) * .166, .708), (0, 0, 1), .012, "rusty", .012)
            m.nut((np.cos(a) * .192, np.sin(a) * .192, .064), (0, 0, 1), .012, "rusty", .012)
    if m.lod < 2:
        m.panel("plate", "hyd", (0, -.1545, .25), .09, .05, "-y", lift=.0)
    m.turned_("foot", "conc", [(.15, .028), (.27, .024), (.31, .006), (.315, -.02)], n=(24, 10, 6), col=(.8, .8, .8), size=.4)


# ================================================================ plastic posts on the road
def delineator(m, v):
    k = m.k
    m.turned_("base", "rubber", [(.036, .036), (.052, .034), (.085, .016), (.100, .010), (.102, -.01)], n=(22, 12, 6), size=.3)
    if m.lod == 0:
        for i in range(3):
            a = i * 2.094 + .5
            m.nut((np.cos(a) * .078, np.sin(a) * .078, .018), (0, 0, 1), .008, "rusty")
    if k.get("stump"):
        m.turned_("post", None, [(.0, .055), (.030, .055), (.036, .09), (.038, .085), (.040, .03)], n=(14, 9, 5), sw="white", col=(.75, .73, .7))
        return
    H, n = .90, m.seg(18, 10, 6)
    zs = m.seg(np.array([.02, .10, .14, .18, .22, .26, .30, .36, .48, .60, .72, .82, .865, .888, .90]), np.array([.02, .3, .6, .88, .90]), np.array([.02, .9]))
    rs = np.where(zs > .85, .040 * np.sqrt(np.clip(1 - ((zs - .85) / .0505) ** 2, 0, 1)), .040) if m.lod < 2 else np.array([.040, .036])
    a = np.linspace(0, 2 * np.pi, n + 1)
    bend_ = np.radians(k.get("bend", (0, 0)))
    zb = .10

    def place(V):  # leans from just above the base, and curves
        t = np.clip(V[:, 2] - zb, 0, None)
        th = bend_[0] * np.clip(t / .25, 0, 1)
        c = np.array([np.cos(bend_[1]), np.sin(bend_[1])])
        s = V[:, :2] @ c
        # turn about (0, zb) in the plane of the lean
        ds = s * np.cos(th) + t * np.sin(th) - s
        dz = t * np.cos(th) - s * np.sin(th) - t
        W = V.copy()
        W[:, :2] += ds[:, None] * c
        W[:, 2] += dz
        return W
    dent = k.get("dent", 0)
    V = np.concatenate([np.stack([r * np.cos(a) * (1 - dent * np.exp(-((z - .45) / .16) ** 2)), r * np.sin(a) * (1 + .5 * dent * np.exp(-((z - .45) / .16) ** 2)), np.full(n + 1, z)], 1) for z, r in zip(zs, rs)])
    I, J = np.meshgrid(np.arange(len(zs) - 1), np.arange(n), indexing="ij")
    A = (I * (n + 1) + J).ravel()
    F = np.concatenate([np.stack([A, A + 1, A + n + 2], 1), np.stack([A, A + n + 2, A + n + 1], 1)])
    q = kerb_sheet.uv(f"post{k.get('age', 0)}", np.tile(np.linspace(0, 1, n + 1), len(zs)), np.repeat(np.minimum(zs, .885) / .90, n + 1))
    W = place(V)
    P = W[F]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    F, fn = F[np.linalg.norm(fn, axis=1) > 1e-10], fn[np.linalg.norm(fn, axis=1) > 1e-10]
    N = np.zeros(W.shape)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    for r_ in range(len(zs)):  # both sides of the seam
        s_ = N[r_ * (n + 1)] + N[r_ * (n + 1) + n]
        N[r_ * (n + 1)] = N[r_ * (n + 1) + n] = s_
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    m.add("post", KERB, W, F, N, q, k.get("tint", (1, 1, 1)))


# ================================================================ racks for bicycles
def arcs(pts, r, n):
    """a path with rounded corners"""
    p = [np.asarray(q, float) for q in pts]
    out = [p[0]]
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        s, e = b + u * r, b + w * r
        for t in np.linspace(0, 1, n):
            out.append((1 - t) ** 2 * s + 2 * t * (1 - t) * (b * .72 + (s + e) / 2 * .28) + t ** 2 * e)
    return np.array(out + [p[-1]])


def rack_u(m):
    k = m.k
    w, h, n = .33, .86, m.seg(9, 4, 2)
    path = arcs([(-w, 0, -.02), (-w, 0, h - .025), (w, 0, h - .025), (w, 0, -.02)], .19, n)
    if k.get("paint"):
        m.tube("rack", path, .0245, (14, 8, 5), "coat", k["paint"])
    else:
        m.pipe("rack", path, .0245, n=(14, 8, 5), close=False)
    k0 = len(m.out)
    m.plate4(.0245, .062)
    a = m.out[k0:]
    del m.out[k0:]
    for s in (-1, 1):
        m.out += [(t, mt, v + [s * w, 0, 0], *r) for t, mt, v, *r in a]


def ulock(m, c, turn=0., cable=False):
    """what is left of a stolen bicycle"""
    if m.lod == 2:
        return
    p = arcs([(-.05, 0, -.10), (-.05, 0, .10), (.05, 0, .10), (.05, 0, -.10)], .045, m.seg(7, 3, 2))
    T = lambda v: rot(rot(np.asarray(v, float), "x", 68), "z", turn) + np.asarray(c, float)
    m.tube("lock", T(p), .0075, (8, 5, 4), None, None, "black")
    m.tube("lock", T([(-.072, 0, -.10), (.072, 0, -.10)]), .016, (10, 6, 4), None, (1, 1, 1), "black")


def bike_rack(m, v):
    rack_u(m)
    if v == 1:
        a = np.linspace(0, 2 * np.pi, m.seg(33, 15, 9))
        m.pipe("rack", np.stack([.19 * np.cos(a), 0 * a, .43 + .19 * np.sin(a)], 1), .016, n=(10, 6, 4), close=False)
        for s in (-1, 1):
            m.pipe("rack", [(s * .19, 0, .43), (s * .33, 0, .43)], .014, n=(10, 6, 4), close=False)
    if m.k.get("lock"):
        ulock(m, (.33 * m.k["lock"], .0, .32), 25)
    m.stickers(m.k.get("paper", 0), .0247, (.3, .6), .33)
    if v == 2:
        from bicycle import bicycle
        bicycle(m, m.k.get("bike", {}), at=(.03, -.10, 0), lean=5.5)


# ================================================================ pay station
def paystation(m, v):
    """Multi-space pay station of the city (LUKE, Strada): a cabinet 0.36 x 0.28 x 1.55 m whose face looks at the sidewalk (+y here). In front a screen under a peak against the sun, keys,
    a card reader, a coin slot and a receipt chute, all standing out of the panel with the panel's own picture on their faces; behind a service door with its gap, lock, hinges and vents;
    on top, close above the head, a short wide solar panel, dark cells in an aluminium frame, on two posts and turned to the face"""
    k = m.k
    col = np.array(k.get("paint", (.095, .13, .17)))
    w, d, h = .18, .14, 1.55
    W, H, cz, y0 = .315, .788 * 1.36, .82, d - .0035  # the pay panel: its size, middle and plane (kerb_sheet.pay)

    def fn(P):
        Q = P - [0, 0, h / 2]
        b = rbox(Q, (0, 0, 0), (w, d, h / 2), .022)
        b = smax(b, (P[..., 2] - h) + .22 * (P[..., 1] + d) - .0, .02)  # the top falls towards the face
        b = smax(b, -rbox(P, (0, d + .001, cz), (w - .016, .005, .545), .003), .003)
        return smin(b, smax(np.abs(np.abs(P[..., 2] - .24) - .001) - .002, b + .003, .001), .001)
    m.solid("body", "coat", fn, (-w - .02, -d - .02, 0), (w + .02, d + .02, h + .03), .013, .0008, .5, col, nw=.10)

    def at(u, f):  # a place on the panel's picture -> x, z
        return -(u - .5) * W, cz + (.5 - f) * H

    def face(u0, u1, f0, f1, y):
        """that piece of the panel's picture, brought forward to y"""
        us, fs = np.array([u0, u1, u1, u0]), np.array([f0, f0, f1, f1])
        x, z = at(us, fs)
        V = np.stack([x, np.full(4, y), z], 1)
        F = np.array([[0, 1, 2], [0, 2, 3]])
        if np.cross(V[1] - V[0], V[2] - V[0])[1] < 0:
            F = F[:, ::-1]
        m.add("panel", KERB, m.bend(V), F, np.tile([0., 1, 0], (4, 1)), kerb_sheet.uv("pay", us, 1 - fs))

    def block(u0, u1, f0, f1, out, sw="black", c=None, bev=.003, shrink=0.):
        """a part that stands `out` metres out of the panel, its front the picture's"""
        (xa, za), (xb, zb) = at(u0, f0), at(u1, f1)
        cx, cz_, hx, hz = (xa + xb) / 2, (za + zb) / 2, abs(xa - xb) / 2 - shrink, abs(za - zb) / 2 - shrink
        m.box("panel", sw, (cx, y0 + out / 2, cz_), (hx, out / 2, hz), bev, col=c)
        if m.lod == 0:
            face(u0, u1, f0, f1, y0 + out + .0004)
        return cx, cz_, hx, hz

    if m.lod < 2:
        m.panel("panel", "pay", (0, y0, cz), W, H, "+y")
        for f_, x in (("+x", w), ("-x", -w)):
            m.panel("panel", "payside", (x * 1.001, 0, .98), .20, .40, f_, lift=.0006)
        # the screen sits deep in a black frame, under a peak of the body's colour
        (X, zt), (_, zb) = at(.10, .165), at(.90, .335)      # the frame, outside
        (Xi, it), (_, ib) = at(.16, .18), at(.84, .32)       # and inside
        X, Xi = abs(X), abs(Xi)
        for c_, s_ in (((0, (zt + it) / 2), (X, (zt - it) / 2)), ((0, (ib + zb) / 2), (X, (ib - zb) / 2)), ((-(X + Xi) / 2, (it + ib) / 2), ((X - Xi) / 2, (it - ib) / 2)), (((X + Xi) / 2, (it + ib) / 2), ((X - Xi) / 2, (it - ib) / 2))):
            m.box("panel", "black", (c_[0], y0 + .006, c_[1]), (s_[0], .006, s_[1]), .002)
        m.box("panel", "white", (0, y0 + .034, zt + .010), (X + .012, .034, .005), .003, col=col)       # the peak
        for s in (-1, 1):
            m.box("panel", "white", (s * (X + .009), y0 + .022, zt - .018), (.003, .022, .026), .002, col=col)
        # the receipt comes out of a chute with a lip under it
        block(.16, .84, .69, .80, .030, "black", bev=.006)
        rx, rz = at(.5, .80)
        m.box("panel", "black", (0, y0 + .036, rz + .006), (.085, .010, .006), .004)
    if m.lod == 0:
        for i in range(12):  # keys
            u, f = .18 + .15 * (i % 3), .385 + .043 * (i // 3)
            block(u - .058 * .86, u + .058 * .86, f - .0232 * .72 * .86, f + .0232 * .72 * .86, .006, "grey", (.9, .9, .9), .0025)
        for i in range(3):  # green, red and yellow
            u, f = .76, .392 + .055 * i
            block(u - .06, u + .06, f - .022, f + .022, .008, "grey", (.6, .6, .6), .006)
        cx, cz_, hx, hz = block(.12, .52, .575, .650, .020, "grey", (.55, .56, .57), .006)        # the card reader
        m.box("panel", "dark", (cx, y0 + .0215, cz_ - .004), (hx * .78, .0012, .0022), .0005)
        m.box("panel", "chrome", (cx, y0 + .0208, cz_ - .004), (hx * .84, .0008, .0045), .0005)
        m.box("panel", "lens", (cx - hx * .86, y0 + .0212, cz_ + hz * .55), (.004, .001, .004), .001, col=(.2, 1.5, .4))   # its light
        cx, cz_, hx, hz = block(.60, .88, .575, .650, .014, "grey", (.5, .5, .5), .005)          # the coins
        sx_, sz_ = at(.7425, .6125)
        m.box("panel", "chrome", (sx_, y0 + .0155, sz_), (.0075, .0015, .024), .0015)
        m.box("panel", "dark", (sx_, y0 + .0172, sz_), (.0022, .0008, .018), .0004)
        # behind: the service door with its gap, the lock, two hinges, vents and the number
        m.box("door", "dark", (0, -d - .001, .76), (.150, .0012, .548), .0006)
        m.box("door", "white", (0, -d - .0032, .76), (.146, .0022, .544), .0015, col=col * .96)
        m.box("lock", "chrome", (.112, -d - .0072, .80), (.013, .002, .013), .002)
        m.box("lock", "dark", (.112, -d - .0094, .80), (.0018, .0006, .0055), .0003)
        for z in (.34, 1.18):
            m.tube("hinge", [(-.149, -d - .006, z - .035), (-.149, -d - .006, z + .035)], .0065, (10, 6, 4), None, None, "zinc")
        for i in range(6):
            m.box("door", "dark", (0, -d - .0056, .34 + .024 * i), (.085, .0004, .0035), .0003)
        m.box("door", "steel", (0, -d - .0055, 1.245), (.045, .0005, .014), .0008)
    if m.lod < 2:
        m.panel("panel", "pbadge", (0, -d - (.0062 if m.lod == 0 else 0), 1.02), .20, .20, "-y", lift=.0006)
    # a cap over the top, falling with it
    t0 = np.arctan(.22)
    k0 = len(m.out)
    m.box("cap", "white", (0, 0, 0), (w + .010, d + .022, .010), .004, col=col * .9)
    R0 = lambda q: np.stack([q[:, 0], q[:, 1] * np.cos(t0) + q[:, 2] * np.sin(t0), -q[:, 1] * np.sin(t0) + q[:, 2] * np.cos(t0)], 1)
    for i in range(k0, len(m.out)):
        q = m.out[i]
        m.out[i] = (*q[:2], R0(q[2]) + [0, .006, h - .22 * d + .008], q[3], R0(q[4]), *q[5:])
    # the solar panel on two posts
    t = np.radians(25)
    c = np.array([0, -.02, h + .22])
    for x in (-.12, .12):
        m.box("solar", "zinc", (x, -.02, (h - .01 + c[2] - .02) / 2), (.014, .014, (c[2] - .02 - h + .01) / 2), .003)
    k0 = len(m.out)
    m.box("solar", "steel", (0, 0, 0), (.17, .12, .016), .004, col=(.85, .86, .88))  # no wider than the cabinet
    m.box("solar", "zinc", (0, .02, -.022), (.135, .015, .008), .002)
    m.panel("solar", "solar", (0, 0, .0165), .32, .22, "+z")
    R = lambda q: np.stack([q[:, 0], q[:, 1] * np.cos(t) + q[:, 2] * np.sin(t), -q[:, 1] * np.sin(t) + q[:, 2] * np.cos(t)], 1)
    for i in range(k0, len(m.out)):
        q = m.out[i]
        m.out[i] = (*q[:2], R(q[2]) + c, q[3], R(q[4]), *q[5:])
    m.box("foot", "zinc", (0, 0, .006), (w + .03, d + .03, .008), .002)
    for x in (-1, 1):
        for y in (-1, 1):
            m.nut((x * (w + .014), y * (d + .014), .014), (0, 0, 1), .008, "rusty")


# ================================================================ bus stop
def bus_stop_pole(m, v):
    k = m.k
    m.shaft(0, 2.96, lambda z: .030, (14, 8, 5), (1., 3, 9), low=False)
    m.footing("joint", .030)
    m.turned_("lamp", None, [(0, .150), (.036, .146), (.050, .130), (.052, .118)], (0, 0, 2.94), sw="grey", n=(18, 9, 6))
    m.turned_("lamp", None, [(.050, .118), (.050, .040)], (0, 0, 2.94), sw="lens" if not k.get("amber") else "amber", n=(18, 9, 6))
    m.turned_("lamp", None, [(.052, .040), (.052, .020), (.034, 0), (.0305, -.03)], (0, 0, 2.94), sw="grey", n=(18, 9, 6))
    w, h, z, x0 = .36, .514, 2.52, .042
    s = k.get("side", 1)
    q = rrect(w, h, .030, 5 if m.lod == 0 else 1)
    warp = lambda x: k.get("curl", 0) * np.clip((x * s - .06) / .16, 0, 1) ** 2
    X = q[:, 0] + s * (x0 + w / 2)
    for sg, f in ((-1, "-y"), (1, "+y")):
        V = np.stack([X, warp(q[:, 0]) * 1. + sg * .0012, z + q[:, 1]], 1)
        F = np.array([[0, i, i + 1] for i in range(1, len(q) - 1)])
        n = np.array([0, sg, 0.])
        if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) @ n).sum() < 0:
            F = F[:, ::-1]
        m.add("flag", KERB, m.bend(V), F, np.tile(n, (len(V), 1)), kerb_sheet.uv(f"flag{k.get('flag', 0)}", (q[:, 0] if sg < 0 else -q[:, 0]) / w + .5, q[:, 1] / h + .5), k.get("fade"))
    for zz in (z - .17, z + .17):
        m.box("arm", "zinc", (s * (.030 + .055), 0, zz), (.055, .0045, .016), .001)
        m.strap(zz, .0302, .022)
    if m.lod < 2 and k.get("times", 1):
        m.box("case", "grey", (0, -.046, 1.52), (.105, .012, .135), .003)
        m.panel("case", "times", (0, -.0585, 1.52), .190, .247, "-y")
        for zz in (1.44, 1.60):
            m.strap(zz, .0302, .020)
    m.stickers(k.get("paper", 2), .0305, (1.0, 1.35))


# ================================================================ letter box, alarm, bollard
def mailbox(m, v):
    col = np.array(m.k.get("paint", (.030, .085, .30)))
    w, d, h = .255, .275, 1.25

    def fn(P):
        x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
        side = np.maximum(np.hypot(y, np.maximum(z - (h - d), 0)) - d, .155 - z)
        b = smax(side, x - w, .010)
        q = rot(P, "x", -38, (0, -d * .62, h - .20))
        return smin(b, rbox(q, (0, -d * .62 - .045, h - .20), (.205, .016, .060), .010), .010)
    m.solid("body", "coat", fn, (-w - .02, -d - .07, .14), (w + .02, d + .02, h + .02), .0125, .0009, .5, col, nw=.10)
    a = np.linspace(np.pi, 0, m.seg(19, 9, 5))
    edge = np.concatenate([[(-d, .16), (-d, .55)], np.stack([d * np.cos(a), h - d + d * np.sin(a)], 1), [(d, .55), (d, .16)]])
    for s in (-1, 1):  # rolled edges of the end walls
        m.tube("edge", np.stack([np.full(len(edge), s * w), edge[:, 0], edge[:, 1]], 1), .0085, (8, 5, 3), "coat", col)
    for x in (-1, 1):
        for y in (-1, 1):
            m.box("leg", "blue", (x * (w - .022), y * (d - .035), .08), (.020, .004, .085), .001, col=(.8, .8, .9))
            m.box("leg", "blue", (x * (w - .004), y * (d - .055), .08), (.0035, .022, .085), .001, col=(.8, .8, .9))
            m.box("leg", "blue", (x * (w - .020), y * (d - .050), .004), (.036, .036, .004), .001, col=(.7, .7, .8))
            m.nut((x * (w - .010), y * (d - .070), .008), (0, 0, 1), .007, "rusty")
    if m.lod < 2:
        m.panel("label", "mail", (0, -d, .66), .36, .24, "-y", lift=.0008)
        for f, x in (("+x", w), ("-x", -w)):
            m.panel("label", "mail", (x, 0, .82), .36, .24, f, lift=.0008)
        m.tube("handle", arcs([(-.09, -.335, h - .195), (-.09, -.365, h - .215), (.09, -.365, h - .215), (.09, -.335, h - .195)], .012, 3), .006, (8, 5, 4), None, None, "steel")
    m.stickers(0, .1)


def fire_alarm_box(m, v):
    red = np.array(m.k.get("paint", (.42, .022, .028)))
    m.turned_("post", "coat", [(0, 1.30), (.045, 1.30), (.052, 1.285), (.052, 1.24), (.040, 1.22), (.036, .60), (.040, .56), (.060, .53), (.062, .49), (.050, .46), (.058, .16), (.085, .10), (.125, .06), (.130, .012), (.150, .008), (.150, -.02)], n=(24, 12, 7), col=red * .85)

    def fn(P):
        Q = P - [0, 0, 1.45]
        b = rbox(Q, (0, 0, 0), (.125, .070, .165), .014)
        gable = smax(np.abs(P[..., 0]) * .62 + (P[..., 2] - 1.70), 1.585 - P[..., 2], .006)
        b = smin(b, smax(gable, np.abs(P[..., 1]) - .085, .006), .010)
        b = smin(b, rbox(Q, (0, -.072, -.02), (.100, .008, .110), .004), .003)
        return smin(b, cyl(P, (0, 0, 1.715), "z", .016, .035, .01), .010)
    m.solid("box", "coat", fn, (-.17, -.10, 1.25), (.17, .10, 1.77), .0085, .0007, .5, red, nw=.10)
    if m.lod < 2:
        m.panel("label", "alarm", (0, -.0805, 1.475), .160, .120, "-y", lift=.0006)
        m.tube("hook", arcs([(-.022, -.080, 1.385), (-.022, -.108, 1.385), (.022, -.108, 1.385), (.022, -.080, 1.385)], .010, 3), .0045, (8, 5, 4), None, None, "brass")


def bollard(m, v):
    k = m.k
    c = np.array(k.get("paint", (.035, .037, .040)))
    if k.get("pipe"):  # steel pipe filled with concrete
        m.turned_("post", "coat", [(0, .960), (.040, .953), (.066, .935), (.072, .92), (.072, -.02)], n=(24, 12, 7), col=c)
        m.turned_("band", None, [(.0726, .86), (.0732, .858), (.0732, .782), (.0726, .78)], sw="mirror", n=(24, 12, 7), col=(.9, .9, .85))
    else:
        m.turned_("post", "coat", [(0, .955), (.030, .950), (.055, .925), (.064, .89), (.060, .865), (.050, .855), (.050, .835), (.066, .825), (.066, .800), (.056, .79), (.060, .30), (.066, .28), (.068, .14), (.085, .10), (.098, .06), (.100, 0), (.100, -.02)], n=(24, 12, 7), col=c)
    m.turned_("foot", "conc", [(.07, .010), (.12, .008), (.135, -.01)], n=(20, 9, 0), size=.4) if m.lod < 2 else None


# ================================================================ bench, bins, paper boxes
def bench(m, v):
    k = m.k
    L = .90
    wood = k.get("wood")
    iron = np.array(k.get("iron", (.030, .060, .040)))
    # seen from the side: y towards the back
    seat = [(-.245 + .098 * i, .445 - .012 * np.sin(i * .8) - .006 * i, -3 + 1.5 * i) for i in range(5)]
    back = [(.176 + .036 * i, .56 + .098 * i, 72) for i in range(4)]
    for y, z, a in seat + back:
        w = .043
        q = rrect(2 * w, .030 if wood else .016, .006, 3 if m.lod == 0 else 1)
        r = np.radians(a)
        s = np.stack([q[:, 0] * np.cos(r) - q[:, 1] * np.sin(r), q[:, 0] * np.sin(r) + q[:, 1] * np.cos(r)], 1)
        n = len(s)
        V = np.concatenate([np.stack([np.full(n, x), y + s[:, 0], z + s[:, 1]], 1) for x in (-L, L)])
        i = np.arange(n)
        F = np.concatenate([np.stack([i, (i + 1) % n, (i + 1) % n + n], 1), np.stack([i, (i + 1) % n + n, i + n], 1), [[0, j, j + 1] for j in range(1, n - 1)], [[n, n + j + 1, n + j] for j in range(1, n - 1)]])
        V, F, N = m.fin(V, F, 40)
        m.mesh("slat", "wood" if wood else "coat", V, F, N, .55 if wood else .5, np.array(wood) * m.rng.uniform(.85, 1.1) if wood else iron)
        if m.lod == 0:
            for x in (-.78, .78):
                m.nut(rnd3(x, y - np.sin(r) * .0165 * (1 if a > 50 else 0), z + (.0155 if wood else .0085) * np.cos(r)), (0, -np.sin(r), np.cos(r)), .006, "rusty" if k.get("old") else "zinc", .004)
    for x in ((-.78, .78) if not k.get("mid") else (-.78, 0, .78)):
        leg = arcs([(x, -.255, 0), (x, -.255, .425), (x, .16, .405), (x, .335, .93)], .05, m.seg(6, 3, 2))
        m.tube("frame", leg, .019, (10, 6, 4), "coat", iron)
        m.tube("frame", [(x, .295, 0), (x, .19, .43)], .019, (10, 6, 4), "coat", iron)
        if k.get("arms", 1):
            m.tube("frame", arcs([(x, -.235, .44), (x, -.235, .655), (x, .25, .665)], .07, m.seg(6, 3, 2)), .015, (10, 6, 4), "coat", iron)
        for y in (-.255, .295):
            m.box("foot", "black", (x, y, .005), (.035, .035, .006), .001, col=(1.2, 1.4, 1.2))
    if m.lod == 0 and k.get("tag"):
        m.card("tag", "stickers", 0, .25, 0, .25, .5, 0, .01, .01) if False else None


def bin_(m, v):
    k = m.k
    if v == 1:
        return belly(m)
    green = np.array(k.get("paint", (.028, .062, .042)))
    # concrete ring at the foot, slats of steel round a black liner, domed lid with its opening
    m.turned_("foot", "conc", [(.27, .115), (.296, .110), (.300, .095), (.300, .012), (.290, 0)], n=(30, 14, 8), size=.4)
    m.turned_("liner", None, [(.262, .82), (.262, .08)], sw="dark", n=(24, 12, 8))
    n = 26
    if m.lod < 2:
        for i in range(n):
            a = 2 * np.pi * i / n
            c = np.array([np.cos(a), np.sin(a)])
            V, r = [], (.287, .293, .293, .287)
            t = np.array([-c[1], c[0]])
            for z, dr in ((.10, 0), (.46, .012), (.82, 0)):
                for s, q in ((-.025, 0), (.025, 0), (.025, .006), (-.025, .006)):
                    V.append(np.r_[c * (.284 + dr + q) + t * s, z])
            V = np.array(V)
            F = []
            for j in range(2):
                for e in range(4):
                    a0, b0 = j * 4 + e, j * 4 + (e + 1) % 4
                    F += [[a0, b0, b0 + 4], [a0, b0 + 4, a0 + 4]]
            V, F, N = m.fin(V, np.array(F), 25)
            m.mesh("slat", "coat", V, F, N, .5, green * m.rng.uniform(.9, 1.08))
    else:
        m.turned_("slat", "coat", [(.29, .82), (.30, .46), (.29, .10)], n=(24, 12, 8), col=green)
    for z in (.14, .46, .80):
        m.turned_("hoop", "coat", [(.300 + .010 * (z == .46), z + .018), (.306 + .010 * (z == .46), z + .015), (.306 + .010 * (z == .46), z - .015), (.300 + .010 * (z == .46), z - .018)], n=(30, 14, 8), col=green * .9)

    def lid(P):
        r, z = np.hypot(P[..., 0], P[..., 1]), P[..., 2]
        d = np.abs(np.hypot(r / .305, (z - .82) / .235) * .235 - .235) - .0095
        d = smax(d, .82 - z, .004)
        d = smin(d, smax(np.abs(r - .303) - .010, np.abs(z - .825) - .016, .006), .006)
        a = np.abs(P[..., 0])
        hole = np.hypot(P[..., 0] / .150, (z - .925) / .075) * .075 - .075  # through both sides
        d = smin(d, smax(np.abs(hole) - .008, d - .004, .004), .004)
        return smax(d, -hole - .002, .003)
    m.solid("lid", "coat", lid, (-.33, -.33, .80), (.33, .33, 1.08), .0092, .0008, .5, green, nw=.10)
    m.turned_("bag", None, [(.20, .845), (.268, .850), (.275, .83), (.272, .80)], sw="black", n=(24, 12, 0), col=(1.6, 1.6, 1.7)) if m.lod < 2 else None


def belly(m):
    c = np.array(m.k.get("paint", (.035, .10, .060)))
    w, d, h = .315, .325, 1.22

    def fn(P):
        b = rbox(P, (0, 0, h / 2 + .02), (w, d, h / 2 - .02), .040)
        b = smax(b, P[..., 2] - 1.10 - .16 * (P[..., 1] + d) / (2 * d), .05)
        hop = rot(P, "x", 12, (0, d, .98))
        b = smin(b, rbox(hop, (0, d + .012, .985), (.225, .030, .105), .018), .010)
        return smax(b, -smax(np.abs(np.abs(P[..., 2] - .80) - .0) - .0022, -(b + .005), .001), .001)
    m.solid("body", "coat", fn, (-w - .02, -d - .02, .0), (w + .02, d + .07, h + .08), .0165, .0010, .5, c, nw=.08)
    if m.lod < 2:
        m.panel("label", "belly", (0, d, .42), .42, .49, "+y", lift=.001)
        m.panel("label", "belly", (0, -d, .66), .42, .49, "-y", lift=.001)
        m.panel("solar", "solar", (0, 0, 1.183), .50, .50, "+z", tilt=0)
        i = len(m.out) - 1
        q = m.out[i]
        t = np.arctan(.16 / (2 * d))
        V = q[2].copy(); V[:, 2] = 1.10 + .16 * (V[:, 1] + d) / (2 * d) + .0025
        m.out[i] = (*q[:2], V, q[3], np.tile([0, -np.sin(t), np.cos(t)], (len(V), 1)), *q[5:])
        m.tube("handle", arcs([(-.12, d + .035, 1.045), (-.12, d + .085, 1.05), (.12, d + .085, 1.05), (.12, d + .035, 1.045)], .02, 3), .009, (8, 5, 4), None, None, "steel")
        for x in (-1, 1):
            for y in (-1, 1):
                m.box("foot", "black", (x * (w - .06), y * (d - .06), .012), (.035, .035, .014), .002)


MAKE = {"meter": meter, "hydrant": hydrant, "hydrant_awss": hydrant_awss, "delineator": delineator, "bike_rack": bike_rack, "paystation": paystation, "bus_stop_pole": bus_stop_pole, "mailbox": mailbox,
        "fire_alarm_box": fire_alarm_box, "bollard": bollard, "bench": bench, "bin": bin_, "news_rack": news.news_rack}
GREY = (.36, .39, .41)
M_ = [dict(skin="galv0"), dict(skin="galv1", face=1, body=GREY, turn_=6, paper=2), dict(skin="galv0", two=1, face=1, body=GREY), dict(skin="galv1", knock=(4.2, -1.5), turn_=-14, fade=.8, paper=3), dict(skin="galv1", two=1, turn_=4, paper=2), dict(skin="galv0", face=1, body=(.10, .105, .11), knock=(-.8, 1.4))]
LOOKS = {
    ("meter", 0): M_, ("meter", 1): M_[:4], ("meter", 2): M_[:3], ("meter", 3): M_[:3], ("meter", 4): M_[:2], ("meter", 5): M_[2:5], ("meter", 6): M_[:2],
    ("hydrant", 0): [dict(), dict(tint=(.97, .93, .82), knock=(1.5, .5)), dict(top=(.10, .24, .55)), dict(tint=(.92, .93, .95), caps=(.70, .72, .75)), dict(tint=(1, .97, .9), top=(.16, .34, .20), knock=(-.6, 2.2)), dict(tint=(.86, .84, .78))],
    ("hydrant_awss", 0): [dict(), dict(tint=(.95, .92, .84), fade=1.3)], ("hydrant_awss", 1): [dict(), dict(tint=(.95, .92, .84), fade=1.2)], ("hydrant_awss", 2): [dict()],
    ("delineator", 0): [dict(), dict(age=1, bend=(5, 40)), dict(age=2, bend=(16, 200), dent=.2), dict(age=1, bend=(3, 300)), dict(age=2, bend=(42, 100), dent=.35), dict(stump=1), dict(age=2, bend=(7, 10))],
    ("bike_rack", 0): [dict(skin="galv0"), dict(skin="galv1", lock=1, paper=1), dict(paint=(.03, .032, .035), paper=2), dict(skin="galv1", knock=(3, 0), paper=1), dict(skin="galv0", lock=-1)],
    ("bike_rack", 1): [dict(skin="galv0"), dict(skin="galv1", paper=1)],
    ("bike_rack", 2): [dict(skin="galv0", bike=dict(kind="road")), dict(skin="galv1", bike=dict(kind="city", seed=2)), dict(skin="galv0", bike=dict(kind="mtb", seed=3)), dict(paint=(.03, .032, .035), bike=dict(kind="road", seed=5, stripped=1))],
    ("paystation", 0): [dict(), dict(paint=(.20, .23, .25)), dict(paint=(.05, .11, .20), knock=(.8, .6))],
    ("bus_stop_pole", 0): [dict(skin="galv0"), dict(skin="galv1", flag=1, curl=.05, paper=4), dict(skin="brown", flag=0, side=-1, times=0), dict(skin="galv1", flag=1, amber=1, knock=(1.6, 0))],
    ("mailbox", 0): [dict(), dict(paint=(.045, .11, .32), knock=(1.0, 0)), dict(paint=(.024, .07, .24))],
    ("fire_alarm_box", 0): [dict(), dict(paint=(.52, .05, .04), knock=(1.2, .6))],
    ("bollard", 0): [dict(), dict(pipe=1, paint=(.75, .52, .04)), dict(pipe=1, paint=(.05, .052, .055), knock=(2.5, 1))],
    ("bench", 0): [dict(), dict(wood=(.66, .62, .56), iron=(.03, .032, .034)), dict(mid=1, old=1, iron=(.05, .075, .055)), dict(wood=(.50, .49, .47), iron=(.05, .05, .05), old=1, mid=1)],
    ("bin", 0): [dict(), dict(paint=(.045, .047, .05)), dict(paint=(.045, .085, .06), knock=(1.2, 0))], ("bin", 1): [dict(), dict(paint=(.055, .06, .065))],
}

import kerb2, kerb3, subway
for q, l in (({}, news.LOOKS), (kerb2.MAKE2, kerb2.LOOKS2), (kerb3.MAKE3, kerb3.LOOKS3), (subway.MAKE4, subway.LOOKS4), (kerb2.MAKE5, kerb2.LOOKS5)):
    MAKE.update(q)
    LOOKS.update(l)


def build(kind, v, i, lod):
    look = {"seed": 500 + 41 * list(MAKE).index(kind) + 13 * v + i, "h": 3., "lean": .5, **LOOKS[kind, v][i]}
    m = Kerb(look, lod)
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
