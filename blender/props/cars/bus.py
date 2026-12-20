"""A 12 m city bus with a low floor: one box with round edges instead of hood and cabin, doors at the kerb, seats and grab rails inside.
The company is made up (Fogline). python build.py bus <out.npz> --look '{...}' [--drive]"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
from parts import iso, quad, rbox, rot, sweep
from surf import smin, split
import build, livery
from panels import compact
from bus_body import BUS, FLOOR, L, W, box


STOP = dict(front="38 OCEAN BEACH", side="38 OCEAN BEACH", rear="38")
RED, GOLD, INK, PALE = "#8f1d1f", "#d99a2b", "#1b1d20", "#e9e8e3"


TONES = ((0, RED), (.035, None), (.095, GOLD))  # up to so far above the curve


def curve(y):
    """upper edge of the red: low along the sides, sweeping up over the engine; it runs round nose and tail by itself"""
    return .66 + .30 * np.clip((1.5 - y) / 1.5, 0, 1) ** 2 + 1.05 * np.clip((y - 7.4) / 4.6, 0, 1.1) ** 2.1


def ad(kind):
    T, B = livery.line, livery.band
    if kind == 0:
        return 5.0, [B(-2.45, -.29, 2.45, .29, "#f1e3c0"), B(-2.45, -.29, -1.35, .29, "#b9532a"), (livery.wave(-2.30, -1.50, .02, .10, .05, .40, "#f1e3c0")), T("Shrikhand", "Still rising since 1987.", .20, .52, -.03, "#7a2f1c", width=3.4), T("Poppins-SemiBold", "GULL & CRUMB SOURDOUGH  ·  CLEMENT STREET", .062, .52, -.19, "#b9532a", width=3.4, track=.06)]
    return 2.55, [B(-1.22, -.29, 1.22, .29, "#173a3f"), T("ArchivoBlack", "TALK LESS.", .125, 0, .07, "#f0ead8", width=2.2), T("ArchivoBlack", "SIMMER MORE.", .125, 0, -.10, "#e9a23b", width=2.2), T("Poppins-SemiBold", "Old Kettle Soup Company", .050, 0, -.22, "#f0ead8", width=2.0)]


class Bus(build.Car):
    def seam(self, v, f, n):
        """the panels get a row of points along every edge of the coloured bands, the points there once for each colour"""
        for up, _ in TONES:
            v, f, _, (n,), _ = split(v, f, v[:, 2] - curve(v[:, 1]) - up, [n])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        k = self.tone(v, f)
        parts, at = [], 0
        for i in np.unique(k):
            V, F, N = compact(v, f[k == i], n)
            parts.append((V, F + at, N))
            at += len(V)
        return tuple(np.concatenate(q) for q in zip(*parts))

    def tone(self, v, f):
        c = v[f].mean(1)
        return np.searchsorted([u for u, _ in TONES], c[:, 2] - curve(c[:, 1]))

    def add(self, tag, mat, v, f, n, uv, c=None):
        if mat != build.PAINT or tag == "unit":
            return super().add(tag, mat, v, f, n, uv, c)
        k, c = self.tone(v, f), np.ones((len(v), 3)) if c is None else np.asarray(c, float)
        base = livery.lin(self.fixed_paint)
        for i in np.unique(k):
            col = TONES[i][1] if i < len(TONES) else None
            V, F, *Q = compact(v, f[k == i], n, uv, c)
            super().add(tag, mat, V, F, Q[0], Q[1], np.clip(Q[2] * (livery.lin(col) / base if col else 1), 0, 1))

    fixed_paint = "e6e7e4"

    def tubes(self, tag, sw, path, r, n=8, col=None):
        t = np.linspace(0, 2 * np.pi, n + 1)[:-1]
        p = np.asarray(path, float)
        d = p[-1] - p[0]
        v, f = sweep(p, np.stack([r * np.cos(t), r * np.sin(t)], 1), up=(0, 0, 1) if abs(d[2]) < .7 * np.linalg.norm(d) else (0, 1, 0))
        self.sw(tag, sw, v, f, deg=50, col=col)

    def cabin(self):
        ao = lambda P: np.repeat(np.clip(.45 + (P[:, 2:3] - .5) * .5, .4, 1), 3, 1)

        def shell(P):  # a moulded seat, back towards +Y
            pan = rbox(rot(P, "x", 6, (0, 0, .06)), (0, 0, .05), (.215, .215, .022), .02)
            bk = rbox(rot(P, "x", 12, (0, .2, .08)), (0, .225, .34), (.205, .020, .27), .02)
            return smin(pan, bk, .05)
        v, f, n = iso(shell, (-.24, -.24, .0), (.24, .36, .66), .016, .006, nw=.05)
        pad, pf, pn = iso(lambda P: np.minimum(rbox(rot(P, "x", 6, (0, 0, .06)), (0, -.01, .078), (.185, .180, .014), .012), rbox(rot(P, "x", 12, (0, .2, .08)), (0, .197, .34), (.175, .014, .21), .012)), (-.2, -.24, .0), (.2, .36, .62), .014, .005, nw=.05)

        def seat(x, y, z, turn=0):
            T = lambda a: rot(a, "z", turn)
            self.sw("seats", "grey", T(v) + [x, y, z], f, T(n), col=ao(v))
            self.tiled("seatpads", "cloth", .32, T(pad) + [x, y, z], pf, T(pn), col=(.45, .62, 1.0))

        def step(x0, x1, y0, y1, z):  # boxes over the wheels and the raised back
            c, h = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z + FLOOR) / 2 - .02]), np.array([(x1 - x0) / 2, (y1 - y0) / 2, (z - FLOOR) / 2 + .02])
            a, b_, d = self.slab(*h)
            self.tiled("steps", "carpet", .8, a + c, b_, d, col=(.8, .8, .82))
        for sg in (1, -1):
            step(*sorted((sg * .62, sg * 1.20)), 1.72, 2.90, FLOOR + .62)
        step(-1.2, 1.2, 8.35, 11.6, FLOOR + .30)
        for sg in (1, -1):
            step(*sorted((sg * .62, sg * 1.20)), 8.72, 9.90, FLOOR + .62)
        up = FLOOR + .30
        for y in np.arange(3.25, 8.3, .78):  # facing forward
            for x in (.98, .52):
                seat(x, y, FLOOR + .42)
            if not 5.2 < y < 7.2:
                seat(-.98, y, FLOOR + .42), seat(-.52, y, FLOOR + .42)
        for y in (8.62, 10.25, 10.98):
            for x in (.98, .52, -.52, -.98):
                seat(x, y, up + .42 if y > 10 else up + .40)
        seat(0, 10.98, up + .42)
        for sg in (1, -1):
            for y in (2.05, 2.55):
                seat(sg * .93, y, FLOOR + .74, 90 * sg)
        # rails
        yel = (.86, .58, .06)
        for sg in (1, -1):
            self.tubes("poles", "vinyl", [(sg * .40, y, 2.02) for y in (1.75, 5, 8.3, 11.1)], .016, col=yel)
            for y in (2.95, 4.42, 5.42, 7.0, 8.32, 9.95):
                lo = FLOOR if y < 8.33 else up
                self.tubes("poles", "vinyl", [(sg * .40, y, lo), (sg * .40, y, 1.6), (sg * .40, y, 2.94)], .016, col=yel)
        # strips of light along the ceiling
        for sg in (1, -1):
            v_, f_ = quad(np.array([[(sg * x, y, z) for y in (1.5, 6, 11.3)] for x, z in ((.62, 2.905), (.88, 2.865))]))
            if (np.cross(v_[f_[0, 1]] - v_[f_[0, 0]], v_[f_[0, 2]] - v_[f_[0, 0]]))[2] > 0:
                f_ = f_[:, ::-1]
            self.add("strips", "cab_light" if self.drive else build.PARTS, v_, f_, np.tile([0, 0, -1.], (len(v_), 1)), self.tex.swatch("bulb", len(v_)), (.9, .9, .92))
        # the driver's place
        x, y, z = self.s["cabin"]["front"]
        self.seats = [(x, y, z)]
        sv, sf, sn = iso(lambda P: smin(rbox(rot(P, "x", 6), (0, 0, .10), (.25, .25, .07), .05), rbox(rot(P, "x", 14, (0, .2, .1)), (0, .26, .46), (.24, .06, .36), .05), .03), (-.27, -.28, 0), (.27, .48, .88), .018, .005, nw=.05)
        self.tiled("seats", "cloth", .32, sv + [x, y, z - .10], sf, sn, col=(.5, .5, .52))
        dv, df, dn = iso(lambda P: smin(rbox(P, (x, .58, .98), (.50, .26, .13), .07), rbox(P, (0, .46, .96), (1.12, .16, .09), .06), .06), (-1.2, .2, .8), (1.25, .9, 1.16), .022, .004, nw=.05)
        self.tiled("dash", "grain", .16, dv, df, dn, col=(.8, .8, .8))
        step(.18, 1.2, .42, 1.95, FLOOR + .22)
        wx, wy, wz = self.s["cabin"]["wheel"]
        a = np.linspace(0, 2 * np.pi, 29)
        e = np.linspace(0, 2 * np.pi, 8)[:-1]
        rv, rf = sweep(np.stack([.225 * np.cos(a), 0 * a, .225 * np.sin(a)], 1), np.stack([.016 * np.cos(e), .016 * np.sin(e)], 1), up=(0, 1, 0), caps=False)
        self.sw("wheel", "black", rot(rv, "x", 58) + [wx, wy, wz], rf)
        hv, hf, hn = iso(lambda P: smin(smin(rbox(P, (0, 0, 0), (.07, .03, .07), .025), rbox(P, (0, 0, 0), (.22, .012, .020), .01), .02), rbox(P, (0, -.16, 0), (.04, .16, .04), .03), .03), (-.24, -.34, -.09), (.24, .05, .09), .012, .002)
        self.sw("wheel", "black", rot(hv, "x", 58) + [wx, wy, wz], hf, rot(hn, "x", 58))
        g = self.slab(.012, .5, .75)  # wall behind the driver
        self.sw("steps", "grey", rot(g[0], "z", 90) + [.72, 2.02, FLOOR + .95], g[1], rot(g[2], "z", 90))
        fb = self.slab(.13, .13, .42)
        self.sw("steps", "steel", fb[0] + [-.02, .92, FLOOR + .42], fb[1], fb[2])

    def leds(self, s, h, c, view, at):
        """a sign of small lamps: characters `h` high, lamps `c` apart, at = middle; one strip for every run of lamps"""
        rows = 13
        f = ImageFont.truetype(str(livery.FONTS[1] / "BarlowCondensed-Bold.ttf"), int(rows / .70))
        im = Image.new("L", (400, 40))
        ImageDraw.Draw(im).text((4, 4), s, 255, font=f)
        a = np.array(im) > 110
        r, q = np.where(a.any(1))[0], np.where(a.any(0))[0]
        a = a[r[0]:r[-1] + 1, q[0]:q[-1] + 1]
        m, k = a.shape
        g = h / m
        cells = [(j + .10, j + .90, i + .10, i + .90) for i in range(m) for j in np.where(a[i])[0]]
        runs = []  # further off: whole runs, then one glowing strip
        for i in range(m):
            e = np.flatnonzero(np.diff(np.r_[0, a[i].astype(int), 0]))
            runs += [(p, q, i, i + 1) for p, q in zip(e[::2], e[1::2])]
        for lv, L_, dim in ((0, cells, 1), (1, runs, .8), (2, [(0, k, 0, m)], .45)):
            V, F = [], []
            for j0, j1, i0, i1 in L_:
                x0, x1, z1, z0 = (j0 - k / 2) * g, (j1 - k / 2) * g, (m / 2 - i0) * g, (m / 2 - i1) * g
                F += [[len(V), len(V) + 1, len(V) + 2], [len(V), len(V) + 2, len(V) + 3]]
                V += [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
            self.led_strip(lv, np.array(V), np.array(F), view, at, dim)

    def led_strip(self, lv, V, F, view, at, dim):
        n1 = len(V)
        if view == "side":  # the kerb side, front at the right
            P, n = self.on(np.full(n1, -W), at[0] - V[:, 0], at[1] + V[:, 1], (0, 1, 1))
        else:
            P, n = self.on((1 if view == "nose" else -1) * V[:, 0], np.full(n1, -.05 if view == "nose" else L), at[1] + V[:, 1], (1, 0, 1))
        w = (np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) * n[F[:, 0]]).sum(1) < 0
        F[w] = F[w][:, ::-1]
        keep, self.out = self.out, self.out if lv == 0 else self.signs.setdefault(lv, [])
        self.sw("led", "amber", P + n * (.0016, .004, .02)[lv], F, n, mat="sign_led", col=(dim,) * 3)
        self.out = keep

    def far(self, level, mid=False):
        return super().far(level, mid) + self.signs[level]

    def bits(self):
        for y_, z_, tilt, sg in self.s["plates"]:
            P, n = self.on([0], [-.02 if sg < 0 else L], [z_], (1, 0, 1))
            self.plate(float(P[0, 1]) + sg * .012, z_, float(np.degrees(np.arctan2(n[0, 2], abs(n[0, 1])))), sg, self.look.get("plate", "0HYS094"))
        # mirrors on arms
        for sg in (1, -1):
            P, _ = self.on([1.08], [0], [2.50], (1, 0, 1))
            a = P[0] * [sg, 1, 1]
            c = np.array([sg * (1.43 if sg > 0 else 1.40), -.20, 2.12])
            self.tubes("arm", "black", [a + [0, .02, 0], a + [sg * .05, -.12, .03], a + [sg * .20, -.20, .02], c + [0, .01, .22], c + [0, .01, .05]], .016, 10)
            v, f, n = iso(lambda Q: rbox(Q, c, (.105, .055, .20), .045), c - .23, c + .23, .012, .0012, nw=.03)
            self.sw("mirror", "gloss", v, f, n)
            g = np.array([[c + [x, .0565, z] for z in (-.17, .06)] for x in (-.085, .085)])
            for z0, z1 in ((-.165, -.055), (-.035, .170)):  # a round one below, a flat one above
                v, f = quad(np.array([[c + [x, .0563, z] for z in (z0, z1)] for x in (-.085, .085)]))
                f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] > 0 else f[:, ::-1]
                self.sw("mirrorglass", "mirror", v, f, np.tile([0, 1., 0], (4, 1)))
        # wipers
        for x0, x1 in ((.10, .92), (-.98, -.16)):
            t = np.linspace(0, 1, 9)
            P, n = self.on(x0 + (x1 - x0) * t, np.zeros(9) - .05, 1.10 + .03 * np.sin(np.pi * t), (1, 0, 1))
            v, f = sweep(P + n * .012, [(-.004, -.010), (.004, -.010), (.010, .004), (-.010, .004)], up=(0, -1, 0))
            self.sw("wiper", "black", v, f)
            q, m = self.on([x0 + .04], [-.05], [1.02], (1, 0, 1))
            self.tubes("wiper", "black", [q[0] - m[0] * .01, q[0] + m[0] * .03, P[4] + n[4] * .03], .008, 6)
        # rack for bicycles, folded up
        y = lambda z: float(self.on([0], [-.05], [z], (1, 0, 1))[0][0, 1]) - .085
        for x0, d in ((-.62, 0), (-.30, .045), (.02, .09)):
            self.tubes("rack", "steel", [(x0, y(.55) - d, .50), (x0, y(.6) - d, .92), (x0 + .05, y(.6) - d, .985), (x0 + .55, y(.6) - d, .985), (x0 + .60, y(.6) - d, .92), (x0 + .60, y(.55) - d, .50)], .013, 8)
        for z in (.50, .74):
            self.tubes("rack", "steel", [(-.70, y(z), z), (0, y(z), z), (.70, y(z), z)], .016, 8)
        for x in (-.5, .5):
            self.tubes("rack", "black", [(x, y(.5) + .14, .47), (x, y(.5), .50)], .022, 8)
        # boxes on the roof: air conditioning and what drives the bus
        for (y0, y1, w, h) in ((2.6, 6.6, .92, .26), (8.7, 11.2, .98, .22)):
            c = np.array([0, (y0 + y1) / 2, 3.03 + h / 2])

            def hood(Q, c=c, y0=y0, y1=y1, w=w, h=h):
                X, Y, Z = np.abs(Q[..., 0]), Q[..., 1], Q[..., 2] - 3.0
                k = np.clip(np.minimum(Y - y0, y1 - Y) / .35, 0, 1)
                top = h * np.sqrt(np.clip(1 - (1 - k) ** 2, 0, 1)) + .02
                return build.smax(build.smax(X - w - .12 * (h - Z), Z - top, .07), np.maximum(y0 - Y, Y - y1), .05)
            v, f, n = iso(hood, (-w - .1, y0 - .05, 2.96), (w + .1, y1 + .05, 3.0 + h + .06), .030, .003, nw=.04)
            self.add("unit", build.PAINT, v, f, n, np.stack([v[:, 1] / 4 % 1, np.full(len(v), .97)], 1), (.86, .86, .87))
        for y in (3.4, 4.6, 5.8):  # grilles in the sides of the box
            for sg in (1, -1):
                a, b_, n = self.slab(.012, .30, .055)
                self.sw("unit_grille", "dark", a + [sg * 1.022, y, 3.13], b_, n)

    def extras(self):
        self.signs = {}
        for right in (False, True):
            name = [livery.line("Righteous", "Fogline", .24, 0, 0, PALE, slant=.12)]
            livery.lay(self, name, "side", (10.78, .72), right)
            livery.lay(self, [livery.line("Oswald", self.look.get("number", "7305"), .075 if right else .11, 0, 0, INK if right else PALE, track=.06)], "side", (2.30 if right else 1.12, 1.085 if right else .43), right)
            livery.lay(self, [livery.line("Poppins-SemiBold", "EXIT · PULL TO OPEN" if right else "EMERGENCY EXIT", .022, 0, 0, "#c33a2c")], "side", (7.9, 1.21), right)
            y, A = ad(1 if right else 0)
            livery.lay(self, A, "side", (y if not right else 4.12, .895), right, cell=.3)
        num = self.look.get("number", "7305")
        livery.lay(self, [livery.line("Oswald", num, .075, .93, .60, PALE)], "nose", (0, 0))
        livery.lay(self, [livery.line("Righteous", "Fogline", .16, 0, 2.02, INK, slant=.12), livery.line("Oswald", num, .09, .92, 2.72, INK, track=.05)], "tail", (0, 0))
        d = {**STOP, **self.look.get("signs", {})}
        self.leds(d["front"], .20, .015, "nose", (0, 2.70))
        self.leds(d["rear"], .17, .015, "tail", (0, 2.56))
        self.leds(d["side"], .105, .010, "side", (2.43, 2.315))
