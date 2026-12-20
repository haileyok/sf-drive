"""The car one drives: what its body (sport_body.py) carries. python build.py sport <out.npz> --look '{...}' --drive"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from parts import iso, lathe, quad, rbox, rot, soft, sweep, weld
from panels import Piece
from surf import smax, smin
from sport_body import AF, AR, LAMP, LAMP_R, LOOK, box, oval
import build
from build import CLEAR, PARTS, PAINT

HIDE, BLACK = (.235, .098, .040), (.030, .030, .032)  # seats and lower doors; everything else
seg = lambda a0, a1, r, n=24: [(LAMP[0] + r * np.cos(t), LAMP[2] + .003 + r * np.sin(t)) for t in np.radians(np.linspace(a0, a1, n))]
el = lambda a, c, m=10: np.stack([a * np.cos(t := np.linspace(0, 2 * np.pi, m + 1)[:-1]), c * np.sin(t)], 1)
# the bar across the back, u along it in the view from 145 degrees: 1.66 at the side of the car, 2.55 in the middle
BRAKE = unary_union([Polygon([(u, .799), (u + .058, .799), (u + .066, .819), (u + .008, .819)]) for u in (1.700, 1.772, 1.844, 1.916)])
BLINK = unary_union([Polygon([(u, .799), (u + .058, .799), (u + .066, .819), (u + .008, .819)]) for u in (1.988, 2.060)])
BACKUP = Polygon([(2.132, .799), (2.206, .799), (2.214, .819), (2.140, .819)])
LINE = Polygon(box(1.655, .8275, 2.9, .8355, .003))


class Sport(build.Car):
    def caliper(self):
        """fixed, six pistons, held at the back of the disc"""
        def f(P):
            Q = rot(P, "x", -14)
            x, r, a = Q[..., 0], np.hypot(Q[..., 1], Q[..., 2]), np.arctan2(Q[..., 2], Q[..., 1])
            t = np.abs(a) * .165
            d = smax(smax(np.abs(x + .002) - .046, np.abs(r - .162) - .031, .010), t - .118 + .10 * np.clip(r - .162, 0, 1), .012)
            d = smax(d, -smax(np.abs(x) - .017, r - .176, .003), .003)  # room for the disc
            for k in (-1, 0, 1):  # bulges over the pistons
                d = smin(d, smax(np.hypot(r * np.cos(a - k * .43) - .156, r * np.sin(a - k * .43)) - (.021 if k else .023), np.abs(x - .040) - .013, .006), .006)
            return smax(d, -smax(np.abs(t) - .030, smax(.172 - r, np.abs(x) - .026, .004), .004), .004)
        return iso(f, (-.06, .08, -.15), (.06, .21, .15), .0046, .0009, nw=.04)

    # ---- lamps ------------------------------------------------------------------------------------------------------
    def finish(self, tag, fin, v, f, n):
        k = len(self.out)
        super().finish(tag, fin, v, f, n)
        if fin == "cover_red":  # a smoky pane, lighter than the red ones of other cars: one looks into the bar
            self.out[k:] = [(t, "lamp_tint" if m == build.RED else m, *r) for t, m, *r in self.out[k:]]

    def lens_white(self):
        return Polygon([(2.126, .795), (2.212, .795), (2.222, .823), (2.136, .823)])

    def far_lens(self, P, red):
        """the bar as seen from further away: the line of light, brake and blinker under it"""
        r = red.difference(unary_union([LINE, BRAKE, BLINK]))
        t, b, i = ("tail", "brake", "blink") if self.drive else (build.TAIL, build.TAIL, PARTS)
        return [(r, "redlens", PARTS, None), (LINE, "redlens", t, None), (BRAKE.convex_hull, "redlens", b, None), (BLINK.convex_hull, "redlens", i, None)]

    def lamps(self):
        L = self.s["lamps"]
        raw, reg = self.raw["lamp_f", "cover"], self.regs["lamp_f"]
        P, d, lay = Polygon(reg["poly"]), -LOOK, lambda *a, **k: self.layer(raw, "front", *a, **k)
        cx, cz = LAMP[0], LAMP[2] + .003
        self.box_in(raw, d, L["front_depth"], "headbox", "black", "black")
        lay(P.buffer(-.003).difference(P.buffer(-.012)), .008, d, "bezel", "silverpaint", err=.0008)
        ring = lambda a0, a1: LineString(seg(a0, a1, .0815, 40)).buffer(.0052, cap_style="flat")
        lay(ring(-52, 232), .015, d, "drl", "bulb", mat=self.lamp["head"], err=.0008, fine=2, col=(.42, .43, .45))
        lay(ring(236, 304), .015, d, "blinkring", "bulb", mat=self.lamp["blink"], err=.0008, fine=2, col=(.62, .33, .10))
        lay(Point(cx, cz).buffer(.075, 24).difference(Point(cx, cz).buffer(.052, 24)), .026, d, "dish", "gunmetal", err=.0008, col=(.55, .55, .57))
        for a in np.radians(np.arange(0, 360, 20) + 10):  # cooling ribs in the dish
            q = np.array([np.cos(a), np.sin(a)])
            lay(LineString([np.array([cx, cz]) + q * .055, np.array([cx, cz]) + q * .072]).buffer(.0016, cap_style="flat"), .022, d, "dish", "black", err=.002, r=0)
        c = self.at(raw, "front", cx, cz) + d * .040
        v, f = lathe([(.052, .012), (.047, .009), (.043, -.002), (.040, -.004)], 32)
        self.turned(v, f, c, LOOK, "projector", "chrome", None, None, PARTS, both=True)
        a = np.linspace(0, np.pi / 2, 7)
        v, f = lathe(np.stack([.0405 * np.cos(a), .021 * np.sin(a) - .004], 1), 28)
        self.turned(v, f, c, LOOK, "projector", "bulb", None, None, self.lamp["head"], col=(.10, .11, .125))
        # the bar across the back
        raw, reg = self.raw["lamp_r", "cover_red"], self.regs["lamp_r"]
        P, d = Polygon(reg["poly"]), np.array([-.28, -.96, 0])
        self.box_in(raw, d, .046, "tailbox", "dark", "redlens", collar=.014)
        lay = lambda *a, **k: self.layer(raw, reg["view"], *a, **k)
        lay(P.buffer(-.0015).difference(P.buffer(-.0045)), .003, d, "tailrim", "gloss", err=.003, r=0)
        lay(LINE, .008, d, "tail", "redlens", mat=self.lamp["tail"], err=.0012, r=.0012, depth=.008, col=(1.6, 1.2, 1.2))
        lay(BRAKE, .024, d, "tailcore", area="ridge", size=.06, err=.0012, r=0, mat=self.lamp["brake"], col=(.60, .5, .5))
        lay(BLINK, .024, d, "tailcore", area="ridge", size=.06, err=.0012, r=0, mat=self.lamp["blink"], col=(.60, .5, .5))
        lay(BACKUP, .020, d, "reverse", "bulb", err=.0012, r=0, mat=self.lamp["reverse"], col=(.55, .56, .57))
        lay(Polygon(box(2.232, .799, 2.9, .819, .002)), .016, d, "tailcore", area="ridge", size=.12, err=.002, r=0, col=(.42, .4, .4))

    def grilles(self):
        super().grilles()
        raw = self.holes["vent"]  # air for the engine, between the rear window and the tail
        d = np.array([0, .25, -.97])
        self.box_in(raw, d, .055, "vent", "black", "dark")
        P = Polygon(self.regs["vent"]["poly"])
        bars = unary_union([Polygon(box(x - .0055, 3.7, x + .0055, 4.3, .001)) for x in np.arange(-.022, .42, .044)])
        self.layer(raw, "top", bars.intersection(P.buffer(-.001)), .006, d, "vent", "black", r=.0022, depth=.024, err=.001)
        self.layer(raw, "top", P.buffer(-.001).difference(P.buffer(-.007)), .003, d, "vent", "gloss", r=.0015, depth=.010, err=.001)

    # ---- cabin ------------------------------------------------------------------------------------------------------
    def cabin(self):
        s, c = self.s, self.s["cabin"]
        ao = lambda P: np.repeat(np.clip(.40 + (P[:, 2:3] - .30) * 1.0, .32, 1), 3, 1)
        hide, dark = np.array(HIDE) / .69, np.array(BLACK) / .69

        def seat(P, w, bh, wing):
            """one piece from the cushion to the head, wings at the sides, a hole for the belts left out"""
            U = rot(P, "x", 9, (0, 0, .10))
            cu = rbox(U, (0, -.03, .095), (w, .265, .070), .05) + .014 * np.exp(-(P[..., 0] / (w * .5)) ** 2)
            for q in (1, -1):
                cu = smin(cu, rbox(U, (q * (w - .035), -.03, .140), (.045, .235, .072), .040), .035)
            Q = rot(P, "x", 21, (0, .22, .10))
            z = np.clip((Q[..., 2] - .10) / bh, 0, 1.3)
            ww = w - .015 - .115 * np.clip((z - .62) / .45, 0, 1) ** 1.5
            bk = smax(np.abs(Q[..., 0]) - ww, np.abs(Q[..., 1] - .245) - .048, .05)
            bk = smax(bk, np.abs(Q[..., 2] - .10 - bh / 2) - bh / 2 - .02, .09)
            bk = smax(bk, -(np.abs(Q[..., 1] - .195) - .010 + .05 * np.abs(np.abs(Q[..., 0]) - .12) * 0) * 0 - 9, .01)
            for q in (1, -1):
                bk = smin(bk, rbox(Q, (q * (w - .045), .195, .10 + bh * .36), (.036, wing, bh * .30), .034), .035)
            groove = np.minimum(np.abs(np.abs(Q[..., 0]) - .125), 9)
            bk = bk + .006 * np.exp(-(groove / .007) ** 2) * np.clip(1 - z, 0, 1) ** .3
            for h in (.30, .42, .54, .66):  # quilting across the middle
                bk = bk + .004 * np.exp(-((z - h) * bh / .008) ** 2) * (np.abs(Q[..., 0]) < .12)
            return smin(cu, bk, .035)
        x, y, z = c["front"]
        v, f, n = iso(lambda P: seat(P, .245, .76, .085), (-.29, -.34, -.03), (.29, .66, .95), .0135, .0032, nw=.05)
        self.seats = []
        for sx in (x, -x):
            self.seats.append((sx, y + (.0 if sx > 0 else .05), z))
            mid = (np.abs(v[:, 0]) < .125)[:, None]
            self.sw("seat", "white", v + self.seats[-1], f, n, col=np.where(mid, hide * .82, hide) * np.clip(.45 + v[:, 2:3] * .9, .3, 1))
            for q in (1, -1):  # belts in their guides
                p = np.array([[q * .085, .30, .66], [q * .080, .245, .52], [q * .075, .175, .28]]) + self.seats[-1]
            b = np.array([[(.735 if sx > 0 else -.735), 2.74, .91], [sx * 1.02 + (.17 if sx > 0 else -.17), y + .44, .78], [sx + (.10 if sx > 0 else -.10), y + .30, .55], [sx - (.16 if sx > 0 else -.16), y + .10, .34]])
            v_, f_ = sweep(b, [(-.022, -.0012), (.022, -.0012), (.022, .0012), (-.022, .0012)], up=(0, -1, .5))
            self.sw("belt", "black", v_, f_)
        for (y, z, w, bh, _) in c["rows"]:
            for q in (1, -1):
                v, f, n = iso(lambda P: smin(rbox(P, (0, -.02, .10), (.20, .20, .06), .05), rbox(rot(P, "x", 24, (0, .17, .10)), (0, .19, .10 + bh / 2), (.20, .04, bh / 2), .04), .05), (-.24, -.25, 0), (.24, .50, .58), .022, .006, nw=.05)
                self.sw("bench", "white", v + [q * .27, y, z], f, n, col=hide * .75)
        dx, dy, dz = c["dash"]

        def dash(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            up = rbox(rot(P, "x", 7, (0, dy, dz)), (0, dy - .185, dz - .055), (dx - .040, .225, .060), .035)
            lo = rbox(rot(P, "x", -22, (0, dy, dz - .1)), (0, dy - .05, dz - .185), (dx, .055, .105), .035)
            hood = rbox(P, (c["wheel"][0], dy - .035, dz + .028), (.185, .095, .040), .034)
            con = rbox(rot(P, "x", -16, (0, dy + .06, dz - .16)), (0, dy + .10, dz - .22), (.115, .10, .16), .03)
            tun = rbox(P, (0, dy + .50, .36), (.105, .52, .105), .035)
            arm = rbox(P, (0, dy + .73, .475), (.085, .17, .035), .025)
            strip = smax(np.abs(Z - (dz - .108)) - .004, np.abs(X) - dx, .002)
            f = smin(smin(smin(smin(up, lo, .012), hood, .03), con, .035), tun, .03)
            dials = np.maximum(((X - c["wheel"][0]) / .155) ** 2 + ((Z - dz - .026) / .036) ** 2 - 1, 0) * .03 + np.maximum(dy + .025 - Y, 0)
            return np.minimum(smax(smax(f, -strip, .003), -(dials - .001), .004), arm)
        v, f, n = iso(dash, (-dx - .02, dy - .48, .24), (dx + .02, dy + 1.05, dz + .1), .0125, .0026, nw=.05)
        up = v[:, 2] > dz - .112
        self.sw("dash", "white", v, f, n, col=np.where((v[:, 2] < .42)[:, None], dark * .7, np.where(up[:, None], dark, dark * 1.15)))
        flatq = lambda pts, sw, col=None, tag="dash", uv=None: self.card(tag, pts, sw, col, uv)
        flatq([(-.115, dy + .062, dz - .098), (.115, dy + .062, dz - .098), (.115, dy + .030, dz - .012), (-.115, dy + .030, dz - .012)], None)
        for i, (u, r) in enumerate(((-.098, .024), (-.050, .027), (0, .033), (.050, .027), (.098, .024))):  # five round dials
            t = np.linspace(0, 2 * np.pi, 21)[:-1]
            q = np.stack([c["wheel"][0] + u + r * np.cos(t), np.full(20, dy + .020), dz + .026 + r * np.sin(t)], 1)
            self.disk("dash", q, (0, 1, 0), "white", (.075, .075, .07))
            self.disk("dash", (q - q.mean(0)) * .90 + q.mean(0) + [0, .0012, 0], (0, 1, 0), "white", (.012, .012, .013))
            a = np.radians((225, 200, 140, 210, 180)[i])
            e, g = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
            o = q.mean(0) + [0, .0024, 0]
            self.disk("dash", np.array([o - g * .0012, o + e * r * .8, o + g * .0012]), (0, 1, 0), "white", (.8, .25, .10))
        for q in (-1, 1):  # vents beside the screen and at the ends
            for vx in (.165, .60):
                p = np.array([(q * vx - .042, dy + .058, dz - .088), (q * vx + .042, dy + .058, dz - .088), (q * vx + .042, dy + .042, dz - .046), (q * vx - .042, dy + .042, dz - .046)])
                self.card("dash", p, "dark", None)
        # selector, its plate, and the lids of the cup holders
        v, f, n = iso(lambda P: smin(rbox(P, (0, 0, .05), (.017, .022, .030), .014), rbox(P, (0, 0, .01), (.009, .009, .03), .006), .01), (-.03, -.03, -.03), (.03, .03, .09), .006, .001)
        self.sw("dash", "white", v + [0, dy + .33, .468], f, n, col=dark * 1.6)
        self.card("dash", [(-.045, dy + .20, .4662), (-.045, dy + .46, .4662), (.045, dy + .46, .4662), (.045, dy + .20, .4662)], "steel", (.5, .5, .5))
        # steering wheel with three thin spokes
        a = np.linspace(0, 2 * np.pi, 41)
        ring = np.stack([.178 * np.cos(a), 0 * a, .178 * np.sin(a)], 1)
        v1, f1 = sweep(ring, el(.0150, .0165, 8), up=(0, 1, 0), caps=False)

        def hub(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            d = smax(np.hypot(X, Z) - .056, np.abs(Y) - .024, .02)
            for q, a in ((1, np.radians(-4)), (1, np.radians(184)), (1, np.radians(-90))):
                R = X * np.cos(a) + Z * np.sin(a)
                S = -X * np.sin(a) + Z * np.cos(a)
                d = smin(d, smax(smax(np.abs(S) - .013 - .02 * np.clip((.09 - R) / .06, 0, 1), np.abs(Y + .004) - .006, .005), np.abs(R - .10) - .076, .004), .014)
            return smin(d, np.maximum(np.hypot(X, Z + .01) - .034, np.maximum(Y, -Y - .28)), .01)
        v2, f2, n2 = iso(hub, (-.2, -.3, -.2), (.2, .05, .1), .0080, .0016)
        W, till = np.array(c["wheel"], float), c["tilt"]
        V, F, N = weld(*soft(v1, f1, 60))
        if ((V - ring[[int(round((np.arctan2(p[2], p[0]) % (2 * np.pi)) / (2 * np.pi) * 40)) for p in V]]) * N).sum() < 0:
            F, N = F[:, ::-1], -N
        self.sw("wheel", "white", rot(V, "x", till) + W, F, rot(N, "x", till), col=dark)
        self.sw("wheel", "white", rot(v2, "x", till) + W, f2, rot(n2, "x", till), col=np.where((np.hypot(v2[:, 0], v2[:, 2]) > .062)[:, None] & (v2[:, 1:2] > -.02), (.22, .22, .23), dark))
        # door cards: a padded upper half, hide below, a pull and a pocket
        b = self.b

        def door(P):
            X, Y, Z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
            wall = np.minimum(b.side(Y, np.minimum(Z, .85)), b.gp(Y) + .035) - .100
            d = smax(np.abs(X - wall) - .016, smax(np.abs(Y - 2.16) - .58, np.abs(Z - .565) - .285, .06), .015)
            pad = rbox(np.stack([X - wall + .035, Y, Z - .06 * (Y - 2.1)], -1), (0, 2.22, .605), (.050, .30, .028), .022)
            pocket = rbox(np.stack([X - wall + .03, Y, Z], -1), (0, 2.10, .37), (.040, .36, .065), .025)
            return smin(smin(d, pad, .02), pocket, .02)
        v, f, n = iso(door, (.45, 1.52, .25), (.86, 2.78, .90), .016, .0045, nw=.05)
        col = np.where((v[:, 2] > .64)[:, None], dark, np.where((v[:, 2] > .455)[:, None], hide, dark)) * ao(v)
        self.sw("doorcard", "white", v, f, n, col=col, mirror=True)
        y0, y1, z0, w0, w1 = c["shelf"]
        v, f = quad(np.array([[(-w0, y0, z0), (w0, y0, z0)], [(-w1, y1, z0 + .02), (w1, y1, z0 + .02)]]))
        f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[2] > 0 else f[:, ::-1]
        self.tiled("shelf", "carpet", .4, v, f, np.tile([0, 0, 1.], (4, 1)))
        self.tiled("shelf", "carpet", .4, v - [0, 0, .015], f[:, ::-1], np.tile([0, 0, -1.], (4, 1)))
        v, f, n = iso(lambda P: rbox(P, (0, 0, 0), (.105, .012, .030), .011), (-.12, -.02, -.04), (.12, .02, .04), .007, .0008)
        self.sw("inmirror", "black", rot(v, "z", -14) + c["mirror"], f, rot(n, "z", -14))

    def disk(self, tag, q, n, sw, col=None):
        """convex flat outline facing n"""
        k = len(q)
        F = np.stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)], 1)
        if np.cross(q[1] - q[0], q[2] - q[0]) @ np.asarray(n, float) < 0:
            F = F[:, ::-1]
        self.sw(tag, sw, q, F, np.tile(np.asarray(n, float), (k, 1)), col=col)

    def card(self, tag, p, sw, col=None, uv=None):
        """four corners, seen from behind and above; without a swatch it is the screen of the dashboard"""
        p = np.asarray(p, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n)
        n = n if n[1] + n[2] > 0 else -n
        if sw:
            return self.disk(tag, p + n * .001, n, sw, col)
        F = np.array([[0, 1, 2], [0, 2, 3]])
        F = F if np.cross(p[1] - p[0], p[2] - p[0]) @ n > 0 else F[:, ::-1]
        self.add(tag, PARTS, p, F, np.tile(n, (4, 1)), self.tex.uv("dash", np.array([1, 0, 0, 1]), np.array([0, 0, 1, 1])))

    # ---- outside ------------------------------------------------------------------------------------------------------
    def extras(self):
        super().extras()
        s = self.s
        # a strip of light over each air intake (blinks), markers at the sides, the third brake light in the lip of the tail
        d = np.array([-.25, .97, 0])
        b = self.raw["bumper_f", "paint"]
        self.layer(b, 25, Polygon(box(.60, .392, .885, .404, .004)), -.0050, d, "strip", "bulb", mat=self.lamp["blink"], r=.001, depth=.004, err=.0008, col=(.62, .52, .40))
        self.layer(b, 25, Polygon(box(.592, .386, .893, .410, .007)), -.0026, d, "strip", "gloss", r=0, err=.0008)
        self.layer(b, "side", Polygon(box(.56, .425, .615, .440, .004)), -.0015, np.array([-1., 0, 0]), "marker", "amber", r=.001, depth=.003, err=.001)
        self.layer(self.raw["bumper_r", "paint"], "side", Polygon(box(4.03, .425, 4.09, .440, .004)), -.0015, np.array([-1., 0, 0]), "marker", "red", r=.001, depth=.003, err=.001)
        lip = self.raw["tailgate", "paint"]
        self.layer(lip, "top", Polygon(box(-.22, 4.268, .22, 4.282, .004)), -.0022, np.array([0, 0, -1.]), "strip", "redlens", mat=self.lamp["brake"], r=.001, depth=.003, err=.0008, col=(.8, .7, .7))
        # two round pipes on each side of the middle, dark inside
        for x in (.200, .305):
            r, y, z = .041, 4.412, .266
            v, f = lathe([(r - .006, -.10), (r - .005, .0), (r - .001, .004), (r + .001, .0), (r, -.10)], 28)
            V = np.stack([v[:, 1] * 0 + v[:, 2], v[:, 0], v[:, 1]], 1) + [x, y, z]
            V_, F_, N_ = weld(*soft(V, f, 50))
            c = np.array([x, 0, z])
            rr = np.linalg.norm((V_[F_].mean(1) - c) * [1, 0, 1], axis=1)
            fn = np.cross(V_[F_[:, 1]] - V_[F_[:, 0]], V_[F_[:, 2]] - V_[F_[:, 0]])
            out = (fn * (V_[F_].mean(1) - c) * [1, 0, 1]).sum(1)
            if out[rr.argmax()] < 0:
                F_, N_ = F_[:, ::-1], -N_
            self.sw("pipe", "steel", V_, F_, N_, mirror=True, col=(.9, .9, .92))
            t = np.linspace(0, 2 * np.pi, 21)[:-1]
            q = np.stack([x + (r - .005) * np.cos(t), np.full(20, y - .09), z + (r - .005) * np.sin(t)], 1)
            for g in (q, q * [-1, 1, 1]):
                self.disk("pipe", g, (0, 1, 0), "dark")
