"""The car one drives: what its body (sport_body.py) carries. python build.py sport <out.npz> --look '{...}' --drive"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from parts import iso, lathe, quad, rbox, rot, soft, sweep, weld
from panels import Piece
from surf import smax, smin
from sport_body import AF, AR, LAMP, LAMP_R, LOOK, box, oval
import build
import hero
from build import CLEAR, PARTS, PAINT

# the bar across the back, u along it in the view from 145 degrees: 1.66 at the side of the car, 2.55 in the middle
BRAKE = unary_union([Polygon([(u, .799), (u + .058, .799), (u + .066, .819), (u + .008, .819)]) for u in (1.700, 1.772, 1.844, 1.916)])
BLINK = unary_union([Polygon([(u, .799), (u + .058, .799), (u + .066, .819), (u + .008, .819)]) for u in (1.988, 2.060)])
BACKUP = Polygon([(2.132, .799), (2.206, .799), (2.214, .819), (2.140, .819)])
LINE = Polygon(box(1.655, .8275, 2.9, .8355, .003))


class Sport(hero.Wheels, hero.Lamps, hero.Outside, hero.Cabin, build.Car):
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
        return iso(f, (-.06, .08, -.15), (.06, .21, .15), .0036, .0007, 0, nw=.03)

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
        self.eyes()
        # the bar across the back
        raw, reg = self.raw["lamp_r", "cover_red"], self.regs["lamp_r"]
        P, d = Polygon(reg["poly"]), np.array([-.28, -.96, 0])
        self.box_in(raw, d, .046, "tailbox", "dark", "redlens", collar=.014)
        lay = lambda *a, **k: self.layer(raw, reg["view"], *a, **k)
        lay(P.buffer(-.0015).difference(P.buffer(-.0045)), .003, d, "tailrim", "gloss", err=.003, r=0)
        lay(LINE, .008, d, "tail", "redlens", mat=self.lamp["tail"], err=.0012, r=.0012, depth=.008, col=(1.6, 1.2, 1.2))
        lay(BRAKE, .024, d, "tailcore", area="ridge", size=.06, err=.0012, r=0, mat=self.lamp["brake"], col=(.60, .5, .5))
        lay(BLINK, .024, d, "tailcore", area="ridge", size=.06, err=.0012, r=0, mat=self.lamp["blink"], col=(.60, .5, .5))
        lay(BACKUP, .020, d, "reverse", "bulb", err=.0012, r=0, mat=self.lamp["reverse"], col=(.34, .345, .35))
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
        self.layer(b, "side", Polygon(box(.56, .425, .615, .440, .004)), -.0032, np.array([-1., 0, 0]), "marker", "amber", r=.0012, depth=.005, err=.0005, fine=2)
        self.layer(self.raw["bumper_r", "paint"], "side", Polygon(box(4.03, .425, 4.09, .440, .004)), -.0032, np.array([-1., 0, 0]), "marker", "red", r=.0012, depth=.005, err=.0005, fine=2)
        lip = self.raw["tailgate", "paint"]
        self.layer(lip, "top", Polygon(box(-.22, 4.268, .22, 4.282, .004)), -.0022, np.array([0, 0, -1.]), "strip", "redlens", mat=self.lamp["brake"], r=.001, depth=.003, err=.0008, col=(.8, .7, .7))
        self.outside()
