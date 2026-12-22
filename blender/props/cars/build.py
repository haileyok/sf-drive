"""Puts one car together: skin, lamps, wheels, cabin, small parts. Runs in the pipeline's Python and writes <out>.npz for car_blend.py.
python build.py <body> <out.npz> [--seed n] [--rim name] [--color hex]"""
import argparse, json, sys, zlib
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
from shapely.geometry import LineString, Polygon, Point
import bodies, outline, panels, parts, skin, surf, tex
from outline import flat, sd
from panels import Piece, compact, rolled, simplify
from parts import iso, lathe, move, quad, rbox, rot, soft, sweep, weld
from surf import smax, smin, step, split
from model import Model

PAINT, PARTS, GLASS, DARK, CLEAR, RED, HEAD, TAIL = "paint", "parts", "car_glass", "car_glass_dark", "lamp_clear", "lamp_red", "head_light", "tail_light"
RUBBER = .40, .37, .335  # times "grey": what the wall of the near tyre comes to, dust and all
DUST, METAL, SPRING, TANK, EXHAUST = (.62, .60, .56), (.50, .48, .45), (.42, .40, .38), (.48, .47, .45), (.62, .58, .54)  # under the car, times "grey" or "iron"


class Car(Model):
    tex = tex

    def __init__(self, name, look, drive=False):
        self.name, self.look, self.s, self.drive = name, look, bodies.BODIES[name], drive
        self.vinyl = []  # lettering, laid on the paint of every level at the end (livery.stick)
        # a car that drives has a slot of its own for every lamp that can be lit; both sides' blinkers are told apart at the end (lit())
        self.lamp = dict(head="head", tail="tail", brake="brake", blink="blink", reverse="reverse") if drive else dict(head=HEAD, tail=TAIL, brake=TAIL, blink=PARTS, reverse=PARTS)
        if look.get("dent"):  # pressed into the skin itself, on one side
            sd_, y, z, r, a = look["dent"]
            t = np.linspace(0, 2 * np.pi, 25)[:-1]
            w = 1 + .22 * np.sin(2 * t + 1) + .13 * np.sin(3 * t)
            self.s = dict(self.s, emboss=[*self.s["emboss"], dict(view="side", side=sd_, poly=np.stack([y + r * 1.5 * w * np.cos(t), z + r * .8 * w * np.sin(t)], 1), amp=-a, soft=r * .75)])
        self.rng = np.random.default_rng(look.get("seed", 0))
        self.out = []

    # ---- skin ---------------------------------------------------------------------------------------------------
    def skin(self, h=.010, err=.0008):
        name = self.name
        self.b, self.regs, L, self.holes = skin.skin(name, h, side="L", s=self.s)
        _, _, R, _ = skin.skin(name, h, side="R", s=self.s)
        m = np.array([-1, 1, 1])
        self.raw = {(p.name, p.fin): p for p in L}
        Rd = {(p.name, p.fin): p for p in R}
        jobs = []
        self.right = Rd
        for k in {**self.raw, **Rd}:
            p, q = self.raw.get(k), Rd.get(k)
            if p is None:  # only on the right: the fuel flap of some, the sliding door of the van
                jobs.append((k, "R", q.v * m, q.f[:, ::-1], q.n * m))
                continue
            mid = np.abs(p.v[:, 0]) < 1e-6
            if mid.any() and q is not None:  # one piece across the middle
                v = np.concatenate([p.v, q.v * m])
                f = np.concatenate([p.f, q.f[:, ::-1] + len(p.v)])
                n = np.concatenate([p.n, q.n * m])
                _, i, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
                jobs.append((k, "M", v[i], inv.ravel()[f], n[i]))
            else:
                jobs.append((k, "L", p.v, p.f, p.n))
                if q is not None:
                    jobs.append((k, "R", q.v * m, q.f[:, ::-1], q.n * m))
        hang = {}
        for (pn, fin), side, v, f, n in jobs:
            if fin == "paint":
                v, f, n = self.seam(v, f, n)
            # a normal that is off counts a lot: along the folds and round the arches the light and every mirrored edge show it
            e, nw = (err, 3) if fin == "paint" else (.0008, .3) if fin == "trim" else (.0008, 2)
            fine, cap = (v, f, n), {"shell": self.s.get("caps", {}).get("shell", 14000 if self.name == "van" else 8000), "bed": 900, "door_r": 6000 if self.name == "van" else 3400}.get(pn, 3400)  # the long flat side of a van shows every uneven normal
            while True:
                v, f, n = simplify(*fine, e, 0, nw)
                if len(f) <= cap * (2 if side == "M" else 1):
                    break
                e *= 1.25
            if pn in ("door_f", "door_r", "hood", "tailgate", "fender", "bumper_f", "bumper_r", "flap", "lamp_f", "lamp_r"):  # panels never sit quite right
                if (pn, side) not in hang:
                    a = self.rng.normal(0, 1, 6) * np.array([.05, .05, .05, .0005, .0005, .0005]) * self.look.get("fit", 1)
                    hang[pn, side] = (a, v.mean(0))
                a, c = hang[pn, side]
                for i, ax in enumerate("xyz"):
                    v = rot(v, ax, a[i], c)
                    n = rot(n, ax, a[i])
                v = v + a[3:]
            self.finish(f"{pn}.{side}", fin, v, f, n)

    def seam(self, v, f, n):
        """where two colours of paint meet, the points have to be there twice (see bus.py)"""
        return v, f, n

    def paint_col(self, v, n):
        """darker and browner low down and behind the wheels"""
        s = self.s
        z = v[:, 2]
        low = np.clip(1 - (z - .16) / .38, 0, 1) ** 1.6
        for y in (s["axle_f"], s["axle_r"]):
            d = np.hypot(v[:, 1] - y, z - s["wheel_r"])
            low = np.maximum(low, .8 * np.clip(1 - (d - s["arch_r"]) / .16, 0, 1) ** 2)
        k = (low * self.look.get("dirt", .5))[:, None]
        return 1 - k * np.array([.34, .42, .52])

    def lens_white(self):
        """the clear part of the tail lamp, over the reverse light, in the lamp's own view"""
        L, P = self.s["lamps"], Polygon(self.regs["lamp_r"]["poly"]).buffer(-self.s["lamps"].get("tail_ring", .030) - .004)
        return P.intersection(Polygon([(-9, -9), (9, -9), (9, L["reverse_z"]), (-9, L["reverse_z"])]))

    def pane(self, tag):
        """vans and SUVs come with dark glass behind the driver; some owners have film put on"""
        back = tag.split(".")[0] not in ("windscreen", "door_f")
        return DARK if back and self.look.get("tint", self.name in ("suv", "crossover", "minivan", "van", "pickup")) else GLASS

    def finish(self, tag, fin, v, f, n):
        d = skin.DEPTH.get(fin, 0)
        p0 = v - n * d
        if fin == "glass":
            self.add(tag, self.pane(tag), p0, f, n, np.zeros((len(v), 2)) + .5)
        elif fin == "cover":
            self.add(tag, CLEAR, p0, f, n, np.zeros((len(v), 2)) + .5)
        elif fin == "cover_red":
            W = self.lens_white()
            m = np.array([1 if tag.endswith("L") else -1, 1, 1])
            g = np.full(len(p0), 9.0) if W.is_empty else sd(flat(self.regs["lamp_r"]["view"], p0 * m), np.array(W.exterior.coords)[:-1])
            V, F, G, A, _ = split(p0, f, g, [n])
            for ok, mat in ((G[F].mean(1) > 0, RED), (G[F].mean(1) <= 0, CLEAR)):
                P, Q, N = compact(V, F[ok], A[0])
                if len(Q):
                    self.add(tag, mat, P, Q, N / np.linalg.norm(N, axis=1, keepdims=True), np.zeros((len(P), 2)) + .5)
        else:
            depth = {"gloss": .030, "frit": .008}.get(fin, .014)
            k0, nf = len(p0), len(f)
            (v, f, n), fl = rolled(p0, f, n, self.regs.get(tag.split(".")[0], {}).get("edge", panels.EDGE), depth, steps=2, apart=True)
            if fin == "frit":  # the rounded edge of a pane is its rubber seal, between the black ceramic border and the body
                seal = (f >= k0).all(1)
                V_, F_, N_ = compact(v, f[seal], n)
                if len(F_):
                    self.sw(tag, "rubber", *panels.flat_odd(V_, F_, N_))
                v, f, n = compact(v, f[~seal], n)
            v, f, n = panels.flat_odd(v, f, n)
            if fl is not None:  # nothing gets lit down there
                self.sw(tag, "dark", *fl)
            if fin == "paint":
                self.add(tag, PAINT, v, f, n, np.stack([v[:, 1] / 4 + .1, np.minimum(v[:, 2] / 1.6, .985)], 1), self.paint_col(v, n) * self.patch(tag))
            elif fin == "chrome":
                self.sw(tag, "chrome", v, f, n, col=np.clip(self.paint_col(v, n) * .92, 0, 1))
            elif fin == "trim":
                self.tiled(tag, "grain", .48 if tag.startswith("bed.") else .16, v, f, n)  # the bed has a coarse sprayed liner
            else:
                self.sw(tag, "gloss", v, f, n)

    def patch(self, tag):
        """one panel from another car: (panel.side, factor on the paint)"""
        p = self.look.get("patch")
        return p[1] if p and p[0] in (tag, tag[:-1] + "M") else 1

    # ---- what shows through the gaps and windows ------------------------------------------------------------------
    def inner(self):
        s, b = self.s, self.b
        v, f = surf.mesh(b, .03)
        g = np.full(len(v), 9.0)
        win = np.full(len(v), 9.0)
        for k, r in self.regs.items():
            if r.get("hole") or k.startswith("lamp"):
                g = np.minimum(g, panels.region(r, v) - .004)
            if r.get("fin") == "glass":
                win = np.minimum(win, panels.region(r, v) - .006)
        g = np.minimum(g, win)
        z = v[:, 2] - (b.bottom(v[:, 1]) + .035)
        V, F, G, A, _ = split(v, f, g, [z])
        ok = G[F].mean(1) > 0
        V, F, z = compact(V, F[ok], A[0])
        n = b.normal(V)
        F = F[z[F].mean(1) > 0]
        V1, F1, N1 = simplify(V, F, n, .004, nw=.03)
        V1 = V1 - N1 * .020
        for _ in range(6):  # nowhere closer than 8 mm to the outside
            q = V1[F1].mean(1)
            out = np.maximum(b.f(q * [1, 1, 1]), b.f(V1[F1]).max(1)) + .009
            push = np.zeros(len(V1))
            np.maximum.at(push, F1.ravel(), np.repeat(np.maximum(out, 0), 3))
            V1 = V1 - N1 * push[:, None]
        self.sw("liner", "dark", V1, F1, N1, mirror=True)
        # roof lining and pillars
        zb = V[:, 2] - (b.belt(V[:, 1]) - .02)
        V2, F2, G, A, _ = split(V, F, zb, [n])
        ok = (G[F2].mean(1) > 0) & (V2[F2].mean(1)[:, 1] > 1.2)
        V2, F2, n2 = compact(V2, F2[ok], A[0])
        n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
        V2, F2, n2 = simplify(V2, F2, n2, .003, nw=.03)
        self.sw("lining", "headliner", V2 - n2 * .036, F2[:, ::-1], -n2, mirror=True)
        # door cards and floor
        y0, y1 = s.get("tub", (s["axle_f"] + .42, s["axle_r"] + .35))

        def tub(P):
            X, Y, Z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
            a = X - (np.minimum(b.side(Y, np.minimum(Z, .9)), b.gp(Y)) - .075)
            return smax(smax(a, np.maximum(y0 - Y, Y - y1), .1), s.get("floor", .27) - Z, .08)
        vv, ff, nn = iso(tub, (-1, y0, .2), (1, y1, 1.3), .05, .010, it=2)
        top = vv[:, 2] - (b.belt(vv[:, 1]) - .015)
        vv, ff, G, A, _ = split(vv, ff, -top, [nn])
        ff = ff[G[ff].mean(1) > 0]
        vv, ff, nn = compact(vv, ff, A[0])
        ao = lambda P: np.repeat(np.clip(.25 + (P[:, 2:3] - .25) * 1.1, .2, 1), 3, 1)
        self.tiled("tub", "carpet", .8, vv, ff[:, ::-1], -nn, col=ao)

    def underside(self):
        s, b = self.s, self.b
        rows = []
        y = np.linspace(.25, s["l"] - .28, 24)
        for yy in y:
            w = min(self.b.wp(yy) - .09, .80)
            if abs(yy - s["axle_f"]) < s["arch_r"] + .04 or abs(yy - s["axle_r"]) < s["arch_r"] + .04:
                w = s["w"] - .36
            z = float(self.b.bottom(yy)) + .02
            rows.append([(w, yy, z), (0, yy, z + .01), (-w, yy, z)])
        v, f = quad(np.array(rows))
        self.sw("under", "grey", v, f[:, ::-1], col=DUST)
        r = s["arch_r"] + .012
        for ax in (s["axle_f"], s["axle_r"]):  # wheel wells
            xo = float(self.b.side(np.array(ax), np.array(.28))) - .022
            xi = s["w"] - .37
            a0, a1 = -4, 184
            v, f = lathe([(r, xo), (r, xi), (.05, xi)], 20, a0=a0, a1=a1)
            v = move(v, (0, ax, s["wheel_r"]))
            rim_ = np.abs(v[:, 0] - xo) < 1e-6  # the outer edge meets the skin all the way round
            v[rim_, 0] = b.side(v[rim_, 1], np.maximum(v[rim_, 2], .2)) - .006
            V, F, N = weld(*soft(v, f))
            c = (V[F].mean(1) - np.array([0, ax, s["wheel_r"]])) * [0, 1, 1]
            if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * c).sum() > 0:  # seen from the wheel
                F, N = F[:, ::-1], -N
            col = np.repeat(np.clip(.35 + (V[:, :1] - xi) * 1.6, .25, 1), 3, 1)
            self.sw("well", "undercoat", V, F, N, mirror=True, col=col)
        if self.name not in ("bus", "step"):
            self.chassis()

    def chassis(self):
        """what hangs under the floor, seen from the pavement between the wheels and under the tail: axles, springs, tank, exhaust.
        Road dust makes all of it grey, not black."""
        s, b = self.s, self.b
        circ = lambda r, m=10: np.stack([r * np.cos(t := np.linspace(0, 2 * np.pi, m + 1)[:-1]), r * np.sin(t)], 1)
        fl = lambda y: float(b.bottom(np.array(float(y)))) + .02  # the floor sheet
        L, W, R, af, ar = s["l"], s["w"], s["wheel_r"], s["axle_f"], s["axle_r"]
        LOW = .10  # nothing comes nearer the road

        def tube(sw, path, r, col, up=(0, 0, 1), mirror=False, m=10):
            v, f = sweep(np.asarray(path, float), circ(r, m), up=up)
            self.sw("chassis", sw, v, f, mirror=mirror, col=col, deg=50)

        def box(sw, c, h, r, col, mirror=False, step_=.014):
            c, h = np.asarray(c, float), np.asarray(h, float)
            c[2] = max(c[2], LOW + h[2])
            v, f, n = iso(lambda P: rbox(P, c, h, r), c - h - .01, c + h + .01, step_, .0012)
            self.sw("chassis", sw, v, f, n, mirror=mirror, col=col)
            return c
        xi = W - .41  # inside the wheel wells
        if s.get("engine") == "rear":
            return self.rear_engine(tube, box, fl, LOW)
        # rear axle: a twist beam just under the floor, its trailing arms, springs and dampers
        zb = max(fl(ar) - .05, LOW + .04)
        tube("grey", [(-xi, ar + .03, zb), (xi, ar + .03, zb)], .034, METAL)
        for sg in (1, -1):
            tube("grey", [(sg * xi, ar + .05, zb), (sg * (xi - .015), ar - .22, zb + .015), (sg * (xi - .03), ar - .46, fl(ar - .46) - .03)], .026, METAL)
            t = np.linspace(0, 1, 90)
            top = fl(ar) - .004
            hel = np.stack([sg * (xi - .16) + .052 * np.cos(t * 2 * np.pi * 4.5), ar + .02 + .052 * np.sin(t * 2 * np.pi * 4.5), zb + .03 + (top - zb - .03) * t], 1)
            if top - zb > .07:
                tube("grey", hel, .0065, SPRING, m=6)
            tube("grey", [(sg * (xi - .05), ar + .10, zb - .01), (sg * (xi - .05), ar + .13, top)], .019, METAL, up=(1, 0, 0))
        # front: the subframe's cross member and the lower arms out to the hubs
        y = af + .14
        zf = max(fl(y) - .045, LOW + .04)
        tube("grey", [(-xi + .05, y, zf), (xi - .05, y, zf)], .036, METAL)
        for sg in (1, -1):
            tube("grey", [(sg * (xi - .05), y, zf), (sg * (xi + .03), af, max(R - .10, zf)), (sg * (xi - .05), af - .14, zf + .01)], .020, METAL)
        if s.get("pipe"):
            px, py, pz, pr = s["pipe"]
            ps = 1 if px > 0 else -1
            # tank on the other side of the tunnel, ahead of the rear axle
            yt = ar - .52
            box("grey", (-ps * .22, yt, fl(yt) - .065), (.17, .25, .065), .04, TANK)
            # exhaust down the tunnel to a silencer behind the axle, and on to the tail pipe
            y0, y1 = ar + .16, min(ar + .50, L - .40)
            zm = fl((y0 + y1) / 2) - .07
            pipe_ = [(ps * .06, af + .40, fl(af + .4) - .035), (ps * .07, ar - .90, fl(ar - .9) - .035), (ps * .16, ar - .55, fl(ar - .55) - .04), (ps * .20, ar + .03, max(zb - .055, LOW + .03)), (ps * .24, y0 - .02, zm)]
            if y1 - y0 > .2:
                cm = box("steel", (ps * .27, (y0 + y1) / 2, zm), (.21, (y1 - y0) / 2, .068), .055, EXHAUST)
                tube("iron", pipe_, .024, EXHAUST)
                tube("iron", [(ps * .30, y1 - .02, cm[2]), (px, (y1 + py) / 2, (cm[2] + pz) / 2), (px, py + .02, pz)], .022, EXHAUST)
            else:
                tube("iron", pipe_ + [(px, py + .02, pz)], .024, EXHAUST)
        else:  # a battery under the whole floor
            y0, y1 = af + .45, ar - .30
            box("grey", (0, (y0 + y1) / 2, fl((y0 + y1) / 2) - .04), (W - .50, (y1 - y0) / 2, .04), .03, TANK, step_=.02)

    def rear_engine(self, tube, box, fl, LOW):
        """the coupe's underside: a flat six behind the rear axle with the gearbox ahead of it, shafts out to the hubs, arms and coil-overs at every wheel,
        the tank between the front wheels, water pipes along the tunnel, the silencer across the tail feeding its four pipes"""
        s = self.s
        L, R, af, ar = s["l"], s["wheel_r"], s["axle_f"], s["axle_r"]
        hx = lambda y: float(self.b.wp(np.array(float(y)))) + s["flare"] - .012 - s["wheel_w"] / 2 - .004 - s.get("wheel_in", 0)  # the hubs' x, as wheels() has it
        xf, xr = hx(af), hx(ar)
        CAST, ALLOY = (.46, .45, .43), (.56, .55, .52)
        # the engine: a sump between two banks of cylinders, lying flat; the gearbox ahead of it and the axle between
        y0, y1 = ar + .04, min(ar + .66, L - .40)
        ym = (y0 + y1) / 2
        box("grey", (0, ym, .215), (.24, (y1 - y0) / 2, .065), .04, CAST)  # sump
        for sg in (1, -1):
            box("grey", (sg * .30, ym + .02, .33), (.10, (y1 - y0) / 2 - .03, .085), .035, ALLOY)  # a bank of three, its head outward
            box("grey", (sg * .405, ym + .02, .33), (.022, (y1 - y0) / 2 - .06, .07), .012, CAST)  # the cover over the cams
            for k in range(3):  # the three pipes of a bank down to the silencer
                yk = y0 + .10 + k * (y1 - y0 - .2) / 2
                tube("iron", [(sg * .40, yk, .30), (sg * .44, yk + .04, .24), (sg * .40, y1 + .04, .22), (sg * .30, L - .30, .26)], .019, METAL, m=8)
        box("grey", (0, ar - .32, .27), (.15, .30, .085), .045, ALLOY)  # the gearbox
        box("grey", (0, ar - .02, .30), (.20, .10, .09), .04, CAST)  # the differential
        for sg in (1, -1):
            x0, x1 = sg * .18, sg * (xr - .07)
            tube("grey", [(x0, ar, .31), (x1, ar, R - .004)], .016, METAL)  # the drive shaft
            for xc, rc in ((x0 + sg * .05, .036), (x1 - sg * .05, .040)):  # its rubber boots
                v, f = parts.lathe([(rc * .55, -.045), (rc, -.03), (rc * .75, -.015), (rc, 0), (rc * .75, .015), (rc, .03), (rc * .55, .045)], 14)
                v = np.column_stack([v[:, 0] + xc, v[:, 1] + ar, v[:, 2] + (.31 + (R - .004 - .31) * (xc - x0) / (x1 - x0))])
                self.sw("chassis", "rubber", v, f, deg=60)
            # arms from the subframe to the upright, a toe link, a coil-over standing on the lower arm
            for dy, z in ((-.17, .20), (.15, .21)):
                tube("grey", [(sg * .34, ar + dy, z), (sg * (xr - .12), ar + dy * .25, .215)], .018, METAL)
            tube("grey", [(sg * .34, ar + .28, .27), (sg * (xr - .12), ar + .12, .30)], .012, METAL)
            top, bot = (sg * (xr - .26), ar + .06, .66), (sg * (xr - .14), ar + .06, .24)
            tube("grey", [bot, top], .022, SPRING, up=(0, 1, 0))
            t = np.linspace(0, 1, 110)
            hel = np.stack([bot[0] + (top[0] - bot[0]) * (.18 + .6 * t) + .050 * np.cos(t * 2 * np.pi * 5.5), ar + .06 + .050 * np.sin(t * 2 * np.pi * 5.5), bot[2] + (top[2] - bot[2]) * (.18 + .6 * t)], 1)
            tube("grey", hel, .0075, SPRING, m=6)
        tube("grey", [(-.50, ar + .20, .19), (.50, ar + .20, .19)], .028, METAL)  # the subframe's back
        tube("grey", [(-.42, ar - .22, .18), (.42, ar - .22, .18)], .026, METAL)
        # the silencer across the tail, behind the engine, and from it to the pipes
        ys = L - .27
        c = box("steel", (0, ys, .27), (.46, .055, .075), .05, EXHAUST)
        box("steel", (0, ys - .07, .335), (.48, .012, .055), .008, DUST)  # its heat shield
        for x in (.415, .520):  # straight back into the tail pipes, ending inside them (hero.outside: a pipe reaches 9 cm in from 1.6 cm behind the skin)
            P, _ = self.on(np.array([x]), np.array([L]), np.array([.313]), (1, 0, 1))
            end = float(P[0, 1]) + .016 - .080
            for sg in (1, -1):
                tube("iron", [(sg * x, ys + .02, .30), (sg * x, ys + .08, .313), (sg * x, end, .313)], .021, EXHAUST, up=(1, 0, 0))
        # front: the tank between the wheels, the subframe, lower arms, struts and the bar against roll
        box("grey", (0, af + .32, .24), (.34, .24, .085), .05, TANK)
        tube("grey", [(-.40, af + .14, .18), (.40, af + .14, .18)], .028, METAL)
        tube("grey", [(-.44, af - .20, .20), (.44, af - .20, .20)], .012, METAL)  # the bar
        for sg in (1, -1):
            tube("grey", [(sg * .30, af + .14, .185), (sg * (xf - .10), af, .20), (sg * .30, af - .14, .19)], .018, METAL)
            tube("grey", [(sg * .44, af - .20, .20), (sg * (xf - .12), af - .10, .22)], .009, METAL)
            tube("grey", [(sg * (xf - .11), af + .05, .30), (sg * (xf - .19), af + .02, .64)], .022, SPRING, up=(0, 1, 0))
        # water to the radiators in the nose and back, along the tunnel
        for sg in (1, -1):
            tube("iron", [(sg * .07, af - .30, .20), (sg * .07, af + .60, fl(af + .6) - .03), (sg * .07, ar - .70, fl(ar - .7) - .03), (sg * .12, ar - .45, .26)], .014, METAL, m=8)

    # ---- wheels ---------------------------------------------------------------------------------------------------
    def wheels(self):
        s, k = self.s, self.look
        R, w, r0 = s["wheel_r"], s["wheel_w"], s.get("rim_r", .2)
        zc = R - .012
        seg = s.get("round", 48)
        tv, tf, tn, ang, prof, m = parts.tyre(R, r0, w, seg, s.get("grooves", ()))
        # uv: the outline between bead and shoulder is wall, the rest tread
        rad, x = prof[:, 0], prof[:, 1]
        cut = R - .010
        c = tv[tf].mean(1)
        fr = np.hypot(c[:, 1], c[:, 2])
        P, N = tv[tf].reshape(-1, 3), tn[tf].reshape(-1, 3)
        a = (np.arctan2(P[:, 2], P[:, 1]) / (2 * np.pi)) % 1
        ac = np.repeat((np.arctan2(c[:, 2], c[:, 1]) / (2 * np.pi)) % 1, 3)
        a = np.where(a - ac > .5, a - 1, np.where(ac - a > .5, a + 1, a))
        wall = np.repeat(fr < cut - .004, 3)
        r = np.hypot(P[:, 1], P[:, 2])
        side = np.sign(np.repeat(c[:, 0], 3))
        u = a * 2
        uw = np.clip(u - np.floor(np.repeat(ac.reshape(-1, 3)[:, 0], 3) * 2), 0, 1)
        uw = np.where(side > 0, 1 - uw, uw)
        q1 = tex.uv(s.get("wall", "wall"), uw, (r - r0) / (R - r0))
        ut = np.clip(a * 8 - np.floor(np.repeat(ac.reshape(-1, 3)[:, 0], 3) * 8), 0, 1)
        q2 = tex.uv("tread", ut, P[:, 0] / w * .96 + .5)
        q = np.where(wall[:, None], q1, q2)
        TV, TF, TN, TQ = weld(P, np.arange(len(P)).reshape(-1, 3), N, q)
        TN /= np.linalg.norm(TN, axis=1, keepdims=True)
        rv, rf, rn = self.rim(r0, w)
        rimsw = k.get("rim_finish", "silverpaint")
        # barrel, seen between the spokes
        xo = w / 2 - .012
        bv, bf = lathe([(r0 + .002, xo - .002), (r0 - .004, xo), (r0 - .010, xo - .004), (r0 - .014, xo - .03), (r0 - .026, xo - .06), (r0 - .028, -xo + .02), (r0 - .006, -xo)], 28 if seg == 48 else seg)
        o = w / 2 - .009
        lv_, lf_ = lathe([(r0 - .016, o - .040), (r0 - .0135, o - .016), (r0 - .012, o - .004), (r0 - .009, o), (r0 - .003, o - .001), (r0 + .001, o - .006)], 40 if seg == 48 else seg)
        rd = s.get("disc", .135)
        dv, df = lathe([(.0, .030), (.074, .030), (.078, .016), (.080, .004), (rd - .001, .004), (rd, -.016), (.080, -.016)], 28 if rd < .15 else 40)
        cv, cf, cn = self.caliper() if hasattr(self, "caliper") else iso(lambda P: smax(rbox(P, (0, -.128, .0), (.036, .035, .060), .012), .085 - np.hypot(P[..., 1], P[..., 2]), .01), (-.04, -.17, -.07), (.04, -.08, .07), .008, .001)
        cap = lathe([(0, .0035), (.020, .003), (.028, .001), (.030, -.004)], 24)
        xc = w / 2 - .005 - .004 - .012 - parts.RIMS[k.get("rim", "split5")]["dish"]
        lug = [lathe([(0, .012), (.0065, .012), (.0085, .008), (.0085, -.004)], 6)]
        reach = lambda y: float(self.b.wp(y)) + s["flare"] - .012 - w / 2 - .004 - s.get("wheel_in", 0)
        body = self.out
        if self.drive:  # the game turns the wheels: one is built round the origin, its outside towards the car's right
            self.out = []
            self.hubs = [(sd_ * reach(y), y, R - .006) for y in (s["axle_f"], s["axle_r"]) for sd_ in (1, -1)]  # left, right of the front axle, then of the rear one
        for iy, y in enumerate((0,) if self.drive else (s["axle_f"], s["axle_r"])):
            for sd_ in (-1,) if self.drive else (1, -1):
                spin = 0 if self.drive else self.rng.uniform(0, 360)
                steer = k.get("steer", 0) if iy == 0 and not self.drive else 0
                cam = 0 if self.drive else -.6
                X = 0 if self.drive else reach(y)

                def put(v, turn=True, sq=False):
                    v = v.copy()
                    if turn:
                        v = rot(v, "x", spin)
                    if sd_ < 0:
                        v = rot(v, "z", 180)
                    v = rot(v, "y", cam * sd_)
                    if sq:
                        v = parts.squash(v, zc)
                    v = rot(v, "z", steer)
                    return v

                def nor(n, turn=True):
                    if turn:
                        n = rot(n, "x", spin)
                    if sd_ < 0:
                        n = rot(n, "z", 180)
                    return rot(rot(n, "y", cam * sd_), "z", steer)
                C = np.array([sd_ * X, y, 0 if self.drive else zc])
                self.add("tyre", PARTS, put(TV, sq=not self.drive) + C, TF, nor(TN), TQ)
                self.sw("rim", rimsw, put(rv) + C, rf, nor(rn), col=self.rim_col(rv, rn, w))
                V, F, N = weld(*soft(bv, bf))
                if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * (V[F].mean(1) * [0, 1, 1])).sum() > 0:
                    F, N = F[:, ::-1], -N
                V, F, N = weld(*soft(lv_, lf_, 50))
                if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 0]).sum() < 0:
                    F, N = F[:, ::-1], -N
                self.sw("lip", rimsw, put(V) + C, F, nor(N))
                V, F, N = weld(*soft(bv, bf))
                if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * (V[F].mean(1) * [0, 1, 1])).sum() > 0:
                    F, N = F[:, ::-1], -N
                self.sw("barrel", "steel" if rimsw != "blackrim" else "black", put(V) + C, F, nor(N), col=self.barrel_col(V))
                V, F, N = weld(*soft(dv, df))
                if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 0] * np.sign(N[F].mean(1)[:, 0])).sum() < 0:
                    F, N = F[:, ::-1], N
                if hasattr(self, "disc"):
                    self.disc(lambda v: put(v, False) + C, lambda n: nor(n, False), w)
                else:
                    self.sw("disc", "steel", put(V, False) + C, F, nor(N, False), col=np.where(np.hypot(V[:, 1], V[:, 2])[:, None] < .079, [.42, .30, .24], [.8, .78, .76]))
                if not self.drive:
                    self.sw("caliper", s.get("caliper", ("iron",))[0], put(cv, False) + C, cf, nor(cn, False), col=s.get("caliper", (0, None))[1])
                if hasattr(self, "boss"):
                    self.boss(lambda v: put(v) + C, nor)
                    continue
                V, F, N = weld(*soft(move(cap[0], (xc + .003, 0, 0)), cap[1]))
                if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 0]).sum() < 0:
                    F, N = F[:, ::-1], -N
                self.sw("lug", k.get("cap", "gunmetal"), put(V) + C, F, nor(N))
                for j in range(5):
                    a_ = j * 72.
                    lv, lf = lug[0]
                    lv = rot(move(lv, (w / 2 - .064, .052, 0)), "x", a_)
                    V, F, N = weld(*soft(lv, lf))
                    if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 0]).sum() < 0:
                        F, N = F[:, ::-1], -N
                    self.sw("lug", "chrome", put(V) + C, F, nor(N))
        if self.drive:
            self.wheel, self.out = self.out, body
            sw, col = s.get("caliper", ("iron", None))
            if hasattr(self, "hang"):  # the car one drives: caliper and shield are things of their own about the hub (they steer and ride with the wheel), left and right
                self.brake = {}
                for side, mx in (("l", 1), ("r", -1)):  # x > 0 is the car's left
                    keep, self.out, m = self.out, [], np.array([mx, 1, 1])
                    self.sw("caliper", sw, cv * m, cf if mx > 0 else cf[:, ::-1], cn * m, col=col)
                    self.hang(m, np.zeros(3), arms=False)
                    self.brake[side], self.out = self.out, keep
                for x, y, z in self.hubs:
                    self.hang(np.array([1 if x > 0 else -1, 1, 1]), np.array([x, y, z]), shield=False)
            else:
                for x, y, z in self.hubs:  # the calipers stand still
                    m = np.array([1 if x > 0 else -1, 1, 1])
                    self.sw("caliper", sw, cv * m + [x, y, z], cf if x > 0 else cf[:, ::-1], cn * m, col=col)

    def rim(self, r0, w):
        return parts.rim(self.look.get("rim", "split5"), r0, w - .01, tris=self.look.get("rim_tris", 2400))

    def barrel_col(self, v):
        return (.25 + .5 * np.clip((v[:, :1] + .06) / .14, 0, 1)) * np.ones(3)

    def rim_col(self, v, n, w):
        """darker towards the hub"""
        return (.35 + .65 * np.clip((v[:, :1] - (w / 2 - .075)) / .055, 0, 1)) * np.ones(3)

    # ---- lamps ----------------------------------------------------------------------------------------------------
    def layer(self, raw, view, poly, off, d, tag, sw=None, area=None, size=.1, mat=PARTS, err=.0006, r=.001, depth=.006, col=None, fine=0):
        """copy of the part of a skin piece inside a flat outline, pushed inward along d"""
        polys = [p for p in getattr(poly, "geoms", [poly]) if not p.is_empty]
        if not polys:
            return
        raw = Piece(raw.name, raw.fin, *panels.refine(raw.v, raw.f, raw.n, 1 if fine == 0 else fine))
        g = np.full(len(raw.v), 9.0)
        q = flat(view, raw.v)
        for p in polys:
            a = sd(q, np.array(p.exterior.coords)[:-1])
            for i in p.interiors:
                a = np.maximum(a, -sd(q, np.array(i.coords)[:-1]))
            g = np.minimum(g, a)
        V, F, G, A, _ = split(raw.v, raw.f, g, [raw.n])
        F = F[G[F].mean(1) < 0]
        if len(F) < 2:
            return
        V, F, n = compact(V, F, A[0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        V, F, n = simplify(V, F, n, err)
        V = V + np.asarray(d) * off
        if r > 0:
            V, F, n = rolled(V, F, n, r, depth, 1)
        if area:
            self.tiled(tag, area, size, V, F, n, mat=mat, mirror=True, col=col)
        else:
            self.sw(tag, sw, V, F, n, mat=mat, mirror=True, col=col)

    def box_in(self, raw, d, depth, tag, swall, sback, collar=0):
        """side walls and back of a lamp or grille opening; collar: so far it reaches out behind the edge of the panels around it"""
        v, f, n = simplify(raw.v, raw.f, raw.n, .0008)
        e = panels.boundary(f)
        e = e[~((np.abs(v[e[:, 0], 0]) < 1e-6) & (np.abs(v[e[:, 1], 0]) < 1e-6))]
        d = np.asarray(d, float)
        a, b_ = v[e[:, 0]] - n[e[:, 0]] * .002, v[e[:, 1]] - n[e[:, 1]] * .002
        k = len(e)
        V = np.concatenate([a, b_, b_ + d * depth, a + d * depth])
        i = np.arange(k)
        F = np.concatenate([np.stack([i, i + k, i + 2 * k], 1), np.stack([i, i + 2 * k, i + 3 * k], 1)])
        # walls look into the opening
        P = V[F]
        nn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        inn = np.cross(b_ - a, n[e].mean(1))  # points out of the opening
        if (nn[:k] * inn).sum() > 0:
            F = F[:, ::-1]
        self.sw(tag, swall, V, F, mirror=True)
        if collar:
            N_, o = n[e].mean(1), inn / np.maximum(np.linalg.norm(inn, axis=1, keepdims=True), 1e-9)
            C = np.concatenate([a, b_, b_ + o * collar - N_ * .005, a + o * collar - N_ * .005])
            G = np.concatenate([np.stack([i, i + k, i + 2 * k], 1), np.stack([i, i + 2 * k, i + 3 * k], 1)])
            P = C[G]
            w = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * np.concatenate([N_, N_])).sum(1) < 0
            G[w] = G[w][:, ::-1]
            self.sw(tag, swall, C, G, mirror=True)
        self.sw(tag, sback, v + d * depth, f, n, mirror=True, col=np.full((len(v), 3), .5))

    def at(self, raw, view, u, z):
        q = flat(view, raw.v)
        i = np.argmin(np.hypot(q[:, 0] - u, q[:, 1] - z))
        return raw.v[i]

    def bowl(self, c, r, depth, tag, mat=PARTS, axis=(0, -1, 0), lens=None, area="facet"):
        """reflector with its lens or bulb, opening towards `axis`"""
        t = np.linspace(0, 1, 5)
        prof = np.stack([r * t[::-1], -depth * (1 - t[::-1] ** 2)], 1)
        amber = lens == "amber"
        if amber:
            lens = None
        prof = np.concatenate([[(r + .006, -.006), (r + .005, .003), (r + .001, .003)], prof])
        v, f = lathe(prof, 20)
        uvw = np.stack([np.arctan2(v[:, 2], v[:, 1]) / (2 * np.pi) + .5, np.hypot(v[:, 1], v[:, 2]) / r], 1)
        self.turned(v, f, c, axis, tag, None, area, uvw, self.lamp["blink"] if amber else mat, col=(.9, .38, .06) if amber else None)
        if lens:
            a = np.linspace(0, np.pi / 2, 5)
            v, f = lathe(np.stack([lens * np.cos(a), lens * .45 * np.sin(a) - depth * .35], 1), 18)
            self.turned(v, f, c, axis, tag, "bulb", None, None, self.lamp["head"], col=(.26, .27, .29))  # dark glass until it is lit
            v, f = lathe([(lens + .010, -depth * .35 - .004), (lens + .008, -depth * .35 + .004), (lens, -depth * .35 + .004), (lens, -depth * .35 - .01)], 18)
            self.turned(v, f, c, axis, tag, "chrome", None, None, PARTS, both=True)
        else:
            v, f = lathe([(0, -.012), (.007, -.014), (.008, -.022), (.008, -depth)], 8)
            self.turned(v, f, c, axis, tag, "amber" if amber else "bulb", None, None, self.lamp["blink" if amber else "head"])

    def blinker(self, red):
        """the part of the red lamp that blinks, as on most American cars: the outer end of a wide lamp, the lower part of a tall one"""
        if not self.drive or red.is_empty:
            return Polygon()
        u0, z0, u1, z1 = red.bounds  # u grows from the car's side to its middle
        w = Polygon([(-9, -9), (u0 + .36 * (u1 - u0), -9), (u0 + .36 * (u1 - u0), 9), (-9, 9)]) if u1 - u0 > 1.2 * (z1 - z0) else Polygon([(-9, -9), (9, -9), (9, z0 + .42 * (z1 - z0)), (-9, z0 + .42 * (z1 - z0))])
        return red.intersection(w)

    def lamps(self):
        L = self.s["lamps"]
        # head lamp
        raw, reg = self.raw["lamp_f", "cover"], self.regs["lamp_f"]
        P = Polygon(reg["poly"])
        d = np.array(L["front_dir"], float)
        d /= np.linalg.norm(d)
        self.box_in(raw, d, L["front_depth"], "headbox", "bucket", "black")
        holes = [Point(u, z).buffer(r) for u, z, r, *_ in L["bowls"]]
        drl = LineString(L["drl"]).buffer(.0050) if L["drl"] else Polygon()
        edge_ = P.buffer(-.007).difference(P.buffer(-.020)).difference(drl.buffer(.004))
        self.layer(raw, reg["view"], edge_, .016, d, "bezel", L.get("bezel", "blackrim"))
        core = P.buffer(-.020).difference(drl.buffer(.004))
        for h in holes:
            core = core.difference(h)
        if "bezel2" in L:
            self.layer(raw, reg["view"], core, .034, d, "bezel", L["bezel2"], err=.0012, col=(.75, .75, .77))
        else:
            self.layer(raw, reg["view"], core, .034, d, "bezel", area="ribs", size=.05, err=.0012, r=0)
        self.layer(raw, reg["view"], drl, .014, d, "drl", "bulb", mat=self.lamp["head"], err=.0009, fine=2, col=(.30, .31, .33))  # a frosted rod, grey until it is lit
        for (u, z, r, dep, lens) in L["bowls"]:
            c = self.at(raw, reg["view"], u, z) + d * (.040 + (.10 * r if lens != "amber" else .004))
            self.bowl(c, r, dep, "headlamp", lens=lens, axis=-d)
        # tail lamp
        raw, reg = self.raw["lamp_r", "cover_red"], self.regs["lamp_r"]
        P = Polygon(reg["poly"])
        d = np.array(L["rear_dir"], float)
        d /= np.linalg.norm(d)
        self.box_in(raw, d, .045, "tailbox", "redlens", "redlens")
        ring = P.buffer(-.010).difference(P.buffer(-L.get("tail_ring", .030)))
        self.layer(raw, reg["view"], P.buffer(-.002).difference(P.buffer(-.009)), .004, d, "tailrim", L.get("tail_rim", "gloss"), err=.004, r=0)
        self.layer(raw, reg["view"], ring, .012, d, "tail", area="ridge", size=.12, mat=self.lamp["tail"], err=.0015)
        core = P.buffer(-L.get("tail_ring", .030) - .006)
        if not core.is_empty:
            cut = Polygon([(-9, -9), (9, -9), (9, L["reverse_z"]), (-9, L["reverse_z"])])
            red = core.difference(cut.buffer(.004))
            blink = self.blinker(red)
            self.layer(raw, reg["view"], red.difference(blink.buffer(.0025)), .026, d, "tailcore", area="ridge", size=.12, err=.0015, mat=self.lamp["brake"], col=(.55, .5, .5))
            if not blink.is_empty:
                self.layer(raw, reg["view"], blink, .026, d, "tailcore", area="ridge", size=.12, err=.0015, mat=self.lamp["blink"], col=(.62, .5, .5))
            c = core.difference(cut.buffer(.004)).buffer(-.012)  # bright ring in the middle, as around a bulb
            if not c.is_empty and c.area > .001:
                self.layer(raw, reg["view"], c.difference(c.buffer(-.005)), .019, d, "tailrim", "chrome", err=.004, r=0, col=(.75, .1, .1))
            self.layer(raw, reg["view"], core.intersection(cut), .020, d, "reverse", "bulb", err=.0015, mat=self.lamp["reverse"], col=(.55, .56, .57))

    # ---- openings at the front --------------------------------------------------------------------------------------
    def grilles(self):
        for k, g in self.s["grilles"].items():
            raw = self.holes[k]
            d = np.array(g.get("dir", (0, 1, 0)), float)
            d /= np.linalg.norm(d)
            r = self.regs[k]
            P = Polygon(r["poly"])
            self.box_in(raw, d, g["depth"], k, "black", "dark")
            back = raw
            self.layer(back, r["view"], P.buffer(.01), g["depth"] - .004, d, k, area=g["back"], size=g.get("size", .15), r=0)
            for z, h in g.get("slats", []):
                self.layer(raw, r["view"], P.buffer(-.001).intersection(Polygon([(-2, z - h), (2, z - h), (2, z + h), (-2, z + h)])), g.get("slat_in", .016), d, k, sw=g.get("slat", "black"), r=.0025, depth=.022, fine=2, err=.0009)
            if "lamp" in g:
                u, z, rr = g["lamp"]
                c = self.at(raw, r["view"], u, z) + d * (g["depth"] * .55)
                self.bowl(c, rr, .03, "fog", lens=None)
                v, f = lathe([(rr, .0), (rr * .8, .006), (0, .011)], 18)
                self.turned(v, f, c, (0, -1, 0), "fog", "bulb", None, None, CLEAR)

    # ---- cabin ------------------------------------------------------------------------------------------------------
    def cabin(self):
        s, c = self.s, self.s["cabin"]
        cloth = self.look.get("cloth", "cloth")

        def seat(P, w, back_h, lean, head=True):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            cu = rbox(rot(P, "x", 7, (0, 0, .12)), (0, -.02, .10), (w, .265, .085), .06) + .012 * np.exp(-(X / (w * .55)) ** 2)
            bol = np.minimum(rbox(rot(P, "x", 7, (0, 0, .12)), (w - .045, -.03, .135), (.05, .22, .075), .04), rbox(rot(P, "x", 7, (0, 0, .12)), (-w + .045, -.03, .135), (.05, .22, .075), .04))
            Q = rot(P, "x", lean, (0, .22, .12))
            bk = rbox(Q, (0, .25, .12 + back_h / 2), (w * (1 - .16 * np.clip((Q[..., 2] - .3) / .4, 0, 1)), .065, back_h / 2 + .03), .055) if False else rbox(Q, (0, .25, .12 + back_h / 2), (w - .03, .065, back_h / 2 + .03), .055)
            bb = np.minimum(rbox(Q, (w - .055, .205, .12 + back_h * .42), (.045, .065, back_h * .36), .035), rbox(Q, (-w + .055, .205, .12 + back_h * .42), (.045, .065, back_h * .36), .035))
            f = smin(smin(cu, bol, .04), smin(bk, bb, .04), .03)
            if head:
                f = np.minimum(f, rbox(Q, (0, .245, .12 + back_h + .125), (.125, .045, .075), .04))
                f = np.minimum(f, np.minimum(rbox(Q, (.05, .25, .12 + back_h + .05), (.008, .008, .05), .006), rbox(Q, (-.05, .25, .12 + back_h + .05), (.008, .008, .05), .006)))
            return f
        ao = lambda P: np.repeat(np.clip(.35 + (P[:, 2:3] - .4) * 1.1, .3, 1), 3, 1)
        x, y, z = c["front"]
        v, f, n = iso(lambda P: seat(P, .255, .56, 20), (-.3, -.33, -.02), (.3, .62, .92), .016, .0045, nw=.05)
        self.seats = []
        for sx in (x, -x):
            self.seats.append((sx, y + self.rng.uniform(-.06, .05), z))
            self.tiled("seat", cloth, .32, v + self.seats[-1], f, n, col=ao)
        for (y, z, w, bh, heads) in c.get("rows", []):
            v, f, n = iso(lambda P: seat(P, w, bh, 18, False), (-w - .03, -.33, -.02), (w + .03, .62, .85), .022, .006, nw=.05)
            self.tiled("bench", cloth, .32, v + [0, y, z], f, n, col=ao)
            hv, hf, hn = iso(lambda P: rbox(P, (0, 0, 0), (.115, .045, .07), .04), (-.12, -.05, -.08), (.12, .05, .08), .014, .003)
            a = np.radians(18)
            for hx in heads:
                p = np.array([hx, y + .25 + np.sin(a) * (bh + .09), z + .12 + np.cos(a) * (bh + .09)])
                self.tiled("bench", cloth, .32, rot(hv, "x", 18) + p, hf, rot(hn, "x", 18), col=ao)
        # dashboard
        dx, dy, dz = c["dash"]

        def dash(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            a = rbox(rot(P, "x", 10, (0, dy, dz)), (0, dy - .17, dz - .12), (dx, .22, .13), .06)
            hood = rbox(P, (.37, dy - .03, dz + .02), (.19, .10, .055), .04)
            mid = rbox(rot(P, "x", -18, (0, dy + .05, dz - .15)), (0, dy + .02, dz - .24), (.14, .06, .24), .03)
            con = rbox(P, (0, dy + .45, .42), (.10, .45, .11), .04)
            vent = np.minimum.reduce([rbox(P, (vx, dy + .055, dz - .045), (.055, .03, .028), .008) for vx in (-.62, -.19, .19 - .02, .62)])
            return smax(smin(smin(smin(a, hood, .03), mid, .04), con, .03), -vent, .006)
        v, f, n = iso(dash, (-dx - .02, dy - .45, .28), (dx + .02, dy + .95, dz + .1), .016, .008, nw=.05)
        self.tiled("dash", "grain", .16, v, f, n, col=ao)
        # screens
        sc = np.array([[(-.09, 0, -.045), (-.09, 0, .045)], [(.09, 0, -.045), (.09, 0, .045)]], float)
        v, f = quad(sc)
        v = rot(v, "x", -14) + [0, dy + .095, dz - .06]
        self.add("dash", PARTS, v, f if (np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] > 0) else f[:, ::-1], np.tile([0, .97, .24], (4, 1)), tex.uv("dash", np.array([1, 1, 0, 0]), np.array([0, 1, 0, 1])))
        # steering wheel
        a = np.linspace(0, 2 * np.pi, 29)
        ring = np.stack([.182 * np.cos(a), 0 * a, .182 * np.sin(a)], 1)
        se = np.linspace(0, 2 * np.pi, 8)[:-1]
        v1, f1 = sweep(ring, np.stack([.0145 * np.cos(se), .0145 * np.sin(se)], 1), up=(0, 1, 0), caps=False)

        def hub(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            h_ = rbox(P, (0, .0, -.005), (.075, .028, .06), .025)
            sp = np.minimum(rbox(P, (.12, -.006, 0), (.065, .010, .017), .008), rbox(P, (-.12, -.006, 0), (.065, .010, .017), .008))
            lo = rbox(P, (0, -.006, -.12), (.022, .010, .06), .008)
            col_ = np.maximum(np.hypot(X, Z + .01) - .035, np.maximum(Y + .0, -Y - .28))
            return smin(smin(smin(h_, sp, .02), lo, .02), col_, .01)
        v2, f2, n2 = iso(hub, (-.2, -.3, -.2), (.2, .05, .1), .009, .002)
        wx, wy, wz = c["wheel"]
        till = c.get("tilt", 24)
        V, F, N = weld(*soft(v1, f1, 60))
        if ((V - ring[[int(round((np.arctan2(p[2], p[0]) % (2 * np.pi)) / (2 * np.pi) * 28)) for p in V]]) * N).sum() < 0:
            F, N = F[:, ::-1], -N
        for V_, F_, N_ in ((V, F, N), (v2, f2, n2)):
            self.sw("wheel", "black", rot(V_, "x", till) + [wx, wy, wz], F_, rot(N_, "x", till))
        # parcel shelf, inside mirror
        if "shelf" in c:
            y0, y1, z0, w0, w1 = c["shelf"]
            v, f = quad(np.array([[(-w0, y0, z0), (w0, y0, z0)], [(-w1, y1, z0 + .02), (w1, y1, z0 + .02)]]))
            f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[2] > 0 else f[:, ::-1]
            self.tiled("shelf", "carpet", .4, v, f, np.tile([0, 0, 1.], (4, 1)))
            self.tiled("shelf", "carpet", .4, v - [0, 0, .015], f[:, ::-1], np.tile([0, 0, -1.], (4, 1)))
        mx, my, mz = c["mirror"]
        v, f, n = iso(lambda P: rbox(P, (0, 0, 0), (.115, .016, .034), .014), (-.12, -.02, -.04), (.12, .02, .04), .008, .0008)
        self.sw("inmirror", "black", rot(v, "z", -14) + [mx, my, mz], f, rot(n, "z", -14))

    # ---- outside bits -------------------------------------------------------------------------------------------------
    def on(self, x, y, z, lock):
        """nearest skin point keeping the locked axes"""
        P = np.stack(np.broadcast_arrays(*(np.asarray(q, float) for q in (x, y, z))), -1)
        A = P * [1, 1, 1]
        sg = np.where(A[:, 0] < 0, -1, 1)
        A[:, 0] = np.abs(A[:, 0])
        A = self.b.project(A, 12, np.tile(np.array(lock, bool), (len(P), 1)))
        n = self.b.normal(A)
        A[:, 0] *= sg
        n[:, 0] *= sg
        return A, n

    def bits(self):
        s, b, k = self.s, self.b, self.look
        el = lambda a, c, m=12: np.stack([a * np.cos(t := np.linspace(0, 2 * np.pi, m + 1)[:-1]), c * np.sin(t)], 1)
        # handles
        for (y0, y1, z0, z1) in s["handles"]:
            t = np.linspace(0, 1, 11)
            y, z = y0 + (y1 - y0) * t, z0 + (z1 - z0) * t
            P, n = self.on(np.full(11, s["w"]), y, z, (0, 1, 1))
            up = s.get("handle_out", .024)
            base = np.interp(t, [0, 1], [P[0, 0], P[-1, 0]])
            h_ = up * np.clip(np.sin(np.pi * np.clip(t, 0, 1)) * 2.6, 0, 1) ** .7
            path = np.stack([np.maximum(base, P[:, 0]) + h_ - .010, y, z], 1)
            v, f = sweep(path, el(.0165, .0080, 9), up=(1, 0, 0), scale=np.clip(.55 + np.sin(np.pi * t) * 1.4, 0, 1))
            V, F, N = weld(*soft(v, f, 50))
            if s.get("handle", "paint") == "paint":
                self.add("handle", PAINT, V, F, N, np.zeros((len(V), 2)) + [.3, .8])
                m = np.array([-1, 1, 1])
                self.add("handle", PAINT, V * m, F[:, ::-1], N * m, np.zeros((len(V), 2)) + [.3, .8])
            else:
                self.sw("handle", s["handle"], V, F, N, mirror=True)
        self.mirrors()
        # wipers lying at the foot of the windscreen
        for (px, py, x0, x1, dy0, dy1) in s["wipers"]:
            nseg = 13
            x = np.linspace(x0, x1, nseg)
            y = np.array([self.ws_foot(a) for a in x]) + np.linspace(dy0, dy1, nseg)
            P, n = self.on(x, y, 1.05 + (y - 1.1) * .5, (1, 1, 0))
            v, f = sweep(P + n * .010, [(-.003, -.008), (.003, -.008), (.0075, .001), (.0075, .005), (-.0075, .005), (-.0075, .001)], up=(0, -.45, .9), scale=np.concatenate([[.6], np.ones(nseg - 2), [.6]]))
            self.sw("wiper", "black", v, f)
            mid = nseg // 2
            piv, pn = self.on([px], [py], [1.02], (1, 1, 0))
            a, z_ = piv[0] + [0, 0, .012], P[mid] + n[mid] * .022
            t = np.linspace(0, 1, 6)[:, None]
            v, f = sweep(a * (1 - t) + z_ * t + np.array([0, 0, .010]) * np.sin(np.pi * t), [(-.007, -.003), (.007, -.003), (.007, .003), (-.007, .003)], up=(0, -.45, .9), scale=np.linspace(1.35, .7, 6))
            self.sw("wiper", "black", v, f)
            v, f = lathe([(0, .012), (.010, .011), (.013, .004), (.014, -.02)], 12)
            V = np.stack([v[:, 1], v[:, 2], v[:, 0]], 1) + piv[0]
            self.sw("wiper", "black", V, f if self.outward(V, f, piv[0] - [0, 0, .01]) else f[:, ::-1])
        # fin aerial
        if s.get("aerial"):
            y, h_ = s["aerial"]
            P, n = self.on([0], [y], [s["h"]], (1, 1, 0))

            def fin(Q):
                Q = Q - P[0]
                X, Y, Z = Q[..., 0], Q[..., 1], Q[..., 2]
                r = np.clip((Y + .085) / .15, 0, 1)
                top = h_ * r ** 1.4
                return smax(smax(np.abs(X) - (.018 * np.sqrt(np.clip(1 - Z / (h_ * 1.02), 0, 1)) + .002), (Z - top) * .7, .006), smax(Y - .065 - Z * .25, -Z - .03, .01), .006)
            v, f, n = iso(fin, P[0] - [.03, .1, .03], P[0] + [.03, .1, h_ + .01], .005, .0010)
            self.add("aerial", PAINT, v, f, n, np.zeros((len(v), 2)) + [.3, .8])
        # plates
        for y_, z_, tilt, sg in s["plates"]:
            if y_ is None:  # lies on the skin
                P, n = self.on([0], [-.02 if sg < 0 else s["l"]], [z_], (1, 0, 1))
                y_, tilt = float(P[0, 1]) + sg * .009, float(np.degrees(np.arctan2(n[0, 2], abs(n[0, 1]))))
            self.plate(y_, z_, tilt, sg, k.get("plate", "0HYS094"))
        if s.get("pipe"):
            x, y, z, r = s["pipe"]
            v, f = lathe([(r, 0), (r, .16), (r - .002, .163), (r - .004, .16), (r - .004, .02), (0, .02)], 20)
            V = np.stack([v[:, 1] * 0 + x + v[:, 0] * 0, y + v[:, 0], z + 0 * v[:, 0]], 1) + np.stack([v[:, 1], 0 * v[:, 0], v[:, 2]], 1)
            V_, F_, N_ = weld(*soft(V, f))
            c_ = np.array([x, 0, z])
            out = ((V_[F_].mean(1) - c_) * [1, 0, 1] * np.cross(V_[F_[:, 1]] - V_[F_[:, 0]], V_[F_[:, 2]] - V_[F_[:, 0]])).sum(1)
            if out[np.abs(out).argmax()] < 0:
                F_, N_ = F_[:, ::-1], -N_
            self.sw("pipe", "steel", V_, F_, N_)

    def rear(self):
        """what tells a real tail at 5 to 10 m besides lamps and plate: a third brake lamp over the back window, the rear wiper of a hatch,
        a strip over the plate with its lamps and the switch that opens the tailgate, red reflectors low on the bumper, side markers"""
        s, k = self.s, self.look
        if self.name in ("bus", "step", "sport"):
            return
        rng = np.random.default_rng(k.get("seed", 0) + 17)
        loc = lambda P, n: (lambda ex, en: (ex, en, np.cross(ex, en) / np.linalg.norm(np.cross(ex, en))))(np.array([1., 0, 0]), n / np.linalg.norm(n))

        def put(v, P, n):  # local x across, y out of the skin, z up the skin -> car
            ex, en, eu = loc(P, n)
            return P + v[:, :1] * ex + v[:, 1:2] * en + v[:, 2:] * eu, (ex, en, eu)

        def block(tag, sw, P, n, a, b_, c, out, mat=PARTS, col=None, mirror=False):
            v, f, nn = self.slab(a, b_, c)
            v = v + [0, out, 0]
            V, (ex, en, eu) = put(v, P, n)
            N = nn[:, :1] * ex + nn[:, 1:2] * en + nn[:, 2:] * eu
            self.sw(tag, sw, V, f, N, mat=mat, col=col, mirror=mirror)
        gk = next((q for q in (("tailgate", "glass"), ("backwin", "glass"), ("cabwin", "glass")) if q in self.raw), None)
        if gk is not None:
            g = self.raw[gk]
            mid = g.v[g.v[:, 0] < g.v[:, 0].min() + .05]  # the middle of the window; of the left one where two doors meet
            top, bot = mid[mid[:, 2].argmax()], mid[mid[:, 2].argmin()]
            nt = self.b.normal(top[None])[0]
            up = np.cross([1., 0, 0], nt / np.linalg.norm(nt))
            band = [self.raw[q] for q in ((gk[0], "gloss"), (gk[0], "frit")) if q in self.raw]
            room = .05
            if band:
                bv = np.concatenate([p.v for p in band])
                bv = bv[(bv[:, 0] < .05) & (bv[:, 2] > top[2])]
                if len(bv):
                    room = max(.025, float(((bv - top) @ up).max()))
            # third brake lamp: in the black band over the glass, or on the paint just above it
            P0 = top + up * min(room * .5, .035)
            lock = (1, 0, 1) if abs(nt[1]) > abs(nt[2]) else (1, 1, 0)
            P, n = self.on([0], [P0[1]], [P0[2]], lock)
            wt = float(g.v[g.v[:, 2] > top[2] - .05][:, 0].max())
            a = float(np.clip(wt * .42, .11, .24))
            block("chmsl", "gloss", P[0], n[0], a, .007, .0135, .002)
            block("chmsl", "redlens", P[0], n[0], a - .006, .0016, .0085, .0095, mat=self.lamp["brake"], col=(.7, .6, .6))
            # rear wiper of a hatch, parked along the foot of the glass
            if gk[0] == "tailgate" and self.name not in ("van", "pickup", "coupe"):
                nb = self.b.normal(bot[None])[0]
                ub = np.cross([1., 0, 0], nb / np.linalg.norm(nb))
                Q, qn = self.on([0], [(bot - ub * .035)[1]], [(bot - ub * .035)[2]], (1, 0, 1))
                piv, pn = Q[0], qn[0]
                wb = float(g.v[g.v[:, 2] < bot[2] + .06][:, 0].max())
                lb = float(np.clip(wb * .78, .22, .40))
                nseg = 11
                x = np.linspace(.05, .05 + lb, nseg)
                zb_ = bot + ub * .040
                B, bn = self.on(x, np.full(nseg, zb_[1]), np.full(nseg, zb_[2]), (1, 0, 1))
                v, f = sweep(B + bn * .011, [(-.003, -.007), (.003, -.007), (.0065, .001), (.0065, .004), (-.0065, .004), (-.0065, .001)], up=tuple(bn.mean(0)), scale=np.concatenate([[.6], np.ones(nseg - 2), [.6]]))
                self.sw("rwiper", "black", v, f)
                t = np.linspace(0, 1, 6)[:, None]
                a_, z_ = piv + pn * .012, B[nseg // 2] + bn[nseg // 2] * .020
                v, f = sweep(a_ * (1 - t) + z_ * t + pn * .008 * np.sin(np.pi * t), [(-.0065, -.003), (.0065, -.003), (.0065, .003), (-.0065, .003)], up=tuple(pn), scale=np.linspace(1.3, .7, 6))
                self.sw("rwiper", "black", v, f)
                v, f = lathe([(0, .018), (.011, .017), (.015, .008), (.016, -.01)], 12)
                ex, en, eu = loc(piv, pn)
                V = piv + v[:, :1] * en + v[:, 1:2] * ex + v[:, 2:] * eu
                self.sw("rwiper", "black", V, f if self.outward(V, f, piv - pn * .01) else f[:, ::-1])
        # over the plate: a strip with the plate lamps under its lip and the rubber switch of the tailgate
        back = [p for p in s["plates"] if p[3] > 0]
        if back and self.name not in ("van", "pickup"):
            y_, z_, tilt, sg = back[0]
            zt = z_ + .076 + .032
            ok = gk is None or gk[0] != "tailgate" or zt + .03 < bot[2] - .03
            if ok:
                P, n = self.on([0], [s["l"]], [zt], (1, 0, 1))
                if n[0][1] > .6:
                    fin = k.get("garnish", "chrome" if rng.random() < .3 else "gloss")
                    block("garnish", fin, P[0], n[0], .23, .008, .021, .004)
                    for x in (-.115, .115):
                        Pl = P[0] + [x, 0, 0]
                        v = np.array([(-.020, .006, -.0215), (.020, .006, -.0215), (.020, .0125, -.0215), (-.020, .0125, -.0215)])
                        V, (ex, en, eu) = put(v, Pl, n[0])
                        F = np.array([[0, 1, 2], [0, 2, 3]])
                        if (np.cross(V[1] - V[0], V[2] - V[0]) @ -eu) < 0:
                            F = F[:, ::-1]
                        self.sw("platelamp", "bulb", V, F, np.tile(-eu, (4, 1)), mat=self.lamp["head"], col=(.55, .56, .58))
                    block("garnish", "rubber", P[0] + [0, 0, -.022] , n[0], .035, .006, .006, .006)
        # red reflectors low on the rear bumper, side markers at the corners (red behind, amber in front)
        if ("bumper_r", "paint") in self.raw and self.name != "pickup":
            bv, bn_ = self.raw["bumper_r", "paint"].v, self.raw["bumper_r", "paint"].n
            face = bv[(bn_[:, 1] > .8)]
            if len(face) > 20:
                zr = float(np.percentile(face[:, 2], 30))
                xr = float(np.percentile(face[:, 0], 92)) - .06
                P, n = self.on([xr], [s["l"]], [zr], (1, 0, 1))
                if n[0][1] > .7:
                    block("reflector", "red", P[0], n[0], .045, .004, .011, .001, mirror=True)
            sidef = bv[(bn_[:, 0] > .85) & (bv[:, 2] > .35) & (bv[:, 2] < .75)]
            if len(sidef) > 20:
                ym = float(np.percentile(sidef[:, 1], 60))
                zm = float(np.median(sidef[:, 2]))
                P, n = self.on([s["w"]], [ym], [zm], (0, 1, 1))
                if n[0][0] > .8:
                    ex = np.array([0, -1., 0])
                    v, f, nn = self.slab(.030, .004, .009)
                    en = n[0] / np.linalg.norm(n[0]); eu = np.cross(ex, en); eu /= np.linalg.norm(eu)
                    V = P[0] + v[:, :1] * ex + (v[:, 1:2] + .001) * en + v[:, 2:] * eu
                    self.sw("marker", "red", V, f, nn[:, :1] * ex + nn[:, 1:2] * en + nn[:, 2:] * eu, mirror=True)
        if ("bumper_f", "paint") in self.raw:
            bv, bn_ = self.raw["bumper_f", "paint"].v, self.raw["bumper_f", "paint"].n
            sidef = bv[(bn_[:, 0] > .85) & (bv[:, 2] > .35) & (bv[:, 2] < .75)]
            if len(sidef) > 20:
                ym = float(np.percentile(sidef[:, 1], 35))
                zm = float(np.median(sidef[:, 2]))
                P, n = self.on([s["w"]], [ym], [zm], (0, 1, 1))
                if n[0][0] > .8:
                    ex = np.array([0, -1., 0])
                    v, f, nn = self.slab(.026, .004, .008)
                    en = n[0] / np.linalg.norm(n[0]); eu = np.cross(ex, en); eu /= np.linalg.norm(eu)
                    V = P[0] + v[:, :1] * ex + (v[:, 1:2] + .001) * en + v[:, 2:] * eu
                    self.sw("marker", "amber", V, f, nn[:, :1] * ex + nn[:, 1:2] * en + nn[:, 2:] * eu, mirror=True)

    def mirrors(self):
        s = self.s
        el = lambda a, c, m=12: np.stack([a * np.cos(t := np.linspace(0, 2 * np.pi, m + 1)[:-1]), c * np.sin(t)], 1)
        m = s["mirror"]
        c = np.array(m["at"], float)
        hx, hy, hz = m["size"]

        def shell(P):
            Q = P - c
            X, Y, Z = Q[..., 0], Q[..., 1], Q[..., 2]
            Y = Y + .16 * X + .9 * (X / hx) ** 2 * .012
            e = ((np.abs(X / hx)) ** 2.6 + np.abs((Y - hy * .3) / (hy * 1.3)) ** 2.4 + (np.abs((Z - .010 * X / hx) / hz)) ** 2.6) ** (1 / 2.5) - 1
            f_ = e * min(hx, hy, hz) * .9
            return smax(f_, Y - hy * .42, .008)
        lo, hi = c - [hx + .03, hy * 2 + .03, hz + .03], c + [hx + .03, hy + .06, hz + .03]
        v, f, n = iso(shell, lo, hi, .008, .0010, nw=.08)
        low = v[:, 2] - (c[2] - hz * .42)
        V, F, G, A, _ = split(v, f, low, [n])
        for ok, mat in ((G[F].mean(1) > 0, PAINT), (G[F].mean(1) <= 0, PARTS)):
            V_, F_, N_ = compact(V, F[ok], A[0])
            N_ = N_ / np.linalg.norm(N_, axis=1, keepdims=True)
            if mat == PAINT:
                for q in (np.array([1, 1, 1]), np.array([-1, 1, 1])):
                    self.add("mirror", PAINT, V_ * q, F_ if q[0] > 0 else F_[:, ::-1], N_ * q, np.zeros((len(V_), 2)) + [.3, .8])
            else:
                self.sw("mirror", "gloss", V_, F_, N_, mirror=True)
        # glass in the mirror
        oval = outline.rnd([(-hx * .82, -hz * .74, .03), (hx * .78, -hz * .70, .03), (hx * .80, hz * .72, .03), (-hx * .82, hz * .70, .03)])
        gv = np.stack([oval[:, 0], -.16 * oval[:, 0] + hy * .42 + .0012, oval[:, 1]], 1) + c
        gv = np.concatenate([[c + [0, hy * .42 + .0012, 0]], gv])
        j = np.arange(1, len(gv))
        gf = np.stack([np.zeros_like(j), j, np.roll(j, -1)], 1)
        if np.cross(gv[gf[0, 1]] - gv[0], gv[gf[0, 2]] - gv[0])[1] < 0:
            gf = gf[:, ::-1]
        gn = np.tile(np.array([.16, 1, 0]) / np.hypot(.16, 1), (len(gv), 1))
        self.sw("mirrorglass", "mirror", gv, gf, gn, mirror=True)
        foot = np.array(m["foot"], float)
        t = np.linspace(0, 1, 7)[:, None]
        path = foot * (1 - t) + (c + [-hx * .55, -.01, -hz * .55]) * t + np.array([0, 0, -.012]) * np.sin(np.pi * t)
        v, f = sweep(path, el(.034, .013), up=(0, 0, 1))
        self.sw("mirrorfoot", "gloss", v, f, mirror=True, deg=50)

    def outward(self, v, f, c):
        P = v[f]
        return (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (P.mean(1) - c)).sum() > 0

    def ws_foot(self, x):
        p = np.array(self.regs["windscreen"]["poly"])
        p = p[(p[:, 0] >= -.01) & (p[:, 1] < p[:, 1].mean())]
        o = np.argsort(p[:, 0])
        return float(np.interp(abs(x), p[o, 0], p[o, 1]))

    def plate(self, y, z, tilt, sg, text):
        """american plate, 305 x 152 mm, facing the front (sg -1) or the back (sg 1)"""
        W, H = .305, .152
        rows = [("plate_bot", 0, .034), ("chars", .034, .118), ("plate_top", .118, H)]
        c = np.array([0, y, z])
        V, F, N, Q = [], [], [], []

        def put(x0, x1, z0, z1, q):
            k = len(V) * 4
            P = np.array([(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], float) - [0, 0, H / 2]
            P[:, 0] *= -sg  # reads left to right for somebody looking at it
            P[:, 1] += sg * .0025
            V.append(rot(P, "x", tilt * sg) + c)
            F.append(np.array([[0, 1, 2], [0, 2, 3]]) + k)
            N.append(np.tile(rot(np.array([[0, sg, 0.]]), "x", tilt * sg), (4, 1)))
            Q.append(q)
        full = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
        for nm, a, b_ in rows:
            if nm != "chars":
                put(-W / 2, W / 2, a, b_, tex.uv(nm, full[:, 0], full[:, 1]))
        cw = .0375
        x = -cw * len(text) / 2
        put(-W / 2, x, .034, .118, tex.uv("plate_edge", full[:, 0] * .1, full[:, 1]))
        put(-x, W / 2, .034, .118, tex.uv("plate_edge", full[:, 0] * .1, full[:, 1]))
        ax, ay, aw, ah = tex.AREA["chars"]
        for ch in text:
            i = tex.CHARS.index(ch)
            u0, v0 = (i % 12) / 12, 1 - (i // 12 + 1) / 3
            put(x, x + cw, .034, .118, tex.uv("chars", u0 + full[:, 0] / 12, v0 + full[:, 1] / 3))
            x += cw
        V, F, N, Q = map(np.concatenate, (V, F, N, Q))
        P = V[F]
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * N[F[:, 0]]).sum() < 0:
            F = F[:, ::-1]
        self.add("plate", PARTS, V, F, N, Q)
        v, f, n = self.slab(W / 2 + .006, .004, H / 2 + .006)
        self.sw("plateframe", self.look.get("frame", "black"), rot(v, "x", tilt * sg) + c - [0, sg * .0022, 0], f, rot(n, "x", tilt * sg))

    # ---- what owners add -----------------------------------------------------------------------------------------------
    def rail_line(self, y, up):
        """points above the roof, left side"""
        b, s = self.b, self.s
        x = b.gp(y) - s["lean"] * .5 - s["lean2"] * .25 - .100
        P, n = self.on(x, y, s["h"], (1, 1, 0))
        P[:, 2] += up
        return P

    def sticker(self, i, u, z, w, back=True, tilt=0):
        """flat card on the tail (or nose): sheet cell i, u to the left, height z"""
        P, n = self.on([u], [self.s["l"] if back else 0], [z], (1, 0, 1))
        n = n[0]
        r = np.cross([0, 0, 1.], n)
        r /= np.linalg.norm(r)
        r, t = r * np.cos(np.radians(tilt)) + np.cross(n, r) * np.sin(np.radians(tilt)), None
        t = np.cross(n, r)
        q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
        V = P[0] + n * .0022 + (q[:, :1] * r + q[:, 1:] * t) * w / 2
        a = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
        uv = tex.uv("stick", (i % 4 + a[:, 0]) / 4, 1 - (i // 4 + 1 - a[:, 1]) / 4)
        F = np.array([[0, 1, 2], [0, 2, 3]])
        self.add("sticker", PARTS, V, F, np.tile(n, (4, 1)), uv)

    def extras(self):
        s, b, k = self.s, self.b, self.look
        el = lambda a, c, m=10: np.stack([a * np.cos(t := np.linspace(0, 2 * np.pi, m + 1)[:-1]), c * np.sin(t)], 1)
        y0, y1 = s.get("rails", (s["header"] + .25, min(s["l"] - .55, s["lay"]["roof"][0][0] - .10)))
        if k.get("shade"):  # sun shade behind the windscreen
            P = Polygon(self.regs["ws_glass"]["poly"]).buffer(-.03)
            self.layer(self.raw["windscreen", "glass"], "top", P, .055, np.array([0, .55, -.83]), "shade", err=.004, r=0, **(dict(area="foil", size=.62) if k["shade"] == "foil" else dict(sw=k["shade"])))
        if k.get("rails"):
            y = np.linspace(y0, y1, 13)
            t = np.linspace(0, 1, 13)
            P = self.rail_line(y, .012 + .032 * np.clip(np.sin(np.pi * t) * 5, 0, 1))
            v, f = sweep(P, el(.015, .011), scale=np.clip(.7 + 2 * np.sin(np.pi * t), 0, 1))
            self.sw("rails", k["rails"], v, f, mirror=True, deg=50)
            for q in (.36, .68):
                c = self.rail_line(np.array([y0 + (y1 - y0) * q]), .018)[0]
                v, f, n = iso(lambda P: rbox(P, c, (.014, .045, .022), .008), c - .06, c + .06, .009, .001)
                self.sw("rails", k["rails"], v, f, n, mirror=True)
        if k.get("bars") or k.get("box") or k.get("ladder"):
            yb = np.array([y0 + (y1 - y0) * .22, y0 + (y1 - y0) * (.72 if s["l"] < 5.5 else .85)])
            up = .075
            Z = 0
            for c in self.rail_line(yb, up):
                x = np.linspace(-c[0] - .02, c[0] + .02, 7)
                Z = max(Z, c[2] + .02 + s["roof_crown"] * c[0] ** 2 * .0)
                zc = max(c[2], self.on([0], [c[1]], [s["h"]], (1, 1, 0))[0][0, 2] + .035)
                Z = max(Z, zc + .012)
                v, f = sweep(np.stack([x, 0 * x + c[1], 0 * x + zc], 1), el(.032, .012, 12))
                self.sw("bars", k.get("bars", "black"), v, f, deg=50)
                g = np.array([c[0], c[1], (c[2] - up + zc) / 2])
                v, f, n = iso(lambda P: rbox(P, g, (.020, .050, (zc - c[2] + up) / 2 + .012), .010), g - [.04, .07, .12], g + [.04, .07, .12], .010, .0012)
                self.sw("bars", "black", v, f, n, mirror=True)
            if k.get("box"):
                c = np.array([.12, yb.mean() + .05, Z + .150])

                def hull(P):
                    Q = P - c
                    X, Y, z_ = Q[..., 0], Q[..., 1], Q[..., 2]
                    w = .40 - .10 * np.clip((-Y - .3) / .6, 0, 1) ** 2
                    h_ = .185 - .10 * np.clip((-Y - .2) / .7, 0, 1) ** 2
                    f = smax(smax(np.abs(X) - w, np.abs(Y) - .92, .16), smax(z_ - h_ + .10 * X ** 2, -z_ - .175, .05), .09)
                    return smax(f, .004 - np.sqrt((z_ + .055) ** 2 + (f * 3) ** 2), .004)
                v, f, n = iso(hull, c - [.45, .97, .22], c + [.45, .97, .22], .022, .0015)
                self.sw("box", k["box"], v, f, n)
            if k.get("ladder"):
                x0, z = -.30, Z + .040
                L = min(2.9, (yb[1] - yb[0]) + 1.0)
                ym = yb.mean()
                for x in (x0, x0 + .42):
                    v, f = sweep([(x, ym - L / 2, z), (x, ym + L / 2, z)], [(-.012, -.036), (.012, -.036), (.012, .036), (-.012, .036)])
                    self.sw("ladder", k["ladder"], v, f)
                for q in np.arange(ym - L / 2 + .15, ym + L / 2 - .05, .30):
                    v, f = sweep([(x0, q, z), (x0 + .42, q, z)], el(.014, .014, 6), up=(0, 0, 1))
                    self.sw("ladder", "alloy", v, f)
        if k.get("trim"):  # bright or black strip under the windows
            c = outline.curve(s["lay"]["belt"], 21)
            c = c[(c[:, 0] > s["lay"]["front_edge"][-1][0] + .12)]
            P, n = self.on(np.full(len(c), s["w"]), c[:, 0], c[:, 1] - .004, (0, 1, 1))
            v, f = sweep(P + n * .0015, [(-.0035, -.0065), (.0035, -.0055), (.0045, 0), (.0035, .0055), (-.0035, .0065)], up=(0, 0, 1))
            self.sw("belttrim", k["trim"], v, f, mirror=True, deg=60)
        for i, u, z, w, t in k.get("stickers", []):
            self.sticker(i, u, z, w, tilt=t)
        if k.get("livery"):
            import livery
            livery.put(self, k["livery"])

    def slab(self, a, b, c):
        s = np.array([[(x, y, z) for y, z in ((-b, -c), (b, -c), (b, c), (-b, c), (-b, -c))] for x in (-a, a)], float)
        v, f = quad(s)
        caps = np.array([(-a, -b, -c), (-a, b, -c), (-a, b, c), (-a, -b, c), (a, -b, -c), (a, b, -c), (a, b, c), (a, -b, c)], float)
        k = len(v)
        f = np.concatenate([f, np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]) + k])
        v = np.concatenate([v, caps])
        P = v[f]
        o = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * P.mean(1)).sum(1) < 0
        f[o] = f[o][:, ::-1]
        return weld(*soft(v, f))

    def build(self, h=.010):
        self.skin(self.s.get("grid", h), self.s.get("err", .0008))
        for step_ in ("inner", "underside", "wheels", "lamps", "grilles", "cabin", "bits", "rear", "extras") + (("driver",) if self.drive else ()):
            getattr(self, step_)()
        return self

    def painted(self):
        """a company's own paint: the slot is called after the colour, so the game does not give the car another one"""
        c = getattr(self, "fixed_paint", None)
        if c:
            self.out = [(t, f"paint_{c}" if m == PAINT else m, *r) for t, m, *r in self.out]

    def sides(self):
        """blinkers of the left and the right side get slots of their own"""
        out = []
        for tag, mat, v, f, n, uv, c in self.out:
            if mat == "blink":
                left = v[f][:, :, 0].mean(1) > 0
                for ok, m in ((left, "blink_l"), (~left, "blink_r")):
                    if ok.any():
                        V, F, N, Q, C = panels.compact(v, f[ok], n, uv, c)
                        out.append((tag, m, V, F, N, Q, C))
            else:
                out.append((tag, mat, v, f, n, uv, c))
        self.out = out

    def driver(self):
        """somebody at the wheel: seen through glass, mostly as a dark shape"""
        s, c, r = self.s, self.s["cabin"], np.random.default_rng(self.look.get("seed", 0) + 1)
        P0 = np.array(self.seats[0], float) + [0, .10, c.get("hips", .27)]  # hips, on the left seat
        lean = np.array([0, np.sin(np.radians(15)), np.cos(np.radians(15))])
        W, till = np.array(c["wheel"], float), np.radians(c.get("tilt", 24))
        room = 0  # the head stays clear of the roof lining
        for t in np.arange(.5, 1.2, .01):
            q = P0 + lean * t
            if self.b.f(q[None] * [1, 1, 1])[0] > -.055:
                break
            room = t
        k = float(np.clip((room - .02) / .80, .82, 1.04)) * r.uniform(.95, 1.0)
        neck, head = P0 + lean * .50 * k, P0 + lean * .50 * k + np.array([0, -.035, .15 * k])
        cap = lambda P, a, b, ra, rb: (lambda h: np.linalg.norm(P - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h))(np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1))
        ell = lambda P, o, q: (np.linalg.norm((P - o) / q, axis=-1) - 1) * min(q)
        e = rot(np.array([[0, 0, 1.]]), "x", np.degrees(till))[0]  # up in the plane of the steering wheel
        arms = []
        for sg in (1, -1):
            a = np.radians(r.uniform(5, 38))
            hand = W + np.array([sg * .182 * np.cos(a), .012, 0]) + e * .182 * np.sin(a)
            sh = P0 + lean * .43 * k + [sg * .185 * k, 0, 0]
            el = (sh + hand) / 2 + [sg * .055, .05, -.105]
            arms.append((sh, el, hand))

        def cloth(P):
            d = cap(P, P0 + [0, 0, .02], P0 + lean * .36 * k, .140 * k, .150 * k)
            d = smin(d, cap(P, P0 + lean * .42 * k + [-.13 * k, 0, 0], P0 + lean * .42 * k + [.13 * k, 0, 0], .085 * k, .085 * k), .07)
            for sh, el, hand in arms:
                d = smin(d, cap(P, sh, el, .056 * k, .046 * k), .04)
                U = hand - el
                d = smin(d, smax(cap(P, el, el + U * .66, .046 * k, .040 * k), (P - el) @ U / np.linalg.norm(U) - np.linalg.norm(U) * .62, .004), .02)  # down to the cuff
            for sg in (1, -1):
                d = smin(d, cap(P, P0 + [sg * .09, -.02, -.02], P0 + [sg * .13, -.42, .05], .085, .062), .05)
            return d

        at = lambda x, y, z: head + np.array([x, y, z]) * k
        rad = lambda *q: np.array(q) * k

        def skin_(P):
            M = P * [1, 1, 1]
            M[..., 0] = head[0] + np.abs(P[..., 0] - head[0])  # a face is the same on both sides
            d = smin(ell(P, at(0, .010, .012), rad(.073, .094, .100)), ell(P, at(0, -.030, -.050), rad(.052, .056, .056)), .05)
            d = smin(d, cap(P, neck - lean * .03, at(0, .034, -.05), .052 * k, .046 * k), .022)
            d = smin(d, ell(P, at(0, -.066, -.090), rad(.022, .020, .017)), .022)  # chin
            d = smin(d, ell(M, at(.037, -.052, -.020), rad(.024, .026, .024)), .028)  # cheekbones
            d = smin(d, ell(M, at(.027, -.070, .031), rad(.024, .012, .009)), .016)  # brows
            d = smax(d, -ell(M, at(.031, -.098, .010), rad(.018, .017, .012)), .014)  # sockets
            d = smin(d, ell(M, at(.031, -.0705, .010), rad(.0145, .0130, .0120)), .004)  # the eyes under their lids
            d = smin(d, cap(P, at(0, -.082, .020), at(0, -.102, -.016), .0060 * k, .0095 * k), .012)  # nose
            d = smin(d, ell(M, at(.0098, -.092, -.020), rad(.0075, .010, .0070)), .006)
            d = smin(d, ell(P, at(0, -.0835, -.0465), rad(.021, .0100, .0060)), .005)  # lips
            d = smin(d, ell(P, at(0, -.0820, -.0580), rad(.019, .0105, .0070)), .005)
            ear = smax(ell(M, at(.077, .016, -.006), rad(.0085, .020, .031)), -ell(M, at(.087, .010, -.002), rad(.0075, .011, .017)), .004)
            return smin(d, ear, .007)

        def fist(el, hand):
            """a hand round the rim: four fingers that go round it from outside, the thumb on its face, the back of the hand towards the arm"""
            R = hand - W
            R = R / np.linalg.norm(R)
            N = np.cross(np.array([1., 0, 0]), e)
            N = N if N[1] > 0 else -N  # towards the driver
            T = np.cross(N, R)
            T = T if T[2] > 0 else -T
            back = el - hand
            back = back / np.linalg.norm(back)
            C = W + R * c.get("wheel_r", .178)
            wrist = C + back * .098 + R * .016

            def fn(P):
                Q = P - C
                t, x, y = Q @ T, Q @ R, Q @ N
                phi = (np.arctan2(y, x) - np.radians(50)) % (2 * np.pi)  # 0 = the knuckles, falling = round the outside and the front
                over = np.clip(2 * np.pi - phi, 0, np.radians(235))
                phi = np.radians(50) - over
                rr = .0265
                px, py = rr * np.cos(phi), rr * np.sin(phi)
                g, d = (x - px) ** 2 + (y - py) ** 2, 9.0
                for i in range(4):
                    d = smin(d, np.sqrt(g + (t - (i * .0185 - .030)) ** 2) - (.0100 - .0012 * (over / np.radians(235)) - .0008 * (i == 0)), .0025)
                kn = C + R * rr * np.cos(np.radians(50)) + N * rr * np.sin(np.radians(50))
                for q, a_, b_ in ((T * .026, .0125, .0150), (T * .009, .0130, .0155), (-T * .009, .0130, .0155), (-T * .026, .0118, .0150)):
                    d = smin(d, cap(P, kn + q, kn + (wrist - kn) * .72 + q * .72, a_, b_), .010)
                d = smin(d, cap(P, kn + (wrist - kn) * .6, wrist + back * .05, .0255, .0265), .022)
                d = smin(d, cap(P, wrist + back * .04, hand + (el - hand) * .52, .0262, .0300 * k), .012)  # up into the sleeve
                root = kn + (wrist - kn) * .55 + T * .026
                mid = C + N * .030 + T * .044 - R * .004
                d = smin(d, cap(P, root, mid, .0150, .0118), .012)  # thumb
                return smin(d, cap(P, mid, C + N * .0265 + T * .066 - R * .012, .0112, .0092), .004)
            return fn, C
        hair_ = r.integers(4)

        own = np.random.default_rng(self.look.get("seed", 0) + 501)  # what came later, so that the rest of the car stays as it was
        crown = np.array([0, .50, .87])  # where the hair starts from, seen from the middle of the head

        def hair(P, hair_=hair_, crop=False):
            """crop: the short hair that shows under a cap"""
            o = at(0, .016, .014)
            Q = (P - o) / k
            comb = .0011 * np.sin(Q[..., 0] * 95 + Q[..., 2] * 60 + 2 * np.sin(Q[..., 1] * 45)) + .0009 * np.sin(Q[..., 1] * 120 - Q[..., 2] * 75 + 2 * np.sin(Q[..., 0] * 60))
            d = ell(P, o, rad(.0775, .0960, .105) if crop else rad(.082, .099, .110)) - (comb * k * (.4 if crop else 1) if hair_ < 3 else 0)
            temple = np.clip((np.abs(Q[..., 0]) - .030) / .035, 0, 1) * np.clip((Q[..., 2] + .025) / .04, 0, 1)
            front = (.021 + .021 * temple) * k + (P[..., 1] - o[1]) + .95 * np.clip(P[..., 2] - o[2] - .012, -.2, .2) + (.006 * np.sin(Q[..., 0] * 70) * np.sin(Q[..., 0] * 23 + 1) if hair_ < 3 else 0)
            if hair_ in (0, 2):  # down in front of the ear
                front = np.maximum(front, np.minimum(np.minimum(.010 - np.abs(Q[..., 1] + .031), Q[..., 2] + .034), (np.abs(Q[..., 0]) - .05)) * k)
            if hair_ < 3:  # thin along its edges, or it sits on the head like a helmet
                d = smax(d + (.0030 if crop else .0075) * k * np.clip(1 - front / .020, 0, 1) ** 1.5 + (.009 * k * np.clip(1 - (P[..., 2] - o[2] + .085) / .05, 0, 1) if hair_ != 1 else 0), -front, .006)
            else:
                d = smax(d, -(P[..., 2] - o[2] - .035), .01)
            if hair_ in (0, 2):  # clear of the ears
                d = smax(d, -ell(P, at(0, .014, -.016), rad(.2, .020, .034)), .006)
            if hair_ == 1:  # long
                d = smin(d, cap(P, o + [0, .03, -.02], o + [0, .055, -.20], .078 * k, .055 * k) - comb * 2 * k, .05)
            if hair_ == 3:  # a cap with its peak
                B = rot(P, "x", 12, o + [0, -.09, .045])
                B = np.stack([B[..., 0], B[..., 1], B[..., 2] + 3.6 * (B[..., 0] - o[0]) ** 2 - .006], -1)  # bent down at the sides
                x_ = np.abs(B[..., 0] - o[0]) / .068
                d = np.minimum(d, smax(rbox(B, o + [0, -.115, .045], (.066, .058, .0046), .0045), B[..., 1] * -1 + (o[1] - .172 + .052 * x_ ** 2.6), .004))
                d = smin(d, ell(P, o + [0, -.002, .108 * k], (.006, .006, .004)), .003)  # the button on top
            if crop:
                d = smax(d, P[..., 2] - o[2] - .045 * k, .002)
            return smax(d, -(P[..., 2] - o[2] + (.30 if hair_ == 1 else .085)), .02)

        crop = lambda P: hair(P, 0, True)

        def strands(v, f, n, col):
            """the sheet's strands laid from the crown down, four times round the head"""
            o = at(0, .016, .014)
            up = crown / np.linalg.norm(crown)
            fw = np.array([0, -up[2], up[1]])
            fa = lambda V: (V[:, 0] - o[0], (V - o) @ fw, (V - o) @ up)

            def way(V):
                a, b, h = fa(V)
                return np.where(h > 0, .095 * np.arctan2(np.hypot(a, b), h), .095 * np.pi / 2 - h) / .17
            A = [n]
            for g in (lambda V: fa(V)[0], lambda V: fa(V)[1], lambda V: way(V) - 1, lambda V: way(V) - 2):
                v, f, _, A, _ = split(v, f, g(v), A)
            c, P, N = v[f].mean(1), v[f].reshape(-1, 3), A[0][f].reshape(-1, 3)
            a, b, _ = fa(c)
            a0 = np.repeat(np.floor(np.arctan2(b, a) / (np.pi / 2)), 3) * np.pi / 2
            a, b, _ = fa(P)
            u = ((np.arctan2(b, a) - a0 + np.pi) % (2 * np.pi) - np.pi) / (np.pi / 2)
            u = np.where(np.hypot(a, b) < 1e-4, .5, u)
            q = tex.uv("hair", u, 1 - (way(P) - np.repeat(np.floor(way(c)), 3)))
            P, F, N, q = weld(P, np.arange(len(P)).reshape(-1, 3), N, q)
            self.add("driver", PARTS, P, F, N / np.linalg.norm(N, axis=1, keepdims=True), q, col(P))

        # what is worn round the neck: 0 a shirt's collar, 1 a round knitted band, 2 a hood that lies on the back
        worn, stubble = int(own.choice(3, p=(.45, .35, .20))), hair_ != 1 and own.random() < .55
        axis = at(0, .034, -.05) - (neck - lean * .03)
        axis = axis / np.linalg.norm(axis)

        def collar(P):
            Q = P - (neck - lean * .03)
            h = Q @ axis
            R = Q - h[..., None] * axis
            ro = np.linalg.norm(R, axis=-1)
            fr = np.clip(-R[..., 1] / np.maximum(ro, 1e-6), -1, 1)  # 1 in front
            seg = lambda a, b, w: (lambda t: np.hypot(ro - a[0] - t * (b[0] - a[0]), h - a[1] - t * (b[1] - a[1])) - w)(np.clip(((ro - a[0]) * (b[0] - a[0]) + (h - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2), 0, 1))
            if worn == 0:
                tip = np.clip((fr - .55) / .4, 0, 1)
                d = np.minimum(seg((.067 * k, .012), (.0605 * k, .066 - .014 * tip), .0021), seg((.0620 * k, .067 - .014 * tip), (.085 * k + .008 * tip, .030 - .030 * tip), .0024))
                return smax(d, np.where(R[..., 1] < 0, (.003 + .40 * np.maximum(h - .020, 0)) - np.abs(R[..., 0]), -1), .002)
            if worn == 1:
                return seg((.069 * k, .026 - .016 * np.clip(fr, 0, 1)), (.0625 * k, .046 - .018 * np.clip(fr, 0, 1)), .0050)
            back = np.clip(.5 - fr * .75, 0, 1)
            return seg((.080 * k + .018 * back, .020 - .010 * np.clip(fr, 0, 1)), (.068 * k + .014 * back, .046 + .014 * back - .02 * np.clip(fr, 0, 1)), .0085 + .012 * back)

        dark_hair = np.array([(.012, .010, .009), (.03, .018, .011), (.06, .04, .022)][int(own.integers(3))])

        def skin_col(V):
            """not one colour: warmer where the blood is near, darker under the brows and the chin, a shadow of beard, the scalp shows through at the edge of the hair"""
            Q = (V - head) / k
            x, y, z = np.abs(Q[:, 0]), Q[:, 1], Q[:, 2]
            blob = lambda a, b, c, s: np.exp(-(((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / s ** 2))
            warm = np.clip(.7 * blob(.045, -.075, -.022, .020) + .9 * blob(0, -.104, -.014, .013) + .8 * blob(.080, .016, -.006, .024), 0, 1)[:, None]
            c = tone * (1 + warm * [.10, -.10, -.12])
            dim = .42 * blob(.031, -.080, .013, .013) + .55 * blob(.0065, -.098, -.0245, .0045) + .5 * blob(.079, .012, -.004, .010) + .35 * np.clip((-.105 - z) / .02, 0, 1) * np.clip((y + .075) / .02, 0, 1)
            c = c * (1 - np.clip(dim, 0, .8))[:, None]
            if stubble:
                m = np.clip((-.032 - z) / .022, 0, 1) * np.clip((z + .125) / .015, 0, 1) * np.clip((.022 - y) / .02, 0, 1) * np.clip(1 - 1.0 * blob(.0, -.085, -.050, .016), 0, 1)
                c = c * (1 - .42 * m[:, None]) + dark * .20 * m[:, None]
            if hair_ < 3:
                edge = np.exp(-np.maximum(hair(V), 0) / (.007 * k))
                edge = edge[:, None]
                return c * (1 - .72 * edge) + dark * .62 * edge
            return c

        def hair_col(V):
            s_ = np.clip((skin_(V) / k - .0006) / (.0030 if hair_ == 3 else .0060), 0, 1)[:, None]  # thin at its edge
            return (dark_hair if hair_ == 3 else dark) * 1.15 * (.45 + .55 * s_) + tone * .30 * (1 - s_)
        pick = lambda a: np.array(a[int(r.integers(len(a)))])
        shirt = pick([(.05, .06, .09), (.02, .02, .022), (.10, .10, .11), (.16, .04, .04), (.05, .09, .06), (.30, .29, .27), (.04, .08, .18), (.24, .16, .09)]) if not self.look.get("shirt") else np.array(self.look["shirt"])
        tone = pick([(.52, .33, .24), (.42, .25, .17), (.30, .17, .105), (.16, .085, .05), (.09, .048, .03), (.48, .30, .20)])
        dark = pick([(.012, .010, .009), (.03, .018, .011), (.10, .065, .035), (.16, .15, .14)]) if hair_ < 3 else pick([(.02, .025, .04), (.02, .02, .02), (.12, .02, .02)])
        if hair_ < 3 and tone.sum() < .5 and dark[0] > dark[2] * 2:
            dark = np.array([.014, .011, .010])
        lo, hi = P0 - [.36, .75, .22], P0 + [.36, .42, 1.0]
        def face():
            """eyes, brows and mouth, laid on the skin"""
            def on(x, z):
                a, b = np.full(len(x), head[1] - .16), np.full(len(x), head[1])
                for _ in range(18):
                    m = (a + b) / 2
                    out = skin_(np.stack([x, m, z], 1)) > 0
                    a, b = np.where(out, m, a), np.where(out, b, m)
                return a
            t = np.linspace(0, 2 * np.pi, 13)[:-1]
            lid = tone * .55
            for x0, z0, a, b, tilt, col, up in ((.0300, .0106, .0155, .0062, 0, lid, .0006), (.0300, .0092, .0122, .0031, 0, (.34, .315, .295), .0010), (.0297, .0098, .0052, .0036, 0, (.014, .011, .010), .0014),
                                               (.0310, .0290, .0185, .0030, -.12, (dark if hair_ < 3 else dark_hair) * .8 + tone * .12, .0008), (0, -.0530, .0230, .0058, 0, tone * [.80, .50, .48], .0010), (0, -.0530, .0215, .0010, 0, tone * .25, .0016)):
                for sg in (1, -1) if x0 else (1,):
                    x, z = a * np.cos(t), b * np.sin(t)
                    x, z = head[0] + sg * (x0 + x) * k, head[2] + (z0 + z + tilt * x) * k
                    v = np.stack([x, on(x, z) - up, z], 1)
                    c_ = v.mean(0)
                    c_[1] = on(c_[:1], c_[2:])[0] - up
                    V, F = np.concatenate([[c_], v]), np.array([[0, i, i % 12 + 1] for i in range(1, 13)])
                    if np.cross(V[F[0, 1]] - V[0], V[F[0, 2]] - V[0])[1] > 0:
                        F = F[:, ::-1]
                    self.sw("face", "white", V, F, np.tile([sg * x0 * 6, -1, .1], (13, 1)) / np.hypot(1, x0 * 6), col=np.tile(np.asarray(col) / .69, (13, 1)))
        trim = shirt * (1.18 if worn == 0 else .82 if worn == 1 else 1.0)
        for fn, col, h, e_ in ((cloth, shirt, .018, .0040), (skin_, skin_col, .0055, .0007), (hair, hair_col if hair_ < 3 else dark, .0060 if hair_ < 3 else .0036, .0010 if hair_ < 3 else .0007), *([(crop, hair_col, .0050, .0008)] if hair_ == 3 else []), (collar, trim, .0026 if worn < 2 else .007, .0007 if worn < 2 else .0014)):
            q = (hi, lo) if fn is cloth else (neck + [.14, .16, .10], neck - [.14, .14, .09]) if fn is collar else (at(.13, .15, .16), at(-.13, -.22, -.32 if fn is hair else -.20))
            v, f, n = iso(fn, q[1], q[0], h, e_, nw=.03)
            if fn is skin_:
                face()
            if fn is crop or fn is hair and hair_ < 3:
                strands(v, f, n, lambda V: hair_col(V) / .69)
            else:
                self.sw("driver", "white", v, f, n, col=(col(v) if callable(col) else np.tile(col, (len(v), 1))) / .69)  # that swatch gives back 69 %
        for _, el, hand in arms:
            fn, C = fist(el, hand)
            q = np.minimum(C, C + (el - hand) * .55) - .07, np.maximum(C, C + (el - hand) * .55) + .07
            v, f, n = iso(fn, *q, .0038, .0006, nw=.03)
            self.sw("driver", "white", v, f, n, col=np.tile(tone / .69, (len(v), 1)))

    def far(self, level, mid=False):
        """level 1: about 8 k triangles, no edges or lamp insides; level 2: about 1 k, two materials.
        mid: between the two, made like level 1 but for 45 m and more: 3 to 4 k triangles, two materials, the panes dark and closed, so nothing inside"""
        s, b, k = self.s, self.b, self.look
        near, self.out = self.out, []
        m = np.array([-1, 1, 1])
        if level == 1:
            for (pn, fin), p, q in [(k, p, np.ones(3)) for k, p in self.raw.items()] + [(k, p, m) for k, p in self.right.items()]:
                if mid and pn == "bed":  # the ribs of the floor hold on to every triangle: a plain open box
                    (x, y0, z0), (x1, y1, z1) = p.v.min(0), p.v.max(0)
                    c = lambda x, y, z: (x, y, z)
                    quads = [((c(0, y0, z0), c(x1, y0, z0), c(x1, y1, z0), c(0, y1, z0)), (0, 0, 1)), ((c(x1, y0, z0), c(x1, y0, z1), c(x1, y1, z1), c(x1, y1, z0)), (-1, 0, 0)),
                             ((c(0, y0, z0), c(0, y0, z1), c(x1, y0, z1), c(x1, y0, z0)), (0, 1, 0)), ((c(0, y1, z0), c(x1, y1, z0), c(x1, y1, z1), c(0, y1, z1)), (0, -1, 0))]
                    v, n = np.array([a for a, _ in quads], float).reshape(-1, 3), np.repeat(np.array([b_ for _, b_ in quads], float), 4, 0)
                    f = np.concatenate([[[4 * a, 4 * a + 1, 4 * a + 2], [4 * a, 4 * a + 2, 4 * a + 3]] for a in range(4)])
                    turn = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * n[f[:, 0]]).sum(1) < 0
                    f[turn] = f[turn][:, ::-1]
                    self.sw(pn, "black", v * q, f if q[0] > 0 else f[:, ::-1], n * q)
                    continue
                v, f, n = simplify(*(self.seam(p.v, p.f, p.n) if fin == "paint" else (p.v, p.f, p.n)), *(((.007, 0, .30) if fin == "paint" else (.010, 0, .03)) if mid else (.004, 0, 1) if fin == "paint" else (.003, 0, .05)))
                if mid and not len(f):
                    continue
                p0 = v - n * min(skin.DEPTH.get(fin, 0), .003)
                F, N = (f if q[0] > 0 else f[:, ::-1]), n * q
                P = p0 * q
                if fin == "paint":
                    self.add(pn, PAINT, P, F, N, np.stack([P[:, 1] / 4 + .1, np.minimum(P[:, 2] / 1.6, .985)], 1), self.paint_col(P, N))
                elif fin == "glass":
                    self.sw(pn, "gloss", P, F, N) if mid else self.add(pn, self.pane(pn), P, F, N, np.zeros((len(P), 2)) + .5)
                elif fin == "cover_red":
                    if q[0] > 0:
                        a = np.array(s["lamps"]["rear_dir"], float) / np.linalg.norm(s["lamps"]["rear_dir"])
                        P_, W, view = Polygon(self.regs["lamp_r"]["poly"]), self.lens_white(), self.regs["lamp_r"]["view"]
                        red = P_.buffer(-.010).difference(W)
                        lens = [(red, "redlens", self.lamp["tail"], None)]
                        if hasattr(self, "far_lens"):
                            lens = self.far_lens(P_, red)
                        elif self.drive:
                            core, bl = red.intersection(P_.buffer(-.028)), self.blinker(red.intersection(P_.buffer(-.028)))
                            lens = [(red.difference(core), "redlens", "tail", None), (core.difference(bl), "redlens", "brake", None), (bl, "redlens", "blink", None)]
                        for poly, name_, mat_, col_ in ((P_.buffer(.01).difference(P_.buffer(-.010)), "gloss", PARTS, None), *lens, (W, "bulb", self.lamp["reverse"], (.55, .50, .50))):
                            self.layer(p, view, poly, 0, a, pn, sw=name_, mat=mat_, err=.012 if mid else .004, r=0, col=col_, fine=0)
                elif fin == "cover":  # as bright as the inside of the near lamp looks through its cover
                    bright = "bezel2" in s["lamps"] or self.name == "sport"
                    self.sw(pn, "bucket" if bright else "gunmetal", P - N * .012, F, N, col=((.60,) * 3 if self.name == "sport" else (.95,) * 3) if bright else (1.0,) * 3)
                else:
                    self.sw(pn, {"gloss": "gloss", "frit": "gloss", "chrome": "chrome"}.get(fin, "black"), P, F, N, col=(.9, .9, .9) if fin == "chrome" else None)
            for nm in s["grilles"]:
                p = self.holes[nm]
                v, f, n = simplify(p.v, p.f, p.n, .02 if mid else .006)
                self.sw(nm, "dark", v - n * .03, f, n, mirror=True)
            raw, reg = self.raw["lamp_f", "cover"], self.regs["lamp_f"]
            d = np.array(s["lamps"]["front_dir"], float)
            d /= np.linalg.norm(d)
            for u, z, r, dep, lens in s["lamps"]["bowls"]:
                c_ = self.at(raw, reg["view"], u, z) + d * .006
                if lens == "amber":
                    self.turned(*lathe([(r, 0), (0, .004)], 8), c_, -d, "headlamp", "amber", None, None, self.lamp["blink"], col=(.6,) * 3)
                    continue
                self.turned(*lathe([(r, 0), (r * .5, -.004)], 6 if mid else 10), c_, -d, "headlamp", "chrome", None, None, PARTS)
                self.turned(*lathe([(r * .55, 0), (0, .004)], 5 if mid else 8), c_ - d * .003, -d, "headlamp", "bulb", None, None, self.lamp["head"], col=(.62,) * 3)
            if s["lamps"]["drl"]:
                self.layer(raw, reg["view"], LineString(s["lamps"]["drl"]).buffer(.006), .004, d, "drl", "bulb", mat=self.lamp["head"], err=.012 if mid else .004, r=0, col=(.30, .31, .33))
        else:
            v, f = surf.mesh(b, .05)
            g = np.full(len(v), 9.0)
            for nm, r in self.regs.items():
                if r.get("fin") in ("glass", "gloss", "cover", "cover_red", "frit", "trim") or nm in ("grille", "intake"):
                    g = np.minimum(g, panels.region(r, v))
            arch = np.minimum(panels.region(self.regs["arch_f"], v), panels.region(self.regs["arch_r"], v))
            v, f, G, A, _ = split(v, f, arch, [g])
            f = f[G[f].mean(1) > 0]
            v, f, G, _, _ = split(v, f, A[0])
            for ok, mat in ((G[f].mean(1) > 0, PAINT), (G[f].mean(1) <= 0, PARTS)):
                V, F = compact(v, f[ok])
                V, F, N = simplify(*(self.seam(V, F, b.normal(V)) if mat == PAINT else (V, F, b.normal(V))), .02, (600 if self.name == "bus" else 240) if mat == PAINT else 110, nw=.05)
                for q in (np.ones(3), m):
                    P, F_, N_ = V * q, F if q[0] > 0 else F[:, ::-1], N * q
                    if mat == PAINT:
                        self.add("skin", PAINT, P, F_, N_, np.stack([P[:, 1] / 4 + .1, np.minimum(P[:, 2] / 1.6, .985)], 1), self.paint_col(P, N_))
                    else:
                        c = P[F_].mean(1)
                        red = panels.region(self.regs["lamp_r"], np.abs(c) * [1, 0, 0] + c * [0, 1, 1]) < 0
                        self.sw("dark", "gloss", P, F_[~red] if not self.drive else F_[~red & ~(panels.region(self.regs["lamp_f"], np.abs(c) * [1, 0, 0] + c * [0, 1, 1]) < 0)], N_)
                        if self.drive:  # lamps that far away are small, but they are what shows of a car at night
                            front = panels.region(self.regs["lamp_f"], np.abs(c) * [1, 0, 0] + c * [0, 1, 1]) < 0
                            lo = c[:, 2] < (c[red][:, 2].mean() if red.any() else 0)
                            self.sw("dark", "red", P, F_[red & lo], N_, mat="brake")
                            self.sw("dark", "red", P, F_[red & ~lo], N_, mat="tail")
                            self.sw("dark", "bulb", P, F_[front & ~red], N_, mat="head", col=(.3, .31, .33))
                            continue
                        self.sw("dark", "red", P, F_[red], N_)
        # what is taken over from the near model, thinned out
        err = {1: dict(handle=.004, driver=.012, seat=.02, bench=.03, dash=.03, tub=.05, liner=.02, lining=.03, mirror=.004, mirrorfoot=.006, well=0, under=0, intake=.01, grille=.01, plate=0, wheel=.012, mirrorglass=.003, roof_light=.004, seats=.012, seatpads=.02, poles=.008, steps=.02, strips=0, arm=.006, unit=.012, unit_grille=0, rack=.006, louvre=.01, shade=0, rails=.006, bars=.006, box=.012, ladder=.01, sticker=0), 2: dict(under=0, roof_light=.015, unit=.04, strips=0, shade=.02, box=.05, ladder=.03)}[level]
        if mid:
            err = dict(liner=.035, well=.03, grille=.015, vent=.02, mirror=.012, mirrorfoot=.02, under=0, plate=0, roof_light=.012, unit=.02, unit_grille=0, strips=0, arm=.006, rack=.02, louvre=.03, rails=.015, bars=.015, box=.02, ladder=.02, shade=0)
        err.update(s.get("keep", {}).get("mid" if mid else level, {}))
        for tag, mat, v, f, n, uv, c in near:
            t0 = tag.split(".")[0]
            if t0 not in err:
                continue
            if mid and t0 == "shade":  # onto the closed pane
                v = v + np.array([0, -.55, .83]) * .070
            if t0 == "liner":  # the dark behind the gaps: further in than anything this coarse can stray, or it shows in every recess
                v = v - n * .012
                v[:, 1] = np.minimum(v[:, 1], s["l"] - s.get("back_in", 0))
            if err[t0] > 0:
                q = np.concatenate([uv, c], 1)
                _, i, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
                F = inv.ravel()[f]
                F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
                V, F, N, Q = v[i], F, n[i], q[i]
                if len(F) > (12 if mid else 40):
                    idx = np.concatenate([N, Q], 1)
                    V, F, idx = self.thin(V, F, idx, err[t0])
                    N, Q = idx[:, :3], idx[:, 3:]
                if t0 in ("seat", "bench", "dash", "tub"):  # one flat colour is enough from here
                    Q = np.concatenate([tex.swatch({"seat": "grey", "bench": "grey"}.get(t0, "black"), len(V)), Q[:, 2:]], 1)
                self.add(tag, mat, V, F, N, Q[:, :2], Q[:, 2:])
            else:
                self.add(tag, mat, v, f, n, uv, c)
        if self.drive and level == 1 and not mid:
            body, self.out = self.out, []
            self.far_wheels(level, [(-1, np.zeros(3))])
            self.wheel_far, self.out = self.out, body
        elif mid:
            self.mid_wheels()
        else:
            self.far_wheels(level)
        out, self.out = self.out, near
        return out

    def thin(self, v, f, a, err):
        import ctypes
        idx = np.ascontiguousarray(f, np.uint32).ravel()
        dst = np.zeros(len(idx), np.uint32)
        P, N = np.ascontiguousarray(v, np.float32), np.ascontiguousarray(a[:, :3], np.float32)
        ext = float((v.max(0) - v.min(0)).max())
        w = np.full(3, .01 / ext, np.float32)
        _u, _f = panels._u, panels._f
        k = panels._simp(dst.ctypes.data_as(_u), idx.ctypes.data_as(_u), len(idx), P.ctypes.data_as(_f), len(P), 12, N.ctypes.data_as(_f), 12, w.ctypes.data_as(_f), 3, None, 0, err / ext, 8, None)
        return compact(v, dst[:k].reshape(-1, 3).astype(np.int64), a) if k else (v[:0], f[:0], a[:0])

    def mid_wheels(self):
        """a tyre with 14 corners and a flat face: spokes and the dark between them as wide as they are on the real rim"""
        s, k = self.s, self.look
        R, w, r0, d = s["wheel_r"], s["wheel_w"], s.get("rim_r", .2), parts.RIMS[k.get("rim", "split5")]
        tv, tf, tn = weld(*soft(*lathe([(r0 - .012, w / 2 - .010), (R - .024, w / 2), (R - .004, w / 2 - .028), (R - .004, -w / 2), (0, -w / 2)], 14), 50))
        P = tv[tf]
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (P.mean(1) * [0, 1, 1])).sum() < 0:
            tf, tn = tf[:, ::-1], -tn
        n = {14: 7, 15: 5, 12: 6}.get(d["n"], d["n"])
        open_ = .22 if "disc" in d else 1 - np.clip(d["n"] * (2 if d["pair"][1] else 1) * 2 * (d["w"][0] + d["w"][1]) / 2 / (2 * np.pi * r0 * .6), .25, .8)  # share of the face one looks through
        x, faces = w / 2 - .020, {True: [], False: []}
        pt = lambda r, a, dx=0: (x - dx, r * np.cos(a), r * np.sin(a))
        for i in range(n):
            a0, a1, a2 = (2 * np.pi * (i + t) / n for t in (0, 1 - open_, 1))
            for solid, a, b in ((True, a0, a1), (False, a1, a2)):
                faces[solid].append((pt(0, 0, .012), pt(r0 * .86, a), pt(r0 * .86, b)))
                faces[True].append((pt(r0 * .86, a), pt(r0, a), pt(r0, b))); faces[True].append((pt(r0 * .86, a), pt(r0, b), pt(r0 * .86, b)))
        X = lambda y: float(self.b.wp(y)) + s["flare"] - .012 - w / 2 - .004 - s.get("wheel_in", 0)
        for y in (s["axle_f"], s["axle_r"]):
            for sg in (1, -1):
                q, C = np.array([sg, 1, 1]), np.array([sg * X(y), y, R - .012])
                fl = lambda f: f if sg > 0 else f[:, ::-1]
                self.sw("tyre", "grey", np.maximum(tv * q + C, [-9, -9, 0]), fl(tf), tn * q, col=RUBBER)
                for solid, t in faces.items():
                    v = np.array(t).reshape(-1, 3)
                    f = np.arange(len(v)).reshape(-1, 3)
                    f = f if np.cross(v[1] - v[0], v[2] - v[0])[0] > 0 else f[:, ::-1]
                    self.sw("rim", k.get("rim_finish", "silverpaint") if solid else "dark", v * q + C, fl(f), (np.array([1, 0, 0]) + .45 * v * [0, 1, 1] / np.maximum(np.hypot(v[:, 1:2], v[:, 2:]), .01)) / np.hypot(1, .45) * q, col=(.80,) * 3 if solid else None)

    def far_wheels(self, level, places=None):
        s, k = self.s, self.look
        R, w, r0 = s["wheel_r"], s["wheel_w"], s.get("rim_r", .2)
        seg = 24 if level == 1 else 10
        prof = [(r0, w / 2 - .012), (R - .03, w / 2), (R - .004, w / 2 - .025), (R - .004, -w / 2 + .025), (R - .03, -w / 2), (r0, -w / 2 + .01), (0, -w / 2 + .01)] if level == 1 else [(r0, w / 2 - .01), (R, w / 2 - .01), (R, -w / 2)]
        tv, tf, tn = weld(*soft(*lathe(prof, seg), 50))
        P = tv[tf]
        c_ = P.mean(1)
        if (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (c_ * [0, 1, 1])).sum() < 0:
            tf, tn = tf[:, ::-1], -tn
        rimsw = k.get("rim_finish", "silverpaint")
        rv, rf, rn = parts.rim(k.get("rim", "split5"), r0, w - .01, .004, 420) if level == 1 else (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)))
        dv, df = lathe([(r0, w / 2 - (.05 if level == 1 else .015)), (0, w / 2 - (.05 if level == 1 else .02))], 16 if level == 1 else 8)
        dv, df, dn = weld(*soft(dv, df))
        if np.cross(dv[df[:, 1]] - dv[df[:, 0]], dv[df[:, 2]] - dv[df[:, 0]])[:, 0].sum() < 0:
            df, dn = df[:, ::-1], -dn
        o = w / 2 - .008
        lv_, lf_, ln_ = weld(*soft(*lathe([(r0 - .015, o - .020), (r0 - .011, o), (r0 + .002, o - .002)], 24), 50))
        if np.cross(lv_[lf_[:, 1]] - lv_[lf_[:, 0]], lv_[lf_[:, 2]] - lv_[lf_[:, 0]])[:, 0].sum() < 0:
            lf_, ln_ = lf_[:, ::-1], -ln_
        X = lambda y: float(self.b.wp(y)) + s["flare"] - .012 - w / 2 - .004 - s.get("wheel_in", 0)
        low = 0 if places is None else -9
        for sg, C in places or [(sg, np.array([sg * X(y), y, R - .012])) for y in (s["axle_f"], s["axle_r"]) for sg in (1, -1)]:
            q = np.array([sg, 1, 1])
            T = lambda v: np.maximum(v * q + C, [-9, -9, low])
            fl = lambda f: f if sg > 0 else f[:, ::-1]
            self.sw("tyre", "grey", T(tv), fl(tf), tn * q, col=RUBBER)
            if len(rf):
                self.sw("rim", rimsw, T(rv), fl(rf), rn * q)
                if "disc" not in parts.RIMS[k.get("rim", "split5")]:  # the lip round the spokes
                    self.sw("rim", rimsw, T(lv_), fl(lf_), ln_ * q)
            self.sw("disc", "dark" if level == 1 else "steel", T(dv), fl(df), dn * q)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("body"); ap.add_argument("out"); ap.add_argument("--h", type=float, default=.010); ap.add_argument("--look", default="{}"); ap.add_argument("--drive", action="store_true"); ap.add_argument("--mid", action="store_true", help="only LOD1 and the middle form, <out>.l1.npz and <out>.m.npz")
    a = ap.parse_args()
    import bus, livery, sport, step as walk_in
    kind = {"bus": bus.Bus, "step": walk_in.Step, "sport": sport.Sport}.get(a.body, Car)
    c = kind(a.body, json.loads(a.look), a.drive).build(a.h)
    stem = str(Path(a.out).with_suffix(""))
    info = dict(body=a.body, length=c.s["l"], look=c.look)
    apart = {"wheel": "steer", "driver": "driver", "face": "driver"} if hasattr(c, "helm_") and a.drive else {"driver": "driver", "face": "driver"} if a.drive else {}  # things of their own near by: the game turns one and leaves the other out (traffic seats people of its own)
    near, lods = c.out, {}
    W, till = np.array(c.s["cabin"]["wheel"], float), c.s["cabin"].get("tilt", 24)
    put = lambda o: (*o[:2], rot(o[2], "x", till) + W, o[3], rot(o[4], "x", till), *o[5:]) if o[0] == "wheel" and "wheel" in apart else o
    for end in [e for e in ("steer", "driver") if e in apart.values()] if not a.mid else ():
        c.out = [o for o in near if apart.get(o[0]) == end]
        print(end, sum(n for n, _ in c.save(f"{stem}.{end}.npz").values()))
    c.out = near = [put(o) for o in near]
    if apart and not a.mid and hasattr(c, "helm_"):
        import doors
        for end, (out, hinge) in doors.part(c).items():
            near, c.out = c.out, [o if o[1] != "blink" else (o[0], "blink_l" if hinge[0] > 0 else "blink_r", *o[2:]) for o in out]
            print(end, sum(n for n, _ in c.save(f"{stem}.{end}.npz").values()))
            info.setdefault("doors", []).append([*hinge])
            c.out = near
    for lv in (1, "mid") if a.mid else (0, 1, "mid", 2):
        c.out = c.far(1, mid=True) if lv == "mid" else c.far(lv) if lv else [o for o in near if o[0] not in apart]
        livery.stick(c, lv)
        if a.drive:
            c.sides()
        c.painted()
        i2 = lods[lv] = c.save(f"{stem}{'.m' if lv == 'mid' else f'.l{lv}' if lv else ''}.npz")
        print("level", lv, sum(n for n, _ in i2.values()), {k: n for k, (n, _) in sorted(i2.items(), key=lambda t: -t[1][0])})
        c.out = near
    if a.drive and not a.mid and hasattr(c, "brake"):  # the coupe: brakes about their hubs, needles for the two big dials
        for side, out in c.brake.items():
            c.out = out
            print(f"brake_{side}", sum(n for n, _ in c.save(f"{stem}.brake_{side}.npz").values()))
        for i in (1, 2):
            c.out = []
            c.needle(c.dials[i][3])
            print(f"needle{i}", sum(n for n, _ in c.save(f"{stem}.needle{i}.npz").values()))
        info.update(dials=c.dials)
    if a.drive:
        for w, end in ((c.wheel_far, "wheel.l1"),) if a.mid else ((c.wheel, "wheel"), (c.wheel_far, "wheel.l1")):
            c.out = w
            print(end, sum(n for n, _ in c.save(f"{stem}.{end}.npz").values()))
        if a.mid:
            raise SystemExit
        if hasattr(c, "helm_"):
            info.update(helm=[*c.s["cabin"]["wheel"]], tilt=till)
        info.update(hubs=c.hubs, radius=c.s["wheel_r"], axles=[c.s["axle_f"], c.s["axle_r"]])
    Path(a.out).with_suffix(".json").write_text(json.dumps(info))
    for k, (n, m) in sorted(lods[0].items(), key=lambda t: -t[1][0]):
        print(f"{k:12s}{m:12s}{n:7d}")
    print("triangles", sum(n for n, _ in lods[0].values()))
