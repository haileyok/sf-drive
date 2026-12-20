"""A walk-in delivery van: riveted aluminium sheets, stub nose, sliding cab doors, roll-up door and step at the back, a driver high up behind two flat panes.
The companies are made up. python build.py step <out.npz> --look '{...}' [--drive]"""
import numpy as np
from parts import iso, lathe, rbox, rot, sweep
from surf import smin
import build, bus, livery
from step_body import BOX, DOOR, FLOOR, HEAD, L, ROLL, SEAMS, W

T, B = livery.line, livery.band


def snow(u, v, r, col):
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    out = []
    for a in np.radians(np.arange(6) * 60 + 30):
        d, e = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        out.append(LineString([(u, v), tuple(np.array([u, v]) + d * r)]))
        for k in (.45, .70):
            for sg in (1, -1):
                out.append(LineString([tuple(np.array([u, v]) + d * r * k), tuple(np.array([u, v]) + d * r * (k + .22) + e * sg * r * .22)]))
    return unary_union(out).buffer(r * .055, cap_style="flat"), col


# paint, the side (u from the middle of the box, v from 1.80 m up), the cab door, the back, the front above the windscreen
SCHEMES = dict(
    parcel=dict(paint="1c2b44", side=[B(-9, -.80, 9, -.62, "#e8892b"), B(-9, -.60, 9, -.575, "#f2ead6"), T("ArchivoBlack", "BAYLINE", .62, 0, .02, "#f2ead6", width=3.7, slant=.16), T("Oswald", "PARCEL  ·  SAME DAY, BOTH SIDES OF THE BAY", .115, 0, -.27, "#e8892b", width=3.6, track=.05),
                                    T("Oswald", "BAYLINEPARCEL.EXAMPLE", .10, 2.0, -.76, "#1c2b44", "r")],
                door=[T("Oswald", "No. 1163", .075, 0, .10, "#f2ead6"), T("Oswald", "GVW 14 500", .035, 0, .02, "#f2ead6", track=.08)],
                back=[T("ArchivoBlack", "BAYLINE", .17, 0, 2.60, "#f2ead6", slant=.16)], roll=[T("ArchivoBlack", "BAYLINE", .20, 0, 1.66, "#f2ead6", slant=.16), T("Oswald", "PARDON THE DOUBLE PARKING.", .075, 0, 1.44, "#e8892b", width=1.3, track=.05), T("Oswald", "BACK IN A MINUTE.", .075, 0, 1.33, "#e8892b", track=.05)],
                front=[T("ArchivoBlack", "BAYLINE", .13, 0, 2.56, "#f2ead6", slant=.16)]),
    ice=dict(paint="dfe5e6", side=[livery.wave(-2.35, 2.35, -.70, .26, .045, 1.15, "#2c7fa8"), livery.wave(-2.35, 2.35, -.50, .035, .045, 1.15, "#8cc4d6"), snow(-1.80, .24, .30, "#2c7fa8"), snow(1.86, .06, .18, "#8cc4d6"), T("Lobster", "Pelican Ice", .46, .10, .10, "#153a5c", width=3.0), T("Oswald", "BLOCK  ·  CUBE  ·  CRUSHED", .105, .10, -.16, "#2c7fa8", track=.18),
                                  T("Oswald", "415 555 0129", .13, .10, -.755, "#f3f6f5", track=.05)],
             door=[T("Lobster", "Pelican", .10, 0, .10, "#153a5c"), T("Oswald", "PIER 33½  ·  SINCE 1951", .035, 0, .02, "#2c7fa8", track=.05)],
             back=[T("Lobster", "Pelican Ice", .15, 0, 2.60, "#153a5c")], roll=[snow(0, 1.95, .24, "#2c7fa8"), T("Oswald", "KEEP COLD.", .16, 0, 1.42, "#153a5c", track=.05), T("Oswald", "DRIVE SLOW, IT CLINKS.", .070, 0, 1.24, "#2c7fa8", track=.05)],
             front=[T("Lobster", "Pelican Ice", .13, 0, 2.56, "#153a5c")]),
)


class Step(build.Car):
    tubes = bus.Bus.tubes

    def cabin(self):
        ao = lambda P: np.repeat(np.clip(.45 + (P[:, 2:3] - .8) * .6, .4, 1), 3, 1)

        def block(tag, sw, x0, x1, y0, y1, z0, z1, col=None):
            v, f, n = self.slab((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
            self.sw(tag, sw, v + [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], f, n, col=col)
        x, y, z = self.s["cabin"]["front"]
        self.seats = [(x, y, z)]
        sv, sf, sn = iso(lambda P: smin(rbox(rot(P, "x", 6), (0, 0, .10), (.24, .25, .07), .05), rbox(rot(P, "x", 12, (0, .2, .1)), (0, .25, .42), (.22, .055, .32), .05), .03), (-.27, -.28, 0), (.27, .46, .82), .018, .005, nw=.05)
        self.tiled("seats", "cloth", .32, sv + [x, y, z - .10], sf, sn, col=(.42, .42, .44))
        self.tubes("steps", "black", [(x, y, FLOOR), (x, y, z)], .06, 10)
        # folded seat of the helper
        v, f, n = iso(lambda P: rbox(P, (-.62, 2.24, 1.42), (.21, .05, .24), .03), (-.86, 2.15, 1.15), (-.38, 2.33, 1.70), .02, .003, nw=.05)
        self.tiled("seats", "cloth", .32, v, f, n, col=(.42, .42, .44))
        dv, df, dn = iso(lambda P: smin(rbox(P, (0, .86, 1.36), (1.00, .17, .085), .05), rbox(rot(P, "x", -20, (x, 1.0, 1.36)), (x, 1.0, 1.36), (.30, .10, .13), .05), .05), (-1.05, .62, 1.2), (1.05, 1.2, 1.56), .022, .004, nw=.05)
        self.tiled("dash", "grain", .16, dv, df, dn, col=(.8, .8, .8))
        block("dash", "black", -.27, .27, .72, 1.42, FLOOR - .05, 1.24, (1.4, 1.4, 1.4))  # over the engine
        block("tub", "undercoat", -1.02, 1.02, .62, BOX, FLOOR - .05, FLOOR)
        block("tub", "beige", -1.04, 1.04, BOX - .02, BOX, FLOOR, 2.80, (.62, .62, .62))
        block("tub", "dark", -.36, .36, BOX - .026, BOX - .02, FLOOR + .03, 2.62)  # the way through to the back
        wx, wy, wz = self.s["cabin"]["wheel"]
        a, e = np.linspace(0, 2 * np.pi, 29), np.linspace(0, 2 * np.pi, 8)[:-1]
        rv, rf = sweep(np.stack([.205 * np.cos(a), 0 * a, .205 * np.sin(a)], 1), np.stack([.015 * np.cos(e), .015 * np.sin(e)], 1), up=(0, 1, 0), caps=False)
        t = self.s["cabin"]["tilt"]
        self.sw("wheel", "black", rot(rv, "x", t) + [wx, wy, wz], rf)
        hv, hf, hn = iso(lambda P: smin(smin(rbox(P, (0, 0, 0), (.065, .03, .065), .025), rbox(P, (0, 0, 0), (.20, .012, .018), .01), .02), rbox(P, (0, -.16, 0), (.035, .16, .035), .03), .03), (-.22, -.34, -.09), (.22, .05, .09), .012, .002)
        self.sw("wheel", "black", rot(hv, "x", t) + [wx, wy, wz], hf, rot(hn, "x", t))
        # parcels on the dash and a clipboard, as they always are
        for cx, cy, h, w, tone in ((-.45, .86, .10, .15, (.95, .78, .55)), (-.72, .88, .06, .10, (.80, .62, .42))):
            block("dash", "tan", cx - w, cx + w, cy - .09, cy + .09, 1.445, 1.445 + h, tone)

    def bar(self, tag, sw, y0, y1, z, h, out, col=None, mat=None):
        """an extrusion running along the box, left and right"""
        t = np.linspace(y0, y1, max(2, int((y1 - y0) / .35)))
        P, _ = self.on(np.full(len(t), W), t, np.full(len(t), z), (0, 1, 1))
        for sg in (1, -1):
            v, f = sweep(P * [sg, 1, 1], [(-.004, -h / 2), (out * .8, -h / 2), (out, -h * .28), (out, h * .28), (out * .8, h / 2), (-.004, h / 2)] if sg < 0 else [(.004, -h / 2), (.004, h / 2), (-out * .8, h / 2), (-out, h * .28), (-out, -h * .28), (-out * .8, -h / 2)])
            c = v[f].mean(1) - [sg * (W - .1), 0, z]
            if (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * c).sum() < 0:
                f = f[:, ::-1]
            if mat:
                V, F, N = build.weld(*build.soft(v, f))
                self.add(tag, mat, V, F, N, np.stack([V[:, 1] / 4 % 1, np.full(len(V), .6)], 1), col)
            else:
                self.sw(tag, sw, v, f, col=col)

    def rivets(self, P, n, r=.0068, h=.0034):
        """a low cone with round normals: at a centimetre nobody sees that it isn't a dome"""
        a = np.linspace(0, 2 * np.pi, 7)[:-1]
        u = np.cross(n, [0, 1., .01])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(n, u)
        ring = P[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None])
        rn = (ring - P[:, None]) / r * .85 + n[:, None] * .53
        V = np.concatenate([(P + n * h)[:, None], ring - n[:, None] * .0005], 1).reshape(-1, 3)
        N = np.concatenate([n[:, None], rn], 1).reshape(-1, 3)
        j = np.arange(6)
        F = (np.stack([0 * j, j + 1, (j + 1) % 6 + 1], 1)[None] + 7 * np.arange(len(P))[:, None, None]).reshape(-1, 3)
        k = (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * N[F[:, 0]]).sum(1) < 0
        F[k] = F[k][:, ::-1]
        self.add("rivet", build.PAINT, V, F, N, np.stack([V[:, 1] / 4 % 1, np.full(len(V), .6)], 1))

    def marker(self, at, n, sw, mat, r=.026, high=.020):
        v, f = lathe([(0, high), (r * .62, high * .78), (r * .95, high * .25), (r, 0)], 8)
        n = np.asarray(n, float) / np.linalg.norm(n)
        u = np.cross(n, [0, .02, 1.] if abs(n[2]) < .9 else [1., 0, 0])
        u /= np.linalg.norm(u)
        R = np.stack([n, u, np.cross(n, u)])
        V = v @ R + at
        if (np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]) * (V[f].mean(1) - at + n * .01)).sum() < 0:
            f = f[:, ::-1]
        self.sw("marker", sw, V, f, mat=mat, deg=80)

    def bits(self):
        for y_, z_, tilt, sg in self.s["plates"]:
            P, n = self.on([0], [-.06 if sg < 0 else L], [z_], (1, 0, 1))
            self.plate(float(P[0, 1]) + sg * .012, z_, float(np.degrees(np.arctan2(n[0, 2], abs(n[0, 1])))), sg, self.look.get("plate", "0HYS094"))
        lamp = self.lamp
        # mirrors: a tall flat one and a round one below it, on a bent tube
        for sg in (1, -1):
            c = np.array([sg * 1.42, .60, 1.93])
            P, _ = self.on([W, W], [.98, .98], [2.36, 1.44], (0, 1, 1))
            m = np.array([sg, 1, 1])
            self.tubes("arm", "black", [P[0] * m, [sg * 1.22, .74, 2.35], [c[0], c[1] + .03, 2.30], [c[0], c[1] + .03, 1.50], [sg * 1.22, .74, 1.45], P[1] * m], .011, 8)
            v, f, n = iso(lambda Q: rbox(Q, c + [0, 0, .06], (.092, .030, .185), .022), c - [.12, .05, .15], c + [.12, .05, .27], .012, .0010, nw=.03)
            self.sw("mirror", "gloss", v, f, n)
            q = c + [0, .005, -.23]
            v, f, n = iso(lambda Q: np.maximum(np.hypot(Q[..., 0] - q[0], Q[..., 2] - q[2]) - .082, np.abs(Q[..., 1] - q[1]) - .016) - .004, q - .1, q + .1, .010, .0010, nw=.03)
            self.sw("mirror", "gloss", v, f, n)
            g = c + [0, .0305, .06]
            v, f = build.quad(np.array([[g + [x, 0, z] for z in (-.170, .170)] for x in (-.078, .078)]))
            f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] > 0 else f[:, ::-1]
            self.sw("mirrorglass", "mirror", v, f, np.tile([0, 1., 0], (4, 1)))
            a = np.linspace(0, 2 * np.pi, 17)[:-1]
            rim = np.stack([.070 * np.cos(a), 0 * a, .070 * np.sin(a)], 1)
            v = np.concatenate([[[0, .010, 0]], rim]) + q + [0, .0205, 0]
            j = np.arange(16)
            f = np.stack([0 * j, (j + 1) % 16 + 1, j + 1], 1)
            nn = np.concatenate([[[0, 1., 0]], rim * 4 + [0, .95, 0]])
            f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] > 0 else f[:, ::-1]
            self.sw("mirrorglass", "mirror", v, f, nn / np.linalg.norm(nn, axis=1, keepdims=True))
        # wipers
        for x0, x1, px in ((.92, .16, .58), (-.10, -.86, -.44)):
            t = np.linspace(0, 1, 9)
            P, n = self.on(x0 + (x1 - x0) * t, np.zeros(9) + .5, 1.525 + .02 * np.sin(np.pi * t), (1, 0, 1))
            v, f = sweep(P + n * .012, [(-.004, -.010), (.004, -.010), (.010, .004), (-.010, .004)], up=(0, -1, 0))
            self.sw("wiper", "black", v, f)
            q, m = self.on([px], [.4], [1.415], (1, 0, 1))
            self.tubes("wiper", "black", [q[0] - m[0] * .01, q[0] + m[0] * .03, P[4] + n[4] * .025], .007, 6)
        alloy = "alloy"
        self.bar("rail", alloy, BOX - .02, L - .03, .945, .060, .014)
        self.bar("rail", alloy, BOX - .02, L - .03, 2.685, .050, .010)
        self.bar("rail", "black", BOX - .02, self.s["axle_r"] - self.s["arch_r"] - .05, .505, .070, .022)
        self.bar("rail", "black", self.s["axle_r"] + self.s["arch_r"] + .05, L - .03, .505, .070, .022)
        self.bar("rail", alloy, DOOR[0] - .06, DOOR[1] + .80, HEAD + .035, .050, .030)  # the door runs on this
        for y in (1.62, 2.18):
            self.bar("rail", "black", y - .03, y + .03, HEAD + .012, .075, .038)
        # rows of rivets
        H = np.arange(1.02, 2.66, .078)
        rows = [(np.full(len(H), y), H) for y in [BOX + .025, L - .075]] + [(np.full(len(H), y + d), H) for y in SEAMS for d in (.022,)]
        Y = np.arange(BOX + .06, L - .08, .078)
        rows += [(Y, np.full(len(Y), z)) for z in (.985, 2.645)]
        Y2 = Y[np.abs(Y - self.s["axle_r"]) > self.s["arch_r"] + .04]
        rows += [(Y2, np.full(len(Y2), .575))]
        y, z = (np.concatenate(q) for q in zip(*rows))
        P, n = self.on(np.full(len(y), W), y, z, (0, 1, 1))
        for sg in (1, -1):
            self.rivets(P * [sg, 1, 1], n * [sg, 1, 1])
        # the back: rivets round the door, step, grab handles, latch
        w, z0, z1 = ROLL
        X, Z = np.arange(-1.0, 1.01, .085), np.arange(z0, z1 + .1, .085)
        x = np.concatenate([X, np.full(len(Z), w + .05), np.full(len(Z), -w - .05)])
        z = np.concatenate([np.full(len(X), 2.80), Z, Z])
        P, n = self.on(x, np.full(len(x), L), z, (1, 0, 1))
        self.rivets(P, n)
        self.sw("rack", "steel", *self.at_(self.slab(.98, .13, .022), (0, L + .115, .520)))
        self.sw("rack", "black", *self.at_(self.slab(1.0, .012, .045), (0, L + .245, .505)))
        for x in (-.62, .62):
            self.sw("rack", "black", *self.at_(self.slab(.03, .14, .035), (x, L + .10, .465)))
        for sg in (1, -1):
            self.tubes("rack", alloy, [(sg * .955, L - .01, 1.30), (sg * .955, L + .055, 1.33), (sg * .955, L + .055, 1.86), (sg * .955, L - .01, 1.89)], .012, 8)
            self.sw("under", "rubber", *self.at_(self.slab(.13, .006, .17), (sg * .97, self.s["axle_r"] + .53, .30)))
        self.sw("rack", "steel", *self.at_(self.slab(.075, .012, .035), (0, L - .035, z0 + .11)))
        self.tubes("rack", "black", [(-.05, L - .028, z0 + .11), (-.05, L + .0, z0 + .11), (.05, L + .0, z0 + .11), (.05, L - .028, z0 + .11)], .007, 6)
        # grab bar and latch of the cab doors
        for sg in (1, -1):
            P, _ = self.on([W, W], [2.375, 2.375], [1.12, 1.74], (0, 1, 1))
            m, o = np.array([sg, 1, 1]), np.array([sg * .050, 0, 0])
            self.tubes("rack", alloy, [P[0] * m, P[0] * m + o, P[1] * m + o, P[1] * m], .012, 8)
            P, _ = self.on([W], [DOOR[1] - .07], [1.13], (0, 1, 1))
            self.sw("rack", "black", *self.at_(self.slab(.012, .022, .085), P[0] * m + [sg * .008, 0, 0]))
        # little lamps along the edge of the roof, seen from far at night
        for x in (-.88, -.17, 0, .17, .88):
            P, n = self.on([x], [.8], [2.80], (1, 0, 1))
            self.marker(P[0], n[0], "amber", lamp["head"])
            P, n = self.on([x], [L], [2.875], (1, 0, 1))
            self.marker(P[0], n[0] * [0, 1, 0], "red", lamp["tail"])
        for y, z, sw, mt in ((.30, .70, "amber", lamp["head"]), (L - .16, .70, "red", lamp["tail"])):
            P, n = self.on([W], [y], [z], (0, 1, 1))
            for sg in (1, -1):
                self.marker(P[0] * [sg, 1, 1], n[0] * [sg, 1, 1], sw, mt, .030, .012)
        # vent on the roof
        P, _ = self.on([0], [4.6], [3.0], (1, 1, 0))
        c = P[0] + [0, 0, .03]
        v, f, n = iso(lambda Q: rbox(Q, c, (.22, .22, .055), .03), c - .27, c + .27, .02, .002, nw=.04)
        self.add("roofvent", build.PAINT, v, f, n, np.stack([v[:, 1] / 4 % 1, np.full(len(v), .97)], 1), (.92, .92, .92))

    def at_(self, s, c):
        return s[0] + np.asarray(c, float), s[1], s[2]

    def extras(self):
        k = SCHEMES[self.look.get("livery", "parcel")]
        self.fixed_paint = k["paint"]
        for right in (False, True):
            livery.lay(self, [(g.intersection(livery.box(-(L - BOX) / 2 + .04, -9, (L - BOX) / 2 - .04, 9)), c) for g, c in livery.flat_(k["side"])], "side", ((BOX + L) / 2, 1.80), right)
            livery.lay(self, k["door"], "side", ((DOOR[0] + DOOR[1]) / 2, .90), right)
        livery.lay(self, k["back"] + k["roll"], "tail", (0, 0))
        livery.lay(self, k["front"], "nose", (0, 0))
