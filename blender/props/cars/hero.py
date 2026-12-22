"""What only the car one drives has, because the camera is five metres behind it all the time: wheels, brakes, lamps and cabin with everything
one could point at. Mixed into sport.Sport. In the wheel's own axes x points outward, the middle of the wheel is the origin."""
import numpy as np
from shapely.geometry import Polygon
from parts import iso, lathe, rbox, rot, soft, sweep, weld
from surf import smax, smin
from build import PARTS

TAU = 2 * np.pi
SPLIT = .158  # where each spoke parts in two
ARMS = [((.046, .0155), (SPLIT, .0310)), ((SPLIT - .012, .0302), (.262, .0265)), ((SPLIT - .012, .0302), (.262, .1010))]  # half a fifth of the wheel, seen flat: (along, across)


def facing(v, f, n, axis=0, sign=1):
    """turn the triangles so that they look along `axis`"""
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, axis].sum()
    return v, f if c * sign > 0 else f[:, ::-1], n if n[f[:, 0]][:, axis].sum() * sign > 0 else -n


def inward(v, f, n, sign=-1):
    """the same for something turned about the x axis: towards it (-1) or away from it"""
    P = v[f]
    c = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (P.mean(1) * [0, 1, 1])).sum()
    return (v, f, n) if c * sign > 0 else (v, f[:, ::-1], -n)


class Wheels:
    # ---- the forged rim -------------------------------------------------------------------------------------------
    def face(self, r, r0, w):
        """how far out the spokes' face lies"""
        u = np.clip((r - .040) / (r0 - .052), 0, 1)
        return w / 2 - .016 - .040 * (1 - u) ** 2.1 + .003 * np.sin(u * np.pi)

    def rim(self, r0, w):
        """cut from the flat outline of one spoke: a turned face, a bevel, and sides that lean out towards the back"""
        from shapely import delaunay_triangles
        from shapely.geometry import LineString, MultiPoint, Point
        from shapely.ops import unary_union
        parts_ = []
        for k, ((u0, v0), (u1, v1)) in enumerate(ARMS):
            t = np.linspace(0, 1, 12)
            hw = (.0090 - .0024 * t) if k == 0 else (.0064 - .0007 * t + .0035 * np.clip(t - .75, 0, 1) / .25)
            parts_ += [Point(u0 + (u1 - u0) * a, v0 + (v1 - v0) * a).buffer(h, 24) for a, h in zip(t, hw)]
            for a, b, g, h in zip(t, t[1:], hw, hw[1:]):
                parts_.append(unary_union([Point(u0 + (u1 - u0) * a, v0 + (v1 - v0) * a).buffer(g, 24), Point(u0 + (u1 - u0) * b, v0 + (v1 - v0) * b).buffer(h, 24)]).convex_hull)
        Y = unary_union(parts_).buffer(.004, 16).buffer(-.008, 16).buffer(.004, 16)  # round where it forks
        Y = Y.intersection(Point(0, 0).buffer(r0 - .0125, 90)).simplify(.00005)
        c = np.array(Y.exterior.coords)[::-1][:-1] if Y.exterior.is_ccw is False else np.array(Y.exterior.coords)[:-1]
        L = LineString(np.vstack([c, c[:1]]))
        n = int(L.length / .0062)
        p = np.array([L.interpolate(i / n, True).coords[0] for i in range(n)])
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        m = np.stack([t[:, 1], -t[:, 0]], 1)  # out of the outline
        z = lambda q: self.face(np.hypot(q[:, 0], q[:, 1]), r0, w)
        q0, q1, q2 = p - m * .0016, p, p + m * .0050
        r = np.hypot(p[:, 0], p[:, 1])
        thick = .036 - .016 * np.clip((r - .06) / (r0 - .07), 0, 1)
        P0, P1, P2 = (np.column_stack([x, q]) for x, q in ((z(q0), q0), (z(q1) - .0014, q1), (z(q2) - thick, q2)))
        poly = Polygon(q0)
        tri = [np.array(g.exterior.coords)[:3] for g in delaunay_triangles(MultiPoint(q0)).geoms if poly.contains(g.centroid)]
        assert abs(sum(Polygon(g).area for g in tri) / poly.area - 1) < .01
        near = {tuple(np.round(a, 6)): i for i, a in enumerate(q0)}
        F0 = np.array([[near[tuple(np.round(a, 6))] for a in g] for g in tri])
        e = 1e-4
        slope = (self.face(r + e, r0, w) - self.face(r - e, r0, w)) / (2 * e)
        N0 = np.column_stack([np.ones(n), -slope * p[:, 0] / r, -slope * p[:, 1] / r])
        N0 += np.column_stack([np.zeros(n), m]) * .10  # the bit is never quite flat: lets the light run over it
        i, k = np.arange(n), np.roll(np.arange(n), -1)
        strip = np.concatenate([np.stack([i, i + n, k + n], 1), np.stack([i, k + n, k], 1)])
        N1, N2 = np.column_stack([np.full(n, .72), m * .70]), np.column_stack([np.full(n, .12), m])
        V, F, N, C = [], [], [], []
        for v, f, nn, col in ((P0, F0, N0, 1.0), (np.vstack([P0, P1]), strip, np.vstack([N1, N1]), .92), (np.vstack([P1, P2]), strip, np.vstack([N2, N2]), None)):
            c = np.full(len(v), col) if col else np.concatenate([np.full(n, .17), np.full(n, .09)])
            v, f, nn = facing(v, f, nn / np.linalg.norm(nn, axis=1, keepdims=True)) if f is F0 else (v, f, nn / np.linalg.norm(nn, axis=1, keepdims=True))
            if f is not F0 and (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * nn[f].mean(1)).sum() < 0:
                f = f[:, ::-1]
            for sg in (1, -1):
                s_ = np.array([1, 1, sg])
                for j in range(5):
                    F.append((f if sg > 0 else f[:, ::-1]) + sum(map(len, V)))
                    V.append(rot(v * s_, "x", 72 * j)); N.append(rot(nn * s_, "x", 72 * j)); C.append(c)
        self.rim_cols = np.concatenate(C)[:, None] * np.array([1, 1, 1.01])
        return np.concatenate(V), np.concatenate(F), np.concatenate(N)

    def rim_col(self, v, n, w):
        """a diamond-cut face, everything beside and behind it in dark enamel"""
        return self.rim_cols

    def barrel_col(self, v):
        return np.where(v[:, :1] > self.s["wheel_w"] / 2 - .017, .9, .10 + .10 * np.clip((v[:, :1] + .06) / .14, 0, 1)) * np.ones(3)

    def boss(self, put, nor):
        """the pad under the spokes, cap and bolts"""
        r0, w = self.s["rim_r"], self.s["wheel_w"]
        r = np.linspace(.028, .078, 6)
        v, f = lathe([(b, float(self.face(b, r0, w)) - .0095) for b in r] + [(.0815, float(self.face(.078, r0, w)) - .0125), (.083, float(self.face(.078, r0, w)) - .034)], 45)
        v, f, n = facing(*weld(*soft(v, f, 40)))
        self.sw("lug", self.look.get("rim_finish", "silverpaint"), put(v), f, nor(n), col=(.17, .17, .175))
        z = float(self.face(np.array(.0), r0, w))
        v, f = lathe([(0, .0035), (.012, .0032), (.0225, .0018), (.0235, .0002), (.0250, .0002), (.0262, .0022), (.0305, .0014), (.0325, -.0015), (.0325, -.012)], 40)
        v, f, n = facing(*weld(*soft(v + [z - .0035, 0, 0], f, 30)))
        rr = np.hypot(v[:, 1], v[:, 2])[:, None]
        self.sw("lug", "gunmetal", put(v), f, nor(n), col=np.where((rr > .0232) & (rr < .0256), .25, np.where(rr >= .0256, 1.0, .72)) * np.ones(3))
        v, f = lathe([(0, .004), (.0042, .004), (.0050, .0105), (.0082, .0105), (.0096, .0088), (.0098, .0066), (.0126, .0066), (.0138, .0076)], 14)
        v, f, n = facing(*weld(*soft(v, f, 25)))
        x = float(self.face(np.array(.064), r0, w)) - .0165
        for j in range(5):
            a = 36 + 72 * j
            self.sw("lug", "gunmetal", put(rot(v + [x, .0640, 0], "x", a)), f, nor(rot(n, "x", a)), col=np.where(np.hypot(v[:, 1], v[:, 2] )[:, None] < .0046, .10, np.where(np.hypot(v[:, 1], v[:, 2])[:, None] > .0097, .12, .75)) * np.ones(3))

    # ---- brakes ---------------------------------------------------------------------------------------------------
    def disc(self, put, nor, w):
        """two drilled plates with the vanes between them, on a grey bell"""
        r1, r0, seg = self.s["disc"], .094, 64
        a = np.linspace(0, TAU, seg + 1)
        for x, sg in ((.013, 1), (-.013, -1)):
            V, F, Q = [], [], []
            for i in range(seg):
                P = [(x, r * np.cos(t), r * np.sin(t)) for t in a[i:i + 2] for r in (r0, r1 - .0015)]
                k, q0 = len(V), i % (seg // 4) / (seg // 4)
                V += P
                Q += [(q0, 0), (q0, 1), (q0 + 4 / seg, 0), (q0 + 4 / seg, 1)]
                F += [(k, k + 1, k + 3), (k, k + 3, k + 2)]
            V, F, Q = np.array(V), np.array(F), np.array(Q)
            V, F, N = facing(V, F, np.tile([float(sg), 0, 0], (len(V), 1)), 0, sg)
            N = np.tile([float(sg), 0, 0], (len(V), 1))
            self.add("disc", PARTS, put(V), F, nor(N), self.tex.uv("disc", *Q.T))
        for prof, sw, col in (([(r1 - .0015, .013), (r1, .0118), (r1, .0050), (r1 - .003, .0045)], "steel", .55), ([(r1 - .003, .0045), (r1 - .012, .0040), (r1 - .012, -.0040), (r1 - .003, -.0045)], "dark", 1), ([(r1 - .003, -.0045), (r1, -.0050), (r1, -.0118), (r1 - .0015, -.013)], "steel", .55)):
            v, f, n = inward(*weld(*soft(*lathe(prof, seg), 30)), 1)
            self.sw("disc", sw, put(v), f, nor(n), col=(col,) * 3)
        v, f, n = facing(*weld(*soft(*lathe([(0, .042), (.074, .042), (.079, .038), (.081, .0125), (.0945, .0125)], 48), 40)))
        self.sw("disc", "gunmetal", put(v), f, nor(n), col=(.40, .40, .41))

    def hang(self, m, c, shield=True, arms=True):
        """behind the disc, not turning: a pressed shield, the upright, arms and a damper. In the car one drives the shield goes with the
        caliper (it steers and rides with the wheel), the arms and the damper stay with the body"""
        front = c[1] < 2
        up = np.array([1, 1, 1])
        put = lambda sw, v, f, n, col: self.sw("caliper", sw, v * m * up + c, f if m[0] > 0 else f[:, ::-1], n * m * up, col=col)
        if shield:
            v, f = lathe([(.0, -.034), (.075, -.034), (.085, -.026), (.150, -.026), (.156, -.030), (.214, -.030), (.226, -.022)], 36)
            v, f, n = facing(*weld(*soft(v, f, 30)))
            put("dark", v, f, n, (2.2, 2.2, 2.2))
        if not arms:
            return
        tube = lambda p, q, r_, k=8: weld(*soft(*sweep([p, q], [(r_ * np.cos(t), r_ * np.sin(t)) for t in np.linspace(0, TAU, k + 1)[:-1]], up=(0, 1, .2) if abs(q[2] - p[2]) > abs(q[0] - p[0]) else (0, 0, 1)), 50))
        iron = (.30, .30, .31)
        for y, z, dz, r_ in ((-.09, -.075, .03, .014), (.10, -.080, .02, .014), (-.05, .115, -.02, .011), (.11, .02, 0, .009) if front else (.12, .105, -.03, .011)):
            v, f, n = tube((-.05, y, z), (-.36, y * 1.7, z + dz), r_)
            put("gunmetal", v, f, n, iron)
        v, f, n = tube((-.115, .02, -.05), (-.165, .03, .36), .027, 12)
        put("gunmetal", v, f, n, iron)


class Lamps:
    """the round lamps: a cover, a frosted ring of light, a bowl of satin metal in steps, a big lens and three small ones"""
    def eyes(self):
        from sport_body import LAMP, LOOK
        raw = self.raw["lamp_f", "cover"]
        d = -LOOK
        self.box_in(raw, d, .080, "headbox", "black", "black")
        e1 = np.cross([0, 0, 1.], LOOK)
        e1 /= np.linalg.norm(e1)  # to the car's left when one looks at it from the front
        e1 = e1 if e1[0] > 0 else -e1
        e2 = np.cross(LOOK, e1) if np.cross(LOOK, e1)[2] > 0 else np.cross(e1, LOOK)
        # the rim of the cover in this plane: an ellipse, and how the cover bulges
        n = 72
        t = np.linspace(0, TAU, n + 1)[:-1]
        c = self.at(raw, "front", LAMP[0], LAMP[2] + .003)
        q = raw.v - c
        U, W = np.stack([q @ e1, q @ e2], 1), q @ LOOK
        from panels import boundary
        e = np.unique(boundary(raw.f))
        a = np.arctan2(U[e, 1], U[e, 0]) % TAU
        o = np.argsort(a)
        R = np.interp(t, a[o], np.hypot(*U[e].T)[o], period=TAU)
        H = np.interp(t, a[o], W[e][o], period=TAU)  # the rim isn't level: the fender curves away
        flat_ = -.030  # where the inside becomes plane

        def ring(k, w, i=slice(None)):
            """points at the share k of the rim's radius, w under the cover near the rim and under its middle further in"""
            m = np.clip((k - .60) / .35, 0, 1)
            base = H * m + (1 - m) * flat_ * .4
            return c + np.outer(R * k * np.cos(t), e1) + np.outer(R * k * np.sin(t), e2) + np.outer(base + w, LOOK)

        def sunk(P, depth):
            """outside the lamp: so deep under the paint"""
            h = 1e-3 * np.eye(3)
            for _ in range(4):
                g = np.stack([self.b.f(P + e) - self.b.f(P - e) for e in h], 1)
                P = P + g / np.linalg.norm(g, axis=1, keepdims=True) * (depth - self.b.f(P))[:, None]
            return P

        def band(prof, tag, sw, col=None, mat=PARTS, part=None, deg=40):
            P = np.stack([sunk(ring(k, w), w) if k > 1 else ring(k, w) for k, w in prof])
            V = P.reshape(-1, 3)
            i, j = np.meshgrid(np.arange(len(prof) - 1), np.arange(n), indexing="ij")
            if part is not None:
                keep = part(np.degrees(t[j] + TAU / n / 2) % 360)
                i, j = i[keep], j[keep]
            i, j = i.ravel(), j.ravel()
            A, B, C, D = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            F = np.concatenate([np.stack([A, B, D], 1), np.stack([A, D, C], 1)])
            X = V[F]
            if (np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) @ LOOK).sum() < 0:
                F = F[:, ::-1]
            self.sw(tag, sw, *weld(*soft(V, F, deg)), mat=mat, mirror=True, col=col)
        low = lambda a: (a > 238) & (a < 302)
        band([(1.24, -.012), (1.13, -.012), (1.03, -.010), (.985, -.0035)], "headbox", "black")  # a collar under the paint: nothing to see through the gap
        band([(.985, -.0035), (.945, -.0045), (.940, -.0100)], "bezel", "gloss")
        rod = [(.935, -.0110), (.928, -.0060), (.910, -.0040), (.885, -.0040), (.868, -.0060), (.861, -.0110)]  # frosted, as wide as a finger: seen by day too
        band(rod, "drl", "bulb", (.70, .72, .75), self.lamp["head"], lambda a: ~low(a))
        band(rod, "blinkring", "bulb", (.66, .56, .44), self.lamp["blink"], low)
        band([(.861, -.0110), (.848, -.0110), (.842, -.0080), (.828, -.0080), (.822, -.0110)], "bezel", "chrome", (.85, .85, .86))
        # the bowl: satin metal in steps, darker the deeper; what it shows is the street, upside down like every hollow mirror
        prof = [(.822, -.0110), (.800, -.0180), (.790, -.0180), (.752, -.0290), (.742, -.0290), (.690, -.0385), (.680, -.0385), (.605, -.0470), (.595, -.0470), (.480, -.0540), (.470, -.0540), (.0, -.0570)]
        for i, (p, q) in enumerate(zip(prof[:-1], prof[1:])):
            dark = .92 - .60 * (i / (len(prof) - 2)) ** .8
            band([p, q] if q[0] else [p, (.2, -.0560), (.02, -.0570)], "dish", "bucket", (dark * (.55 if p[1] == q[1] else 1),) * 3, deg=60)
        O = c + LOOK * (flat_ * .4 - .058)  # the bottom of the bowl
        at = lambda u, v, w: O + np.multiply.outer(np.asarray(u, float), e1) + np.multiply.outer(np.asarray(v, float), e2) + np.multiply.outer(np.asarray(w, float), LOOK)

        def block(u, v, a, b, w0, w1, r, sw, col, tag="projector", bevel=.0015):
            """a rounded box that stands on the floor"""
            from outline import rnd
            o = rnd([(u - a, v - b, r), (u + a, v - b, r), (u + a, v + b, r), (u - a, v + b, r)], 5)
            m = o - [u, v]
            in_ = [u, v] + m * (1 - bevel / np.maximum(np.abs(m).max(1), 1e-6))[:, None]
            k = len(o)
            V = np.vstack([at(*o.T, np.full(k, w0)), at(*o.T, np.full(k, w1 - bevel)), at(*in_.T, np.full(k, w1)), at(u, v, w1)[None]])
            i, j = np.arange(k), (np.arange(k) + 1) % k
            F = np.vstack([np.stack([i + s * k, j + s * k, j + (s + 1) * k], 1) for s in (0, 1)] + [np.stack([i + s * k, j + (s + 1) * k, i + (s + 1) * k], 1) for s in (0, 1)] + [np.stack([i + 2 * k, j + 2 * k, np.full(k, 3 * k)], 1)])
            self.solid(tag, sw, V, F, None, col, V.mean(0) - LOOK * .02)

        def drum(u, v, prof, sw, col, m=32, mat=PARTS, look=True, through=False, deg=40):
            """turned about the lamp's own direction; through: glass, one sees the street in it upside down"""
            th = np.linspace(0, TAU, m + 1)[:-1]
            V = np.vstack([at(u + r * np.cos(th), v + r * np.sin(th), np.full(m, w)) for r, w in prof])
            i, j = (g.ravel() for g in np.meshgrid(np.arange(len(prof) - 1), np.arange(m), indexing="ij"))
            A, B, C, D = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            F = np.concatenate([np.stack([A, B, D], 1), np.stack([A, D, C], 1)])
            X = V[F]
            g = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
            F, g, X = F[np.linalg.norm(g, axis=1) > 1e-12], g[np.linalg.norm(g, axis=1) > 1e-12], X[np.linalg.norm(g, axis=1) > 1e-12]
            w = (g @ LOOK if look else (g * (X.mean(1) - at(u, v, .02))).sum(1)) < 0
            F = F.copy()
            F[w] = F[w][:, ::-1]
            P, Q, N = weld(*soft(V, F, deg))
            if through:
                N = 2 * (N @ LOOK)[:, None] * LOOK - N
            self.sw("projector", sw, P, Q, N, mat=mat, mirror=True, col=col)

        def projector(u, v, r, w, m, rim):
            """a barrel, a ring of chrome, a short dark funnel and a ball of clear glass, which is dark in the middle until it is lit"""
            a, b = min(.0028, .22 * r), min(.0060, .42 * r)  # how deep the funnel and the ball sit
            drum(u, v, [(r + rim, .0), (r + rim, w - .0015)], "gloss", (2.2, 2.2, 2.3), m, look=False)
            drum(u, v, [(r + rim, w - .0015), (r + rim * .75, w), (r + rim * .35, w), (r + rim * .08, w - a)], "chrome", (.88, .88, .90), m)
            drum(u, v, [(r + rim * .08, w - a), (r * .97, w - b)], "black", (1, 1, 1), m)
            dome = lambda k: w - b + r * .42 * np.sqrt(np.maximum(1 - k * k, 0))
            ks = np.linspace(.98, .46, 7)
            drum(u, v, [(r * k, dome(k)) for k in ks], "mirror", (.60, .63, .68), m, through=True, deg=80)
            ks = np.linspace(.46, .0, 5)
            drum(u, v, [(r * k, dome(k)) for k in ks], "bulb", (.11, .12, .14), m, mat=self.lamp["head"], deg=80)
        # one big lens above the middle, held by two wings that reach into the bowl, and a bar with three small ones under it
        for q in (-1, 1):
            block(q * .046, .014, .022, .0032, .006, .030, .0028, "gunmetal", (1.1, 1.1, 1.12), bevel=.0010)
        projector(0, .014, .0290, .0410, 32, .0085)
        block(0, -.0400, .0410, .0105, .004, .0330, .0095, "gunmetal", (.62, .62, .64), bevel=.0020)
        for u in (-.0245, 0, .0245):
            projector(u, -.0400, .0068, .0362, 18, .0022)

    def solid(self, tag, sw, V, F, look=None, col=None, inside=None, mat=PARTS, deg=35):
        """triangles that all have to look along `look`, or away from a point inside"""
        X = V[F]
        g = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        w = (g @ look if look is not None else (g * (X.mean(1) - inside)).sum(1)) < 0
        F = F.copy()
        F[w] = F[w][:, ::-1]
        self.sw(tag, sw, *weld(*soft(V, F, deg)), mat=mat, mirror=True, col=col)


class Outside:
    def outside(self):
        s = self.s
        rear, m = self.raw["bumper_r", "paint"], np.array([-1, 1, 1])
        skin = lambda x, z, back=True: self.on(np.asarray(x, float), np.full(np.shape(x), s["l"] if back else 0.), np.asarray(z, float), (1, 0, 1))
        # fins of the diffuser: out of the slope under the plate
        for x in (.0, .115, .230, .345, .575):
            z = np.linspace(.196, .335 if x < .5 else .30, 8)
            P, _ = skin(np.full(8, x), z)
            t = np.linspace(0, 1, 8)
            out = .034 * np.clip((1 - t) * 3.0, 0, 1) ** .8 * np.clip(.25 + t * 6, 0, 1)
            for dx in (-.0028, .0028):
                a, b = P + [dx, -.006, 0], P + np.column_stack([np.full(8, dx), out, 0 * out])
                v, f = np.vstack([a, b]), np.array([(i, i + 1, i + 9) for i in range(7)] + [(i, i + 9, i + 8) for i in range(7)])
                v, f, n = facing(v, f, np.tile([np.sign(dx), 0, 0], (16, 1)).astype(float), 0, np.sign(dx))
                self.sw("fins", "black", v, f, np.tile([np.sign(dx), 0, 0], (16, 1)).astype(float), mirror=x > 0)
            e = P + np.column_stack([0 * out, out, 0 * out])
            v = np.vstack([e - [.0028, 0, 0], e + [.0028, 0, 0]])
            f = np.array([(i, i + 1, i + 9) for i in range(7)] + [(i, i + 9, i + 8) for i in range(7)])
            nn = np.gradient(e, axis=0)
            nn = np.column_stack([0 * out, nn[:, 2], -nn[:, 1]])
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            v, f, n = facing(v, f, np.vstack([nn, nn]), 1, 1)
            self.sw("fins", "black", v, f, np.vstack([nn, nn]), mirror=x > 0, col=(1.5,) * 3)
        # two wide pipes on each side: a rolled edge, a polished inside that goes dark, a cross-shaped shadow further in
        for x in (.415, .520):
            z, a, b, n = .3130, .047, .041, 36
            y = float(skin([x], [z])[0][0, 1]) + .016
            t = np.linspace(0, TAU, n + 1)[:-1]
            prof = [(1.0, -.090), (1.0, -.004), (.985, .0), (.955, .0), (.930, -.005), (.915, -.030), (.905, -.085)]
            V = np.concatenate([np.column_stack([x + a * k * np.cos(t), np.full(n, y + q) - .10 * a * np.cos(t) * 0, z + b * k * np.sin(t)]) for k, q in prof])
            i, j = np.arange(n), (np.arange(n) + 1) % n
            F = np.vstack([np.vstack([np.stack([i + r * n, j + r * n, j + (r + 1) * n], 1), np.stack([i + r * n, j + (r + 1) * n, i + (r + 1) * n], 1)]) for r in range(len(prof) - 1)])
            X = V[F]
            g = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
            r_ = (X.mean(1) - [x, 0, z]) * [1, 0, 1]
            band = np.repeat(np.arange(len(prof) - 1), 2 * n)
            want = np.where(band < 2, (g * r_).sum(1), np.where(band == 2, g[:, 1], -(g * r_).sum(1)))
            F[want < 0] = F[want < 0][:, ::-1]
            v, f, nn = weld(*soft(V, F, 40))
            deep = np.clip((y - v[:, 1]) / .080, 0, 1)
            inner = np.hypot((v[:, 0] - x) / a, (v[:, 2] - z) / b) < .97
            self.sw("pipe", "chrome", v, f, nn, mirror=True, col=np.where(inner, .85 * (1 - deep) ** 1.6 + .03, .80)[:, None] * np.array([1, .985, .97]))
            q = np.column_stack([x + a * .905 * np.cos(t), np.full(n, y - .084), z + b * .905 * np.sin(t)])
            for h in (q, q * m):
                self.disk("pipe", h, (0, 1, 0), "dark")
        # what the plate is screwed to, and its two small lamps
        v, f, n = iso(lambda P: rbox(P, (0, 4.4555, .4545), (.158, .016, .080), .006), (-.17, 4.43, .36), (.17, 4.48, .55), .007, .001)
        self.sw("platebase", "black", v, f, n)
        for x in (-.075, .075):
            v, f, n = iso(lambda P: rbox(P, (x, 4.476, .5445), (.022, .014, .006), .004), (x - .03, 4.45, .53), (x + .03, 4.50, .56), .004, .0006)
            self.sw("platebase", "gloss", v, f, n)
        # reflectors over the outlets at the corners, and four sensors in the bumper
        d = np.array([-.52, -.85, 0]) / np.hypot(.52, .85)
        from sport_body import box
        lens = Polygon(box(1.700, .4500, 1.940, .4680, .004))
        self.layer(rear, 145, lens, -.0034, d, "marker", area="ridge", size=.05, r=.001, depth=.006, err=.0005, col=(.95, .8, .8))
        self.layer(rear, 145, lens.buffer(.0034).difference(lens), -.0022, d, "marker", "gloss", r=.0005, depth=.004, err=.0005)
        for (x, z), raw, dd in (((.205, .610), rear, (0, -1, 0)), ((.560, .600), rear, (-.45, -.89, 0)), ((.150, .420), self.raw["bumper_f", "paint"], (0, 1, 0)), ((.520, .440), self.raw["bumper_f", "paint"], (-.3, .95, 0))):
            from shapely.geometry import Point
            dd = np.array(dd, float)
            self.layer(raw, "front", Point(x, z).buffer(.0112, 10).difference(Point(x, z).buffer(.0094, 10)), -.0016, dd, "sensor", "dark", r=0, err=.0002, fine=2)
        # no name across the tail: the car carries no maker's badge or name

    def mirrors(self):
        """a housing in two colours with a strip that blinks, the glass set back in it, on a flat arm"""
        m = self.s["mirror"]
        c, foot = np.array(m["at"], float), np.array(m["foot"], float)
        hx, hz, yb = .112, .066, .040

        def shape(P):
            Q = P - c
            X, Y, Z = Q[..., 0], Q[..., 1] + .14 * Q[..., 0], Q[..., 2]
            u = np.clip(X / hx, -1.2, 1.2)
            z = (Z + .010 * u + .004 * u * u) / (hz * (1 - .10 * u - .10 * np.clip(u, 0, 1) ** 2))
            return (np.abs(u) ** 3.2 + np.abs(z) ** 2.8) ** (1 / 3.0), Y, z, X

        def hull(P):
            e, Y, z, X = shape(P)
            d = .098 - .020 * np.clip(X / hx, -1, 1)
            b = np.clip((yb - Y) / d, 0, 2)
            f = ((e ** 2.4 + b ** 2.0) ** (1 / 2.2) - 1) * hz * .85
            return smax(f, Y - yb, .005)
        v, f, n = iso(hull, c - [hx + .02, .125, hz + .02], c + [hx + .02, .085, hz + .02], .0048, .0005, 0, nw=.05)
        from panels import compact
        z_, y_ = lambda P: shape(P)[2], lambda P: shape(P)[1]
        rim = yb - .0065  # from here on the edge is drawn: a lip that rolls inward to the glass
        v, f, n = self.cut(v, f, n, lambda P: y_(P) - rim, lambda P: (z_(P) + .33) * hz, lambda P: (z_(P) + .17) * hz, lambda P: P[:, 0] - c[0] + .020, lambda P: y_(P) - .012)
        e, Y, z, X = shape(v[f].mean(1))
        f, Y, z, X = f[Y < rim], Y[Y < rim], z[Y < rim], X[Y < rim]
        blink = (z > -.33) & (z < -.17) & (X > -.020) & (Y < .012)
        low = ~blink & (z < -.33)

        def loop(k, Y, m):
            """points on the outline at the share k, Y behind the middle"""
            t = np.linspace(0, TAU, m + 1)[:-1]
            u = np.sign(np.cos(t)) * (k ** 3 * np.cos(t) ** 2) ** (1 / 3.2)
            w = np.sign(np.sin(t)) * (k ** 3 * np.sin(t) ** 2) ** (1 / 2.8) * hz * (1 - .10 * u - .10 * np.clip(u, 0, 1) ** 2) - .010 * u - .004 * u * u
            return np.stack([u * hx, Y - .14 * u * hx, w], 1) + c
        edge = v[np.abs(y_(v) - rim) < 1e-5]
        k0 = float(np.median(shape(edge)[0]))
        prof = [(k0 + .002, rim - .0008), (k0, yb - .0040), (k0 - .010, yb - .0014), (k0 - .026, yb), (k0 - .044, yb - .0006), (k0 - .056, yb - .0026), (k0 - .062, yb - .0060), (k0 - .064, yb - .0110)]
        m = 72
        P = np.concatenate([loop(k, Y_, m) for k, Y_ in prof])
        i, j = [q.ravel() for q in np.meshgrid(np.arange(len(prof) - 1), np.arange(m), indexing="ij")]
        A, B, C, D = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
        F = np.concatenate([np.stack([A, B, D], 1), np.stack([A, D, C], 1)])
        q = P[F]
        q = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) @ [0, 1, 0]
        if q.sum() < 0:
            F = F[:, ::-1]
        self.sw("mirror", "gloss", *weld(*soft(P, F, 50)), mirror=True)
        for ok, sw in ((blink, "bulb"), (low, "gloss"), (~blink & ~low, None)):
            P, Q, N = compact(v, f[ok], n)
            if sw is None:
                for q in (np.array([1, 1, 1]), np.array([-1, 1, 1])):
                    self.add("mirror", "paint", P * q, Q if q[0] > 0 else Q[:, ::-1], N * q, np.zeros((len(P), 2)) + [.3, .8])
            elif len(Q):
                self.sw("mirror", sw, P, Q, N, mirror=True, **(dict(mat=self.lamp["blink"], col=(.36, .30, .25)) if sw == "bulb" else {}))
        g = np.vstack([[0, yb - .0085, 0] + c, loop(k0 - .060, yb - .0085, 40)])
        j = np.arange(1, 41)
        n = np.column_stack([.14 + .10 * (g[:, 0] - c[0]) / hx, np.ones(41), .10 * (g[:, 2] - c[2]) / hx])  # a little curved
        v, f, n = facing(g, np.stack([0 * j, j, np.roll(j, -1)], 1), n / np.linalg.norm(n, axis=1, keepdims=True), 1, 1)
        self.sw("mirrorglass", "mirror", v, f, n, mirror=True)
        t = np.linspace(0, 1, 9)[:, None]
        P, n = self.on([self.s["w"]], [foot[1]], [foot[2] - .008], (0, 1, 1))
        foot = P[0] - n[0] * .012  # starts inside the door
        path = foot * (1 - t) + (c + [-hx * .42, -.018, -hz * .82]) * t + np.array([0, 0, -.010]) * np.sin(np.pi * t)
        o = np.linspace(0, TAU, 15)[:-1]
        v, f = sweep(path, np.stack([.036 * np.cos(o), .0105 * np.sin(o)], 1), up=(0, 0, 1), scale=1.15 - .3 * np.sin(np.pi * t[:, 0]))
        self.sw("mirrorfoot", "gloss", v, f, mirror=True, deg=50)

    def letters(self, text, z, h, pitch):
        """separate chromed letters across the tail"""
        from shapely import delaunay_triangles
        from shapely.geometry import MultiPoint
        from shapely.geometry.polygon import orient
        from glyphs import text_shapes
        x0 = pitch * (len(text) - 1) / 2  # reads from the car's left to its right for somebody behind it
        for i, ch in enumerate(text):
            g, w = text_shapes(ch, h, stroke=.17, stretch=1.25)
            c = np.array(g.bounds)
            for p in getattr(g, "geoms", [g]):
                p = orient(p.simplify(.00003).segmentize(.0022))
                rings = [np.array(r.coords)[:-1] for r in (p.exterior, *p.interiors)]
                pts = np.concatenate(rings)
                tri = [np.array(q.exterior.coords)[:3] for q in delaunay_triangles(MultiPoint(pts)).geoms if p.contains(q.representative_point())]
                near = {tuple(np.round(a, 7)): k for k, a in enumerate(pts)}
                F = np.array([[near[tuple(np.round(a, 7))] for a in t] for t in tri])
                X = x0 - i * pitch - (pts[:, 0] - (c[0] + c[2]) / 2)
                P, n = self.on(X, np.full(len(X), self.s["l"]), z + pts[:, 1] - h / 2, (1, 0, 1))
                a, b = P + n * .0030, P - n * .001
                v, f, nn = facing(a, F, n, 1, 1)
                self.sw("badge", "chrome", v, f, nn, col=(.62, .62, .64))
                o = 0
                for r in rings:
                    k = np.arange(len(r)) + o
                    j = np.roll(k, -1)
                    V = np.vstack([a, b])
                    G = np.vstack([np.stack([k, k + len(a), j + len(a)], 1), np.stack([k, j + len(a), j], 1)])
                    t = np.roll(r, -1, 0) - r
                    want = np.column_stack([-t[:, 1], 0 * t[:, 0], -t[:, 0]])
                    X_ = V[G]
                    gn = np.cross(X_[:, 1] - X_[:, 0], X_[:, 2] - X_[:, 0])
                    bad = (gn * np.vstack([want, want])).sum(1) < 0
                    G[bad] = G[bad][:, ::-1]
                    self.sw("badge", "chrome", *weld(*soft(V, G, 40)), col=(.40, .40, .42))
                    o += len(r)


HIDE, BLACK = np.array((.235, .098, .040)) / .69, np.array((.030, .030, .032)) / .69  # seats and the middle of the doors; everything else


class Cabin:
    """measures agreed with the figure who drives: she sits on the left at (.355, 2.375, .38), her heels at y 1.705"""
    def lay(self, tag, area, size, v, f, n, col, where=None):
        """leather and the like: the pattern of the sheet in the given size, tinted"""
        if where is not None:
            from panels import compact
            v, f, n = compact(v, f[where], n)
        if len(f):
            self.tiled(tag, area, size, v, f, n, col=col)

    def cut(self, v, f, n, *fields):
        """new edges where a field is 0, so that two materials meet in a clean line"""
        from surf import split
        for g in fields:
            v, f, _, (n,), _ = split(v, f, g(v), [n])
        return v, f, n / np.linalg.norm(n, axis=1, keepdims=True)

    def ribbon(self, tag, path, up, width, col, repeat=.06, lift=.0008):
        """a seam with its two rows of stitches along a line on something soft; up = the normals there"""
        p, up = np.asarray(path, float), np.asarray(up, float)
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        k = max(int(np.ceil(l[-1] / repeat)), 1)
        s = np.linspace(0, l[-1], k * 2 + 1)
        q = np.column_stack([np.interp(s, l, p[:, i]) for i in range(3)])
        u = np.column_stack([np.interp(s, l, up[:, i]) for i in range(3)])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        t = np.gradient(q, axis=0)
        a = np.cross(t, u)
        a *= width / 2 / np.linalg.norm(a, axis=1, keepdims=True)
        V, F, N, Q = [], [], [], []
        for i in range(len(q) - 1):
            b = len(V)
            V += [q[i] - a[i] + u[i] * lift, q[i] + a[i] + u[i] * lift, q[i + 1] + a[i + 1] + u[i + 1] * lift, q[i + 1] - a[i + 1] + u[i + 1] * lift]
            N += [u[i], u[i], u[i + 1], u[i + 1]]
            o = .5 * (i % 2)
            Q += [(o, 0), (o, 1), (o + .5, 1), (o + .5, 0)]
            F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        V, F, N, Q = map(np.array, (V, F, N, Q))
        g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        F[(g * N[F[:, 0]]).sum(1) < 0] = F[(g * N[F[:, 0]]).sum(1) < 0][:, ::-1]
        self.add(tag, PARTS, V, F, N, self.tex.uv("seam", *Q.T), np.tile(np.asarray(col, float), (len(V), 1)))

    def block(self, tag, c, s, r, sw, col=None, axis=None, deg=0, h=None, mirror=False, area=None, size=.16):
        """a box with rounded edges: 44 triangles"""
        c, s = np.asarray(c, float), np.asarray(s, float)
        r = min(r, .95 * min(s))
        k = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        v = np.concatenate([k * (s - r * (1 - np.eye(3)[i])) for i in range(3)])  # each corner three times, once for each face
        n = np.concatenate([k * np.eye(3)[i] + k * .10 for i in range(3)])
        F = []
        for i in range(3):
            for g in (-1, 1):
                q = np.where(k[:, i] == g)[0] + 8 * i
                F += [(q[0], q[1], q[3]), (q[0], q[3], q[2])]
            j, l = (i + 1) % 3, (i + 2) % 3
            for g in (-1, 1):
                for h_ in (-1, 1):  # the edge along axis i
                    q = np.where((k[:, j] == g) & (k[:, l] == h_))[0]
                    F += [(q[0] + 8 * j, q[1] + 8 * j, q[1] + 8 * l), (q[0] + 8 * j, q[1] + 8 * l, q[0] + 8 * l)]
        f = np.array(F + [(i, i + 8, i + 16) for i in range(8)])
        X = v[f]
        f[(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) * X.mean(1)).sum(1) < 0] = f[(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) * X.mean(1)).sum(1) < 0][:, ::-1]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        if axis:
            v, n = rot(v, axis, deg), rot(n, axis, deg)
        if area:
            self.tiled(tag, area, size, v + c, f, n, col=col, mirror=mirror)
        else:
            self.sw(tag, sw, v + c, f, n, col=col, mirror=mirror)

    def cabin(self):
        s, c, b = self.s, self.s["cabin"], self.b
        ao = lambda P: np.repeat(np.clip(.36 + (P[:, 2:3] - .22) * 1.05, .28, 1), 3, 1)
        self.chairs(c, ao)
        self.board(c, ao)
        self.helm_(c)
        self.doors_(ao)
        # pedals: steel pads with rubber studs on arms that come out of the dark
        for x, y, z, w, h_, tilt in ((.330, 1.575, .260, .037, .030, 28), (.200, 1.555, .240, .024, .066, 34), (.500, 1.560, .245, .036, .080, 38)):
            self.block("pedal", (x, y, z), (w, .0055, h_), .004, "steel", (1.15, 1.15, 1.17), "x", tilt, h=.0045)
            for i in range(-1, 2):
                for j in range(-(int(h_ / .022)), int(h_ / .022) + 1):
                    q = rot(np.array([[x + i * w * .55, y + .0062, z + j * .019]]), "x", tilt, (x, y, z))[0]
                    t = np.linspace(0, TAU, 9)[:-1]
                    o = rot(np.column_stack([.0050 * np.cos(t), 0 * t, .0050 * np.sin(t)]), "x", tilt) + q
                    self.disk("pedal", o, rot(np.array([[0, 1., 0]]), "x", tilt)[0], "rubber")
            if x < .45:
                v, f = sweep([(x, y - .008, z + h_ * .5), (x, y - .06, z + .12), (x, y - .055, z + .26)], [(-.007, -.004), (.007, -.004), (.007, .004), (-.007, .004)], up=(0, 1, .2))
                self.sw("pedal", "black", v, f)
        for sx in (1, -1):  # mats
            q = np.array([(sx * .20, 1.66, .1705), (sx * .54, 1.66, .1705), (sx * .54, 2.02, .1705), (sx * .20, 2.02, .1705)])
            f = np.array([[0, 1, 2], [0, 2, 3]])
            v, f, n = facing(q, f, np.tile([0, 0, 1.], (4, 1)), 2, 1)
            self.tiled("mat", "carpet", .35, v, f, n, col=(1.7, 1.7, 1.75))
        y0, y1, z0, w0, w1 = c["shelf"]
        from parts import quad
        v, f = quad(np.array([[(-w0, y0, z0), (w0, y0, z0)], [(-w1, y1, z0 + .02), (w1, y1, z0 + .02)]]))
        f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[2] > 0 else f[:, ::-1]
        self.tiled("shelf", "carpet", .4, v, f, np.tile([0, 0, 1.], (4, 1)))
        self.tiled("shelf", "carpet", .4, v - [0, 0, .015], f[:, ::-1], np.tile([0, 0, -1.], (4, 1)))
        # mirror on its stalk, and the visors folded up under the roof
        v, f, n = iso(lambda P: rbox(P, (0, 0, 0), (.108, .013, .031), .012), (-.12, -.02, -.04), (.12, .02, .04), .006, .0005)
        self.sw("inmirror", "black", rot(v, "z", -14) + c["mirror"], f, rot(n, "z", -14))
        q = np.array([(-.098, .0145, -.023), (.098, .0145, -.023), (.098, .0145, .023), (-.098, .0145, .023)])
        self.card("inmirror", rot(q, "z", -14) + c["mirror"], "mirror", (.8, .8, .8))
        v, f = sweep([np.array(c["mirror"]) + [0, -.01, .015], np.array(c["mirror"]) + [0, -.05, .060]], [(.008 * np.cos(t), .008 * np.sin(t)) for t in np.linspace(0, TAU, 9)[:-1]], up=(1, 0, 0))
        self.sw("inmirror", "black", v, f)
        for x in (.345, -.345):
            P, n = self.on([x], [2.115], [1.3], (1, 1, 0))
            self.block("visor", P[0] - n[0] * .078, (.165, .066, .007), .007, "headliner", (.55, .55, .56), "x", -23, h=.007)

    def chairs(self, c, ao):
        """sports seats in one piece: a perforated middle between padded sides, grooves where the leather is sewn, a hard shell behind"""
        w, bh, wing = .245, .76, .072
        up = lambda P: rot(P, "x", 9, (0, 0, .10))
        lean = lambda P: rot(P, "x", 21, (0, .22, .10))

        def fn(P):
            U, Q = up(P), lean(P)
            x = np.abs(P[..., 0])
            cu = rbox(U, (0, -.03, .095), (w, .265, .070), .05) + .012 * np.exp(-(P[..., 0] / (w * .5)) ** 2)
            for q in (1, -1):
                cu = smin(cu, rbox(U, (q * (w - .036), -.035, .136), (.044, .230, .066), .036), .034)
            z = np.clip((Q[..., 2] - .10) / bh, 0, 1.3)
            ww = w - .012 - .105 * np.clip((z - .60) / .42, 0, 1) ** 1.6
            bk = smax(np.abs(Q[..., 0]) - ww, np.abs(Q[..., 1] - .245 - .012 * np.sin(np.clip(z, 0, 1) * np.pi)) - .046, .045)
            bk = smax(bk, np.abs(Q[..., 2] - .10 - bh / 2) - bh / 2 - .02, .085)
            for q in (1, -1):
                bk = smin(bk, rbox(Q, (q * (w - .040), .205, .10 + bh * .38), (.034, wing, bh * .34), .031), .040)
            seat_, back_ = U[..., 1], (Q[..., 2] - .10)
            on = np.clip((.245 - Q[..., 1]) / .01, 0, 1)  # on the front of the back only
            dip = lambda d, a, k: a * np.exp(-(d / k) ** 2)
            bk = bk + on * (dip(x - .118, .0060, .0052) * (back_ < .70) + sum(dip(back_ - h, .0042, .0050) * (x < .118) for h in (.20, .275, .35, .425, .50)) + dip(back_ - .575, .0060, .0052) * (x < ww))
            cu = cu + dip(x - .118, .0060, .0052) + sum(dip(seat_ - h, .0042, .0050) * (x < .118) for h in (-.20, -.125, -.05, .025, .10))
            return smin(cu, bk, .018)
        v, f, n = iso(fn, (-.29, -.34, -.03), (.29, .66, .95), .0085, .0018, nw=.022)
        v, f, n = self.cut(v, f, n, lambda P: P[:, 0] - .1175, lambda P: P[:, 0] + .1175, lambda P: lean(P)[:, 2] - .672)
        m = v[f].mean(1)
        x, Q, U = np.abs(m[:, 0]), lean(m), up(m)
        g = n[f].mean(1)
        shell = (Q[:, 1] > .262) & (Q[:, 2] > .16) & (g[:, 1] > .1)
        mid = (x < .1175) & ~shell & (((Q[:, 1] < .235) & (Q[:, 2] > .10) & (Q[:, 2] < .672)) | ((U[:, 2] > .115) & (U[:, 1] > -.27)))
        X, y, z = c["front"]
        self.seats = []
        for sx, dy in ((X, 0), (-X, .03)):
            o = np.array([sx, y + dy, z])
            self.seats.append(tuple(o))
            shade = lambda P: np.clip(.42 + (P[:, 2:3] - z) * 1.0, .30, 1)
            self.lay("seat", "holes", (.14, .07), v + o, f, n, lambda P: HIDE * .86 * shade(P), mid)
            self.lay("seat", "hide", .24, v + o, f, n, lambda P: HIDE * shade(P), ~mid & ~shell)
            self.lay("seat", "hide", .24, v + o, f, n, lambda P: BLACK * 1.2 * shade(P), shell)
            for q in (1, -1):  # seams on the padded sides
                t = np.linspace(.12, .56, 10)
                p = rot(np.column_stack([np.full(10, q * (w - .040)), np.full(10, .10), .10 + t]), "x", -21, (0, .22, .10))
                a, k = p.copy(), np.zeros(10)
                d = rot(np.array([[0, -1., 0]]), "x", -21)[0]
                for _ in range(24):  # down onto the leather
                    a -= d * fn(a)[:, None] * .8
                self.ribbon("seat", a + o, np.tile(d, (10, 1)), .010, HIDE * .78)
            hx = sx + (.262 if sx > 0 else -.262)
            for q in (1, -1):  # rails, and the switches at the side
                self.block("seatbase", (sx + q * .17, y + dy + .02, .185), (.020, .235, .018), .005, "black", h=.010)
            self.block("seatbase", (hx * .985, y + dy + .02, z + .075), (.014, .17, .034), .010, "black", (1.3,) * 3, h=.008)
            # the belt nobody wears hangs down the pillar
            q = np.sign(sx)
            p = np.array([[q * .690, 2.700, 1.030], [q * .742, 2.690, .92], [q * .752, 2.680, .70], [q * .750, 2.660, .45], [q * .735, 2.640, .27]])
            v_, f_ = sweep(p, [(-.0225, -.0010), (.0225, -.0010), (.0225, .0010), (-.0225, .0010)], up=(1, 0, .15))
            self.sw("belt", "black", v_, f_, col=(1.5, 1.5, 1.55))
            self.block("belt", (sx - q * .222, y + dy + .165, z + .190), (.013, .010, .036), .006, "black", (1.2,) * 3, "x", -14, h=.006)
            self.block("belt", (sx - q * .222, y + dy + .157, z + .226), (.0095, .0065, .004), .002, "red", (1.4, 1, 1), "x", -14, h=.0035)
        sx, o = X, np.array([X, y, z])  # the one the driver wears goes with the driver
        p = np.array([[.690, 2.700, 1.030], [.560, 2.560, .960], [.470, 2.385, .865], [.360, 2.250, .700], [.235, 2.300, .480], [.170, 2.385, .345]])
        v_, f_ = sweep(p, [(-.0225, -.0010), (.0225, -.0010), (.0225, .0010), (-.0225, .0010)], up=(0, -1, .5))
        self.sw("driver", "black", v_, f_, col=(1.5, 1.5, 1.55))
        for (y, z, w, bh, _) in c["rows"]:
            for q in (1, -1):
                v, f, n = iso(lambda P: smin(rbox(P, (0, -.02, .10), (.20, .20, .06), .05), rbox(rot(P, "x", 24, (0, .17, .10)), (0, .19, .10 + bh / 2), (.20, .04, bh / 2), .04), .03) + .005 * np.exp(-((np.abs(P[..., 0]) - .11) / .006) ** 2), (-.24, -.25, 0), (.24, .50, .58), .014, .0028, nw=.05)
                self.lay("bench", "hide", .24, v + [q * .27, y, z], f, n, HIDE * .72)

    def board(self, c, ao):
        dx, dy, dz = c["dash"]
        wx = c["wheel"][0]
        C0 = np.array([0, dy + .118, dz - .245])  # middle of the sloping face between dashboard and tunnel
        slope = lambda x, u, w=0: rot(np.array([[x, w, u]], float), "x", 40)[0] + C0

        def fn(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            up = rbox(rot(P, "x", 7, (0, dy, dz)), (0, dy - .185, dz - .050), (dx - .040, .225, .055), .032)
            lo = rbox(rot(P, "x", -20, (0, dy, dz - .1)), (0, dy - .055, dz - .200), (dx - .005, .060, .090), .036)
            hood = rbox(rot(P, "x", -5, (wx, dy, dz)), (wx, dy - .045, dz + .030), (.200, .105, .050), .036)
            K = rot(P, "x", -40, C0) - C0
            con = rbox(K, (0, -.050, 0), (.112, .050, .150), .016)
            tun = rbox(P, (0, dy + .50, .305), (.108, .54, .150), .030)
            arm = rbox(P, (0, dy + .74, .470), (.082, .16, .034), .022)
            f = smin(smin(up, hood, .022), smin(con, tun, .03), .022)
            f = smax(np.minimum(f, lo), -smax(np.abs(Z - (dz - .108)) - .010, dy - .03 - Y, .002), .003)  # a ledge for the strip
            e = ((np.abs(X - wx) / .176) ** 2.6 + (np.abs(Z - dz - .030) / .044) ** 2.6) ** (1 / 2.6) - 1
            f = smax(f, -np.maximum(e * .044, dy + .012 - Y), .003)  # the dials sit in a tube
            scr = smax(smax(np.abs(X + .150) - .146, np.abs(Z - dz + .052) - .043, .012), dy + .030 - Y, .003)
            f = smax(f, -scr, .003)
            for vx in (-.615, .625):  # vents at the ends
                f = smax(f, -np.maximum(rbox(np.stack([X, Z], -1), (vx, dz - .052), (.058, .034), .012), dy - .02 - Y), .003)
            f = smax(f, -np.maximum(np.maximum(np.abs(X) - .094, np.abs(K[..., 2] - .030) - .026), -.030 - K[..., 1]), .003)  # and in the console
            cup = np.hypot(X + .010, Y - dy - .485) - .040
            f = smax(f, -np.maximum(cup, .385 - Z), .003)
            return np.minimum(f, arm)
        v, f, n = iso(fn, (-dx - .02, dy - .48, .155), (dx + .02, dy + 1.06, dz + .12), .0085, .0018, nw=.02)
        m = v[f].mean(1)
        g = n[f].mean(1)
        low = (m[:, 2] < dz - .118) & (m[:, 2] > .40) & (m[:, 1] < dy + .09) & (np.abs(m[:, 0]) > .118)
        soft_ = (m[:, 1] > dy + .575) & (np.abs(m[:, 0]) < .083) & (m[:, 2] > .447)
        well = (g[:, 1] > -.5) & (m[:, 1] < dy + .035) & (m[:, 2] > dz - .3) & (((np.abs(m[:, 0] - wx) < .19) & (np.abs(m[:, 2] - dz - .03) < .047) & (m[:, 1] > dy - .01)))
        shade = lambda P: np.clip(.35 + (P[:, 2:3] - .22) * 1.4, .3, 1)
        self.lay("dash", "hide", .24, v, f, n, lambda P: HIDE * shade(P), low | soft_)
        self.lay("dash", "hide", .24, v, f, n, lambda P: BLACK * 1.15 * shade(P), ~(low | soft_ | well))
        self.lay("dash", "hide", .24, v, f, n, BLACK * .4, well)
        # the strip of brushed metal, and the seam along the top edge
        self.block("dash", (0, dy - .018, dz - .108), (dx - .010, .014, .0068), .003, "steel", (1.25, 1.25, 1.27), h=.0075)
        x = np.linspace(-dx + .05, dx - .05, 40)
        x = x[np.abs(x - wx) > .215]
        for part in (x[x < wx], x[x > wx]):
            if len(part) > 1:
                p = np.column_stack([part, np.full(len(part), dy - .030), np.full(len(part), dz + .05)])
                for _ in range(24):
                    p[:, 2] -= fn(p) * .8
                self.ribbon("dash", p, np.tile([0, .25, .97], (len(p), 1)), .011, HIDE * .9)
        # five round dials; the two big ones beside the middle (speed, revolutions) get needles of their own that the game turns (needle())
        self.dials = []
        for i, (u, r) in enumerate(((-.137, .029), (-.076, .033), (0, .041), (.076, .033), (.137, .029))):
            t = np.linspace(0, TAU, 33)[:-1]
            o = np.array([wx - u, dy + .0150, dz + .030])  # the first one is the driver's left one
            self.dials.append([*map(float, o), r])
            q = np.vstack([[0, 0, 0], np.column_stack([r * np.cos(t), 0 * t, r * np.sin(t)])]) + o
            j = np.arange(1, 33)
            v_, f_, n_ = facing(q, np.stack([0 * j, j, np.roll(j, -1)], 1), np.tile([0, 1., 0], (33, 1)), 1, 1)
            uv_ = np.vstack([[.5, .5], np.column_stack([.5 - .5 * np.cos(t), .5 + .5 * np.sin(t)])])
            self.add("dial", "dials", v_, f_, n_, np.column_stack([(i + .015 + uv_[:, 0] * .97) / 5, .015 + uv_[:, 1] * .97]))  # a picture of their own (tex.dials), without the needles of these two
            v_, f_ = lathe([(r + .001, 0), (r + .001, .008), (r - .0012, .008), (r - .0024, .0)], 32)
            v_ = np.column_stack([v_[:, 1], v_[:, 0], v_[:, 2]]) + o
            v_, f_, n_ = facing(*weld(*soft(v_, f_, 40)), 1, 1)
            self.sw("dial", "gunmetal", v_, f_, n_, col=(.8, .8, .82))
        t = np.linspace(0, TAU, 57)
        e = lambda k, y: np.column_stack([wx + .176 * k * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / 2.6), np.full(57, y), dz + .030 + .044 * k * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / 2.6)])
        from parts import quad
        v_, f_ = quad(np.stack([e(1.045, dy + .0575), e(1.03, dy + .0605), e(.99, dy + .0590), e(.975, dy + .0540), e(.965, dy + .0130)]))
        v_, f_, n_ = weld(*soft(v_, f_, 50))
        X = v_[f_]
        g_ = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        k_ = X.mean(1) - [wx, 0, dz + .030]
        deep = X.mean(1)[:, 1] < dy + .050
        if (g_[deep] * k_[deep] * [1, 0, 1]).sum() > 0:
            f_, n_ = f_[:, ::-1], -n_
        self.sw("dial", "black", v_, f_, n_, col=(1.2,) * 3)
        self.card("dial", [(wx - .172, dy + .0125, dz - .010), (wx + .172, dy + .0125, dz - .010), (wx + .172, dy + .0125, dz + .070), (wx - .172, dy + .0125, dz + .070)], "gloss")
        # the screen
        q = np.array([(-.012, dy + .036, dz - .092), (-.288, dy + .036, dz - .092), (-.288, dy + .036, dz - .012), (-.012, dy + .036, dz - .012)])
        v_, f_, n_ = facing(q, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 1., 0], (4, 1)), 1, 1)
        self.add("dial", PARTS, v_, f_, n_, self.tex.uv("map", np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])))
        # toggles under the strip, louvres in the vents, panel of the console with its selector
        for i in range(5):
            self.block("dash", slope((i - 2) * .038, .082, .004), (.0150, .009, .0085), .003, "gunmetal", (.75, .75, .77), "x", 28)
        for vx, m_ in ((-.615, 4), (.625, 4), (0, 3)):
            for k in range(m_):
                u = (k - (m_ - 1) / 2) * .0155
                self.block("dash", (vx, dy + .006, dz - .052 + u) if vx else slope(vx, .030 + u, -.010), (.056 if vx else .092, .011, .0013), .0012, "black", (1.7,) * 3, "x", 14 if vx else 50)
        q = np.array([slope(x, u, .0012) for x, u in ((-.090, -.090), (.090, -.090), (.090, -.012), (-.090, -.012))])
        self.card("dash", q, "gloss")
        for k in range(10):
            self.block("dash", slope((k % 5 - 2) * .034, -.034 - .032 * (k // 5), .0022), (.0125, .0022, .0105), .0015, "gunmetal", (.40,) * 3, "x", 40)
        y0, y1 = dy + .235, dy + .420
        p = np.array([(-.082, y0), (.082, y0), (.070, y1), (-.070, y1)])
        z = .4565 + .0
        self.card("dash", [(x, y, z) for x, y in p], "gloss")
        for q in (1, -1):
            v_, f_ = sweep([(q * .085, y0, z + .001), (q * .073, y1, z + .001)], [(-.0035, -.003), (.0035, -.003), (.0035, .003), (-.0035, .003)])
            self.sw("dash", "steel", v_, f_, col=(1.25,) * 3)
        self.block("dash", (0, dy + .315, z + .034), (.0165, .020, .026), .011, "black", (1.4,) * 3, h=.005)
        self.block("dash", (0, dy + .315, z + .064), (.0150, .018, .0035), .003, "steel", (1.2,) * 3, h=.0045)
        for k in range(6):
            self.block("dash", ((k % 2 * 2 - 1) * .048, dy + .270 + .045 * (k // 2), z + .002), (.014, .016, .0025), .002, "gunmetal", (.42,) * 3, h=.0045)
        t = np.linspace(0, TAU, 25)[:-1]
        self.disk("dash", np.column_stack([-.010 + .041 * np.cos(t), dy + .485 + .041 * np.sin(t), np.full(24, .387)]), (0, 0, 1), "dark")

    def needle(self, r):
        """a needle for a dial of radius r, in the dial's own plane about its middle: pointing up (+z), its face towards the driver (+y);
        a tapered blade with a short tail, on a black cap, standing 3 mm off the face"""
        L, T, w0, w1 = r * .86, r * .20, .0011, .0026
        q = np.array([(-w1, -T), (w1, -T), (w0 * 1.2, L * .96), (0, L), (-w0 * 1.2, L * .96)])
        V, F = [], []
        for y in (.0030, .0042):
            V += [(x, y, z) for x, z in q]
        V = np.array(V)
        F = [(0, 1, 2), (0, 2, 4), (4, 2, 3)]
        F = F + [(a + 5, c + 5, b + 5) for a, b, c in F] + [(i, (i + 1) % 5, (i + 1) % 5 + 5) for i in range(5)] + [(i, (i + 1) % 5 + 5, i + 5) for i in range(5)]
        v, f, n = weld(*soft(V, np.array(F), 30))
        P = v[f]
        g = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        out = P.mean(1) - [0, .0036, L * .4]
        flip = (g * out).sum(1) < 0
        f[flip] = f[flip][:, ::-1]
        self.sw("needle", "red", v, f, None, col=(1.25, .52, .20))
        v, f = lathe([(0, .0060), (.0034, .0058), (.0046, .0048), (.0048, .0030)], 20)
        v = np.column_stack([v[:, 1], v[:, 0], v[:, 2]])
        v, f, n = facing(*weld(*soft(v, f, 40)), 1, 1)
        self.sw("needle", "black", v, f, n, col=(.6, .6, .6))

    def helm_(self, c):
        """the steering wheel, built round its own middle and not tilted: the game turns it. y points at the driver"""
        a = np.linspace(0, TAU, 65)
        r = .178
        o = np.linspace(0, TAU, 13)[:-1]
        k = 1 + .10 * np.exp(-((np.abs(np.abs((a % np.pi) - np.pi / 2) - .95)) / .16) ** 2)  # thicker where the thumbs lie
        V, F, N, Q = [], [], [], []
        ring = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        P = np.stack([ring * (r + .0150 * kk * np.cos(t)) + [0, 1, 0] * np.array(.0168 * kk * np.sin(t)) if False else np.stack([np.cos(a) * (r + .0150 * k * np.cos(t)), .0168 * k * np.sin(t), np.sin(a) * (r + .0150 * k * np.cos(t))], 1) for t, kk in zip(o, o)], 1)
        from parts import quad
        P = np.concatenate([P, P[:, :1]], 1)
        v, f = quad(P)
        nn = np.stack([np.stack([np.cos(a) * np.cos(t), np.full(len(a), np.sin(t)), np.sin(a) * np.cos(t)], 1) for t in np.append(o, o[0])], 1).reshape(-1, 3)
        X = v[f]
        if (np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) * nn[f].mean(1)).sum() < 0:
            f = f[:, ::-1]
        self.lay("wheel", "hide", .13, v, f, nn, BLACK * 1.3)
        q = ring * (r - .0152)  # stitched along the inside
        self.ribbon("wheel", q[:-1] * 1.0, -ring[:-1], .012, HIDE * 1.2, .05)

        def hub(P):
            X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
            d = smax(smax(np.hypot(X, Z / .92) - .050, np.abs(X) - .047, .01), np.abs(Y + .010 * (np.hypot(X, Z) / .050) ** 2) - .024, .012)
            for a_, w0 in ((np.radians(-6), .016), (np.radians(186), .016)):
                R, S = X * np.cos(a_) + Z * np.sin(a_), -X * np.sin(a_) + Z * np.cos(a_)
                d = smin(d, smax(smax(np.abs(S) - w0 - .010 * np.clip((.10 - R) / .05, 0, 1), np.abs(Y + .004) - .008, .004), np.abs(R - .105) - .062, .004), .008)
            for q in (1, -1):  # the lower spoke is split
                d = smin(d, smax(smax(np.abs(X - q * (.013 + .06 * np.clip(-Z - .05, 0, .2))) - .0065, np.abs(Y + .004) - .007, .003), np.abs(Z + .103) - .066, .004), .006)
            return d
        v, f, n = iso(hub, (-.18, -.04, -.18), (.18, .04, .08), .0052, .0006, nw=.05)
        m = v[f].mean(1)
        rr = np.hypot(m[:, 0], m[:, 2] / .92)
        pad = rr < .048
        self.lay("wheel", "hide", .13, v, f, n, BLACK * 1.2, pad)
        from panels import compact
        for w_, sw, col in ((~pad & (m[:, 2] < -.046), "steel", (1.1,) * 3), (~pad & (m[:, 2] >= -.046), "black", (1.25,) * 3)):
            v_, f_, n_ = compact(v, f[w_], n)
            self.sw("wheel", sw, v_, f_, n_, col=col)
        t = np.linspace(0, TAU, 25)[:-1]
        self.disk("wheel", np.column_stack([.0135 * np.cos(t), np.full(24, .0246), .0135 * np.sin(t)]), (0, 1, 0), "chrome", (.55, .55, .57))
        self.disk("wheel", np.column_stack([.0115 * np.cos(t), np.full(24, .0250), .0115 * np.sin(t)]), (0, 1, 0), "gloss")
        for q in (1, -1):
            self.block("wheel", (q * .098, .0065, -.010), (.021, .0045, .010), .003, "gloss", h=.004)
            v_, f_ = sweep([(q * .060, -.030, .020), (q * .112, -.034, .040), (q * .125, -.034, .075)], [(-.008, -.0014), (.008, -.0014), (.008, .0014), (-.008, .0014)], up=(0, 1, 0))
            self.sw("wheel", "gunmetal", v_, f_, col=(.5,) * 3)  # paddles
        # the column stays where it is
        W, till = np.array(c["wheel"], float), c["tilt"]
        v_, f_ = lathe([(0, -.032), (.040, -.034), (.046, -.050), (.046, -.110), (.056, -.140), (.060, -.300)], 24)
        v_ = np.column_stack([v_[:, 1], v_[:, 0], v_[:, 2]])
        P = rot(v_, "x", till) + W
        X = P[f_]
        ax = rot(np.array([[0, 1., 0]]), "x", till)[0]
        d = X.mean(1) - W
        d = d - (d @ ax)[:, None] * ax + ax * .001
        f_ = f_ if (np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) * d).sum() > 0 else f_[:, ::-1]
        self.sw("column", "black", P, f_, col=(1.3,) * 3)
        for q in (1, -1):
            e = rot(np.array([[q * .040, -.070, .012], [q * .135, -.060, .030]]), "x", till) + W
            v_, f_ = sweep(e, [(.0055 * np.cos(t), .0045 * np.sin(t)) for t in np.linspace(0, TAU, 9)[:-1]], up=(0, 0, 1))
            self.sw("column", "black", v_, f_)

    def doors_(self, ao):
        """a dark roll under the window, leather in the middle, a rest for the arm, a pull of steel, a speaker, a pocket"""
        b = self.b
        wall = lambda Y, Z: np.minimum(b.side(Y, np.minimum(Z, .85)), b.gp(Y) + .035) - .100

        def fn(P):
            X, Y, Z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
            W = wall(Y, Z)
            d = smax(np.abs(X - W) - .016, smax(np.abs(Y - 2.13) - .61, np.abs(Z - .555) - .315, .05), .013)
            q = np.stack([X - W, Y, Z], -1)
            roll = rbox(np.stack([q[..., 0], Y, Z - .045 * (Y - 2.1)], -1), (-.012, 2.13, .790), (.032, .585, .060), .028)
            mid = rbox(np.stack([q[..., 0], Y, Z - .06 * (Y - 2.1)], -1), (-.012, 2.16, .655), (.022, .50, .066), .018)
            rest = rbox(np.stack([q[..., 0], Y, Z - .10 * (Y - 2.1)], -1), (-.036, 2.26, .558), (.052, .33, .026), .020)
            pocket = rbox(q, (-.026, 2.12, .330), (.040, .42, .062), .022)
            pocket = smax(pocket, -rbox(q, (-.034, 2.12, .400), (.026, .38, .070), .014), .004)
            f = smin(smin(smin(d, roll, .006), pocket, .012), smin(mid, rest, .012), .004)
            lever = rbox(np.stack([q[..., 0], Y, Z], -1), (-.036, 1.905, .700), (.012, .050, .020), .010)
            f = smax(f, -lever, .003)
            sp = np.hypot(Y - 1.690, Z - .455) - .078
            return smax(f, -np.maximum(sp, -(q[..., 0] + .011)), .003)
        v, f, n = iso(fn, (.42, 1.50, .23), (.90, 2.76, .88), .0105, .0024, nw=.02)
        v, f, n = self.cut(v, f, n, lambda P: P[:, 2] - .06 * (P[:, 1] - 2.1) - .722, lambda P: P[:, 2] - .06 * (P[:, 1] - 2.1) - .515)
        m = v[f].mean(1)
        q = m[:, 0] - wall(m[:, 1], m[:, 2])
        z = m[:, 2] - .06 * (m[:, 1] - 2.1)
        hide = (q < -.004) & (z > .515) & (z < .722) & (np.abs(m[:, 1] - 2.18) < .53)
        for sg in (1, -1):
            o = np.array([sg, 1, 1])
            F = f if sg > 0 else f[:, ::-1]
            self.lay("doorcard", "hide", .24, v * o, F, n * o, lambda P: HIDE * ao(P), hide)
            self.lay("doorcard", "hide", .24, v * o, F, n * o, lambda P: BLACK * 1.15 * ao(P), ~hide)
            # speaker
            t = np.linspace(0, TAU, 33)[:-1]
            y, zz = 1.690 + .076 * np.cos(t), .455 + .076 * np.sin(t)
            P = np.column_stack([wall(np.full(32, 1.690), np.full(32, .455)) - .0125, y, zz])
            P = np.vstack([P.mean(0), P])
            j = np.arange(1, 33)
            v_, f_, n_ = facing(P * o, np.stack([0 * j, j, np.roll(j, -1)], 1), np.tile([-sg, 0, 0.], (33, 1)).astype(float), 0, -sg)
            self.tiled("doorcard", "mesh", .10, v_, f_, n_, col=(.7, .7, .7))
            # pull and lever
            Y = np.linspace(1.985, 2.155, 9)
            u = np.sin(np.linspace(0, np.pi, 9)) ** .5
            p = np.column_stack([wall(Y, np.full(9, .665)) - .030 - .030 * u, Y, .660 + .06 * (Y - 2.1)]) * o
            v_, f_ = sweep(p, [(.0065 * np.cos(t), .0110 * np.sin(t)) for t in np.linspace(0, TAU, 11)[:-1]], up=(1, 0, 0))
            self.sw("doorcard", "steel", v_, f_, deg=50, col=(1.2,) * 3)
            self.block("doorcard", np.array([wall(np.array(1.905), np.array(.70)) - .030, 1.905, .700]) * o, (.0045, .040, .0095), .004, "chrome", (.75,) * 3, h=.005)
            for k in range(3):  # window switches on the rest
                self.block("doorcard", np.array([wall(np.array(2.02 + .05 * k), np.array(.6)) - .058, 2.02 + .05 * k, .583 + .005 * k]) * o, (.010, .016, .003), .002, "gloss", h=.0045)
            Y = np.linspace(1.62, 2.66, 24)
            p = np.column_stack([wall(Y, np.full(24, .735)) - .060, Y, .738 + .050 * (Y - 2.1)])
            for _ in range(24):
                p[:, 0] += fn(p) * .8
            self.ribbon("doorcard", p * o, np.tile([-sg, 0, .25], (24, 1)), .010, HIDE * .8)
