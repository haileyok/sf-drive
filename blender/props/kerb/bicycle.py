"""A bicycle for whatever stands in a rack, for the shared ones and for somebody riding: bicycle(m, look, at, lean, yaw).
Modelled with its front at +x, wheels in the plane y = 0, both tyres on the ground at z = 0; `m` is a kerb.Kerb."""
import numpy as np
import kerb_sheet
from parts import rbox, rot
from surf import smax, smin

COLOURS = [(.42, .03, .03), (.03, .03, .035), (.05, .16, .28), (.55, .56, .57), (.04, .17, .11), (.70, .36, .03), (.60, .60, .54), (.10, .03, .14), (.02, .20, .24)]
KINDS = dict(  # tyre: half its width; bb, seat: where the tubes meet (x, z); head: top and bottom of the head tube; axles
    road=dict(R=.335, tyre=.0135, rear=-.41, front=.585, bb=(0, .270), seat=(-.150, .790), head=((.385, .795), (.420, .665)), post=.17, bar="drop", tube=.0165),
    city=dict(R=.340, tyre=.0195, rear=-.46, front=.640, bb=(0, .285), seat=(-.175, .740), head=((.395, .890), (.452, .720)), post=.13, bar="swept", tube=.0165, fenders=1, rack=1),
    mtb=dict(R=.345, tyre=.0270, rear=-.435, front=.660, bb=(0, .310), seat=(-.150, .720), head=((.420, .830), (.462, .720)), post=.20, bar="flat", tube=.0195, shocks=1),
    share=dict(R=.330, tyre=.0230, rear=-.48, front=.660, bb=(0, .285), seat=(-.170, .620), head=((.380, .880), (.452, .660)), post=.22, bar="swept", tube=.030, fenders=1, low=1, basket=1),
)


def wheel(m, x, R, t, rim="steel", hub=.030, rotor=0.):
    A = np.linspace(2 * np.pi, 0, m.seg(11, 6, 5))
    n = m.seg(44, 22, 12), m.seg(44, 22, 12), m.seg(44, 22, 12)
    n = (m.seg(44, 22, 12),) * 3
    m.turned_("tyre", "rubber" if m.lod == 0 else None, [(R - t + t * np.cos(a), t * np.sin(a)) for a in A], (x, 0, R), n, .2, None if m.lod else (.9, .9, .9), None if m.lod == 0 else "rubber", 60, "y")
    r, w = R - 1.75 * t, max(t * .78, .0105)
    m.turned_("rim", None, [(r - .016, .003), (r - .010, w * .8), (r + .006, w), (r + .006, -w), (r - .010, -w * .8), (r - .016, -.003), (r - .016, .003)], (x, 0, R), n, sw=rim, deg=40, axis="y")
    if m.lod == 2:
        return
    m.turned_("hub", None, [(0, hub + .022), (.0045, hub + .022), (.0045, hub + .004), (.022, hub + .002), (.022, hub - .002), (.012, hub - .006), (.012, -hub + .006), (.022, -hub + .002), (.022, -hub - .002), (.0045, -hub - .004), (.0045, -hub - .022), (0, -hub - .022)], (x, 0, R), (12, 7, 4), sw="steel", axis="y")
    if m.lod:
        return
    g = rotor
    for i in range(28):
        s = 1 if i % 2 else -1
        a = g + 2 * np.pi * i / 28
        b = a + (.62 if (i // 2) % 2 else -.62)
        m.tube("spoke", [(x + .021 * np.cos(b), s * hub, R + .021 * np.sin(b)), (x + (r - .012) * np.cos(a), 0, R + (r - .012) * np.sin(a))], .0010, (3, 3, 3), sw="steel")


def bicycle(m, b, at=(0, 0, 0), lean=0., yaw=0.):
    g = np.random.default_rng(b.get("seed", 1) + 40)
    k = KINDS[b.get("kind", "road")]
    col = np.array(b.get("col", COLOURS[b.get("seed", 1) % len(COLOURS)]), float)
    k0 = len(m.out)
    P = lambda q, y=0.: np.array([q[0], y, q[1]], float)
    T = lambda tag, a, c, r, n=(12, 7, 4): m.tube(tag, [a, c], r, n, "coat" if m.lod < 2 else None, col, None if m.lod < 2 else "white")
    R, r = k["R"], k["tube"]
    bb, st, ht, hb = P(k["bb"]), P(k["seat"]), P(k["head"][0]), P(k["head"][1])
    ra, fa = P((k["rear"], R)), P((k["front"], R))
    rim = b.get("rim", "steel" if g.random() < .5 else "dark")
    if not b.get("nowheels"):
        wheel(m, k["rear"], R, k["tyre"], rim, .032, g.uniform(0, 6))
    if not b.get("stripped") and not b.get("nowheels"):
        wheel(m, k["front"], R, k["tyre"], rim, .028, g.uniform(0, 6))
    d = (ht - hb) / np.linalg.norm(ht - hb)
    T("frame", hb - d * .015, ht + d * .010, r * 1.12)
    T("frame", bb, hb + d * .012, r * 1.08)
    T("frame", bb, st + (st - bb) / np.linalg.norm(st - bb) * .02, r * .92)
    if not k.get("low"):
        T("frame", st + (bb - st) * .06, ht - d * .025, r * .92)
    m.turned_("bb", "coat" if m.lod < 2 else None, [(0, .036), (.021, .036), (.021, -.036), (0, -.036)], bb, (14, 7, 4), col=col, sw=None if m.lod < 2 else "white", axis="y")
    for s in (-1, 1):
        if m.lod < 2:
            T("stay", bb + [-.02, s * .022, 0], ra + [0, s * .048, 0], .0085, (8, 5, 3))
            T("stay", st + (bb - st) * .06 + [0, s * .010, 0], ra + [0, s * .048, 0], .0068, (8, 5, 3))
        e = hb - d * .03
        q = e + (fa - e) * .45 + [.012, 0, 0]
        if k.get("shocks") and m.lod < 2:
            u = (e + [0, s * .055, -.0]), fa + [0, s * .055, 0]
            m.tube("fork", [u[0], u[0] + (u[1] - u[0]) * .55], .0135, (10, 6, 3), sw="steel")
            m.tube("fork", [u[0] + (u[1] - u[0]) * .42, u[1]], .0185, (10, 6, 3), None, None, "black")
        elif m.lod < 2:
            m.tube("fork", [e + [0, s * .012, 0], e + [.004, s * .042, -.018], q + [0, s * .050, 0], fa + [0, s * .050, 0]], .0100, (8, 5, 3), "coat", col)
        elif s > 0:
            T("fork", e, fa, .02)
    if k.get("shocks") and m.lod < 2:
        m.box("fork", "black", tuple(hb - d * .035), (.018, .070, .012), .004)
    # drive: chain wheel, cranks, pedals, chain
    ring, cog = (.088, .040) if b.get("kind") != "share" else (.075, .035)
    y = -.046
    if m.lod < 2:
        m.turned_("ring", None, [(ring - .020, .0016), (ring, .0016), (ring, -.0016), (ring - .020, -.0016), (ring - .020, .0016)], bb + [0, y, 0], (30, 14, 4), sw="dark" if g.random() < .5 else "steel", axis="y")
        for i in range(5):
            a = i * 1.2566 + .3
            m.tube("ring", [bb + [0, y, 0], bb + [np.cos(a) * (ring - .012), y, np.sin(a) * (ring - .012)]], .0050, (4, 3, 3), sw="steel")
        a = b.get("crank", g.uniform(0, 6.28))
        for s in (-1, 1):
            c = bb + [np.cos(a) * .170 * s, s * .064, np.sin(a) * .170 * s]
            m.tube("crank", [bb + [0, s * .050, 0], c], .0085, (6, 4, 3), sw="steel")
            m.box("pedal", "black", tuple(c + [0, s * .050, 0]), (.045, .042, .010), .003)
        m.turned_("cog", None, [(0, .010), (.022, .010), (cog, -.004), (cog, -.007), (0, -.007)], ra + [0, y + .004, 0], (18, 10, 4), sw="steel", axis="y")
        v = ra - bb
        L = np.linalg.norm(v)
        t = v / L
        nrm = np.array([-t[2], 0, t[0]]) * np.sign(t[0]) * 1.
        for s, q in ((1, 0), (-1, .0)):
            m.tube("chain", [bb + nrm * s * ring + [0, y, 0], ra + nrm * s * cog * .95 + [0, y, 0]], .0036, (4, 3, 3), sw="dark")
        if k["bar"] != "swept" and not b.get("single"):
            m.box("mech", "black", tuple(ra + [.012, y - .008, -.075]), (.010, .006, .045), .003)
    # seat
    u = (st - bb) / np.linalg.norm(st - bb)
    top = st + u * k["post"]
    if not b.get("stripped"):
        m.tube("post", [st, top], .0135, (10, 6, 3), sw="steel" if g.random() < .5 else "black")
        w = .070 if k["bar"] == "drop" else .092

        def saddle(Q):
            x, y_, z = Q[..., 0] - top[0], Q[..., 1], Q[..., 2] - top[2]
            h = np.interp(x, (-.13, -.06, .05, .14), (w, w * .88, w * .36, .020))
            e = smax(np.abs(y_) - h, np.maximum(-.135 - x, x - .140), .030)
            return smax(e, np.abs(z - .018 + (y_ / .10) ** 2 * .018 - .010 * np.clip(-x / .13, 0, 1)) - .016, .014)
        m.solid("saddle", "rubber", saddle, top - [.16, .12, .05], top + [.17, .12, .07], .0085, .0007, .2, (.6, .6, .62) if g.random() < .7 else (1.6, .75, .35), nw=.08)
    # handlebar
    s0 = ht + d * (.055 if k["bar"] != "swept" else .10)
    fwd = {"drop": .095, "flat": .060, "swept": .035}[k["bar"]]
    c = s0 + [fwd, 0, .010]
    m.tube("stem", [ht, s0, c], .0145, (8, 5, 3), sw="black" if k["bar"] != "swept" else "steel")
    if k["bar"] == "drop":
        a = np.linspace(.0, np.pi * 1.05, m.seg(9, 5, 3))
        hook = np.stack([.075 + .062 * np.sin(a), 0 * a, -.064 + .064 * np.cos(a)], 1)
        side = np.concatenate([[(0, 0, 0), (0, .17, 0)], hook + [0, .21, 0], [(.0, .21, -.130)]])
        for s in (-1, 1):
            m.tube("bar", c + side * [1, s, 1], .0135, (8, 5, 3), sw="black")
            if m.lod < 2:
                m.box("lever", "black", tuple(c + [.120, s * .21, .012]), (.022, .012, .020), .006)
                m.tube("lever", [c + [.135, s * .21, 0], c + [.152, s * .212, -.050], c + [.140, s * .213, -.10]], .0050, (6, 4, 3), sw="steel")
    else:
        sweep_, half = (.0, .31) if k["bar"] == "flat" else (.17, .28)
        for s in (-1, 1):
            q = c + np.array([[0, 0, 0], [.01, s * .10, .012], [-sweep_ * .35, s * (half - .09), .020], [-sweep_, s * half, .008]])
            m.tube("bar", q, .0110, (8, 5, 3), sw="steel" if k["bar"] == "swept" else "black")
            e = (q[3] - q[2]) / np.linalg.norm(q[3] - q[2])
            m.tube("grip", [q[3] - e * .10, q[3] + e * .015], .0165, (10, 6, 3), sw="rubber")
            if m.lod < 2:
                m.tube("lever", [q[2] + [.03, 0, -.012], q[3] + [.045, -s * .02, -.018]], .0048, (5, 3, 3), sw="steel")
    if m.lod < 2:  # brakes, cables, lamps
        for s in (-1, 1):
            for q in (hb - d * .03 + [.018, s * .030, -.03], st + (ra - st) * .22 + [.0, s * .030, 0]):
                m.box("brake", "steel", tuple(q), (.008, .006, .030), .002)
        if m.lod == 0:
            t = np.linspace(0, 1, 9)[:, None]
            for s in (-1, 1):
                a_, b_ = c + [.02, s * .12, 0], hb + [0, s * .014, .02]
                mid = (a_ + b_) / 2 + [.13, s * .02, .03]
                m.tube("cable", (1 - t) ** 2 * a_ + 2 * t * (1 - t) * mid + t ** 2 * b_, .0024, (4, 3, 3), sw="black")
        if g.random() < .8 or k.get("rack"):
            m.box("lamp", "red", tuple(top - u * .07 + [-.030, 0, 0]), (.012, .017, .020), .005)
            m.box("lamp", "lens", tuple(c + [.030, .045, .018]), (.022, .016, .016), .006)
    if k.get("fenders") and m.lod < 2:
        for x, a0, a1 in ((k["rear"], .25, 2.9), (k["front"], .75, 2.7)):
            a = np.linspace(a0, a1, m.seg(15, 7, 4))
            rr, w = R + .012, k["tyre"] + .008
            sec = [(-w, -.010), (-w * .6, 0), (w * .6, 0), (w, -.010)]
            V = np.concatenate([np.stack([x + (rr + z) * np.cos(a), np.full(len(a), y_), R + (rr + z) * np.sin(a)], 1) for y_, z in sec])
            n = len(a)
            F = []
            for j in range(3):
                for i in range(n - 1):
                    F += [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1], [j * n + i, (j + 1) * n + i + 1, (j + 1) * n + i]]
            F = np.array(F)
            nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            if (nn * (V[F].mean(1) - [x, 0, R])).sum() < 0:
                F = F[:, ::-1]
            for f in (F, F[:, ::-1]):
                v_, f_, n_ = m.fin(V, f, 40)
                m.mesh("fender", "coat", v_, f_, n_, .5, col if b.get("kind") == "share" else (.03, .03, .033))
    if k.get("rack") and m.lod < 2:
        z = 2 * R + .055
        for s in (-1, 1):
            m.tube("rack", [(k["rear"] + .16, s * .045, z), (k["rear"] - .20, s * .050, z)], .0055, (6, 4, 3), sw="black")
            m.tube("rack", [(k["rear"] - .12, s * .050, z), ra + [0, s * .056, 0]], .0050, (6, 4, 3), sw="black")
        for x in (-.16, -.06, .05, .14):
            m.box("rack", "black", (k["rear"] + x, 0, z), (.006, .048, .004), .001)
    if (k.get("basket") or b.get("crate")) and m.lod < 2:
        o = c + [.17, 0, -.02] if k.get("basket") else P((k["rear"], 2 * R + .165))
        w, l, h = .165, .125, .105
        sw = "black" if k.get("basket") else "blue"
        for ax, s in ((0, -1), (0, 1), (1, -1), (1, 1)):
            q = np.array(o, float)
            q[ax] += s * (l if ax == 0 else w)
            m.box("crate", sw, tuple(q), (.004, w, h) if ax == 0 else (l, .004, h), .0015)
        m.box("crate", sw, tuple(o - [0, 0, h]), (l, w, .004), .001)
    # stand it up where it belongs
    for i in range(k0, len(m.out)):
        q = m.out[i]
        v, n = (rot(rot(np.asarray(z, float), "x", lean), "z", yaw) for z in (q[2], q[4]))
        m.out[i] = (*q[:2], v + np.asarray(at, float), q[3], n, *q[5:])
