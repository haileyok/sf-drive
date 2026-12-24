"""Parts `tunnel@i_j` (fine finish): the Stockton Street tunnel and Geary's underpass at Masonic, from one mouth to the other. The ground's own mouths
(pipeline/ground_wells.py tunnel()) end after 45 m in a wall with a picture on it; fine/tile.py takes those stubs out (stubs() here) and leaves the
fronts, and here the bores go on behind them: road, lines, raised walks with rails, tiles up to the spring of the vault, plaster above, joints, lamps.
Broadway's tunnel is a landmark (blender/landmarks/broadway_tunnel.py); of the ground only the wall before its west end goes.

Also writes engine/export/tunnels.json, which walk_tile.mjs reads: where one walks and drives under the hill (all three tunnels).

  venv/bin/python -I engine/export/tunnels.py               every tile that has some of them -> parts/tunnel@i_j (SF_PARTS stays in force)
  venv/bin/python -I engine/export/tunnels.py --stubs i,j <file.sfm>      that tile's ground without its stubs, in place
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SF = Path.home() / "scratch-ref/sf-drive"
ORIGIN = np.array([830.0, 0.0, 2135.0])
TILE = 256.0
VERSION = "t1"
# the fronts' lines as ground_wells.py has them (the street on their left), and the road's height at each front, measured 1.5 m behind it; `bores`
# as there; walk: how wide the raised walks are on the left and the right going in at a; tint of the tiles, of the plaster (sRGB)
TUNNELS = [
    dict(name="stockton", a=((786.5, 1337.6), (766.5, 1333.8)), b=((720.8, 1608.4), (739.2, 1611.6)), ya=29.27, yb=40.77, bores=1, walk=(2.1, 2.1), tile="#cfc9b4", plaster="#c9c5b8",
         lines="two ways", strips=(.24, .76), lumens=11000, kelvin=3500),
    dict(name="geary", a=((-2775.5, 433.6), (-2775.5, 451.6)), b=((-2616.5, 463.8), (-2616.5, 445.6)), ya=77.31, yb=76.44, bores=2, walk=(.55, .55), tile="#aebcbd", plaster="#b4b3ab",
         lines="one way", strips=(.5,), lumens=12000, kelvin=4000),
]
TALL = 5.3
# not a tunnel: Geary's road where Fillmore's bridge crosses it. There the ground one walks on is the bridge; this is the floor under it
UNDER = [dict(name="fillmore", line=[[-1503.0, 663.2, 33.25], [-1479.0, 666.8, 33.22]], half=[13.2, 13.2], walk=[0, 0], curb=0, tall=5)]
BROADWAY = dict(name="broadway", a=((-164.0, 1998.0), (-167.0, 2015.5)))      # the ground's wall before its west end
STEP = 4.0              # metres between the rings
MID, BIKES = -.5, 3.6   # Stockton: where its two ways meet and where the bicycles' lane begins, metres right of the middle going north (traffic_net.mjs LAID)
CURB = .28              # height of the raised walks
STUB = 46.5             # how deep the ground's stubs go


def line(q):
    a, b = np.array(q[0]), np.array(q[1])
    L = float(np.hypot(*(b - a)))
    d = (b - a) / L
    return a, d, np.array([d[1], -d[0]]), L                  # its start, along it, into the hill, its length


def holes(L, bores):
    pier, side = 1.1, max(.9, (L - 15.0) / 2)
    w = (L - 2 * side - (bores - 1) * pier) / bores
    return [(side + i * (w + pier), w) for i in range(bores)]


def bores_of(t):
    """per bore: its two mouths as (middle, across it to the right going in at a, half width, road's height)"""
    a, da, na, La = line(t["a"])
    b, db, nb, Lb = line(t["b"])
    A, B = holes(La, t["bores"]), holes(Lb, t["bores"])
    out = []
    for i, (x0, w) in enumerate(A):
        x1, w1 = B[len(B) - 1 - i]
        # going in at a one looks along na, and its right hand is -da's or da's side: the one that is (na.z, -na.x) in x, z
        r = np.array([na[1], -na[0]])
        out.append((a + da * (x0 + w / 2), b + db * (x1 + w1 / 2), r, w / 2, w1 / 2))
    return out


class Mesh:
    def __init__(self):
        self.P, self.N, self.U, self.C, self.M, self.X = [], [], [], [], [], []

    def quad(self, p, n, uv, col, mat):
        """four corners in order round it, n its normal (one, or one each), uv four pairs"""
        p, n = np.asarray(p, float), np.asarray(n, float)
        n = np.tile(n, (4, 1)) if n.ndim == 1 else n
        turn = np.cross(p[1] - p[0], p[2] - p[0]) @ n[0] + np.cross(p[2] - p[0], p[3] - p[0]) @ n[0] > 0
        for t in ((0, 2, 1), (0, 3, 2)) if turn else ((0, 1, 2), (0, 2, 3)):           # the engine's front: clockwise seen from where n points
            for k in t:
                self.P.append(p[k]); self.N.append(n[k]); self.U.append(uv[k]); self.C.append(col if np.ndim(col) == 1 else col[k])
            self.M.append(mat)


def rgb(h, k=1.0, a=255):
    h = h.lstrip("#")
    return [min(255, int(h[i:i + 2], 16) * k) for i in (0, 2, 4)] + [a]


def section(half, tall):
    """the lining's outline from the left wall's foot over the vault to the right wall's foot: (across, up), as the fronts have their openings"""
    s = np.linspace(0, math.pi, 17)
    return np.vstack([[-half, 0], np.column_stack([-half * np.cos(s), tall * (.60 + .40 * np.sin(s))]), [half, 0]])


def ground_materials():
    """asphalt, lines, concrete and walk as the city's ground has them, without a ground map"""
    d = SF / "engine/parts/ground@0_-3"
    j = json.loads((d / "part.json").read_text())
    out = {}
    for m in j["materials"]:
        if m["name"] in ("asphalt", "paint_white", "paint_yellow", "concrete"):
            m = json.loads(json.dumps(m))
            m["p"][10] = -1
            m.pop("height", None)
            for k in ("color", "detail"):
                m[k] = str(d / m[k])
            out[m["name"]] = m
    return out, [dict(file=str(d / t["file"]), use=t["use"]) for t in j["textures"]]


def plain(name, rough, **k):
    return dict(name=name, family="pbr", flags=[], base=[.85, .85, .85], rough=rough, metal=0, bump=1, emit=[0, 0, 0], **k)


def landmark_materials():
    d = SF / "engine/parts_plain/landmarks@-3_0"
    j = json.loads((d / "part.json").read_text())
    out = {}
    for m in j["materials"]:
        if m["name"] in ("lme_tunnel_tiles", "lme_tunnel_lamp", "lm_iron", "lm_smooth"):
            m = json.loads(json.dumps(m))
            for k in ("color", "detail", "height"):
                if m.get(k):
                    m[k] = str(d / m[k])
            out[m["name"]] = m
    return out


NAMES = ["asphalt", "paint_white", "paint_yellow", "concrete", "lme_tunnel_tiles", "lm_smooth", "lme_tunnel_lamp", "lm_iron"]
ASPHALT, WHITE, YELLOW, CONCRETE, TILES, PLASTER, LAMP, IRON = range(8)


def build(t):
    """{(i, j): (Mesh, lights)}"""
    tiles = {}
    up = np.array([0, 1.0, 0])

    def at(q):
        k = (int(math.floor((q[0] - ORIGIN[0] + TILE / 2) / TILE)), int(math.floor((q[2] - ORIGIN[2] + TILE / 2) / TILE)))
        return tiles.setdefault(k, (Mesh(), []))

    for bore, (A, B, r, ha, hb) in enumerate(bores_of(t)):
        long = float(np.hypot(*(B - A)))
        u = (B - A) / long
        across = np.array([u[1], -u[0]])                                    # to the right, level with the way through
        n = max(2, int(round(long / STEP)))
        S = np.linspace(0, long, n + 1)
        half = lambda s: ha + (hb - ha) * s / long  # noqa: E731
        floor = lambda s: t["ya"] + (t["yb"] - t["ya"]) * s / long  # noqa: E731

        def p(s, x, y):
            # at the fronts a ring lies in the front's plane, further in square to the way: x is measured from the middle to the right
            e0, e1 = max(0.0, 1 - s / 12), max(0.0, 1 - (long - s) / 12)
            v = across * (1 - e0 - e1) + r * e0 + RB * e1
            v = v / np.hypot(*v)
            q = A + u * s + v * x
            return np.array([q[0], floor(s) + y, q[1]])
        a_, db, nb, _ = line(t["b"])
        RB = np.array([-nb[1], nb[0]])                                      # the same hand, seen going out at b
        g = np.random.default_rng(7 + bore)
        wl, wr = t["walk"]
        lane_l, lane_r = lambda s: -half(s) + wl, lambda s: half(s) - wr
        for s0, s1 in zip(S[:-1], S[1:]):
            m, lights = at(p((s0 + s1) / 2, 0, 0))
            # the lining: tiles to the spring of the vault, plaster over it, sooty towards the crown
            R0, R1 = section(half(s0), TALL), section(half(s1), TALL)
            run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(R0, axis=0).T))])
            shade = g.uniform(.93, 1.03)
            for k in range(len(R0) - 1):
                e = R0[k + 1] - R0[k]
                nk = np.array([-e[1], e[0]]) / np.hypot(*e)
                nk = nk * (1 if nk @ (np.array([0, TALL * .45]) - (R0[k] + R0[k + 1]) / 2) > 0 else -1)
                N3 = np.array([across[0] * nk[0], nk[1], across[1] * nk[0]])
                q = [p(s0, *R0[k]), p(s1, *R1[k]), p(s1, *R1[k + 1]), p(s0, *R0[k + 1])]
                if k in (0, len(R0) - 2):
                    v0, v1 = R0[k][1], R0[k + 1][1]
                    top = TALL * .60
                    m.quad(q, N3, [(s0, -v0), (s1, -v0), (s1, -v1), (s0, -v1)], rgb(t["tile"], shade), TILES)
                    # a band of darker tiles at the walk and one at the top
                    for y0, y1, k_ in ((CURB, CURB + .32, .42), (top - .16, top, .55)):
                        x = lambda s: (R0[k][0] / half(s0)) * (half(s) - .004)  # noqa: B023, E731
                        m.quad([p(s0, x(s0), y0), p(s1, x(s1), y0), p(s1, x(s1), y1), p(s0, x(s0), y1)], N3, [(s0, -y0), (s1, -y0), (s1, -y1), (s0, -y1)], rgb(t["tile"], k_), TILES)
                else:
                    soot = lambda y: .98 - .3 * ((y / TALL - .6) / .4) ** 2  # noqa: E731
                    c0, c1 = rgb(t["plaster"], shade * soot(R0[k][1])), rgb(t["plaster"], shade * soot(R0[k + 1][1]))
                    # smooth from facet to facet: the ellipse's own normals
                    ns = []
                    for z in (R0[k], R0[k], R0[k + 1], R0[k + 1]):
                        f = np.array([-z[0] / half(s0) ** 2, -(z[1] - .6 * TALL) / (.4 * TALL) ** 2])
                        f = f / max(np.hypot(*f), 1e-9)
                        ns.append([across[0] * f[0], f[1], across[1] * f[0]])
                    m.quad(q, ns, [(s0 / 3, run[k] / 3), (s1 / 3, run[k] / 3), (s1 / 3, run[k + 1] / 3), (s0 / 3, run[k + 1] / 3)], [c0, c0, c1, c1], PLASTER)
            # the road, cambered a little, and the walks with their kerb of concrete
            flat = lambda q: (q[0], -q[2])  # noqa: E731
            for x0, x1 in ((lambda s: lane_l(s), lambda s: 0.0), (lambda s: 0.0, lambda s: lane_r(s))):
                q = [p(s0, x0(s0), 0 if x0(s0) else .05), p(s1, x0(s1), 0 if x0(s1) else .05), p(s1, x1(s1), 0 if x1(s1) else .05), p(s0, x1(s0), 0 if x1(s0) else .05)]
                m.quad(q, up, [flat(z) for z in q], [255, 255, 255, 60], ASPHALT)
            for side in (-1, 1):
                edge = lane_l if side < 0 else lane_r
                q = [p(s0, side * half(s0), CURB), p(s1, side * half(s1), CURB), p(s1, edge(s1), CURB), p(s0, edge(s0), CURB)]
                m.quad(q, up, [flat(z) for z in q], [225, 224, 220, 255], CONCRETE)
                q = [p(s0, edge(s0), CURB), p(s1, edge(s1), CURB), p(s1, edge(s1), -.02), p(s0, edge(s0), -.02)]
                m.quad(q, [-side * across[0], 0, -side * across[1]], [(s0, 0), (s1, 0), (s1, CURB), (s0, CURB)], [205, 203, 196, 255], CONCRETE)
            # lines on the road
            def stripe(x, w, mat, s0=s0, s1=s1, m=m):
                y = lambda x_: .05 * (1 - abs(x_) / max(half(s0) - wl, 1)) + .004  # noqa: E731
                q = [p(s0, x - w / 2, y(x)), p(s1, x - w / 2, y(x)), p(s1, x + w / 2, y(x)), p(s0, x + w / 2, y(x))]
                c, s_ = u[1] * u[1] - u[0] * u[0], 2 * u[0] * u[1]
                m.quad(q, up, [flat(z) for z in q], [127.5 + 127.5 * c, 127.5 + 127.5 * s_, 255, 40], mat)
            if t["lines"] == "two ways":
                stripe(MID - .16, .1, YELLOW), stripe(MID + .16, .1, YELLOW), stripe(BIKES, .1, WHITE)
            elif int(s0 / STEP) % 3 == 0:
                stripe(0, .1, WHITE, s1=min(s1, s0 + 3))
            stripe(lane_l(s0) + .3, .1, WHITE), stripe(lane_r(s0) - .3, .1, WHITE)
        # joints in the lining every 12 m, a rail along wide walks, lamps in strips of 2.4 m
        for s in np.arange(12, long - 2, 12.0):
            m, _ = at(p(s, 0, 0))
            R = section(half(s) - .003, TALL - .003)
            for k in range(1, len(R) - 2):
                e = R[k + 1] - R[k]
                nk = np.array([-e[1], e[0]]) / np.hypot(*e)
                nk = nk * (1 if nk @ (np.array([0, TALL * .45]) - R[k]) > 0 else -1)
                m.quad([p(s - .02, *R[k]), p(s + .02, *R[k]), p(s + .02, *R[k + 1]), p(s - .02, *R[k + 1])], [across[0] * nk[0], nk[1], across[1] * nk[0]], [(0, 0)] * 4, [52, 50, 46, 255], PLASTER)
        if min(wl, wr) > 1.5:
            for side in (-1, 1):
                edge = lambda s: (lane_l(s) if side < 0 else lane_r(s)) + side * .12  # noqa: B023, E731
                rail(at, p, edge, long, across, u)
        for f in t["strips"]:
            for s in np.arange(1.0, long - 3, 3.0):
                k = (s + 1.2) / long
                h_ = ha + (hb - ha) * k
                ang = math.pi * f
                x, y = -h_ * math.cos(ang), TALL * (.60 + .40 * math.sin(ang))
                f2 = np.array([-x / h_ ** 2, -(y - .6 * TALL) / (.4 * TALL) ** 2])
                f2 = f2 / np.hypot(*f2)
                tang = np.array([-f2[1], f2[0]])
                m, _ = at(p(s, 0, 0))
                box(m, p, s, s + 2.4, np.array([x, y]) + f2 * .06, f2, tang, across)
            for s in np.arange(12, long, 24.0):
                s = min(s, long - 6)
                h_ = half(s)
                ang = math.pi * f
                x, y = -h_ * math.cos(ang), TALL * (.60 + .40 * math.sin(ang))
                q = p(s, x * .93, y - .28)
                _, lights = at(q)
                dirn = np.array([across[0] * -x / h_ * .5, -1, across[1] * -x / h_ * .5])
                dirn = dirn / np.linalg.norm(dirn)
                along = np.array([u[0], 0, u[1]])
                lights.append(dict(kind="rect", pos=[round(float(v), 3) for v in q - ORIGIN], lumens=t["lumens"], kelvin=t["kelvin"], when="always", why=f"lamps of the {t['name']} tunnel",
                                   dir=[round(float(v), 4) for v in dirn], size=[min(24.0, round(long / math.ceil(long / 24), 1)), .25], right=[round(float(v), 4) for v in along]))
    return tiles


def broadway_road(tiles):
    """asphalt and lines over the plain grey road of the landmark's two bores, a finger's breadth above it"""
    up = np.array([0, 1.0, 0])
    for w in broadway():
        L = np.array(w["line"])
        for k in range(len(L) - 1):
            a, b, h0, h1 = L[k], L[k + 1], w["half"][k] - .06, w["half"][k + 1] - .06
            u = (b - a)[:2] / np.hypot(*(b - a)[:2])
            r = np.array([u[1], -u[0]])
            q = lambda e, x, y: np.array([e[0] + r[0] * x, e[2] + y, e[1] + r[1] * x])  # noqa: E731
            key = (int(math.floor(((a[0] + b[0]) / 2 - ORIGIN[0] + TILE / 2) / TILE)), int(math.floor(((a[1] + b[1]) / 2 - ORIGIN[2] + TILE / 2) / TILE)))
            m, _ = tiles.setdefault(key, (Mesh(), []))

            def strip(x0, x1, x2, x3, y, col, mat, t0=0.0, t1=1.0, m=m, a=a, b=b, q=q):
                e, f = a + (b - a) * t0, a + (b - a) * t1
                z = [q(e, x0, y), q(f, x1, y), q(f, x2, y), q(e, x3, y)]
                m.quad(z, up, [(v[0], -v[2]) for v in z], col, mat)
            strip(-h0, -h1, h1, h0, .012, [255, 255, 255, 60], ASPHALT)
            c, s_ = u[1] * u[1] - u[0] * u[0], 2 * u[0] * u[1]
            col = [127.5 + 127.5 * c, 127.5 + 127.5 * s_, 255, 40]
            strip(-h0 + .25, -h1 + .25, -h1 + .35, -h0 + .35, .016, col, WHITE)
            strip(h0 - .35, h1 - .35, h1 - .25, h0 - .25, .016, col, WHITE)
            strip(-.05, -.05, .05, .05, .016, col, WHITE, 0, .28)


def box(m, p, s0, s1, c, down, side, across):
    """a lamp: a housing of iron with a lit glass under it, c its middle on the vault, `down` out of the vault, `side` along it"""
    q = lambda s, a, b: p(s, *(c + side * a + down * b))  # noqa: E731
    v = lambda e: np.array([across[0] * e[0], e[1], across[1] * e[0]])  # noqa: E731
    W, D = .13, .07
    m.quad([q(s0, -W * .8, D), q(s1, -W * .8, D), q(s1, W * .8, D), q(s0, W * .8, D)], v(down), [(0, .5)] * 4, [255, 255, 255, 255], LAMP)
    for k in (-1, 1):
        m.quad([q(s0, k * W, D + .01), q(s1, k * W, D + .01), q(s1, k * W, -.08), q(s0, k * W, -.08)], v(side * k), [(0, .5)] * 4, [120, 122, 122, 255], IRON)
        m.quad([q(s0, k * W, D + .01), q(s1, k * W, D + .01), q(s1, k * W * .8, D + .01), q(s0, k * W * .8, D + .01)], v(down), [(0, .5)] * 4, [120, 122, 122, 255], IRON)
    f = p(s1, *c) - p(s0, *c)
    f = f / np.linalg.norm(f)
    for s, k in ((s0, -1), (s1, 1)):
        m.quad([q(s, -W, D + .01), q(s, W, D + .01), q(s, W, -.08), q(s, -W, -.08)], f * k, [(0, .5)] * 4, [120, 122, 122, 255], IRON)


def rail(at, p, edge, long, across, u):
    """posts every 2.4 m and two bars between the walk and the road"""
    col = [150, 154, 150, 255]
    f = np.array([u[0], 0, u[1]])
    r = np.array([across[0], 0, across[1]])
    up = np.array([0, 1.0, 0])
    S = np.arange(1.2, long - 1, 2.4)

    def bar(m, a, b, w):
        d = (b - a) / np.linalg.norm(b - a)
        e1 = up if abs(d[1]) < .7 else f
        e2 = np.cross(d, e1)
        e2 /= np.linalg.norm(e2)
        e1 = np.cross(e2, d)
        ring = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)]
        n = [e1 * c + e2 * s for c, s in ring]
        for k in range(6):
            n0, n1 = n[k], n[(k + 1) % 6]
            m.quad([a + n0 * w, b + n0 * w, b + n1 * w, a + n1 * w], [n0, n0, n1, n1], [(0, .5)] * 4, col, IRON)
    for s0, s1 in zip(S[:-1], S[1:]):
        a, b = p(s0, edge(s0), CURB), p(s1, edge(s1), CURB)
        m, _ = at(a)
        bar(m, a, a + up * 1.05, .025)
        for h in (.55, 1.03):
            bar(m, a + up * h, b + up * h, .022)


def stubs(i, j, file):
    """that tile's ground without what the pipeline made behind the fronts"""
    sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
    sys.path.insert(0, str(HERE))
    import shapely.affinity  # noqa: F401  (tunnel.py uses it)
    import sfm
    M = sfm.read(file)
    gone = 0
    fronts = [(line(t[k]), .3, 0.0) for t in TUNNELS for k in ("a", "b")] + [(line(BROADWAY["a"]), -2.6, 1.0)]
    for m in M:
        if m["name"] != "retaining":
            continue
        P = m["position"] + ORIGIN
        T = m["index"].reshape(-1, 3)
        out = np.zeros(len(T), bool)
        for (a, d, n, L), least, wide in fronts:
            q = P[:, [0, 2]] - a
            s, o = q @ d, q @ n
            into = (o > (-.02 if least > 0 else least)) & (o < STUB) & (s > -.1 - wide) & (s < L + .1 + wide)
            out |= into[T].all(1) & (o[T].max(1) > max(least, .3) if least > 0 else into[T].all(1))
        gone += int(out.sum())
        m["index"] = T[~out].reshape(-1).astype(np.uint32)
    if (i, j) in ((-4, 0), (-4, -1)):
        # the front stands on the border of two tiles: how far the ground is in the way is seen in both
        both = [m for t in ("-4_0", "-4_-1") for m in sfm.read(Path(file).with_name(t + ".sfm")) if m["name"] != "retaining"]
        M, n = open_broadway(M, both)
        gone += n
    if gone:
        sfm.write(Path(file), [m | {"normal": m["normal"][:, :3] / 127.0} if m["normal"].dtype.kind == "i" else m for m in M if len(m["index"])])
    print(f"tile {i},{j}: {gone} triangles of the tunnels' stubs taken out", flush=True)
    return gone


def open_broadway(M, both):
    """The ground ran on through both bores behind Broadway's west front, a ramp up onto Russian Hill: cut out of the bores as tunnel.py does it at the
    east end, from the front in to where the ground lies over the vaults"""
    import shapely
    import tunnel
    tunnel.OFF = ORIGIN
    d = SF / "engine/parts_plain/landmarks@-3_0"
    P, I, names = tunnel.landmarks(d)
    axis = np.array(BROADWAY["a"]).mean(0)
    w = broadway()
    u = np.array(w[0]["line"][3][:2]) - np.array(w[0]["line"][0][:2])
    u = u / np.hypot(*u)
    n = np.array([-u[1], u[0]])
    V = P[np.unique(I[names == "lme_tunnel_tiles"])]
    q = V[:, [0, 2]] - axis
    s, o = q @ u, q @ n
    near = (s > -8) & (s < 60)
    k = np.sort(o[near])
    cuts = np.flatnonzero(np.diff(k) > 1.0)
    walls = [(a.min(), a.max()) for a in np.split(k, cuts + 1)]
    assert len(walls) == 4, walls
    front = float(s[near].min())
    crowns = P[np.unique(I[np.isin(names, ("lm_smooth", "lme_tunnel_lamp"))])]
    qc = crowns[:, [0, 2]] - axis
    sc, oc = qc @ u, qc @ n
    polys = []
    for (lo, _), (_, hi) in ((walls[0], walls[1]), (walls[2], walls[3])):
        inside = (oc > lo + .5) & (oc < hi - .5) & (sc > front + 1) & (sc < 60)
        crown = float(np.median(np.sort(crowns[inside, 1])[-40:]))
        S = np.arange(front - 1.5, 60, .5)
        c = axis + np.outer(S, u) + n * (lo + hi) / 2
        g = tunnel.ground_at(both, c[:, 0], c[:, 1])
        over = np.flatnonzero(g >= crown + .2)
        end = min(S[over[0]] if len(over) else 8.0, 8.0)
        print(f"Broadway's west end: bore at {lo:.1f}..{hi:.1f} m, front at {front:.1f}, crown {crown:.1f}: the ground is out of the way {end - front:.1f} m in", flush=True)
        polys.append(shapely.Polygon([axis + u * a + n * b for a, b in ((front + .05, lo - .2), (end, lo - .2), (end, hi + .2), (front + .05, hi + .2))]))
    H = shapely.unary_union(polys)
    before = sum(len(m["index"]) for m in M) // 3
    N = tunnel.cut(M, H)
    return N, abs(before - sum(len(m["index"]) for m in N) // 3) + 1


def touched():
    """the tiles that hold some of the stubs"""
    out = set()
    for q in [t[k] for t in TUNNELS for k in ("a", "b")] + [BROADWAY["a"]]:
        a, d, n, L = line(q)
        for s in (0, L):
            for o in np.arange(-3, STUB + 1, 4):
                w = a + d * s + n * o
                out.add((int(math.floor((w[0] - 830 + 128) / 256)), int(math.floor((w[1] - 2135 + 128) / 256))))
    return sorted(out)


def write_part(k, mesh, lights, work):
    out = work / f"stage@{k[0]}_{k[1]}"
    out.mkdir(parents=True, exist_ok=True)
    P = (np.array(mesh.P) - ORIGIN).astype(np.float32)
    n = len(P)
    arrays = dict(pos=P, nrm=np.array(mesh.N, np.float32), uv=np.array(mesh.U, np.float32), col=np.clip(np.rint(np.array(mesh.C, float)), 0, 255).astype(np.uint8),
                  x=np.zeros(n, np.uint32), idx=np.arange(n, dtype=np.uint32), mats=np.array(mesh.M, np.uint16))
    head, at = dict(name=f"tunnel {k[0]}_{k[1]}", verts=n, tris=n // 3), 0
    with open(out / "stage.bin", "wb") as f:
        for name, a in arrays.items():
            b = np.ascontiguousarray(a).tobytes()
            head[name] = at
            f.write(b + b"\0" * (-len(b) % 16))
            at += len(b) + (-len(b)) % 16
    G, tex = ground_materials()
    A = G | landmark_materials()
    inst = [dict(mesh=0, m=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], x=0)]
    part = f"tunnel@{k[0]}_{k[1]}"
    (out / "stage.json").write_text(json.dumps(dict(part=part, bin="stage.bin", meshes=[head], instances=inst, materials=[A[q] for q in NAMES], textures=tex, lights=lights,
                                                    info=dict(part=part, finish="fine", version=VERSION))))
    r = subprocess.run(["node", str(HERE / "items.mjs"), str(out)], cwd=HERE.parents[1], capture_output=True, text=True, env=dict(os.environ, SF_FINISH="fine"))
    if r.returncode:
        raise RuntimeError(r.stderr[-900:])
    print(f"{part}: {n // 3} triangles, {len(lights)} lights", flush=True)


def ways():
    """where one walks and drives under the hills, for walk_tile.mjs: per bore its middle line (world x, z), the road's height there, half its width, and how wide and high the walks are"""
    out = []
    for t in TUNNELS:
        for A, B, r, ha, hb in bores_of(t):
            out.append(dict(name=t["name"], line=[[*map(float, A), t["ya"]], [*map(float, B), t["yb"]]], half=[ha, hb], walk=list(t["walk"]), curb=CURB, tall=TALL))
    return out + broadway() + UNDER


def broadway():
    """the landmark's two bores, read from its road and tiles"""
    d = SF / "engine/parts_plain/landmarks@-3_0"
    j = json.loads((d / "part.json").read_text())
    b = np.memmap(d / j["bin"], np.uint8, "r")
    m = next(m for m in j["meshes"] if m["name"] == "broadway_tunnel")
    P = np.frombuffer(b[m["pos"]:m["pos"] + m["verts"] * 12].tobytes(), np.float32).reshape(-1, 3) + ORIGIN
    I = np.frombuffer(b[m["idx"]:m["idx"] + m["tris"] * 12].tobytes(), np.uint32).reshape(-1, 3)
    M = np.frombuffer(b[m["mats"]:m["mats"] + m["tris"] * 2].tobytes(), np.uint16)
    names = [q["name"] for q in j["materials"]]
    V = P[np.unique(I[M == names.index("lm_tunnel_road")])]
    c = V[:, [0, 2]].mean(0)
    w, v = np.linalg.eigh(np.cov((V[:, [0, 2]] - c).T))
    u = v[:, 1] * np.sign(v[0, 1])
    s, o = (V[:, [0, 2]] - c) @ u, (V[:, [0, 2]] - c) @ np.array([u[1], -u[0]])
    out = []
    for side in (o > o.mean(), o <= o.mean()):
        pts = []
        for q in np.unique(np.round(s[side])):
            k = side & (np.abs(s - q) < 1.0)
            if o[k].max() - o[k].min() < 3:
                continue
            mid = (o[k].max() + o[k].min()) / 2
            w_ = c + u * q + np.array([u[1], -u[0]]) * mid
            pts.append([float(w_[0]), float(w_[1]), float(np.median(V[k, 1])), float((o[k].max() - o[k].min()) / 2)])
        out.append(dict(name="broadway", line=[q[:3] for q in pts], half=[q[3] for q in pts], walk=[0, 0], curb=0, tall=5))
    return out


def main():
    if "--stubs" in sys.argv:
        k = sys.argv.index("--stubs")
        i, j = map(int, sys.argv[k + 1].split(","))
        stubs(i, j, sys.argv[k + 2])
        return 0
    (HERE / "tunnels.json").write_text(json.dumps(ways()) + "\n")
    all_ = {}
    for t in TUNNELS:
        for k, (m, l) in build(t).items():
            if k in all_:
                raise RuntimeError(f"two tunnels in tile {k}")
            all_[k] = (m, l)
    if "--ways" in sys.argv:
        return 0
    broadway_road(all_)
    for k, (m, l) in sorted(all_.items()):
        write_part(k, m, l, SF / "work/tunnels")
    print("stubs lie in", " ".join(f"{i},{j}" for i, j in touched()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
