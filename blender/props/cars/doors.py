"""The doors of the car one drives: cut out of the finished body, closed at their edges, and the frame that shows behind them when they are open.
Each becomes a thing of its own that turns about a hinge (traffic.ts)."""
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from outline import sd
from panels import compact
from surf import split

TAGS = ("doorcard", "handle", "mirror", "mirrorglass", "mirrorfoot")
HINGE = (.800, 1.500, .60)  # on the left; the axis is upright


def outline(out):
    """what the left door covers, seen from the side"""
    tri = np.concatenate([v[f][:, :, 1:] for t, m, v, f, *_ in out if t == "door_f.L"])
    P = unary_union([Polygon(t).buffer(.006) for t in tri])
    P = max(getattr(P, "geoms", [P]), key=lambda p: p.area)
    P = Polygon(P.exterior).buffer(-.006)
    P = max(getattr(P, "geoms", [P]), key=lambda p: p.area)
    print("door", [round(x, 3) for x in P.bounds], "m2", round(P.area, 3))
    return Polygon(P.exterior).simplify(.0006)


def rings(P, prof, n, on):
    """one loop per entry of prof: so far inside the outline, so deep under the skin"""
    base = np.array([P.exterior.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n + 1)[:-1]])
    if not P.exterior.is_ccw:
        base = base[::-1]
    out = []
    for s, d in prof:
        e = P.buffer(-s, join_style=1).exterior if s else P.exterior
        q = np.array([e.interpolate(e.project(Point(p))).coords[0] for p in base])
        out.append(on(q, d))
    return np.stack(out)


def loft(R):
    m, n = R.shape[:2]
    i, j = (a.ravel() for a in np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"))
    A, B, C, D = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    return R.reshape(-1, 3), np.concatenate([np.stack([A, B, D], 1), np.stack([A, D, C], 1)])


def part(c):
    """c.out loses its doors and gets the frames; returns the triangles of both doors, about their hinges"""
    from parts import soft, weld
    P = outline(c.out)
    ring = np.array(P.exterior.coords)[:-1]
    P = P.buffer(-.028).buffer(.0279)  # without the sharp tip under the pillar, where the edges have no room
    b = c.b
    above = lambda V: np.clip((V[:, 2] - b.belt(V[:, 1]) + .015) / .03, 0, 1)  # 1 beside the window: the frame is thin and dark there

    def fine(v, f, attrs, step=.05):
        """no triangle on the edge of the opening so large that the edge crosses it unseen"""
        T = v[f]
        lo, hi = T.min(1), T.max(1)
        x0, z0, x1, z1 = P.bounds
        near = (np.abs(T[:, :, 0]).max(1) > .45) & (hi[:, 1] > x0) & (lo[:, 1] < x1) & (hi[:, 2] > z0) & (lo[:, 2] < z1) & ((hi - lo)[:, 1:].max(1) > step)
        whole = np.array([P.buffer(-.05).contains(Polygon(t)) if k else True for t, k in zip(T[:, :, 1:], near)])
        near &= ~whole
        rest = f[~near]
        f = f[near]
        if not len(f):
            return v, rest, attrs
        for ax, a, b_ in ((1, x0, x1), (2, z0, z1)):
            for t in np.arange(a - .02, b_ + .04, step):
                v, f, _, attrs, _ = split(v, f, v[:, ax] - t, attrs)
        return v, np.concatenate([rest, f]), attrs

    def on(q, d):
        """the point of the skin there, and so deep under it"""
        lo, hi = np.full(len(q), .30), np.full(len(q), 1.05)
        at = lambda x: np.stack([x, q[:, 0], q[:, 1]], 1)
        for _ in range(26):
            m = (lo + hi) / 2
            inside = b.f(at(m)) < 0
            lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
        v = at(lo)
        n = b.normal(v)
        return v - n * (d * (1 - .55 * above(v)) if d > .01 else d)[..., None] if d > .01 else v - n * d
    doors, rest = {1: [], -1: []}, []

    def side(o, want, sg):
        t, m, v, f, n, uv, col = o
        F = f[want]
        if not len(F):
            return None
        k, inv = np.unique(F, return_inverse=True)
        return t, m, v[k], inv.reshape(-1, 3), n[k], uv[k], col[k]
    # the dark skin behind the panels, the lining and the carpet have to leave the opening free
    hole = {"liner": .010, "lining": .034, "tub": .026}
    for o in c.out:
        t, m, v, f, n, uv, col = o
        x = v[f].mean(1)[:, 0]
        if t == "doorcard":  # it reaches below the door, where the sill would be in its way
            v, f, G, A, _ = split(v, f, sd(v[:, 1:], ring) + .014, [n, uv, col])
            o = side((t, m, v, f, *A), G[f].mean(1) < 0, 0)
            if not o:
                continue
            t, m, v, f, n, uv, col = o = (*o[:4], o[4] / np.maximum(np.linalg.norm(o[4], axis=1, keepdims=True), 1e-9), *o[5:])
            x = v[f].mean(1)[:, 0]
        if t in ("door_f.L", "door_f.R") or t in TAGS:
            for sg in (1, -1):
                q = side(o, x * sg > 0, sg)
                if q:
                    doors[sg].append(q)
            continue
        if t in hole:
            v, f, (n, uv, col) = fine(v, f, [n, uv, col])
            V, F, G, A, _ = split(v, f, sd(v[:, 1:], ring) + hole[t], [n, uv, col])
            out_ = G[F].mean(1) > 0
            mid = np.abs(V[F].mean(1)[:, 0]) < .45  # the roof and the floor, not the side
            keep = side((t, m, V, F, *A), out_ | mid, 0)
            rest.append((*keep[:4], keep[4] / np.maximum(np.linalg.norm(keep[4], axis=1, keepdims=True), 1e-9), *keep[5:]))
            if t == "liner" and x.mean() > 0:
                back = (V, F[~out_ & ~mid], A[0])
            continue
        rest.append(o)
    c.out = rest
    n = 150

    def painted(tag, v, f, nn):
        """in the car's own colour, darker the deeper"""
        d = np.array([-b.f(v[i:i + 4096] * [1, 1, 1]) for i in range(0, len(v), 4096)], dtype=object)
        d = np.concatenate([np.asarray(x, float) for x in d])
        c.add(tag, "paint", v, f, nn, np.stack([v[:, 1] / 4 + .1, np.minimum(v[:, 2] / 1.6, .985)], 1), np.repeat((np.clip(.85 - 7 * d, .30, .85) * (1 - .93 * above(v)))[:, None], 3, 1))

    def lay(prof, sw, col, both, deg=40, mat="parts", inward=True):
        R = rings(P, prof, n, on)
        V, F = loft(R)
        mid = V[F].mean(1)
        g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        to = np.array([mid[:, 0].mean(), 2.12, .66]) - mid
        to[:, 0] = 0
        w = (g * to).sum(1) < 0
        if not inward:
            w = ~w
        F = F.copy()
        F[w] = F[w][:, ::-1]
        v, f, nn = weld(*soft(V, F, deg))
        for sg in (1, -1):
            o = np.array([sg, 1, 1])
            both(sg, v * o, f if sg > 0 else f[:, ::-1], nn * o, sw, col, mat)

    def body(sg, v, f, nn, sw, col, mat):
        painted("jamb", v, f, nn) if sw == "paint" else c.sw("jamb", sw, v, f, nn, mat=mat, col=col)

    def door(sg, v, f, nn, sw, col, mat):
        k = len(c.out)
        painted("dooredge", v, f, nn) if sw == "paint" else c.sw("dooredge", sw, v, f, nn, mat=mat, col=col)
        doors[sg].append(c.out.pop())
        assert len(c.out) == k
    # the frame in the body: painted steel with a step, a fat rubber seal on it, a dark trim that leads into the cabin
    lay([(-.004, .004), (.003, .030), (.006, .034), (.020, .036), (.024, .040), (.026, .078)], "paint", None, body, 40)
    lay([(.0195, .0365), (.0170, .0300), (.0190, .0250), (.0245, .0250), (.0270, .0310), (.0255, .0400)], "rubber", (1.2, 1.2, 1.2), body, 80)
    lay([(.026, .076), (.034, .080), (.040, .110), (.030, .150)], "black", (1.1, 1.1, 1.1), body)
    # the edge of the door: from the skin to the card, dark inside round the window, with a seal of its own; and a dark plate behind the card
    lay([(.0025, .0035), (.0040, .026), (.0075, .029), (.016, .031), (.0185, .048)], "paint", None, door, 40, inward=False)
    lay([(.0182, .046), (.0205, .060), (.0360, .064), (.0385, .056)], "black", (1.0, 1.0, 1.0), door, 40, inward=False)
    lay([(.0215, .0590), (.0195, .0670), (.0225, .0740), (.0285, .0760), (.0330, .0720), (.0335, .0620)], "rubber", (1.1, 1.1, 1.1), door, 80, inward=False)
    V, F, N = back
    belt = V[F].mean(1)[:, 2] - b.belt(V[F].mean(1)[:, 1]) < -.004
    V, F, N = compact(V, F[belt], N)
    V, F, (N,) = fine(V, F, [N])
    g = sd(V[:, 1:], ring) + .019
    V, F, G, A, _ = split(V, F, g, [N])
    V, F, N = compact(V, F[G[F].mean(1) < 0], A[0])
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    left = V[F].mean(1)[:, 0] > 0
    V, F, N = compact(V, F[left], N)
    V = V - N * .044
    for sg in (1, -1):
        o = np.array([sg, 1, 1])
        door(sg, V * o, F[:, ::-1] if sg > 0 else F, -N * o, "black", (1.1, 1.1, 1.1), "parts")
    H = {sg: np.array([HINGE[0] * sg, HINGE[1], 0]) for sg in (1, -1)}
    return {("door_l" if sg > 0 else "door_r"): ([(t, m, v - H[sg], f, n_, uv, col) for t, m, v, f, n_, uv, col in doors[sg]], H[sg]) for sg in (1, -1)}
