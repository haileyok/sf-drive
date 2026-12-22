"""Clothes sewn from flat patterns and let hang on a body: panels with named edges, seams between edges, a position based solver.
   A garment keeps two places for each corner: `uv`, where it lies in the flat pattern (metres), and `x`, where it hangs. Rest lengths come from the pattern, so folds come out as in real cloth."""
import numpy as np
from numba import njit
from scipy.spatial import Delaunay, cKDTree

norm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
cr2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def curve(pts, n=40):
    """Catmull-Rom through points -> polyline"""
    p = np.asarray(pts, float)
    if len(p) == 2: return p
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); o = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]; a, b, c, d = q[i - 1:i + 3]; o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(o + [p[-1:]])


def length(p): return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def even(p, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, s[-1], n + 1); return np.stack([np.interp(t, s, p[:, k]) for k in (0, 1)], 1)


def within(poly, p):
    x, y = p[:, 0], p[:, 1]; c = np.zeros(len(p), bool); j = len(poly) - 1
    for i in range(len(poly)):
        a, b = poly[i], poly[j]; hit = ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-30) + a[0]); c ^= hit; j = i
    return c


class Garment:
    """panels: name -> list of (edge name, polyline) going round; the same number of points on both edges of a seam is found from `seams`"""
    def __init__(g, panels, seams, h, place, stiff=None, seed=1):
        """seams: ((panel, edge, reverse?), (panel, edge)); place: f(panel, uv) -> x"""
        g.h = h; rg = np.random.default_rng(seed); cnt = {}
        for p, es in panels.items():
            for e, l in es: cnt[p, e] = max(2, int(round(length(np.asarray(l)) / h)))
        for _ in range(3):
            for (a, ea, *_r), (b, eb, *_q) in seams: k = max(cnt[a, ea], cnt[b, eb]); cnt[a, ea] = cnt[b, eb] = k
        g.names = list(panels); uv, tri, pan, g.edge = [], [], [], {}; at = 0
        for pi, (p, es) in enumerate(panels.items()):
            ring = []; ids = {}
            for e, l in es: q = even(np.asarray(l, float), cnt[p, e]); ids[e] = np.arange(len(ring), len(ring) + len(q)); ring += list(q[:-1])
            nb = len(ring); ring = np.array(ring)
            for e in ids: ids[e] = at + ids[e] % nb
            lo, hi = ring.min(0), ring.max(0); X, Y = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h * .866)); X = X + (np.arange(X.shape[0]) % 2)[:, None] * h / 2; q = np.stack([X.ravel(), Y.ravel()], 1) + rg.normal(0, h * .06, (X.size, 2))
            dense = np.vstack([np.linspace(ring[i], ring[(i + 1) % nb], 5)[:-1] for i in range(nb)]); q = q[within(ring, q)]; q = q[cKDTree(dense).query(q)[0] > h * .62]; pts = np.vstack([ring, q]); t = Delaunay(pts + rg.normal(0, 1e-7, pts.shape)).simplices; t = t[within(ring, pts[t].mean(1))]
            a = pts[t]; c = cr2(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); t = t[np.abs(c) > h * h * .02]; c = c[np.abs(c) > h * h * .02]; t[c < 0] = t[c < 0][:, ::-1]
            uv.append(pts); tri.append(t + at); pan.append(np.full(len(pts), pi)); g.edge.update({(p, e): i for e, i in ids.items()}); at += len(pts)
        g.uv, g.f, g.pan = np.vstack(uv), np.vstack(tri), np.concatenate(pan); g.x = np.vstack([place(p, u) for p, u in zip(panels, uv)]).astype(float); g.v = np.zeros_like(g.x); s = []
        for (a, ea, *r), (b, eb, *_q) in seams: i, j = g.edge[a, ea], g.edge[b, eb]; s.append(np.stack([i, j[::-1] if r else j], 1))
        g.sew = np.vstack(s) if s else np.zeros((0, 2), int); g.stiff = np.ones(len(g.uv)) if stiff is None else np.array([stiff.get(g.names[k], 1.) for k in g.pan]); g.weld(False)

    def weld(g, on=True):
        """`one`: the corner that stands for all corners sewn together"""
        n = len(g.uv); one = np.arange(n)
        if on:
            import scipy.sparse as sp, scipy.sparse.csgraph as cg
            c, l = cg.connected_components(sp.coo_matrix((np.ones(len(g.sew)), (g.sew[:, 0], g.sew[:, 1])), (n, n)), False); first = np.full(c, n); np.minimum.at(first, l, np.arange(n)); one = first[l]
            k = np.bincount(one, minlength=n); x = np.stack([np.bincount(one, g.x[:, j], n) for j in range(3)], 1) / np.maximum(k, 1)[:, None]; g.x = x[one]; v = np.stack([np.bincount(one, g.v[:, j], n) for j in range(3)], 1) / np.maximum(k, 1)[:, None]; g.v = v[one]
        g.one = one; g.folded = False; g.springs()

    def springs(g):
        f, uv, one = g.f, g.uv, g.one; e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); opp = np.r_[f[:, 2], f[:, 0], f[:, 1]]; w = one[e]; key = np.sort(w, 1); o = np.lexsort((key[:, 1], key[:, 0])); key, e, opp = key[o], e[o], opp[o]; rest = np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
        new = np.r_[True, (key[1:] != key[:-1]).any(1)]; i = np.flatnonzero(new); g.e = key[i]; g.el = np.array([rest[a:b].mean() for a, b in zip(i, np.r_[i[1:], len(key)])]); two = np.flatnonzero(~new); two = two[np.r_[True, np.diff(two) > 1]] if len(two) else two
        # bending over each inner edge: the four corners in the plane, weights of the mean curvature
        a, b = e[two - 1], e[two]; L = rest[two]; c0, c1 = opp[two - 1], opp[two]; same = one[a[:, 0]] == one[b[:, 0]]; b = np.where(same[:, None], b, b[:, ::-1])
        def cot(p, q, r): u, v = q - p, r - p; return (u * v).sum(-1) / np.maximum(np.abs(cr2(u, v)), 1e-10)
        p0, p1 = uv[a[:, 0]], uv[a[:, 1]]; q0, q1 = uv[b[:, 0]], uv[b[:, 1]]; A0 = .5 * np.abs(cr2(p1 - p0, uv[c0] - p0)); A1 = .5 * np.abs(cr2(q1 - q0, uv[c1] - q0))
        k01, k02, k03, k04 = cot(p0, p1, uv[c0]), cot(q0, q1, uv[c1]), cot(p1, p0, uv[c0]), cot(q1, q0, uv[c1]); K = np.stack([k03 + k04, k01 + k02, -k01 - k03, -k02 - k04], 1)
        s = np.sqrt(3 / np.maximum(A0 + A1, 1e-9)); g.b = np.stack([one[a[:, 0]], one[a[:, 1]], one[c0], one[c1]], 1); g.bk = K * s[:, None]; g.bs = np.minimum(g.stiff[a[:, 0]], g.stiff[c1]); ok = (np.abs(K) < 12).all(1); g.b, g.bk, g.bs = g.b[ok], g.bk[ok], g.bs[ok]
        used = np.zeros(len(uv), bool); used[g.e.ravel()] = True; g.used = used; rg = np.random.default_rng(3); o = rg.permutation(len(g.e)); g.e, g.el = g.e[o], g.el[o]; o = rg.permutation(len(g.b)); g.b, g.bk, g.bs = g.b[o], g.bk[o], g.bs[o]

    def pucker(g, by, edges=None):
        """thread draws a seam together: the cloth beside it stands up in small waves"""
        on = np.zeros(len(g.uv), bool)
        for k, i in g.edge.items():
            if edges is None or k in edges: on[g.one[i]] = True
        i = on[g.e].all(1); g.el[i] *= 1 - by * np.random.default_rng(5).uniform(.4, 1.6, i.sum())

    def finer(g):
        """every triangle becomes four"""
        f = g.f; n = len(g.uv); e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); m = len(f); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]
        mid = lambda q: np.concatenate([q, (q[u[:, 0]] + q[u[:, 1]]) / 2]); look = {tuple(k): n + i for i, k in enumerate(u.tolist())}; welded = (g.one != np.arange(n)).any()
        g.uv, g.x, g.v, g.stiff, g.pan = mid(g.uv), mid(g.x), mid(g.v), mid(g.stiff), np.concatenate([g.pan, g.pan[u[:, 0]]]); g.f = np.vstack([np.stack([f[:, 0], a, c], 1), np.stack([a, f[:, 1], b], 1), np.stack([c, b, f[:, 2]], 1), np.stack([a, b, c], 1)])
        ed = {}
        for k, i in g.edge.items(): q = np.empty(2 * len(i) - 1, int); q[::2] = i; q[1::2] = [look[tuple(sorted((int(p), int(r))))] for p, r in zip(i[:-1], i[1:])]; ed[k] = q
        g.edge = ed; s = {tuple(p) for p in g.sew.tolist()}; new = list(s); prev = g.sew.tolist()
        for (p, q), (r, t) in zip(prev[:-1], prev[1:]):
            k, l = tuple(sorted((p, r))), tuple(sorted((q, t)))
            if k in look and l in look: new.append((look[k], look[l]))
        g.sew = np.array(new); g.h /= 2; g.weld(welded)

    def normals(g):
        a, b, c = (g.x[g.f[:, k]] for k in range(3)); n = np.cross(b - a, c - a); o = np.zeros_like(g.x)
        for k in range(3): np.add.at(o, g.one[g.f[:, k]], n)
        return norm(o[g.one])


@njit(cache=True, fastmath=True)
def solve(x, v, act, sub, dt, grav, damp, push, e, el, ke, b, bk, bs, bt, kb, sew, ks, q, qn, hit, thick, mu, pairs, r, press, slack, pin, pz, calm=False, rounds=1):
    """ small steps with one round over all springs each: stiff cloth needs many small steps, not many rounds. Returns how far the edges are off."""
    p = x.copy()
    for step in range(sub):
        for i in range(len(act)):
            j = act[i]; m = 0.
            for k in range(3): v[j, k] = v[j, k] * damp + (push[i, k] - (grav if k == 2 else 0.)) * dt; m += v[j, k] ** 2
            m = min(1., 5. / np.sqrt(m + 1e-12))
            for k in range(3): v[j, k] *= m; p[j, k] = x[j, k]; x[j, k] += v[j, k] * dt
        for i in range(len(b)):
            i0, i1, i2, i3 = b[i, 0], b[i, 1], b[i, 2], b[i, 3]; c0, c1, c2, c3 = bk[i, 0], bk[i, 1], bk[i, 2], bk[i, 3]; w = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3; k = kb * bs[i]; k = k / (k * w + 1.)
            for a in range(3):
                l = (c0 * x[i0, a] + c1 * x[i1, a] + c2 * x[i2, a] + c3 * x[i3, a] - bt[i, a]) * k; x[i0, a] -= l * c0; x[i1, a] -= l * c1; x[i2, a] -= l * c2; x[i3, a] -= l * c3
        for h in range(len(e) * rounds):
            i = h % len(e); a, c = e[i, 0], e[i, 1]; dx, dy, dz = x[c, 0] - x[a, 0], x[c, 1] - x[a, 1], x[c, 2] - x[a, 2]; d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12; s = (d - el[i]) / d * .5
            if s < 0: s = s * press if d > el[i] * slack else s                        # woven cloth gives way when pushed together, up to a point
            else: s *= ke
            x[a, 0] += dx * s; x[a, 1] += dy * s; x[a, 2] += dz * s; x[c, 0] -= dx * s; x[c, 1] -= dy * s; x[c, 2] -= dz * s
        for i in range(len(sew)):
            a, c = sew[i, 0], sew[i, 1]
            for k in range(3): d = (x[c, k] - x[a, k]) * ks; x[a, k] += d; x[c, k] -= d
        for i in range(len(pairs)):
            a, c = pairs[i, 0], pairs[i, 1]; dx, dy, dz = x[c, 0] - x[a, 0], x[c, 1] - x[a, 1], x[c, 2] - x[a, 2]; d2 = dx * dx + dy * dy + dz * dz
            if d2 < r * r and d2 > 1e-14:
                d = np.sqrt(d2); s = (d - r) / d * .25; x[a, 0] += dx * s; x[a, 1] += dy * s; x[a, 2] += dz * s; x[c, 0] -= dx * s; x[c, 1] -= dy * s; x[c, 2] -= dz * s
                for k in range(3): m = ((x[a, k] - p[a, k]) - (x[c, k] - p[c, k])) * .15; x[a, k] -= m; x[c, k] += m
        for i in range(len(hit)):
            j = hit[i]; nx, ny, nz = qn[i, 0], qn[i, 1], qn[i, 2]; d = (x[j, 0] - q[i, 0]) * nx + (x[j, 1] - q[i, 1]) * ny + (x[j, 2] - q[i, 2]) * nz - thick
            if d < 0:
                d = max(d, -.004)
                if calm:                                                          # what was inside already is lifted out without gaining speed
                    t = (p[j, 0] - q[i, 0]) * nx + (p[j, 1] - q[i, 1]) * ny + (p[j, 2] - q[i, 2]) * nz - thick
                    if t < 0: t = max(t, d); p[j, 0] -= t * nx; p[j, 1] -= t * ny; p[j, 2] -= t * nz
                x[j, 0] -= d * nx; x[j, 1] -= d * ny; x[j, 2] -= d * nz; mx, my, mz = x[j, 0] - p[j, 0], x[j, 1] - p[j, 1], x[j, 2] - p[j, 2]; t = mx * nx + my * ny + mz * nz; mx -= t * nx; my -= t * ny; mz -= t * nz; m = np.sqrt(mx * mx + my * my + mz * mz) + 1e-12; s = min(1., mu * -d / m); x[j, 0] -= mx * s; x[j, 1] -= my * s; x[j, 2] -= mz * s
        for i in range(len(pin)): x[pin[i], 2] = pz[i]
        if calm and len(pin) > 8:                                             # and what is held doesn't slide off to one side: a neck opening stays over the neck
            m = 0.
            for i in range(len(pin)): m += x[pin[i], 0]
            m /= len(pin); m = m - .005 if m > .005 else m + .005 if m < -.005 else 0.
            for i in range(len(pin)): x[pin[i], 0] -= .1 * m
        for i in range(len(act)):
            j = act[i]
            for k in range(3): v[j, k] = (x[j, k] - p[j, k]) / dt
    m = 0.
    for i in range(len(e)): a, c = e[i, 0], e[i, 1]; d = np.sqrt((x[c, 0] - x[a, 0]) ** 2 + (x[c, 1] - x[a, 1]) ** 2 + (x[c, 2] - x[a, 2]) ** 2); m += abs(d / el[i] - 1)
    return m / len(e)


@njit(cache=True)
def crease(x, b, bk, mem, bt, give, rate):
    """cloth that was bent sharper than `give` (1/m, times the edge) keeps part of it: mem is what each edge remembers, bt what the bending springs pull to"""
    for i in range(len(b)):
        i0, i1, i2, i3 = b[i, 0], b[i, 1], b[i, 2], b[i, 3]; ax, ay, az = x[i1, 0] - x[i0, 0], x[i1, 1] - x[i0, 1], x[i1, 2] - x[i0, 2]; ux, uy, uz = x[i2, 0] - x[i0, 0], x[i2, 1] - x[i0, 1], x[i2, 2] - x[i0, 2]; wx, wy, wz = x[i3, 0] - x[i0, 0], x[i3, 1] - x[i0, 1], x[i3, 2] - x[i0, 2]
        nx, ny, nz = ay * uz - az * uy - (ay * wz - az * wy), az * ux - ax * uz - (az * wx - ax * wz), ax * uy - ay * ux - (ax * wy - ay * wx); m = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-20; nx /= m; ny /= m; nz /= m
        k = 0.
        for a, n in ((0, nx), (1, ny), (2, nz)): k += (bk[i, 0] * x[i0, a] + bk[i, 1] * x[i1, a] + bk[i, 2] * x[i2, a] + bk[i, 3] * x[i3, a]) * n
        o = k - mem[i]
        if o > give: mem[i] += rate * (o - give)
        elif o < -give: mem[i] += rate * (o + give)
        bt[i, 0], bt[i, 1], bt[i, 2] = mem[i] * nx, mem[i] * ny, mem[i] * nz


class Body:
    """what the cloth lies on: points with outward normals"""
    def __init__(s, p, n): s.p, s.n, s.t = p, n, cKDTree(p)
    def near(s, x): d, i = s.t.query(x, workers=24); return s.p[i], s.n[i], d


def run(g, body, steps, bend, weight=.4, sub=15, dt=1 / 60, grav=9.81, damp=.90, ks=0., thick=.0015, mu=.4, own=True, stretch=1., press=.5, slack=.93, wind=None, say="", every=4, pin=None, give=0., rate=.05, calm=False, rounds=1, carry=None):
    """body: Body or f(step) -> Body. carry: f(places, step) -> places, what the body under them does in this step: the cloth goes with it and only what is left over is for the springs. bend: N m (denim 1e-4, jersey 5e-6), weight: kg/m2, damp: what is left of the speed after a step of dt"""
    one = g.one; act = np.flatnonzero(g.used & (one == np.arange(len(one)))); x, v = g.x.copy(), g.v.copy(); r = g.h * .62; pairs = np.zeros((0, 2), np.int64); sew = g.sew if ks > 0 else g.sew[:0]; B = body; h = dt / sub; kb = bend * h * h / (weight * g.h ** 2 * .866)
    follow = pin[1] if pin is not None and callable(pin[1]) else None                       # pin: (corners, height) or (corners, f(step) -> heights)
    pi, pz = (np.asarray(pin[0], np.int64), np.broadcast_to(np.asarray(follow(0) if follow else pin[1], float), (len(pin[0]),)).copy()) if pin is not None else (np.zeros(0, np.int64), np.zeros(0))
    if getattr(g, 'mem', None) is None or len(g.mem) != len(g.b): g.mem = np.zeros(len(g.b)); g.fresh = True
    bt = np.zeros((len(g.b), 3))
    if give and g.fresh: crease(x, g.b, g.bk, g.mem, bt, 0., getattr(g, 'keep', 0.)); g.fresh = False
    if getattr(g, 'fold', None) is not None and not getattr(g, 'folded', False):                          # lines that are pressed in, such as where a collar turns over
        m = np.zeros(len(g.b)); crease(x, g.b, g.bk, m, bt, 0., 1.); k = g.fold(g.uv[g.b], g.pan[g.b]); g.mem[k] = m[k]; g.folded = True
    if g.mem.any(): crease(x, g.b, g.bk, g.mem, bt, 1e9, 0.)
    if own:
        import scipy.sparse as sp
        n = len(x); A = sp.coo_matrix((np.ones(len(g.e)), (g.e[:, 0], g.e[:, 1])), (n, n)).tocsr(); A = A + A.T; ring = (A + A @ A).tocsr(); ring.data[:] = 1
    for s in range(steps):
        if callable(body): B = body(s)
        if follow is not None: pz[:] = follow(s)
        if carry is not None: x[act] = carry(x[act], s)
        q, qn, d = B.near(x[act]); near = d < .035; w = wind(x[act], s) if wind is not None else np.zeros((len(act), 3))
        if own and s % every == 0: t = cKDTree(x[act]); pr = t.query_pairs(r * 1.35, output_type="ndarray"); pr = act[pr]; far = np.asarray(ring[pr[:, 0], pr[:, 1]]).ravel() == 0; pairs = pr[far].astype(np.int64)
        if give or g.mem.any(): crease(x, g.b, g.bk, g.mem, bt, give * g.h if give else 1e9, rate)
        err = solve(x, v, act, sub, h, grav, damp ** (1 / sub), w, g.e, g.el, stretch, g.b, g.bk, g.bs, bt, kb, sew, ks, q[near], qn[near], act[near], thick, mu, pairs, r, press, slack, pi, pz, calm, rounds)
        if say and (s % 50 == 49 or s == steps - 1): print("%s %d: stretch off %.2f%%, moves %.1f mm/s, %d own touches%s" % (say, s + 1, err * 100, np.linalg.norm(v[act], axis=1).mean() * 1e3, len(pairs), ", gap %.1f mm" % (1e3 * np.linalg.norm(x[g.sew[:, 0]] - x[g.sew[:, 1]], axis=1).mean()) if ks else ""), flush=True)
    q, qn, d = B.near(x[act]); d = ((x[act] - q) * qn).sum(1); print('   inside the body: %.2f%% of the corners, deepest %.1f mm' % ((d < -.001).mean() * 100, -d.min() * 1e3)) if say else None
    g.x, g.v = x[one], v[one]
