"""The solver of the girl's clothes (blender/player/cloth.py) for a garment that begins as a form instead of flat pieces: rest lengths are those of the form."""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../player"))
from cloth import run as solve_run       # noqa
from mh import norm, normals


class Sheet:
    """x: where it hangs, r: the form (rest), f: triangles; swap: the solver has z up"""
    def __init__(g, r, f, h, stiff=None, longer=None):
        """longer: per edge factor of the rest length f(a, b) -> (n,)"""
        g.r, g.f, g.h = r.astype(float), f, h; g.x = g.r.copy(); g.v = np.zeros_like(g.x); n = len(r); g.one = np.arange(n); g.used = np.zeros(n, bool); g.used[f.ravel()] = True; g.sew = np.zeros((0, 2), int); g.stiff = np.ones(n) if stiff is None else stiff; g.longer = longer; g.springs()

    def springs(g):
        f, r = g.f, g.r; e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); opp = np.r_[f[:, 2], f[:, 0], f[:, 1]]; key = np.sort(e, 1); o = np.lexsort((key[:, 1], key[:, 0])); key, opp = key[o], opp[o]; new = np.r_[True, (key[1:] != key[:-1]).any(1)]; i = np.flatnonzero(new); g.e = key[i]; a, b = r[g.e[:, 0]], r[g.e[:, 1]]; g.el = np.linalg.norm(b - a, axis=1)
        if g.longer is not None: g.el = g.el * g.longer(a, b)
        two = np.flatnonzero(~new); k = key[two]; c0, c1 = opp[two - 1], opp[two]; p0, p1, q0, q1 = r[k[:, 0]], r[k[:, 1]], r[c0], r[c1]
        def cot(p, q, s): u, v = q - p, s - p; return (u * v).sum(-1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=-1), 1e-10)
        A0, A1 = (.5 * np.linalg.norm(np.cross(p1 - p0, q - p0), axis=1) for q in (q0, q1)); k01, k02, k03, k04 = cot(p0, p1, q0), cot(p0, p1, q1), cot(p1, p0, q0), cot(p1, p0, q1); K = np.stack([k03 + k04, k01 + k02, -k01 - k03, -k02 - k04], 1); s = np.sqrt(3 / np.maximum(A0 + A1, 1e-9))
        g.b = np.stack([k[:, 0], k[:, 1], c0, c1], 1); g.bk = K * s[:, None]; g.bs = np.minimum(g.stiff[k[:, 0]], g.stiff[k[:, 1]]); ok = (np.abs(K) < 12).all(1); g.b, g.bk, g.bs = g.b[ok], g.bk[ok], g.bs[ok]; rg = np.random.default_rng(3); o = rg.permutation(len(g.e)); g.e, g.el = g.e[o], g.el[o]; o = rg.permutation(len(g.b)); g.b, g.bk, g.bs = g.b[o], g.bk[o], g.bs[o]; g.e = g.e.astype(np.int64); g.b = g.b.astype(np.int64)

    def finer(g, A):
        """every triangle becomes four; A goes along"""
        f = g.f; n = len(g.r); e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); m = len(f); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]; mid = lambda q: np.concatenate([q, (q[u[:, 0]] + q[u[:, 1]]) / 2]); g.r, g.x, g.v, g.stiff = mid(g.r), mid(g.x), mid(g.v), mid(g.stiff); g.f = np.vstack([np.stack([f[:, 0], a, c], 1), np.stack([a, f[:, 1], b], 1), np.stack([c, b, f[:, 2]], 1), np.stack([a, b, c], 1)]); g.h /= 2; n = len(g.r); g.one = np.arange(n); g.used = np.ones(n, bool); g.springs(); g.mem = None; B = mid(A)
        if A.shape[1] > 6: from forms import PERIOD; r = PERIOD[np.clip(A[u[:, 0], 2].astype(int), 0, 9)]; a0 = A[u[:, 0], 0]; a1 = a0 + (A[u[:, 1], 0] - a0 + r / 2) % r - r / 2; m_ = (a0 + a1) / 2; B[len(A):, 0] = (m_ + r / 2) % r - r / 2; B[len(A):, 2] = A[u[:, 0], 2]        # not from one end of the round to the other through its middle
        return B

    def normals(g): return normals(g.x, g.f)


ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])        # page axes -> the solver's (z up): (x, y, z) -> (x, -z, y)


class Dressed:
    """the body and the pieces worn below, each with its own nearest places; beyond the rim of a piece it does not count"""
    def __init__(s, lay): s.lay = [(p, n, cKDTree(p)) for p, n in lay]

    def near(s, x):
        p, n, t = s.lay[0]; d, i = t.query(x, workers=8); q, m, D = p[i], n[i], d; gap = ((x - q) * m).sum(1)
        for p, n, t in s.lay[1:]:
            d, i = t.query(x, workers=8); g = ((x - p[i]) * n[i]).sum(1); beside = np.sqrt(np.maximum(d * d - g * g, 0)); ok = (beside < .007) & (d < .03) & (g < gap) & (g > -.012); q, m, D, gap = np.where(ok[:, None], p[i], q), np.where(ok[:, None], n[i], m), np.where(ok, d, D), np.where(ok, g, gap)
        return q, m, D


def run(g, body, steps, bend, pin=None, **k):
    """body: list of (points, normals), or f(step) -> such a list, in the page's axes"""
    to = lambda q: q @ ZUP.T; wrap = lambda b: Dressed([(to(p), to(n)) for p, n in b]); B = (lambda s: wrap(body(s))) if callable(body) else wrap(body); g.x, g.v = to(g.x), to(g.v); solve_run(g, B, steps, bend, pin=pin, calm=True, **(dict(rounds=3) | k)); g.x, g.v = g.x @ ZUP, g.v @ ZUP


def armed(w): from mh import BI; return w.P.W24[:, [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]].sum(1)


def sleeved(w, q):
    """how much the corners of a piece belong to an arm, asked in the pose with the arms apart"""
    if len(q.get("_arm", ())) != len(q["x0"]): u = np.unique(w.f); q["_arm"] = armed(w)[u][cKDTree(w.P.v0[u]).query(q["x0"], workers=8)[1]]
    return q["_arm"]


def thicker(w, v, lay, slope=.45, reach=.075):
    """how far the clothes worn below stand off every corner of the body, never steeper than slope: a waistband has no edge for what is worn over it. v: body in the pose, lay: (points, normals, how much each belongs to an arm): a hand beside wide trousers does not grow thicker by them"""
    n = normals(v, w.f); o = np.zeros(len(v)); u = np.unique(w.f); own = armed(w)[u]
    for q, m, arm in lay:
        _, k = np.unique(np.round(q / .008).astype(int), axis=0, return_index=True); q, m, arm = q[k], m[k], arm[k]; d, i = cKDTree(q).query(v[u], 56, workers=8, distance_upper_bound=reach); ok = np.isfinite(d); i = np.where(ok, i, 0); ok &= np.abs(arm[i] - own[:, None]) < .6; r = q[i] - v[u][:, None]; g = (r * n[u][:, None]).sum(-1); ok &= (np.maximum(d, 0) ** 2 - g * g < .019 ** 2) & ((m[i] * n[u][:, None]).sum(-1) > .25) & (g > 0); o[u] = np.maximum(o[u], np.where(ok, g, 0).max(1))
    e = np.unique(np.sort(np.vstack([w.f[:, [0, 1]], w.f[:, [1, 2]], w.f[:, [2, 0]]]), 1), axis=0); l = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) * slope
    for _ in range(14): a, b = o[e[:, 0]] - l, o[e[:, 1]] - l; np.maximum.at(o, e[:, 1], a); np.maximum.at(o, e[:, 0], b)
    k = np.zeros(len(v)); np.add.at(k, e.ravel(), 1); low = o.copy()
    for _ in range(4): s = np.zeros(len(v)); np.add.at(s, e[:, 0], o[e[:, 1]]); np.add.at(s, e[:, 1], o[e[:, 0]]); o = np.maximum(.5 * o + .5 * s / np.maximum(k, 1), low - .0015)
    return o


def steady(n, own):
    """directions of a surface that was moved outwards; where it folded over on the way, those of the body itself"""
    return np.where((n * own).sum(1)[:, None] < .4, own, n)


def place(v, src):
    """corners, middles of edges, middles of triangles: src says of which corners"""
    two = src[:, 0] == src[:, 2]; return np.where(two[:, None], (v[src[:, 0]] + v[src[:, 1]]) / 2, v[src].mean(1))


def bridged(p, n, wide=.080, deep=.30):
    """places near the middle that lie in a hollow of their level come out to the line a taut cloth takes round the body there"""
    a = np.arange(96) / 96 * 2 * np.pi; D = np.stack([np.sin(a), np.cos(a)], 1); s = p[:, [0, 2]] @ D.T; y = p[:, 1]; o = np.argsort(y); so = s[o]
    lv = np.round(y / .004).astype(int); H = {l: so[np.searchsorted(y[o], l * .004 - .012):np.searchsorted(y[o], l * .004 + .012)].max(0) for l in np.unique(lv)}; dp = np.stack([H[l] for l in lv]) - s; k = dp.argmin(1); best = dp[np.arange(len(p)), k]; d = np.stack([D[k, 0], 0 * y, D[k, 1]], 1); on = (np.abs(p[:, 0]) < wide) & ((best > .003) | ((n * d).sum(1) < .7)) & (best < deep); q, m = p.copy(), n.copy(); q[on] += d[on] * (best[on] - .002)[:, None]; m[on] = norm(d[on] + [0, 1, 0] * np.clip(n[on][:, 1:2], -.3, .3)); return q, m, on


class Moving:
    """the body between the pose of its mesh (0) and the resting pose of the crowd (1), with some bending on the way"""
    def __init__(s, w, hide=None, inner=(), stumps=(), cleft=False):
        """cleft: the hollows between the two halves of the body below the waist are bridged, as a shirt bridges them: cloth over them would be drawn in"""
        from mh import FING, BONES
        s.w = w; P = w.P; s.keep = np.ones(len(w.p), bool) if hide is None else ~hide; src = w.src[s.keep]; f = w.f; s.more = 0
        if inner: o0, o1 = (thicker(w, v, [(q[a], q[b], q["arm1"] if a == "x1" and "arm1" in q else sleeved(w, q)) for q in inner]) for v, a, b in ((P.v0, 'x0', 'n0'), (P.v, 'x1', 'n1'))); s.more = (o1 - o0)[src].mean(1)[:, None]
        else: o0 = o1 = np.zeros(len(P.v))
        put = lambda v, o: v + normals(v, f) * o[:, None]; v0, v1 = put(P.v0, o0), put(P.v, o1)
        s.p0, s.p1 = place(v0, src), place(v1, src); s.n0, s.n1 = (steady(norm(normals(v, f)[src].sum(1)), norm(normals(u, f)[src].sum(1))) for v, u in ((v0, P.v0), (v1, P.v))); s.W = w.W[s.keep]; s.J0, s.J1 = P.J0, P.J; s.across = None
        if cleft:
            lo = [BONES.index(b) for b in ("hips", "thighL", "thighR")]; k = np.flatnonzero(s.W[:, lo].sum(1) > .6); (a0, m0, c0), (a1, m1, c1) = bridged(s.p0[k], s.n0[k]), bridged(s.p1[k], s.n1[k]); on = c0 | c1; k = k[on]; s.across = (k, a0[on], m0[on], a1[on], m1[on]); s.p0[k], s.n0[k], s.p1[k], s.n1[k] = s.across[1:]
        # arms and legs without hands and feet go on as they are for a while: an end of cloth cannot slip off them
        for b, e in stumps:
            i = BONES.index(b); t = ((s.p0 - P.J0[b]) @ norm(P.J0[e] - P.J0[b])) / np.linalg.norm(P.J0[e] - P.J0[b]); k = np.flatnonzero((s.W[:, i] > .45) & (t > .86) & (t < 1.02)); W_ = np.zeros((len(k), s.W.shape[1])); W_[:, i] = 1
            for a in range(1, 9):
                for n_, (p, n, J) in enumerate(((s.p0, s.n0, P.J0), (s.p1, s.n1, P.J))):
                    ax = norm(J[e] - J[b]); q = p[k] + ax * (.016 * a); m = norm(n[k] - ax * (n[k] @ ax)[:, None])
                    if n_: s.p1, s.n1 = np.vstack([s.p1, q]), np.vstack([s.n1, m])
                    else: s.p0, s.n0 = np.vstack([s.p0, q]), np.vstack([s.n0, m])
                s.W = np.vstack([s.W, W_]); s.more = s.more if np.isscalar(s.more) else np.vstack([s.more, s.more[k]])
        # turns of the bones that carry one pose into the other, for the way between
        s.M = []
        for i, b in enumerate(BONES):
            m = P.W24[:, i] > .85
            if m.sum() < 12: s.M.append((np.eye(3), np.zeros(3))); continue
            a, c = P.v0[m], P.v[m]; ma, mc = a.mean(0), c.mean(0); U, _, Vt = np.linalg.svd((a - ma).T @ (c - mc)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T; s.M.append((R, mc - R @ ma))
        s.names = BONES

    @staticmethod
    def dressed(w, inner, cleft=False):
        """the wearer with what is worn below counted as body, in the pose of the forms; cleft: with the hollows of the seat bridged"""
        import copy
        from mh import BI
        if not inner and not cleft: return w
        b = copy.copy(w); b.p, b.n = w.p.copy(), w.n.copy()
        if inner: o = thicker(w, w.P.v0, [(q["x0"], q["n0"], sleeved(w, q)) for q in inner]); v = w.P.v0 + normals(w.P.v0, w.f) * o[:, None]; b.p, b.n = place(v, w.src), steady(norm(normals(v, w.f)[w.src].sum(1)), w.n)
        if cleft: k = np.flatnonzero(w.W[:, [BI["hips"], BI["thighL"], BI["thighR"]]].sum(1) > .6); b.p[k], b.n[k], _ = bridged(b.p[k], b.n[k])
        b.t = cKDTree(b.p); b._g = None; return b

    def at(s, t, more=(), flex=None):
        """t: 0 .. 1; in between on circles, not on straight lines. flex: {bone: (axis, degrees)}, joints bent on top of that"""
        if flex: pass
        elif t <= 0: p, n = s.p0, s.n0
        elif t >= 1: p, n = s.p1, s.n1
        if flex or 0 < t < 1:
            from mh import turn, PARENT; G = {}; X = {}
            for i, b in enumerate(s.names):
                R1, _ = s.M[i]; a = np.arccos(np.clip((np.trace(R1) - 1) / 2, -1, 1)); ax = np.array([R1[2, 1] - R1[1, 2], R1[0, 2] - R1[2, 0], R1[1, 0] - R1[0, 1]]); R = np.eye(3) if a < 1e-4 else turn(ax, np.degrees(a) * t); j = s.J0[b]
                if b not in PARENT: o = j * (1 - t) + s.J1[b] * t
                else: Rp, op = G[PARENT[b]]; o = op + Rp @ (j - s.J0[PARENT[b]])
                X[b] = X.get(PARENT.get(b), np.eye(3)) @ (turn(*flex[b]) if flex and b in flex else np.eye(3)); G[b] = (X[b] @ R, o)
            M = np.stack([np.c_[G[b][0], G[b][1] - G[b][0] @ s.J0[b]] for b in s.names]); T = np.tensordot(s.W, M, 1); p = np.einsum("nij,nj->ni", T[:, :, :3], s.p0 + s.n0 * s.more * t) + T[:, :, 3]; n = norm(np.einsum("nij,nj->ni", T[:, :, :3], s.n0))
            if s.across is not None: k, a0, m0, a1, m1 = s.across; p[k], n[k] = a0 * (1 - t) + a1 * t, norm(m0 * (1 - t) + m1 * t)
        return [(p, n)] + list(more)
