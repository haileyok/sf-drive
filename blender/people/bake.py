"""From the pieces of a made person to the files of the game: what nobody can see goes, four forms from fine to coarse, one atlas for the closest and one for the other three, and everything painted into them.
    py bake.py <name> ...     reads WORK/made/<name>.pkl, writes WORK/baked/<name>/ (forms.npz, pictures) """
import os, pickle, sys, time
import numpy as np
from numba import njit
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from forms import smooth
from mh import BI, BONES, PARENT, WORK, norm, normals, turn
from paint import KIND

BUD0 = dict(skin=4300, eye=240, hair=2600, plain=160, lining=300, frame=470, lens=96, straps=460, peak=150, phones=300, held=230, beard=620); PART0 = {2: 1700, 3: 2600, 4: 1700, 5: 700, 6: 700}
BUD2 = dict(skin=110, hair=76, eye=10, plain=0, lining=26, straps=20, peak=6, phones=10, held=12, beard=12); PART2 = {2: 56, 3: 190, 4: 110, 5: 24, 6: 40}
BUD1 = dict(skin=820, eye=40, hair=430, plain=20, lining=80, frame=0, lens=24, straps=96, peak=30, phones=44, held=44, beard=80); PART1 = {2: 300, 3: 620, 4: 460, 5: 110, 6: 130}


class Scene:
    def __init__(s, v, f): s.v, s.f = v.astype(np.float32), f; s.s = rs.EmbreeScene(); TriangleMesh(s.s, s.v[f])
    def hit(s, o, d, far): r = s.s.run(o.astype(np.float32), d.astype(np.float32), dists=np.broadcast_to(np.float32(far), len(o)).copy(), query="INTERSECT", output=1); return r["primID"], r["u"], r["v"], r["tfar"]
    def dark(s, o, d, far): return s.s.run(o.astype(np.float32), d.astype(np.float32), dists=np.full(len(o), far, np.float32), query="OCCLUDED") >= 0


def spots(n, seed=0):
    """directions of a half sphere round z, more of them near the middle"""
    i = np.arange(n) + .5; r = np.sqrt(i / n); a = i * 2.39996 + seed; return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)


def frame(n):
    s = np.where(n[:, 2] < 0, -1., 1.); a = -1 / (s + n[:, 2]); b = n[:, 0] * n[:, 1] * a; return np.stack([1 + s * n[:, 0] ** 2 * a, s * b, -s * n[:, 0]], 1), np.stack([b, s + n[:, 1] ** 2 * a, -n[:, 1]], 1)


def posed(J, turns):
    """matrices (24, 3, 4) for turns of single bones (against their parent)"""
    G = {}
    for b in BONES:
        R = turns.get(b, np.eye(3))
        if b not in PARENT: G[b] = (R, J[b]); continue
        Rp, op = G[PARENT[b]]; G[b] = (Rp @ R, op + Rp @ (J[b] - J[PARENT[b]]))
    return np.stack([np.c_[G[b][0], G[b][1] - G[b][0] @ J[b]] for b in BONES])


def move(M, x, W, n=None):
    T = np.tensordot(W, M, 1); y = np.einsum("nij,nj->ni", T[:, :, :3], x) + T[:, :, 3]; return y if n is None else (y, norm(np.einsum("nij,nj->ni", T[:, :, :3], n)))


def poses(J):
    x, z = [1, 0, 0], [0, 0, 1]
    return [np.tile(np.c_[np.eye(3), np.zeros(3)], (24, 1, 1)), posed(J, dict(uarmL=turn(z, -38), uarmR=turn(z, 38), thighL=turn(z, -9), thighR=turn(z, 9))), posed(J, dict(uarmL=turn(x, -30), uarmR=turn(x, 26), farmL=turn(x, -30), thighL=turn(x, 24), shinL=turn(x, 26), thighR=turn(x, -26), shinR=turn(x, 8))), posed(J, dict(uarmL=turn(x, 26), uarmR=turn(x, -30), farmR=turn(x, -30), thighR=turn(x, 24), shinR=turn(x, 26), thighL=turn(x, -26), shinL=turn(x, 8)))]


def islands(p, on, most):
    """hidden places smaller than `most` square metres stay: the inside of a fold, or one looks through the crack"""
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    f = p["f"]; h = np.flatnonzero(~on)
    if not len(h): return on
    g = f[h]; n = len(p["x"]); _, l = cg.connected_components(sp.coo_matrix((np.ones(2 * len(g)), (np.r_[g[:, 0], g[:, 1]], np.r_[g[:, 1], g[:, 2]])), (n, n)), False); l = l[g[:, 0]]; a = np.linalg.norm(np.cross(p["x"][g[:, 1]] - p["x"][g[:, 0]], p["x"][g[:, 2]] - p["x"][g[:, 0]]), axis=1) / 2; on = on.copy(); on[h] = np.bincount(l, a)[l] < most; return on


def seen(P, J, rays=40):
    """per piece: which triangles anybody can ever see"""
    at = np.cumsum([0] + [len(p["x"]) for p in P]); F = np.vstack([p["f"] + a for p, a in zip(P, at)]); X = np.vstack([p["x"] for p in P]); W = np.vstack([p["W"] for p in P]); n = np.zeros(len(F)); D = spots(rays)
    for M in poses(J):
        Y = move(M, X, W); S = Scene(Y, F); c = Y[F].mean(1); g = norm(np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]])); t, b = frame(g)
        for d in D: q = t * d[0] + b * d[1] + g * d[2]; n += ~S.dark(c + g * 6e-4, q, 3.)
    o = []; k = 0
    for p in P:
        f = p["f"]; m = n[k:k + len(f)] / rays; k += len(f); step = np.sqrt(np.linalg.norm(np.cross(p["x"][f[:, 1]] - p["x"][f[:, 0]], p["x"][f[:, 2]] - p["x"][f[:, 0]]), axis=1).mean()); N = len(p["x"]); c = np.maximum(np.bincount(f.ravel(), minlength=N), 1); q = np.zeros(N); np.add.at(q, f.ravel(), np.repeat(m, 3)); q /= c
        for _ in range(4): t = q[f].mean(1); q = np.zeros(N); np.add.at(q, f.ravel(), np.repeat(t, 3)); q /= c
        v = q > .012; r = max(1, int(round((.030 if p["kind"] == "hair" else .024) / step)))
        for _ in range(r): on = v[f].any(1); v[f[on].ravel()] = True
        # single islands go
        on = v[f].all(1); on = islands(p, on, .012 if p["part"] in (2, 3, 4) else .0008); v = q > .05                                              # and what the coarse forms need: not what one sees only from very few sides
        for _ in range(max(1, r // 2)): i = v[f].any(1); v[f[i].ravel()] = True
        o.append((on, v[f].all(1) & on))
    return o


def tool():
    """the simplifier; the wrapper does not say what its arguments are"""
    import ctypes as c, meshoptimizer as mo
    from meshoptimizer import simplifier as m
    P, Z, F = c.POINTER, c.c_size_t, c.c_float; g = m.lib.meshopt_simplifyWithAttributes; g.argtypes = [P(c.c_uint), P(c.c_uint), Z, P(F), Z, Z, P(F), Z, P(F), Z, P(c.c_ubyte), Z, F, c.c_uint, P(F)]; g.restype = Z; g = m.lib.meshopt_simplifySloppy; g.argtypes = [P(c.c_uint), P(c.c_uint), Z, P(F), Z, Z, Z, F, P(F)]; g.restype = Z; return mo


def reduced(v, f, n, folds=.35, prune=True, size=None):
    """fewer triangles between the same corners; folds: how much the way the surface looks counts beside its place"""
    if len(f) <= n: return v, f
    mo = tool(); prune = mo.SIMPLIFY_PRUNE if prune else 0
    u, i = np.unique(f, return_inverse=True); v = v[u]; f = i.reshape(-1, 3); a = normals(v, f).astype(np.float32); x = np.ascontiguousarray(v if size is None else size[u], np.float32); src = np.ascontiguousarray(f.ravel(), np.uint32); d = np.zeros_like(src); w = np.full(3, folds, np.float32); k = mo.simplify_with_attributes(d, src, x, a, w, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.08: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_with_attributes(d, src, x, a, w * .1, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.15: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_sloppy(d, src, x, target_index_count=int(n) * 3, target_error=1e3)
    f = d[:k].reshape(-1, 3).astype(int); u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3)


def cage(P, J):
    """the coarsest form: rings of few corners round legs, trunk, arms and head, as wide as what is worn there; 120 triangles"""
    X = np.vstack([p["x"][np.unique(p["f"])] for p in P]); W = np.vstack([p["W"][np.unique(p["f"])] for p in P]); own = np.concatenate([np.full(len(np.unique(p["f"])), i) for i, p in enumerate(P)]); prt = np.concatenate([np.full(len(np.unique(p["f"])), p["part"]) for p in P]); g = lambda *b: W[:, [BI[k] for k in b]].sum(1); arm = {S: g("uarm" + S, "farm" + S, "hand" + S) for S in "LR"}; leg = {S: g("thigh" + S, "shin" + S, "foot" + S, "toe" + S) for S in "LR"}; head = (g("head", "tail") > .5); over = np.isin(prt, (2, 3)) & (arm["L"] + arm["R"] < .5); low = X[over, 1].min() if over.any() else J["thighL"][1]; low = min(low, J["thighL"][1] + .02); V, F, Z = [], [], []; zone = [0]
    def ring(sel, c, a, b, k, turn_=0., reach=.05, ax=None, wide=1.06):
        """corners round c in the plane of a and b: as far out as the chosen places go that way"""
        ax = np.cross(a, b) if ax is None else ax; q = X[sel]; r = q - c; q = r[np.abs(r @ ax) < reach]; o = []
        for i in range(k):
            t = 2 * np.pi * (i + turn_) / k; d = a * np.cos(t) + b * np.sin(t); e = q @ d; side = np.abs(q @ np.cross(ax, d)); near = side < np.maximum(e, 0) * np.tan(np.pi / k) + .012; o.append(c + d * (np.percentile(e[near], 93) * wide if near.sum() > 3 else .03))
        V.extend(o); return list(range(len(V) - k, len(V)))
    def out(T, c):
        """triangles that look away from c"""
        for t in T: a, b, d = (V[i] for i in t); Z.append(zone[0]); F.append(t if np.cross(b - a, d - a) @ ((a + b + d) / 3 - c) > 0 else t[::-1])
    def tube(A, B): k = len(A); c = np.mean([V[i] for i in A + B], 0); out([t for i in range(k) for t in ((A[i], B[i], A[(i + 1) % k]), (A[(i + 1) % k], B[i], B[(i + 1) % k]))], c)
    def tip(A, p): V.append(np.asarray(p, float)); c = np.mean([V[i] for i in A], 0); out([(A[i], len(V) - 1, A[(i + 1) % len(A)]) for i in range(len(A))], c * .8 + V[-1] * .2)
    x, y, z = np.eye(3); trunk = (arm["L"] + arm["R"] < .45) & ~head & ((X[:, 1] > low - .01)); sh = J["uarmL"][1]; mid = lambda h: np.array([0, h, np.median(X[trunk & (np.abs(X[:, 1] - h) < .04), 2])]); wa = J["spine"][1] + .02; R = [ring(trunk, mid(h), x, z, 5, .75, .035) for h in (low + .02, wa if wa - low < .3 else (low + wa) / 2, sh - .17)] + [ring((arm["L"] + arm["R"] < .8) & ~head, mid(sh - .06) + [0, .065, 0], x, z, 5, .75, .035, wide=1.)]
    for i in R[0]: V[i][1] = low
    [tube(a, b) for a, b in zip(R[:-1], R[1:])]; cone = len(F); tip(R[-1], J["head"] + [0, .03, 0]); cone = np.arange(cone, len(F))   # judged by its shoulder side, not by the neck
    for S, d in (("L", -1), ("R", 1)):
        zone[0] = 1; s = (leg[S] > .5) & (X[:, 1] < low + .12); top = low + .05; at = lambda h: np.array([np.interp(h, [J["foot" + S][1], J["shin" + S][1], J["thigh" + S][1]], [J[k + S][0] for k in ("foot", "shin", "thigh")]), h, np.interp(h, [J["foot" + S][1], J["shin" + S][1], J["thigh" + S][1]], [J[k + S][2] for k in ("foot", "shin", "thigh")])]); hs = (top, max(J["shin" + S][1] - .02, .3) if top > .62 else top * .55, .085); Q = [ring(s, at(h), x, z, 3, .25, .04, wide=1.18) for h in hs]; [tube(b, a) for a, b in zip(Q[:-1], Q[1:])]; f = X[s & (X[:, 1] < .10)]; toe = f[:, 2].max(); m = f[:, 0].mean(); k = len(V); V.extend([np.array([m - .045, 0, toe - .02]), np.array([m + .045, 0, toe - .02]), np.array([m, 0, f[:, 2].min()])]); a = Q[-1]; a = sorted(a, key=lambda i: V[i][2]); back, fr = a[0], sorted(a[1:], key=lambda i: V[i][0]); out([(k, k + 1, fr[1]), (k, fr[1], fr[0]), (k + 2, k, fr[0]), (k + 1, k + 2, fr[1]), (k + 2, fr[0], back), (k + 2, back, fr[1])], np.array([m, .03, f[:, 2].mean()]))
        zone[0] = 2 + (d > 0); a = norm(J["hand" + S] - J["uarm" + S]); e1 = norm(np.cross(a, z)); e2 = np.cross(a, e1); s = arm[S] > .5; Q = [ring(s, c, e1, e2, 3, .5, .04, a, 1.15) for c in (J["uarm" + S] + a * .05, J["hand" + S] - a * .03)]; [tube(p, q) for p, q in zip(Q[:-1], Q[1:])]; cap = J["uarm" + S] + [-d * .055, .030, 0]; V.append(cap); zone[0] += 3; out([(Q[0][i], len(V) - 1, Q[0][(i + 1) % 3]) for i in range(3)], J["uarm" + S] + a * .06); zone[0] -= 3; tip(Q[-1], X[s][np.argmax(X[s] @ a)])
    zone[0] = 4; h = X[head]; c0 = J["head"]; Q = [ring(head, np.array([0, u, c0[2] + .02]), x, z, 5, .75, .03) for u in (min(h[:, 1].min() + .03, J["head"][1] + .01), J["_top"][1] - .10, J["_top"][1] - .035)]; [tube(a, b) for a, b in zip(Q[:-1], Q[1:])]; tip(Q[-1], [0, h[:, 1].max(), c0[2] + .0]); V, F = np.array(V), np.array(F); T = cKDTree(X); o = []
    bc = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, .5], [.5, 2, 2], [2, .5, 2]]); bc /= bc.sum(1)[:, None]
    # and belongs to the piece that one sees there from outside
    at = np.cumsum([0] + [len(p["x"]) for p in P]); G = np.vstack([p["f"] + k for p, k in zip(P, at)]); of = np.concatenate([np.full(len(p["f"]), k) for k, p in enumerate(P)]); c = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); pc = []; Z = np.array(Z); xs = np.vstack([p["x"] for p in P]); w_ = np.vstack([p["W"] for p in P])[G].mean(1); s_ = lambda *k: w_[:, [BI[i] for i in k]].sum(1); (aL, aR), hd = [s_("uarm" + S, "farm" + S, "hand" + S) for S in "LR"], s_("head", "tail")
    lg = s_("thighL", "shinL", "footL", "toeL", "thighR", "shinR", "footR", "toeR"); ym = xs[G].mean(1)[:, 1]; H = [np.flatnonzero(q) for q in (((aL + aR < .5) | (ym > sh - .09)) & (hd < .7), lg > .4, aL > .3, aR > .3, hd > .5)]; C = [Scene(xs, G[h]) for h in H]                          # seen against its own part of the body only
    for b in bc:
        bt = np.tile(b, (len(F), 1)); bt[cone, 1] *= .35; bt /= bt.sum(1)[:, None]; m = (V[F] * bt[:, :, None]).sum(1); q = own[T.query(m, workers=8)[1]].copy()
        for i in range(5): z_ = np.flatnonzero(Z == i); k = C[i].hit(m[z_] + c[z_] * .12, -c[z_], .30)[0]; q[z_[k >= 0]] = of[H[i][k[k >= 0]]]
        pc.append(q)
    pc = np.array([np.bincount(a).argmax() for a in np.stack(pc, 1)])
    for i in (2, 3): pc[Z == i + 3] = np.bincount(pc[np.flatnonzero(Z == i)[:6]]).argmax()                   # the arm's end in the shoulder is sleeve
    for i in np.unique(pc): u, a = np.unique(F[pc == i], return_inverse=True); o.append((P[i], V[u], a.reshape(-1, 3)))
    return o


def domes(p, k):
    """eyes of a few triangles: k of them each, a shallow dome in the lids"""
    V, F = [], []; x = p["x"][np.unique(p["f"])]
    for s in (-1, 1):
        q = x[x[:, 0] * s > 0]; A = np.c_[2 * q, np.ones(len(q))]; c = np.linalg.lstsq(A, (q * q).sum(1), rcond=None)[0]; r = np.sqrt(c[3] + (c[:3] ** 2).sum()); c = c[:3]; a = 2 * np.pi * (np.arange(k) + .5) / k; t = np.radians(58); n = len(V); V.append(c + [0, 0, r]); V.extend(c + r * np.array([np.sin(t) * np.cos(b), np.sin(t) * np.sin(b), np.cos(t)]) for b in a); F.extend((n, n + 1 + i, n + 1 + (i + 1) % k) for i in range(k))
    return np.array(V), np.array(F)


def ledge(p, k):
    """the ledge inside a collar with k stations"""
    m = len(p["x"]) // 2; i = np.round(np.linspace(0, m - 1, k)).astype(int); v = np.vstack([p["x"][i], p["x"][m + i]]); j = np.arange(k - 1); f = np.vstack([np.stack([j, j + 1, k + j], 1), np.stack([j + 1, k + j + 1, k + j], 1)]); g = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); f[g[:, 1] < 0] = f[g[:, 1] < 0][:, ::-1]; return v, f


def shut(v, f, r):
    """rims that lie on one another (lips) become one, or the coarse form gapes there"""
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = len(v); k = np.sort(e, 1); _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True); b = np.unique(e[i[c == 1]]); p = cKDTree(v[b]).query_pairs(r, output_type="ndarray")
    if not len(p): return f
    p = b[p]; _, l = cg.connected_components(sp.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (n, n)), False); first = np.full(l.max() + 1, n); np.minimum.at(first, l, np.arange(n)); f = first[l][f]; return f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def low(P, vis, bud, part, extra=1., form=0):
    """the pieces with few triangles"""
    o = []; plainer = form > 1
    for p, (on, m) in zip(P, vis):
        f = p["f"][on]
        if p["part"] == 5: f = f[(p["A"][f, 2] != 2).all(1)]                      # laces are painted on
        if form: f = f[(p["A"][f, 2] != 8).all(1)]                               # from 9 m on no thickness of cloth
        if not len(f) or form and p["kind"] == "frame": continue                  # a wire of 2 mm is nothing at 9 m
        if p["kind"] == "wisps":
            if form == 0: o.append((p, p["x"], p["f"])); continue
            m = 2 * p["stations"] - 1; k = np.flatnonzero((np.bincount(p["strip"]) == m) & (p["sort"][np.unique(p["strip"], return_index=True)[1]] == 0))[::4]; at = np.searchsorted(p["strip"], k); h = p["stations"] - 1; pick = np.array([0, 2, h, h + 2, 2 * h]); T = np.array([[0, 1, 2], [2, 1, 3], [1, 4, 3]]); V = p["x"][(at[:, None] + pick)].reshape(-1, 3); f = np.vstack([T + 5 * i for i in range(len(k))]); g = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]); wr = (g * p["n"][(at[:, None] + pick)].reshape(-1, 3)[f[:, 0]]).sum(1) < 0; f[wr] = f[wr][:, ::-1]; o.append((p, V, f)); continue
        if form and p["kind"] == "eye": o.append((p, *domes(p, 8 if form == 1 else 4))); continue
        if p["kind"] == "sill": o.append((p, *ledge(p, (26, 14, 7)[form]))); continue
        n = bud.get(p["kind"], part.get(p["part"], 300)); n = int(n * extra); u, i = np.unique(f, return_inverse=True); v = p["x"][u]; f = i.reshape(-1, 3)
        if form and p["kind"] == "skin": f = shut(v, f, .0045); u2, i = np.unique(f, return_inverse=True); u, v = u[u2], v[u2]; f = i.reshape(-1, 3)
        if p["kind"] == "hair" and p.get("style") in ("afro", "curly"):               # the curls themselves are for the picture: the form is the soft cloud round them
            e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); c = np.bincount(e.ravel(), minlength=len(v))[:, None]
            for _ in range(60 if p["style"] == "afro" else 10): v = .4 * v + .6 * np.stack([np.bincount(np.r_[e[:, 0], e[:, 1]], np.r_[v[e[:, 1], j], v[e[:, 0], j]], len(v)) for j in range(3)], 1) / np.maximum(c, 1)
            v = v + normals(v, f) * (.0030 if p["style"] == "afro" else .0010)
        if p["kind"] == "skin":                                                     # face and hands get their own share
            W = p["W"][u]; big_ = v.copy(); big_ += (W[:, BI["head"]] * ((2.6, 3.0, 3.4)[form] - 1))[:, None] * (v - v[W[:, BI["head"]] > .9].mean(0))
            for s in "LR":                                                      # one mesh, no seams: seen larger, head and hands keep more
                k = W[:, BI["hand" + s]]
                if (k > .9).any(): big_ += (k * .9)[:, None] * (v - v[k > .9].mean(0))
            v, f = reduced(v, f, n, .12 if plainer else .5, size=big_)
        else: v, f = reduced(v, f, n, .10 if plainer else .35, p["kind"] != "eye")
        o.append((p, v, f))
    return o


def worn_over(P, i):
    """what lies over the piece i"""
    p = P[i]; return [q for q in P[i + 1:] if q["part"] in (2, 3, 4) and q["kind"] not in ("plain", "hair", "beard", "sill") and not (p["kind"] == "lining" == q["kind"])] if p["kind"] == "lining" or p["part"] in (0, 2, 4, 5) and p["kind"] != "sill" else []


def bare(W): return W[:, [BI["head"], BI["handL"], BI["handR"]]].sum(1) > .4


def limb(W): return W[:, [BI[k + s] for k in ("uarm", "farm", "hand") for s in "LR"]].sum(1)


def tuck(x, over, gap, most=.02, times=2, free=None, arm=None):
    """corners that come through the cloth above them go back under it, `gap` deep. An arm only goes under a sleeve, never into the vest it hangs beside; arm: how much of a corner belongs to an arm"""
    x = x.copy(); arm = np.zeros(len(x)) if arm is None else arm; which_ = [np.flatnonzero(arm <= .5), np.flatnonzero(arm > .5)]
    for _ in range(times):
        for q in over:
            if "_out" not in q: o = np.flatnonzero((q["A"][:, 2] != 8) & (q["A"][:, 2] != 5)); l = limb(q["W"][o]); q["_out"] = [o[l < .65], o[l > .35]]; q["_kt"] = [cKDTree(q["x"][k]) if len(k) else None for k in q["_out"]]
            for w, o, t in zip(which_, q["_out"], q["_kt"]):
                if t is None or not len(w): continue
                d, i = t.query(x[w], workers=8); i = o[i]; n = q["n"][i] * (-1 if q["kind"] == "lining" else 1); g = ((x[w] - q["x"][i]) * n).sum(1); beside = np.sqrt(np.maximum(d * d - g * g, 0)); m = np.maximum(g + gap, 0) * (d < most) * smooth(.012, .006, g) * smooth(.012, .006, beside)
                if free is not None: m = m * ~free[w]
                x[w] -= n * m[:, None]
    return x


def below(v, f, over, gap, rounds=3, arm=None):
    """coarse triangles are chords: where one of a lower layer cuts through one of the cloth above, it goes further in. over: [(corners, triangles, arm share)]"""
    v = v.copy()
    if not over or not len(f): return v
    at = np.cumsum([0] + [len(a) for a, _, _ in over]); S = Scene(np.vstack([a for a, _, _ in over]), np.vstack([b + c for (_, b, _), c in zip(over, at)])); al = np.concatenate([c for _, _, c in over])[S.f].mean(1); own = np.zeros(len(f)) if arm is None else arm[f].mean(1); G = norm(np.cross(S.v[S.f[:, 1]] - S.v[S.f[:, 0]], S.v[S.f[:, 2]] - S.v[S.f[:, 0]])); B = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float); B /= B.sum(1)[:, None]
    for _ in range(rounds):
        n = normals(v, f); need = np.zeros(len(v))
        for b in B:
            p = (v[f] * b[None, :, None]).sum(1); m = norm((n[f] * b[None, :, None]).sum(1)); i, _, _, t = S.hit(p - m * .016, m, .030); s = t - .016; e = np.where((i >= 0) & (s < gap) & ((G[i] * m).sum(1) > .3) & (np.abs(al[i] - own) < .6), gap - s, 0); [np.maximum.at(need, f[:, k], np.where(b[k] > .1, e, 0)) for k in range(3)]
        if need.max() < 1e-4: break
        v -= n * np.minimum(need, .012)[:, None]
    return v


def skinning(p, v):
    d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, 5, workers=8); k = 1 / (d + .002) ** 2; return (p["W"][i] * k[..., None]).sum(1) / k.sum(1)[:, None]


def facing(p, v, f, cage_=False):
    """normals of a coarse form; where its own cancel out or turn away, those of the fine surface"""
    n = normals(v, f); d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, workers=8); m = p["n"][i]; k = (n * m).sum(1); bad = ~(k > .3); n = norm(np.where(bad[:, None], m, n)); z = np.linalg.norm(n, axis=1) < .5; n[z] = norm(v[z] - v.mean(0)); return n


SHARE = dict(sill=.3, skin=1.5, hair=1.9, beard=1.9, wisps=1.9, eye=2.2, plain=.8, lining=.35)


Z = np.eye(3); FB = np.array([Z[2], -Z[2]]); SIX = np.vstack([Z, -Z])
CELL, ROWS = 8, 16                                                                # l3: one colour for each triangle, in the picture's first rows


def atlas(sets, size, pad, scale, taken=None):
    """sets: per form a list of (piece, v, f) -> per form (V, F, UV, N, number of piece per triangle)"""
    from unwrap import charts, cut, pack
    C, M = [], []; out = [[[], [], [], [], [], 0] for _ in sets]
    for si, S in enumerate(sets):
        for p, v, f in S:
            if p["kind"] == "wisps":                                              # a dozen of them painted, the others use the same picture
                ids = np.unique(p["strip"][f]) if len(v) == len(p["x"]) else None; st = p["strip"][cKDTree(p["x"]).query(v)[1]]; first = {}
                for k in np.unique(st):
                    t = np.flatnonzero(st[f[:, 0]] == k); u, g = cut(f, t); kind = p["sort"][p["strip"] == k][0]; key = (kind, len(u), k % (14 if kind == 0 else 5)); n = p["n"][cKDTree(p["x"]).query(v[u])[1]]; half = (len(u) - 1) // 2; mid = np.vstack([(v[u][:half] + v[u][half:2 * half]) / 2, v[u][-1:]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; w = np.linalg.norm(v[u][:half] - v[u][half:2 * half], axis=1) / 2; x = np.vstack([np.c_[-w, d[:-1]], np.c_[w, d[:-1]], [[0, d[-1]]]])
                    if key not in first: first[key] = len(C); C.append((g, x * (SHARE["wisps"] * scale[si])))
                    M.append((si, p, v[u], g, n, first[key]))
                continue
            c8 = p["A"][p.setdefault("_kd", cKDTree(p["x"])).query(v[f].mean(1), workers=8)[1], 2] == 8; w = SHARE.get(p["kind"], 1.); X = [(np.flatnonzero(~c8), w), (np.flatnonzero(c8), w * .5)]; nv = normals(v, f) if si == 2 else facing(p, v, f)
            if p["kind"] == "skin": W = skinning(p, v); h = (W[:, BI["head"]] > .5)[f].all(1); hn = (W[:, BI["handL"]] + W[:, BI["handR"]] > .5)[f].all(1); X = [(np.flatnonzero(h), 2.5 if si == 0 else 2.0), (np.flatnonzero(hn), 1.25), (np.flatnonzero(~h & ~hn), .9)]
            for t, k in X:
                if not len(t): continue
                u, g = cut(f, t)
                for _, u2, g2, x in charts(v[u], g, FB if p["part"] in (2, 3, 4) else SIX): M.append((si, p, v[u][u2], g2, nv[u][u2], len(C))); C.append((g2, x * (k * scale[si])))
    s, uv, fill = pack(C, size, pad, 1, taken)
    for si, p, v, f, n, c in M: o = out[si]; o[0].append(v); o[1].append(f + o[5]); o[2].append(uv[c] / size); o[3].append(n); o[4].append(np.full(len(f), id(p))); o[5] += len(v)
    print("      atlas %d: %d parts, %.0f%% filled, %.2f mm a texel" % (size, len(C), fill * 100, 1000 / s), flush=True); return [[np.vstack(o[0]), np.vstack(o[1]), np.vstack(o[2]), np.vstack(o[3]), np.concatenate(o[4])] for o in out]


def cells(cage_, A, pic, size):
    """l3 with one colour for each triangle: the mean of what one sees of l1 there. Writes into the free rows of the pictures"""
    V = np.vstack([v for _, v, _ in cage_]); at = np.cumsum([0] + [len(v) for _, v, _ in cage_]); F = np.vstack([f + a for (_, _, f), a in zip(cage_, at)]); I = np.concatenate([np.full(len(f), id(p)) for p, _, f in cage_]); v1, f1, u1, n1, i1 = A; S = Scene(v1, f1); u, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True); N = normals(u, inv.ravel()[F])[inv.ravel()]; c = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); rg = np.random.default_rng(1); w = rg.dirichlet(np.ones(3), 160); O = [[], [], [], [], []]
    for t in range(len(F)):
        q = w @ V[F[t]]; k, a, b, _ = S.hit(q + c[t] * .12, np.tile(-c[t], (len(q), 1)), .30); ok = (k >= 0); ok[ok] &= i1[k[ok]] == I[t]
        if ok.sum() < 4: j = np.flatnonzero(i1 == I[t]); j = j[cKDTree(v1[f1[j]].mean(1)).query(q)[1]]; a, b = np.full(len(q), 1 / 3), np.full(len(q), 1 / 3); k = j; ok = np.ones(len(q), bool)
        uv = u1[f1[k[ok]]]; uv = uv[:, 0] * (1 - a[ok] - b[ok])[:, None] + uv[:, 1] * a[ok][:, None] + uv[:, 2] * b[ok][:, None]; x, y = np.clip((uv * size).astype(int), 0, size - 1).T; X, Y = t % (size // CELL) * CELL, t // (size // CELL) * CELL
        for name in ("colour", "tint", "hollow"): pic[name][Y:Y + CELL, X:X + CELL] = pic[name][y, x].mean(0)
        pic["bump"][Y:Y + CELL, X:X + CELL] = [.5, .5, pic["bump"][y, x, 2].mean()]; O[0].append(V[F[t]]); O[1].append(np.arange(3) + 3 * t); O[2].append(np.tile([(X + CELL / 2) / size, (Y + CELL / 2) / size], (3, 1))); O[3].append(N[F[t]]); O[4].append(I[t])
    return [np.vstack(O[0]), np.array(O[1]), np.vstack(O[2]), np.vstack(O[3]), np.array(O[4])]


@njit(cache=True)
def raster(uv, f, R, tri, bar, e, empty):
    """which triangle covers a texel and where; with e < 0 a little beyond its edges, but then only where nothing is yet"""
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]] * R - .5, uv[f[t, 1]] * R - .5, uv[f[t, 2]] * R - .5; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9: continue
        for y in range(max(0, int(np.floor(min(a[1], b[1], c[1])))), min(R - 1, int(np.ceil(max(a[1], b[1], c[1])))) + 1):
            for x in range(max(0, int(np.floor(min(a[0], b[0], c[0])))), min(R - 1, int(np.ceil(max(a[0], b[0], c[0])))) + 1):
                v = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d; w = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d; u = 1 - v - w
                if u >= e and v >= e and w >= e and (not empty or tri[y, x] < 0): tri[y, x] = t; bar[y, x, 0] = u; bar[y, x, 1] = v; bar[y, x, 2] = w


def bake(d, forms, size, ss, vis, rays=56, dim=0., lips=True):
    """forms: list of [V, F, UV, N, piece id per triangle] that share one atlas -> the four pictures"""
    P = d["pieces"]; by = {id(p): p for p in P}; R = size * ss; at = np.cumsum([0] + [len(q[0]) for q in forms]); V = np.vstack([q[0] for q in forms]); F = np.vstack([q[1] + a for q, a in zip(forms, at)]); U = np.vstack([q[2] for q in forms]); N = np.vstack([q[3] for q in forms]); I = np.concatenate([q[4] for q in forms]); form = np.concatenate([np.full(len(q[1]), k) for k, q in enumerate(forms)]); tri = np.full((R, R), -1, np.int64); bar = np.zeros((R, R, 3)); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, 0., False); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, -.02, True); on = tri >= 0; T = tri[on]; B = bar[on][..., None]; p = (V[F[T]] * B).sum(1); n = norm((N[F[T]] * B).sum(1)); m = len(T); col, tint, rough, high = np.zeros((m, 3)), np.zeros(m), np.zeros(m), np.zeros(m); nh, xh, wh = n.copy(), p.copy(), np.zeros((m, 24), np.float32); Jw = type("w", (), d["wearer"])
    for q in P:
        k = np.flatnonzero(I[T] == id(q))
        if not len(k): continue
        hf = q["f"]; hf = hf if lips or q["part"] in (1, 7) else hf[q["much"]] if q["part"] == 0 else hf[(q["A"][hf, 2] != 8).all(1)]; S = Scene(q["x"], hf); gn = norm(np.cross(q["x"][hf[:, 1]] - q["x"][hf[:, 0]], q["x"][hf[:, 2]] - q["x"][hf[:, 0]])); best = np.full(len(k), 9.); pr = np.full(len(k), -1); uu, vv = np.zeros(len(k)), np.zeros(len(k)); reach = .03
        for s in ((1, -1) if q["part"] != 5 else (0,)): i, a, b, t = S.hit(p[k] - n[k] * s * 1e-4, n[k] * s, reach) if s else S.hit(p[k] + n[k] * .007, -n[k], reach); ok = (i >= 0); ok[ok] &= (gn[i[ok]] * n[k][ok]).sum(1) > .1; ok &= t < best; best[ok], pr[ok], uu[ok], vv[ok] = t[ok], i[ok], a[ok], b[ok]
        miss = np.flatnonzero(pr < 0)
        if len(miss):                                                               # nothing along the normal: the nearest place that looks the same way
            c = cKDTree(q["x"][hf].mean(1)); j = c.query(p[k][miss], 6, workers=8)[1]; g = np.einsum("mkj,mj->mk", gn[j], n[k][miss]); pr[miss] = j[np.arange(len(miss)), (g > .1).argmax(1)]; uu[miss] = vv[miss] = 1 / 3
        w = np.stack([1 - uu - vv, uu, vv], 1)[..., None]; f = hf[pr]; X = (q["x"][f] * w).sum(1); M = norm((q["n"][f] * w).sum(1)); Q = q["A"][f]; pr_ = 2 * np.pi * np.array([.165, .055, .055, .08, .08, 1e3, 1e3, 1e3, 1e3, 1e3])[np.clip(Q[:, 0, 2].astype(int), 0, 9)][:, None]; Q[:, :, 0] = Q[:, :1, 0] + (Q[:, :, 0] - Q[:, :1, 0] + pr_ / 2) % pr_ - pr_ / 2; A = (Q * w).sum(1); A[:, 2] = q["A"][f[:, 0], 2]; Wt = (q["W"][f] * w).sum(1); r = np.full(len(k), 9.)
        if "rimpts" in q: r = q.setdefault("_rt", cKDTree(q["rimpts"])).query(A[:, 4:7], workers=8)[0]; r = np.where((A[:, 2] == 5) | (A[:, 2] == 8), 9., r)
        if "collar" in q: c5 = A[:, 2] == 5; r[c5] = q.setdefault("_rc", cKDTree(q["collar"]["rim"])).query(X[c5], workers=8)[0]
        kd, look = q["paint"] if isinstance(q.get("paint"), tuple) else (q["kind"], q.get("paint", {})); info = dict(x=X, n=M, A=A, W=Wt, rim=r, piece=q, w=Jw, face=q.get("face")); look = look if lips or q["part"] not in (0, 7) else dict(look, far=form[T][k] == 1); info["lips"] = (q["lips"][f] * w[..., 0]).sum(1) if "lips" in q else None; c, t, ro, h = KIND[kd](info, **look); M = norm(.5 * M + .5 * n[k]) if q["kind"] in ("hair", "beard") else M; col[k], tint[k], rough[k], high[k] = c * np.where(t > .5, .5, 1.)[:, None] if False else c * (1 - .5 * t)[:, None], t, ro, h; nh[k], xh[k], wh[k] = M, X, Wt
    # directions of the picture on the low form
    a, b, c = F[:, 0], F[:, 1], F[:, 2]; e1, e2 = V[b] - V[a], V[c] - V[a]; u1, u2 = U[b] - U[a], U[c] - U[a]; dt = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; dt = np.where(np.abs(dt) < 1e-12, 1e-12, dt); Tu = (e1 * u2[:, 1:2] - e2 * u1[:, 1:2]) / dt[:, None]; Tv = (e2 * u1[:, 0:1] - e1 * u2[:, 0:1]) / dt[:, None]; mu, mv = np.linalg.norm(Tu, axis=1)[T] / R, np.linalg.norm(Tv, axis=1)[T] / R; tu, tv = norm(Tu[T]), norm(Tv[T]); H = np.full((R, R), np.nan); H[on] = high
    def slope(ax):
        f_, b_ = np.roll(H, -1, ax) - H, H - np.roll(H, 1, ax); return np.nan_to_num(np.nanmean(np.stack([f_, b_]), 0))[on]
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); hu, hv = slope(1) / np.maximum(mu, 1e-6), slope(0) / np.maximum(mv, 1e-6)
    z = np.maximum((nh * n).sum(1), .25); g = nh / z[:, None] - n; gu, gv = (g * tu).sum(1) - np.clip(hu, -1.2, 1.2), (g * tv).sum(1) - np.clip(hv, -1.2, 1.2); cs = (tu * tv).sum(1); dn = np.maximum(1 - cs * cs, .2); ax_, bx_ = (gu - cs * gv) / dn, (gv - cs * gu) / dn; nx, ny = np.clip(ax_, -1, 1), np.clip(-bx_, -1, 1)
    # sky: from the fine surface, at rest and with the arms away
    keep = np.zeros((R, R), bool); st = ss; keep[st // 2::st, st // 2::st] = True; kk = keep[on]; X = np.vstack([q["x"] for q in P]); W = np.vstack([q["W"] for q in P]); o = np.cumsum([0] + [len(q["x"]) for q in P]); Fh = np.vstack([q["f"][v[0]] + a for q, a, v in zip(P, o, vis)]); sky = np.zeros(kk.sum()); xs, ns, ws = xh[kk], nh[kk], wh[kk]; ws = ws / np.maximum(ws.sum(1, keepdims=True), 1e-6); D = spots(rays)
    arms = [BI[k + s] for k in ("uarm", "farm", "hand") for s in "LR"]; af = W[Fh][:, :, arms].sum(2).mean(1) > .4; ap = ws[:, arms].sum(1) > .3
    for M, share in zip(poses(d["J"])[:2], (.4, .6)):
        Y = move(M, X, W); y, q = move(M, xs, ws, ns); t, b = frame(q)
        for S, g in ((Scene(Y, Fh[af]), ap), (Scene(Y, Fh[~af]), ~ap)):               # arms swing: their shade is the sun's business, not the picture's
            for r in D: sky[g] += share * ~S.dark(y[g] + q[g] * .0016, t[g] * r[0] + b[g] * r[1] + q[g] * r[2], .75)
    sky /= rays; hr = np.isin(I[T][kk], [id(q) for q in P if q["part"] == 1]); sky[hr] = sky[hr] ** .7
    if dim: sky = np.maximum(sky, np.where(np.isin(I[T][kk], [id(q) for q in P if q["part"] == 0]), .55, dim))
    def down(x, k=None):
        """mean over the finer texels that are painted, then the empty ones take their nearest neighbour"""
        x = x.reshape(m, -1); c = np.zeros((R, R, x.shape[1])); c[on] = x; w = on.reshape(size, ss, size, ss).sum((1, 3)); c = c.reshape(size, ss, size, ss, -1).sum((1, 3)) / np.maximum(w, 1)[..., None]; i = distance_transform_edt(w == 0, return_distances=False, return_indices=True); return c[i[0], i[1]]
    sk = np.zeros((size, size)); ok = np.zeros((size, size), bool); yy, xx = np.nonzero(on); yy, xx = yy[kk] // ss, xx[kk] // ss; sk[yy, xx] = sky; ok[yy, xx] = True; i = distance_transform_edt(~ok, return_distances=False, return_indices=True); sk = sk[i[0], i[1]]
    from scipy.ndimage import grey_closing
    sk = np.maximum(sk, grey_closing(sk, 9) - .30)                             # what is below comes through the fine cloth by a millimetre here and there: no black dots of that
    return dict(colour=np.clip(down(col), 0, 1), tint=down(tint)[..., 0], bump=np.concatenate([down(np.stack([nx, ny], 1)) * .5 + .5, down(rough)], 2), hollow=sk)


def enough(v, f, W):
    """the format's weights: three bones, heaviest first, in 127ths"""
    i = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, i, 1); w[w < .02] = 0; w /= w.sum(1, keepdims=True); q = np.round(w * 127).astype(int); q[:, 2] = np.minimum(q[:, 2], 42); q[:, 1] = np.minimum(q[:, 1], (127 - q[:, 2]) // 2); q[:, 1] = np.maximum(q[:, 1], q[:, 2]); return i, q


def main(name):
    t0 = time.time(); say = lambda s: print("   %5.0f s  %s" % (time.time() - t0, s), flush=True); d = pickle.load(open(WORK + f"made/{name}.pkl", "rb")); P = [p for p in d["pieces"] if len(p["f"])]; d["pieces"] = P; J = d["J"]; out = WORK + f"baked/{name}/"; os.makedirs(out, exist_ok=True)
    # from the outside inwards: nothing comes through the cloth above it
    for i in reversed(range(len(P))):
        q = P[i]; ov = worn_over(P, i)
        if ov:
            q["x"] = tuck(q["x"], ov, .0022, free=bare(q["W"]) if q["part"] == 0 else None, arm=limb(q["W"])); q["n"] = normals(q["x"], q["f"])
            for k in ("_kd", "_kt", "_out"): q.pop(k, None)
    vis = seen(P, J); say("seen: " + ", ".join("%s %.0f%%" % (p["kind"], 100 * v[0].mean()) for p, v in zip(P, vis)))
    vis = [(np.ones(len(v[0]), bool),) * 2 if p["kind"] in ("wisps", "sill") else v for p, v in zip(P, vis)]
    for p, v in zip(P, vis): p["much"] = v[1][v[0]]; p["f"] = p["f"][v[0]]                                  # from here on only what can be seen exists
    P = [p for p in P if len(p["f"])]; d["pieces"] = P; vis = [(np.ones(len(p["f"]), bool), None) for p in P]; big = [p for p in P if p["kind"] not in ("plain", "wisps", "frame", "lens")]; L = []
    for k, (bud, part, most, gap, reach) in enumerate(((BUD0, PART0, 15700, .004, .03), (BUD1, PART1, 2950, .009, .03), (BUD2, PART2, 590, .014, .03))):
        S = P if k < 2 else big; extra = sum(len(p["f"]) if k == 0 else 3 * int((np.bincount(p["strip"]) > 0).sum() / 4 * .85) for p in S if p["kind"] == "wisps" and k < 2) + sum((50, 26, 12)[k] for p in S if p["kind"] == "sill"); ask = sum(bud.get(p["kind"], part.get(p["part"], 0)) for p in S if p["kind"] not in ("wisps", "sill")); share = (most - extra) / ask
        for _ in range(6):
            l = low(S, [(p["much"] if k else np.ones(len(p["f"]), bool), None) for p in S], bud, part, share, k); n = sum(len(f) for _, _, f in l)
            if n <= most: break
            share *= .97 * most / n
        o = []; F_ = {id(p): (v, f, limb(skinning(p, v))) for p, v, f in l}
        for p, v, f in reversed(l):
            ov = worn_over(P, next(i for i, q in enumerate(P) if q is p))
            if ov: free = bare(skinning(p, v)) if p["part"] == 0 else None; am = F_[id(p)][2]; v0 = tuck(v, ov, gap, reach, 2, free, am); v1 = below(v0, f, [(F_[id(q)][0], F_[id(q)][1][:, ::-1], F_[id(q)][2]) if q["kind"] == "lining" else F_[id(q)] for q in ov if id(q) in F_], (.0025, .004, .006)[k], arm=am) if p["kind"] != "lining" else v0; v = v1 if free is None else np.where((free & (skinning(p, v)[:, BI["neck"]] < .2))[:, None], v0, v1); F_[id(p)] = (v, f, am)
            o.append((p, v, f))
        o.reverse()
        L.append(o); say("l%d %d: %s" % (k, n, " ".join("%s %d" % (p["kind"], len(f)) for p, _, f in l)))
    L.append(cage([p for p in big if p["kind"] not in ("lining", "eye", "wisps", "sill")], J)); say("l3 %d" % sum(len(f) for _, _, f in L[-1]))
    A0 = atlas(L[:1], 1024, 3, [1.]); free = np.zeros((512, 512), bool); free[:ROWS] = True; A1 = atlas(L[1:3], 512, 2, [1., .42], free); say("unwrapped"); by = {id(p): p for p in P}; R = {}
    for k, (A, size, ss) in enumerate(((A0, 1024, 2), (A1, 512, 3))):
        pic = bake(d, A, size, ss, vis, dim=.14 + .14 * k, lips=k == 0); say("painted %d" % size)
        if k: A1.append(cells(L[3], A1[0], pic, 512))
        for a, x in pic.items(): R[f"{a}{k}"] = x.astype(np.float32)
    forms = {}
    for k, (V, F, U, N, I) in enumerate(A0 + A1):
        part = np.zeros(len(V), int); W = np.zeros((len(V), 24))
        for i in np.unique(I): u = np.unique(F[I == i]); part[u] = by[i]["part"]; W[u] = skinning(by[i], V[u])
        forms |= {f"v{k}": V, f"f{k}": F, f"u{k}": U, f"n{k}": N, f"p{k}": part, f"w{k}": W}
    np.savez(out + "baked.npz", **R, **forms); say("done"); return d


if __name__ == "__main__":
    for n in sys.argv[1:]: main(n)
