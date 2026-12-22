"""From the pieces of a made person to the files of the game: what nobody can see goes, four forms from fine to coarse, one atlas for the closest and one for the other three, and everything painted into them.
    py bake.py <name> ...     reads WORK/made/<name>.pkl, writes WORK/baked/<name>/ (forms.npz, pictures) """
import os, pickle, sys, time
import numpy as np
from numba import njit
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from forms import loops, smooth
from garments import evened
from mh import BI, BONES, PARENT, WORK, norm, normals, turn
from paint import KIND
from wraps import coarser

BUD0 = dict(skin=4300, eye=240, hair=2600, plain=160, lining=420, frame=470, lens=96, straps=460, peak=150, phones=300, held=230, beard=620, scarf=1300, scarfend=700, tie=210, knot=130, turban=1500, headscarf=2300); PART0 = {2: 1700, 3: 2600, 4: 1700, 5: 700, 6: 700}
BUD2 = dict(skin=110, hair=76, eye=10, plain=0, lining=26, straps=20, peak=6, phones=10, held=12, beard=12, scarf=40, scarfend=24, tie=12, knot=4, turban=46, headscarf=80); PART2 = {2: 56, 3: 190, 4: 110, 5: 24, 6: 40}
BUD1 = dict(skin=820, eye=40, hair=430, plain=20, lining=80, frame=0, lens=24, straps=96, peak=30, phones=44, held=44, beard=80, scarf=190, scarfend=90, tie=28, knot=12, turban=210, headscarf=380); PART1 = {2: 300, 3: 620, 4: 460, 5: 110, 6: 130}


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
        v = q > .012; r = max(1, int(round((.030 if p["kind"] == "hair" else .045 if any(q["kind"] == "neck" for q in P) and p["part"] == 2 else .024) / step)))   # under a roll neck one looks from above
        for _ in range(r): on = v[f].any(1); v[f[on].ravel()] = True
        # single islands go
        on = v[f].all(1); on = islands(p, on, .012 if p["part"] in (2, 3, 4) else .0008); v = q > .05                                              # and what the coarse forms need: not what one sees only from very few sides
        for _ in range(max(1, r // 2)): i = v[f].any(1); v[f[i].ravel()] = True
        o.append((on, v[f].all(1) & on))
    return o


def covered(P, vis, near=(.035, .022, .030), far=(.034, .105, .095)):
    """skin and shirts that lie deep under cloth go, although a ray through the neck or a sleeve can find them: when they move they would come through. Deep is farther than `far` from every edge of that cloth, and it lies close: under an open jacket one looks in a hand wide. Three numbers: skin, tops, trousers"""
    for a, p in enumerate(P):
        if p["part"] not in (0, 2, 4) or p["kind"] in ("sill", "plain") or vis[a][0].all() and p["part"] == 2: continue
        x, f, gone = p["x"], p["f"], np.zeros(len(p["x"]), bool)
        for q in P[a + 1:]:
            if q["part"] not in ((2, 3, 4) if p["part"] == 0 else (3,)) or q["kind"] in ("plain", "sill", "lining"): continue
            u = np.unique(q["f"]); d, i = cKDTree(q["x"][u]).query(x, workers=8); i = u[i]; e = cKDTree(q["x"][np.unique(rims(q["f"]))]).query(x, workers=8)[0]; gone |= (d < near[p["part"] // 2]) & (((q["x"][i] - x) * p["n"]).sum(1) > -.004) & ((q["n"][i] * p["n"]).sum(1) > .2) & (e > far[p["part"] // 2])
        g = gone[f].all(1) & (((bare(p["W"]) | (p["W"][:, [BI["neck"], BI["head"]]].sum(1) > .25))[f].any(1) == 0) if p["part"] == 0 else True); n = (vis[a][0] & g).sum(); vis[a] = (vis[a][0] & ~g, vis[a][1] & ~g); n and print("      %s: %d more triangles deep under cloth" % (p["kind"], n))
    return vis


def tool():
    """the simplifier; the wrapper does not say what its arguments are"""
    import ctypes as c, meshoptimizer as mo
    from meshoptimizer import simplifier as m
    P, Z, F = c.POINTER, c.c_size_t, c.c_float; g = m.lib.meshopt_simplifyWithAttributes; g.argtypes = [P(c.c_uint), P(c.c_uint), Z, P(F), Z, Z, P(F), Z, P(F), Z, P(c.c_ubyte), Z, F, c.c_uint, P(F)]; g.restype = Z; g = m.lib.meshopt_simplifySloppy; g.argtypes = [P(c.c_uint), P(c.c_uint), Z, P(F), Z, Z, Z, F, P(F)]; g.restype = Z; return mo


def reduced(v, f, n, folds=.35, prune=True, size=None, fast=None):
    """fewer triangles between the same corners; folds: how much the way the surface looks counts beside its place; fast: corners that stay"""
    if len(f) <= n: return v, f
    mo = tool(); prune = mo.SIMPLIFY_PRUNE if prune else 0
    u, i = np.unique(f, return_inverse=True); v = v[u]; f = i.reshape(-1, 3); a = normals(v, f).astype(np.float32); x = np.ascontiguousarray(v if size is None else size[u], np.float32); src = np.ascontiguousarray(f.ravel(), np.uint32); d = np.zeros_like(src); w = np.full(3, folds, np.float32); lock = None if fast is None else np.isin(u, fast).astype(np.uint8); k = mo.simplify_with_attributes(d, src, x, a, w, vertex_lock=lock, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.08: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_with_attributes(d, src, x, a, w * .1, vertex_lock=lock, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.15: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_sloppy(d, src, x, target_index_count=int(n) * 3, target_error=1e3)
    f = d[:k].reshape(-1, 3).astype(int); g = norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])); back = (g * a[f].sum(1)).sum(1) < -1.2; f[back] = f[back][:, ::-1]          # some turn over on the way: nobody would see them, and there would be a hole
    u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3)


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
        if p["kind"] == "curls":                                                    # cards: all of them, then a few larger ones
            if form > 1: continue
            k = np.arange(0, len(p["x"]) // 4, 5 if form else 1); V = p["x"].reshape(-1, 4, 3)[k]; c = V.mean(1, keepdims=True); V = c + (V - c) * (1.8 if form else 1); T = p["f"].reshape(-1, 2, 3)[k] + 4 * (np.arange(len(k)) - k)[:, None, None]; p.setdefault("cards", {})[form] = (p["A"].reshape(-1, 4, 7)[k].reshape(-1, 7), p["n"].reshape(-1, 4, 3)[k].reshape(-1, 3)); o.append((p, V.reshape(-1, 3), T.reshape(-1, 3))); continue
        if p["kind"] == "wisps":
            if form == 0: o.append((p, p["x"], p["f"])); continue
            m = 2 * p["stations"] - 1; k = np.flatnonzero((np.bincount(p["strip"]) == m) & (p["sort"][np.unique(p["strip"], return_index=True)[1]] == 0))[::4]; at = np.searchsorted(p["strip"], k); h = p["stations"] - 1; pick = np.array([0, 2, h, h + 2, 2 * h]); T = np.array([[0, 1, 2], [2, 1, 3], [1, 4, 3]]); V = p["x"][(at[:, None] + pick)].reshape(-1, 3); f = np.vstack([T + 5 * i for i in range(len(k))]); g = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]); wr = (g * p["n"][(at[:, None] + pick)].reshape(-1, 3)[f[:, 0]]).sum(1) < 0; f[wr] = f[wr][:, ::-1]; o.append((p, V, f)); continue
        if form and p["kind"] == "eye": o.append((p, *domes(p, 8 if form == 1 else 4))); continue
        if "sheet" in p: o.append((p, *coarser(p, form))); continue
        if p["kind"] == "sill": o.append((p, *ledge(p, (26, 14, 7)[form]))); continue
        n = bud.get(p["kind"], part.get(p["part"], 300)); n = int(n * extra); u, i = np.unique(f, return_inverse=True); v = p["x"][u]; f = i.reshape(-1, 3)
        if form and p["kind"] == "skin": f = shut(v, f, .0045); u2, i = np.unique(f, return_inverse=True); u, v = u[u2], v[u2]; f = i.reshape(-1, 3)
        if "cloud" in p: v, f = p["cloud"]                                          # the curls themselves are for the picture: the form is the soft cloud round them
        if p["kind"] == "skin":                                                     # face and hands get their own share
            W = p["W"][u]; v0 = v; v = upright(p, v); big_ = v.copy(); big_ += (W[:, BI["head"]] * ((2.6, 3.0, 3.4)[form] - 1))[:, None] * (v - v[W[:, BI["head"]] > .9].mean(0))
            if form < 2 and "face" in p:                                        # and in the face mouth, eyes and nose: a lip of one row of triangles is no lip
                q_ = p["face"]; lp = upright(p, p["x"][p["lips"] > .5]).mean(0); lx = np.stack([np.abs(v[:, 0]), v[:, 1], v[:, 2]], 1)
                for c, r_, s_ in ((lp, (.032, .017, .03), 2.6), (np.array([q_["ex"], q_["ey"], q_["ez"]]), (.022, .014, .03), 1.6), (q_["tip"], (.018, .018, .03), 1.0)): m_ = c[0] < .01; d_ = (v if m_ else lx) - c; big_ += (s_ * (1, .6)[form] * np.exp(-((d_ / r_) ** 2).sum(1)))[:, None] * np.where([True, True, True], v - (c if m_ else np.stack([np.sign(v[:, 0]) * c[0], 0 * v[:, 0] + c[1], 0 * v[:, 0] + c[2]], 1)), 0)
            for s in "LR":                                                      # one mesh, no seams: seen larger, head and hands keep more
                k = W[:, BI["hand" + s]]
                if (k > .9).any(): big_ += (k * .9)[:, None] * (v - v[k > .9].mean(0))
            v, f = reduced(v0, f, n, .12 if plainer else .5, size=big_)
        else:
            size = fast = None
            if form < 2 and p["part"] in (2, 3) and p["kind"] not in ("sill", "lining"):          # the rim round the neck is seen against the skin: round, not square
                t = v[:, 1].max(); z = v[v[:, 1] > t - .02, 2].mean(); r = np.hypot(v[:, 0], v[:, 2] - z); k = smooth(.15, .07, r) * smooth(t - .15, t - .07, v[:, 1]); size = v + (k * (1.9, .8)[form])[:, None] * (v - [0, t - .03, z]); m = (32, 12)[form]; h = np.flatnonzero((r < .135) & (v[:, 1] > t - .15)); b = np.floor((np.arctan2(v[h, 0], v[h, 2] - z) / 2 / np.pi + .5) * m).astype(int) % m; q = h[np.lexsort((-v[h, 1], b))]; fast = q[np.unique(np.sort(b), return_index=True)[1]]
            if form < 2 and p["part"] == 5: r = [q for q in loops(f) if len(q) > 24]; fast = np.concatenate([q[np.round(np.linspace(0, len(q), (22, 10)[form], endpoint=False)).astype(int)] for q in r]) if r else None          # the opening of a shoe is a clean line
            v, f = reduced(v, f, n, .10 if plainer else .35, p["kind"] != "eye", size=size, fast=fast)
        o.append((p, v, f))
    for i, (p, v, f) in enumerate(o):                                            # without the thickness between them the lining ends at the edge of the cloth, or one sees through the gap
        up = next((q for q in reversed(o[:i]) if q[0]["part"] == p["part"] and q[0]["kind"] not in ("lining", "sill")), None) if p["kind"] == "lining" else None
        if up is None: continue
        e, g = rims(up[2]), np.unique(rims(f))
        if not len(e) or not len(g): continue
        a, b = up[1][e[:, 0]], up[1][e[:, 1]]; d = b - a; t = np.clip(((v[g][:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(1), 1e-12), 0, 1); c = a + d * t[..., None]; l = np.linalg.norm(c - v[g][:, None], axis=-1); k = l.argmin(1); on = l[np.arange(len(g)), k] < .028; v = v.copy(); v[g[on]] = c[np.flatnonzero(on), k[on]]; o[i] = (p, v, f)
    return o


def rims(f):
    """edges with cloth on one side only"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); return u[c == 1]


def unsilled(P):
    """an open jacket over a top needs no ledge round the neck: one looks at its lining and at the top. The ledge would only cut through that"""
    lined_ = any(p["kind"] == "lining" and p["part"] == 3 for p in P)
    for p in P if lined_ else []:                                                # its hems turned in are too thin to be seen, and come through
        if p["part"] == 2 and p["kind"] not in ("lining", "sill", "plain"): p["f"] = p["f"][(p["A"][p["f"], 2] != 8).all(1)]
    return [p for p in P if not (p["kind"] == "sill" and p["part"] == 3 and lined_ and any(q["part"] == 2 for q in P))]


def hidden(P):
    """a lining, and the turned-in side of a jacket, only where one can see it: what lies deeper than the top below would come through that in spikes"""
    tops = [p for p in P if p["part"] == 2 and p["kind"] not in ("lining", "sill", "plain")]
    if not tops: return
    X, N = (np.vstack([p[k][o] for p, o in zip(tops, [np.unique(p["f"][(p["A"][p["f"], 2] != 8).all(1)]) for p in tops])]) for k in "xn"); T = cKDTree(X)
    for q in P:
        if q["part"] != 3 or q["kind"] in ("sill", "plain"): continue
        if q["kind"] == "lining":                                                 # where the cloth is folded sharply, single corners of its inside stand out
            f, x = q["f"], q["x"]; e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); u, v = np.vstack([e, e[:, ::-1]]).T; n = np.maximum(np.bincount(u, minlength=len(x)), 1)[:, None]; b = np.zeros(len(x), bool); b[rims(f).ravel()] = True
            for _ in range(6): m = np.stack([np.bincount(u, x[v, j], len(x)) for j in range(3)], 1) / n - x; x = x + m * (.6 * smooth(.0012, .0035, np.linalg.norm(m, axis=1)) * ~b)[:, None]
            q["x"] = x; q["n"] = normals(x, f)
        f = q["f"]; k = np.ones(len(f), bool) if q["kind"] == "lining" else (q["A"][f, 2] == 8).all(1)
        if not k.any(): continue
        c = q["x"][f[k]].mean(1); d, i = T.query(c, 4, workers=8); g = ((c[:, None] - X[i]) * N[i]).sum(-1); beside = np.sqrt(np.maximum(d ** 2 - g ** 2, 0)).min(1); gone = np.zeros(len(f), bool); gone[k] = (d[:, 0] < .035) & (g.max(1) < -.0015) & (beside < .005); q["f"] = f[~gone]


def worn_over(P, i):
    """what lies over the piece i; a top gives way to the cloth of a jacket and not to its lining"""
    o = worn_over_(P, i); return [q for q in o if q["kind"] != "lining"] if P[i]["part"] == 2 and P[i]["kind"] != "lining" else o


def worn_over_(P, i):
    p = P[i]; return [q for q in P[i + 1:] if q["part"] in (2, 3, 4) and q["kind"] not in ("plain", "hair", "beard", "sill") and not (p["kind"] == "lining" == q["kind"])] if p["kind"] == "lining" or p["part"] in (0, 2, 4, 5) and p["kind"] != "sill" else []


def settled(P, J, more=.011, n=48, h=.008):
    """the collar of a shirt lies in the collar of the jacket: behind and at the sides it is narrower than that at every height, and shows by `more` and no farther"""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter
    shirt_ = next((i for i, p in enumerate(P) if p["kind"] == "shirt"), len(P)); over = [q for q in P[shirt_ + 1:] if q["part"] in (2, 3) and q["kind"] not in ("sill", "plain", "shirt")]
    if not over: return
    a, b = J["neck"], J["head"]; y0 = a[1] - .035; mid = lambda y: (a + (b - a) * ((y - a[1]) / (b[1] - a[1]))[:, None])[:, [0, 2]]
    def polar(x): d = x[:, [0, 2]] - mid(x[:, 1]); return np.hypot(*d.T), np.arctan2(d[:, 0], d[:, 1])
    x = np.vstack([q["x"][np.unique(q["f"])] for q in over]); r, t = polar(x); k = (r < .15) & (x[:, 1] > y0); x, r, t = x[k], r[k], t[k]
    if len(x) < 50: return
    i = np.floor((t / 2 / np.pi + .5) * n).astype(int) % n; m = int((x[:, 1].max() - y0) / h) + 2; e = np.floor((x[:, 1] - y0) / h).astype(int); top = np.full(n, y0); np.maximum.at(top, i, x[:, 1]); inner = np.full((n, m), 9.); np.minimum.at(inner, (i, e), r); shut_ = gaussian_filter(np.tile((np.array([(top[a] > y0 + .012) and (r[(i == a) & (x[:, 1] > top[a] - .02)].min() < .095) for a in range(n)])).astype(float), 3), 1.2)[n:2 * n]; shut_ = smooth(.5, .95, shut_)          # where that collar goes all the way round the throat, there too in front
    z = np.vstack([inner] * 3); g = distance_transform_edt(z > 8, sampling=(1, .6), return_distances=False, return_indices=True); inner = gaussian_filter(z[g[0], g[1]], 1.4)[n:2 * n]; top = gaussian_filter(np.tile(top, 3), 1.6)[n:2 * n]
    for p in P:
        if p["kind"] != "shirt": continue
        x = p["x"]; was = x.copy(); k = np.flatnonzero(x[:, 1] > y0); r, t = polar(x[k]); c = np.round((t / 2 / np.pi + .5) * n - .5).astype(int) % n; side = np.maximum(smooth(np.radians(58), np.radians(82), np.abs(t)), shut_[c]) * smooth(.15, .12, r); up = np.maximum(x[k, 1] - top[c] - more, 0) * .92 * side; x[k, 1] -= up
        w = inner[c, np.clip(np.round((np.minimum(x[k, 1], top[c]) - y0) / h - .5).astype(int), 0, m - 1)] - .0035; low = smooth(y0, y0 + .02, x[k, 1]); wide = np.maximum(r - np.where(r > w + .004, w - .002 + .1 * np.minimum(r - w, .02), w), 0) * side * low; o = mid(x[k, 1]); d = (x[k][:, [0, 2]] - o) / np.maximum(np.linalg.norm(x[k][:, [0, 2]] - o, axis=1), 1e-6)[:, None]; x[k[:, None], [0, 2]] -= d * np.minimum(wide, .009)[:, None]; x[:] = was + evened(x - was, p["f"], len(x), 14); p["n"] = normals(x, p["f"]); print("      shirt: collar %.1f mm lower, %.1f mm narrower" % (up.max() * 1e3, wide.max() * 1e3))
        for q in ("_kd", "_kt", "_out"): p.pop(q, None)


def mended(p, on, most=.45):
    """holes in the cloth where `on` holds (a collar grown on a neckline that folded over) are closed; `most`: metres round a hole. The neck opening is longer"""
    f, x = p["f"], p["x"]; d = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); _, i, c = np.unique(np.sort(d, 1), axis=0, return_index=True, return_counts=True); d = d[i[c == 1]]; d = d[on[d].all(1)]; to = {}
    for a, b in d: to.setdefault(int(a), []).append(int(b))
    new, tri, N, seen_ = [], [], len(x), set()
    for a in list(to):
        if a in seen_: continue
        l = [a]
        while l[-1] in to and len(l) < 400:
            b = next((b for b in to[l[-1]] if b == a or b not in seen_ and b not in l), None)
            if b is None or b == a: break
            l.append(b)
        shut_ = len(l) > 2 and a in to.get(l[-1], []); seen_.update(l)
        if shut_ and np.linalg.norm(x[l] - x[l[1:] + l[:1]], axis=1).sum() < most: k = N + len(new); new.append(l); tri += [(b, a_, k) for a_, b in zip(l, l[1:] + l[:1])]
    if not new: return
    for q, z in list(p.items()):
        if isinstance(z, np.ndarray) and len(z) == N and q != "f": m = np.array([z[l].mean(0) if z.dtype.kind == "f" else z[l[0]] for l in new]); m = np.array([np.r_[u[:2], z[l[0], 2], u[3:]] for u, l in zip(m, new)]) if q == "A" else m; p[q] = np.concatenate([z, m.astype(z.dtype)])
    p["f"] = np.vstack([f, np.array(tri, f.dtype)]); p["n"] = normals(p["x"], p["f"]); print("      %s: %d holes in the collar closed" % (p["kind"], len(new)))


def behind(p, i, gap=.003, rounds=4):
    """these corners of a piece go behind its own outer side"""
    out = np.unique(p["f"][(p["A"][p["f"], 2] < 8).all(1)]); T = cKDTree(p["x"][out]); n = p["n"][out]; x = p["x"][i]
    for _ in range(rounds): d, j = T.query(x, 5, workers=8); m = norm(n[j].sum(1)); g = ((x[:, None] - p["x"][out][j]) * m[:, None]).sum(-1).max(1) + gap; x = x - m * np.clip(g, 0, .02)[:, None]
    p["x"][i] = x


def calm(P, J, times=160):
    """a collar that stands is stiff: the ripples of the simulation go out of it, more towards its edge"""
    for p in P:
        if p["kind"] not in ("down", "blouson", "gilet"): continue
        a = J["neck"]; x = p["x"]; mended(p, (x[:, 1] > a[1] - .04) & (np.hypot(x[:, 0] - a[0], x[:, 2] - a[2]) < .16)); x, f = p["x"], p["f"]; w = smooth(a[1] - .03, a[1] + .015, x[:, 1]) * (np.hypot(x[:, 0] - a[0], x[:, 2] - a[2]) < .16) * .6
        if (w > 0).sum() < 30: continue
        e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); b = np.zeros(len(x), bool); g, c = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True); g = g[c == 1]; b[g.ravel()] = True; e = np.vstack([e[~(b[e[:, 0]] | b[e[:, 1]])], g]); u, v = np.vstack([e, e[:, ::-1]]).T; m = ~(b[u] & ~b[v]); u, v = u[m], v[m]
        i, j = np.vstack([np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)]).T; k = b[i] ^ b[j]; q, r = np.where(b[i[k]], j[k], i[k]), np.where(b[i[k]], i[k], j[k]); u, v = np.r_[u, q], np.r_[v, r]; n = np.maximum(np.bincount(u, minlength=len(x)), 1)[:, None]; y = x.copy()
        mean = lambda z: np.stack([np.bincount(u, z[v, k], len(z)) for k in range(3)], 1) / n
        for _ in range(times): y += w[:, None] * (mean(y) - y); y -= w[:, None] * 1.035 * (mean(y) - y)          # and it keeps its height
        p["x"] = y; p["n"] = normals(y, f); [p.pop(q, None) for q in ("_kd", "_kt", "_out")]
        # its inner side goes on down to the shoulders, or one looks through between the turned-in edge and the body
        d = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); _, i, c = np.unique(np.sort(d, 1), axis=0, return_index=True, return_counts=True); d = d[i[c == 1]]; d = d[(w[d] > 0).all(1) & (p["A"][d, 2] == 8).all(1)]; o, N = np.unique(d), len(y)
        if len(o) < 8: continue
        k = np.full(N, -1); k[o] = np.arange(len(o)) + N; axis = np.array([a[0], 0, a[2]]); away = (y[o] - axis) * (1, 0, 1); new = y[o] - (0, .05, 0) - norm(away) * .004
        for q, z in list(p.items()):
            if isinstance(z, np.ndarray) and len(z) == N and q != "f": p[q] = np.concatenate([z, z[o]])
        p["x"][N:] = new; p["f"] = np.vstack([f, np.c_[d[:, 1], d[:, 0], k[d[:, 0]]], np.c_[d[:, 1], k[d[:, 0]], k[d[:, 1]]]]); p["n"] = normals(p["x"], p["f"]); near = np.r_[smooth(a[1] - .10, a[1] - .06, y[:, 1]) * (np.hypot(y[:, 0] - a[0], y[:, 2] - a[2]) < .18) > 0, np.ones(len(o), bool)]; behind(p, np.flatnonzero((p["A"][:, 2] == 8) & near)); p["n"] = normals(p["x"], p["f"])


def rolled(P, J, over=.022, n=48):
    """a roll neck hangs over the place where it is sewn to the sweater, all the way round"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    a = J["neck"]; turn = lambda x: (np.arctan2(x[:, 0] - a[0], x[:, 2] - a[2]) / 2 / np.pi + .5) * n; az = lambda x: np.floor(turn(x)).astype(int) % n
    for p in P:
        if p["kind"] != "polo neck": continue
        x, roll = p["x"], p["A"][:, 2] == 5; i = az(x); low = np.full(n, np.inf); np.minimum.at(low, i[roll], x[roll, 1]); top = np.full(n, -np.inf); np.maximum.at(top, i[roll], x[roll, 1]); r = np.hypot(x[:, 0] - a[0], x[:, 2] - a[2]); wide = np.zeros(n); np.maximum.at(wide, i[roll], r[roll]); seam = np.full(n, -np.inf); k = ~roll & (r < wide[i] + .02) & (x[:, 1] > a[1] - .09)
        if not (np.isfinite(low) & np.isfinite(top)).all(): continue
        np.maximum.at(seam, i[k], x[k, 1]); drop = np.clip(low - seam + over, 0, .035); drop = gaussian_filter1d(maximum_filter1d(drop, 3, mode="wrap"), 1.2, mode="wrap"); u = turn(x) - .5; lo = np.floor(u).astype(int); w = u - lo; at = lambda z: z[lo % n] * (1 - w) + z[(lo + 1) % n] * w
        h = np.clip((at(top) - x[:, 1]) / np.maximum(at(top) - at(low), .02), 0, 1) * roll; o = norm((x - a) * (1, 0, 1)); p["x"] = x - np.array([0, 1, 0]) * (at(drop) * h)[:, None] + o * (.004 * h + .45 * at(drop) * h)[:, None]; p["n"] = normals(p["x"], p["f"]); [p.pop(q, None) for q in ("_kd", "_kt", "_out")]; print("      roll neck: up to %.0f mm longer" % (drop.max() * 1e3))


def outside(P, J, deep=.11):
    """round the neck: what is worn below and came out through the collar of a jacket is taken away. Out is what has the jacket between itself and the middle of the neck"""
    over = [q for q in P if q["part"] == 3 and q["kind"] != "sill"]
    if not over: return
    at = np.cumsum([0] + [len(q["x"]) for q in over]); S = Scene(np.vstack([q["x"] for q in over]), np.vstack([q["f"] + k for q, k in zip(over, at)])); a, b = J["neck"], J["head"]
    for p in P:
        if p["part"] != 2 or p["kind"] == "sill": continue
        c = p["x"][p["f"]].mean(1); k = np.flatnonzero(c[:, 1] > a[1] - deep)
        if not len(k): continue
        o = a + (b - a) * ((c[k, 1] - a[1]) / (b[1] - a[1]))[:, None]; o[:, 1] = c[k, 1]; d = c[k] - o; l = np.linalg.norm(d, axis=1); hit = S.hit(o, d / l[:, None], 1.)[3] < l - (.010 if p["kind"] != "shirt" and any(q["kind"] == "lining" for q in over) else .0012); keep = np.ones(len(p["f"]), bool); keep[k[hit & (l < (.10 if any(q["kind"] in ("gilet", "vest") for q in over) else .22))]] = False; p["f"] = p["f"][keep]; print("      %s: %d triangles round the neck lay outside" % (p["kind"], (~keep).sum()))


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
    v_ = v; v = v.copy()
    if not len(f) or not sum(len(b) for _, b, _ in over): return v
    at = np.cumsum([0] + [len(a) for a, _, _ in over]); S = Scene(np.vstack([a for a, _, _ in over]), np.vstack([b + c for (_, b, _), c in zip(over, at)])); al = np.concatenate([c for _, _, c in over])[S.f].mean(1); own = np.zeros(len(f)) if arm is None else arm[f].mean(1); G = norm(np.cross(S.v[S.f[:, 1]] - S.v[S.f[:, 0]], S.v[S.f[:, 2]] - S.v[S.f[:, 0]])); B = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float); B /= B.sum(1)[:, None]
    for _ in range(rounds):
        n = normals(v, f); need = np.zeros(len(v)); to = np.zeros((len(v), 3))         # the way in is that of the cloth above: at an edge the corner's own normal looks anywhere
        for b in B:
            p = (v[f] * b[None, :, None]).sum(1); m = norm((n[f] * b[None, :, None]).sum(1)); i, _, _, t = S.hit(p - m * .016, m, .030); s = t - .016; e = np.where((i >= 0) & (s < gap) & ((G[i] * m).sum(1) > .3) & (np.abs(al[i] - own) < .6), gap - s, 0)
            for k in range(3):
                if b[k] > .1: np.maximum.at(need, f[:, k], e); j = np.flatnonzero((e > 0) & (e >= need[f[:, k]])); to[f[j, k]] = G[i[j]]
        if need.max() < 1e-4: break
        v -= to * np.minimum(need, .012)[:, None]
    m = v - v_; r = np.linalg.norm(m, axis=1); return v_ + m * np.minimum(1, .016 / np.maximum(r, 1e-9))[:, None]


def strewn(v, f, step):
    """points all over triangles, not farther apart than `step`: (triangle, shares of its corners)"""
    e = np.max([np.linalg.norm(v[f[:, a]] - v[f[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0); n = np.clip(np.ceil(e / step), 2, 14).astype(int); T, B = [], []
    for k in np.unique(n): t = np.flatnonzero(n == k); g = np.array([(a, b, k - a - b) for a in range(k + 1) for b in range(k + 1 - a)], float) / k; T.append(np.repeat(t, len(g))); B.append(np.tile(g, (len(t), 1)))
    return np.concatenate(T), np.vstack(B)


def under(p, v, f, over, gap, rounds=6, arm=None, free=None):
    """the same as tuck for the whole of a coarse triangle: wherever a point of it lies outside the coarse cloth above, its corners go in; what will not go under in the end is taken away. over: [(piece, corners, triangles, arm share)]. What of the cloth above looks the other way than the piece below, like the back of a lapel, does not count"""
    if not over or not len(f): return v, f
    X, N, A = [], [], []
    for q, V, F, a in over:
        if not len(F): continue
        t, b = strewn(V, F, .004); g = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))[t]; x = (V[F[t]] * b[..., None]).sum(1); flip = -1 if q["kind"] == "lining" else 1
        o = np.flatnonzero((q["A"][:, 2] != 8) & (q["A"][:, 2] != 5)); d, i = cKDTree(q["x"][o]).query(x, workers=8); k = (d < .015) & ((q["n"][o[i]] * g).sum(1) > .4); X.append(x[k]); N.append(g[k] * flip); A.append((a[F[t]] * b).sum(1)[k])
    if not X: return v, f
    X, N, A = np.vstack(X), np.vstack(N), np.concatenate(A); v0, v = v, v.copy(); arm = np.zeros(len(v)) if arm is None else arm; T_ = [cKDTree(X[k]) if k.any() else None for k in (A < .65, A > .35)]; I_ = [np.flatnonzero(A < .65), np.flatnonzero(A > .35)]
    o = np.flatnonzero(p["A"][:, 2] != 8); t, b = strewn(v, f, .006); M = p["n"][o][cKDTree(p["x"][o]).query((v[f[t]] * b[..., None]).sum(1), workers=8)[1]] * (-1 if p["kind"] == "lining" else 1)
    def out(v):
        x = (v[f[t]] * b[..., None]).sum(1); a = (arm[f[t]] * b).sum(1); g = np.full(len(x), -1.); n = np.zeros((len(x), 3))
        for w, T, I in zip((a <= .5, a > .5), T_, I_):
            if T is None or not w.any(): continue
            d, i = T.query(x[w], workers=8); i = I[i]; h = ((x[w] - X[i]) * N[i]).sum(1); side = np.sqrt(np.maximum(d * d - h * h, 0)); g[w] = np.where((d < .022) & (side < .006) & ((N[i] * M[w]).sum(1) > .15), h, -1); n[w] = N[i]
        return t, b, g, n
    for _ in range(rounds):
        t, b, g, n = out(v); need = np.zeros(len(v)); to = np.zeros((len(v), 3)); e = np.maximum(g + gap, 0)
        if not (e > 1e-4).any(): break
        for k in range(3): c = np.where(b[:, k] > .12, e, 0); np.maximum.at(need, f[t, k], c); j = np.flatnonzero((c > 0) & (c >= need[f[t, k]])); to[f[t[j], k]] = n[j]
        if free is not None: need = need * ~free
        v -= to * np.minimum(need, .012)[:, None]; m = v - v0; r = np.linalg.norm(m, axis=1); v = v0 + m * np.minimum(1, .026 / np.maximum(r, 1e-9))[:, None]
    t, b, g, n = out(v); bad = np.bincount(t, g > .0008, len(f)) / np.maximum(np.bincount(t, minlength=len(f)), 1); edge = np.zeros(len(v), bool); edge[rims(f).ravel()] = True; gone = (bad >= .34) & edge[f].any(1); gone &= True if free is None else ~free[f].any(1); return v, f[~gone]       # only at an edge: a hole is worse


def within(p, v, f, gap=.003):
    """the turned-in side of coarse cloth stays behind the cloth it belongs to: else it shows through in slits"""
    k = p["A"][p.setdefault("_kd", cKDTree(p["x"])).query(v, workers=8)[1], 2] == 8; i = k[f].sum(1) >= 2; own = np.setdiff1d(np.unique(f[i]), np.unique(f[~i]))
    if len(own) < 6 or i.all(): return v
    a = limb(skinning(p, v)); free = np.ones(len(v), bool); free[own] = False; w = tuck(v, [{q: z for q, z in p.items() if q not in ("_out", "_kt")}], gap, .008, 1, free, a); w = np.where(free[:, None], v, w)
    z = below(w, f[i][:, ::-1], [(w, f[~i], a)], gap, 2, a); return np.where(free[:, None], v, z)


def skinning(p, v):
    d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, 5, workers=8); k = 1 / (d + .002) ** 2; return (p["W"][i] * k[..., None]).sum(1) / k.sum(1)[:, None]


def facing(p, v, f, cage_=False):
    """normals of a coarse form; where its own cancel out or turn away, those of the fine surface"""
    n = normals(v, f); d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, workers=8); m = p["n"][i]; k = (n * m).sum(1); bad = ~(k > .3); n = norm(np.where(bad[:, None], m, n)); z = np.linalg.norm(n, axis=1) < .5; n[z] = norm(v[z] - v.mean(0)); return n


SHARE = dict(sill=.3, skin=1.5, hair=2.15, beard=2.0, wisps=3.2, curls=(4.6, 3.4, 0), eye=2.2, plain=.8, lining=.35)


Z = np.eye(3); FB = np.array([Z[2], -Z[2]]); SIX = np.vstack([Z, -Z])
MOST0, SIZE0 = 15700, 1024                                                          # the closest form: triangles at most, picture (close.py asks for more)
CELL, ROWS = 8, 16                                                                # l3: one colour for each triangle, in the picture's first rows


def atlas(sets, size, pad, scale, taken=None, first_form=0):
    """sets: per form a list of (piece, v, f) -> per form (V, F, UV, N, number of piece per triangle)"""
    from unwrap import charts, cut, pack
    C, M = [], []; out = [[[], [], [], [], [], 0] for _ in sets]
    for si, S in enumerate(sets):
        for p, v, f in S:
            if p["kind"] == "curls":                                              # twelve pictures of coils for all cards
                A_, n = p["cards"][si + first_form]; first = {}
                for k in range(len(v) // 4):
                    i = int(round(A_[4 * k, 3]))
                    if i not in first: first[i] = len(C); C.append((np.array([[0, 1, 2], [0, 2, 3]]), (A_[4 * k:4 * k + 4, :2] * [.5, .5] + [0, .5]) * (.0155 * SHARE["curls"][si + first_form] * scale[si])))
                    M.append((si, p, v[4 * k:4 * k + 4], f[2 * k:2 * k + 2] - 4 * k, n[4 * k:4 * k + 4], first[i]))
                continue
            if p["kind"] == "wisps":                                              # a dozen of them painted, the others use the same picture
                ids = np.unique(p["strip"][f]) if len(v) == len(p["x"]) else None; st = p["strip"][cKDTree(p["x"]).query(v)[1]]; first = {}
                for k in np.unique(st):
                    t = np.flatnonzero(st[f[:, 0]] == k); u, g = cut(f, t); kind = p["sort"][p["strip"] == k][0]; key = (kind, len(u), k % (14 if kind == 0 else 5)); n = p["n"][cKDTree(p["x"]).query(v[u])[1]]; half = (len(u) - 1) // 2; mid = np.vstack([(v[u][:half] + v[u][half:2 * half]) / 2, v[u][-1:]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; w = np.linalg.norm(v[u][:half] - v[u][half:2 * half], axis=1) / 2; x = np.vstack([np.c_[-w, d[:-1]], np.c_[w, d[:-1]], [[0, d[-1]]]])
                    if key not in first: first[key] = len(C); C.append((g, x * (SHARE["wisps"] * scale[si])))
                    M.append((si, p, v[u], g, n, first[key]))
                continue
            c8 = p["A"][p.setdefault("_kd", cKDTree(p["x"])).query(v[f].mean(1), workers=8)[1], 2] == 8; w = SHARE.get(p["kind"], 1.); X = [(np.flatnonzero(~c8), w), (np.flatnonzero(c8), w * .5)]; nv = normals(v, f) if si == 2 or "cloud" in p else facing(p, v, f)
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
    own = np.full(m, np.nan)
    for q in P:
        k = np.flatnonzero(I[T] == id(q))
        if not len(k): continue
        if q["kind"] == "curls":                                                  # a card is its own picture
            AV = np.zeros((len(V), 7)); a = 0 if lips else 1
            for j in np.unique(form[T[k]]): AV[np.unique(F[(I == id(q)) & (form == j)])] = q["cards"][j + a][0]
            info = dict(x=p[k], n=n[k], A=(AV[F[T[k]]] * B[k]).sum(1), piece=q); info["A"][:, 3] = AV[F[T[k], 0], 3]; c, t, ro, h = KIND["curls"](info); col[k], tint[k], rough[k], own[k] = c * .5, t, ro, info["ao"]; wh[k, BI["head"]] = 1; continue
        hf = q["f"]; hf = hf if lips or q["part"] in (1, 7) else hf[q["much"]] if q["part"] == 0 else hf[(q["A"][hf, 2] != 8).all(1)]; S = Scene(q["x"], hf); gn = norm(np.cross(q["x"][hf[:, 1]] - q["x"][hf[:, 0]], q["x"][hf[:, 2]] - q["x"][hf[:, 0]])); best = np.full(len(k), 9.); pr = np.full(len(k), -1); uu, vv = np.zeros(len(k)), np.zeros(len(k)); reach = .03
        for s in ((1, -1) if q["part"] != 5 else (0,)): i, a, b, t = S.hit(p[k] - n[k] * s * 1e-4, n[k] * s, reach) if s else S.hit(p[k] + n[k] * .007, -n[k], reach); ok = (i >= 0); ok[ok] &= (gn[i[ok]] * n[k][ok]).sum(1) > .1; ok &= t < best; best[ok], pr[ok], uu[ok], vv[ok] = t[ok], i[ok], a[ok], b[ok]
        miss = np.flatnonzero(pr < 0)
        if len(miss):                                                               # nothing along the normal: the nearest place that looks the same way
            c = cKDTree(q["x"][hf].mean(1)); j = c.query(p[k][miss], 6, workers=8)[1]; g = np.einsum("mkj,mj->mk", gn[j], n[k][miss]); pr[miss] = j[np.arange(len(miss)), (g > .1).argmax(1)]; uu[miss] = vv[miss] = 1 / 3
        w = np.stack([1 - uu - vv, uu, vv], 1)[..., None]; f = hf[pr]; X = (q["x"][f] * w).sum(1); M = norm((q["n"][f] * w).sum(1)); Q = q["A"][f]; pr_ = 2 * np.pi * np.array([.165, .055, .055, .08, .08, 1e3, 1e3, 1e3, 1e3, 1e3])[np.clip(Q[:, 0, 2].astype(int), 0, 9)][:, None]; Q[:, :, 0] = Q[:, :1, 0] + (Q[:, :, 0] - Q[:, :1, 0] + pr_ / 2) % pr_ - pr_ / 2; A = (Q * w).sum(1); A[:, 2] = q["A"][f[:, 0], 2]; Wt = (q["W"][f] * w).sum(1); r = np.full(len(k), 9.)
        if "rimpts" in q: r = q.setdefault("_rt", cKDTree(q["rimpts"])).query(A[:, 4:7], workers=8)[0]; r = np.where((A[:, 2] == 5) | (A[:, 2] == 8), 9., r)
        if "collar" in q: c5 = A[:, 2] == 5; r[c5] = q.setdefault("_rc", cKDTree(q["collar"]["rim"])).query(X[c5], workers=8)[0]
        kd, look = q["paint"] if isinstance(q.get("paint"), tuple) else (q["kind"], q.get("paint", {})); info = dict(x=X, n=M, A=A, W=Wt, rim=r, piece=q, w=Jw, face=q.get("face"))
        if "lifted" in q: hd = (Wt[:, BI["head"]] > .4)[:, None]; info["x"], info["n"] = np.where(hd, upright(q, X), X), np.where(hd, M @ q["lifted"][0], M)
        look = look if lips or q["part"] not in (0, 7) else dict(look, far=form[T][k] == 1); look = dict(look, **(dict(root=.12, dusk=0.) if (d["look"].get("hair") or [""])[0] == "fringe" else dict(dusk=float(np.interp(np.max(np.mean(d["look"]["tint"]["hair"], 1)), [.08, .30], [.93, .45]))))) if q["part"] == 0 and d.get("look", {}).get("tint", {}).get("hair") else look; info["lips"] = (q["lips"][f] * w[..., 0]).sum(1) if "lips" in q else None; info["scalp"] = (q["scalp"][f] * w[..., 0]).sum(1) if "scalp" in q else None; c, t, ro, h = KIND[kd](info, **look); M = norm(.5 * M + .5 * n[k]) if q["kind"] in ("hair", "beard") else M; M = norm(.45 * M + .55 * n[k]) if "cloud" in q else M; col[k], tint[k], rough[k], high[k] = c * (.5 if q["part"] == 1 else 1 - .5 * t[:, None]), t, ro, h; nh[k], xh[k], wh[k] = M, X, Wt          # hair has all its colour from the palette, and its second picture says how much of it is there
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
    # what lies below cloth comes through it by a millimetre here and there and would make it black: a coat is not shaded by the legs in it
    Ph = np.concatenate([np.full(int(v[0].sum()), q["part"]) for q, v in zip(P, vis)]); legs = (Ph == 4) | (Ph == 0) & (W[Fh][:, :, [BI[k + s] for k in ("thigh", "shin") for s in "LR"]].sum(2).mean(1) > .5); io = I[T][kk]; cl = np.zeros(len(io), int)
    for q in P: cl[io == id(q)] = q["part"] - 1 if q["part"] in (2, 3) and q["kind"] not in ("lining", "sill", "plain") else 0
    low_ = (cl > 0) & (ws[:, [BI[k] for k in ("thighL", "thighR", "shinL", "shinR", "spare")]].sum(1) > .15)          # with the legs apart a skirt or a coat runs into itself: there the resting pose alone counts
    for M, share in zip(poses(d["J"])[:2], (np.where(low_, 1., .4), np.where(low_, 0., .6))):
        Y = move(M, X, W); y, q = move(M, xs, ws, ns); t, b = frame(q)
        for S, g in ((Scene(Y, Fh[af]), ap), *((Scene(Y, Fh[~af & m_]), ~ap & (cl == i)) for i, m_ in enumerate((~af, ~legs, ~legs & (Ph != 2))))):               # arms swing: their shade is the sun's business, not the picture's
            if not g.any(): continue
            for r in D: sky[g] += share[g] * ~S.dark(y[g] + q[g] * .0016, t[g] * r[0] + b[g] * r[1] + q[g] * r[2], .75)
    sky /= rays; hr = np.isin(I[T][kk], [id(q) for q in P if q["part"] == 1]); sky[hr] = sky[hr] ** .7; mine = own[kk]; sky = np.where(np.isfinite(mine), mine, sky)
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


def curly(q, P):
    """curly hair: a soft cloud round the curls for the form, and cards with coils that stand out of it (hair.curls); none where a hat or headphones sit"""
    import hair
    afro = q["style"] == "afro"; v, f = q["cloud"]; k = P[0]; o = np.unique(k["f"]); c = v[f].mean(1); d, i = cKDTree(k["x"][o]).query(c, 4, workers=8); i = o[i]; g = ((c[:, None] - k["x"][i]) * k["n"][i]).sum(-1).mean(1); f = f[~((g < .0012) & (d[:, 0] < .025))]; u, i = np.unique(f, return_inverse=True); v, f = v[u], i.reshape(-1, 3); q["cloud"] = (v, f); x, f2, n, A = hair.curls(v, f, normals(v, f), q["style"], *((1000, .0120) if afro else (880, .0150)), edge=110 if afro else 150)
    if "scalp" in k:                                                             # no card of coils hangs over the face or throws its shadow there: one with a corner within 15 mm of the bare skin of the face goes (brow, neck and nape may have them)
        d, i = cKDTree(k["x"][o]).query(x, workers=8); y_ = k["x"][o][i]; fc = (y_[:, 2] > k["face"]["ez"] - .055) & (y_[:, 1] < k["face"]["ey"] + .032) & (y_[:, 1] > k["face"]["chin"][1] - .02); j = np.flatnonzero(~((d < .015) & (k["scalp"][o][i] < -.003) & fc).reshape(-1, 4).any(1)); x, n, A = (a.reshape(-1, 4, a.shape[1])[j].reshape(-1, a.shape[1]) for a in (x, n, A)); f2 = (f2.reshape(-1, 2, 3)[j] + 4 * (np.arange(len(j)) - j)[:, None, None]).reshape(-1, 3)
    hats = [p["x"] for p in P if p["kind"] in ("cap", "peak", "beanie", "hard", "phones", "helmet")]
    if hats: d = cKDTree(np.vstack(hats)).query(x, workers=8)[0].reshape(-1, 4).min(1); k = np.flatnonzero(d > .010); x, n, A = (a.reshape(-1, 4, a.shape[1])[k].reshape(-1, a.shape[1]) for a in (x, n, A)); f2 = (f2.reshape(-1, 2, 3)[k] + 4 * (np.arange(len(k)) - k)[:, None, None]).reshape(-1, 3)
    W = np.zeros((len(x), 24)); W[:, BI["head"]] = 1; W = q["W"][cKDTree(q["x"]).query(x, workers=8)[1]]; return [dict(x=x, n=n, f=f2, A=A, W=W, kind="curls", part=1, x0=x, n0=n, x1=x, n1=n, style=q["style"], paint=("curls", {}))]


def upright(p, x):
    """whoever sits on a bicycle holds the head up: places as they are on a head that looks straight ahead, which is how the landmarks of the face are given"""
    if "lifted" not in p: return x
    R, o, j = p["lifted"]; return (x - o) @ R + j


def smile(p, L, wide=.71, lids=True):
    """how far each corner of the body moves so that the face is no doll's: the red of the mouth .7 as wide as the eyes are apart (the modeller's own is a tenth too narrow and looks pursed), its corners a millimetre or two higher, for a face at rest looks glum under a sky, and the lids a little down: round eyes stare"""
    import random
    from mh import target
    F = p["face"]; m = np.zeros((len(p["x"]), 3)); l = upright(p, p["x"][p["lips"] > .5])[:, 0]; has = (l.max() - l.min()) / (2 * F["ex"]); i, D = target("mouth/mouth-scale-horiz-decr"); m[i] += D * .1 * F["k"]; q = upright(p, p["x"][p["lips"] > .5] + m[p["lips"] > .5])[:, 0]; more = (q.max() - q.min()) / (2 * F["ex"]) - has; m *= np.clip((wide + .7 * (has - .64) - has) / more, 0, 1.6)
    i, D = target("mouth/mouth-angles-up"); m[i] += D * {"smile": .06, "stern": .12}.get(L.get("mood"), .22) * .1 * F["k"]
    if lids:
        r = L.get("as", {}).get("race") or (0, 0, 1); a = (.09 if "man" in L["body"].split("_") else .14) - .05 * r[1] + random.Random(L["name"] + "lids").uniform(-.04, .05); k = ("african", "asian", "caucasian")[int(np.argmax(r))]
        for s in ("left", "right"): i, D = target(f"expression/units/{k}/eye-{s}-closure"); m[i] += D * a * .1 * F["k"]
    return m @ p["lifted"][0].T if "lifted" in p else m


def carried(x, m, v):
    """what the places v near the body's corners x move when those move by m: a beard goes with the lip"""
    d, i = cKDTree(x).query(v, 4, workers=8); w = 1 / np.maximum(d, 1e-5) ** 2; return (m[i] * w[..., None]).sum(1) / w.sum(1)[:, None] * np.clip(1.6 - d[:, :1] / .025, 0, 1)


def lift(p, L, others=()):
    m = smile(p, L); x = p["x"].copy()
    for q in others:
        if q["kind"] == "beard":
            for k in ("x", "x0", "x1"):
                if k in q: q[k] = q[k] + carried(x, m, q[k])
            if q.get("locks") is not None: q["locks"]["c"] = q["locks"]["c"] + carried(x, m, q["locks"]["c"])
    for k in ("x", "x0", "x1", "bare"):
        if k in p: p[k] = p[k] + m


def shapes(P, k):
    """the pieces as form k has them: reduced to its triangles, everything under what lies over it"""
    bud, part, most, gap, reach = ((BUD0, PART0, MOST0, .004, .03), (BUD1, PART1, 2950, .009, .03), (BUD2, PART2, 590, .014, .03))[k]; big = [p for p in P if p["kind"] not in ("plain", "wisps", "curls", "frame", "lens")]
    S = P if k < 2 else big; extra = sum(len(p["f"]) if k == 0 else 3 * int((np.bincount(p["strip"]) > 0).sum() / 4 * .85) for p in S if p["kind"] == "wisps" and k < 2) + sum(2 * len(np.arange(0, len(p["x"]) // 4, 5 if k else 1)) for p in S if p["kind"] == "curls" and k < 2) + sum((50, 26, 12)[k] for p in S if p["kind"] == "sill"); ask = sum(bud.get(p["kind"], part.get(p["part"], 0)) for p in S if p["kind"] not in ("wisps", "curls", "sill")); share = (most - extra) / ask
    for _ in range(6):
        l = low(S, [(p["much"] if k else np.ones(len(p["f"]), bool), None) for p in S], bud, part, share, k); n = sum(len(f) for _, _, f in l)
        if n <= most: break
        share *= .97 * most / n
    if k == 0:                                                                   # single curls stand a few millimetres off the cloud, and none hangs free in the air below it
        for j, (p, v, f) in enumerate(l):
            if p["kind"] != "wisps" or p["base"]["style"] not in ("afro", "curly"): continue
            _, V, F = next(a for a in l if a[0]["kind"] == "hair"); t, b = strewn(V, F, .003); X = (V[F[t]] * b[..., None]).sum(1); G = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))[t]; away, i = cKDTree(X).query(v, workers=8); u = v - X[i]; h = (u * G[i]).sum(1); most_ = np.where(p["sort"] == 0, .0035, .009); p["x"] = X[i] + G[i] * np.clip(h, .0004, most_)[:, None] + (u - G[i] * h[:, None]) * np.minimum(1, .004 / np.maximum(away, 1e-6))[:, None]; p["n"] = norm(G[i] + .4 * p["n"]); p.pop("_kd", None); x = p["x"]; w = ((np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]) * p["n"][f].sum(1)).sum(1) < 0) & (p["sort"][f[:, 0]] == 0); f = np.where(w[:, None], f[:, ::-1], f); p["f"] = f; l[j] = (p, x, f)
    o = []; F_ = {id(p): (v, f, limb(skinning(p, v))) for p, v, f in l}
    for p, v, f in reversed(l):
        ov = worn_over(P, next(i for i, q in enumerate(P) if q is p))
        if ov: free = bare(skinning(p, v)) if p["part"] == 0 else None; am = F_[id(p)][2]; v0 = tuck(v, ov, gap, reach, 2, free, am); v1 = below(v0, f, [(F_[id(q)][0], F_[id(q)][1][:, ::-1], F_[id(q)][2]) if q["kind"] == "lining" else F_[id(q)] for q in ov if id(q) in F_], (.0025, .004, .006)[k], arm=am) if p["kind"] != "lining" else v0; v = v1 if free is None else np.where((free & (skinning(p, v)[:, BI["neck"]] < .2))[:, None], v0, v1); 
        if ov: m = len(f); v, f = under(p, v, f, [(q, *F_[id(q)]) for q in ov if id(q) in F_], (.010, .010, .008)[k] if p["part"] == 4 else (.0015, .003, .004)[k], arm=am, free=free); lost = m - len(f); lost and print("      l%d %s: %d triangles outside" % (k, p["kind"], lost))
        if ov and p["kind"] == "shirt": on = p["A"][p.setdefault("_kd", cKDTree(p["x"])).query(v, workers=8)[1], 2] == 5; _, v_, f_ = next(a for a in l if a[0] is p); v = np.where(on[:, None], v_ + evened(v - v_, f_, len(v_), 5), v)
        if ov and p["kind"] == "polo neck":                                        # a roll neck gives way as a whole and not corner by corner: else it is torn paper
            _, v_, f_ = next(a for a in l if a[0] is p); on = p["A"][p.setdefault("_kd", cKDTree(p["x"])).query(v_, workers=8)[1], 2] == 5; m = evened(v0 * 0 + (np.where((np.linalg.norm(v1 - v_, axis=1) < 1)[:, None], v1 - v_, 0)), f_, len(v_), 8); m *= np.minimum(1, .007 / np.maximum(np.linalg.norm(m, axis=1), 1e-9))[:, None]; g = f_[on[f_].all(1)]; keep = ~on[f].all(1); v = np.where(on[:, None], v_ + m, v); f = np.vstack([f[keep], g])
        if k == 0 and p["part"] in (2, 3, 4) and p["kind"] not in ("lining", "sill", "plain") and "A" in p: v = within(p, v, f)
        if ov or k == 0: F_[id(p)] = (v, f, F_[id(p)][2])
        o.append((p, v, f))
    o.reverse()
    return o


def main(name):
    t0 = time.time(); say = lambda s: print("   %5.0f s  %s" % (time.time() - t0, s), flush=True); d = pickle.load(open(WORK + f"made/{name}.pkl", "rb")); P = unsilled([p for p in d["pieces"] if len(p["f"])]); d["pieces"] = P; J = d["J"]; out = WORK + f"baked/{name}/"; os.makedirs(out, exist_ok=True)
    lift(P[0], d["look"], P)
    # from the outside inwards: nothing comes through the cloth above it
    for i in reversed(range(len(P))):
        q = P[i]; ov = worn_over(P, i)
        if ov:
            q["x"] = tuck(q["x"], ov, .0022, free=bare(q["W"]) if q["part"] == 0 else None, arm=limb(q["W"])); q["n"] = normals(q["x"], q["f"])
            for k in ("_kd", "_kt", "_out"): q.pop(k, None)
    rolled(P, J); calm(P, J); settled(P, J); outside(P, J); hidden(P)
    q = next((q for q in P if q["kind"] == "hair" and q.get("style") in ("afro", "curly")), None)
    if q is not None: P = d["pieces"] = [p for p in P if p["kind"] != "wisps"] + curly(q, P)
    vis = seen(P, J); say("seen: " + ", ".join("%s %.0f%%" % (p["kind"], 100 * v[0].mean()) for p, v in zip(P, vis)))
    vis = [(np.ones(len(v[0]), bool),) * 2 if p["kind"] in ("wisps", "curls", "sill") else v for p, v in zip(P, vis)]
    vis = covered(P, vis)
    for p, v in zip(P, vis): p["much"] = v[1][v[0]]; p["f"] = p["f"][v[0]]                                  # from here on only what can be seen exists
    P = [p for p in P if len(p["f"])]; d["pieces"] = P; vis = [(np.ones(len(p["f"]), bool), None) for p in P]; big = [p for p in P if p["kind"] not in ("plain", "wisps", "curls", "frame", "lens")]; L = []
    for k in range(3): o = shapes(P, k); L.append(o); say("l%d %d: %s" % (k, sum(len(f) for _, _, f in o), " ".join("%s %d" % (p["kind"], len(f)) for p, _, f in o)))
    L.append(cage([p for p in big if p["kind"] not in ("lining", "eye", "sill")], J)); say("l3 %d" % sum(len(f) for _, _, f in L[-1]))
    A0 = atlas(L[:1], SIZE0, 3, [1.]); free = np.zeros((512, 512), bool); free[:ROWS] = True; A1 = atlas(L[1:3], 512, 2, [1., .42], free, 1); say("unwrapped"); by = {id(p): p for p in P}; R = {}
    for k, (A, size, ss) in enumerate(((A0, SIZE0, 2), (A1, 512, 3))):
        pic = bake(d, A, size, ss, vis, dim=.14 + .14 * k, lips=k == 0); say("painted %d" % size)
        if k: A1.append(cells(L[3], A1[0], pic, 512))
        for a, x in pic.items(): R[f"{a}{k}"] = x.astype(np.float32)
    forms = {}
    for k, (V, F, U, N, I) in enumerate(A0 + A1):
        part = np.zeros(len(V), int); W = np.zeros((len(V), 24))
        for i in np.unique(I): u = np.unique(F[I == i]); part[u] = by[i]["part"]; W[u] = skinning(by[i], V[u])
        if d["look"].get("suit"): part = np.where(part == 3, 4, part)          # jacket and trousers of one cloth take one colour
        forms |= {f"v{k}": V, f"f{k}": F, f"u{k}": U, f"n{k}": N, f"p{k}": part, f"w{k}": W}
    np.savez(out + "baked.npz", **R, **forms, mouth=2); import touch; say(touch.one((name, True, ""))); say("done"); return d


if __name__ == "__main__":
    for n in sys.argv[1:]: main(n)
