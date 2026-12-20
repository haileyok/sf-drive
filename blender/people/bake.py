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

BUD0 = dict(skin=4300, eye=240, hair=4300, plain=160, lining=300); PART0 = {2: 1700, 3: 2600, 4: 1700, 5: 700, 6: 700}
BUD2 = dict(skin=110, hair=76, eye=10, plain=0, lining=26); PART2 = {2: 56, 3: 190, 4: 110, 5: 24, 6: 40}
BUD1 = dict(skin=820, eye=40, hair=520, plain=20, lining=80); PART1 = {2: 300, 3: 620, 4: 460, 5: 110, 6: 130}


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


def reduced(v, f, n, folds=.35, prune=True):
    """fewer triangles between the same corners; folds: how much the way the surface looks counts beside its place"""
    if len(f) <= n: return v, f
    mo = tool(); prune = mo.SIMPLIFY_PRUNE if prune else 0
    u, i = np.unique(f, return_inverse=True); v = v[u]; f = i.reshape(-1, 3); a = normals(v, f).astype(np.float32); x = np.ascontiguousarray(v, np.float32); src = np.ascontiguousarray(f.ravel(), np.uint32); d = np.zeros_like(src); w = np.full(3, folds, np.float32); k = mo.simplify_with_attributes(d, src, x, a, w, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.08: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_with_attributes(d, src, x, a, w * .1, target_index_count=int(n) * 3, target_error=1e3, options=prune)
    if k > n * 3 * 1.15: src = d[:k].copy(); d = np.zeros_like(src); k = mo.simplify_sloppy(d, src, x, target_index_count=int(n) * 3, target_error=1e3)
    f = d[:k].reshape(-1, 3).astype(int); u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3)


def cage(P, J):
    """the coarsest form: rings of few corners round legs, trunk, arms and head, as wide as what is worn there; 114 triangles"""
    X = np.vstack([p["x"][np.unique(p["f"])] for p in P]); W = np.vstack([p["W"][np.unique(p["f"])] for p in P]); own = np.concatenate([np.full(len(np.unique(p["f"])), i) for i, p in enumerate(P)]); prt = np.concatenate([np.full(len(np.unique(p["f"])), p["part"]) for p in P]); g = lambda *b: W[:, [BI[k] for k in b]].sum(1); arm = {S: g("uarm" + S, "farm" + S, "hand" + S) for S in "LR"}; leg = {S: g("thigh" + S, "shin" + S, "foot" + S, "toe" + S) for S in "LR"}; head = (g("head", "tail") > .5); over = np.isin(prt, (2, 3)) & (arm["L"] + arm["R"] < .5); low = X[over, 1].min() if over.any() else J["thighL"][1]; low = min(low, J["thighL"][1] + .02); V, F = [], []
    def ring(sel, c, a, b, k, turn_=0., reach=.05, ax=None, wide=1.06):
        """corners round c in the plane of a and b: as far out as the chosen places go that way"""
        ax = np.cross(a, b) if ax is None else ax; q = X[sel]; r = q - c; q = r[np.abs(r @ ax) < reach]; o = []
        for i in range(k):
            t = 2 * np.pi * (i + turn_) / k; d = a * np.cos(t) + b * np.sin(t); e = q @ d; side = np.abs(q @ np.cross(ax, d)); near = side < np.maximum(e, 0) * np.tan(np.pi / k) + .012; o.append(c + d * (np.percentile(e[near], 93) * wide if near.sum() > 3 else .03))
        V.extend(o); return list(range(len(V) - k, len(V)))
    def out(T, c):
        """triangles that look away from c"""
        for t in T: a, b, d = (V[i] for i in t); F.append(t if np.cross(b - a, d - a) @ ((a + b + d) / 3 - c) > 0 else t[::-1])
    def tube(A, B): k = len(A); c = np.mean([V[i] for i in A + B], 0); out([t for i in range(k) for t in ((A[i], B[i], A[(i + 1) % k]), (A[(i + 1) % k], B[i], B[(i + 1) % k]))], c)
    def tip(A, p): V.append(np.asarray(p, float)); c = np.mean([V[i] for i in A], 0); out([(A[i], len(V) - 1, A[(i + 1) % len(A)]) for i in range(len(A))], c * .8 + V[-1] * .2)
    x, y, z = np.eye(3); trunk = (arm["L"] + arm["R"] < .45) & ~head & ((X[:, 1] > low - .01)); sh = J["uarmL"][1]; mid = lambda h: np.array([0, h, np.median(X[trunk & (np.abs(X[:, 1] - h) < .04), 2])]); wa = J["spine"][1] + .02; R = [ring(trunk, mid(h), x, z, 5, .25, .035) for h in (low + .02, (low + wa) / 2 if wa - low > .3 else low + .10, wa, sh - .06)]
    for i in R[0]: V[i][1] = low
    [tube(a, b) for a, b in zip(R[:-1], R[1:])]; tip(R[-1], J["head"] + [0, .03, 0])
    for S, d in (("L", -1), ("R", 1)):
        s = (leg[S] > .5) & (X[:, 1] < low + .12); top = low + .05; at = lambda h: np.array([np.interp(h, [J["foot" + S][1], J["shin" + S][1], J["thigh" + S][1]], [J[k + S][0] for k in ("foot", "shin", "thigh")]), h, np.interp(h, [J["foot" + S][1], J["shin" + S][1], J["thigh" + S][1]], [J[k + S][2] for k in ("foot", "shin", "thigh")])]); hs = (top, max(J["shin" + S][1] - .02, .3) if top > .62 else top * .55, .085); Q = [ring(s, at(h), x, z, 3, .25, .04, wide=1.18) for h in hs]; [tube(b, a) for a, b in zip(Q[:-1], Q[1:])]; f = X[s & (X[:, 1] < .10)]; toe = f[:, 2].max(); m = f[:, 0].mean(); k = len(V); V.extend([np.array([m - .045, 0, toe - .02]), np.array([m + .045, 0, toe - .02]), np.array([m, 0, f[:, 2].min()])]); a = Q[-1]; a = sorted(a, key=lambda i: V[i][2]); back, fr = a[0], sorted(a[1:], key=lambda i: V[i][0]); out([(k, k + 1, fr[1]), (k, fr[1], fr[0]), (k + 2, k, fr[0]), (k + 1, k + 2, fr[1]), (k + 2, fr[0], back), (k + 2, back, fr[1])], np.array([m, .03, f[:, 2].mean()]))
        a = norm(J["hand" + S] - J["uarm" + S]); e1 = norm(np.cross(a, z)); e2 = np.cross(a, e1); s = arm[S] > .5; Q = [ring(s, c, e1, e2, 3, .5, .04, a, 1.15) for c in (J["uarm" + S] + a * .03, J["hand" + S] - a * .03)]; [tube(p, q) for p, q in zip(Q[:-1], Q[1:])]; tip(Q[-1], X[s][np.argmax(X[s] @ a)])
    h = X[head]; c0 = J["head"]; Q = [ring(head, np.array([0, u, c0[2] + .02]), x, z, 5, .25, .03) for u in (min(h[:, 1].min() + .03, J["head"][1] + .01), J["_top"][1] - .10, J["_top"][1] - .035)]; [tube(a, b) for a, b in zip(Q[:-1], Q[1:])]; tip(Q[-1], [0, h[:, 1].max(), c0[2] + .0]); V, F = np.array(V), np.array(F); T = cKDTree(X); o = []
    bc = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, .5], [.5, 2, 2], [2, .5, 2]]); bc /= bc.sum(1)[:, None]
    # and belongs to the piece that one sees there from outside
    at = np.cumsum([0] + [len(p["x"]) for p in P]); G = np.vstack([p["f"] + k for p, k in zip(P, at)]); of = np.concatenate([np.full(len(p["f"]), k) for k, p in enumerate(P)]); C = Scene(np.vstack([p["x"] for p in P]), G); c = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); pc = []
    for b in bc: m = (V[F] * b[None, :, None]).sum(1); k = C.hit(m + c * .05, -c, .12)[0]; pc.append(np.where(k >= 0, of[np.maximum(k, 0)], own[T.query(m, workers=8)[1]]))
    pc = np.array([np.bincount(a).argmax() for a in np.stack(pc, 1)])
    for i in np.unique(pc): u, a = np.unique(F[pc == i], return_inverse=True); o.append((P[i], V[u], a.reshape(-1, 3)))
    return o


def domes(p, k):
    """eyes of a few triangles: k of them each, a shallow dome in the lids"""
    V, F = [], []; x = p["x"][np.unique(p["f"])]
    for s in (-1, 1):
        q = x[x[:, 0] * s > 0]; A = np.c_[2 * q, np.ones(len(q))]; c = np.linalg.lstsq(A, (q * q).sum(1), rcond=None)[0]; r = np.sqrt(c[3] + (c[:3] ** 2).sum()); c = c[:3]; a = 2 * np.pi * (np.arange(k) + .5) / k; t = np.radians(58); n = len(V); V.append(c + [0, 0, r]); V.extend(c + r * np.array([np.sin(t) * np.cos(b), np.sin(t) * np.sin(b), np.cos(t)]) for b in a); F.extend((n, n + 1 + i, n + 1 + (i + 1) % k) for i in range(k))
    return np.array(V), np.array(F)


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
        if not len(f): continue
        if form and p["kind"] == "eye": o.append((p, *domes(p, 8 if form == 1 else 4))); continue
        n = bud.get(p["kind"], part.get(p["part"], 300)); n = int(n * extra); u, i = np.unique(f, return_inverse=True); v = p["x"][u]; f = i.reshape(-1, 3)
        if form and p["kind"] == "skin": f = shut(v, f, .0045); u2, i = np.unique(f, return_inverse=True); u, v = u[u2], v[u2]; f = i.reshape(-1, 3)
        if p["kind"] == "skin":                                                     # face and hands get their own share
            W = p["W"][u]; h = W[:, BI["head"]] > .3; a = h[f].all(1); hd = (W[:, BI["handL"]] + W[:, BI["handR"]] > .4)[f].all(1); rest = ~a & ~hd; X = []
            for sel, share in ((a, .56), (hd, .34), (rest, .10)):
                if sel.any(): uu, ii = np.unique(f[sel], return_inverse=True); X.append(reduced(v[uu], ii.reshape(-1, 3), max(12, n * share), .12 if plainer else .5))
            v, f = X[0]
            for vv, ff in X[1:]: f = np.vstack([f, ff + len(v)]); v = np.vstack([v, vv])
        else: v, f = reduced(v, f, n, .10 if plainer else .35, p["kind"] != "eye")
        o.append((p, v, f))
    return o


def worn_over(P, i):
    """what lies over the piece i"""
    p = P[i]; return [q for q in P[i + 1:] if q["part"] in (2, 3, 4) and q["kind"] not in ("plain", "hair", "lining")] if p["kind"] == "lining" or p["part"] in (0, 2, 4, 5) else []


def bare(W): return W[:, [BI["head"], BI["handL"], BI["handR"]]].sum(1) > .4


def tuck(x, over, gap, most=.02, times=2, free=None):
    """corners that come through the cloth above them go back under it, `gap` deep"""
    x = x.copy()
    for _ in range(times):
        for q in over:
            if "_out" not in q: q["_out"] = np.flatnonzero((q["A"][:, 2] != 8) & (q["A"][:, 2] != 5)); q["_kt"] = cKDTree(q["x"][q["_out"]])
            d, i = q["_kt"].query(x, workers=8); i = q["_out"][i]; g = ((x - q["x"][i]) * q["n"][i]).sum(1); beside = np.sqrt(np.maximum(d * d - g * g, 0)); m = np.maximum(g + gap, 0) * (d < most) * smooth(.012, .006, g) * smooth(.012, .006, beside)
            if free is not None: m = m * ~free
            x -= q["n"][i] * m[:, None]
    return x


def skinning(p, v):
    d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, 5, workers=8); k = 1 / (d + .002) ** 2; return (p["W"][i] * k[..., None]).sum(1) / k.sum(1)[:, None]


def facing(p, v, f, cage_=False):
    """normals of a coarse form; where its own cancel out or turn away, those of the fine surface"""
    n = normals(v, f); d, i = p.setdefault("_kd", cKDTree(p["x"])).query(v, workers=8); m = p["n"][i]; k = (n * m).sum(1); bad = ~(k > .3); n = norm(np.where(bad[:, None], m, n)); z = np.linalg.norm(n, axis=1) < .5; n[z] = norm(v[z] - v.mean(0)); return n


SHARE = dict(skin=1.5, hair=1.0, eye=2.2, plain=.8, lining=.45)


def atlas(sets, size, pad, scale):
    """sets: per form a list of (piece, v, f) -> per form (V, F, UV, N, number of piece per triangle)"""
    import xatlas
    M = []
    for si, S in enumerate(sets):
        for p, v, f in S:
            if p["kind"] == "skin":
                h = (skinning(p, v)[:, BI["head"]] > .5)[f].all(1); X = [(f[h], 2.5 if si == 0 else 2.0), (f[~h], 1.35)]
            else: X = [(f, SHARE.get(p["kind"], 1.))]
            for ff, k in X:
                if len(ff): u, i = np.unique(ff, return_inverse=True); M.append((si, p, v[u], i.reshape(-1, 3), k * scale[si], (normals(v, f) if si == 2 else facing(p, v, f))[u]))
    co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_cost = 3.; co.normal_deviation_weight = 1.6; co.normal_seam_weight = 1.; co.max_iterations = 3; po.padding = pad; po.bruteForce = False; po.resolution = 0; po.rotate_charts = True; po.bilinear = True; a = sum(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2 * k * k for _, _, v, f, k, _ in M); t = size * np.sqrt(.62 / a); at = xatlas.Atlas(); [at.add_mesh((v * k).astype(np.float32), f.astype(np.uint32), n.astype(np.float32)) for _, _, v, f, k, n in M]
    for _ in range(14):
        po.texels_per_unit = float(t); at.generate(co, po)
        if max(at.width, at.height) <= size and at.atlas_count == 1: break
        t *= min(.97, (size / max(at.width, at.height)) ** .8)
    out = [[[], [], [], [], [], 0] for _ in sets]
    for i, (si, p, v, f, k, n) in enumerate(M): vm, ff, uv = at.get_mesh(i); o = out[si]; o[0].append(v[vm]); o[1].append(ff.astype(int) + o[5]); o[2].append(uv * [at.width / size, at.height / size]); o[3].append(n[vm]); o[4].append(np.full(len(ff), id(p))); o[5] += len(vm)
    print("      atlas %d: %d x %d, %.0f%% used, %d pieces of cloth" % (size, at.width, at.height, at.utilization * 100 if np.isscalar(at.utilization) else 0, at.chart_count), flush=True); return [[np.vstack(o[0]), np.vstack(o[1]), np.vstack(o[2]), np.vstack(o[3]), np.concatenate(o[4])] for o in out]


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
    P = d["pieces"]; by = {id(p): p for p in P}; R = size * ss; at = np.cumsum([0] + [len(q[0]) for q in forms]); V = np.vstack([q[0] for q in forms]); F = np.vstack([q[1] + a for q, a in zip(forms, at)]); U = np.vstack([q[2] for q in forms]); N = np.vstack([q[3] for q in forms]); I = np.concatenate([q[4] for q in forms]); tri = np.full((R, R), -1, np.int64); bar = np.zeros((R, R, 3)); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, 0., False); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, -.02, True); on = tri >= 0; T = tri[on]; B = bar[on][..., None]; p = (V[F[T]] * B).sum(1); n = norm((N[F[T]] * B).sum(1)); m = len(T); col, tint, rough, high = np.zeros((m, 3)), np.zeros(m), np.zeros(m), np.zeros(m); nh, xh, wh = n.copy(), p.copy(), np.zeros((m, 24), np.float32); Jw = type("w", (), d["wearer"])
    for q in P:
        k = np.flatnonzero(I[T] == id(q))
        if not len(k): continue
        hf = q["f"]; hf = hf if lips or q["part"] in (1, 7) else hf[q["much"]] if q["part"] == 0 else hf[(q["A"][hf, 2] != 8).all(1)]; S = Scene(q["x"], hf); gn = norm(np.cross(q["x"][hf[:, 1]] - q["x"][hf[:, 0]], q["x"][hf[:, 2]] - q["x"][hf[:, 0]])); best = np.full(len(k), 9.); pr = np.full(len(k), -1); uu, vv = np.zeros(len(k)), np.zeros(len(k)); reach = .03
        for s in ((1, -1) if q["part"] != 5 else (0,)): i, a, b, t = S.hit(p[k] - n[k] * s * 1e-4, n[k] * s, reach) if s else S.hit(p[k] + n[k] * .007, -n[k], reach); ok = (i >= 0); ok[ok] &= (gn[i[ok]] * n[k][ok]).sum(1) > .1; ok &= t < best; best[ok], pr[ok], uu[ok], vv[ok] = t[ok], i[ok], a[ok], b[ok]
        miss = np.flatnonzero(pr < 0)
        if len(miss):                                                               # nothing along the normal: the nearest place that looks the same way
            c = cKDTree(q["x"][hf].mean(1)); j = c.query(p[k][miss], 6, workers=8)[1]; g = np.einsum("mkj,mj->mk", gn[j], n[k][miss]); pr[miss] = j[np.arange(len(miss)), (g > .1).argmax(1)]; uu[miss] = vv[miss] = 1 / 3
        w = np.stack([1 - uu - vv, uu, vv], 1)[..., None]; f = hf[pr]; X = (q["x"][f] * w).sum(1); M = norm((q["n"][f] * w).sum(1)); A = (q["A"][f] * w).sum(1); A[:, 2] = q["A"][f[:, 0], 2]; Wt = (q["W"][f] * w).sum(1); r = np.full(len(k), 9.)
        if "rimpts" in q: r = q.setdefault("_rt", cKDTree(q["rimpts"])).query(A[:, 4:7], workers=8)[0]; r = np.where((A[:, 2] == 5) | (A[:, 2] == 8), 9., r)
        if "collar" in q: c5 = A[:, 2] == 5; r[c5] = q.setdefault("_rc", cKDTree(q["collar"]["rim"])).query(X[c5], workers=8)[0]
        kd, look = q["paint"] if isinstance(q.get("paint"), tuple) else (q["kind"], q.get("paint", {})); info = dict(x=X, n=M, A=A, W=Wt, rim=r, piece=q, w=Jw, face=q.get("face")); info["lips"] = (q["lips"][f] * w[..., 0]).sum(1) if "lips" in q else None; c, t, ro, h = KIND[kd](info, **look); col[k], tint[k], rough[k], high[k] = c * np.where(t > .5, .5, 1.)[:, None] if False else c * (1 - .5 * t)[:, None], t, ro, h; nh[k], xh[k], wh[k] = M, X, Wt
    # directions of the picture on the low form
    a, b, c = F[:, 0], F[:, 1], F[:, 2]; e1, e2 = V[b] - V[a], V[c] - V[a]; u1, u2 = U[b] - U[a], U[c] - U[a]; dt = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; dt = np.where(np.abs(dt) < 1e-12, 1e-12, dt); Tu = (e1 * u2[:, 1:2] - e2 * u1[:, 1:2]) / dt[:, None]; Tv = (e2 * u1[:, 0:1] - e1 * u2[:, 0:1]) / dt[:, None]; mu, mv = np.linalg.norm(Tu, axis=1)[T] / R, np.linalg.norm(Tv, axis=1)[T] / R; tu, tv = norm(Tu[T]), norm(Tv[T]); H = np.full((R, R), np.nan); H[on] = high
    def slope(ax):
        f_, b_ = np.roll(H, -1, ax) - H, H - np.roll(H, 1, ax); return np.nan_to_num(np.nanmean(np.stack([f_, b_]), 0))[on]
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); hu, hv = slope(1) / np.maximum(mu, 1e-6), slope(0) / np.maximum(mv, 1e-6)
    z = np.maximum((nh * n).sum(1), .25); g = nh / z[:, None] - n; gu, gv = (g * tu).sum(1) - np.clip(hu, -1.2, 1.2), (g * tv).sum(1) - np.clip(hv, -1.2, 1.2); cs = (tu * tv).sum(1); dn = np.maximum(1 - cs * cs, .2); ax_, bx_ = (gu - cs * gv) / dn, (gv - cs * gu) / dn; nx, ny = np.clip(ax_, -1, 1), np.clip(-bx_, -1, 1)
    # sky: from the fine surface, at rest and with the arms away
    keep = np.zeros((R, R), bool); st = ss; keep[st // 2::st, st // 2::st] = True; kk = keep[on]; X = np.vstack([q["x"] for q in P]); W = np.vstack([q["W"] for q in P]); o = np.cumsum([0] + [len(q["x"]) for q in P]); Fh = np.vstack([q["f"][v[0]] + a for q, a, v in zip(P, o, vis)]); sky = np.zeros(kk.sum()); xs, ns, ws = xh[kk], nh[kk], wh[kk]; ws = ws / np.maximum(ws.sum(1, keepdims=True), 1e-6); D = spots(rays)
    for M, share in zip(poses(d["J"])[:2], (.55, .45)):
        S = Scene(move(M, X, W), Fh); y, q = move(M, xs, ws, ns); t, b = frame(q)
        for r in D: sky += share * ~S.dark(y + q * .0016, t * r[0] + b * r[1] + q * r[2], .75)
    sky /= rays
    if dim: sky = np.maximum(sky, np.where(np.isin(I[T][kk], [id(q) for q in P if q["part"] == 0]), .55, dim))
    def down(x, k=None):
        """mean over the finer texels that are painted, then the empty ones take their nearest neighbour"""
        x = x.reshape(m, -1); c = np.zeros((R, R, x.shape[1])); c[on] = x; w = on.reshape(size, ss, size, ss).sum((1, 3)); c = c.reshape(size, ss, size, ss, -1).sum((1, 3)) / np.maximum(w, 1)[..., None]; i = distance_transform_edt(w == 0, return_distances=False, return_indices=True); return c[i[0], i[1]]
    sk = np.zeros((size, size)); ok = np.zeros((size, size), bool); yy, xx = np.nonzero(on); yy, xx = yy[kk] // ss, xx[kk] // ss; sk[yy, xx] = sky; ok[yy, xx] = True; i = distance_transform_edt(~ok, return_distances=False, return_indices=True); sk = sk[i[0], i[1]]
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
            q["x"] = tuck(q["x"], ov, .0022, free=bare(q["W"]) if q["part"] == 0 else None); q["n"] = normals(q["x"], q["f"])
            for k in ("_kd", "_kt", "_out"): q.pop(k, None)
    vis = seen(P, J); say("seen: " + ", ".join("%s %.0f%%" % (p["kind"], 100 * v[0].mean()) for p, v in zip(P, vis)))
    for p, v in zip(P, vis): p["much"] = v[1][v[0]]; p["f"] = p["f"][v[0]]                                  # from here on only what can be seen exists
    P = [p for p in P if len(p["f"])]; d["pieces"] = P; vis = [(np.ones(len(p["f"]), bool), None) for p in P]; big = [p for p in P if p["kind"] != "plain"]; L = []
    for k, (bud, part, most, gap, reach) in enumerate(((BUD0, PART0, 15700, .004, .03), (BUD1, PART1, 2950, .009, .03), (BUD2, PART2, 590, .014, .03))):
        S = P if k < 2 else big; ask = sum(bud.get(p["kind"], part.get(p["part"], 0)) for p in S); share = most / ask
        for _ in range(6):
            l = low(S, [(p["much"] if k else np.ones(len(p["f"]), bool), None) for p in S], bud, part, share, k); n = sum(len(f) for _, _, f in l)
            if n <= most: break
            share *= .97 * most / n
        o = []
        for p, v, f in l:
            ov = worn_over(P, next(i for i, q in enumerate(P) if q is p)); o.append((p, tuck(v, ov, gap, reach, 2, bare(skinning(p, v)) if p["part"] == 0 else None) if ov else v, f))
        L.append(o); say("l%d %d: %s" % (k, n, " ".join("%s %d" % (p["kind"], len(f)) for p, _, f in l)))
    L.append(cage([p for p in big if p["kind"] not in ("lining", "eye")], J)); say("l3 %d" % sum(len(f) for _, _, f in L[-1]))
    A0 = atlas(L[:1], 1024, 3, [1.]); A1 = atlas(L[1:], 512, 2, [1., .42, .24]); say("unwrapped"); by = {id(p): p for p in P}; R = {}
    for k, (A, size, ss) in enumerate(((A0, 1024, 2), (A1, 512, 3))):
        pic = bake(d, A, size, ss, vis, dim=.22 * k, lips=k == 0); say("painted %d" % size)
        for a, x in pic.items(): R[f"{a}{k}"] = x.astype(np.float32)
    forms = {}
    for k, (V, F, U, N, I) in enumerate(A0 + A1):
        part = np.zeros(len(V), int); W = np.zeros((len(V), 24))
        for i in np.unique(I): u = np.unique(F[I == i]); part[u] = by[i]["part"]; W[u] = skinning(by[i], V[u])
        forms |= {f"v{k}": V, f"f{k}": F, f"u{k}": U, f"n{k}": N, f"p{k}": part, f"w{k}": W}
    np.savez(out + "baked.npz", **R, **forms); say("done"); return d


if __name__ == "__main__":
    for n in sys.argv[1:]: main(n)
