"""Tailored forms: a garment begins as a smooth hollow shape round the body, with its own looseness from place to place, which bridges hollows and hangs straight down where cloth would.
Everything here happens in the pose of the base mesh, arms and legs apart (Person.v0)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes
from mh import BI, base, norm, normals, tris

smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a + 1e-12), 0, 1))
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)


class Grid:
    def __init__(g, lo, hi, h): g.lo, g.h = np.array(lo, float), h; g.n = tuple(np.ceil((np.array(hi) - lo) / h).astype(int) + 1); g.ax = [g.lo[k] + h * np.arange(g.n[k]) for k in range(3)]
    def points(g): return np.stack(np.meshgrid(*g.ax, indexing="ij"), -1).reshape(-1, 3)
    def surface(g, F, level=0.):
        if F.min() > level or F.max() < level: raise ValueError("no surface")
        v, f, *_ = marching_cubes(F, level, spacing=(g.h,) * 3); return v + g.lo, f
    def at(g, F, p, order=1): return map_coordinates(F, ((p - g.lo) / g.h).T, order=order, mode="nearest")


def beyond(w, q, sg, d, near):
    """no place outside the convex outline of the trunk and legs at its height is inside, whatever the directions of the nearest points say: a single wrong one would throw a slab of cloth out behind her"""
    from mh import BI
    if len(w.W) != len(w.p): return sg                                          # a foot by itself
    arm = w.W[:, [BI[a + s] for a in ("clav", "uarm", "farm", "hand") for s in "LR"]].sum(1); p = w.p[arm < .3]; i = np.flatnonzero((sg < 0) & (d > .008) & (arm[near] < .3)); a = np.arange(64) / 64 * 2 * np.pi; D = np.stack([np.sin(a), np.cos(a)]); lv = np.round(q[i, 1] / .01).astype(int); o = np.argsort(p[:, 1]); y = p[o, 1]; S = p[o][:, [0, 2]] @ D; sg = sg.copy()
    for l in np.unique(lv):
        m, n = np.searchsorted(y, [l * .01 - .016, l * .01 + .016])
        if n - m < 12: continue
        j = i[lv == l]; out = ((q[j][:, [0, 2]] @ D) > S[m:n].max(0) + .003).any(1); sg[j[out]] = d[j[out]]
    return sg


class Wearer:
    """the body as points close together, with what each belongs to"""
    def __init__(w, P):
        w.P = P; f = tris(P.f); f = f[:, ::-1]; J = P.J0; W = P.W24
        import scipy.sparse as sp
        # under clothes the trunk is even: small things are held by what is worn below. A mean over the skin near by keeps the girth, whatever the mesh is like there
        v = P.v0; u = np.unique(f); on = W[:, [BI["hips"], BI["spine"], BI["chest"]]].sum(1); ar = np.zeros(len(v)); np.add.at(ar, f.ravel(), np.repeat(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1), 3)); own = u[(on + W[:, [BI["thighL"], BI["thighR"]]].sum(1))[u] > .3]; to = u[on[u] > .3]; t = cKDTree(v[own]); k = smooth(.3, .7, on[to])[:, None]
        band = smooth(J["spine"][1] + .02, J["spine"][1] + .08, v[to, 1]) * smooth(J["uarmL"][1] + .02, J["uarmL"][1] - .04, v[to, 1]) * smooth(.01, .05, v[to, 2] - J["chest"][2])
        for size, share in ((.016, k), (.016, k), (.030 if P.sex > .5 else .020, k * band[:, None])):
            m = t.sparse_distance_matrix(cKDTree(v[to]), size * 2.4, output_type="coo_matrix"); w_ = np.exp(-.5 * (m.data / size) ** 2) * ar[own][m.row]; M = sp.coo_matrix((w_, (m.col, m.row)), (len(to), len(own))).tocsr(); M = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M
            for q in (P.v, P.v0): q[to] += share * (M @ q[own] - q[to])
        v = P.v0; n = normals(v, f)
        if (n[np.unique(f)] * (v[np.unique(f)] - v[np.unique(f)].mean(0))).sum() < 0: f = f[:, ::-1]; n = -n
        w.f = f; e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); u = np.unique(f); m = f.mean(1).astype(int) * 0
        w.p = np.vstack([v[u], (v[e[:, 0]] + v[e[:, 1]]) / 2, v[f].mean(1)]); w.n = norm(np.vstack([n[u], n[e[:, 0]] + n[e[:, 1]], n[f].sum(1)])); w.W = np.vstack([W[u], (W[e[:, 0]] + W[e[:, 1]]) / 2, W[f].mean(1)])
        rest = P.v; nr = normals(rest, f); w.pr = np.vstack([rest[u], (rest[e[:, 0]] + rest[e[:, 1]]) / 2, rest[f].mean(1)]); w.src = np.vstack([np.c_[u, u, u], np.c_[e, e[:, :1]], f])
        W = w.W; w.arm = {S: W[:, [BI[k + S] for k in ("uarm", "farm", "hand")]].sum(1) for S in "LR"}; w.leg = {S: W[:, [BI[k + S] for k in ("thigh", "shin", "foot", "toe")]].sum(1) for S in "LR"}; w.head = W[:, BI["head"]]; w.neck = W[:, BI["neck"]]; w.trunk = 1 - w.arm["L"] - w.arm["R"] - w.leg["L"] - w.leg["R"] - w.head
        w.J = J; w.t = cKDTree(w.p); w.hand = {S: W[:, BI["hand" + S]] for S in "LR"}
        # how far along an arm: 0 shoulder, 1 elbow, 2 wrist; along a leg: 0 hip, 1 knee, 2 ankle
        w.crotch = J["thighL"][1] - .055; w.top = J["neck"][1]

    def reaching(w, far=6, step=.012):
        """the same body with forearms that go on beyond the wrist: a sleeve has to end somewhere on an arm, not on the round end of one"""
        import copy
        b = copy.copy(w); P, N, V, S_ = [w.p], [w.n], [w.W], []
        for S in "LR":
            i = BI["farm" + S]; t = w.arm_t(w.p, S); k = np.flatnonzero((w.W[:, i] > .45) & (t > 1.84) & (t < 2.02)); ax = norm(w.J["hand" + S] - w.J["farm" + S]); q = np.zeros((len(k), w.W.shape[1])); q[:, i] = 1
            for a in range(1, far + 1): P.append(w.p[k] + ax * step * a); N.append(norm(w.n[k] - ax * (w.n[k] @ ax)[:, None])); V.append(q); S_.append((S, len(k)))
        b.p, b.n, b.W = np.vstack(P), np.vstack(N), np.vstack(V); m = sum(n for _, n in S_); own = np.concatenate([np.full(n, S) for S, n in S_]); z = np.zeros(m); b.arm = {S: np.r_[w.arm[S], (own == S) * 1.] for S in "LR"}; b.leg = {S: np.r_[w.leg[S], z] for S in "LR"}; b.hand = {S: np.r_[w.hand[S], z] for S in "LR"}
        for k in ("head", "neck", "trunk"): setattr(b, k, np.r_[getattr(w, k), z])
        b.t = cKDTree(b.p); b._g = None; return b

    def along(w, p, a, b, c):
        J = w.J; q = lambda x, y: ((p - J[x]) @ (J[y] - J[x])) / ((J[y] - J[x]) @ (J[y] - J[x])); s, t = q(a, b), q(b, c); return np.where(s + t * 0 < 1, np.where(t > 0, np.maximum(s, 1 + t * (s > .9)), s), 1 + np.maximum(t, 0))

    def arm_t(w, p, S): return w.along(p, "uarm" + S, "farm" + S, "hand" + S)
    def leg_t(w, p, S): return w.along(p, "thigh" + S, "shin" + S, "foot" + S)

    def solid(w, G):
        """for the places of a grid: way to the skin, whether inside the body, which point of it is nearest"""
        if getattr(w, "_g", None) is not G:
            q = G.points(); d, k = w.t.query(q, 3, workers=8); g = ((q[:, None] - w.p[k]) * w.n[k]).sum(-1); wt = 1 / np.maximum(d, 1e-4) ** 2; sg = beyond(w, q, (g * wt).sum(1) / wt.sum(1), d[:, 0], k[:, 0]); w._g, w._s = G, (d[:, 0], sg, k[:, 0], q)
        return w._s

    def field(w, G, pick, ease, soft=1.):
        """distance to the picked part of the body less its looseness: ease(points of the body, normals) -> metres.
        Inside or outside is asked of the whole body: a part alone is open at its ends and has no inside there"""
        i = np.flatnonzero(pick); p, n = w.p[i], w.n[i]; da, sg, ka, q = w.solid(G); d, k = cKDTree(p).query(q, 3, workers=8); wt = 1 / np.maximum(d, 1e-4) ** 2; e = np.asarray(ease(p, n), float) * np.ones(len(p)); E = (e[k] * wt).sum(1) / wt.sum(1)
        own = pick[ka]; s = np.where((sg < 0) & own & (da < .16), -da, d[:, 0]); m = own & (da < .02) & (np.abs(sg) < da); s[m] = sg[m]; F = (s - E).reshape(G.n); return gaussian_filter(F, soft) if soft else F


PERIOD = 2 * np.pi * np.array([.165, .055, .055, .08, .08, 1e3, 1e3, 1e3, 1e3, 1e3])        # column 0 of A starts again after once round the body, an arm, a leg


def closing(G, F, r):
    """fills hollows narrower than r"""
    v, f = G.surface(F, r); d = cKDTree(np.vstack([v, v[f].mean(1)])).query(G.points(), workers=8)[0].reshape(G.n); return np.minimum(F, np.where(F < r, r - d, r + d))


def hang(G, F, k):
    """from above downwards: never further in than what is above it less k per metre (a number, or one for every height of the grid)"""
    F = F.copy(); k = np.broadcast_to(k, F.shape[1])
    for j in range(F.shape[1] - 2, -1, -1): F[:, j] = np.minimum(F[:, j], F[:, j + 1] + k[j] * G.h)
    return F


def clip(v, f, A, s):
    """keeps the part of the mesh where s > 0, cutting triangles; A: more numbers per corner that go along"""
    s = np.where(np.abs(s) < 1e-7, 1e-7, s); X = np.hstack([v, A]); pos = s > 0; k = pos[f].sum(1); out = [f[k == 3]]; new, at = [], {}; n = len(v); ids = []
    def cut(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in at: t = s[a] / (s[a] - s[b]); xb = X[b].copy(); r = PERIOD[min(max(int(X[a, 5]), 0), 9)] if X.shape[1] > 5 else 0; xb[3] = X[a, 3] + (X[b, 3] - X[a, 3] + r / 2) % r - r / 2 if r else xb[3]; new.append(X[a] * (1 - t) + xb * t); at[key] = n + len(new) - 1; ids.append(key)
        return at[key]
    T = []
    for t in f[(k == 1) | (k == 2)]:
        p = pos[t]
        if p.sum() == 1: i = int(np.argmax(p)); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; T.append((a, cut(a, b), cut(a, c)))
        else: i = int(np.argmin(p)); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; x, y = cut(b, a), cut(c, a); T += [(x, b, c), (x, c, y)]
    X = np.vstack([X] + ([np.array(new)] if new else [])); f = np.vstack(out + ([np.array(T)] if T else [])).astype(int); u, inv = np.unique(f, return_inverse=True); X = X[u]; f = inv.reshape(-1, 3); e = np.linalg.norm(X[f, :3] - X[np.roll(f, 1, 1), :3], axis=-1); r = np.median(e) * .22; p = cKDTree(X[:, :3]).query_pairs(r, output_type="ndarray")
    if len(p):                                                                 # slivers along the cut
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        n = len(X); _, l = cg.connected_components(sp.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (n, n)), False); first = np.full(l.max() + 1, n); np.minimum.at(first, l, np.arange(n)); f = first[l][f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; u, inv = np.unique(f, return_inverse=True); X = X[u]; f = inv.reshape(-1, 3)
    return X[:, :3], f, X[:, 3:]


def even(v, f, h, rounds=6):
    """the same surface out of triangles of one size"""
    import pymeshlab as ml
    m = ml.MeshSet(verbose=False); m.add_mesh(ml.Mesh(v, f)); m.meshing_merge_close_vertices(threshold=ml.PureValue(h * .05)); m.meshing_isotropic_explicit_remeshing(iterations=rounds, targetlen=ml.PureValue(h), featuredeg=40, checksurfdist=False); m.meshing_remove_null_faces(); q = m.current_mesh(); v, f = q.vertex_matrix(), q.face_matrix().astype(int); return whole(v, f, h * .2)


def whole(v, f, r):
    """corners closer than r become one, triangles without area go"""
    from scipy.spatial import cKDTree as T
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    p = T(v).query_pairs(r, output_type="ndarray"); n = len(v)
    if len(p): _, l = cg.connected_components(sp.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (n, n)), False); first = np.full(l.max() + 1, n); np.minimum.at(first, l, np.arange(n)); f = first[l][f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; _, i = np.unique(np.sort(f, 1), axis=0, return_index=True); f = f[np.sort(i)]; u, inv = np.unique(f, return_inverse=True); return v[u], inv.reshape(-1, 3)


def biggest(v, f, A=None, keep=1, least=0.):
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    n = len(v); A_ = sp.coo_matrix((np.ones(3 * len(f)), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), (n, n)); c, l = cg.connected_components(A_, False); z = np.bincount(l[f[:, 0]], minlength=c); k = np.argsort(-z)[:keep]; k = k[z[k] >= least * z.max()]; f = f[np.isin(l[f[:, 0]], k)]; u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3), (A[u] if A is not None else None)


def loops(f):
    """rims of a mesh, each a ring of corners in the order of its triangles"""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); s = {(a, b) for a, b in e.tolist()}; nx = {}
    for a, b in e.tolist():
        if (b, a) not in s: nx.setdefault(a, []).append(b)
    out = []
    while nx:
        a = next(iter(nx)); r = [a]
        while True:
            l = nx.get(r[-1])
            if not l: break
            b = l.pop(); 
            if not l: nx.pop(r[-1], None)
            if b == r[0]: out.append(np.array(r)); break
            r.append(b)
        else: pass
        if a in nx and not nx[a]: nx.pop(a)
    return [r for r in out if len(r) > 5]
