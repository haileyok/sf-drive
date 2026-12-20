"""Unwrapping for the crowd: few large pieces of one density. A mesh is divided by the way its triangles look, each part is laid flat (conformal first, then as rigid as possible), what folds over goes on its own, and all is packed by its real outline.
charts(v, f, dirs) -> list of (triangles, uv per corner of the chart, corners); pack(charts, size, pad, keep) -> scale, places"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from numba import njit
from scipy.sparse.linalg import splu, spsolve
from mh import norm


def beside(f):
    """pairs of triangles that share an edge, and that edge"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); t = np.tile(np.arange(len(f)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, t = e[o], t[o]; s = np.flatnonzero((e[1:] == e[:-1]).all(1)); return t[s], t[s + 1], e[s]


def parts(v, f, dirs, smooth=6, stay=.55):
    """a number per triangle: which of the directions it belongs to, in large connected parts"""
    g = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); a = np.linalg.norm(g, axis=1); i, j, e = beside(f); n = len(f); l = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); M = sp.coo_matrix((np.r_[l, l], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); D = np.maximum(np.asarray(M.sum(1)).ravel(), 1e-9); s = g.copy()
    for _ in range(smooth): s = .5 * s + .5 * sp.diags(1 / D) @ (M @ s)
    s = norm(s); cost = 1 - s @ np.asarray(dirs, float).T; lab = cost.argmin(1); k = len(dirs)
    for _ in range(40):
        near = sp.diags(1 / D) @ (M @ np.eye(k)[lab]); new = (cost + stay * (1 - near) * 2).argmin(1)
        if (new == lab).all(): break
        lab = new
    # small parts go to the neighbour with the longest common edge
    for _ in range(12):
        same = lab[i] == lab[j]; c, p = cg.connected_components(sp.coo_matrix((np.ones(same.sum()), (i[same], j[same])), (n, n)), False); area = np.bincount(p, a, c); small = area < max(.02 * a.sum(), 1e-9) if c > k else np.zeros(c, bool); cut = ~same; B = sp.coo_matrix((np.r_[l[cut], l[cut]], (np.r_[p[i[cut]], p[j[cut]]], np.r_[p[j[cut]], p[i[cut]]])), (c, c)).tocsr(); done = True; to = np.arange(c); lp = np.zeros(c, int); lp[p] = lab
        for q in np.flatnonzero(small):
            r = B[q]
            if r.nnz: w = r.indices[r.data.argmax()]; to[q] = w; done = False
        if done: break
        lab = lp[to[p]]
    return p


def flat(v, f):
    """triangles laid out in the plane, one by one: (n, 3, 2)"""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; x = norm(b - a); n = norm(np.cross(b - a, c - a)); y = np.cross(n, x); return np.stack([np.zeros((len(f), 2)), np.stack([((b - a) * x).sum(1), 0 * a[:, 0]], 1), np.stack([((c - a) * x).sum(1), ((c - a) * y).sum(1)], 1)], 1)


def lay(v, f, rounds=14):
    """places in the plane for the corners, with as little stretch as can be"""
    n, m = len(v), len(f); X = flat(v, f); ar = np.maximum((X[:, 1, 0] * X[:, 2, 1]) / 2, 1e-12); w = 1 / np.sqrt(2 * ar)
    # conformal: two corners are held
    d0 = v - v.mean(0); p = int((d0 ** 2).sum(1).argmax()); q = int(((v - v[p]) ** 2).sum(1).argmax()); R, C, V = [], [], []
    for k in range(3): e = X[:, (k + 2) % 3] - X[:, (k + 1) % 3]; r = np.arange(m); R += [r, r, r + m, r + m]; C += [f[:, k], f[:, k] + n, f[:, k], f[:, k] + n]; V += [e[:, 0] * w, -e[:, 1] * w, e[:, 1] * w, e[:, 0] * w]
    A = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (2 * m, 2 * n)).tocsc(); held = np.array([p, q, p + n, q + n]); val = np.array([0, np.linalg.norm(v[p] - v[q]), 0, 0]); free = np.setdiff1d(np.arange(2 * n), held); b = -A[:, held] @ val; Af = A[:, free]; u = np.zeros(2 * n); u[held] = val
    import warnings; warnings.simplefilter("ignore")
    try: u[free] = spsolve((Af.T @ Af + 1e-12 * sp.eye(len(free))).tocsc(), Af.T @ b)
    except Exception: pass
    u = np.stack([u[:n], u[n:]], 1)
    if not np.isfinite(u).all(): u = X.reshape(-1, 2)[:n] * 0 + v[:, :2]
    # as rigid as possible
    co = np.stack([((X[:, (k + 1) % 3] - X[:, k]) * (X[:, (k + 2) % 3] - X[:, k])).sum(1) / (2 * ar) for k in range(3)], 1); co = np.clip(co, .02, 20); I, J, K = [], [], []
    for k in range(3): i, j = f[:, (k + 1) % 3], f[:, (k + 2) % 3]; I.append(i); J.append(j); K.append(co[:, k])
    I, J, K = map(np.concatenate, (I, J, K)); L = sp.coo_matrix((np.r_[-K, -K, K, K], (np.r_[I, J, I, J], np.r_[J, I, I, J])), (n, n)).tocsc() + sp.coo_matrix(([1.], ([p], [p])), (n, n)).tocsc(); S = splu(L)
    for _ in range(rounds):
        U = u[f]; T = np.zeros((m, 2, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; T += co[:, k][:, None, None] * np.einsum("ni,nj->nij", U[:, i] - U[:, j], X[:, i] - X[:, j])
        a, b_, c, d = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1]; x, y = a + d, c - b_; r = np.maximum(np.hypot(x, y), 1e-12); co_, si = x / r, y / r; B = np.zeros((n, 2))
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; e = X[:, i] - X[:, j]; z = np.stack([co_ * e[:, 0] - si * e[:, 1], si * e[:, 0] + co_ * e[:, 1]], 1) * co[:, k][:, None]; np.add.at(B, f[:, i], z); np.add.at(B, f[:, j], -z)
        u = S.solve(B)
    U = u[f]; s = (U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 2, 0] - U[:, 0, 0]) * (U[:, 1, 1] - U[:, 0, 1]); return u, s / (2 * ar)


@njit(cache=True)
def clash(uv, f, off, W, H):
    """pairs of triangles that cover the same place"""
    own = np.full((H, W), -1, np.int64); A, B = [0], [0]
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9: continue
        for y in range(max(0, int(min(a[1], b[1], c[1]))), min(H - 1, int(max(a[1], b[1], c[1]))) + 1):
            for x in range(max(0, int(min(a[0], b[0], c[0]))), min(W - 1, int(max(a[0], b[0], c[0]))) + 1):
                px, py = x + .5, y + .5; v = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / d; w = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / d
                if v > 1e-6 and w > 1e-6 and 1 - v - w > 1e-6:
                    if own[y, x] >= 0: A.append(own[y, x]); B.append(t)
                    else: own[y, x] = t
    return np.array(A[1:]), np.array(B[1:])


def folded(v, f, x, fine=.0011):
    """triangles that lie over others of the same chart: of each pair the one that looks more away from the whole"""
    y = (x - x.min(0)) / fine; W, H = (np.ceil(y.max(0)).astype(int) + 2); a, b = clash(y, f.astype(np.int64), 0, int(W), int(H)); out = np.zeros(len(f), bool)
    if not len(a): return out
    g = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); m = norm(g.sum(0)); c = norm(g) @ m; w = np.where(c[a] < c[b], a, b); out[w] = True; return out


def cut(f, pick): u, i = np.unique(f[pick], return_inverse=True); return u, i.reshape(-1, 3)


def pieces(f):
    n = f.max() + 1; _, l = cg.connected_components(sp.coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (n, n)), False); l = l[f[:, 0]]; return [np.flatnonzero(l == k) for k in np.unique(l)]


def charts(v, f, dirs, deep=0):
    """list of (numbers of the triangles, corners used, triangles in them, uv in metres)"""
    out, rest = [], []; p = parts(v, f, dirs)
    for k in np.unique(p):
        t = np.flatnonzero(p == k); u, g = cut(f, t); x, s = lay(v[u], g); bad = (s < .15) | (s > 6); bad |= folded(v[u], g, x); rest += list(t[bad]); good = t[~bad]
        if not len(good): continue
        _, h = cut(f, good)
        for q in pieces(h): tt = good[q]; u2, g2 = cut(f, tt); out.append((tt, u2, g2, x[np.searchsorted(u, u2)]))
    if rest:
        rest = np.array(sorted(rest)); _, h = cut(f, rest)
        for q in pieces(h):
            tt = rest[q]
            if deep < 2 and len(tt) > 6: sub = [tt[c[0]] for c in charts(v, f[tt], np.vstack([np.eye(3), -np.eye(3)]), deep + 1)]
            elif len(tt) > 1: sub = [tt[[i]] for i in range(len(tt))]
            else: sub = [tt]
            for s_ in sub:
                u2, g2 = cut(f, s_); x, s = lay(v[u2], g2, 6) if len(s_) > 1 else (flat(v, f[s_])[0][np.argsort(f[s_][0])], np.ones(1))
                if (s < .1).any() and len(s_) > 1:
                    for i in s_: out.append((np.array([i]), *cut(f, [i]), flat(v, f[[i]])[0][np.argsort(f[i])]))
                else: out.append((s_, u2, g2, x))
    return out


@njit(cache=True)
def draw(uv, f, M):
    H, W = M.shape
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]); y0, y1 = max(0, int(np.floor(min(a[1], b[1], c[1])))), min(H - 1, int(np.floor(max(a[1], b[1], c[1])))); x0, x1 = max(0, int(np.floor(min(a[0], b[0], c[0])))), min(W - 1, int(np.floor(max(a[0], b[0], c[0]))))
        if abs(d) < 1e-9: M[y0:y1 + 1, x0:x1 + 1] = 1; continue
        ea = (abs(b[1] - c[1]) + abs(b[0] - c[0])) / abs(d) * .5; eb = (abs(c[1] - a[1]) + abs(c[0] - a[0])) / abs(d) * .5; ec = (abs(a[1] - b[1]) + abs(a[0] - b[0])) / abs(d) * .5
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5; v = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / d; w = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / d
                if v >= -eb and w >= -ec and 1 - v - w >= -ea: M[y, x] = 1


@njit(cache=True)
def find(full, m, y_from):
    """lowest place where the mask m fits into the picture"""
    H, W = full.shape; h, w = m.shape; ys, xs = np.nonzero(m); o = np.random.permutation(len(ys)); ys, xs = ys[o], xs[o]
    for y in range(y_from, H - h + 1):
        x = 0
        while x <= W - w:
            ok = True
            for k in range(len(ys)):
                if full[y + ys[k], x + xs[k]]: ok = False; break
            if ok: return y, x
            x += 1
    return -1, -1


def pack(C, size, pad, density, taken=None, tight=.80):
    """C: uv in metres times their importance. Gives texels per metre and for every chart its uv in texels. taken: mask of texels that are not free"""
    from scipy.ndimage import binary_dilation
    area = sum(abs(np.cross(np.c_[x[g[:, 1]] - x[g[:, 0]], np.zeros(len(g))], np.c_[x[g[:, 2]] - x[g[:, 0]], np.zeros(len(g))])[:, 2]).sum() / 2 for g, x in C); R = []
    for g, x in C:                                                               # the turn with the smallest box, upright
        x = x - x.mean(0); best = None
        for a in np.radians(np.arange(0, 90, 7.5)): y = x @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); e = np.ptp(y, axis=0); best = min(best or (9e9,), (e[0] * e[1] + 1e-12 * a, a), key=lambda q: q[0])
        a = best[1]; y = x @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); y = y[:, ::-1] * [1, -1] if np.ptp(y[:, 0]) > np.ptp(y[:, 1]) else y; R.append(y - y.min(0))
    free = size * size - (0 if taken is None else taken.sum()); s = np.sqrt(tight * free / area); ball = np.hypot(*np.mgrid[-pad:pad + 1, -pad:pad + 1]) <= pad + .3; lo = None
    sort = [lambda i: -np.ptp(R[i][:, 1]) * np.ptp(R[i][:, 0]), lambda i: -np.ptp(R[i][:, 1]) - .3 * np.ptp(R[i][:, 0]), lambda i: -max(np.ptp(R[i], axis=0)), lambda i: -np.ptp(R[i][:, 0]) - .3 * np.ptp(R[i][:, 1])]
    def attempt(s, how):
        full = np.zeros((size, size), np.uint8) if taken is None else taken.astype(np.uint8).copy(); out = [None] * len(R); order = sorted(range(len(R)), key=sort[how]); start = {}
        for i in order:
            y = R[i] * s; w, h = np.ceil(np.maximum(y.max(0), .2)).astype(int) + 1; m = np.zeros((h, w), np.uint8); draw(y.astype(np.float64), C[i][0].astype(np.int64), m); key = (h // 6, w // 6); by, bx = find(full, m, start.get(key, 0))
            if by < 0: return None
            start[key] = by if h < 24 else 0; big = np.zeros((h + 2 * pad, w + 2 * pad), bool); big[pad:pad + h, pad:pad + w] = m > 0; big = binary_dilation(big, ball); y0, x0 = by - pad, bx - pad; a, b = max(0, -y0), max(0, -x0); H, W = min(size - max(y0, 0), big.shape[0] - a), min(size - max(x0, 0), big.shape[1] - b); full[max(y0, 0):max(y0, 0) + H, max(x0, 0):max(x0, 0) + W] |= big[a:a + H, b:b + W].astype(np.uint8); out[i] = y + [bx, by]
        return out
    got = None; step = .94
    for _ in range(16):
        o = next((o for o in (attempt(s, h) for h in range(len(sort))) if o is not None), None)
        if o is not None:
            got = (s, o)
            if step > .985: break
            s, step = s / step * step ** .25, step ** .25
        else: s *= step
    if got is None: raise ValueError("does not fit")
    return got[0], got[1], area * got[0] ** 2 / size ** 2
