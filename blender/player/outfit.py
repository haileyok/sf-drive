"""Dressed: outfit.py <person> [size] -> the clothes as one light mesh with one pair of pictures.
   WORK/<person>_cloth.npz: v n t uv f kind (which cloth) inside (1 = a turned-in hem or lining) W; WORK/<person>_cloth_{c,n}.png: colour; normal (r g), open to the sky (b).
   Folds come from the finest cloth, seams, thread and wear are drawn in the flat pattern, where a millimetre is a millimetre everywhere.
   The colour's alpha: how much the threads of the woven tile show there (the engine's cloth.wgsl): 1 on cloth, less on stitching, leather and the
   eyelets, none on rubber and metal. SF_OUTFIT=<folder>: the three files go there instead of WORK."""
import sys, os, time
import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree, Delaunay
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
OUT = os.environ.get("SF_OUTFIT") or WORK
from cloth import norm, curve, even, within, cr2
from pose import Rig
import texel as T

DENIM, BLACK, JERSEY, SHOE, METAL = range(5)
smooth = T.smooth


def noise1(s, period, seed): r = np.random.default_rng(seed).normal(0, 1, 4096); x = s / period; i = np.floor(x).astype(int); f = x - i; f = f * f * (3 - 2 * f); return r[i % 4096] * (1 - f) + r[(i + 1) % 4096] * f


class Panel:
    """one flat piece in the atlas: X, Y pattern place of each texel (m), h height (mm), wear 0..1, thread 0..1"""
    def __init__(s, key, uv, scale=1.):
        s.key, s.lo, s.hi, s.scale = key, uv.min(0), uv.max(0), scale; s.pad = .006 / scale

    def size(s): return (s.hi - s.lo + 2 * s.pad) * s.scale

    def place(s, x0, y0, k, S):
        s.k, s.S = k * s.scale, S; s.ox, s.oy = x0, y0; w, h = np.ceil(s.size() * k).astype(int); s.x0, s.y0 = int(np.floor(x0 * k)), int(np.floor(y0 * k)); s.w, s.h_ = w, h; s.off = np.array([s.x0, s.y0]) / s.k - s.lo + s.pad
        a, b = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); s.X, s.Y = (a + s.x0) / s.k - s.off[0], (b + s.y0) / s.k - s.off[1]; z = lambda v=0.: np.full(s.X.shape, v, np.float32); s.h, s.wear, s.thread, s.dirt = z(), z(), z(), z()

    def uv(s, p): return (p + s.off) * s.k / s.S                         # v upwards from the bottom of the picture


def pack(ps, S):
    """rows of pieces, highest first; the largest scale that fits"""
    def rows(k, order, how):
        free = [(0., 0., S / k, S / k)]; at = {}
        for p in order:
            w, h = p.size(); best = None
            for i, (x, y, a, b) in enumerate(free):
                if w <= a and h <= b: c = (min(a - w, b - h), y, x)[how % 3 != 0:] if how < 3 else (y + h, x); best = min(best, (c, i)) if best else (c, i)
            if best is None: return None
            x, y, a, b = free.pop(best[1]); at[id(p)] = (x, y)
            if (a - w) * b > (b - h) * a: free += [(x + w, y, a - w, b), (x, y + h, w, b - h)]
            else: free += [(x + w, y, a - w, h), (x, y + h, a, b - h)]
        return at
    rg = np.random.default_rng(1); lo, at = 400., None
    for n in range(4000):                                        # chance finds a tighter order than any rule
        j = np.exp(rg.normal(0, .25 if n else 0, len(ps))); key = (lambda p, i: p.size()[1]) if n % 2 else (lambda p, i: p.size()[0] * p.size()[1]); order = [ps[i] for i in np.argsort([-key(p, i) * j[i] for i, p in enumerate(ps)])]
        while (q := rows(lo * 1.004, order, n % 4)): lo, at = lo * 1.004, q
    for p in ps: p.place(*at[id(p)], lo, S)
    print("%.3f mm a texel" % (1e3 / lo)); return lo


def near_line(p, line, reach):
    """distance (mm), way along (mm) and side (+ left of the direction) of every texel within reach of a line"""
    line = np.asarray(line, float); L = np.linalg.norm(np.diff(line, axis=0), axis=1).sum(); q = even(line, max(8, int(L / .0004))); t = norm(np.gradient(q, axis=0)); m = p.X.shape
    on = (p.X > q[:, 0].min() - reach) & (p.X < q[:, 0].max() + reach) & (p.Y > q[:, 1].min() - reach) & (p.Y < q[:, 1].max() + reach); P = np.stack([p.X[on], p.Y[on]], 1); d, i = cKDTree(q).query(P, distance_upper_bound=reach, workers=24); ok = np.isfinite(d); i = np.where(ok, i, 0); D = np.full(m, 1e3, np.float32); A = np.zeros(m, np.float32); Z = np.zeros(m, np.float32)
    D[on] = np.where(ok, d * 1e3, 1e3); A[on] = i * L / (len(q) - 1) * 1e3; e = P - q[i]; Z[on] = np.sign(t[i, 0] * e[:, 1] - t[i, 1] * e[:, 0]); return D, A, Z


def stitch(p, D, A, at, seed, long=3.1, gap=.75, thick=.42, high=.34, draw=.30):
    """a row of thread `at` mm from the line: lies on the cloth, pulls it down beside itself"""
    ph = A / (long + gap); f = (ph - np.floor(ph)) * (long + gap) - long / 2; e = np.maximum(np.abs(f) - long / 2 + thick, 0); d = np.sqrt((D - at) ** 2 + e * e); m = np.clip((thick + .25 - d) / .5, 0, 1); p.thread = np.maximum(p.thread, m); g = np.exp(-((D - at) / 1.5) ** 2); p.h += -draw * g * (1 + .3 * noise1(A, 7, seed)) + high * np.sqrt(np.clip(1 - (d / (thick + .2)) ** 2, 0, 1)); return m


def seam(p, line, side, rows=(1.6, 7.6), width=9., high=.9, seed=1, wear=.5, rope=.5, edge=False):
    """a felled seam: the cloth lies double `width` mm to one side of the line (0 = both), sewn with `rows` of thread. It dries in small waves, and their tops lose colour."""
    D, A, Z = near_line(p, line, (width + 9) * 1e-3); on = (D < 900) & ((Z * side >= 0) if side else True); S_ = np.where(on, D, 1e3)
    wv = noise1(A + D * .7, 8.5, seed) * .55 + noise1(A - D * .4, 4.6, seed + 1) * .3; body = smooth(width + .9, width - .5, S_) * (1 if edge else smooth(-.1, 1.0, S_)); p.h += high * body * (1 + rope * wv); 
    for k, r in enumerate(rows):
        if r is not None: stitch(p, np.where(on, D, 1e3), A, r, seed + 10 + k)
    k = body * (.35 + .65 * np.clip(.5 + wv, 0, 1.2)) + .8 * np.exp(-((S_ - width) / 1.1) ** 2) * np.clip(.6 + wv, 0, 1.4); other = np.exp(-(np.where(on, 1e3, D) / 3.5) ** 2) * (D < 900) * .45 * np.clip(.4 + wv, 0, 1); p.wear += wear * (k + other); p.h -= .5 * np.exp(-(D / .6) ** 2) * (0 if edge else 1)


class Skin:
    """who holds a corner: from the nearest points of the body"""
    def __init__(s, name):
        s.rig = Rig(name); B = np.load(f"{WORK}/body.npz"); s.v = B["v1"].astype(float); s.W = s.rig.W; s.n = s.rig.names; g = lambda pre: s.W[:, [i for i, k in enumerate(s.n) if k.startswith(pre)]].sum(1); s.arm = {k: g(("uarm", "farm", "utw", "ftw")) * (s.v[:, 0] * a > 0) for k, a in (("L", 1), ("R", -1))}; s.hand = g(("hand", "thumb", "index", "middle", "ring", "pinky")); s.leg = g(("thigh", "shin")); s.foot = g(("foot", "toe"))

    def get(s, x, pick, k=8, reach=.012):
        t = cKDTree(s.v[pick]); d, i = t.query(x, k, workers=24); w = np.exp(-((d - d[:, :1]) / reach) ** 2) + 1e-9; w /= w.sum(1)[:, None]; return (s.W[pick][i] * w[..., None]).sum(1)


def smooth_w(W, f, one, n, it, keep=None):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = one[e]; A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); d = np.asarray(A.sum(1)).ravel(); A = sp.diags(1 / np.maximum(d, 1)) @ A; W = W[one]; k = np.bincount(one, minlength=n)
    for _ in range(it): W = np.where((d > 0)[:, None], .4 * W + .6 * (A @ W), W)
    return W[one] / np.maximum(W[one].sum(1), 1e-9)[:, None]


def corner_normals(x, f, one, pan, uvflip=None):
    """smooth across seams, unless the two sides look away from each other (a collar turned over)"""
    n = np.zeros_like(x); c = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], c)
    m = norm(n); s = np.zeros_like(x); np.add.at(s, one, n); s = norm(s)[one]; o = np.argsort(one, kind="stable")
    # the first piece of each welded corner decides which way is out
    ref = m[one]; g = np.where(((m * ref).sum(1) < 0)[:, None], -n, n); s = np.zeros_like(x); np.add.at(s, one, g); s = norm(s)[one]; return norm(np.where(((s * m).sum(1) < 0)[:, None], -s, s))


def tangents(x, n, uv, f):
    e1, e2 = x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]; a, b = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]; r = cr2(a, b); r = np.where(np.abs(r) < 1e-14, 1e-14, r); t = (e1 * b[:, 1:] - e2 * a[:, 1:]) / r[:, None]; o = np.zeros_like(x); w = np.abs(cr2(a, b))[:, None]
    for k in range(3): np.add.at(o, f[:, k], t * w)
    o -= n * (o * n).sum(1, keepdims=True); return norm(o)


class Out:
    def __init__(s): s.a = {k: [] for k in ("v", "n", "t", "uv", "kind", "inside", "W", "f", "part")}; s.at = 0
    def add(s, v, n, t, uv, kind, inside, W, f, part):
        m = len(v); b = lambda q: np.broadcast_to(np.asarray(q, float), (m,)); used = np.unique(f); mp = np.full(m, -1); mp[used] = np.arange(len(used)); [s.a[k].append(np.asarray(q)[used]) for k, q in (("v", v), ("n", n), ("t", t), ("uv", uv), ("kind", b(kind)), ("inside", b(inside)), ("W", W), ("part", b(part)))]; s.a["f"].append(mp[f] + s.at); s.at += len(used)
    def done(s): return {k: np.concatenate(q) for k, q in s.a.items()}


def lookup(uv, f, x, n, W, q):
    """pattern places q -> place, normal and weights on the hung cloth"""
    c = uv[f].mean(1); t = cKDTree(c); _, ii = t.query(q, 12); best = np.full(len(q), -9.); o = np.zeros((len(q), 3)); m = np.zeros((len(q), 3)); w = np.zeros((len(q), W.shape[1]))
    for k in range(12):
        a, b, d = (uv[f[ii[:, k], j]] for j in range(3)); D_ = cr2(b - a, d - a); w1 = cr2(q - a, d - a) / D_; w2 = cr2(b - a, q - a) / D_; w0 = 1 - w1 - w2; low = np.minimum(np.minimum(w0, w1), w2); u = low > best + 1e-9; best[u] = low[u]; B_ = np.stack([w0, w1, w2], 1).clip(0, 1); B_ /= B_.sum(1)[:, None]
        for A_, src in ((o, x), (m, n), (w, W)): A_[u] = np.einsum("nk,nkj->nj", B_, src[f[ii[:, k]]])[u]
    return o, norm(m), w


def patch(poly, h):
    """a small flat piece: corners, triangles, how far from the edge"""
    P = np.asarray(poly, float); ring = np.vstack([even(np.vstack([P[i], P[(i + 1) % len(P)]]), max(1, int(round(np.linalg.norm(P[(i + 1) % len(P)] - P[i]) / h))))[:-1] for i in range(len(P))]); lo, hi = P.min(0), P.max(0); X, Y = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h)); q = np.stack([X.ravel(), Y.ravel()], 1); dense = np.vstack([np.linspace(ring[i], ring[(i + 1) % len(ring)], 6)[:-1] for i in range(len(ring))]); q = q[within(ring, q)]
    if len(q): q = q[cKDTree(dense).query(q)[0] > h * .5]
    p = np.vstack([ring, q]); t = Delaunay(p + np.random.default_rng(1).normal(0, 1e-7, p.shape)).simplices; t = t[within(ring, p[t].mean(1))]; c = cr2(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); t[c < 0] = t[c < 0][:, ::-1]; return p, t, len(ring)


def main(name, S):
    from outfit_paint import draw, colour, shoe_paint, shoe_uv, BUTTONS          # it draws with the tools above
    t0 = time.time(); G = {k: [dict(np.load(f"{WORK}/{name}_{k}_{l}.npz")) for l in (0, 1, 2)] for k in ("jeans", "tee", "jacket")}; sk = Skin(name); panels, ps = {}, []
    size = dict(jeans=1., jacket=1.08, tee=.55)
    for g, L in G.items():
        for i, k in enumerate(L[2]["names"]): u = L[2]["uv"][L[2]["pan"] == i]; p = Panel((g, str(k)), u, size[g]); panels[g, str(k)] = p; ps.append(p)
    J = lambda a, b=None: panels["jacket", a]; Q = lambda a: panels["jeans", a]
    # pieces sewn on: pattern polygon on a panel, what is under them, how far they stand off
    flap = lambda s: [(s * .078, 1.262), (s * .182, 1.262), (s * .182, 1.222), (s * .130, 1.206), (s * .078, 1.222)]
    pock = lambda s: [(s * .078, .898), (s * .206, .884), (s * .200, .775), (s * .1405, .748), (s * .080, .772)]
    tab = lambda s: [(s * .165, -.010), (s * .228, -.010), (s * .236, -.021), (s * .228, -.032), (s * .165, -.032)]
    P_ = {("jacket", "flapL"): ("FL", flap(1), 1.7), ("jacket", "flapR"): ("FR", flap(-1), 1.7), ("jeans", "pockL"): ("BL", pock(1), 1.1), ("jeans", "pockR"): ("BR", pock(-1), 1.1)}
    for k, (under, poly, off) in P_.items(): p = Panel(k, np.array(poly), size[k[0]]); panels[k] = p; ps.append(p)
    shoe = np.load(f"{WORK}/{name}_shoe.npz"); su = shoe["uv"]; sp_ = Panel(("shoe", "s"), np.array([[0, 0], [.64, .33]]), 1.); ps.append(sp_); panels["shoe", "s"] = sp_
    metal = Panel(("metal", "m"), np.array([[0, 0], [.02, .02]])); ps.append(metal); sock = Panel(("sock", "s"), np.array([[0, 0], [.24, .11]])); ps.append(sock); band = Panel(("tie", "t"), np.array([[0, 0], [.07, .015]])); ps.append(band); k = pack(ps, S)
    # ---- what the finest cloth says, texel by texel
    out = Out(); C, N, AO = np.zeros((S, S, 3), np.float32), np.zeros((S, S, 3), np.float32), np.ones((S, S), np.float32); M = np.zeros((S, S), bool); scene = []; WV = np.ones((S, S), np.float32)
    for g, L in G.items():
        D = L[2]; D["nn"] = corner_normals(D["x"], D["f"], D["one"], D["pan"]); n = len(D["x"]); one = D["one"]; e = one[np.vstack([D["f"][:, [0, 1]], D["f"][:, [1, 2]], D["f"][:, [2, 0]]])]; A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        x = D["x"].copy()
        for _ in range(3): x = .5 * x + .5 * (A @ x)
        cv = ((x - A @ x) * D["nn"]).sum(1) / (D["h"] ** 2) ; c1 = cv.copy()
        for _ in range(6): c1 = .5 * c1 + .5 * (A @ c1)
        c2 = c1.copy()
        for _ in range(40): c2 = .5 * c2 + .5 * (A @ c2)
        D["cv"] = np.stack([c1[one], c2[one]], 1); scene.append((D["x"], D["f"]))
    scene.append((shoe["x"], shoe["f"])); scene.append((shoe["x"] * [-1, 1, 1], shoe["f"])); B = np.load(f"{WORK}/body.npz"); Hd = np.load(f"{WORK}/{name}_head.npz"); q = T.tri(B["f1"])[0]; q = q[B["v1"][q].mean(1)[:, 2] < 1.36]; scene.append((B["v1"], q)); scene.append((Hd["v"], T.tri(Hd["f"][:11144])[0]))
    from embreex import rtcore_scene; from embreex.mesh_construction import TriangleMesh
    es = rtcore_scene.EmbreeScene(); [TriangleMesh(es, a[b].astype(np.float32)) for a, b in scene]; rg = np.random.default_rng(2)
    es.run(np.zeros((1, 3), np.float32), np.array([[0, 0, 1.]], np.float32), query="OCCLUDED")

    def sky(p, n, rays, reach=.6, off=.0012, up=.35):
        """share of the hemisphere that is free, a little more from above"""
        a = np.zeros(len(p)); wt = np.zeros(len(p)); h = np.where(np.abs(n[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); t = norm(np.cross(n, h)); b = np.cross(n, t); o = (p + n * off).astype(np.float32)
        for r in range(rays): u1, u2 = (r + rg.random(len(p))) / rays, rg.random(len(p)); s = np.sqrt(u1); d = t * (np.cos(6.2832 * u2) * s)[:, None] + b * (np.sin(6.2832 * u2) * s)[:, None] + n * np.sqrt(1 - u1)[:, None]; w = 1 + up * d[:, 2]; hit = es.run(o, d.astype(np.float32), dists=np.full(len(p), reach, np.float32), query="OCCLUDED"); a += w * (hit < 0); wt += w
        return a / wt
    for g, L in G.items(): D = L[2]; a = sky(D["x"], D["nn"], 96); one = D["one"]; D["ao"] = a
    print("read %.0f s" % (time.time() - t0), flush=True)
    kind = dict(jeans=BLACK, jacket=DENIM, tee=JERSEY); low = {}
    for g, L in G.items():
        D, D0, D1 = L[2], L[0], L[1]; n0 = len(D0["x"]); x0, f0, uv0, one0, pan0 = D["x"][:n0], D0["f"], D0["uv"], D0["one"], D0["pan"]; nl = corner_normals(x0, f0, one0, pan0); tl = tangents(x0, nl, uv0, f0); W = np.zeros((n0, len(sk.n)))
        for i, pn in enumerate(D0["names"]):
            on = pan0 == i; pn = str(pn)
            if g == "jeans": sd = pn[1] if pn != "band" else None; pick = (sk.arm["L"] + sk.arm["R"] + sk.hand < .2) & (sk.v[:, 2] < 1.12) & ((sk.v[:, 0] * (1 if sd == "L" else -1) > -.004) if sd else True) & (sk.foot < .5)
            elif pn[0] in "SC": pick = (sk.arm[pn[1]] > .25) & (sk.hand < .6) if pn[0] == "S" else (sk.arm[pn[1]] > .25) & (sk.hand < .85)
            else: pick = (sk.arm["L"] + sk.arm["R"] < .55) & (sk.hand < .1) & (sk.v[:, 2] > .78) & (sk.v[:, 2] < 1.45) & (np.abs(sk.v[:, 0]) < .24)
            W[on] = sk.get(x0[on], pick)
        W = smooth_w(W, f0, one0, n0, dict(jeans=14, jacket=16, tee=16)[g]); low[g] = (uv0, f0, x0, nl, W, pan0, D0, tl)
        for i, pn in enumerate(D["names"]):
            p = panels[g, str(pn)]; on2, on0 = (D["pan"][D["f"][:, 0]] == i), (pan0[f0[:, 0]] == i); A = np.zeros((S, S, 9), np.float32) if False else None
            sub = lambda f, uv, val: (lambda o, m: (T.raster(((uv[f] + p.off) * p.k - [p.x0, p.y0]) / [p.w, p.h_], val[f].astype(np.float32), p.h_, p.w, o, m), (o[::-1], m[::-1]))[1])(np.zeros((p.h_, p.w, val.shape[1]), np.float32), np.zeros((p.h_, p.w), bool))
            hi, m = sub(D["f"][on2], D["uv"], np.c_[D["nn"], D["cv"], D["ao"], D["x"] * 1e3]); lo, _ = sub(f0[on0], uv0, np.c_[nl, tl]); T.grow(hi, m.copy(), 16); m2 = m.copy(); T.grow(lo, m2, 16); m2 = m.copy(); T.grow(np.zeros((p.h_, p.w, 1), np.float32), m2, 14)
            nl_, tn = norm(lo[..., :3]), lo[..., 3:]; tn = norm(tn - nl_ * (tn * nl_).sum(-1, keepdims=True)); bn = np.cross(nl_, tn); h = hi[..., :3]; h = np.stack([gaussian_filter(h[..., j], 1.6 * p.k / 2200) for j in range(3)], -1); p.nx, p.ny = (h * tn).sum(-1), (h * bn).sum(-1); z = np.maximum((h * nl_).sum(-1), .25); p.nx /= z; p.ny /= z; p.cv, p.ao, p.P, p.m, p.m2 = hi[..., 3:5], gaussian_filter(hi[..., 5], 1.2), hi[..., 6:9], m, m2
    print("folds %.0f s" % (time.time() - t0), flush=True)
    for (g, pn), (under, poly, off) in P_.items(): p = panels[g, pn]; p.nx = p.ny = np.zeros(p.X.shape, np.float32); p.cv = np.zeros(p.X.shape + (2,), np.float32); p.ao = np.full(p.X.shape, .82, np.float32); p.m = within(np.array(poly), np.stack([p.X.ravel(), p.Y.ravel()], 1)).reshape(p.X.shape); p.m2 = np.ones_like(p.m); p.P = np.stack([p.X * 1e3, p.Y * 0, p.Y * 1e3], -1).astype(np.float32)
    E = lambda g, pn, ed: G[g][2]["uv"][G[g][2]["e_%s_%s" % (pn, ed)]]
    draw(panels, E, P_, G)
    import folds; folds.add(panels, dict(zip(sk.rig.names, sk.rig.joint)), G)
    girl = PEOPLE[name]["clothes"]
    for (g, pn), p in panels.items():
        if g in ("shoe", "metal"): continue
        cl, tn, bn = colour(p, g, girl[g]), None, None; k = p.k / 1e3; hx, hy = np.gradient(p.h, axis=1) * k, np.gradient(p.h, axis=0) * k; nx, ny = p.nx - np.clip(hx, -1.2, 1.2), p.ny - np.clip(hy, -1.2, 1.2); l = np.sqrt(nx * nx + ny * ny + 1); a, b = slice(p.y0, p.y0 + p.h_), slice(p.x0, p.x0 + p.w); fd = getattr(p, 'fold', None); cav = np.clip(1 + (p.h - gaussian_filter(p.h, 3 * k)) * .35, .45, 1.1) * (1 if fd is None else np.clip(1 + (fd - gaussian_filter(fd, 9 * k)) * .16, .62, 1.))
        w = p.m2; C[a, b][w] = cl[w]; N[a, b][w] = np.stack([nx / l, ny / l, np.zeros_like(nx)], -1)[w]; AO[a, b][w] = (np.clip(p.ao, .62 if (g, pn[0]) == ('jacket', 'C') else .20, 1) * np.minimum(cav, 1))[w]; M[a, b] |= w
        WV[a, b][w] = (1 - .85 * np.clip(p.thread, 0, 1))[w]                     # the stitching's thread is not the cloth's weave
    p = sp_; cl, nx, ny, ao, wv = shoe_paint(p, shoe, su, sky); a, b = slice(p.y0, p.y0 + p.h_), slice(p.x0, p.x0 + p.w); C[a, b], N[a, b, 0], N[a, b, 1], AO[a, b], M[a, b], WV[a, b] = cl, nx, ny, ao, True, wv
    p = metal; a, b = slice(p.y0, p.y0 + p.h_), slice(p.x0, p.x0 + p.w); r = np.hypot(p.X - .01, p.Y - .01) * 1e3; C[a, b] = (np.array([.42, .25, .13]) * (.65 + .35 * smooth(9, 5, r) + .25 * (np.abs(r - 6.2) < .5))[..., None]); M[a, b] = True; WV[a, b] = 0
    for p, cl, per in ((sock, (.50, .48, .43), 3.0), (band, (.012, .012, .014), 1.1)): a, b = slice(p.y0, p.y0 + p.h_), slice(p.x0, p.x0 + p.w); r = np.sin(p.X * 1e3 * 2 * np.pi / per); C[a, b] = np.array(cl, np.float32) * (1 + .12 * r)[..., None]; N[a, b, 0] = -.35 * np.cos(p.X * 1e3 * 2 * np.pi / per); AO[a, b] = .8; M[a, b] = True
    T.grow(C, M.copy(), 6); T.grow(N, M.copy(), 6); WV = WV[..., None].copy(); T.grow(WV, M.copy(), 6); C = np.clip(C, 0, 1); C = np.where(C < .0031308, C * 12.92, 1.055 * np.maximum(C, 1e-9) ** (1 / 2.4) - .055)
    to = lambda a: np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)[::-1]; os.makedirs(OUT, exist_ok=True); Image.fromarray(to(np.concatenate([C, WV], -1)), "RGBA").save(f"{OUT}/{name}_cloth_c.png", compress_level=1); Image.fromarray(to(np.stack([N[..., 0] * .5 + .5, N[..., 1] * .5 + .5, AO], -1))).save(f"{OUT}/{name}_cloth_n.png", compress_level=1); print("painted %.0f s" % (time.time() - t0), flush=True)
    # ---- the light mesh
    for gi, (g, (uv, f, x, n, W, pan, D0, t)) in enumerate(low.items()):
        au = np.zeros_like(uv)
        for i, pn in enumerate(D0["names"]): on = pan == i; au[on] = panels[g, str(pn)].uv(uv[on])
        keep = np.ones(len(f), bool)
        if g == "tee": s = sky(x, n, 64, reach=.10, off=.003, up=0) > .10; seen = np.zeros(len(x), bool); seen[D0["one"][s]] = True; seen = seen[D0["one"]]; keep = seen[f].any(1); near = np.zeros(len(x), bool); near[f[keep].ravel()] = True; near[D0["one"][near]] = True; near = near[D0["one"]]; keep = near[f].any(1) | (x[f].mean(1)[:, 2] < 1.02)          # the jacket lifts when she walks: below it the shirt is whole
        if g == "jeans": keep = x[f].mean(1)[:, 2] < .945
        out.add(x, n, t, au, kind[g], 0, W, f[keep], gi)
        th, turn = dict(jeans=(.0020, .018), jacket=(.0021, .020), tee=(.0011, .014))[g]
        free = dict(jeans=[(p_, "hem") for p_ in ("FL", "FR", "BL", "BR")], jacket=[("FL", "front"), ("FR", "front"), ("W", "e0"), ("W", "low"), ("W", "e1"), ("CL", "end"), ("CR", "end"), ("K", "p0"), ("K", "p1"), ("K", "out")], tee=[("F", "hemR"), ("F", "hemL"), ("B", "hemR"), ("B", "hemL"), ("F", "neckR"), ("F", "neckL"), ("B", "neckR"), ("B", "neckL")])[g]
        for pn, ed in free:                                    # the edge turns in: cloth has a thickness
            i = D0["e_%s_%s" % (pn, ed)]; q = uv[i]; tg = norm(np.gradient(q, axis=0)); pid = list(D0["names"]).index(pn); c = uv[pan == pid].mean(0); inw = np.stack([-tg[:, 1], tg[:, 0]], 1); inw *= np.sign(((c - q) * inw).sum(1).mean()); p = panels[g, pn]; rows, us, ns, ins = [], [], [], []; un, uf = uv, f[pan[f[:, 0]] == pid]
            inw3 = lambda d: lookup(un, uf, x, n, W, q + inw * d); a0 = (x[i], n[i], W[i]); a1 = inw3(.0008); a2 = inw3(turn); sid = 1.; edge_n = norm(x[i] - inw3(.006)[0])
            if g == "jacket" and pn == "K": pass
            v = np.vstack([x[i], x[i] - n[i] * th * .45 + edge_n * th * .28, x[i] - n[i] * th - edge_n * th * .1, a2[0] - a2[1] * th]); nn = np.vstack([norm(n[i] * .5 + edge_n), edge_n, norm(edge_n * .3 - n[i]), -a2[1]]); m = len(i); uu = np.vstack([p.uv(q), p.uv(q + inw * .0012), p.uv(q + inw * .0030), p.uv(q + inw * turn)]); WW = np.vstack([W[i], W[i], W[i], a2[2]]); r = (np.arange(3)[:, None] * m + np.arange(m - 1)[None]).ravel(); ff = np.concatenate([np.stack([r, r + 1, r + m], 1), np.stack([r + 1, r + m + 1, r + m], 1)]); gn = np.cross(v[ff[:, 1]] - v[ff[:, 0]], v[ff[:, 2]] - v[ff[:, 0]]); fl = (gn * nn[ff].sum(1)).sum(1) < 0; ff[fl] = ff[fl][:, ::-1]; tt = norm(np.gradient(v, axis=0)); tt -= nn * (tt * nn).sum(1, keepdims=True); out.add(v, nn, norm(tt), uu, kind[g], np.repeat([0, .25, 1, 1], m), WW, ff, 10 + gi)
    for (g, pn), (under, poly, off) in P_.items():
        uv, f, x, n, W, pan, D0, t = low[g]; pid = list(D0["names"]).index(under); uf = f[pan[f[:, 0]] == pid]; q, tr, m = patch(poly, .011); o, nn, ww = lookup(uv, uf, x, n, W, q); th = off * 1e-3; loose = np.clip((np.array(poly)[:, 1].max() - q[:, 1]) / .04, 0, 1) if "flap" in pn else 0; v = o + nn * (th + .0012 * loose)[:, None] if "flap" in pn else o + nn * th; tt = lookup(uv, uf, x, t, W, q)[1]; p = panels[g, pn]; out.add(v, nn, tt, p.uv(q), kind[g], 0, ww, tr, 20)
        r = np.arange(m); ring = np.r_[r, 0]; e = norm(np.gradient(v[ring], axis=0)); en = np.cross(e, nn[ring]); en *= np.sign((en * (v[ring] - v[:m].mean(0))).sum(1).mean()); vv = np.vstack([v[ring], v[ring] - nn[ring] * (th + .0016) - en * .0004]); ff = np.concatenate([np.stack([np.arange(m), np.arange(m) + 1, np.arange(m) + m + 1], 1), np.stack([np.arange(m) + 1, np.arange(m) + m + 2, np.arange(m) + m + 1], 1)]); nn2 = np.vstack([norm(en + nn[ring]), en]); gn = np.cross(vv[ff[:, 1]] - vv[ff[:, 0]], vv[ff[:, 2]] - vv[ff[:, 0]]); fl = (gn * nn2[ff].sum(1)).sum(1) < 0; ff[fl] = ff[fl][:, ::-1]; out.add(vv, nn2, np.vstack([e, e]), np.vstack([p.uv(q[ring])] * 2), kind[g], 0, np.vstack([ww[ring]] * 2), ff, 20)
    # buttons
    a = np.linspace(0, 2 * np.pi, 13)[:-1]; prof = [(0, 1.9), (3.2, 2.1), (6.0, 2.3), (7.6, 1.5), (7.9, .2)]; ring = [np.c_[np.cos(a) * r, np.sin(a) * r, np.full(12, z)] for r, z in prof[1:]]; bv = np.vstack([[[0, 0, 1.9]]] + ring) * 1e-3; bf = [[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)]
    for r in range(3): bf += [t for i in range(12) for t in ([1 + r * 12 + i, 13 + r * 12 + i, 13 + r * 12 + (i + 1) % 12], [1 + r * 12 + i, 13 + r * 12 + (i + 1) % 12, 1 + r * 12 + (i + 1) % 12])]
    bf = np.array(bf); bn = norm(np.vstack([[[0, 0, 1]]] + [np.c_[np.cos(a) * k, np.sin(a) * k, np.full(12, z)] for k, z in ((-.05, 1), (.25, 1), (.9, .5), (1, .1))]))
    for g, pn, u, v_, s in BUTTONS:
        uv, f, x, n, W, pan, D0, t = low[g]
        if (g, pn) in P_: under, poly, off = P_[g, pn]; lift = off * 1e-3 + .0011
        else: under, lift = pn, .0004
        uf = f[pan[f[:, 0]] == list(D0["names"]).index(under)]; o, nn, ww = lookup(uv, uf, x, n, W, np.array([[u, v_]])); tt = lookup(uv, uf, x, t, W, np.array([[u, v_]]))[1]; bb = np.cross(nn, tt); R = np.vstack([tt, bb, nn]); v = o + (bv * s) @ R + nn * lift; m = len(v); out.add(v, bn @ R, np.repeat(tt, m, 0), metal.uv(bv[:, :2] * s + .01), METAL, 0, np.repeat(ww, m, 0), bf, 30)
    # shoes, left and right; the foot bends at the ball
    ib = {k: sk.n.index(k) for k in ("footL", "toeL", "footR", "toeR")}
    for sd, k in (("L", 1), ("R", -1)):
        v = shoe["x"] * [k, 1, 1]; n = shoe["n"] * [k, 1, 1]; f = shoe["f"] if k > 0 else shoe["f"][:, ::-1]; y = shoe["s"][:, 1] / shoe["len"]; b = smooth(.62, .76, y); W = np.zeros((len(v), len(sk.n))); W[:, ib["foot" + sd]] = 1 - b; W[:, ib["toe" + sd]] = b; u = np.c_[np.where(su[:, 1] >= 1.0, su[:, 0], su[:, 0] * 1.0), su[:, 1]]; uu = sp_.uv(shoe_uv(su)); t = tangents(v, n, uu, f); out.add(v, n, t, uu, SHOE, 0, W, f, 40 + (k < 0))
    # socks: what shows between shoe and trousers when a leg is lifted
    bv, bf = B["v0"].astype(float), T.tri(B["f0"])[0]; c = bv[bf].mean(1); bn = T.normals(bv, B["f0"]); sw = sk.W[cKDTree(sk.v).query(bv)[1]].astype(float); lg = bf[(c[:, 2] < .165) & (c[:, 2] > .045)]
    for k in (1, -1):
        f = lg[bv[lg].mean(1)[:, 0] * k > 0]; v = bv + bn * .0022; cx = v[np.unique(f)].mean(0); an = np.arctan2(v[:, 0] - cx[0], -(v[:, 1] - cx[1])); u = np.stack([(an / (2 * np.pi) + .5) * .23, np.clip(v[:, 2] - .05, 0, .108)], 1); f = f[np.ptp(an[f], axis=1) < 3]; out.add(v, bn, tangents(v, bn, u, f), sock.uv(u), JERSEY, 0, sw, f, 50)
    # elastic round the tail of hair
    Hh = np.load(f"{WORK}/{name}_hair.npz"); mid = Hh["mid"]; at = mid[0] * .80 + mid[1] * .20; ax = norm(mid[1] - mid[0]); e1 = norm(np.cross(ax, [1., 0, 0])); e2 = np.cross(ax, e1); a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 21), np.linspace(0, 2 * np.pi, 9)); rr, tb = .0116, .0032; ra = np.cos(a)[..., None] * e1 + np.sin(a)[..., None] * e2; n = ra * np.cos(b)[..., None] + ax * np.sin(b)[..., None]; v = at + ra * rr + n * tb * [1, 1, 1]; W = np.zeros((v.size // 3, len(sk.n))); W[:, sk.n.index("head")] = 1; i = (np.arange(8)[:, None] * 21 + np.arange(20)[None]).ravel(); f = np.concatenate([np.stack([i, i + 1, i + 22], 1), np.stack([i, i + 22, i + 21], 1)]); v, n = v.reshape(-1, 3), n.reshape(-1, 3); g_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); fl = (g_ * n[f].sum(1)).sum(1) < 0; f[fl] = f[fl][:, ::-1]; out.add(v, n, norm(np.cross(np.repeat(ax[None], len(v), 0), n)), band.uv(np.stack([a.ravel() / 6.2832 * .069, b.ravel() / 6.2832 * .014], 1)), JERSEY, 0, W, f, 60)
    o = out.done(); np.savez(f"{OUT}/{name}_cloth.npz", **{k: (a.astype(np.float32) if k != "f" else a.astype(np.int32)) for k, a in o.items()}, bones=sk.n); pt = o["part"][o["f"][:, 0]]; print("cloth", len(o["v"]), "corners", len(o["f"]), "triangles", {int(k): int((pt == k).sum()) for k in np.unique(pt)}, "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4096)
