"""What finishes a garment: edges with thickness, bands, collars and lapels, buttons; and the body itself as pieces. Everything hangs on the rims of a mesh."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from forms import loops, smooth
from mh import BI, base, norm, normals


def around(q, r, s=3., closed=True):
    """for a rim: (places, way into the cloth along its surface, normal, metres along)"""
    x, f, n = q["x"], q["f"], q["n"]; pos = np.full(len(x), -1); pos[r] = np.arange(len(r)); e = np.vstack([np.c_[f[:, [0, 1]], f[:, 2]], np.c_[f[:, [1, 2]], f[:, 0]], np.c_[f[:, [2, 0]], f[:, 1]]]); a, b = pos[e[:, 0]], pos[e[:, 1]]; k = (a >= 0) & (b >= 0) & ((b - a) % len(r) == 1); i = np.zeros((len(r), 3)); v = x[e[k, 2]] - (x[e[k, 0]] + x[e[k, 1]]) / 2; np.add.at(i, a[k], v); np.add.at(i, b[k], v); md = "wrap" if closed else "nearest"; p = x[r]; t = norm(np.roll(p, -1, 0) - np.roll(p, 1, 0)); i = norm(i); i = i - t * (i * t).sum(1)[:, None]; i = norm(gaussian_filter1d(norm(i), s, axis=0, mode=md)); m = norm(gaussian_filter1d(n[r], s, axis=0, mode=md)); return p, i, m, np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def add(q, x, f, A, W):
    """more corners and triangles for a piece"""
    k = len(q["x"]); q["x"] = np.vstack([q["x"], x]); q["f"] = np.vstack([q["f"], f]); q["A"] = np.vstack([q["A"], A]); q["W"] = np.vstack([q["W"], W]); q["n"] = normals(q["x"], q["f"]); return np.arange(k, k + len(x))


def rows(q, r, places, A, W=None, closed=True, back=False):
    """rings of corners grown one after the other from the rim r; places: list of (m, 3), A: list of (m, 7). Gives back the last ring"""
    m = len(r); ring = np.asarray(r); W = q["W"][r] if W is None else W; k = len(q["x"]); X, F, B = [], [], []; prev = ring
    for x, a in zip(places, A):
        new = np.arange(k, k + m); k += m; X.append(x); B.append(a); i = np.arange(m if closed else m - 1); j = (i + 1) % m; F += [np.stack([prev[j], prev[i], new[i]], 1), np.stack([prev[j], new[i], new[j]], 1)]; prev = new
    F = [f[:, ::-1] for f in F] if back else F
    add(q, np.vstack(X), np.vstack(F), np.vstack(B), np.vstack([W] * len(places))); return prev


def note(q):
    """remembers where the rims are (in the form), for hems and stitching"""
    q["rims"] = [r for r in loops(q["f"])]; q["rimpts"] = np.vstack([dense(q["A"][r, 4:7]) for r in q["rims"]]); q["top"], q["low"] = q["A"][:, 5].max(), q["A"][:, 5].min(); return q


def dense(p, step=.002):
    p = np.vstack([p, p[:1]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; s = np.arange(0, d[-1], step); return np.stack([np.interp(s, d, p[:, k]) for k in range(3)], 1)


def which(q, r, w):
    """neck, hem, cuffL, cuffR, waist, legL, legR or front (an open front, its hem and neck in one)"""
    a = q["A"][r]; wh = np.median(a[:, 2]); y = a[:, 5]
    if wh in (1, 2): return "cuff" + "?LR"[int(wh)]
    if wh in (3, 4) and y.max() < w.crotch - .05: return "leg" + "LR"[int(wh) - 3]
    if np.ptp(y) > .25: return "front"
    return "neck" if y.mean() > w.J["chest"][1] + .08 else ("waist" if q["part"] == 4 else "hem")


def under(q, p, deep):
    """moves places below the cloth of the piece, deep metres under its outer face"""
    out = np.unique(q["f"][(q["A"][q["f"], 2] != 8).all(1)]); x, n = q["x"][out], q["n"][out]; t = cKDTree(x)
    for _ in range(3): d, i = t.query(p, 4, workers=8); g = ((p[:, None] - x[i]) * n[i]).sum(-1).max(1) + deep; p = p - norm(n[i].sum(1)) * np.maximum(g, 0)[:, None]
    return p


def lip(q, r, thick=.004, deep=.022):
    """the edge turned over: thickness, and a strip of the inside"""
    p, i, n, s = around(q, r); a = q["A"][r].copy(); a[:, 2] = 8; rows(q, r, [p - n * thick * .5 - i * thick * .30, p - n * thick, under(q, p - n * thick * 1.1 + i * deep * .45, thick * 1.1), under(q, p - n * thick * 1.25 + i * deep, thick * 1.25)], [a] * 4)


def lining(q, thick):
    """the inside of an open or wide piece, as a piece of its own that looks at the body: the game draws one side of a triangle only"""
    f = q["f"][(q["A"][q["f"], 2] < 5).all(1)]; u, i = np.unique(f, return_inverse=True); f = i.reshape(-1, 3)[:, ::-1]; x = under(q, q["x"][u] - q["n"][u] * (thick * 1.25 + .0012), thick * 1.25 + .0012); A = q["A"][u].copy(); A[:, 2] = 9
    return dict(x=x, n=normals(x, f), f=f, A=A, W=q["W"][u].copy(), kind="lining", part=q["part"], rims=[], rimpts=q["rimpts"], top=q["top"], low=q["low"])


def sill(q, w, k=26):
    """a dark ledge between a neck opening and the neck, a little below the edge: nobody looks down through the clothes. From the rims as they were cut (before collar and bands)"""
    T = w.J["neck"][1]; rs = [r for r, nm in zip(q["rims"], q["rimnames"]) if nm in ("neck", "front")]
    if not rs: return None
    r = rs[0]; a = q["A"][r]; on = (a[:, 5] > T - .085) & (np.hypot(a[:, 4], a[:, 6] - w.J["neck"][2]) < .17); r = r[on]
    if len(r) < 8: return None
    p = q["x"][r]; c = w.P.J["neck"]; ang = np.arctan2(p[:, 0] - c[0], -(p[:, 2] - c[2])); o = np.argsort(ang); r, p, ang = r[o], p[o], ang[o]; s = np.linspace(ang[0], ang[-1], k); P = np.stack([np.interp(s, ang, p[:, i]) for i in range(3)], 1); W = np.stack([np.interp(s, ang, q["W"][r, i]) for i in range(24)], 1); d = norm((c - P) * [1, 0, 1]); n = q["n"][r]; R = np.linalg.norm((c - P) * [1, 0, 1], axis=1)[:, None]
    X = np.vstack([P - d * .004 + [0, -.010, 0], P + d * (R - .030) + [0, -.022, 0]]); i = np.arange(k - 1); f = np.vstack([np.stack([i, i + 1, k + i], 1), np.stack([i + 1, k + i + 1, k + i], 1)]); g = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]); f[g[:, 1] < 0] = f[g[:, 1] < 0][:, ::-1]; A = np.zeros((len(X), 7)); A[:, 2] = 9; A[:, 4:] = X; return dict(x=X, n=normals(X, f), f=f, A=A, W=np.vstack([W, W]), kind="sill", part=q["part"], x0=X, n0=normals(X, f), x1=X, n1=normals(X, f))


def neckband(q, r, wide=.020, thick=.0022, up=.35, inwards=.25):
    """the ribbed band of a tee or a sweater"""
    p, i, n, s = around(q, r, 5.); c = p.mean(0); d = norm(-i + np.array([0, up, 0]) + norm((c - p) * [1, 0, 1]) * inwards); a = q["A"][r].copy(); a[:, 0] = s; a[:, 2] = 5; X, A = [], []
    for k, h in ((0., 1.), (.33, 1.35), (.66, 1.3), (1., .9)): b = a.copy(); b[:, 1] = k * wide; X.append(p + d * wide * k + n * thick * h); A.append(b)
    r = rows(q, r, X, A); lip(q, r, .004, .014); return q


def collar(q, r, w, notch=-.045, lapel=.085, wide=.066, stand=.026, brk=1.02, thick=.0045, lift=.006, shirt=False):
    """collar and lapels of an open front; brk: height where the lapel begins (in the form); notch: height of the cut below the neck"""
    J = w.J; a = q["A"][r]; y = a[:, 5]; T = J["neck"][1]; low = int(np.argmin(np.where(np.abs(a[:, 4]) < .2, y, 9))); r = np.roll(r, -low); a = q["A"][r]; y = a[:, 5]; up = np.flatnonzero(y > brk); r = r[up[0]:up[-1] + 1]; p, i, n, s = around(q, r, 6., False); a = q["A"][r]; y = a[:, 5]; z = a[:, 6]; S = s[-1]; mid = s[np.argmin(z + 9 * (y < T - .02))]; hn = T + notch
    # metres along the rim from the notch, positive towards the back of the neck
    side = np.where(s < mid, 0, 1); sn = [s[(side == k)][np.argmin(np.abs(y[side == k] - hn) + 9 * (z[side == k] < 0))] for k in (0, 1)]; t = np.where(side == 0, s - sn[0], sn[1] - s); L0 = [sn[0], S - sn[1]]; L = np.where(side == 0, L0[0], L0[1]); back = np.minimum(np.abs(s - mid), 9); half = np.where(side == 0, mid - sn[0], sn[1] - mid)
    wl = lapel * np.clip((t + L) / L, 0, 1) ** .72; wc = wide * (1 - .10 * smooth(.5, 0, t / half)); wd = np.where(t < 0, wl, wc); wd = np.where(np.abs(t) < .016, np.minimum(wd, .030 + 2.4 * np.abs(t)), wd); h = stand * smooth(-.01, half * .75, t) + .004 * smooth(-L, -L * .7, t); k = 9; T_ = cKDTree(q["x"]); X, B = [], []; upv = np.array([0, 1., 0])
    U = norm(-i * .45 + upv * .9); fold = p + U * h[:, None] + n * .002
    # inside of the stand first, then over the fold and down on the cloth
    A0 = a.copy(); A0[:, 0] = s; A0[:, 2] = 5
    def lay(d):
        c = p + i * d[:, None]; j = T_.query(c, 6)[1]; m = norm(q["n"][j].mean(1)); g = q["x"][j].mean(1); c = c - m * ((c - g) * m).sum(1)[:, None]; return c + m * lift, m
    end = np.maximum(wd - h * .6, .004); E, m = lay(end); E = gaussian_filter1d(E, 1.2, axis=0, mode="nearest"); ctrl = fold + norm(m * [1, .2, 1]) * (.010 + .35 * h)[:, None] + U * .003
    for u in np.linspace(0, 1, k): c = (1 - u) ** 2 * fold[:, :] + 2 * u * (1 - u) * ctrl + u * u * E; b = A0.copy(); b[:, 1] = u * wd; X.append(c); B.append(b)
    for u in (.35, .7): c, _ = lay(end * u); on = X[int(round(u * (k - 1)))]; g = ((on - c) * m).sum(1); on += m * np.maximum(-g, 0)[:, None]
    X = [gaussian_filter1d(x, .8, axis=0, mode="nearest") for x in X]; W = q["W"][r]; j = T_.query(E, 8)[1]; We = q["W"][j].mean(1); k0 = len(q["x"]); m_ = len(r)
    own = add(q, p - n * .001, np.zeros((0, 3), int), A0, W); last = rows(q, own, [p + U * (h * .5)[:, None] + n * .0012] + X, [A0] + B, W=.5 * W + .5 * We, closed=False, back=True)
    # its edge has thickness and turns under
    P = q["x"][last]; b = q["A"][last].copy(); b[:, 2] = 8; rows(q, last, [P - m * thick * .9, P - m * thick - i * .012], [b, b], W=.5 * W + .5 * We, closed=False, back=True)
    q["collar"] = dict(rim=dense(np.vstack([P, P[::-1]])), first=k0); return q


def button(q, at, r=.0105, thick=.0032, colour=None):
    """a button lying on the cloth nearest to `at`"""
    j = cKDTree(q["x"]).query(at, 8)[1]; n = norm(q["n"][j].mean(0)); c = q["x"][j].mean(0) + n * .0015; u = norm(np.cross(n, [0, 1, .1])); v = np.cross(n, u); a = np.linspace(0, 2 * np.pi, 15)[:-1]; ring = lambda k, h: c + (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * k * r + n * h; X = np.vstack([ring(1, 0), ring(1, thick * .75), ring(.86, thick), ring(.70, thick * .72), [c + n * thick * .7]]); f = []
    for k in range(3):
        for i in range(14): a0, a1, b0, b1 = k * 14 + i, k * 14 + (i + 1) % 14, k * 14 + 14 + i, k * 14 + 14 + (i + 1) % 14; f += [(a0, b0, a1), (a1, b0, b1)]
    f += [(42 + i, 56, 42 + (i + 1) % 14) for i in range(14)]; f = np.array(f); m = normals(X, f)
    if (m * (X - c)).sum() < 0: f = f[:, ::-1]
    return X, f, np.repeat(q["W"][j].mean(0)[None], len(X), 0)


def solid(parts, kind, part, **more):
    """small things as one piece"""
    at = np.cumsum([0] + [len(p[0]) for p in parts]); x = np.vstack([p[0] for p in parts]); f = np.vstack([p[1] + a for p, a in zip(parts, at)]); W = np.vstack([p[2] for p in parts]); n = normals(x, f); A = np.zeros((len(x), 7)); A[:, 4:] = x; return dict(x=x, n=n, f=f, A=A, W=W, kind=kind, part=part, x0=x, n0=n, x1=x, n1=n, **more)


def body(w):
    """the skin as a piece, and what the painter needs to know about the face"""
    from paint import lips
    P = w.P; b = base(); x = P.v; n = normals(x, w.f); A = np.zeros((len(x), 7)); A[:, 4:] = x; e = P.v[np.unique(b["f"][b["g"] == "helper-r-eye"])]; c = (e.min(0) + e.max(0)) / 2; hd = P.W24[:, BI["head"]] > .5; hd &= np.isin(np.arange(len(x)), np.unique(w.f)); h = x[hd]; mid = h[np.abs(h[:, 0]) < .012]; tip = mid[mid[:, 1] < c[1]]; tip = tip[tip[:, 2].argmax()]; below = mid[(mid[:, 1] < tip[1] - .035) & (mid[:, 2] > .05)]; chin = below[(below[:, 2] - 0 * below[:, 1]).argmax()]; ear = h[np.argsort(-np.abs(h[:, 0]))[:60]]
    face = dict(ey=c[1], ex=c[0], ez=c[2], er=np.ptp(e, axis=0)[:2].max() / 2, tip=tip, chin=chin, xe=np.abs(ear[:, 0]).min(), k=(h[:, 1].max() - c[1]) / .112); return dict(x=x, n=n, f=w.f, A=A, W=P.W24, kind="skin", part=0, face=face, lips=lips(), x0=P.v0, n0=normals(P.v0, w.f), x1=x, n1=n)


def eyes(w):
    b = base(); X = []
    for g in ("helper-l-eye", "helper-r-eye"):
        q = b["f"][b["g"] == g]; u, i = np.unique(q, return_inverse=True); x = w.P.v[u]; c = (x.max(0) + x.min(0)) / 2; r = np.ptp(x, axis=0)[:2].max() / 2; lat = np.linspace(0, np.radians(105), 16); lon = np.linspace(0, 2 * np.pi, 29)[:-1]; d = np.stack([np.sin(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.sin(lon), np.cos(lat)[:, None] * np.ones(28)], -1).reshape(-1, 3); a = np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))); y = c + d * (r * (1 + .045 * smooth(26, 12, a)))[:, None]; f = []
        for k in range(15):
            for i in range(28): a0, a1, b0, b1 = k * 28 + i, k * 28 + (i + 1) % 28, k * 28 + 28 + i, k * 28 + 28 + (i + 1) % 28; f += [(a0, b0, b1), (a0, b1, a1)]
        f = np.array(f); m = normals(y, f)
        if (m * d).sum() < 0: f = f[:, ::-1]
        # both look a little to the same side and never quite straight
        W = np.zeros((len(y), 24)); W[:, BI["head"]] = 1; X.append((y, f, W, d))
    q = solid([x[:3] for x in X], "eye", 7); q["A"][:, 4:7] = np.vstack([x[3] for x in X]); return q
