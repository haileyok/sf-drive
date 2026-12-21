"""What finishes a garment: edges with thickness, bands, collars and lapels, buttons; and the body itself as pieces. Everything hangs on the rims of a mesh."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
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
    if wh == 0 and abs(a[:, 4].mean()) > .08: return "arm"
    if wh in (1, 2): return "cuff" + "?LR"[int(wh)]
    if wh in (3, 4) and y.max() < w.crotch - .05: return "leg" + "LR"[int(wh) - 3]
    if np.ptp(y) > .25: return "front"
    return "neck" if y.mean() > w.J["chest"][1] + .08 else ("waist" if q["part"] == 4 else "hem")


def under(q, p, deep):
    """moves places below the cloth of the piece, deep metres under its outer face"""
    out = np.unique(q["f"][(q["A"][q["f"], 2] != 8).all(1)]); x, n = q["x"][out], q["n"][out]; t = cKDTree(x)
    for _ in range(3): d, i = t.query(p, 4, workers=8); g = ((p[:, None] - x[i]) * n[i]).sum(-1).max(1) + deep; p = p - norm(n[i].sum(1)) * np.clip(g, 0, .006)[:, None]           # (at an edge the nearest corners look all ways: small steps only)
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
    X = np.vstack([P + d * .002 + [0, -.012, 0], P + d * (R - .030) + [0, -.022, 0]]); i = np.arange(k - 1); f = np.vstack([np.stack([i, i + 1, k + i], 1), np.stack([i + 1, k + i + 1, k + i], 1)]); g = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]); f[g[:, 1] < 0] = f[g[:, 1] < 0][:, ::-1]; A = np.zeros((len(X), 7)); A[:, 2] = 9; A[:, 4:] = X; return dict(x=X, n=normals(X, f), f=f, A=A, W=np.vstack([W, W]), kind="sill", part=q["part"], x0=X, n0=normals(X, f), x1=X, n1=normals(X, f))


def clear(q, w, k0, thick, margin=.0015):
    """what stands round the neck (the corners from k0 on) does not go into neck and jaw: it gives way outwards"""
    P = w.P; v = P.v; n = normals(v, w.f); u = np.unique(w.f); T = cKDTree(v[u]); x = q["x"][k0:]; m = np.where(q["A"][k0:, 2] == 8, margin, margin + thick * 2.2); a, b = P.J["neck"], P.J["head"]; K = cKDTree(x).query(x, 14)[1]
    for _ in range(6):
        d, i = T.query(x, 4); i = u[i]; g = ((x[:, None] - v[i]) * n[i]).sum(-1).mean(1); c = a + (b - a) * ((x[:, 1:2] - a[1]) / (b[1] - a[1])); o = norm((x - c) * [1, 0, 1]); s = np.clip(m - g, 0, .012) * (d[:, 0] < .03) / np.maximum((n[i].mean(1) * o).sum(1), .5)
        if s.max() < 2e-4: break
        s = .5 * s[K].max(1) + .5 * s[K].mean(1); x = x + o * s[:, None]
    q["x"][k0:] = x; q["n"] = normals(q["x"], q["f"]); return q


def even(q, r, w, reach=.055, soft=13.):
    """a neck opening is sewn to a band or a collar that keeps its form: the ripples and folds of the simulation go out of the rim, and the cloth beside it comes along"""
    J = w.J; c = J["neck"]; rest = q["A"][:, 4:7]; t = np.degrees(np.arctan2(rest[r, 0] - c[0], rest[r, 2] - c[2])); p = q["x"][r]; k = np.exp(-(((t[:, None] - t[None] + 180) % 360 - 180) / soft) ** 2 / 2); L = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1); k = k * (L + np.roll(L, 1))[None].clip(1e-4, .008); k /= k.sum(1)[:, None]; m = k @ p; m = m.mean(0) + (m - m.mean(0)) * (1 + np.radians(soft) ** 2 / 2); d = m - p
    on = np.flatnonzero(np.hypot(rest[:, 0] - c[0], rest[:, 2] - c[2]) < .2); dist, i = cKDTree(rest[r]).query(rest[on], 3); h = np.clip(1 - dist[:, 0] / reach, 0, 1); q["x"] = q["x"].copy(); q["x"][on] += (d[i].mean(1)) * (h * h * (3 - 2 * h))[:, None]; q["x"][r] = m
    P = w.P; v = P.v; n = normals(v, w.f); u = np.unique(w.f); dist, i = cKDTree(v[u]).query(q["x"][on], 4); i = u[i]; g = ((q["x"][on][:, None] - v[i]) * n[i]).sum(-1).mean(1); q["x"][on] += norm(n[i].mean(1)) * (np.clip(.0035 - g, 0, .012) * (dist[:, 0] < .03))[:, None]; q["n"] = normals(q["x"], q["f"]); return float(np.linalg.norm(d, axis=1).max())


def room(w, p, d, most, give=.006, gap=.003, closed=True):
    """how far each place of a rim can go up along d before it is under the jaw: what is higher would be pushed off the neck. give: metres it may stand off"""
    P = w.P; v = P.v; n = normals(v, w.f); u = np.unique(w.f); T = cKDTree(v[u]); a, b = P.J["neck"], P.J["head"]; top = np.full(len(p), most); o = norm((p - (a + (b - a) * ((p[:, 1:2] - a[1]) / (b[1] - a[1])))) * [1, 0, 1])
    for h in np.arange(most, .003, -.003): x = p + d * h + o * give; t, i = T.query(x, 4); i = u[i]; g = ((x[:, None] - v[i]) * n[i]).sum(-1).mean(1); top = np.where((g < gap) & (t[:, 0] < .03), h, top)
    k = max(2, int(len(p) * .035)); md = "wrap" if closed else "nearest"; return gaussian_filter1d(minimum_filter1d(top, 2 * k + 1, mode=md), k, mode=md)


class Throat:
    """the neck as it is under a collar: how far its skin is from the line through its bones, by direction and height; the jaw does not count"""
    def __init__(s, w):
        P = w.P; u = np.unique(w.f); v = P.v[u]; s.a, s.b = P.J["neck"], P.J["head"]; e = v - s.axis(v[:, 1]); rad = np.hypot(e[:, 0], e[:, 2]); on = (rad < .11) & (np.abs(v[:, 1] - s.a[1] - .04) < .12) & ((P.W24[u, BI["head"]] + P.W24[u, BI["neck"]]) > .25); s.rad, s.h, s.ang = rad[on], v[on, 1], np.arctan2(e[on, 0], e[on, 2]); s.below = getattr(w, "below", False)

    def axis(s, y): return s.a + (s.b - s.a) * ((y - s.a[1]) / (s.b[1] - s.a[1]))[..., None]

    def _r(s, t, y): da = np.abs((s.ang[None] - t[:, None] + np.pi) % (2 * np.pi) - np.pi); k = np.exp(-(da / .16) ** 2 - ((s.h[None] - y[:, None]) / .010) ** 2) + 1e-9; return (k * s.rad[None]).sum(1) / k.sum(1)

    def radius(s, d, y): t = np.arctan2(d[:, 0], d[:, 2]); return np.minimum(s._r(t, y), np.maximum(s._r(t, np.full(len(t), s.a[1] + .022)) * 1.10, .046))

    def hug(s, x, gap, k=1.):
        """places round the neck come in to `gap` metres from its skin, as far as k says; what is closer stays"""
        c = s.axis(x[:, 1]); e = (x - c) * [1, 0, 1]; l = np.linalg.norm(e, axis=1); d = e / np.maximum(l, 1e-6)[:, None]; to = s.radius(d, x[:, 1]) + gap + .010 * s.below; return x + d * (np.minimum(to - l, 0) * k)[:, None]


def neckband(q, r, wide=.020, thick=.0022, up=.22, inwards=.42, w=None):
    """the ribbed band of a tee or a sweater; with the wearer it ends below the jaw"""
    p, i, n, s = around(q, r, 5.); c = p.mean(0); d = norm(-i + np.array([0, up, 0]) + norm((c - p) * [1, 0, 1]) * inwards); wide = np.maximum(room(w, p, d, wide + .006) - .006, .012)[:, None] if w is not None and wide > .025 else wide; a = q["A"][r].copy(); a[:, 0] = s; a[:, 2] = 5; X, A = [], []
    H_ = Throat(w) if w is not None else None
    for k, h in ((0., 1.), (.33, 1.35), (.66, 1.3), (1., .9)): b = a.copy(); b[:, 1] = k * np.max(wide); y = p + d * wide * k + n * thick * h; X.append(y if H_ is None else H_.hug(y, .007 + thick * h, .92 * smooth(.1, .8, k))); A.append(b)
    r = rows(q, r, X, A); lip(q, r, .004, np.clip(.9 * wide, .012, .034) if np.ndim(wide) else .034); return q


def rollneck(q, r, w, high=.036, off=.0035, thick=.0034, fall=1.05, seed=2):
    """a polo neck: from the rim up the neck, close to it, turned over once and down again; soft rings in it"""
    H_ = Throat(w); a, axis = H_.a, H_.axis; p, i, n, s = around(q, r, 5.); d = norm((p - axis(p[:, 1])) * [1, 0, 1]); S = s[-1]; m = len(r); y0 = p[:, 1]; top = np.median(y0) + high + .25 * (y0 - np.median(y0)); neck = lambda y: gaussian_filter1d(H_.radius(d, y), m * .02, mode="wrap")
    wave = lambda k, f: .0011 * np.sin(s / S * 2 * np.pi * f + k * 2.1 + seed) + .0008 * np.sin(s / S * 2 * np.pi * (f * 2 + 1) - k * 1.3); X, A = [], []; R0 = np.linalg.norm((p - axis(y0)) * [1, 0, 1], axis=1); base_ = q["A"][r].copy(); base_[:, 0] = s; base_[:, 2] = 5; run = 0.; prev = p; low = neck(top)
    y1 = gaussian_filter1d(y0, m * .05, mode="wrap"); top = np.median(y0) + high + .25 * (y1 - np.median(y0)); top = np.minimum(top, y1 + np.maximum(room(w, p, np.tile(norm((H_.b - H_.a)[None] * [1, 1, 1.25]), (m, 1)), high + .04, give=.009) - .016, .020))          # up along the neck, which leans forward
    up = lambda t: y1 + (top - y1) * t; lay = lambda t: np.maximum(neck(up(t)), low * .97) + off + np.maximum(R0 - neck(up(t)) - off, 0) * max(1 - t / .50, 0) ** 1.7          # the inner layer: from the rim to the neck and up along it
    for k, t in enumerate((.16, .34, .54, .78, 1., 1.05, .98, .80, .60, .40, 1.24 - fall)):
        out = k > 4; y = up(t) + (.0015 * np.sin(s / S * 12.6 + 1) if k > 7 else 0); g = lay(min(t, 1.)) + wave(k if not out else k * .5, 5) + (thick * (0, .9, 1.9, 2.5, 2.8, 2.8, 2.5)[k - 4] if k > 4 else 0); x = axis(y) + d * g[:, None]; x[:, 1] = y; run += np.linalg.norm(x - prev, axis=1).mean(); prev = x; c = base_.copy(); c[:, 1] = run; X.append(x); A.append(c)
    e = A[-1].copy(); e[:, 2] = 8; o = d * thick; X += [X[-1] - o * .5 - [0, .0014, 0], X[-1] - o + [0, .001, 0]]; A += [e, e]; own = add(q, q["x"][r].copy(), np.zeros((0, 3), int), q["A"][r].copy(), q["W"][r].copy()); rows(q, own, X, A, W=q["W"][r], back=True); return q


def collar(q, r, w, notch=-.045, lapel=.085, wide=.066, stand=.022, brk=1.02, thick=.0045, lift=.006, shirt=False):
    """collar and lapels of an open front; brk: height where the lapel begins (in the form); notch: height of the cut below the neck"""
    J = w.J; a = q["A"][r]; y = a[:, 5]; T = J["neck"][1]; low = int(np.argmin(np.where(np.abs(a[:, 4]) < .2, y, 9))); r = np.roll(r, -low); a = q["A"][r]; y = a[:, 5]; up = np.flatnonzero(y > brk); r = r[up[0]:up[-1] + 1]; p, i, n, s = around(q, r, 6., False); a = q["A"][r]; y = a[:, 5]; z = a[:, 6]; S = s[-1]; mid = s[np.argmin(z + 9 * (y < T - .02))]; hn = T + notch
    # metres along the rim from the notch, positive towards the back of the neck
    side = np.where(s < mid, 0, 1); sn = [s[(side == k)][np.argmin(np.abs(y[side == k] - hn) + 9 * (z[side == k] < 0))] for k in (0, 1)]; t = np.where(side == 0, s - sn[0], sn[1] - s); L0 = [sn[0], S - sn[1]]; L = np.where(side == 0, L0[0], L0[1]); back = np.minimum(np.abs(s - mid), 9); half = np.where(side == 0, mid - sn[0], sn[1] - mid)
    wl = lapel * np.clip((t + L) / L, 0, 1) ** .72; wc = wide * (1 - .10 * smooth(.5, 0, t / half)); wd = np.where(t < 0, wl, wc); wd = np.where(np.abs(t) < .016, np.minimum(wd, .030 + 2.4 * np.abs(t)), wd); h = stand * smooth(-.01, half * .75, t) + .004 * smooth(-L, -L * .7, t); k = 9; T_ = cKDTree(q["x"]); X, B = [], []; upv = np.array([0, 1., 0])
    ds = S / len(r); i = norm(gaussian_filter1d(i, .014 / ds, axis=0, mode="nearest")); cn = w.P.J["neck"]; U = norm(-i * .45 + upv * .9 + norm((cn - p) * [1, 0, 1]) * (.42 * smooth(-.02, half * .4, t))[:, None]); fold = p + U * h[:, None] + n * .002; fold = Throat(w).hug(fold, .006, .95 * smooth(-.01, half * .35, t))
    return over(q, r, p, i, n, a, s, h, wd, fold, U, lift, thick, .010 + .35 * h)


def over(q, r, p, i, n, a, s, h, wd, fold, U, lift, thick, round_, puff=None, k=9, end=None):
    """cloth that stands up from the rim r by h, turns over and lies wd wide on the garment. puff(u): metres it stands off on the way, per place along the rim"""
    T_ = cKDTree(q["x"]); X, B = [], []
    # inside of the stand first, then over the fold and down on the cloth
    A0 = a.copy(); A0[:, 0] = s; A0[:, 2] = 5
    def lay(d):
        c = p + i * d[:, None]; j = T_.query(c, 6)[1]; m = norm(q["n"][j].mean(1)); g = q["x"][j].mean(1); c = c - m * ((c - g) * m).sum(1)[:, None]; return c + m * lift, m
    end = np.maximum(wd - h * .6, .004) if end is None else end; E, m = lay(end); E = gaussian_filter1d(E, max(1.2, .007 / max(np.median(np.diff(s)), 1e-4)), axis=0, mode="nearest"); j = T_.query(E, 6)[1]; g = ((E - q["x"][j].mean(1)) * m).sum(1); E = E + m * np.maximum(lift - g, 0)[:, None]; ctrl = fold + norm(m * [1, .2, 1]) * np.asarray(round_)[:, None] + U * .003
    for u in np.linspace(0, 1, k): c = (1 - u) ** 2 * fold[:, :] + 2 * u * (1 - u) * ctrl + u * u * E; b = A0.copy(); b[:, 1] = u * wd; X.append(c); B.append(b)
    if puff is None:
        for u in (.35, .7): c, _ = lay(end * u); on = X[int(round(u * (k - 1)))]; g = ((on - c) * m).sum(1); on += m * np.maximum(-g, 0)[:, None]
    else:
        O = np.stack([np.maximum(((lay(end * u)[0] - x) * m).sum(1), 0) for u, x in zip(np.linspace(0, 1, k), X)]); O = gaussian_filter1d(gaussian_filter1d(O, 1.6, axis=0, mode="nearest"), 4, axis=1, mode="nearest")
        for x, g in zip(X, O): x += m * g[:, None]
    if puff is not None:
        for u, x in zip(np.linspace(0, 1, k), X): x += m * puff(u)[:, None]
    X = [gaussian_filter1d(x, .8, axis=0, mode="nearest") for x in X]; W = q["W"][r]; j = T_.query(E, 8)[1]; We = q["W"][j].mean(1); k0 = len(q["x"])
    own = add(q, p - n * .001, np.zeros((0, 3), int), A0, W); last = rows(q, own, [p + U * (h * .5)[:, None] + n * .0012] + X, [A0] + B, W=.5 * W + .5 * We, closed=False, back=True)
    # its edge has thickness and turns under
    P = q["x"][last]; b = q["A"][last].copy(); b[:, 2] = 8; rows(q, last, [P - m * thick * .9, P - m * thick - i * .012], [b, b], W=.5 * W + .5 * We, closed=False, back=True)
    q["collar"] = dict(rim=dense(np.vstack([P, P[::-1]])), first=k0); return q


def begin(q, r, front=True):
    """a closed neck rim as a line that begins and ends at the front middle"""
    a = q["A"][r]; z = a[:, 6] - 9 * np.abs(a[:, 4]); r = np.roll(r, -int(np.argmax(z))); r = np.r_[r, r[:1]]; r = r[1:-1]; p, i, n, s = around(q, r, 6., False); return r, p, i, n, q["A"][r], s


def shirtcollar(q, r, w, stand=.024, wide=.040, point=.068, gap=.004, thick=.0022, lift=.0035):
    """stand and fall of a buttoned shirt: points in front"""
    r, p, i, n, a, s = begin(q, r); S = s[-1]; f = np.minimum(s, S - s); h = stand * smooth(-.004, .05, f) * (1 - .18 * smooth(.06, 0, f)) + .008; wd = wide + (point - wide) * smooth(.075, .006, f) * smooth(-.002, .012, f + .006); U = norm(np.array([0, 1., 0]) - i * .15 + norm((p.mean(0) - p) * [1, 0, 1]) * .22); h = np.minimum(h, np.maximum(room(w, p, U, .050, closed=False) - .008, .010)); fold = p + U * h[:, None] + n * .0015; fold = Throat(w).hug(fold, .0045, .95); return over(q, r, p, i, n, a, s, h, wd, fold, U, lift, thick, .008 + .25 * h)


def hood(q, r, w=None, deep=.235, stand=.017, thick=.004, seed=1):
    """a hood lying on the back: it stands round the neck, turns over, and hangs behind in soft folds"""
    r, p, i, n, a, s = begin(q, r); S = s[-1]; t = np.abs(s / S - .5) * 2; wd = .050 + (deep - .050) * np.exp(-(t / .40) ** 2.4); h = stand * (1 - .35 * smooth(.6, 1., t)) * (1 + .15 * np.sin(s * 40 + seed)); U = norm(np.array([0, 1., 0]) - i * .5 + norm((p.mean(0) - p) * [1, 0, 1]) * .10); fold = p + U * h[:, None] + n * .004; fold = fold if w is None else Throat(w).hug(fold, .012, .9 * smooth(1., .72, t)); b = np.exp(-(t / .42) ** 2); rg = np.random.default_rng(seed); ph = rg.uniform(0, 6.28, 4)
    def puff(u): sh = np.sin(np.pi * min(u * 1.12, 1)) ** .8; w_ = .012 * np.sin(s * 34 + ph[0] + 3 * u) + .008 * np.sin(s * 61 + ph[1] - 4 * u) + .006 * np.sin(u * 13 + ph[2] + 8 * t); return (.005 + .040 * b) * sh + w_ * sh * (.35 + .65 * b)
    q = over(q, r, p, i, n, a, s, h, wd, fold, U, .008, thick, .009 + .020 * b, puff, k=14, end=wd); q["A"][q["collar"]["first"]:, 2] = np.where(q["A"][q["collar"]["first"]:, 2] == 5, 6, q["A"][q["collar"]["first"]:, 2]); return q


def cord(q, x0, long=.17, r=.0022, side=1, seed=0):
    """a drawstring that hangs down the front from about x0"""
    t = cKDTree(q["x"]); y = np.linspace(0, long, 14); p = np.array(x0, float) + np.stack([side * .010 * np.sin(y * 16 + seed) + 0 * y, -y, 0 * y], 1)
    for _ in range(3): j = t.query(p, 4)[1]; m = norm(q["n"][j].mean(1)); g = q["x"][j].mean(1); p = p - m * (((p - g) * m).sum(1) - r * 1.1)[:, None]
    d = norm(np.gradient(p, axis=0)); u = norm(np.cross(d, [0, 0, 1.])); v = np.cross(d, u); k = 6; a = 2 * np.pi * np.arange(k) / k; rr = np.full(len(p), r); rr[-2:] *= 1.7; X = (p[:, None] + rr[:, None, None] * (np.cos(a)[:, None] * u[:, None] + np.sin(a)[:, None] * v[:, None])).reshape(-1, 3); X = np.vstack([X, p[-1:] + d[-1:] * r]); f = []
    for i in range(len(p) - 1):
        for b in range(k): a0, a1 = i * k + b, i * k + (b + 1) % k; f += [(a0, a1, a0 + k), (a1, a1 + k, a0 + k)]
    f += [((len(p) - 1) * k + b, (len(p) - 1) * k + (b + 1) % k, len(X) - 1) for b in range(k)]; f = np.array(f); c = np.repeat(p, k, 0); nn = normals(X, f)
    if (nn[:-1] * (X[:-1] - c)).sum() < 0: f = f[:, ::-1]
    return X, f, q["W"][t.query(X)[1]]


def puffed(q, step=.068, high=.013, seed=3):
    """down in chambers: the cloth stands off between the lines of stitching"""
    A = q["A"]; v = A[:, 1] + .004 * np.sin(A[:, 0] * 21 + seed) * (A[:, 2] == 0); b = np.abs(np.sin(np.pi * v / step)) ** .62; e = np.minimum(np.abs(v / step - np.round(v / step)) * step, .03); w = .22 * np.sin(A[:, 0] * 150 + 2.2 * np.sin(v * 80)) * np.exp(-(e / .014) ** 2) + .16 * np.sin(A[:, 0] * 63 + v * 40 + seed)
    q["x"] = q["x"] + q["n"] * (high * b * (1 + w))[:, None]; q["n"] = normals(q["x"], q["f"]); return q


def button(q, at, r=.0105, thick=.0032, colour=None):
    """a button lying on the cloth nearest to `at`"""
    j = cKDTree(q["x"]).query(at, 8)[1]; n = norm(q["n"][j].mean(0)); c = q["x"][j].mean(0) + n * .0015; u = norm(np.cross(n, [0, 1, .1])); v = np.cross(n, u); a = np.linspace(0, 2 * np.pi, 15)[:-1]; ring = lambda k, h: c + (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * k * r + n * h; X = np.vstack([ring(1, 0), ring(1, thick * .75), ring(.86, thick), ring(.70, thick * .72), [c + n * thick * .7]]); f = []
    for k in range(3):
        for i in range(14): a0, a1, b0, b1 = k * 14 + i, k * 14 + (i + 1) % 14, k * 14 + 14 + i, k * 14 + 14 + (i + 1) % 14; f += [(a0, b0, a1), (a1, b0, b1)]
    f += [(42 + i, 56, 42 + (i + 1) % 14) for i in range(14)]; f = np.array(f); m = normals(X, f)
    if (m * (X - c)).sum() < 0: f = f[:, ::-1]
    return X, f, np.repeat(q["W"][j].mean(0)[None], len(X), 0)


def tube(p, r, W, k=6, flat=1., closed=False):
    """a wire along the places p, r thick; flat: how much thinner it is across"""
    p = np.asarray(p, float); m = len(p); t = norm(np.roll(p, -1, 0) - np.roll(p, 1, 0)) if closed else norm(np.gradient(p, axis=0)); c = p.mean(0); u = p - c if closed else np.tile([0, 1., 0], (m, 1)); u = norm(u - t * (u * t).sum(1)[:, None]); v = np.cross(t, u); a = 2 * np.pi * (np.arange(k) + .5) / k; r = np.broadcast_to(r, (m,)); X = (p[:, None] + (r[:, None, None] * (np.cos(a)[:, None] * u[:, None] + flat * np.sin(a)[:, None] * v[:, None]))).reshape(-1, 3); f = []
    for i in range(m if closed else m - 1):
        for b in range(k): a0, a1, b0, b1 = i * k + b, i * k + (b + 1) % k, (i + 1) % m * k + b, (i + 1) % m * k + (b + 1) % k; f += [(a0, a1, b0), (a1, b1, b0)]
    if not closed: f += [(0, b + 1, b) for b in range(1, k - 1)] + [((m - 1) * k, (m - 1) * k + b, (m - 1) * k + b + 1) for b in range(1, k - 1)]
    f = np.array(f); n = normals(X, f)
    if (n * (X - np.repeat(p, k, 0))).sum() < 0: f = f[:, ::-1]
    return X, f, np.tile(W, (len(X), 1))


def glasses(w, b, wide=.0018, round_=.5, tall=1., dark=False, **k):
    """a frame on the nose and the ears; dark: with dark glasses in it"""
    F = b["face"]; W = np.zeros(24); W[BI["head"]] = 1; hd = b["W"][:, BI["head"]] > .5; T = cKDTree(b["x"][hd]); n = b["n"][hd]; x = b["x"][hd]; tip = F["tip"]; z0 = F["ez"] + F["er"] + .013; y0 = F["ey"] - .004; hx, hy = .0265, .0205 * tall; a = np.linspace(0, 2 * np.pi, 21)[:-1] + .16; q = 2 + 2.2 * (1 - round_); parts, lens = [], []
    nose = x[(np.abs(x[:, 0]) < .004) & (np.abs(x[:, 1] - y0 - .006) < .004), 2]; z0 = max(z0, nose.max() + .003); bend = lambda X: z0 - 2.0 * np.maximum(np.abs(X) - .008, 0) ** 1.75 * 1.2
    for sg in (-1, 1):
        c, s = np.cos(a), np.sin(a); X = sg * (F["ex"] + .0015) + hx * np.sign(c) * np.abs(c) ** (2 / q); Y = y0 + hy * np.sign(s) * np.abs(s) ** (2 / q) * (1 + .10 * np.sign(c) * sg * (s < 0)); Z = bend(X) - .10 * (y0 + hy - Y); r = np.stack([X, Y, Z], 1); parts.append(tube(r, wide * 1.12, W, closed=True, k=3))
        if dark: m = r.mean(0) + [0, 0, .0015]; V = np.vstack([r, m[None]]); f = np.array([(i, (i + 1) % 20, 20) for i in range(20)]); nn = normals(V, f); f = f if nn[:, 2].sum() > 0 else f[:, ::-1]; lens += [(V, f, np.tile(W, (21, 1))), (V - [0, 0, .0004], f[:, ::-1], np.tile(W, (21, 1)))]
        # the temple runs from the corner of the frame to the top of the ear and bends down behind it
        ear = x[(x[:, 0] * sg > F["xe"] + .001)]; ez, ey = ear[:, 2].mean() - .004, y0 + .004; p0 = np.array([sg * (F["ex"] + hx + .003), y0 + hy * .55, bend(F["ex"] + hx) - .002]); p1 = np.array([sg * (F["xe"] + .004), ey + .006, ez + .004]); L = [p0, p0 + [sg * .0035, 0, -.006]] + [p0 + (p1 - p0) * t for t in np.linspace(.12, 1, 10)] + [p1 + [sg * -.001, -.012, -.014], p1 + [sg * -.002, -.030, -.020]]; L = np.array(L)
        for j in range(2, len(L)):
            d, i = T.query(L[j]); o = ((L[j] - x[i]) * n[i]).sum()
            if o < wide + .0008: L[j] += n[i] * (wide + .0008 - o) * [1, .2, .2]
        parts.append(tube(L[[0, 1, 3, 6, 9, 11, 12, 13]], wide * 1.25, W, k=3, flat=.6))
    g = np.linspace(-1, 1, 5); X = g * (F["ex"] + .0015 - hx + .001); parts.append(tube(np.stack([X, y0 + .005 + .003 * (1 - g ** 2), bend(X) + .0005 + .002 * (1 - g ** 2)], 1), wide * 1.12, W, k=3)); return parts, lens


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
