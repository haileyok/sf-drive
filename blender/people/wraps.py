"""Cloth that is wound or pulled over something: a scarf, a headscarf, a hood that is up, a turban, a tie, a belt. Pieces as in things.py.
Those of the head come out of the distance field of the head and of what is worn on the shoulders, so that they lie on both."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from extras import lip, note, solid
from forms import Grid, biggest, clip, closing, even, smin, smooth
from hair import Head
from mh import BI, norm, normals
from things import Cloth, band, facing_out, on


def piece(v, f, A, W, kind, part, paint, **k): return dict(x=v, n=normals(v, f), f=f, A=A, W=W, kind=kind, part=part, paint=paint, **k)


def still(q): return q | dict(x0=q["x"], n0=q["n"], x1=q["x"], n1=q["n"])


def carriedby(w, v, H, soft=8):
    """head above the chin, below it as the skin of the neck and of the shoulders below"""
    d, i = cKDTree(w.pr).query(v, 12, workers=8); k = np.exp(-(d / .02) ** 2) + 1e-6; W = (w.W[i] * k[..., None]).sum(1); arm = [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]; W[:, BI["chest"]] += W[:, arm].sum(1) * .7; W[:, arm] *= .3; return W / W.sum(1)[:, None]


def cowl(w, P, colour=(.10, .12, .16), part=6, loose=.007, crown=.004, face=(.064, .088, -.022), low=.20, apart=.170, folds=.0068, pin=0., bun=.036, cloth="jersey", kind="headscarf", seed=1, back=0., look=None, hood=False, **k):
    """over head, neck and shoulders, with an opening for the face. face: half its width, half its height, how far its middle lies below the eyes; low: how far it reaches down in front, from the root of the neck; apart: how far out on the shoulders;
    back: how far a hood stands away behind the head; hood: a hood that is up, with its seam and folds"""
    from paint import fbm
    over = [p for p in P if p["part"] in (2, 3) and p["kind"] not in ("plain", "lining", "sill")]; H = Head(w, over); T = w.P.J["neck"][1]; ey, zc = H.ey, H.zc; nz = w.P.J["neck"][2]; G = Grid([-.21, T - low - .05, nz - .24], [.21, H.top + .07 + back, zc + .17], .0042); g = G.points(); F = H.far(g); F = (smin(F, np.linalg.norm(g - [0, ey + .012, zc - .098], axis=1) - bun, .045) if bun else F).reshape(G.n); up = smooth(ey - .13, ey - .05, G.ax[1])[None, :, None]
    try: F = closing(G, F, .034) * (1 - up) + closing(G, F, .040) * up          # it goes straight from the chin to the breast and does not follow the neck
    except ValueError: pass
    F = gaussian_filter(F, 1.6) * (1 - up) + gaussian_filter(F, 3.4) * up; y, z = g[:, 1], g[:, 2]; az = np.arctan2(g[:, 0], z - nz); hy = smooth(ey - .10, ey + .02, y)
    # folds run round the neck, slanting to where it is pinned, and fan out over the breast
    s = y + .30 * g[:, 0] * np.sign(pin or 1) * (1 - hy) + .10 * z; w1 = fbm(np.stack([g[:, 0] * 5, s * 34, z * 5], 1) + seed * 7, 1, 3, seed) - .5; w2 = fbm(np.stack([g[:, 0] * 9, s * 78, z * 9], 1) + seed * 3, 1, 2, seed + 5) - .5; r_ = y * .45 - z + .5 * np.abs(g[:, 0]); w3 = fbm(np.stack([r_ * 30, g[:, 0] * 7, y * 6], 1) + seed * 11, 1, 3, seed + 9) - .5; w4 = np.abs(fbm(np.stack([r_ * 62, g[:, 0] * 9 + 3, y * 8], 1), 1, 2, seed + 4) - .5); h = folds * ((2.6 * w1 + 1.1 * w2) * (1 - hy) + (1.7 * w3 - 1.0 * w4) * hy * (1 - .55 * smooth(ey + .05, H.top, y)))
    e = loose * (1 if not back else .22 + .78 * smooth(T + .005, T + .075, y)) + crown * smooth(ey + .02, H.top, y) + back * smooth(zc + .05, zc - .08, z) * smooth(ey - .13, ey - .02, y) + .006 * smooth(ey - .07, ey - .12, y) * smooth(T - .01, T + .03, y) + h
    if hood:          # two panels sewn together down the middle: the seam stands up in a ridge, to a soft point over the back of the crown; the cloth gathers in sagging folds at the nape and slants in folds to the shoulders
        x = g[:, 0]; th = np.arctan2(y - ey - .02, zc - z); ax_ = np.abs(x); seam = smooth(-1.1, -.7, th) * smooth(2.5, 2.2, th)
        e = e + seam * (.0018 * np.exp(-(x / .010) ** 2) + .011 * np.maximum(0, 1 - ax_ / .080) ** 1.7 * np.exp(-((th - .80) / .55) ** 2))
        nape = smooth(nz + .03, nz - .05, z) * smooth(T - .04, T + .01, y) * smooth(ey - .03, ey - .09, y) * smooth(.12, .05, ax_); u_ = y + 2.4 * x ** 2 + .006 * (fbm(np.stack([x * 14, y * 4, z * 4], 1) + seed, 1, 2, seed + 21) - .5)
        side = smooth(.045, .075, ax_) * smooth(T - .045, T, y) * smooth(ey - .02, ey - .07, y) * smooth(nz - .11, nz - .06, z); s2 = y + .75 * ax_ - .35 * (z - nz) + .010 * (fbm(np.stack([x * 9, y * 9, z * 9], 1) + seed * 5, 1, 2, seed + 23) - .5)
        e = e + .0060 * nape * (np.abs(np.sin(np.pi * u_ / .030)) ** .7 - .45) + .0050 * side * (np.abs(np.sin(np.pi * s2 / .034 + 1.3 * np.sign(x))) ** .8 - .45)
        e = e + .009 * smooth(ey - .08, T, y) * smooth(nz + .05, nz + .01, z)          # behind and at the sides it does not hug the neck: it widens down to the neckline, which is wider than the neck
    v, f = G.surface((F.ravel() - e).reshape(G.n)); v, f, _ = biggest(v, f); v, f = even(v, f, .0052); f = facing_out(v, f, [0, ey - .05, zc]); A = np.zeros((len(v), 7)); A[:, 4:] = v
    a, b, c = face; yc = ey + c; o = np.where(v[:, 2] > zc + .012, np.hypot(v[:, 0] / (a * (1 - .16 * smooth(0, -b, v[:, 1] - yc))), (v[:, 1] - yc) / b) - 1, 1.) * .06; v, f, A = clip(v, f, A, o); v, f, A = biggest(v, f, A)
    r = np.hypot(v[:, 0], (v[:, 2] - nz) * .92); az = np.arctan2(v[:, 0], v[:, 2] - nz); edge = apart + (low - apart) * smooth(-.2, .8, np.cos(az)) + .008 * np.sin(az * 3 + seed) + .005 * np.sin(az * 7 + 2 * seed); v, f, A = clip(v, f, A, edge - np.sqrt(v[:, 0] ** 2 + (v[:, 2] - nz) ** 2 + (1.1 * np.maximum(T + .04 - v[:, 1], 0)) ** 2) + 9 * (v[:, 1] > T + .06)); v, f, A = biggest(v, f, A); A[:, 0] = np.arctan2(v[:, 0], v[:, 2] - nz) * .1; A[:, 1] = v[:, 1] - ey
    if hood:          # the seam for the painter (column 3, as between sleeve and trunk), from the brow over the crown to the nape, and the way along it in column 1, so that its stitches run along it
        th = np.arctan2(v[:, 1] - ey - .02, zc - v[:, 2]); A[:, 3] = np.where((th > -1.1) & (th < 2.45) & ((v[:, 2] < zc) | (v[:, 1] > ey + .04)), v[:, 0], 9.); A[:, 1] = th * .11
    else: A[:, 3] = 9.
    b = P[0]; x, F0 = b["x"], b["f"]; ear = (np.abs(x[:, 0]) > .060) & (x[:, 1] > ey - .080) & (x[:, 1] < ey + .050) & (x[:, 2] > zc - .070) & (x[:, 2] < zc + .034); b["f"] = F0[~ear[F0].all(1)]          # ears are pressed flat below it
    q = piece(v, f, A, carriedby(w, v, H), kind, part, (cloth, look or {}) if part in (2, 3) else ("wrap", dict(colour=colour, seed=seed, **k)), over=H, plane=lambda p: p[:, 1] - ey - .5); note(q); [lip(q, r_, .0035, .016) for r_ in q["rims"]]; return [still(q)]


def turban(w, P, colour=(.05, .06, .10), full=.030, seed=1, **k):
    """wound round the head: each turn lies over the one before and climbs from the ears to a peak over the brow"""
    H = Head(w); ey, zc, top, s = H.ey, H.zc, H.top, H.k; G = Grid([-.17, ey - .06, zc - .19], [.17, top + .09, zc + .19], .0036); g = G.points(); F = gaussian_filter(H.far(g).reshape(G.n), 3.4).ravel(); x, y, z = g.T; az = np.arctan2(x, z - zc); t = (y - ey) / (top - ey)
    side = np.sin(az) ** 2; e = .010 + full * smooth(-.25, .30, t) * (1 - .35 * smooth(.85, 1.35, t)) * (.72 + .28 * side + .22 * np.clip(-np.cos(az), 0, 1))
    c = np.where(z > zc, y - .42 * np.abs(x) * -1 - .10 * (z - zc), y + .42 * np.abs(x) + .05 * (zc - z)) + .012 * np.sign(x) * smooth(.0, .02, np.abs(x)); step = .021; u = c / step + .5 * (x < 0) + .30 * np.sin(az * 1.5 + seed) + .22 * np.sin(az * 5 + 40 * y); saw = u - np.floor(u); from paint import fbm; e = e + (.0062 * (saw ** .6 - .6) + .0030 * (fbm(np.stack([az * 1.5, c * 95, z * 3], 1), 1, 3, seed) - .5)) * smooth(1.25, .9, t) * smooth(-.35, -.1, t)
    plane = lambda p: p[:, 1] - ey - s * (np.interp(p[:, 2], [zc - .10, zc + .02, zc + .095], [-.034, -.012, .040]) + .010 * smooth(.055, 0, np.abs(p[:, 0])) * (p[:, 2] > zc)); near = smooth(.0, .034, plane(g)) ** .55          # at its lowest turn it is tied tight round the head: no hollow under the rim
    F = H.far(g) * (1 - near) + F * near; e = .0045 + (e - .0045) * near
    v, f = G.surface((F - e).reshape(G.n)); v, f, _ = biggest(v, f); A = np.zeros((len(v), 7)); A[:, 4:] = v; v, f, A = clip(v, f, A, plane(v)); v, f, A = biggest(v, f, A); v, f = even(v, f, .0040); f = facing_out(v, f, [0, ey, zc]); A = np.zeros((len(v), 7)); A[:, 4:] = v; A[:, 0] = np.arctan2(v[:, 0], v[:, 2] - zc) * .1; A[:, 1] = plane(v)
    q = piece(v, f, A, on(len(v), ("head", 1.)), "turban", 6, ("wrap", dict(colour=colour, seed=seed, wound=True, **k)), plane=plane, over=H); note(q); [lip(q, r, .0040, .020) for r in q["rims"][:1]]; return [still(q)]


def scarf(w, P, colour=(.30, .07, .06), second=None, thick=.021, turns=2, ends=(.34, .27), wide=.13, seed=1, **k):
    """wound round the neck over the collar, its ends hang over the breast"""
    from paint import fbm
    c = Cloth(w, P); H = Head(w, [p for p in P if p["part"] in (2, 3) and p["kind"] not in ("plain", "lining", "sill")]); J = w.P.J; T, nz = J["neck"][1], J["neck"][2]; G = Grid([-.17, T - .09, nz - .17], [.17, T + .11, nz + .20], .0044); g = G.points(); F = np.full(len(g), .1); rg = np.random.default_rng(seed); body_ = H.far(g)
    for i in range(turns):
        a = np.linspace(-np.pi, np.pi, 121); lift = .020 - .030 * i / max(1, turns - 1) if turns > 1 else 0; y = T + .030 + lift + (.012 if i == 0 else -.010) * np.cos(a) * -1 + .006 * np.sin(2 * a + rg.uniform(0, 6)) - .018 * np.cos(a) ** 5 * (i + 1) / turns; d = np.stack([np.sin(a), 0 * a, np.cos(a)], 1); p = np.array([0, 0, nz]) + d * .05; p[:, 1] = y
        for _ in range(40): p = p + d * np.clip(thick * .72 - H.far(p), -.004, .006)[:, None]          # as far out as neck and collar let it
        p[:, [0, 2]] = np.stack([gaussian_filter1d(p[:, q], 6, mode="wrap") for q in (0, 2)], 1); t_, j = cKDTree(p).query(g, workers=8); r = thick * (1 + .16 * np.sin(3 * a + rg.uniform(0, 6)) + .10 * np.sin(7 * a + rg.uniform(0, 6))); dy = g[:, 1] - p[j, 1]; rad = ((g - p[j]) * d[j]).sum(1); ang = np.arctan2(dy, rad); fold = .0042 * np.sin(4 * ang + 2.2 * np.sin(2 * a[j] + i) + 3 * a[j]) + .0030 * np.sin(7 * ang - 4 * a[j] + i * 2); q = np.hypot(dy / 1.18, rad / .92) - r[j] - fold; F = smin(F, q, .006)
    F = np.maximum(F, -(body_ + .004)); v, f = G.surface(F.reshape(G.n)); v, f, _ = biggest(v, f); v, f = even(v, f, .0050); f = f if (normals(v, f) * (v - np.array([0, T + .02, nz]) * 1)).sum() > 0 else f[:, ::-1]; A = np.zeros((len(v), 7)); A[:, 4:] = v; A[:, 0] = np.arctan2(v[:, 0], v[:, 2] - nz) * .12; A[:, 1] = v[:, 1] - T; W = carriedby(w, v, H); paint = dict(colour=colour, second=second, seed=seed, wool=True, **k); out = [still(piece(v, f, A, W, "scarf", 6, ("wrap", paint)))]
    S = []
    for sg, L in zip((-1, 1), ends):
        if L <= 0: continue
        n = 34; t = np.linspace(0, 1, n); x = sg * (.020 + .030 * smooth(0, .5, t)) + .006 * np.sin(t * 5 + seed); y = T - .012 - L * t; p = np.stack([x, y, np.full(n, J["chest"][2] + .16)], 1); q = c.x; m = (np.abs(q[:, 0]) < .10) & (q[:, 2] > J["chest"][2]); tr = cKDTree(q[m][:, :2]); di, ii = tr.query(p[:, :2], 24); front = np.where(di < .03, q[m][ii][:, :, 2], -9).max(1); front = np.where(front < -1, np.nan, front); front = np.interp(np.arange(n), np.flatnonzero(~np.isnan(front)), front[~np.isnan(front)]); front = np.maximum.accumulate(front[::-1])[::-1] * .25 + front * .75; p[:, 2] = gaussian_filter1d(front, 2.5, mode="nearest") + .012 + .012 * smooth(.12, 0, t) + (.010 if sg > 0 else 0) * smooth(.4, 0, t)
        nn = np.tile([0, 0, 1.], (n, 1)); tw = .22 * np.sin(t * 4 + seed + sg); nn = norm(nn + np.stack([tw, 0 * t, 0 * t], 1)); j = c.t.query(p, 8)[1]; Wb = c.W[j].mean(1); u = smooth(0, .22, t); S.append(folded(p, nn, wide * (.42 + .58 * u), .0085, Wb, seed + sg))
    if S: X, f, W, A = (lambda q: (np.vstack([a[0] for a in q]), np.vstack([a[1] + sum(len(b[0]) for b in q[:i]) for i, a in enumerate(q)]), np.vstack([a[2] for a in q]), np.vstack([a[3] for a in q])))(S); out.append(still(piece(X, f, A, W, "scarfend", 6, ("wrap", paint | dict(end=True)), sheet=[(sum(len(b[0]) for b in S[:i]), *a[4], ((11, 9), (4, 3), (2, 2))) for i, a in enumerate(S)])))
    return out


def closed(n, k):
    """triangles of a flat tube of n rings with k corners on either side"""
    m = 2 * k; i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij"); j2 = (j + 1) % m; q = lambda a, c: (a * m + c).ravel(); e = (n - 1) * m
    return np.vstack([np.stack([q(i, j), q(i, j2), q(i + 1, j)], 1), np.stack([q(i, j2), q(i + 1, j2), q(i + 1, j)], 1), [(e + a, e + a + 1, e + m - 1 - a) for a in range(k - 1)], [(e + a + 1, e + m - 2 - a, e + m - 1 - a) for a in range(k - 1)]])


def coarser(p, form):
    """a sheet as a form shows it: fewer rings, fewer corners. An ordinary reduction would let its two sides fall into each other"""
    V, F, at = [], [], 0
    for o, n, k, turned, rings in p["sheet"]: a, b = rings[form]; i, j = np.round(np.linspace(0, n - 1, a)).astype(int), np.round(np.linspace(0, k - 1, b)).astype(int); v = p["x"][o + (i[:, None] * 2 * k + np.r_[j, k + j][None]).ravel()]; f = closed(a, b); V.append(v); F.append((f[:, ::-1] if turned else f) + at); at += len(v)
    return np.vstack(V), np.vstack(F)


def folded(P, n, wide, thick, W, seed=0, k=21):
    """a hanging piece of cloth with lengthwise folds: two sides, closed at its edges"""
    t = norm(np.gradient(P, axis=0)); b = norm(np.cross(t, n)); n = np.cross(b, t); wide = np.broadcast_to(np.asarray(wide, float), (len(P),)); s = np.linspace(-1, 1, k); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; X = []; A = []
    for side in (1, -1):
        h = .0046 * np.sin(s[None] * 6.5 + seed + 1.2 * np.sin(l[:, None] * 9 + seed)) + .0018 * np.sin(s[None] * 12 + 2 * seed - l[:, None] * 7); u = s if side > 0 else s[::-1]; h = h if side > 0 else h[:, ::-1]; X.append(P[:, None] + b[:, None] * (u[None, :, None] * wide[:, None, None] / 2 * (.92 + .02 * np.sin(l * 30))[:, None, None]) + n[:, None] * (h + side * thick / 2 * np.sqrt(np.maximum(1 - u[None] ** 6, 0)))[..., None]); a = np.zeros(X[-1].shape[:2] + (7,)); a[..., 0] = u[None] * wide[:, None] / 2; a[..., 1] = -l[:, None]; A.append(a)
    X = np.concatenate(X, 1); A = np.concatenate(A, 1); m = 2 * k; f = closed(len(P), k); X = X.reshape(-1, 3); A = A.reshape(-1, 7); A[:, 4:] = X; g = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]); mid = np.repeat(P, m, 0)
    turned = (normals(X, f) * (X - mid)).sum() < 0; return X, f[:, ::-1] if turned else f, np.repeat(W, m, 0), A, (len(P), k, turned)


def tie(w, P, colour=(.12, .02, .03), second=None, stripe=.018, low=None, seed=1, **k):
    """on the shirt, from the collar to the belt"""
    c = Cloth(w, [p for p in P if p["part"] == 2]); J = w.P.J; T = J["neck"][1]; m = (np.abs(c.x[:, 0]) < .03) & (c.x[:, 2] > J["chest"][2]) & (c.W[:, [BI["uarmL"], BI["uarmR"]]].sum(1) < .3); X = c.x[m]; y0 = T - .040; y1 = low or J["spine"][1] - .06; n = 40; t = np.linspace(0, 1, n); y = y0 + (y1 - y0) * t; z = np.array([X[np.abs(X[:, 1] - b) < .012][:, 2].max() if (np.abs(X[:, 1] - b) < .012).any() else np.nan for b in y]); z = np.interp(y[::-1], y[~np.isnan(z)][::-1], z[~np.isnan(z)][::-1])[::-1]; z = gaussian_filter1d(z, 2.0, mode="nearest") + .0045 + .004 * smooth(.10, .0, t); p = np.stack([.003 * np.sin(t * 3 + seed), y, z], 1); j = c.t.query(p, 8)[1]; W = c.W[j].mean(1); wide = np.interp(t, [0, .06, .85, .93, 1], [.034, .036, .082, .080, .004]); X1, f, W1, A, net = folded(p, np.tile([0, 0, 1.], (n, 1)), wide, .0050, W, seed, k=11); X1[:, 2] = p[np.repeat(np.arange(n), 22), 2] + (X1[:, 2] - p[np.repeat(np.arange(n), 22), 2]) * .55
    kn = p[0] + [0, .010, .006]; G = Grid([-.035, -.03, -.022], [.035, .03, .022], .0030); g = G.points(); q = g.copy(); q[:, 0] /= 1 + .32 * smooth(-.018, .018, g[:, 1]); F = np.linalg.norm(np.maximum(np.abs(q) - [.0125, .0125, .0055], 0), axis=1) - .0062; v, fk = G.surface(F.reshape(G.n)); fk = facing_out(v, fk, v.mean(0)); Ak = np.zeros((len(v), 7)); Ak[:, 0], Ak[:, 1], Ak[:, 4:] = v[:, 0], v[:, 1] + .02, v + kn; r = dict(colour=colour, second=second, stripe=stripe, silk=True, **k); return [still(piece(X1, f, A, W1, "tie", 6, ("wrap", r), sheet=[(0, *net, ((12, 5), (4, 2), (2, 2)))])), still(piece(v + kn, fk, Ak, np.tile(W[0], (len(v), 1)), "knot", 6, ("wrap", r)))]


def belt(w, P, y=1.02, wide=.042, colour=(.24, .17, .10), over=3, buckle=(.05, .035, .022), pull=.012, **k):
    """round the coat; y: its height"""
    o = [p for p in P if p["part"] == over and p["kind"] not in ("plain", "lining", "sill")][-1]; arm = [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]
    for q in [p for p in P if p["part"] == over and len(p["x"]) > 900]:          # it draws the cloth together, which stands out in folds above and below
        x = q["x"]; k = (q["W"][:, arm].sum(1) < .3) * np.exp(-((x[:, 1] - y) / .045) ** 2) * pull; zc = (o["x"][:, 2].max() + o["x"][:, 2].min()) / 2; a = np.arctan2(x[:, 0], x[:, 2] - zc); far = np.abs(x[:, 1] - y) / .05; k = k * (1 + .35 * np.sin(a * 17 + 3 * np.sin(a * 3)) * smooth(.3, 1., far)); d = -norm(np.stack([x[:, 0], 0 * k, x[:, 2] - zc], 1)) * k[:, None]
        for b in {id(q[b]): b for b in ("x", "x0", "x1") if b in q}.values(): q[b] = q[b] + d[:len(q[b])]
        q["n"] = normals(q["x"], q["f"])
    m = (o["A"][:, 2] == 0) & (np.abs(o["x"][:, 1] - y) < wide * .62); X, W0 = o["x"][m], o["W"][m]; c = np.array([0, y, (X[:, 2].max() + X[:, 2].min()) / 2]); a = np.arctan2(X[:, 0], X[:, 2] - c[2]); r = np.hypot(X[:, 0], X[:, 2] - c[2]); N = 72; t = np.arange(N) / N * 2 * np.pi; R = []
    for b in t: q = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) < .14; R.append(np.percentile(r[q], 92) if q.sum() > 2 else np.nan)
    R = np.array(R); g = ~np.isnan(R); R = np.interp(t, t[g], R[g], period=2 * np.pi); R = gaussian_filter1d(R, 1.6, mode="wrap") + .0022; t, R = np.r_[t, t[0] + 2 * np.pi], np.r_[R, R[:1]]; n = np.stack([np.sin(t), 0 * t, np.cos(t)], 1); p = c + n * R[:, None]; p[:, 1] += .004 * np.sin(2 * t) - .004 * np.cos(t); j = cKDTree(X).query(p, 12)[1]; W = W0[j].mean(1); q = solid([band(p, n, wide, .0034, W)], "straps", 6); q["paint"] = ("bag", dict(colour=colour, trim=colour, strap=True)); out = [q]
    z = p[0]; S = []
    if buckle:
        for u, v_ in ((-1, 0), (1, 0), (0, -1), (0, 1)): h = np.array([.0032 if u else .028, .0032 if v_ else .028, .0030]); d = z + [u * .025, v_ * .025, .0055]; b = np.array([[x_, y_, z_] for x_ in (-1, 1) for y_ in (-1, 1) for z_ in (-1, 1)]) * h + d; f = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]); f = facing_out(b, f, b.mean(0)); S.append((b, f, np.tile(W[0], (8, 1))))
        b = solid(S, "plain", 8); b["paint"] = ("plain", dict(colour=buckle, rough=.4)); out.append(b)
    n_ = 12; t_ = np.linspace(0, 1, n_); e = np.stack([.040 + .022 * t_, y - .006 - .17 * t_, np.full(n_, z[2])], 1); j = cKDTree(o["x"][:, :2] + 9 * (o["x"][:, 2:] < c[2])).query(e[:, :2], 10)[1]; e[:, 2] = gaussian_filter1d(o["x"][j][:, :, 2].max(1), 1.5, mode="nearest") + .005; l = solid([band(e, np.tile([0, 0, 1.], (n_, 1)), wide * .95, .0034, o["W"][j].mean(1))], "straps", 6); l["paint"] = q["paint"]; out.append(l); return out          # its end hangs down


KIND = dict(headscarf=cowl, hoodup=lambda w, P, **k: cowl(w, P, hood=True, **k), turban=turban, scarf=scarf, tie=tie, belt=belt)
