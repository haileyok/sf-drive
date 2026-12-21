"""What people wear on their heads and carry: caps, beanies, hard hats, headphones, backpacks, small bags across the body. Pieces as in garments.py, all part 6: their colours are their own."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from extras import lip, note, solid, tube
from forms import Grid, biggest, clip, even, loops, smin, smooth
from hair import Head
from mh import BI, norm, normals

box = lambda p, h, r: np.linalg.norm(np.maximum(np.abs(p) - (np.array(h) - r), 0), axis=1) + np.minimum((np.abs(p) - (np.array(h) - r)).max(1), 0) - r


def on(n, *bones): W = np.zeros((n, 24)); [W.__setitem__((slice(None), BI[b]), k) for b, k in bones]; return W


def facing_out(v, f, c):
    n = normals(v, f); return f if (n * (v - c)).sum() > 0 else f[:, ::-1]


def hat(w, kind="cap", colour=(.05, .055, .07), **k):
    """grown from the skull: cap (panels and a peak), beanie (ribs, turned up), hard (a helmet of plastic)"""
    H = Head(w); ey, zc, top, s = H.ey, H.zc, H.top, H.k; G = Grid([-.15, ey - .07, zc - .17], [.15, top + .075, zc + .17], .0034); g = G.points(); F = gaussian_filter(H.far(g).reshape(G.n), 3.2 if kind == "cap" else 4.2 if kind == "hard" else 2.2).ravel(); up = smooth(ey + .04, top + .005, g[:, 1]); fr = smooth(zc - .02, zc + .08, g[:, 2])
    e = .0085 + up * (.003 + .006 * fr) if kind == "cap" else .024 + .010 * up if kind == "hard" else .0065 + up * (.007 + k.get("slouch", .018) * smooth(zc + .05, zc - .06, g[:, 2]))
    v, f = G.surface((F - e).reshape(G.n)); v, f, _ = biggest(v, f); a, b = dict(cap=(.052, .000), hard=(.056, .010), beanie=(.046, -.030))[kind]; plane = lambda p: p[:, 1] - ey - s * np.interp(p[:, 2], [zc - .09, zc + .095], [b, a]); A = np.zeros((len(v), 7)); A[:, 4:] = v; v, f, A = clip(v, f, A, plane(v)); v, f, A = biggest(v, f, A); q_ = dict(cap=.0052, hard=.007, beanie=.0040)[kind]; v, f = even(v, f, q_); f = facing_out(v, f, [0, ey, zc]); h = plane(v); A = np.zeros((len(v), 7)); A[:, 0] = np.arctan2(v[:, 0], v[:, 2] - zc - .01) * .09; A[:, 1] = h; A[:, 4:] = v; n = normals(v, f); hang_ = None
    if kind == "beanie":
        d = k.get("fold", .056); v = v + n * (.0042 * smooth(d + .003, d - .001, h) * (1 - .35 * smooth(.012, 0, h)) + .0016 * np.sin(A[:, 0] * 95 + 2) * smooth(d, d + .03, h))[:, None]
    if kind == "hard":
        x = np.abs(v[:, 0]); r = np.maximum(smooth(.011, .007, x), .7 * smooth(.010, .006, np.abs(x - .032))) * smooth(.03, .06, h); v = v + n * (.0045 * r)[:, None]
    q = dict(x=v, n=normals(v, f), f=f, A=A, W=on(len(v), ("head", 1.)), kind=kind, part=6, paint=("hat", dict(kind=kind, colour=colour, **k)), plane=plane, over=H); note(q); [lip(q, r, .0028 if kind == "cap" else .0045, .020) for r in q["rims"][:1]]; out = [q]
    if kind in ("cap", "hard"):                                                # the peak: a shell with two sides
        r = q["rims"][0]; p = v[r]; az = np.arctan2(p[:, 0], p[:, 2] - zc - .01); o = np.argsort(az); az, p = az[o], p[o]; hard = kind == "hard"; m = 73 if hard else 33; span = np.pi if hard else np.radians(62); u = np.linspace(-1, 1, m); root = np.stack([np.interp(u * span, np.r_[az[-3:] - 2 * np.pi, az, az[:3] + 2 * np.pi], np.r_[p[-3:, c], p[:, c], p[:3, c]]) for c in range(3)], 1); L = .066 * np.maximum(1 - np.abs(u) ** 2.5, 0) ** .72 + .001 if not hard else .012 + .034 * np.exp(-(u * 180 / 46) ** 4); d = norm(np.stack([np.sin(u * span) * (.42 if not hard else 1), 0 * u, np.cos(u * span) * (1 if not hard else 1) + (.35 if not hard else 0)], 1)); t = np.linspace(0, 1, 8); P = root[None] + d[None] * (L[None, :, None] * t[:, None, None]); P[..., 1] += -.004 * t[:, None] - (.024 * u ** 2 * (L / .066) * t[:, None] if not hard else .003 * t[:, None]) + (0 if hard else -.012 * t[:, None] ** 2); th = .0026; X = np.vstack([P.reshape(-1, 3), P[::-1].reshape(-1, 3) - [0, th, 0]]); R = 16; f = np.array([t_ for a_ in range(R - 1) for b_ in range(m - 1) for t_ in ((a_ * m + b_, a_ * m + b_ + 1, a_ * m + m + b_), (a_ * m + b_ + 1, a_ * m + m + b_ + 1, a_ * m + m + b_))]); n = normals(X, f)
        if n[:len(X) // 2, 1].sum() < 0: f = f[:, ::-1]; n = -n
        B = np.zeros((len(X), 7)); B[:, 0] = np.tile(u, R); B[:, 1] = np.r_[np.repeat(t, m) * np.tile(L, 8), np.repeat(t[::-1], m) * np.tile(L, 8)]; B[:, 2] = 1; B[:, 3] = np.r_[np.repeat(t, m), np.repeat(t[::-1], m)]; B[:, 4:] = X; out.append(dict(x=X, n=n, f=f, A=B, W=on(len(X), ("head", 1.)), kind="peak", part=6, paint=("hat", dict(kind=kind, colour=k.get("peak", colour)))))
    for o in out: o |= dict(x0=o["x"], n0=o["n"], x1=o["x"], n1=o["n"])
    return out


def pressed(h, g, hats, line=.003):
    """hair and loose strands under a hat: what would come through goes below it"""
    q = hats[0]; o = np.flatnonzero(q["A"][:, 2] == 0); t = cKDTree(q["x"][o])
    def push(x): d, i = t.query(x, workers=8); i = o[i]; a = ((x - q["x"][i]) * q["n"][i]).sum(1); m = np.maximum(a + .0065, 0) * smooth(line - .004, line + .006, q["A"][i, 1]) * (d < .10); return x - q["n"][i] * m[:, None], m
    def close(x, H=q["over"]): r = -q["plane"](x); d = H.far(x); u = x - np.array([0, 0, H.zc]); u[:, 1] = 0; return x - norm(u) * (np.maximum(d - .009 - .42 * np.maximum(r, 0), 0) * smooth(-.034, -.004, r) * smooth(.10, .05, r))[:, None]      # just below the rim it lies close; towards the middle of the head, for the skin's own direction is a mess at the ears
    brow = lambda x: (x[:, 2] > q["over"].zc + .062) & (x[:, 1] > q["over"].ey + .026) & any(b.get("kind") == "peak" for b in hats)          # nor does any come out between the crown of a cap and its peak
    def bare(x, f): i = o[t.query(x, workers=8)[1]]; up = q["A"][i, 1] - line - .009 * smooth(q["over"].zc + .055, q["over"].zc + .035, x[:, 2]); return f[~((up > 0) | brow(x))[f].all(1)]          # what lies deep below the hat goes: coarse triangles of it would come through, at the forehead most of all
    h["f"] = bare(h["x"], h["f"]); h["x"] = close(push(h["x"])[0]); h["n"] = normals(h["x"], h["f"])
    if "cloud" in h: c, f = h["cloud"]; h["cloud"] = (close(push(c)[0]), bare(c, f))
    if g:
        m = push(g["x"])[1]; bad = np.unique(g["strip"][(m > .001) | brow(g["x"])]); k = ~np.isin(g["strip"], bad); new = np.cumsum(k) - 1; f = g["f"][k[g["f"]].all(1)]
        if k.sum() < 12: return None
        g["f"] = new[f]; g["strip"] = np.unique(g["strip"][k], return_inverse=True)[1]
        g["x"] = close(g["x"])
        for a in ("x", "n", "A", "W", "x0", "n0", "x1", "n1", "sort"): g[a] = g[a][k]
    return g


def headphones(w, h=None, colour=(.03, .03, .033)):
    """a band over the head and a cushion on each ear"""
    H = Head(w); W = on(1, ("head", 1.))[0]; z = H.zc - .004; y0 = H.ey - .012; half = H.xe + .006; q = h["x"][(np.abs(h["x"][:, 2] - z) < .012) & (np.abs(h["x"][:, 0]) < .03)][:, 1] if h else np.zeros(1); q = q[q > q.max() - .02]; hi = max(H.top, np.median(q) - .002 if h and h.get("style") in ("curly", "afro") else q.max()) + .006; a = np.linspace(np.radians(-6), np.radians(186), 41); P = np.stack([(half + .012) * np.cos(a), 0 * a, np.full(41, z)], 1); P[:, 1] = y0 + (hi - y0) * np.where(np.sin(a) > 0, np.abs(np.sin(a)) ** .85, np.sin(a) * .3); parts = [tube(P, .0062, W, k=8, flat=1.0)]
    for sg in (-1, 1):
        q = np.linspace(0, 2 * np.pi, 25)[:-1]; pr = [(0, .034), (.006, .037), (.014, .036), (.020, .031), (.024, .020), (.025, 0)]; X = np.vstack([np.stack([np.full(24, sg * (half - .008 + o)), y0 + 1.12 * r * np.sin(q), z + r * np.cos(q)], 1) for o, r in pr]); f = np.array([t for i in range(len(pr) - 1) for j in range(24) for t in ((i * 24 + j, i * 24 + (j + 1) % 24, i * 24 + 24 + j), (i * 24 + (j + 1) % 24, i * 24 + 24 + (j + 1) % 24, i * 24 + 24 + j))]); parts.append((X, facing_out(X, f, [sg * half, y0, z]), np.tile(W, (len(X), 1))))
    b = solid(parts, "phones", 6); b["paint"] = ("plain", dict(colour=colour, rough=.42)); return [b]


def band(P, n, wide, thick, W):
    """a strap along the places P, lying on what has the normals n"""
    t = norm(np.gradient(P, axis=0)); b = norm(np.cross(t, n)); wide, thick = (np.broadcast_to(np.asarray(a, float), (len(P),)) for a in (wide, thick)); sec = ((-.5, 0), (-.5, .75), (-.36, 1), (.36, 1), (.5, .75), (.5, 0)); X = np.stack([P + b * (a * wide)[:, None] + n * (c * thick)[:, None] for a, c in sec], 1).reshape(-1, 3); k = len(sec); f = np.array([q for i in range(len(P) - 1) for j in range(k - 1) for q in ((i * k + j, i * k + j + 1, i * k + k + j), (i * k + j + 1, i * k + k + j + 1, i * k + k + j))]); m = normals(X, f)
    if (m * np.repeat(n, k, 0)).sum() < 0: f = f[:, ::-1]
    return X, f, np.repeat(W, k, 0)


class Cloth:
    """what the trunk wears outside, as places to lie on"""
    def __init__(s, w, P):
        o = [p for p in P if p["part"] in (2, 3, 4) and p["kind"] not in ("plain", "lining", "sill")]; x, n, W = (np.vstack([p[a][(p["A"][:, 2] == 0) | (p["A"][:, 2] == 3) | (p["A"][:, 2] == 4)] for p in o]) for a in ("x", "n", "W")); s.x, s.n, s.W = x, n, W; s.t = cKDTree(x)

    def out(s, p, off):
        d, i = s.t.query(p, 32, workers=8); m = s.n[i]; n = norm(m.mean(1)); n = norm((m * ((m * n[:, None]).sum(-1) > .3)[..., None]).sum(1)); g = ((p[:, None] - s.x[i]) * m).sum(-1); near = (d < d[:, :1] + .008) & ((m * n[:, None]).sum(-1) > .4) & (np.arange(32) < 12); g = np.where(near, g, 9).min(1); return p + n * (np.clip(off - g, 0, .08) * ((d[:, 0] < .02) | (((p - s.x[i[:, 0]]) * n).sum(1) < 0)))[:, None], n          # what is folded over there and looks another way doesn't count

    def taut(s, C, off, m=70, hold=.06, rounds=160):
        """a strap through the places C: pulled tight, outside of the cloth"""
        P = np.array(C, float); C0 = P.copy(); d0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C0, axis=0), axis=1))]; d0 /= d0[-1]
        for m_ in [q for q in (16, 32) if q < m] + [m] * 2:                         # long pulls first
          d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; P = np.stack([np.interp(np.linspace(0, d[-1], m_), d, P[:, k]) for k in range(3)], 1); P0 = np.interp(np.linspace(0, 1, m_), d0, C0[:, 0])[:, None]
          for _ in range(rounds): P[1:-1] += .45 * ((P[2:] + P[:-2]) / 2 - P[1:-1]); P[1:-1, 0] += hold * (P0[1:-1, 0] - P[1:-1, 0]); P[1:-1], _ = s.out(P[1:-1], off)
        n = s.out(P, off)[1]
        for _ in range(6): n = norm(n + np.r_[n[1:], n[-1:]] + np.r_[n[:1], n[:-1]])
        j = s.t.query(P, 6)[1]; return P, n, s.W[j].mean(1)


def shell(G, F, h): v, f = G.surface(F.reshape(G.n)); v, f, _ = biggest(v, f); v, f = even(v, f, h); return v, facing_out(v, f, v.mean(0))


def backpack(w, P, colour=(.04, .045, .055), trim=(.02, .02, .022), wide=.29, high=.43, deep=.14, lower=0., seed=1, **k):
    from paint import fbm
    c = Cloth(w, P); J = w.J; yt = J["neck"][1] - .025 - lower; X = c.x; back = X[(np.abs(X[:, 0]) < .11) & (X[:, 1] < yt) & (X[:, 1] > yt - high)]; bins = np.linspace(yt - high, yt, 9); zb = np.median([back[(back[:, 1] >= a) & (back[:, 1] < b)][:, 2].min() for a, b in zip(bins[:-1], bins[1:])]) + .006; o = np.array([0, yt - high / 2, zb - deep / 2]); G = Grid(o - [wide / 2 + .03, high / 2 + .03, deep / 2 + .07], o + [wide / 2 + .03, high / 2 + .03, deep / 2 + .03], .0058); g = G.points(); p = g - o; t = p[:, 1] / high; s = np.stack([p[:, 0] / (1 - .16 * smooth(-.1, .5, t)), p[:, 1], (p[:, 2] - deep / 2) / (1 - .30 * smooth(-.15, .5, t)) + deep / 2], 1); F = box(s, (wide / 2, high / 2, deep / 2), .050); pk = p - [0, -high * .19, -deep / 2 - .004]; F = smin(F, box(pk, (wide * .40, high * .25, .030), .024), .012); F = F + .010 * (fbm(g, 11, 2, seed) - .5) - .010 * smooth(.0, -.4, t) * (np.abs(p[:, 2]) < deep) * 0; v, f = shell(G, F, .0085); A = np.zeros((len(v), 7)); A[:, 4:] = v - o; bag = dict(x=v, n=normals(v, f), f=f, A=A, W=on(len(v), ("bag", .8), ("chest", .2)), kind="pack", part=6, size=(wide, high, deep), paint=("bag", dict(colour=colour, trim=trim, **k)))
    S = []; ys = J["uarmL"][1] + .05
    for sg in (-1, 1):
        zf = J["chest"][2] + .11; C = [(sg * .062, yt - .035, zb + .004), (sg * .078, yt + .01, zb + .03), (sg * .092, ys + .05, J["neck"][2] + .01), (sg * .104, ys - .06, zf + .03), (sg * .118, ys - .20, zf + .03), (sg * .168, ys - .30, J["spine"][2] + .02), (sg * .150, yt - high + .10, zb + .02), (sg * .120, yt - high + .055, zb - .012)]; Q, n, W = c.taut(C, .0025); u = np.linspace(0, 1, len(Q)); pad = smooth(.60, .52, u); e = np.maximum(smooth(.06, .0, u), smooth(.90, 1., u))[:, None]; W = W * (1 - e) + on(1, ("bag", .8), ("chest", .2)) * e; S.append(band(Q, n, .023 + .032 * pad * smooth(0, .05, u), .0025 + .0055 * pad, W))
    b = solid(S, "straps", 6); b["paint"] = ("bag", dict(colour=trim, trim=trim, strap=True)); l = np.linspace(-1, 1, 11); loop = np.stack([.030 * l, yt - .006 + .026 * np.sqrt(np.maximum(1 - l ** 4, 0)), np.full(11, zb - .020)], 1); r = solid([tube(loop, .0045, on(1, ("bag", .8), ("chest", .2))[0], k=5)], "plain", 6); r["paint"] = ("plain", dict(colour=trim, rough=.8)); return [bag, b, r]


def crossbody(w, P, side=-1, at=34, y=.985, wide=.23, high=.165, deep=.062, colour=(.10, .045, .022), trim=None, strap=.026, seed=2, out=.100, **k):
    """a small bag at the hip, its strap over the other shoulder. at: how far round from the front, in degrees; out: how far from the middle the strap lies on the shoulder"""
    from paint import fbm
    c = Cloth(w, P); J = w.J; a = np.radians(at) * side; d = np.array([np.sin(a), 0, np.cos(a)]); r = np.array([np.cos(a), 0, -np.sin(a)]); o0 = np.array([0, y, J["hips"][2]]); q = c.x - o0; m = (np.abs(q[:, 1]) < high * .5) & (np.abs(q @ r) < wide * .42); far = np.percentile(q[m] @ d, 92); o = o0 + d * (far + deep / 2 + .001); R = np.stack([r, [0, 1, 0], d], 1); G = Grid([-.2] * 3, [.2] * 3, .0052); g = G.points(); s = g.copy(); s[:, 0] /= 1 + .06 * smooth(.08, -.08, g[:, 1]); F = box(s, (wide / 2, high / 2, deep / 2), .024); fl = box(g - [0, high * .20, deep / 2 + .002], (wide / 2 + .002, high * .32, .008), .007); F = smin(F, fl, .006) + .006 * (fbm(g + 3, 16, 2, seed) - .5); v, f = shell(G, F, .0062); A = np.zeros((len(v), 7)); A[:, 4:] = v; x = v @ R.T + o; f = facing_out(x, f, x.mean(0)); hw = ("hips", .85), ("thigh" + ("L" if side < 0 else "R"), .15); trim = trim or tuple(np.array(colour) * .8); bag = dict(x=x, n=normals(x, f), f=f, A=A, W=on(len(x), *hw), kind="purse", part=6, size=(wide, high, deep), paint=("bag", dict(colour=colour, trim=trim, flap=True, **k)))
    e1, e2 = o + R @ [-.98 * wide / 2 * side, high * .42, 0], o + R @ [.98 * wide / 2 * side, high * .42, 0]; ys = J["uarmL"][1] + .06; zf, zb = J["chest"][2] + .15, J["chest"][2] - .13; C = [e1, (.02 * -side, J["chest"][1] + .02, zf), ((out - .006) * -side, ys + .0, J["neck"][2] + .045), (out * -side, ys + .02, J["neck"][2] - .02), (.03 * -side, J["chest"][1] + .04, zb), (.12 * side, y + .16, J["hips"][2] - .10), e2]; Q, n, W = c.taut(C, .0025, m=110, hold=.03); u = np.linspace(0, 1, len(Q)); e = np.maximum(smooth(.05, 0, u), smooth(.95, 1, u))[:, None]; W = W * (1 - e) + on(1, *hw) * e; b = solid([band(Q, n, strap, .0032, W)], "straps", 6); b["paint"] = ("bag", dict(colour=trim, trim=trim, strap=True, **{a: k[a] for a in ("leather",) if a in k})); return [bag, b]


def grip(w, S):
    """a hand at rest: where it is, and three directions: up when something is held upright in it, where the fingers point, where the palm looks"""
    J, d = w.P.J, -1 if S == "L" else 1; o = J["hand" + S]; f = norm(J[f"finger3-1.{S}"] - o); s = norm(np.cross(J[f"finger2-1.{S}"] - o, J[f"finger5-1.{S}"] - o)); s = s * -np.sign(s[0]) * d; s = norm(s - f * (f @ s)); return o, np.cross(s, f) * d, f, s


def lathe(R, H, k=14):
    """a round thing: radii at heights, along y"""
    a = 2 * np.pi * np.arange(k) / k; V = np.vstack([np.stack([r * np.cos(a), np.full(k, h), r * np.sin(a)], 1) for r, h in zip(R, H)] + [[[0, H[0], 0], [0, H[-1], 0]]]); n = len(R); i = np.arange(k); j = (i + 1) % k; F = [q for m in range(n - 1) for q in (np.stack([m * k + i, m * k + k + i, m * k + j], 1), np.stack([m * k + j, m * k + k + i, m * k + k + j], 1))] + [np.stack([np.full(k, n * k), i, j], 1), np.stack([np.full(k, n * k + 1), (n - 1) * k + j, (n - 1) * k + i], 1)]; return V, np.vstack(F)


def cup(w, P, side="R", colour=(.56, .54, .50), sleeve=(.30, .19, .10), lid=(.025, .022, .020), **k):
    """coffee to go; the hand holds it upright in the clips with `cup` in their name"""
    o, u, f, s = grip(w, side); R = np.stack([f, u, s], 1); c = o + f * .088 + s * .046 - u * .012; S = []
    for r, h, col, ro in (((.028, .0385), (-.058, .050), colour, .55), ((.0322, .0384), (-.026, .030), sleeve, .9), ((.0412, .0418, .0385, .037), (.048, .055, .057, .066), lid, .35)): V, F = lathe(r, h); b = solid([(V @ R.T + c, F if np.linalg.det(R) > 0 else F[:, ::-1], on(len(V), ("hand" + side, 1)))], "held", 6); b["paint"] = ("plain", dict(colour=col, rough=ro)); S.append(b)
    return S


def phone(w, P, side="R", colour=(.018, .018, .020), **k):
    """in the hand of the clips with `phone` in their name"""
    o, u, f, s = grip(w, side); R = np.stack([u, f, s], 1); G = Grid([-.045, -.085, -.012], [.045, .085, .012], .0045); v, q = G.surface(box(G.points(), (.0365, .076, .0045), .0042).reshape(G.n)); q = facing_out(v, q, v.mean(0)); c = o + f * .100 + s * .030 - u * .004; x = v @ R.T + c; q = facing_out(x, q, x.mean(0)); b = solid([(x, q, on(len(x), ("hand" + side, 1)))], "held", 8); b["paint"] = ("plain", dict(colour=colour, rough=.22)); return [b]


def carrier(w, P, side="L", cloth=False, colour=(.36, .225, .12), wide=.27, high=.33, deep=.13, drop=.13, seed=3, **k):
    """a paper bag or a cloth bag that hangs from a hand: its handles go through the fingers"""
    from paint import fbm
    o, u, f, s = grip(w, side); h = o + f * .088 + s * .022; W = on(1, ("hand" + side, 1))[0]; soft = cloth; colour = (.42, .38, .30) if cloth and colour == (.36, .225, .12) else colour; c = h - [0, drop + high / 2, 0]; G = Grid([-deep / 2 - .05, -high / 2 - .04, -wide / 2 - .05], [deep / 2 + .05, high / 2 + .04, wide / 2 + .05], .0065); g = G.points(); q = g.copy(); t = q[:, 1] / high
    if soft: q[:, 0] /= .55 + .75 * smooth(.45, -.35, t); q[:, 2] /= 1 - .06 * smooth(.0, .5, t)
    else: q[:, 0] /= 1 - .22 * smooth(-.1, .5, t)
    F = box(q, (deep / 2, high / 2, wide / 2), .030 if soft else .009) + (.016 if soft else .007) * (fbm(g + 5, 13 if soft else 24, 2, seed) - .5); v, fc = shell(G, F, .0085 if soft else .0075); A = np.zeros((len(v), 7)); A[:, 4:] = v; x = v + c; b = dict(x=x, n=normals(x, fc), f=fc, A=A, W=np.tile(W, (len(x), 1)), kind="purse", part=6, size=(wide, high, deep), paint=("sack", dict(colour=colour, paper=not soft))); S = []
    for sg in (-1, 1): l = np.linspace(-1, 1, 11); z = np.abs(l) ** 1.6 * np.sign(l) * wide * .26; y = h[1] + .004 - (h[1] - c[1] - high / 2 + .012) * np.abs(l) ** 1.7; S.append(tube(np.stack([h[0] + sg * (deep * .36 * np.abs(l) ** 1.5 + .004), y, h[2] + z], 1), .0034 if not soft else .0060, W, k=4, flat=1. if not soft else .45))
    r = solid(S, "straps", 6); r["paint"] = ("plain", dict(colour=tuple(np.array(colour) * (.85 if soft else 1.0)), rough=.9)); return [b, r]


KIND = dict(cup=cup, phone=phone, carrier=carrier, cap=hat, beanie=hat, hard=hat, backpack=backpack, crossbody=crossbody, headphones=headphones)
