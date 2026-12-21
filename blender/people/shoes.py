"""Shoes on a last: the foot says how long, wide and high, the last what a shoe looks like: a straight inner side, a rounded or a slender toe, walls that stand on the sole. All in the resting pose; the foot sits a little higher in them than bare, so the ground stays at y = 0.
Columns of A as in garments.py; where: 0 upper, 1 sole, 2 laces, 8 the edge turned in; column 3: how far above the seam between upper and sole"""
import copy
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from forms import Grid, biggest, clip, closing, even, smin, smooth
from mh import BI, norm, normals

# sole, toe: thickness under heel and ball; plate: thickness of a thin sole with a heel under it (None: one block of rubber); wide: how far the sole stands out; soft: how round its edges are; top: height of the opening behind, at the side, in front;
# long: more length than the foot; blunt: 3 a round toe, 1.7 a slender one; box: height of the toe; spring: how far the tip is off the ground
KINDS = dict(
    sneaker=dict(sole=.026, toe=.021, plate=None, wide=.0016, soft=.0035, top=(.090, .070, .108), long=.013, blunt=2.9, box=.037, spring=.005, ease=.0050, laces=6, tongue=.022, pad=.0028),
    runner=dict(sole=.037, toe=.024, plate=None, wide=.0050, soft=.0075, top=(.100, .078, .114), long=.018, blunt=2.4, box=.037, spring=.015, ease=.0050, laces=6, tongue=.022, pad=.0036),
    canvas=dict(sole=.024, toe=.022, plate=None, wide=.0012, soft=.0025, top=(.150, .148, .166), long=.012, blunt=2.8, box=.034, spring=.004, ease=.0042, laces=8, tongue=.014, pad=0.),
    boot=dict(sole=.038, toe=.020, plate=.014, wide=.0045, soft=.0025, top=(.172, .166, .184), long=.019, blunt=2.6, box=.043, spring=.009, ease=.0070, laces=8, tongue=.010, pad=.0024),
    chelsea=dict(sole=.032, toe=.011, plate=.0085, wide=.0022, soft=.0018, top=(.168, .160, .168), long=.022, blunt=2.1, box=.036, spring=.007, ease=.0058, laces=0, tongue=0., pad=0.),
    dress=dict(sole=.030, toe=.0095, plate=.0070, wide=.0032, soft=.0014, top=(.080, .060, .094), long=.031, blunt=1.85, box=.032, spring=.008, ease=.0040, laces=4, tongue=.008, pad=0.),
    loafer=dict(sole=.025, toe=.0090, plate=.0070, wide=.0026, soft=.0015, top=(.078, .056, .066), long=.021, blunt=2.1, box=.033, spring=.007, ease=.0036, laces=0, tongue=.010, pad=0.),
)


def last(k, p, m, h=.0026):
    """the form of the shoe round the foot p (local places); m: the side of the big toe. Gives the grid, the field of upper and foot, that of the sole, the line where they meet"""
    lo, hi = p.min(0) - .05, p.max(0) + .05; lo[1], hi[1] = -.030, k["top"][2] + k["tongue"] + .035; G = Grid(lo, hi, h); X, Y, Z = np.meshgrid(*G.ax, indexing="ij"); z = G.ax[2]; zh, zt = p[p[:, 1] < .10][:, 2].min(), p[:, 2].max(); zb = zh + .70 * (zt - zh); ze = zt + k["long"]; z0 = zh - .0045; e = k["ease"]
    high = k["toe"] + (k["sole"] - k["toe"]) * smooth(zb - .02, zh + .045, z)
    # outline of the foot, station by station: inner and outer side
    low = p[p[:, 1] < .075]; I, O, C = (np.full(len(z), np.nan) for _ in range(3))
    for i, a in enumerate(z):
        q = low[np.abs(low[:, 2] - a) < .007]; t = p[(np.abs(p[:, 2] - a) < .007) & (p[:, 2] > .03)]
        if len(q) > 5: I[i], O[i] = np.percentile(q[:, 0] * m, 98), np.percentile(q[:, 0] * m, 2)
        if len(t) > 5: C[i] = np.percentile(t[:, 1], 98)
    ok = ~np.isnan(I); i_, o_ = np.interp(z, z[ok], I[ok]), np.interp(z, z[ok], O[ok]); ok = ~np.isnan(C); c_ = np.interp(z, z[ok], C[ok]); a = smooth(zh + .03, zh + .05, z) * smooth(zb + .005, zb - .03, z); jh, jb = np.argmin(np.abs(z - zh - .035)), np.argmin(np.abs(z - zb)); line = lambda v, d: np.maximum(v, np.interp(z, [z[jh], z[jb]], [v[jh], v[jb]]) - d * np.sin(np.pi * np.clip((z - z[jh]) / (z[jb] - z[jh]), 0, 1)))
    i_ = np.where((z > z[jh]) & (z < z[jb]), line(i_, .0075), i_); o_ = -np.where((z > z[jh]) & (z < z[jb]), line(-o_, .0025), -o_); s = np.clip((z - zb) / (ze - zb), 0, 1.0); wb = (i_[jb] - o_[jb]) / 2 + e; cb = (i_[jb] + o_[jb]) / 2; g = np.maximum(1 - s ** k["blunt"], 0) ** (1 / 1.9)
    w, c = (i_ - o_) / 2 + e, (i_ + o_) / 2; tip = z > zb; w = np.where(tip, wb * g, w); c = np.where(tip, cb + (.007 if k["blunt"] < 2 else .0045) * smooth(0, 1, s), c)
    t = np.clip((zh + .034 - z) / (.034 + .0045), 0, 1); w0 = w[jh]; w = np.where(z < zh + .034, w0 * np.sqrt(np.maximum(1 - t ** 2.3, 0)), w); c = np.where(z < zh + .034, c[jh], c); w, c = gaussian_filter1d(w, 1.2), gaussian_filter1d(c, 3.) * m
    fit = (tip & (z < zt - .004) & ~np.isnan(I)); need = np.where(fit, np.maximum(i_ - c * m, c * m - o_) + e * .40, 0); w = np.maximum(w, gaussian_filter1d(need, 1.2) * smooth(zt - .014, zt - .024, z)); flat = np.where((z > z0) & (z < ze), w, 0)
    # the crest: over the toes the box, further back what the foot asks for, and behind the instep only a low wall: there the foot itself gives the form
    foot_ = c_ + e + .0015 - high; H = np.where(tip, np.maximum(foot_ * (z < zt - .012), k["box"] + (np.interp(zb, z, foot_) - k["box"]) * smooth(.62, .0, s)), foot_); H = np.where(z > zt - .03, H * np.maximum(1 - np.clip((z - zt + .03) / (ze - zt + .03), 0, 1) ** 3.2, 0.) ** .42, H); H = np.minimum(H, np.interp(z, [.035, .06], [.040, .2])); H = np.maximum(gaussian_filter1d(H, 1.6), .002)
    u = np.maximum(Y - high, 0) / H; r = (np.abs((X - c) / np.maximum(w, .0015)) ** 2.5 + u ** 2.15) ** (1 / 2.3); F = (r - 1) * np.clip(np.minimum(w, H), .006, .04); F = np.where((Z < z0) | (Z > ze), np.maximum(F, np.maximum(z0 - Z, Z - ze)), F)
    return G, gaussian_filter(F, 1.), c, flat, high, dict(zh=zh, zt=zt, zb=zb, ze=ze, z0=z0)


def sole_(k, G, c, flat, high, at):
    """the sole under the outline: a block of rubber, or a thin sole on a heel"""
    X, Y, Z = np.meshgrid(*G.ax, indexing="ij"); x, z = G.ax[0], G.ax[2]; h = z[1] - z[0]; on = np.abs(x[:, None] - c[None]) < flat[None]; up = 3; xf, zf = np.linspace(x[0], x[-1], (len(x) - 1) * up + 1), np.linspace(z[0], z[-1], (len(z) - 1) * up + 1); on = np.abs(xf[:, None] - np.interp(zf, z, c)[None]) < np.interp(zf, z, flat)[None]; D = np.where(on, -distance_transform_edt(on), distance_transform_edt(~on)) * h / up; D = gaussian_filter(D, 2.2)[::up, ::up]
    zh, ze, zb = at["zh"], at["ze"], at["zb"]; spring = k["spring"] * smooth(zb + .01, ze + .004, z) ** 1.6 + (.0035 if k["plate"] is None else .0) * smooth(zh + .022, zh - .006, z); breast = zh + .064; plate = k["plate"]; r = k["soft"]
    wide = k["wide"] + (.0045 * smooth(.030, .0, Y) * smooth(zb, zh, Z) if plate is None and k["soft"] > .005 else 0)
    def box(d, lo, hi, r): a, b = d + r, np.maximum(lo - Y, Y - hi) + r; return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    if plate is None:
        S = box(D[:, None, :] - wide, spring[None, None], np.maximum(high, spring + .012)[None, None] + .0015, r)
        if k["soft"] > .005: S = S + .0011 * np.exp(-((Y - high[None, None] * .52 - .002) / .0022) ** 2)          # a groove round the foam
        return S, D
    lo = np.maximum(high - plate, spring); S = box(D[:, None, :] - wide, lo[None, None], np.maximum(high, spring + plate)[None, None] + .0010, min(r, plate * .4)); heel = np.maximum(box(D[:, None, :] - wide * .4 + .0004 + .035 * np.maximum(high[None, None] - plate - Y, 0) * .4, 0 * lo[None, None], (high - plate + .002)[None, None], .0012), Z - breast - .10 * Y); return np.minimum(S, heel), D


def tube(c, n, a, b, m=6):
    """a lace along c, flat on the face with the normals n"""
    t = norm(np.gradient(c, axis=0)); s = norm(np.cross(n, t)); ring = [c + s * (np.cos(q) * a) + n * (np.sin(q) * b) for q in np.linspace(0, 2 * np.pi, m + 1)[:-1]]; q = np.stack(ring, 1).reshape(-1, 3); i, j = np.meshgrid(np.arange(len(c) - 1), np.arange(m), indexing="ij"); j2 = (j + 1) % m; o = lambda u, v: (u * m + v).ravel(); f = np.vstack([np.stack([o(i, j), o(i, j2), o(i + 1, j)], 1), np.stack([o(i, j2), o(i + 1, j2), o(i + 1, j)], 1)])
    if (normals(q, f) * (q - np.repeat(c, m, 0))).sum() < 0: f = f[:, ::-1]
    B = np.zeros((len(q), 7)); B[:, 0] = np.tile(np.arange(m), len(c)) / m * .015; B[:, 1] = np.repeat(np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))], m); B[:, 2] = 2; B[:, 3] = .02; B[:, 4:] = q; return q, f, B


def laces(k, kind, v, f, at):
    """straight across from eyelet to eyelet, slanting ones below them, and a bow"""
    n = normals(v, f); on = (n[:, 1] > .1) & (v[:, 2] > .0); T = cKDTree(v[on][:, [0, 2]]); V, N = v[on], n[on]; o = []; m = k["laces"]; flat = kind in ("sneaker", "runner", "canvas"); a, b = (.0030, .0011) if flat else (.0015, .0013); front, back = (.080, .052) if kind == "dress" else (at["zb"] - .022, .046)
    def lay(x, z, lift): d, j = T.query(np.stack([x, z], 1), 5); q = np.exp(-(d / .004) ** 2)[..., None] + 1e-9; nn = norm((N[j] * q).sum(1)); return np.stack([x, (V[j, 1:2] * q).sum(1)[:, 0] / q.sum(1)[:, 0], z], 1) + nn * np.broadcast_to(lift, len(x))[:, None], nn
    for i in range(m):
        t = i / max(m - 1, 1); z = front + (back - front) * t; half = .0125 + .0055 * t; u = np.linspace(-1, 1, 13); end = -.0035 * np.abs(u) ** 6
        if i < m - 1 and kind != "dress":
            for s in (-1, 1): c, nn = lay(u * half, z + (back - front) / (m - 1) * (u * s + 1) / 2, .0006 + end); o.append(tube(c, nn, a * .9, b))
        c, nn = lay(u * half, np.full(13, z), .0014 + end + .0008 * (1 - u ** 2)); o.append(tube(c, nn, a, b))
    z = back + .002
    for s, L, g in ((-1, .027, .35), (1, .025, .10)):                         # loops, and the ends of the lace
        t = np.linspace(0, 2 * np.pi, 25); c, nn = lay(s * (.002 + L * (1 - np.cos(t)) / 2), z + .0065 * np.sin(t) + g * L * (1 - np.cos(t)) / 2 * .5, .0022 + .0030 * (1 - np.cos(t)) / 2); o.append(tube(c, nn, a * .85, b))
        t = np.linspace(0, 1, 12); c, nn = lay(s * (.001 + .017 * t), z + .022 * t + .003 * np.sin(t * 5), .0018); o.append(tube(c, nn, a * .8, b))
    c, nn = lay(np.linspace(-.0045, .0045, 6), np.full(6, z), .0034); o.append(tube(c, nn, .0038, .0028)); return o


def shoes(w, kind="sneaker", h=.0026):
    k = KINDS[kind]; J = w.J; out = []
    for S, sg in (("L", -1), ("R", 1)):
        a = J["foot" + S]; fw = J["toe" + S] - a; fw[1] = 0; fw = norm(fw); sd = np.cross([0, 1, 0], fw); R = np.stack([sd, [0, 1, 0], fw], 1); o = np.array([a[0], 0, a[2]])   # x across, z ahead
        near = np.hypot(w.pr[:, 0] - a[0], (w.pr[:, 2] - a[2] - .06) * .6) < .16; near &= (w.pr[:, 1] < k["top"][0] + .09) & (w.leg[S] > .5); v = copy.copy(w); v._g = None
        toloc = lambda q: (q - o) @ R; p = toloc(w.pr[near]); n = norm(np.einsum("ij,jk->ik", restnormals(w)[near], R)); y = p[:, 1].copy(); zh, zt = p[y < .1][:, 2].min(), p[:, 2].max(); zb = zh + .70 * (zt - zh); lift = (k["toe"] + (k["sole"] - k["toe"]) * smooth(zb - .02, zh + .045, p[:, 2])) + .002; p[:, 1] = y + lift * smooth(.16, .06, y)
        G, F, c, flat, high, at = last(k, p, -sg, h); v.p, v.n, v.t = p, n, cKDTree(p); full = np.ones(len(p), bool); X, Y, Z = np.meshgrid(*G.ax, indexing="ij"); shaft = kind in ("boot", "chelsea", "canvas"); yh, ys, yf = k["top"]
        edge = lambda z: np.interp(z, [at["zh"], at["zh"] + .022, at["zh"] + .050, .026, .050, .070], [yh, yh - .002, ys, ys + .004, yf, yf])
        ease = lambda q, m: k["ease"] + .0035 * smooth(.05, .10, q[:, 1]) * shaft + k["pad"] * np.exp(-((q[:, 1] - edge(q[:, 2]) + .008) / .008) ** 2); Ff = v.field(G, full, ease, soft=1.4)
        try: Ff = closing(G, Ff, .030)
        except ValueError: pass
        # over the toes the last alone
        Ff = gaussian_filter(np.maximum(Ff, high[None, None] - Y), .8) + .007 * smooth(at["zb"] - .025, at["zb"] + .008, Z); U = smin(F, Ff + .0004, .010); D0 = np.maximum(U, high[None, None] - .004 - Y); So, _ = sole_(k, G, c, flat, high, at); vv, ff = G.surface(np.minimum(D0, So)); vv, ff, _ = biggest(vv, ff); vv, ff = even(vv, ff, .0034, 5)
        if (normals(vv, ff) * (vv - vv.mean(0))).sum() < 0: ff = ff[:, ::-1]
        so = G.at(So, vv) - G.at(D0, vv); A = np.zeros((len(vv), 7)); A[:, 0] = vv[:, 0]; A[:, 1] = vv[:, 2]; A[:, 2] = so < 0; A[:, 3] = np.clip(so, -.03, .03); A[:, 4:] = vv
        s = edge(vv[:, 2]) + k["tongue"] * smooth(.026, .016, np.abs(vv[:, 0] - np.interp(vv[:, 2], G.ax[2], c) * .4)) * smooth(.030, .046, vv[:, 2]) - vv[:, 1]; vv, ff, A = clip(vv, ff, A, s); vv, ff, A = biggest(vv, ff, A); A[:, 2] = np.round(A[:, 2]); parts = [(vv, ff, A)] + (laces(k, kind, vv, ff, at) if k["laces"] else [])
        cut = np.cumsum([0] + [len(q[0]) for q in parts]); q = np.vstack([x[0] for x in parts]); f = np.vstack([x[1] + b for x, b in zip(parts, cut)]); A = np.vstack([x[2] for x in parts]); x = q @ R.T + o; W = np.zeros((len(q), 24)); toe = J["toe" + S]; zt = ((toe - o) @ R)[2]; b = smooth(zt - .022, zt + .018, q[:, 2]) * smooth(.12, .07, q[:, 1]); s = smooth(.085, .15, q[:, 1]); W[:, BI["toe" + S]] = b * (1 - s); W[:, BI["foot" + S]] = (1 - b) * (1 - s); W[:, BI["shin" + S]] = s; nx = normals(x, f)
        q = dict(x=x, n=nx, f=f, A=A, W=W, kind=kind, part=5, x0=x, n0=nx, x1=x, n1=nx, side=S); q["foot"] = np.c_[w.pr[near], edge(p[:, 2]) - p[:, 1]]; out.append(q)
    return out


def barefoot(b, S):
    """the skin that is deep in the shoes goes: at the arch and the toes it would come through"""
    k = np.vstack([s.pop("foot") for s in S]); x = b.setdefault("bare", b["x"].copy()); d, i = cKDTree(k[:, :3]).query(x, workers=8); deep = np.where(d < 1e-4, k[i, 3], -1); b["f"] = b["f"][~(deep > .014)[b["f"]].all(1)]; b["x"] = x - b["n"] * (.0045 * smooth(-.010, .004, deep))[:, None]


def restnormals(w):
    if getattr(w, "_nr", None) is None: n = normals(w.P.v, w.f); w._nr = norm(n[w.src].sum(1))
    return w._nr


if __name__ == "__main__":
    import sys, quick, time
    from forms import Wearer
    from mh import Person, WORK
    from looks import TYPES
    out = WORK + "look/"; ps = []; a = sys.argv[1:]; w = Wearer(Person(**TYPES[int(a.pop(0)) if a and a[0].isdigit() else 1]["body"]))
    for i, k in enumerate(a or KINDS):
        t = time.time(); s = shoes(w, k); c = lambda q: np.where(q["A"][:, 3:4] < 0, [[.75, .74, .70]], np.where(q["A"][:, 2:3] == 2, [[.8, .8, .78]], [[.22, .20, .19]])); print(k, len(s[0]["x"]), "%.1f s" % (time.time() - t), flush=True); b = dict(x=w.P.v, f=w.f); barefoot(b, s); body_ = (b["x"], b["f"], (.6, .42, .34))
        for j, (e, at) in enumerate((((.45, .34, .62), (.10, .05, .09)), ((-.55, .10, .20), (-.1, .05, .09)), ((.10, .75, .12), (.10, .0, .10)), ((-.25, .22, .62), (.10, .05, .09)))): quick.shot(out + f"s{i}{j}.png", [body_] + [(q["x"], q["f"], c(q)) for q in s], e, at, 26, (440, 400)); ps.append(out + f"s{i}{j}.png")
    from PIL import Image
    I = [Image.open(p) for p in ps]; o = Image.new("RGB", (440 * 4, 400 * (len(I) // 4)))
    for i, x in enumerate(I): o.paste(x, ((i % 4) * 440, (i // 4) * 400))
    o.save(out + "shoes.png")
