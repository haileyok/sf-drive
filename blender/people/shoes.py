"""Shoes round any foot: an upper grown from the foot itself, a sole under its outline, laces. All in the resting pose; the foot sits a little higher in them than bare, so the ground stays at y = 0.
Columns of A as in garments.py; where: 0 upper, 1 sole, 2 laces, 3 tongue"""
import copy
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from forms import Grid, biggest, clip, closing, even, smin, smooth
from mh import BI, norm, normals

KINDS = dict(
    sneaker=dict(sole=.027, toe=.022, wide=.004, top=(.088, .074, .112), box=.010, ease=.006, long=.004, laces=6),
    runner=dict(sole=.034, toe=.022, wide=.007, top=(.094, .078, .112), box=.008, ease=.006, long=.008, laces=6),
    canvas=dict(sole=.024, toe=.022, wide=.003, top=(.150, .150, .168), box=.008, ease=.005, long=.003, laces=8),
    boot=dict(sole=.032, toe=.020, wide=.005, top=(.175, .170, .185), box=.012, ease=.009, long=.008, laces=8, heel=.012),
    chelsea=dict(sole=.026, toe=.012, wide=.003, top=(.165, .160, .170), box=.008, ease=.007, long=.012, laces=0, heel=.012),
    dress=dict(sole=.024, toe=.009, wide=.004, top=(.080, .064, .095), box=.004, ease=.005, long=.018, laces=4, heel=.013),
    loafer=dict(sole=.022, toe=.010, wide=.003, top=(.076, .056, .062), box=.004, ease=.004, long=.010, laces=0, heel=.010),
)


def shoes(w, kind="sneaker", h=.0026):
    k = KINDS[kind]; P, J = w.P, w.J; out = []
    for S, sg in (("L", -1), ("R", 1)):
        a = J["foot" + S]; fw = J["toe" + S] - a; fw[1] = 0; fw = norm(fw); sd = np.cross([0, 1, 0], fw) ; R = np.stack([sd, [0, 1, 0], fw], 1); o = np.array([a[0], 0, a[2]])   # x across, z ahead
        near = np.hypot(w.pr[:, 0] - a[0], (w.pr[:, 2] - a[2] - .06) * .6) < .16; near &= (w.pr[:, 1] < k["top"][0] + .09) & (w.leg[S] > .5); v = copy.copy(w); v._g = None
        toloc = lambda q: (q - o) @ R; p = toloc(w.pr[near]); n = norm(np.einsum("ij,jk->ik", restnormals(w)[near], R)); H = .10; y = p[:, 1].copy(); sole = np.where(p[:, 2] < .10, k["sole"], k["toe"]) if False else k["toe"] + (k["sole"] - k["toe"]) * smooth(.12, .02, p[:, 2]); p[:, 1] = np.where(y < H, sole * .8 + y * (1 - sole * .8 / H), y); z1 = p[:, 2].max(); p[:, 2] += k["long"] * smooth(z1 - .08, z1, p[:, 2]); p[:, 0] *= 1 - .10 * smooth(z1 - .02, z1, p[:, 2]) * (k["long"] > .009)
        v.p, v.n, v.t = p, n, cKDTree(p); lo, hi = p.min(0) - .062, p.max(0) + .062; lo[1] = -.055; hi[1] = k["top"][2] + .03; G = Grid(lo, hi, h); full = np.ones(len(p), bool); z1 = p[:, 2].max()
        # the toes become one: a round box over them, blunt in front
        ends = p[p[:, 2] > z1 - .045]; cx = ends[:, 0].mean(); hw = np.ptp(p[(p[:, 2] > z1 - .075) & (p[:, 2] < z1 - .045)][:, 0]) / 2; cy = k["toe"] + .010
        ease = lambda q, m: k["ease"] + k["box"] * smooth(z1 - .09, z1 - .03, q[:, 2]) * np.clip(m[:, 1], 0, 1) + .004 * smooth(.05, .09, q[:, 1]) * (kind in ("boot", "chelsea")); F = v.field(G, full, ease, soft=1.4)
        try: F = closing(G, F, .035)
        except ValueError: pass
        X, Y, Z = np.meshgrid(*G.ax, indexing="ij"); zc = z1 - .050; mid = p[(p[:, 2] > z1 - .08) & (p[:, 2] < z1 - .05)][:, 0]; cx = (mid.max() + mid.min()) / 2; ra, rb, rc = hw + k["ease"] * .6, .024 + k["box"] * .8, .052 + k["ease"]; q_ = np.sqrt(((X - cx * .85) / ra) ** 2 + (np.maximum(Y - cy, 0) / rb) ** 2 + (np.minimum(Y - cy, 0) / .03) ** 2 + ((Z - zc) / rc) ** 2); F = smin(F, (q_ - 1) * min(ra, rb, rc) * 1.0, .012); F = np.where((Z > z1 - .10) & (Y < .10), gaussian_filter(F, 2.2), F); F = np.maximum(F, .004 - Y); L = np.where((Y > .012) & (Y < .040), F, 9).min(1); L = gaussian_filter(L, 3.2); zh = p[:, 2].min(); up = .010 * smooth(z1 - .07, z1 + .01, G.ax[2]) ** 2 + .004 * smooth(zh + .025, zh - .005, G.ax[2]); high = k["toe"] + (k["sole"] - k["toe"]) * smooth(.13, .03, G.ax[2]); arch = k.get("heel", 0) * smooth(.045, .055, G.ax[2]) * smooth(.115, .085, G.ax[2]) + (k.get("heel", 0) * .55) * smooth(.085, .115, G.ax[2]) * 0
        lo_ = (up + arch)[None, None, :]; d2 = L[:, None, :] - k["wide"]; dy = np.maximum(lo_ - Y, Y - np.maximum(high, up + .010)[None, None, :]); So = np.where((d2 > 0) & (dy > 0), np.hypot(np.maximum(d2, 0), np.maximum(dy, 0)), np.maximum(d2, dy)); U = smin(F, So, .002); vv, ff = G.surface(U); vv, ff, _ = biggest(vv, ff); vv, ff = even(vv, ff, .0038, 4); n_ = normals(vv, ff)
        if (n_ * (vv - vv.mean(0))).sum() < 0: ff = ff[:, ::-1]
        so = G.at(So, vv) - G.at(F, vv); A = np.zeros((len(vv), 7)); A[:, 0] = vv[:, 0]; A[:, 1] = vv[:, 2]; A[:, 2] = so < .0005; A[:, 3] = so; A[:, 4:] = vv
        yh, ys, yf = k["top"]; top = np.interp(vv[:, 2], [zh, zh + .025, -.004, .022, .055, .075], [yh, yh, ys, ys + .006, yf, yf]); s = top - vv[:, 1]; vv, ff, A = clip(vv, ff, A, s); vv, ff, A = biggest(vv, ff, A); parts = [(vv, ff, A)]
        # laces lie across the instep on the upper
        top_ = normals(vv, ff)[:, 1] > .1; T = cKDTree(vv[top_][:, [0, 2]]); vt, nt = vv[top_], normals(vv, ff)[top_]
        for i in range(k["laces"]):
            z = np.interp(i / max(k["laces"] - 1, 1), [0, 1], [.112, .052]) if kind != "dress" else np.interp(i / 3, [0, 1], [.085, .056]); half = np.interp(i / max(k["laces"] - 1, 1), [0, 1], [.017, .022]); m = 9; x = np.linspace(-half, half, m); zz = z + (.004 if i % 2 else -.004) * (x / half); d, j = T.query(np.stack([x, zz], 1), 4); c = np.stack([x, vt[j, 1].mean(1), zz], 1); nn = norm(nt[j].mean(1)); c = c + nn * .0012; c[[0, -1]] -= nn[[0, -1]] * .003; t = norm(np.gradient(c, axis=0)); b = np.cross(nn, t); ring = [c + b * (np.cos(q) * .0032) + nn * (np.sin(q) * .0017) for q in np.linspace(0, 2 * np.pi, 7)[:-1]]; q = np.stack(ring, 1).reshape(-1, 3); f = [];
            for a_ in range(m - 1):
                for b_ in range(6): i0, i1, i2, i3 = a_ * 6 + b_, a_ * 6 + (b_ + 1) % 6, a_ * 6 + 6 + b_, a_ * 6 + 6 + (b_ + 1) % 6; f += [(i0, i1, i2), (i1, i3, i2)]
            f = np.array(f); 
            if (normals(q, f) * (q - np.repeat(c, 6, 0))).sum() < 0: f = f[:, ::-1]
            B = np.zeros((len(q), 7)); B[:, 0] = np.tile(np.arange(6), m) / 6 * .015; B[:, 1] = np.repeat(np.linspace(0, 2 * half, m), 6); B[:, 2] = 2; B[:, 4:] = q; parts.append((q, f, B))
        at = np.cumsum([0] + [len(q[0]) for q in parts]); q = np.vstack([x[0] for x in parts]); f = np.vstack([x[1] + b for x, b in zip(parts, at)]); A = np.vstack([x[2] for x in parts]); x = q @ R.T + o; W = np.zeros((len(q), 24)); toe = J["toe" + S]; zt = ((toe - o) @ R)[2]; b = smooth(zt - .022, zt + .018, q[:, 2]) * smooth(.12, .07, q[:, 1]); s = smooth(.085, .15, q[:, 1]); W[:, BI["toe" + S]] = b * (1 - s); W[:, BI["foot" + S]] = (1 - b) * (1 - s); W[:, BI["shin" + S]] = s
        nx = normals(x, f); out.append(dict(x=x, n=nx, f=f, A=A, W=W, kind=kind, part=5, x0=x, n0=nx, x1=x, n1=nx, side=S))
    return out


def restnormals(w):
    if getattr(w, "_nr", None) is None: n = normals(w.P.v, w.f); w._nr = norm(n[w.src].sum(1))
    return w._nr


if __name__ == "__main__":
    import sys, quick, time
    from forms import Wearer
    from mh import Person
    from looks import TYPES
    out = "/home/penguin/scratch-ref/sf-drive/work/people/look/"; ps = []; w = Wearer(Person(**TYPES[1]["body"]))
    for i, k in enumerate(sys.argv[1:] or KINDS):
        t = time.time(); s = shoes(w, k); c = lambda q: np.where(q["A"][:, 2:3] == 1, [[.75, .74, .70]], np.where(q["A"][:, 2:3] == 2, [[.8, .8, .78]], [[.22, .20, .19]])); print(k, len(s[0]["x"]), "%.1f s" % (time.time() - t))
        for j, e in enumerate(((.5, .42, .75), (-.75, .16, .12))): quick.shot(out + f"s{i}{j}.png", [(q["x"], q["f"], c(q)) for q in s], e, (0, .05, .09), 26, (460, 380)); ps.append(out + f"s{i}{j}.png")
    rows = [out + f"sr{i}.png" for i in range(0, len(ps), 4)]
    for i, r in enumerate(rows): quick.row(ps[i * 4:i * 4 + 4], r)
    from PIL import Image
    I = [Image.open(r) for r in rows]; o = Image.new("RGB", (I[0].width, sum(i.height for i in I))); y = 0
    for i in I: o.paste(i, (0, y)); y += i.height
    o.save(out + "shoes.png")
