"""Skin of the body in the texture space of the CC0 base mesh (left half; the right half mirrors it). Same rules as skin.py.
   skin_body.py <person> hand|all [size]  ->  WORK/<person>_skin_b<tile>_{c,n,m}.png; tile 2 is the hand and the wrist. The relief of the finest sculpted level goes into n."""
import sys, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
import texel as T
from texel import smooth
from skin import Sheet


def nails(P, N, tip):
    """tips: list of (middle of the nail, way to the tip, out of the nail, half width, half length) in mm -> mask, coordinates along and across"""
    m = np.zeros(P.shape[:2], np.float32); al = np.zeros_like(m); ac = np.zeros_like(m)
    for c, d, o, w, l in tip:
        q = P - np.asarray(c, np.float32); s = np.cross(o, d); a, b, h = (q * d).sum(-1) / l, (q * s).sum(-1) / w, (q * o).sum(-1)
        r = np.where(a > 0, np.maximum(np.abs(a), np.abs(b)), np.sqrt(np.abs(a) ** 2.6 + np.abs(b) ** 2.6 + 1e-9)); k = smooth(1.06, .96, r) * (h > -4.5) * smooth(.15, .4, (N * o).sum(-1))
        al = np.where(k > m, a, al); ac = np.where(k > m, b, ac); m = np.maximum(m, k)
    return m, al, ac


def dress(name, tile, S, B, joints=(), red=(), tip=()):
    sk = PEOPLE[name]["skin"]; seed = sk["seed"] + 100; f1, u1, v1 = B["f1"], B["u1"], B["v1"].astype(np.float64); t = np.floor(u1.mean(1)); on = (t == [tile, 0]).all(1); f, u = f1[on], u1[on] - [tile, 0]
    s = Sheet(S, v1, f, u, [np.zeros(len(v1))]); M, P = s.M, s.P; mm = s.mm
    f3, u3, v3 = B["f3"], B["u3"], B["v3"].astype(np.float64); on3 = (np.floor(u3.mean(1)) == [tile, 0]).all(1); n3 = T.normals(v3, f3[on3]); tr, c, k = T.tri(f3[on3]); A = np.zeros((S, S, 3), np.float32); M3 = np.zeros((S, S), bool); T.raster((u3[on3] - [tile, 0])[c, k].astype(np.float64), n3[tr].astype(np.float32), S, S, A, M3)
    F = lambda size, o, q, g=.5: T.fbm(P, M, size, o, seed + q, g); z = np.zeros((S, S), np.float32)
    f1_, f2_, q = T.cells(P, M, 1.05, 1 + seed); g1, g2, _ = T.cells(P, M, 2.4, 3 + seed); lines = .5 * np.exp(-((f2_ - f1_) / .14) ** 2) + .6 * np.exp(-((g2 - g1) / .2) ** 2)
    h = F(9, 3, 0) * .05 + F(3.2, 3, 5) * .02 - .035 * lines - .02 * (1 - smooth(.08, .22, f1_)); crease = z.copy()
    for c0, d, w in joints:                                     # rings of folds over a joint: c0 middle, d along the finger, w how far they reach
        a = ((P - np.asarray(c0, np.float32)) * d).sum(-1); near = np.exp(-((P - np.asarray(c0, np.float32)) ** 2).sum(-1) / (w * 1.9) ** 2)
        for o, b in ((0, 1), (-.33, .8), (.33, .8), (-.62, .5), (.62, .5)): crease = np.maximum(crease, b * near * np.exp(-((a - o * w + F(5, 2, 7) * 1.1) / .55) ** 2))
    h -= .13 * crease; nail, al, ac = nails(P, s.N, tip) if len(tip) else (z, z, z); edge = smooth(.02, .5, nail) * smooth(.98, .5, nail); h = h * (1 - nail) + nail * (.02 * F(.9, 2, 9)) - .10 * edge
    blood = sk["blood"] * (.55 + .28 * F(14, 4, 60, .6) + .16 * F(3, 3, 61)); mel = sk["melanin"] * (.92 + .16 * F(24, 3, 50) + .12 * F(5, 3, 51))
    for c0, r, a in red: blood = blood + a * sk["blood"] * np.exp(-((P - np.asarray(c0, np.float32)) ** 2).sum(-1) / (r * r))
    blood = blood + .25 * sk["blood"] * crease; rg = np.random.default_rng(seed + tile); ok = np.argwhere(s.inside & (nail < .1)); pick = ok[rg.integers(len(ok), size=60000)]; at = lambda a: a[pick[:, 0], pick[:, 1]]
    area = at(np.linalg.norm(np.cross(s.du, s.dv), axis=-1)).clip(0, 4 * mm ** 2); keep = rg.random(len(pick)) < area * .035 * len(ok) / len(pick) * sk["freckles"] * (1 + .9 * at(F(20, 3, 70))); C = P[pick[keep][:, 0], pick[keep][:, 1]].astype(np.float64)
    R = np.clip(rg.lognormal(np.log(.42), .38, len(C)), .22, 1.2); A_ = np.clip(rg.beta(1.5, 4.0, len(C)) * (.62 + .55 * R), .05, .65); st, order = T.spot_list(C, 3.8); fr = T.spots(P, M, 3.8, st, order, C, R, A_, F(1.1, 2, 71) * .5, .85); fr = fr * (1 - nail)
    v = np.exp(-(T.fbm(P * np.array([1, 1, .45], np.float32), M, 13, 2, seed + 63) / .045) ** 2) * .5
    col = np.array([.785, .640, .545]) * np.exp(-(mel[..., None] * np.array([.27, .60, 1.05]) + np.clip(blood * (1 - .5 * fr), 0, 2)[..., None] * np.array([.12, .92, .70]) + fr[..., None] * np.array([.36, .74, 1.12]))) * (1 - .05 * v[..., None] * np.array([1.6, .75, .1]))
    k = nail[..., None]; moon = smooth(-.62, -.78, al + .25 * ac * ac); free = smooth(.80, .86, al); nc = np.array([.70, .415, .355]) * (1 - .08 * np.abs(ac))[..., None]; nc = nc + (np.array([.74, .55, .49]) - nc) * (moon * .6)[..., None]; nc = nc + (np.array([.70, .64, .56]) - nc) * free[..., None]; col = col * (1 - k) + nc * k; col *= (1 - .35 * edge)[..., None]
    rough = np.clip(.50 + .05 * F(7, 3, 95) - .03 * lines, .3, .7) * (1 - nail) + .24 * nail
    x, y = s.normal(np.where(M, h, 0).astype(np.float32)); base = np.sqrt(np.maximum(1 - x * x - y * y, .05)); n = s.Tg * x[..., None] + s.B * y[..., None] + s.N * base[..., None]
    nn = np.where(M3[..., None], A + (n - s.N), n); nn /= np.maximum(np.linalg.norm(nn, axis=-1), 1e-9)[..., None]; x, y = (nn * s.Tg).sum(-1), (nn * s.B).sum(-1); x[~M] = y[~M] = 0
    lin = np.clip(col, 0, 1); C_ = np.where(lin < .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055).astype(np.float32); N_ = np.stack([x * .5 + .5, y * .5 + .5, z + 1], -1).astype(np.float32); cav = np.clip(1 - (gaussian_filter(h, .4 / mm) - h) * 6, .3, 1); M_ = np.stack([rough, cav, z + .6, nail * .6], -1).astype(np.float32)
    for e, a in (("c", C_), ("n", N_), ("m", M_)): T.grow(a, M.copy(), 12); Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/{name}_skin_b{tile}_{e}.png", compress_level=1)
    print(tile, "%.3f mm a texel, %d freckles" % (mm, len(C)))


# tips of the right hand of the base mesh, thumb first (metres); which way the nail looks; length to the first, second and third joint; half width and length of the nail
TIPS = [((-.372, -.141, .797), (0, -1, 0), (.028, .062, .062), (5.6, 6.3)), ((-.4059, -.134, .7218), (-1, 0, 0), (.023, .044, .084), (4.6, 5.4)), ((-.4164, -.1051, .6979), (-1, 0, 0), (.024, .048, .092), (4.7, 5.6)),
        ((-.4124, -.0737, .6962), (-1, 0, 0), (.024, .046, .087), (4.5, 5.4)), ((-.4029, -.0268, .7071), (-1, 0, 0), (.021, .037, .071), (3.8, 4.5))]


def fingers(B):
    """middle line of each finger from the tip on, a point every 2 mm, and which way the nail looks. Right hand, metres."""
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    v, f, u = B["v1"].astype(np.float64), B["f1"], B["u1"]; on = (np.floor(u.mean(1)) == [2, 0]).all(1); ids = np.unique(f[on]); p = v[ids]
    t = T.tri(f[on])[0]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); m = np.full(len(v), -1); m[ids] = np.arange(len(ids)); e = m[e]; w = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), (len(ids),) * 2).tocsr(); g = g.maximum(g.T); out = []
    for c, look, joints, nail in TIPS:
        i = np.linalg.norm(p - c, axis=1).argmin(); r = cg.dijkstra(g, indices=i)
        line = np.array([p[(r > a - .003) & (r < a + .003)].mean(0) for a in np.arange(.005, .062, .002)]); d = p[i] - line[4]; d /= np.linalg.norm(d); o = np.array(look, float); o -= d * (o @ d); o /= np.linalg.norm(o)
        out.append(dict(tip=p[i], line=line, d=d, o=o, joints=joints, nail=nail, r=r, pts=p))
    return out


def joint(fi, s):
    """point on the middle line s metres from the tip; beyond the web the line goes on straight"""
    L = fi["line"]; k = (s - .005) / .002; n = 20
    if k <= n: i = int(max(k, 0)); t = max(k, 0) - i; return L[i] * (1 - t) + L[i + 1] * t
    d = L[n] - L[8]; d /= np.linalg.norm(d); return L[n] + d * (k - n) * .002


if __name__ == "__main__":
    name, what = sys.argv[1:3]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 2048; B = dict(np.load(f"{WORK}/body.npz"))
    if what in ("hand", "all"):
        J, R, N = [], [], []
        for k, q in enumerate(fingers(B)):
            for a, j in enumerate(q["joints"][:2]):
                c = joint(q, j); d = joint(q, j - .006) - joint(q, j + .006); d /= np.linalg.norm(d); J.append((c * 1e3, d, 5.5)); R.append(((c + q["o"] * .007) * 1e3, 8, .8))
            R.append((q["tip"] * 1e3, 10, .75)); R.append(((joint(q, q["joints"][2]) + q["o"] * .01) * 1e3, 12, .55)); w, l = q["nail"]; c = joint(q, .009); N.append((c * 1e3, q["d"], q["o"], w, l))
            print("finger", k, "tip", q["tip"].round(4), [joint(q, j).round(3).tolist() for j in q["joints"]])
        dress(name, 2, S, B, J, R, N)
    if what == "all":
        for t in (0, 1, 3, 4, 5, 6, 7, 8): dress(name, t, 1024, B)
