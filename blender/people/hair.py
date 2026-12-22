"""Hair of many kinds from one recipe: locks that start on the scalp, are combed, fall, wave and end; their union is the surface, and the strands are painted along the locks.
A piece as in garments.py, with `locks`: dict(c: places along all locks, r: how thick there, t: which way, s: metres from the root, i: which lock, end: how near its end 0..1)"""
import numpy as np
from scipy.spatial import cKDTree
from forms import Grid, biggest, closing, even, smooth
from mh import BI, base, norm, normals

rnd = lambda i, k=0: np.modf(np.sin(np.asarray(i, float) * 12.9898 + k * 78.233 + 4.1) * 43758.5453)[0] % 1


class Head:
    """landmarks, the hairline and a distance field of head, neck, shoulders and what is worn on them"""
    def __init__(s, w, over=(), rec=0., low=0., h=.004, down=.55):
        P = w.P; b = base(); eye = P.v[np.unique(b["f"][b["g"] == "helper-r-eye"])]; s.w = w; s.ey = eye[:, 1].mean(); s.ez = eye[:, 2].mean(); s.ex = eye[:, 0].mean(); hd = w.W[:, BI["head"]] > .5; q = w.pr[hd]; ear = q[np.argsort(-np.abs(q[:, 0]))[:60]]; s.zc = ear[:, 2].mean() - .002; s.xe = np.abs(ear[:, 0]).min(); s.top = q[:, 1].max(); s.k = (s.top - s.ey) / .112; s.rec, s.low = rec, low
        from shoes import restnormals
        n = restnormals(w); on = w.pr[:, 1] > s.top - down; p, m = w.pr[on], n[on]
        for o in over: on = o["x"][:, 1] > s.top - down; p, m = np.vstack([p, o["x"][on] + o["n"][on] * .002]), np.vstack([m, o["n"][on]])
        s.G = Grid([-.30, s.top - down, -.24], [.30, s.top + .10, .28], h); g = s.G.points(); d, i = cKDTree(p).query(g, 3, workers=8); a = ((g[:, None] - p[i]) * m[i]).sum(-1); wt = 1 / np.maximum(d, 1e-4) ** 2; sg = (a * wt).sum(1) / wt.sum(1); F = np.where(sg < 0, -d[:, 0], d[:, 0]); near = d[:, 0] < .02; F[near] = np.where(np.abs(sg[near]) < d[near, 0], sg[near], F[near]); s.F = F.reshape(s.G.n); s.D = np.stack(np.gradient(s.F, h), -1)
        s.skull = w.pr[hd]; s.sn = n[hd]

    def far(s, p): return s.G.at(s.F, p)
    def out(s, p): return norm(np.stack([s.G.at(s.D[..., k], p) for k in range(3)], 1))

    def scalp(s, p, soft=.004, far=False):
        """1 where hair grows, 0 where not; far: metres above the line where it begins"""
        az = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 2] - s.zc)); y = (p[:, 1] - s.ey) / s.k; xs = [0, 18, 32, 44, 54, 63, 71, 78, 88, 97, 105, 118, 180]; r = s.rec; ys = [.072 + r * .25, .071 + r * .5, .064 + r, .050 + r * .9, .030 + r * .3, .004, -.012 - s.low, .014, .016, .002, -.034, -.054, -.060]; wob = .0022 * np.sin(p[:, 0] * 310 + 1) + .0016 * np.sin(p[:, 0] * 730 + p[:, 2] * 400); line = np.interp(az, xs, ys) + wob; m = smooth(-soft, soft, y - line)
        if far: return (y - line) * s.k
        ear = (az > 66) & (az < 108) & (y < .024) & (y > -.05) & (np.abs(p[:, 0]) > s.xe * .87); m[ear] = 0
        if getattr(s, "bald", None) is not None: m = m * smooth(s.bald + .010, s.bald - .004, y + .10 * smooth(.02, -.07, p[:, 2] - s.zc) * 0 + 2.4 * np.maximum(p[:, 2] - s.zc - .045, 0) / s.k + wob * 2)          # a crown without hair, a wreath round it
        return m


STYLES = dict(
    # brow: in front of the face locks end this far above the eyes (curls fall onto the face else, where their soft cloud lies on a cheek like a stain)
    # len: metres on top, sides, back; cut: ends at this height below the eyes; part: where the parting runs (metres to the right), None: combed back; vol: how high it stands; wave: (how far, how long, how much it turns), fall: how soon it leaves the skull
    bob=dict(soft=2.3, n=850, len=(.30, .26, .24), cut=-.088, ragged=.050, part=.022, vol=.020, wave=(.0035, .11, .4), r=.0054, even=.8, side=1., back=.25, end=.35),
    long=dict(soft=2.3, n=950, len=(.50, .46, .42), cut=-.30, ragged=.12, part=.0, vol=.018, wave=(.0065, .15, .6), r=.0056, even=1., side=1., back=.30, end=.6),
    wavy=dict(soft=2.3, n=900, len=(.38, .34, .33), cut=-.175, ragged=.095, part=-.012, vol=.026, wave=(.0085, .092, .8), r=.0058, even=1., side=1.4, back=.25, end=.7),
    curly=dict(soft=.8, n=1500, len=(.26, .24, .22), cut=-.16, part=.01, vol=.034, wave=(.011, .034, 1.), r=.0043, side=.8, back=.1, end=.6, brow=.030),
    afro=dict(soft=.6, n=1700, len=(.050, .052, .045), part=None, vol=.036, wave=(.006, .014, 1.), r=.0056, side=0, back=0, end=.3, stand=1., brow=.030),
    short=dict(soft=1.1, n=900, len=(.062, .024, .022), part=.030, vol=.017, wave=(.003, .06, .4), r=.0042, side=.9, back=.45, end=.6, rise=.35),
    crop=dict(soft=.8, n=1100, len=(.030, .010, .010), part=None, vol=.010, wave=(.002, .03, .4), r=.0036, side=.1, back=-.8, end=.5, rise=.45),
    swept=dict(soft=1.2, n=900, len=(.095, .040, .040), part=None, vol=.024, wave=(.004, .07, .4), r=.0048, side=.15, back=1., end=.5, rise=.4),
    pixie=dict(soft=1.1, n=950, len=(.085, .055, .045), part=-.03, vol=.017, wave=(.004, .06, .5), r=.0046, side=1., back=.0, end=.6, rise=.2, fwd=.3),
    tail=dict(n=620, len=(.34, .34, .30), part=None, vol=.010, wave=(.003, .12, .4), r=.0062, side=0, back=1., end=.4, tie=(0, .030, -.052), tail=.24),
    bun=dict(n=560, len=(.34, .34, .30), part=None, vol=.011, wave=(.002, .12, .4), r=.0062, side=0, back=1., end=.3, tie=(0, .050, -.050), bun=.036),
    bangs=dict(soft=2.3, n=900, len=(.26, .27, .25), cut=-.075, part=None, vol=.016, wave=(.0025, .12, .4), r=.0054, even=.8, side=.55, back=-.15, end=.3, fwd=1.5, brow=.016),
    lob=dict(soft=2.3, n=900, len=(.36, .32, .31), cut=-.150, ragged=.075, part=-.026, vol=.021, wave=(.0050, .13, .6), r=.0056, even=.9, side=1.1, back=.25, end=.5),
    locs=dict(soft=.5, n=135, len=(.30, .27, .26), cut=-.150, part=None, vol=.030, wave=(.0045, .10, .5), r=.0088, even=.2, side=.45, back=.75, end=.2, lock=1),
    braids=dict(soft=.4, n=230, len=(.48, .45, .42), cut=-.27, part=.0, vol=.022, wave=(.0030, .14, .5), r=.0062, even=.3, side=1., back=.35, end=.2, lock=1),
    low=dict(n=620, len=(.36, .34, .28), part=.018, vol=.008, wave=(.003, .12, .4), r=.0060, side=0, back=1., end=.4, tie=(0, -.030, -.040), tail=.20),
    quiff=dict(soft=1., n=1000, len=(.072, .012, .010), part=None, vol=.026, wave=(.003, .06, .4), r=.0044, side=.1, back=1., end=.5, rise=.55),
    mid=dict(soft=2.3, n=900, len=(.17, .15, .14), cut=-.085, part=None, vol=.020, wave=(.006, .085, .6), r=.0052, even=.8, side=.25, back=1., end=.6, rise=.3),
    fringe=dict(soft=.8, n=1500, len=(.012, .013, .012), part=None, vol=.004, wave=(.0015, .03, .4), r=.0034, side=.1, back=-.8, end=.5, rise=.4, bald=.040),
    buzz=dict(n=0, len=(0, 0, 0), part=None, vol=.0, wave=(0, 1, 0), r=.003, cap=.0032),
)


def hair(w, style="bob", over=(), seed=1, rec=0., grid=.0021, **more):
    k = STYLES[style] | more; H = Head(w, over, rec); H.bald = k.get("bald"); rg = np.random.default_rng(seed); M = H.scalp(H.skull); C, R, T, S, I, E = [], [], [], [], [], []
    def add(P, r, taper=.35, root=.6):
        """a path of places becomes one lock"""
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if d[-1] < .004: return
        m = max(3, int(d[-1] / .0022)); s = np.linspace(0, d[-1], m); q = np.stack([np.interp(s, d, P[:, a]) for a in range(3)], 1); e = s / d[-1]; C.append(q); T.append(norm(np.gradient(q, axis=0))); S.append(s); I.append(np.full(m, len(C))); E.append(e); R.append(r * (root + (1 - root) * smooth(0, .15, e)) * (1 - (1 - .12) * smooth(1 - taper, 1.02, e)))
    n = int(k["n"] * 3.4); fat = .44; xp = k["part"]; ragged = min(k.get("ragged", .045), .5 * abs(k.get("cut", 0)))
    if n:
        ar = rg.permutation(len(H.skull)); ar = ar[(M[ar] > .5) & (True if xp is None or style == "curly" else (np.abs(H.skull[ar, 0] - xp) > .0040) | (H.skull[ar, 2] < H.zc + .005) | (H.skull[ar, 1] < H.ey + .05))]; t = cKDTree(H.skull[ar]); keep = []; dead = np.zeros(len(ar), bool); rad = np.sqrt(.062 / n) * .66
        for i in range(len(ar)):
            if dead[i]: continue
            keep.append(ar[i]); dead[t.query_ball_point(H.skull[ar[i]], rad)] = True
        root = H.skull[keep]; nr = H.sn[keep]; n = len(root); fr = rg.random((n, 8)); front = smooth(H.zc + .01, H.zc + .07, root[:, 2]); up = smooth(H.ey + .03, H.ey + .085, root[:, 1]); back = smooth(H.zc - .01, H.zc - .05, root[:, 2]) * (1 - up)
        L = (k["len"][0] * up + (1 - up) * (k["len"][1] * (1 - back) + k["len"][2] * back)) * (1 + .28 * (fr[:, 0] - .5)); L = L * ((.30 + .70 * smooth(0, .040, H.scalp(root, far=True))) if style == "afro" else 1); layer = fr[:, 1] ** .8; p = root + nr * .001; ds = .005; sg = np.sign(root[:, 0] - (xp or 0) + (fr[:, 2] - .5) * .006); tie = None
        if "tie" in k: tie = np.array([k["tie"][0], H.ey + k["tie"][1], H.zc + k["tie"][2] - .035])
        d = norm(nr * (k.get("rise", .12) + k.get("stand", 0) * 4) + rg.normal(0, .12, (n, 3))); steps = int(L.max() / ds) + 1; path = [p.copy()]; stop = np.full(n, steps); vol = k["vol"] * (.45 + .55 * np.maximum(up, back * .8)); run = np.zeros(n); alive = np.ones(n, bool)
        if style == "curly": wide = .075 if xp is None else .040; sg = np.sign(root[:, 0] - (xp or 0) + (fr[:, 2] - .5) * wide); vol = vol * (.70 + .30 * smooth(.002, .05, np.abs(root[:, 0] - (xp or 0))))          # curls near the parting fall to either side and lie flatter: else there are two hills with a ditch between them
        if tie is None and "cut" not in k and not k.get("stand"): low_ = smooth(H.ey + .045, H.ey + .012, root[:, 1]); vol = vol * (1 - .75 * low_); L = L * (1 - .35 * low_ * front.clip(.4, 1)); d = norm(d - nr * (d * nr).sum(1)[:, None] * (.8 * low_)[:, None])          # before and behind the ears short hair lies on the skin
        for a in range(steps):
            f = H.far(p); o = H.out(p); s = a * ds; near = smooth(.030, .010, f - layer * vol)
            if tie is None and not k.get("stand"): near = near * np.maximum(smooth(H.ey - .085, H.ey - .040, p[:, 1]), smooth(.25, .55, o[:, 1]))          # from the ears on it falls like a curtain and does not follow the jaw and the neck
            if tie is not None: want = tie - p; far = np.linalg.norm(want, axis=1); want = norm(want); alive &= far > .012; pull = np.ones(n)
            else:
                want = np.zeros((n, 3)); want[:, 0] = k["side"] * (sg if xp is not None else sg * .5 if style == "curly" else np.sign(p[:, 0]) * .5); want[:, 2] = -k["back"] + k.get("fwd", 0) * front; want[:, 1] = -1.0 * (1 - k.get("stand", 0)); pull = near; low = smooth(H.ey - .07, H.ey - .12, p[:, 1]); want[:, 0] *= (1 - low) * (1 - .85 * smooth(H.zc + .005, H.zc - .04, root[:, 2])); want[:, 2] = want[:, 2] * (1 - low) + low * 1.1 * np.where((root[:, 2] > H.zc + .012) & (not k.get("behind")), 1, -1)       # on the shoulders it lies in front or behind, never beside
                if xp is None and k["back"] > .5: want[:, 1] *= 1 - .96 * smooth(H.ey + .035, H.ey + .07, p[:, 1])
                if k.get("stand"): want = norm(o + np.array([0, .75, -.25]) * front[:, None])
            tg = want - o * ((want * o).sum(1) * near * (1 - k.get("stand", 0)))[:, None]; free = np.array([0, -1., 0]) + np.array([0, 0, .9]) * (np.where((root[:, 2] > H.zc - .005) & (not k.get("behind")), 1, -1) * smooth(H.ey - .09, H.ey - .15, p[:, 1]) * smooth(.05, .02, f) * (.12 + .88 * smooth(.45, .85, o[:, 1])))[:, None]; g = norm(tg) * near[:, None] + free * (1 - near)[:, None] * (1 - k.get("stand", 0)) + (o * (1 - near)[:, None] if k.get("stand") else 0); d = norm(d * (.62 if s < .02 else .50) + norm(g) * .40); q = p + d * ds; f = H.far(q); o = H.out(q); need = .0035 + layer * vol * smooth(0, .035, s) + .001; low_ = np.maximum(need - f, 0); q += o * np.minimum(low_, .006)[:, None]
            if tie is None and not k.get("stand"):          # what reaches the shoulders does not run down them to the side: it stays beside the neck and goes on to the front or to the back
                on = smooth(.060, .030, f) * smooth(H.ey - .09, H.ey - .12, q[:, 1]); q[:, 0] += (np.clip(q[:, 0] - p[:, 0], -.4 * ds, .4 * ds) - (q[:, 0] - p[:, 0])) * on; over_ = np.maximum(np.abs(q[:, 0]) - np.maximum(np.abs(p[:, 0]) - .0012 * smooth(.055, .085, np.abs(p[:, 0])), 0), 0) * on; q[:, 0] -= np.sign(q[:, 0]) * over_; d = norm(np.where(over_[:, None] > 1e-5, q - p, d))
            if not k.get("stand"): q -= o * (np.clip(f - need, 0, .004) * near * .5 * smooth(H.ey - .045, H.ey - .01, q[:, 1]))[:, None]
            alive &= (s < L);
            if "cut" in k: alive &= q[:, 1] > H.ey + k["cut"] + (fr[:, 3] - .35) * ragged
            if "brow" in k: alive &= (q[:, 1] > H.ey + k["brow"] + (fr[:, 3] - .5) * .009) | (q[:, 2] < H.zc + .048) | (np.abs(q[:, 0]) > .056 + (fr[:, 5] - .5) * .008)
            stop = np.where(alive, a + 2, np.minimum(stop, a + 1)); p = np.where(alive[:, None], q, p); path.append(p.copy())
        path = np.stack(path, 1); A, lam, turn_ = k["wave"]; clump = cKDTree(root[rg.choice(n, max(4, n // 7), False)]).query(root)[1]; ph = rnd(clump, 1) * 6.28 + fr[:, 4] * 1.3; lm = lam * (.8 + .4 * rnd(clump, 2)); az = np.arctan2(root[:, 0], root[:, 2] - H.zc); co = k.get("even", 0)          # `even`: neighbours wave together
        ph = ph * (1 - co) + co * (2.2 * np.sin(2 * az + seed) + 1.5 * np.sin(5 * az + 1.7 * seed) + 20 * root[:, 1] + 1.1 * (fr[:, 4] - .5) + 1.0 * (rnd(clump, 1) - .5)); lm = lm * (1 - co) + co * lam * (.94 + .12 * rnd(clump, 2))
        for i in range(n):
            q = path[i, :max(stop[i], 2)].copy(); s = np.arange(len(q)) * ds
            if tie is not None and ((H.scalp(q, far=True) < -.006) & (q[:, 2] > H.zc + .012)).any(): continue          # hair that is tied behind does not run across the forehead
            t = norm(np.gradient(q, axis=0)) if len(q) > 2 else np.tile(nr[i], (len(q), 1)); o = H.out(q); b = norm(np.cross(t, o)); w_ = A * smooth(0, .06, s) * (1 if tie is None else .4); q += b * (w_ * np.sin(s / lm[i] * 6.283 + ph[i]))[:, None] + o * (w_ * turn_ * np.cos(s / lm[i] * 6.283 + ph[i]) * .8)[:, None]; f = H.far(q); q += o * np.maximum(.003 - f, 0)[:, None]; add(q, k["r"] * fat * (.6 + .8 * fr[i, 5]), k["end"])
        if "tail" in k:
            for i in range(170):
                a, r_ = fr[i % n, 6] * 6.283, .016 * np.sqrt(fr[i % n, 7]); s = np.arange(0, k["tail"] * (.72 + .33 * rnd(i, 5)), .005); q = np.zeros((len(s), 3)); q[:, 2] = tie[2] - .055 * smooth(0, .06, s) + .02 * smooth(.08, .2, s); q[:, 1] = tie[1] + .012 * np.sin(np.clip(s / .05, 0, 1) * 3.14) - np.maximum(s - .03, 0); wd = r_ * (.55 + .9 * smooth(0, .09, s) - .5 * smooth(.10, .26, s)); q[:, 0] = np.cos(a) * wd + .006 * np.sin(s * 40 + rnd(i, 7)); q[:, 2] += np.sin(a) * wd; f = H.far(q); q += H.out(q) * np.maximum(.006 - f, 0)[:, None]; add(q, .0042, .55)
        if "bun" in k:
            b = k["bun"]; m = tie + [0, .006, -b * .72]
            for i in range(80):
                a0 = rnd(i, 3) * 6.283; t_ = np.linspace(0, 3.6 + rnd(i, 4), 26); rr = b * (.30 + .62 * rnd(i, 6)); y = (rnd(i, 8) - .5) * .024; q = np.stack([np.cos(t_ + a0) * rr, np.sin(t_ + a0) * rr, y * np.ones(26) - np.sqrt(np.maximum(b * b * .8 - rr * rr, 0)) * .55], 1); add(m + q, .0046, .3)
    c = np.vstack(C) if C else np.zeros((1, 3)) + 9; r = np.concatenate(R) if R else np.zeros(1); lo, hi = np.minimum(c.min(0), [-.10, H.ey - .07, H.zc - .12]) - .02, np.maximum(np.where(c.max(0) > 5, -9, c.max(0)), [.10, H.top, H.zc + .10]) + .02; G = Grid(lo, hi, grid); g = G.points(); F = np.full(len(g), .03)
    if C:
        d, i = cKDTree(c).query(g, 6, distance_upper_bound=.026, workers=8); rr = np.r_[r, 0][i]; e = np.where(np.isfinite(d), d - rr, .03); q = .0019; F = np.minimum(F, -q * np.log(np.exp(-np.clip(e, -.03, .03) / q).sum(1)))
    # below the locks the scalp itself is covered
    in_ = np.flatnonzero((g[:, 1] > H.ey - .07) & (np.abs(g[:, 0]) < .11)); d, i = cKDTree(H.skull).query(g[in_], 3, workers=8); wt = 1 / np.maximum(d, 1e-4) ** 2; m = (M[i] * wt).sum(1) / wt.sum(1); f = (((g[in_][:, None] - H.skull[i]) * H.sn[i]).sum(-1) * wt).sum(1) / wt.sum(1); m = m if xp is None or style == "curly" else m * (1 - smooth(.0042, .0026, np.abs(g[in_][:, 0] - xp - .0015 * np.sin(g[in_][:, 2] * 90))) * smooth(H.zc + .0, H.zc + .02, g[in_][:, 2]) * smooth(H.ey + .05, H.ey + .06, g[in_][:, 1])); F[in_] = np.minimum(F[in_], f - (k.get("cap", .0042) + .004) * m + .004 + .02 * (d[:, 0] > .05)); F = F.reshape(G.n)
    if "cut" in k and style != "curly":          # between the hair and the skull is hair: no hollow one could look through, and neighbouring locks lie together
        up = smooth(H.ey - .045, H.ey - .005, G.ax[1])[None, :, None]; F = F * (1 - up) + np.minimum(F, closing(G, F, .013)) * up; F = np.minimum(F, closing(G, F, .005))
    from scipy.ndimage import gaussian_filter
    v, f = G.surface(gaussian_filter(F, k.get("soft", 1.5))); v, f, _ = biggest(v, f, keep=3, least=.03); n_ = normals(v, f); cloud = None
    if style in ("afro", "curly"):                                              # the soft body of curly hair, without its curls
        # not one smooth dome like a fur hat: ringlets gather in clumps a few centimetres wide that stand out of it (only outwards: a hollow pressed in would go right through where the hair is thin),
        # and only where hair grows: under the face lies the inner layer of the field, which a clump would push out through the cheek
        lump = gaussian_filter(np.random.default_rng(seed + 5).normal(size=G.n), .010 / grid); lump = np.clip(lump / lump.std(), 0, 2.5) * smooth(-.006, .012, H.scalp(G.points(), far=True)).reshape(G.n)
        a, b = G.surface(gaussian_filter(F, (.0085 if style == "afro" else .0065) / grid) - .0004 - (.0030 if style == "afro" else .0036) * lump); a, b, _ = biggest(a, b); a, b = even(a, b, .0055); cloud = (a, b if np.einsum("ij,ij->", normals(a, b), a - a.mean(0)) > 0 else b[:, ::-1])
    if np.einsum("ij,ij->", n_, v - v.mean(0)) < 0: f = f[:, ::-1]; n_ = -n_
    W = np.zeros((len(v), 24)); W[:, BI["head"]] = 1; long = smooth(H.ey - .10, H.ey - .20, v[:, 1]); d, i = cKDTree(w.pr).query(v, 12, workers=8); wb = w.W[i].mean(1); W = W * (1 - long[:, None]) + wb * long[:, None]
    if "tail" in k: on = smooth(tie[2] - .010, tie[2] - .030, v[:, 2]) ; W = W * (1 - on[:, None]) ; W[:, BI["tail"]] += on
    A = np.zeros((len(v), 7)); A[:, 4:] = v; A[:, 0], A[:, 1], A[:, 3] = H.far(v), H.scalp(v, far=True), .03 if style in ("afro", "curly") else thin(v, n_, f)
    return dict(x=v, n=n_, f=f, A=A, W=W, kind="hair", part=1, ragged=ragged, x0=v, n0=n_, x1=v, n1=n_, locks=dict(c=c, r=r, t=np.vstack(T) if T else c, s=np.concatenate(S) if S else r, i=np.concatenate(I) if I else r.astype(int), end=np.concatenate(E) if E else r) if C else None, head=H, style=style, **({} if cloud is None else dict(cloud=cloud)))


def thin(v, n, f, most=.03):
    """how much hair there is behind a place of its surface, metres: thin ends let through what is behind them"""
    import scipy.sparse as sp
    from quick import Scene
    r = Scene([(v, f, (1, 1, 1))]).hit(v - n * 5e-4, -n, most); d = np.where(r[0] >= 0, r[3], most); e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); m = len(v); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)).tocsr(); A = A + A.T; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(3): d = .5 * d + .5 * (A @ d)
    return d


def beard(w, b, long=.016, low=.0, tash=1., cheek=0., seed=1, grid=.0017):
    """a beard: short locks on jaw, chin and lip that lean downwards; b: the body piece (its landmarks and lips). cheek: how much higher it grows on the cheeks"""
    H = Head(w); F = b["face"]; q, m_ = H.skull, H.sn; rg = np.random.default_rng(seed); u = np.unique(b["f"]); lp = b["x"][u][b["lips"][u] > .25]; mouth = lp[:, 1].mean(); wide = np.abs(lp[:, 0]).max(); T = cKDTree(lp); mid = lp[np.abs(lp[:, 0]) < .006]; mid = mid[mid[:, 1].argmax()]; room = F["tip"][1] - mid[1]; nose = min(.0125, .55 * room)          # from the tip of the nose down to where the lip begins to be hairy
    def grows(p):
        lx = np.abs(p[:, 0]); wob = .0015 * np.sin(p[:, 0] * 500 + 1) + .0012 * np.sin(p[:, 1] * 900 + p[:, 2] * 400) + .0014 * np.sin(p[:, 0] * 1700 + p[:, 2] * 900 + 2) * np.sin(p[:, 1] * 1300 + 1); top = np.interp(lx, [0, wide * .75, wide + .004, wide + .016, F["xe"] - .016, F["xe"] - .006], [F["tip"][1] - nose, F["tip"][1] - nose - .0012, mouth + .006, mouth + .007 + cheek, F["ey"] - .040 + cheek, F["ey"] - .004]); bw = np.interp(lx, [0, wide + .010, wide + .032], [.017, .017, .034]); g = smooth(.62 * bw, -.38 * bw, p[:, 1] - top + wob) * smooth(H.zc + .000, H.zc + .012, p[:, 2]) * smooth(F["chin"][1] - .030 - low, F["chin"][1] - .018 - low, p[:, 1] + (F["chin"][2] - p[:, 2]) * -.22); up = p[:, 1] > mouth; dl = T.query(p)[0]; g = g * np.where(up, smooth(.0016, .0034, dl), smooth(.0030, .0056, dl)) * np.where(up & (lx < wide * .7), smooth(.0095, .0055, p[:, 2] - mid[2]), 1); lip_ = smooth(mouth - .009, mouth - .014, p[:, 1]) * smooth(mouth - .030, mouth - .021, p[:, 1]) * smooth(.024, .015, lx) * (1 - .65 * smooth(.0055, .002, lx)); g = g * (1 - .78 * lip_)          # skin shows below the lower lip, beside a thin tuft in the middle
        return g * np.where(up & (lx < wide + .002), tash, 1)
    M = grows(q); ar = rg.permutation(np.flatnonzero(M > rg.uniform(.12, .92, len(M))));          # roots as dense as it grows: towards the cheekbone it thins out into single hairs over two or three centimetres
    t = cKDTree(q[ar]); keep = []; dead = np.zeros(len(ar), bool)
    for i in range(len(ar)):
        if not dead[i]: keep.append(ar[i]); dead[t.query_ball_point(q[ar[i]], .0024)] = True
    ro, nr = q[keep], m_[keep]; C, R, T_, S, I, E = [], [], [], [], [], []; chin = np.exp(-((ro - F["chin"]) ** 2).sum(1) / .030 ** 2)
    for i in range(len(ro)):
        L = long * (.45 + .75 * chin[i]) * rg.uniform(.75, 1.25) * (.42 if ro[i, 1] > mouth and abs(ro[i, 0]) < wide else 1) * (.18 + .82 * smooth(.5, .93, M[keep[i]])); k = max(4, int(L / .0018)); s_ = np.linspace(0, L, k); d = norm(nr[i] * .55 + np.array([np.sign(ro[i, 0]) * (1.1 if ro[i, 1] > mouth and abs(ro[i, 0]) < wide * 1.1 else .25 * (ro[i, 1] > mouth)), -.8, .10]) + rg.normal(0, .16, 3)); P = ro[i] + nr[i] * .0006 + d * s_[:, None] + rg.normal(0, .0007, 3) * np.sin(s_ * 500)[:, None]; f = H.far(P); P = P + H.out(P) * np.maximum(.0012 - f, 0)[:, None]; e = s_ / L; C.append(P); T_.append(norm(np.gradient(P, axis=0))); S.append(s_ * 3); I.append(np.full(k, i)); E.append(e); R.append(.0017 * (1 - .75 * e ** 2))          # short at the edge: the beard runs out onto the skin and stands there as no wall
    c, r = np.vstack(C), np.concatenate(R); G = Grid(c.min(0) - .012, c.max(0) + .012, grid); g = G.points(); d, i = cKDTree(c).query(g, 5, distance_upper_bound=.02, workers=8); e = np.where(np.isfinite(d), d - np.r_[r, 0][i], .02); a_ = .0014; Fd = -a_ * np.log(np.exp(-np.clip(e, -.02, .02) / a_).sum(1)); Fd = np.minimum(Fd, .02); d, i = cKDTree(q).query(g, 3, workers=8); wt = 1 / np.maximum(d, 1e-4) ** 2; m = (M[i] * wt).sum(1) / wt.sum(1); f = (((g[:, None] - q[i]) * m_[i]).sum(-1) * wt).sum(1) / wt.sum(1); Fd = np.minimum(Fd, f - .0052 * m + .0035 + .02 * (d[:, 0] > .03))
    from scipy.ndimage import gaussian_filter
    v, f = G.surface(gaussian_filter(Fd.reshape(G.n), .8)); v, f, _ = biggest(v, f, keep=2); n_ = normals(v, f)
    if np.einsum("ij,ij->", n_, v - v.mean(0)) < 0: f = f[:, ::-1]; n_ = -n_
    d, i = cKDTree(w.pr).query(v, 8, workers=8); A = np.zeros((len(v), 7)); A[:, 4:] = v; d, j = cKDTree(q).query(v, 4, workers=8); wt = 1 / np.maximum(d, 1e-4) ** 2; A[:, 1] = ((M[j] * wt).sum(1) / wt.sum(1) - .25) * .015; A[:, 1] = np.maximum(A[:, 1], .015 * smooth(.0025, .006, d[:, 0])); A[:, 3] = .03; return dict(x=v, n=n_, f=f, A=A, W=w.W[i].mean(1), kind="beard", part=1, x0=v, n0=n_, x1=v, n1=n_, locks=dict(c=c, r=r, t=np.vstack(T_), s=np.concatenate(S), i=np.concatenate(I), end=np.concatenate(E)), head=H, style="beard")


def strands(h, x, n):
    """for places on the surface: (shade 0..1 of the single hairs, slope across them, how deep below the outer locks, which way they run)"""
    L = h["locks"]
    if L is None: s = rnd(np.floor(x[:, 0] * 900) + np.floor(x[:, 1] * 900) * 57 + np.floor(x[:, 2] * 900) * 131); return s, 0 * s, 0 * s, np.tile([0, -1., 0], (len(x), 1)), 0 * s, 0 * s
    t = h.get("_t"); t = t or h.setdefault("_t", cKDTree(L["c"])); d, i = t.query(x, 3, workers=8); e = d - L["r"][i]; j = i[np.arange(len(x)), e.argmin(1)]; tg = L["t"][j]; b = norm(np.cross(tg, n)); a = ((x - L["c"][j]) * b).sum(1); lk = L["i"][j]; s = L["s"][j]
    def wave(fr, k): u = a * fr + rnd(lk, k) * 97 + .35 * np.sin(s * 55 + rnd(lk, k + 1) * 6); c = np.floor(u); q = u - c; w0, w1 = rnd(c + lk * 13.7, k + 2), rnd(c + 1 + lk * 13.7, k + 2); return w0 + (w1 - w0) * q * q * (3 - 2 * q), (w1 - w0) * 6 * q * (1 - q) * fr
    s0, g0 = wave(480, 10); s1, g1 = wave(1050, 20); w3 = np.maximum(L["r"][j], 6e-4) * .7; tone = rnd(np.floor(a / w3 + rnd(lk, 5)) + lk * 7.3, 6)          # every lock is several thin ones, each with its own tone
    return .35 * s0 + .65 * s1, (.4 * g0 + .6 * g1) * .00030, .35 * rnd(lk, 3) + .65 * tone, tg, L["end"][j], np.abs(a) / np.maximum(L["r"][j], 1e-4)


def curls(v, f, n, style="curly", many=620, size=.0155, seed=3, edge=0):
    """small cards with coils painted on them (paint.curls), planted all over the soft cloud (v, f) of curly hair at all angles: they break its outline and give it depth. A: across, along (-1..1), 5, number of the picture"""
    rg = np.random.default_rng(seed); a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; ar = np.linalg.norm(np.cross(b - a, c - a), axis=1); need = many; P = np.zeros((0, 3)); M = P.copy()
    k = rg.choice(len(f), many * 8, p=ar / ar.sum()); u = rg.dirichlet(np.ones(3), len(k))[..., None]; p = (v[f[k]] * u).sum(1); m = norm((n[f[k]] * u).sum(1)); t = cKDTree(p); dead = np.zeros(len(p), bool); keep = []; r = np.sqrt(ar.sum() / 2 / many) * .78
    for i in range(len(p)):
        if dead[i]: continue
        keep.append(i); dead[t.query_ball_point(p[i], r)] = True
        if len(keep) >= many: break
    p, m = p[keep], m[keep]; N0 = len(p); dw = np.full(N0, 0. if style == "afro" else 1.1); big = np.ones(N0); e = np.radians(rg.uniform(*((35, 80) if style == "afro" else (18, 62)), N0))
    if edge:          # coils that hang out below the lowest edge all round and fall a little onto the brow: the cloud alone ends in a straight cut, like a felt cap
        c0 = v.mean(0); az = np.arctan2(v[:, 0] - c0[0], v[:, 2] - c0[2]); bn = ((az + np.pi) / (2 * np.pi) * 48).astype(int) % 48; low = np.full(48, 9.); np.minimum.at(low, bn, v[:, 1]); cand = np.flatnonzero(v[:, 1] < low[bn] + .010)
        pick = rg.choice(cand, min(len(cand), edge), replace=False); p = np.vstack([p, v[pick]]); m = np.vstack([m, norm(n[pick])]); dw = np.r_[dw, np.full(len(pick), 3.2)]; big = np.r_[big, rg.uniform(1.05, 1.55, len(pick))]; e = np.r_[e, np.radians(rg.uniform(4, 28, len(pick)))]
    N = len(p); g = rg.normal(size=(N, 3)) + dw[:, None] * np.array([0, -1., 0]); g = norm(g - m * (g * m).sum(1)[:, None]); e = e[:, None]; L = norm(m * np.sin(e) + g * np.cos(e)); s = rg.normal(0, .45, N)[:, None]; B = norm(np.cross(L, m)); C = np.cross(L, B); B = B * np.cos(s) + C * np.sin(s); z = size * rg.uniform(.75, 1.25, N)[:, None] * big[:, None]; w = z * .5 * rg.uniform(.85, 1.1, N)[:, None]; o = p - L * z * .30
    X = np.stack([o - B * w, o + B * w, o + L * z + B * w, o + L * z - B * w], 1); F = np.array([[0, 1, 2], [0, 2, 3]]) + 4 * np.arange(N)[:, None, None]; c = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); back = (c * m).sum(1) < 0; F[back] = F[back][:, :, ::-1]; A = np.zeros((N, 4, 7)); A[:, :, 0] = [-1, 1, 1, -1]; A[:, :, 1] = [-1, -1, 1, 1]; A[:, :, 2] = 5; A[:, :, 3] = (np.arange(N) % 12)[:, None]; A[:, :, 4:] = X
    nn = norm(m[:, None] + .35 * norm(X - p[:, None])); return X.reshape(-1, 3), F.reshape(-1, 3), nn.reshape(-1, 3), A.reshape(-1, 7)


LOOSE = ("long", "wavy", "lob")


def wisps(h, wide=150, loose=36, seed=2, stations=5, width=.0036, over=.016, rng=(.35, .75)):
    """flat locks that lie on the hair and end in points beyond it, and single hairs that stand off: what breaks the outline. The same number of corners each, so that they can share a picture.
    strip: which one a corner belongs to; kind 0 wide, 1 loose"""
    L = h["locks"]
    if L is None: return None
    if h["style"] in LOOSE and (wide, over) == (150, .016): wide, over, width, rng = 210, .030, .0042, (.45, .85)          # long hair ends in many points
    rg = np.random.default_rng(seed); H = h["head"]; T = cKDTree(h["x"]); ids = np.unique(L["i"]); at = {k: np.flatnonzero(L["i"] == k) for k in ids}; good = []
    for k in ids:
        c = L["c"][at[k]]; q = c[int(len(c) * .7)]; d, j = T.query(q); top = ((h["x"][j] - q) * h["n"][j]).sum(); good.append((top < L["r"][at[k]][len(c) // 2] * 1.9) and len(c) > 7)
    ids = ids[np.array(good)]; X, F, I, K, N, Q = [], [], [], [], [], []; n = 0
    if len(ids) < 8: return None
    def strip(P, nr, w, kind, both):
        nonlocal n
        e = np.linspace(0, 1, len(P)); Q.append(np.stack([np.r_[-np.ones(len(P) - 1), np.ones(len(P) - 1), 0], np.r_[e[:-1], e[:-1], 1], np.full(2 * len(P) - 1, 5.), np.full(2 * len(P) - 1, float(len(X)))], 1))
        t = norm(np.gradient(P, axis=0)); b = norm(np.cross(t, nr)); m = len(P); V = np.vstack([P[:-1] - b[:-1] * w[:-1, None], P[:-1] + b[:-1] * w[:-1, None], P[-1:]]); f = []
        for a in range(m - 2): f += [(a, m - 1 + a, a + 1), (a + 1, m - 1 + a, m + a)]
        f += [(m - 2, 2 * m - 3, 2 * m - 2)]; f = np.array(f); g = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]); f = f[:, ::-1] if (g @ nr.mean(0)).sum() < 0 else f; f = np.vstack([f, f[:, ::-1]]) if both else f; X.append(V); F.append(f + n); I.append(np.full(len(V), len(X) - 1)); K.append(np.full(len(V), kind)); N.append(np.vstack([nr[:-1], nr[:-1], nr[-1:]])); n += len(V)
    pick = rg.permutation(ids); g_ = np.array([0, -1., 0])
    for j in range(wide):
        c = L["c"][at[pick[j % len(pick)]]]; m = len(c); a = int(m * rg.uniform(*rng)); c = c[a:]
        if len(c) < 4: continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; ext = over * rg.uniform(.35, 1.3); end = norm(norm(c[-1] - c[-4]) + (.25 * g_ if h["style"] not in ("afro", "crop", "short", "swept") else 0) + rg.normal(0, .18, 3)); s = np.linspace(0, 1, stations) ** .85 * (d[-1] + ext); P = np.stack([np.interp(s, d, c[:, k]) for k in range(3)], 1) + end * np.maximum(s - d[-1], 0)[:, None]; i = T.query(P)[1]; o = norm(h["n"][i] + .0); q = h["x"][i]; lift = np.maximum(((q - P) * o).sum(1), 0) + .0011 + .0012 * rg.random(); f = H.far(P); on = s <= d[-1] + .002; P = P + o * (lift * on)[:, None]; P += H.out(P) * np.maximum(.003 - H.far(P), 0)[:, None]; u = s / s[-1]; w = width * rg.uniform(.7, 1.35) * (.55 + .45 * smooth(0, .25, u)) * (1 - .55 * smooth(.35, 1, u)); strip(P, norm(o + .2 * rg.normal(0, .5, 3)), w, 0, False)
    for j in range(loose):
        c = L["c"][at[pick[(j * 7 + 3) % len(pick)]]]; m = len(c); a = int(m * rg.uniform(.0, .7)); c = c[a:]
        if len(c) < 5: continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s = np.linspace(0, 1, stations) * (min(d[-1], .11) + .012); P = np.stack([np.interp(s, d, c[:, k]) for k in range(3)], 1) + norm(c[-1] - c[-4]) * np.maximum(s - d[-1], 0)[:, None]; i = T.query(P)[1]; o = h["n"][i]; q = h["x"][i]; u = s / s[-1]; side = norm(np.cross(norm(np.gradient(P, axis=0)), o)); P = P + o * (np.maximum(((q - P) * o).sum(1), 0) + .001 + .011 * rg.random() * np.sin(u * 2.4))[:, None] + side * (rg.normal(0, .006) * u ** 2)[:, None]; P += H.out(P) * np.maximum(.003 - H.far(P), 0)[:, None]; strip(P, o, np.full(stations, .00065) * (1 - .5 * u), 1, True)
    x, f = np.vstack(X), np.vstack(F); A = np.zeros((len(x), 7)); A[:, 4:] = x; A[:, :4] = np.vstack(Q); i = T.query(x)[1]; nn = norm(np.vstack(N)); return dict(x=x, n=nn, f=f, A=A, W=h["W"][i].copy(), kind="wisps", part=1, x0=x, n0=nn, x1=x, n1=nn, strip=np.concatenate(I), sort=np.concatenate(K), stations=stations, base=dict(locks=L, style=h["style"]))


if __name__ == "__main__":
    import sys, quick, time
    from forms import Wearer
    from mh import Person
    from looks import TYPES
    from PIL import Image
    from mh import WORK; out = WORK + "look/"; ps = []; ks = sys.argv[1:] or list(STYLES); W_ = {}
    for i, k in enumerate(ks):
        ty = 1 if k in ("short", "crop", "swept", "buzz", "afro") else 0; w = W_.setdefault(ty, Wearer(Person(**TYPES[ty]["body"]))); t = time.time(); h = hair(w, k); sh, sl, rn, tg, en, ac = strands(h, h["x"], h["n"]); print(k, len(h["x"]), "%.1f s" % (time.time() - t), flush=True)
        from paint import hair_; col = np.array([.14, .075, .04]) * hair_(dict(piece=h, x=h["x"], n=h["n"]))[0]
        eye = w.P.v; b = base(); ef = np.vstack([b["f"][b["g"] == g] for g in ("helper-l-eye", "helper-r-eye")]); ef = np.vstack([ef[:, [0, 2, 1]], ef[:, [0, 3, 2]]])
        for j, e in enumerate(((.25, 1.66, 1.15), (1.1, 1.66, .15), (-.55, 1.7, -.95))): quick.shot(out + f"h{i}{j}.png", [(w.P.v, w.f, (.55, .38, .30)), (eye, ef, (.7, .7, .68)), (h["x"], h["f"], col)], e, (0, 1.565, .03), 22, (330, 400), floor=False); ps.append(out + f"h{i}{j}.png")
    m = 6; I = [Image.open(p) for p in ps]; o = Image.new("RGB", (330 * m, 400 * -(-len(I) // m)))
    for a, i in enumerate(I): o.paste(i, (a % m * 330, a // m * 400))
    o.save(out + "hair.png")
