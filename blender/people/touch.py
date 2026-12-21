"""The last strokes on a face, laid on the baked pictures and not on the fine surface, so that they fit the mouth as it is after it was widened, and can be changed without a new bake:
the line between the lips is the darkest of a face (the lower lip's upper side looks at the sky, and in the sun it stood there white), the red of the lips goes on into the corners, a forehead
is not wet, and men wear no eyeliner.   py touch.py <folder with people.json and moves/> <name> …   Then nothing comes through
the cloth above it in the clips a look has. What has had it is left alone; `--again` starts from the pictures and places as they were before (touch.npz)."""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from mh import WORK, norm
VERSION = 2; PICTURES = ("colour", "bump", "hollow", "v")


def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def seen(z, k, p, R, middle, reach):
    """places, normals and pixels of the skin round a place, from the form's own triangles"""
    from bake import raster, upright
    F, U, V, N = z[f"f{k}"], z[f"u{k}"], z[f"v{k}"], z[f"n{k}"]; V = upright(p, V); N = N @ p["lifted"][0] if "lifted" in p else N; F = F[(np.abs(V[F].mean(1) - middle) < reach).all(1) & (z[f"p{k}"][F[:, 0]] == 0)]
    tri, bar = np.full((R, R), -1, np.int64), np.zeros((R, R, 3)); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, 0., False); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, -.02, True); on = tri >= 0; B = bar[on][..., None]; f = F[tri[on]]
    return (V[f] * B).sum(1), norm((N[f] * B).sum(1)), on


def line(x, n, lip, H):
    """height of the line between the lips over the distance from the middle, and how far out it goes: where the lower lip looks up"""
    k = (n[:, 1] > .75) & (np.abs(x[:, 1] - lip[1]) < .010) & (np.abs(x[:, 0]) < .036) & (x[:, 2] > lip[2] - .022)
    if k.sum() < 60: return None
    s, y = np.abs(x[k, 0]), x[k, 1]; e = np.arange(0, .0361, .0015); at = np.array([np.median(y[(s >= a) & (s < a + .0015)]) if ((s >= a) & (s < a + .0015)).sum() > 4 else np.nan for a in e[:-1]]); m = e[:-1] + .00075; ok = np.isfinite(at)
    return m, gaussian_filter1d(np.interp(m, m[ok], at[ok]), 1.), min(np.percentile(s, 98), .92 * H["ex"])


def touch(z, p, look):
    """z: what baked.npz holds, changed in place"""
    H = p["face"]; from bake import upright
    q = upright(p, p["x"]); lip = q[p["lips"] > .5].mean(0); man = "man" in look["body"].split("_"); L0 = None
    for k, R, ss in ((0, 1024, 2), (1, 512, 3)):
        x, n, on = seen(z, k, p, R * ss, np.array([0, H["ey"] - .02, H["ez"] - .02]), np.array([.10, .13, .10])); ax = np.abs(x[:, 0])
        if k == 0: L0 = line(x, n, lip, H)
        m = len(x); dark, red, dry, lid = np.zeros(m), np.zeros(m), np.zeros(m), np.ones(m)
        if L0 is not None:
            s, y, end = L0; dy = x[:, 1] - np.interp(ax, s, y); front = smooth(lip[2] - .030, lip[2] - .020, x[:, 2]); out = smooth(end * 1.04, end * .90, ax)
            dark = np.maximum(smooth(.25, .80, n[:, 1]) * smooth(.0050, .0030, np.abs(dy)), .9 * smooth(.0014, .0004, np.abs(dy))) * front * out
            a = np.clip((ax - .62 * end) / (.40 * end), 0, 1); red = (ax > .62 * end) * smooth(1., .55, np.abs(dy) / np.maximum(.0046 * (1 - a ** 1.6), 1e-5)) * front
        dry = smooth(H["tip"][1] - .030, H["tip"][1] - .012, x[:, 1]) * (x[:, 2] > H["ez"] - .06)
        if man:
            e = np.linalg.norm(np.stack([ax - H["ex"], x[:, 1] - H["ey"], x[:, 2] - H["ez"]], 1), axis=1) - H["er"]; r = smooth(.0050, .0022, e); u = smooth(-.004, .002, x[:, 1] - H["ey"]); lid = np.minimum((1 - r * (.24 + .40 * u)) / (1 - r * (.35 + .60 * u)), 3.)
        def down(a):
            c = np.zeros((R * ss, R * ss)); c[on] = a; w = on.reshape(R, ss, R, ss).sum((1, 3)); c = c.reshape(R, ss, R, ss).sum((1, 3)) / np.maximum(w, 1); d, i = distance_transform_edt(w == 0, return_indices=True); return np.where(d < 7, c[i[0], i[1]], 0)          # the rim round each island goes along, the coarser pictures mix it in
        d, r, w, li = down(dark), down(red), down(dry), down(lid - 1) + 1; c, b, h = z[f"colour{k}"], z[f"bump{k}"], z[f"hollow{k}"]
        tone = np.array([.92, .69, .66] if man else [.88, .56, .54]); had = down(np.asarray(LIP(x, p, H, lip)))          # where red lies already, no more
        c = c * li[..., None] * (1 - (np.maximum(r - had, 0) * .85)[..., None] * (1 - tone)) * (1 - d[..., None] * [.78, .86, .86]); b = b.copy(); ro = b[..., 2]; ro = ro + w * np.maximum(.56 - ro, 0) * .55 * (1 - had); b[..., 2] = ro + d * np.maximum(.85 - ro, 0); b[..., :2] = .5 + (b[..., :2] - .5) * (1 - .6 * d[..., None]); h = h * (1 - .62 * d)
        z[f"colour{k}"], z[f"bump{k}"], z[f"hollow{k}"] = c.astype(np.float32), b.astype(np.float32), h.astype(np.float32)
    z["touch"] = VERSION; return z


def LIP(x, p, H, lip):
    """how much of the lips' red a place has from paint.py"""
    from scipy.spatial import cKDTree
    from bake import upright
    v = upright(p, p["x"]); i = np.flatnonzero(np.linalg.norm(v - lip, axis=1) < .05); d, j = cKDTree(v[i]).query(x, 3, workers=4); w = 1 / np.maximum(d, 1e-5); return smooth(.34, .74, (p["lips"][i[j]] * w).sum(1) / w.sum(1)) * (d[:, 0] < .02)


def clear(z, k, look, folder, rounds=3):
    """in its own clips an under layer comes through what lies over it, a few square centimetres of a shirt at the hem of a cardigan or a knee through a coat: there, where it is covered when they
    stand at rest, it draws back by as much as it stood out. Gives the square centimetres before and after"""
    import json; from bake import Scene; from mh import BI; from saddle import go
    P = json.load(open(folder + "people.json")); B = np.memmap(folder + P["files"]["moves"], "<f2", mode="r").reshape(P["bodies"], P["moments"], 24, 3, 4); L = next(l for l in P["looks"] if l["name"] == look["name"]); V, F, N, W, p = z[f"v{k}"], z[f"f{k}"], z[f"n{k}"], z[f"w{k}"], z[f"p{k}"]; W = W / W.sum(1, keepdims=True)
    of = p[F[:, 0]]; body = W[:, [BI[a + b] for a in ("uarm", "farm", "hand") for b in "LR"]].sum(1)[F].mean(1) < .4; u, same = np.unique(np.round(V, 5), axis=0, return_inverse=True); same = same.ravel(); g = np.zeros((len(u), 3)); np.add.at(g, same, N); inward = -norm(g)[same]; back = np.zeros(len(u)); clips = [L["clips"]["walk"], *L["clips"].get("stand", []), *L["clips"].get("talk", [])]
    M = [np.asarray(B[L["body"], P["clips"][c]["first"] + t], float) for c in dict.fromkeys(clips) for t in np.linspace(0, P["clips"][c]["moments"], 17 if c == clips[0] else 7)[:-1].astype(int)]; pairs = [(i, F[j]) for lo, hi in ((2, (3,)), (4, (2, 3)), (0, (2, 3, 4))) for i, j in [(np.flatnonzero((of == lo) & body), np.flatnonzero(np.isin(of, hi) & body))] if len(i) and len(j)]; sums, best = [], back
    def test(v, m, i, o):
        S = Scene(v, o); q = v[F[i]]; c = q.mean(1); f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); A = .5 * np.linalg.norm(f, axis=1) * 1e4; f = norm(f) * np.sign((f * m[F[i]].sum(1)).sum(1))[:, None]; t = S.hit(c, -f, .025); return S.hit(c + f * 1e-4, f, .04)[0] >= 0, (t[0] >= 0) & ((m[o].sum(1)[t[0]] * f).sum(1) > .5), t[3], A          # the side of it that looks the same way: not the other leg, nor the far side of a fold
    covered = [test(V, N, i, o)[0] for i, o in pairs]; most = np.full(len(u), .026)
    for r in range(rounds + 1):
        add = np.zeros(len(u)); total = 0
        for m in M:
            v, n = go(m, W, V + inward * back[same][:, None], N)
            for (i, o), cov in zip(pairs, covered):
                up, dn, t, A = test(v, n, i, o); b = cov & ~up & dn; total += A[b].sum()
                for c in range(3): np.maximum.at(add, same[F[i[b]][:, c]], t[b] + .0025)
        sums.append(total / len(M)); best = back if total / len(M) <= min(sums) else best
        if r == rounds or total == 0: break
        wide = add.copy()                                                          # what lies beside it follows by half: no step in the cloth
        for a, b in ((0, 1), (1, 2), (2, 0)): np.maximum.at(wide, same[F[:, a]], .5 * add[same[F[:, b]]]); np.maximum.at(wide, same[F[:, b]], .5 * add[same[F[:, a]]])
        inner = np.zeros(len(u), bool)
        for (i, _), cov in zip(pairs, covered): inner[same[F[i[cov]]].ravel()] = True
        back = np.minimum(back + wide * inner, most)
    z[f"v{k}"] = V + inward * best[same][:, None]; return sums[0], min(sums)


def one(a):
    n, again, folder = a; from bake import lift; from looks import LOOKS; from riders import RIDERS
    f = WORK + f"baked/{n}/baked.npz"; g = WORK + f"baked/{n}/touch.npz"; z = dict(np.load(f)); names = [q + k for q in PICTURES for k in "01"]; o = []
    if again and "touch" in z: z |= dict(np.load(g)); z.pop("touch"); z.pop("clear", None)
    look = next(l for l in LOOKS + list(RIDERS) if l["name"] == n)
    if "touch" not in z:
        np.savez(g + ".new.npz", **{q: z[q] for q in names}); os.replace(g + ".new.npz", g); p = pickle.load(open(WORK + f"made/{n}.pkl", "rb"))["pieces"][0]; lift(p, look); was = z["colour0"]; touch(z, p, look); o.append("%.2f %% of the picture" % (100 * (np.abs(z["colour0"] - was).max(-1) > .01).mean()))
    if folder and "clear" not in z: o.append("through the cloth, cm2 a moment: " + ", ".join("%.1f -> %.1f" % clear(z, k, look, folder) for k in (0, 1))); z["clear"] = 1
    if o: np.savez(f + ".new.npz", **z); os.replace(f + ".new.npz", f)
    return n + ": " + ("; ".join(o) or "has it")


if __name__ == "__main__":
    a = [n for n in sys.argv[1:] if not n.startswith("-") and not n.endswith("/")]
    with ProcessPoolExecutor(min(6, len(a))) as e:
        for r in e.map(one, [(n, "--again" in sys.argv, next((n for n in sys.argv[1:] if n.endswith("/")), "")) for n in a]): print(r, flush=True)
