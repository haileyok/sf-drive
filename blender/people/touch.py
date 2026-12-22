"""The last strokes on a face, laid on the baked pictures and not on the fine surface, so that they fit the mouth as it is after it was widened, and can be changed without a new bake:
the line between the lips is the darkest of a face (the lower lip's upper side looks at the sky, and in the sun it stood there white), the red of the lips goes on into the corners, a forehead
is not wet, and men wear no eyeliner; what the face says and its jaw come from face.py.   py touch.py <folder with people.json and moves/> <name> …   Then nothing comes through
the cloth above it in the clips a look has. What has had it is left alone; `--again` starts from the pictures and places as they were before (touch.npz)."""
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter1d
from mh import WORK, norm
R0 = 1024                                                                    # the size of the closest form's pictures (close.py makes them larger)
VERSION = 5; PICTURES = ("colour", "tint", "bump", "hollow", "v", "w", "f", "u", "n", "p")


def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def seen(z, k, p, R, middle, reach, part=0):
    """places, normals and pixels of the skin (or of another part) round a place, from the form's own triangles"""
    from bake import raster, upright
    F, U, V, N = z[f"f{k}"], z[f"u{k}"], z[f"v{k}"], z[f"n{k}"]; V = upright(p, V); N = N @ p["lifted"][0] if "lifted" in p else N; F = F[(np.abs(V[F].mean(1) - middle) < reach).all(1) & (z[f"p{k}"][F[:, 0]] == part)]
    tri, bar = np.full((R, R), -1, np.int64), np.zeros((R, R, 3)); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, 0., False); raster(U.astype(np.float64), F.astype(np.int64), R, tri, bar, -.02, True); on = tri >= 0; B = bar[on][..., None]; f = F[tri[on]]
    return (V[f] * B).sum(1), norm((N[f] * B).sum(1)), on


def foreign(z, k, p, R, middle, reach, part=0):
    """texels of everything else on the same picture: the rim a stroke is carried on over must not run into them, a scrap of a shirt beside the mouth had the red of the lips on it"""
    from bake import raster, upright
    tri, bar = np.full((R, R), -1, np.int64), np.zeros((R, R, 3))
    for j in ((0,), (1, 2, 3))[k]:
        F, V = z[f"f{j}"], upright(p, z[f"v{j}"]); F = F[~((np.abs(V[F].mean(1) - middle) < reach).all(1) & (z[f"p{j}"][F[:, 0]] == part))] if j == k else F; raster(z[f"u{j}"].astype(np.float64), F.astype(np.int64), R, tri, bar, 0., False)
    return binary_dilation(tri >= 0, np.ones((3, 3)))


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
    for k, R, ss in ((0, R0, 2), (1, 512, 3)):
        x, n, on = seen(z, k, p, R * ss, np.array([0, H["ey"] - .02, H["ez"] - .02]), np.array([.10, .13, .10])); no = foreign(z, k, p, R, np.array([0, H["ey"] - .02, H["ez"] - .02]), np.array([.10, .13, .10])); ax = np.abs(x[:, 0])
        if k == 0: L0 = line(x, n, lip, H)
        m = len(x); dark, red, dry, lid = np.zeros(m), np.zeros(m), np.zeros(m), np.ones(m)
        if L0 is not None:
            s, y, end = L0; dy = x[:, 1] - np.interp(ax, s, y); front = smooth(lip[2] - .030, lip[2] - .020, x[:, 2]); out = smooth(end * 1.04, end * .90, ax)
            dark = np.maximum(smooth(.25, .80, n[:, 1]) * smooth(.0050, .0030, np.abs(dy)), .9 * smooth(.0014, .0004, np.abs(dy))) * front * out
            a = np.clip((ax - .62 * end) / (.40 * end), 0, 1); red = (ax > .62 * end) * smooth(1., .55, np.abs(dy) / np.maximum(.0046 * (1 - a ** 1.6), 1e-5)) * front
        dry = smooth(H["tip"][1] - .030, H["tip"][1] - .012, x[:, 1]) * (x[:, 2] > H["ez"] - .06)
        if man:
            e = np.linalg.norm(np.stack([ax - H["ex"], x[:, 1] - H["ey"], x[:, 2] - H["ez"]], 1), axis=1) - H["er"]; r = smooth(.0050, .0022, e); u = smooth(-.004, .002, x[:, 1] - H["ey"]); lid = np.minimum((1 - r * (.24 + .40 * u)) / (1 - r * (.35 + .60 * u)), 3.)
        # brows: painted as hairs over the skin they came out in the skin's own hue, a light brown on everybody; dark hair has dark brows, white hair keeps them
        lum = z[f"colour{k}"].repeat(ss, 0).repeat(ss, 1)[on] @ np.array([.3, .6, .1]); up = x[:, 1] - H["ey"]; where = smooth(.010, .015, up) * smooth(.052, .044, up) * smooth(.006, .012, ax) * smooth(.082, .074, ax) * (x[:, 2] > H["ez"] - .045); skin_ = np.median(lum[(up > .028) & (up < .05) & (ax < .03) & (x[:, 2] > H["ez"])]); brow = where * smooth(.90, .50, lum / skin_)
        hair = np.exp(np.mean(np.log(np.array(look["tint"].get("hair") or [[.03] * 3]) @ np.array([.3, .6, .1]) + 1e-3))); tone_ = np.minimum(np.interp(np.log(hair), np.log([.015, .06, .2, .42]), [.36, .50, .78, 1.]) * np.array([1., 1.08, 1.2]), 1.)
        def down(a):
            c = np.zeros((R * ss, R * ss)); c[on] = a; w = on.reshape(R, ss, R, ss).sum((1, 3)); c = c.reshape(R, ss, R, ss).sum((1, 3)) / np.maximum(w, 1); d, i = distance_transform_edt(w == 0, return_indices=True); return np.where((d < 1) | (d < 7) & ~no, c[i[0], i[1]], 0)          # the rim round each island goes along, the coarser pictures mix it in
        d, r, w, li, br = down(dark), down(red), down(dry), down(lid - 1) + 1, down(brow); c, b, h = z[f"colour{k}"], z[f"bump{k}"], z[f"hollow{k}"]
        tone = np.array([.92, .69, .66] if man else [.88, .56, .54]); had = down(np.asarray(LIP(x, p, H, lip)))          # where red lies already, no more
        c = c * li[..., None] * (1 - br[..., None] * (1 - tone_)) * (1 - (np.maximum(r - had, 0) * .85)[..., None] * (1 - tone)) * (1 - d[..., None] * [.78, .86, .86]); b = b.copy(); ro = b[..., 2]; ro = ro + w * np.maximum(.56 - ro, 0) * .55 * (1 - had); b[..., 2] = ro + d * np.maximum(.85 - ro, 0); b[..., :2] = .5 + (b[..., :2] - .5) * (1 - .6 * d[..., None]); h = h * (1 - .62 * d)
        z[f"colour{k}"], z[f"bump{k}"], z[f"hollow{k}"] = c.astype(np.float32), b.astype(np.float32), h.astype(np.float32)
    z["touch"] = VERSION; return z


def irises(look):
    """the colour of the eyes: a look is worn with several skins and hairs, only where all of them are fair may the eyes be light. Most of the city has brown ones"""
    r = np.random.default_rng(sum(ord(c) * 131 ** i for i, c in enumerate(look["name"] + "iris")) % 2 ** 32); skin, hair = (np.array(look["tint"].get(q) or [[.2] * 3]) @ np.array([.3, .6, .1]) for q in ("skin", "hair"))
    fair = skin.min() > .26 and hair.min() > .02 and np.mean(hair > .09) >= .5; o = [(.055, .082, .115), (.066, .080, .092), (.066, .076, .038), (.088, .060, .025)] if fair else [(.034, .017, .009), (.045, .022, .010), (.062, .031, .013), (.075, .042, .017)][:2 if skin.min() < .1 else 4]
    return np.array(o[r.integers(len(o))]), np.radians(r.uniform(-5.5, 5.5)), np.radians(r.uniform(-4., .5))


def eyes(z, k, p, look):
    """after the lids have their places: the ball lies in the shade of its lids, most of all of the upper one with its lashes, and is no lamp in the face; irises differ, and nobody stares straight ahead"""
    H = p["face"]; R, ss = ((R0, 3), (512, 4))[k]; mid = np.array([0, H["ey"], H["ez"] + .5 * H["er"]]); x, n, on = seen(z, k, p, R * ss, mid, np.array([.062, .026, .030])); b, _, at = seen(z, k, p, R * ss, mid, np.array([.062, .030, .034]), 7); no, no_ = foreign(z, k, p, R, mid, np.array([.062, .026, .030])), foreign(z, k, p, R, mid, np.array([.062, .030, .034]), 7)
    if not len(x) or not len(b): return
    lids = x if k == 0 else seen(z, 0, p, 2048, mid, np.array([.062, .026, .030]))[0]          # the coarse form has the same opening, but too few corners to tell where
    iris, side, down_ = irises(look); go = np.array([np.sin(side), np.sin(down_), 0]); go[2] = np.sqrt(1 - go[0] ** 2 - go[1] ** 2); step = .0010; lash, ball = np.zeros(len(x)), np.zeros((len(b), 3)); old = np.random.default_rng(7).random(256)
    for s in (-1, 1):
        o = np.array([s * H["ex"], H["ey"], H["ez"]]); q = x - o; near = (np.linalg.norm(q, axis=1) < H["er"] + .0045) & (q[:, 2] > .45 * H["er"]); u = lids - o; u = u[(np.linalg.norm(u, axis=1) < H["er"] + .0045) & (u[:, 2] > .45 * H["er"])]; col = np.arange(-.017, .01701, step); up, lo = np.full(len(col), np.nan), np.full(len(col), np.nan)
        for i, c in enumerate(col):                                            # the opening is the widest gap between places of the skin one above the other
            y = np.sort(u[np.abs(u[:, 0] - c) < step, 1]); y = y[np.abs(y) < .014]
            if len(y) > 3 and (g := np.diff(y)).max() > .0016: j = g.argmax(); lo[i], up[i] = y[j], y[j + 1]
        ok = np.isfinite(up)
        if ok.sum() < 8: continue
        l, r = col[ok][0], col[ok][-1]; hi, bo = gaussian_filter1d(np.interp(col, col[ok], up[ok]), 1.), gaussian_filter1d(np.interp(col, col[ok], lo[ok]), 1.)
        m = b[:, 0] * s > 0; e = b[m] - o; d = norm(e); du, dl = np.interp(e[:, 0], col, hi) - e[:, 1], e[:, 1] - np.interp(e[:, 0], col, bo); dc = np.minimum(e[:, 0] - l, r - e[:, 0])
        a = np.degrees(np.arccos(np.clip(d @ go, -1, 1))); w = d - (d @ go)[:, None] * go; an = np.arctan2(w[:, 1], w[:, 0]); ray = old[np.floor((an / 2 / np.pi + .5) * 90).astype(int) % 256]
        c = np.array([.46, .425, .395]) * (1 - np.array([.10, .26, .28]) * smooth(.007, .001, dc)[:, None]); ir = iris * (.72 + .5 * ray)[:, None] * (1 + .45 * smooth(15, 9.5, a) - .62 * smooth(18.5, 22, a))[:, None]; t = smooth(23.2, 21.2, a)[:, None]; c = c * (1 - t) + ir * t; c = c * (1 - smooth(9.0, 7.8, a))[:, None] + .003
        ball[m] = c * ((1 - .60 * smooth(.0028, .0002, du) ** 1.3) * (1 - .32 * smooth(.0022, .0, dl)) * (1 - .30 * smooth(.0045, .0005, dc)))[:, None]
        v = near & (q[:, 0] > l - .002) & (q[:, 0] < r + .002); f = q[v, 1] - np.interp(q[v, 0], col, hi); out = np.clip((q[v, 0] * s - .002) / .010, 0, 1); man = "man" in look["body"].split("_"); lash[v] = np.maximum(lash[v], smooth(.0017 + .0006 * out, .0006, f) * smooth(-.0030, -.0012, f) * (.62 + .2 * out if man else .86) * smooth(l - .002, l + .002, q[v, 0]) * smooth(r + .002, r - .001, q[v, 0]))
    def down(a, on):
        c = np.zeros((R * ss, R * ss) + a.shape[1:]); c[on] = a; w = on.reshape(R, ss, R, ss).sum((1, 3)); c = c.reshape((R, ss, R, ss) + a.shape[1:]).sum((1, 3)); d, i = distance_transform_edt(w == 0, return_indices=True); c = c / np.maximum(w, 1).reshape(w.shape + (1,) * (c.ndim - 2)); return c[i[0], i[1]], d
    c = z[f"colour{k}"].copy(); v, d = down(lash, on); c *= (1 - np.where((d < 1) | (d < 4) & ~no, v, 0))[..., None]; v, d = down(ball, at); c = np.where(((d < 1) | (d < 4) & ~no_)[..., None], v, c); z[f"colour{k}"] = c.astype(np.float32); h = z[f"hollow{k}"].copy(); h[d < 1] = np.maximum(h[d < 1], .85); z[f"hollow{k}"] = h


def edged(z, k, pieces):
    """short hair and hair that is drawn back ends at the forehead in single hairs with the skin between them, and not like the rim of a cap: it stood there in a few big teeth"""
    from bake import upright; from paint import noise
    q = next((q for q in pieces if q["kind"] == "hair"), None); short = q is not None and q.get("style") in ("crop", "buzz", "swept", "quiff", "fringe", "tail", "bun", "low", "mid")
    if q is None or q.get("style") in ("afro", "curly"): return
    from scipy.spatial import cKDTree
    H = pieces[0]["face"]; R, ss = ((R0, 2), (512, 3))[k]; mid = np.array([0, H["ey"] + .03, H["ez"] - .05]); x, n, on = seen(z, k, pieces[0], R * ss, mid, np.array([.12, .16 if short else .26, .16]), 1); no = foreign(z, k, pieces[0], R, mid, np.array([.12, .16 if short else .26, .16]), 1); d, i = cKDTree(q["x"]).query(x, 3, workers=4); w = 1 / np.maximum(d, 1e-5); far, y = ((q["A"][i, c] * w).sum(1) / w.sum(1) for c in (0, 1)); thin_ = [g["x"] for g in pieces if g["kind"] == "wisps"]; loose = cKDTree(np.vstack(thin_)).query(x, workers=4)[0] < d[:, 0] if thin_ else d[:, 0] > .003; side = smooth(.030, .055, np.abs(x[:, 0])); reach = .010 - .003 * side
    hairs = .65 * noise(x, [1500, 170, 1100], 41) + .35 * noise(x, [620, 90, 620], 42); a = smooth(-.13, .13, hairs - .5 + 1.15 * ((y + .3 * reach) / reach) - .45); a = np.where((far < .040) & short & ~loose, a, 1); f = (x[:, 2] > H["ez"] - .075) & (np.abs(x[:, 0]) < (.2 if k == 0 else .046)); a = np.where(f & (y > -.030), a, 1); a = a * (1 - ~loose * smooth(.066, .054, np.abs(x[:, 0]) + .012 * (hairs - .5)) * smooth(H["ez"] - .095, H["ez"] - .075, x[:, 2]) * smooth(H["ey"] - .112, H["ey"] - .126, x[:, 1]) * smooth(.024, .018, far))          # ends that turned in under the chin lay on the neck like a drawing
    if thin_:                                                        # single locks that hung over that edge would now float before the forehead, and others lay on the neck (they share their pictures: no paint, they go)
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        V, F = upright(pieces[0], z[f"v{k}"]), z[f"f{k}"]; h = np.flatnonzero(z[f"p{k}"][F[:, 0]] == 1); g = F[h]; card = connected_components(coo_matrix((np.ones(len(g) * 2), (g[:, [0, 1]].ravel("F"), g[:, [1, 2]].ravel("F"))), (len(V), len(V))), False)[1][g[:, 0]]; v = V[g].reshape(-1, 3); dh, i_ = cKDTree(q["x"]).query(v, workers=4); wisp = (cKDTree(np.vstack(thin_)).query(v, workers=4)[0] < dh).reshape(-1, 3).mean(1) > .6; low = ((q["A"][i_, 1] < .004) & (v[:, 2] > H["ez"] - .045) & (np.abs(v[:, 0]) < .058) & (v[:, 1] > H["ey"]) if short else (v[:, 1] < H["ey"] - .112) & (v[:, 2] > H["ez"] - .095) & (np.abs(v[:, 0]) < .058) & (q["A"][i_, 0] < .024)).reshape(-1, 3).any(1)
        n_ = card.max() + 1; all_, bad = np.bincount(card, wisp, n_) / np.maximum(np.bincount(card, minlength=n_), 1) > .6, np.bincount(card, low, n_) > 0; keep = np.ones(len(F), bool); keep[h[(all_ & bad)[card]]] = False; z[f"f{k}"] = F[keep]
    c = np.zeros((R * ss, R * ss)); c[on] = a; w = on.reshape(R, ss, R, ss).sum((1, 3)); c = c.reshape(R, ss, R, ss).sum((1, 3)); d, i = distance_transform_edt(w == 0, return_indices=True); c = (c / np.maximum(w, 1))[i[0], i[1]]; t = z[f"tint{k}"]; z[f"tint{k}"] = np.where((d < 1) | (d < 4) & ~no, t * c, t).astype(t.dtype)


def under(z, k, pieces):
    """below the rim of a polo neck it is dark: between its roll and the pullover one looked through a slit at a bright neck"""
    q = next((q for q in pieces if q["kind"] == "polo neck"), None)
    if q is None: return
    H = pieces[0]["face"]; R, ss = ((R0, 2), (512, 3))[k]; mid, reach = np.array([0, H["ey"] - .15, H["ez"] - .07]), np.array([.12, .11, .14]); x, n, on = seen(z, k, pieces[0], R * ss, mid, reach); no = foreign(z, k, pieces[0], R, mid, reach); v = q["x"][q["x"][:, 1] > H["ey"] - .19]; c = np.median(v[v[:, 1] > np.percentile(v[:, 1], 80)], 0); az = lambda p: np.arctan2(p[:, 0] - c[0], p[:, 2] - c[2]); b = np.floor((az(v) / 2 / np.pi + .5) * 40).astype(int) % 40; rim = np.full(40, -1.); np.maximum.at(rim, b, v[:, 1]); rim = np.where(rim < 0, np.median(rim), rim)
    if not len(x): return
    y = np.interp((az(x) / 2 / np.pi + .5) * 40 - .5, np.arange(-1, 41), np.r_[rim[-1], rim, rim[0]]) - x[:, 1]; a = smooth(.012, .020, y); m = np.zeros((R * ss, R * ss)); m[on] = a; w = on.reshape(R, ss, R, ss).sum((1, 3)); m = m.reshape(R, ss, R, ss).sum((1, 3)) / np.maximum(w, 1); d, i = distance_transform_edt(w == 0, return_indices=True); m = np.where((d < 1) | (d < 4) & ~no, m[i[0], i[1]], 0); z[f"colour{k}"] = (z[f"colour{k}"] * (1 - .93 * m[..., None])).astype(np.float32); z[f"hollow{k}"] = (z[f"hollow{k}"] * (1 - .8 * m)).astype(np.float32)


def LIP(x, p, H, lip):
    """how much of the lips' red a place has from paint.py"""
    from scipy.spatial import cKDTree
    from bake import upright
    v = upright(p, p["x"]); i = np.flatnonzero(np.linalg.norm(v - lip, axis=1) < .05); d, j = cKDTree(v[i]).query(x, 3, workers=4); w = 1 / np.maximum(d, 1e-5); return smooth(.34, .74, (p["lips"][i[j]] * w).sum(1) / w.sum(1)) * (d[:, 0] < .02)


def sides(pieces, V, F, N, on, skirts=False):
    """which triangles of the jackets are their inner side, and which the outer one: the nearest corner of the fine pieces that looks the same way says so"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    j = [q for q in pieces if q["part"] == 3 and "n" in q]; i = np.flatnonzero(on); inner, outer = np.zeros(len(F), bool), np.zeros(len(F), bool)
    if not j or not len(i): return inner, outer
    q = V[F[i]]; f = norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); f *= np.sign((f * N[F[i]].sum(1)).sum(1))[:, None]; x, n, l = np.vstack([q["x"] for q in j]), np.vstack([q["n"] for q in j]), np.concatenate([np.full(len(q["x"]), a) for a, q in enumerate(j)]); _, m = cKDTree(x).query(q.mean(1), 24, workers=4); fit = (n[m] * f[:, None]).sum(-1); fit = np.where(fit.max(1, keepdims=True) > .5, fit > .5, fit > .1); what = np.array([1 if q["kind"] == "lining" else 0 if q["kind"] in ("sill", "plain") or len(q["f"]) < 5000 else 3 if q["kind"] == "skirt" else 2 for q in j])[l[m[np.arange(len(i)), fit.argmax(1)]]] * fit.any(1)
    # what hangs together is of one piece: its triangles vote, for at an edge both sides are equally near
    g = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel()[F[i]]; isle = connected_components(coo_matrix((np.ones(len(g) * 2), (g[:, [0, 1]].ravel("F"), g[:, [1, 2]].ravel("F"))), (len(V), len(V))), False)[1][g[:, 0]]; A = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1); vote = np.stack([np.bincount(isle, A * (what == a), isle.max() + 1) for a in range(4)], 1); what = vote.argmax(1)[isle]; inner[i], outer[i] = what == 1, (what == 2) | (what == 3) & skirts; return inner, outer


def bands(V, F, N, on):
    """the cloth turned in at a hem or behind a front edge is cut like the outer side and counted with it, but looks at the body"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    o = np.zeros(len(F), bool); G = F[on]; isle = connected_components(coo_matrix((np.ones(len(G) * 2), (G[:, [0, 1]].ravel("F"), G[:, [1, 2]].ravel("F"))), (len(V), len(V))), False)[1][G[:, 0]]; q = V[G]; c = q.mean(1); f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); f *= np.sign((f * N[G].sum(1)).sum(1))[:, None]; r = np.zeros((len(G), 2)); h = np.round(c[:, 1] / .03)
    for a in np.unique(h): x = c[np.abs(c[:, 1] - a * .03) < .04][:, [0, 2]]; r[h == a] = c[h == a][:, [0, 2]] - (x.max(0) + x.min(0)) / 2
    A = np.linalg.norm(f, axis=1); d = (f[:, [0, 2]] * r).sum(1) / np.maximum(np.linalg.norm(r, axis=1), 1e-9); o[on] = (np.bincount(isle, d) < -.3 * np.bincount(isle, A))[isle] & (d < 0); return o


def strips(pieces, V, F, p):
    """the narrow strip along the edge of a jacket: fifty long triangles, which stand off it as soon as it bends"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    j = [q["x"] for q in pieces if q["kind"] == "sill"]; i = np.flatnonzero(p[F[:, 0]] == 3); o = np.zeros(len(F), bool)
    if not j or not len(i): return o
    g = F[i]; isle = connected_components(coo_matrix((np.ones(len(g) * 2), (g[:, [0, 1]].ravel("F"), g[:, [1, 2]].ravel("F"))), (len(V), len(V))), False)[1][g[:, 0]]; d = cKDTree(np.vstack(j)).query(V[g].reshape(-1, 3))[0].reshape(-1, 3).max(1); far = np.zeros(isle.max() + 1); np.maximum.at(far, isle, d); o[i] = far[isle] < .012; return o


def trimmed(z, k, pieces):
    """leggings that end in shreds over a shoe, for only what was seen of them at rest is there: cut straight where they still go all the way round"""
    if not any(q["kind"] in ("tights", "leggings") for q in pieces): return
    for s in (1, -1):
        V, F, p = z[f"v{k}"], z[f"f{k}"], z[f"p{k}"]; u, at = np.unique(np.round(V, 5), axis=0, return_inverse=True); at = at.ravel()
        def rim(on): e, c = np.unique(np.sort(at[F[on]][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_counts=True); e = e[c == 1]; return e[u[e][..., 1].max(1) < .295]
        x = V[F].mean(1); leg = (p[F[:, 0]] == 4) & (x[:, 0] * s > 0) & (V[F][..., 1].min(1) < .3)
        if not leg.any() or not len(e := rim(leg)): continue
        y = u[e][..., 1]; way = np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1)
        if way.sum() < .29 or np.ptp(y) < .015: continue
        top = np.percentile(np.repeat(y.mean(1), np.maximum(1, (way * 1e3).astype(int))), 88); F = F[~(leg & (x[:, 1] < top))]; x = V[F].mean(1); leg = (p[F[:, 0]] == 4) & (x[:, 0] * s > 0) & (V[F][..., 1].min(1) < .3); e = np.unique(rim(leg)); e = e[u[e, 1] < top + .03]; on = np.isin(at, e) & (p == 4); V = V.copy(); V[on, 1] = top; z[f"v{k}"], z[f"f{k}"] = V, F


def calmed(z, k, pieces, far=.24):
    """below the hips the turns of a coat pass from one bone to the next over a hand and more: where the left leg's cloth lay beside the right leg's, its front turned over at every step. What sits
    on the cloth (buttons, the strip along its edge) goes where the cloth goes"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    V, F, N, p, W = (z[f"{a}{k}"] for a in "vfnpw"); W = W / W.sum(1, keepdims=True); three = p[F[:, 0]] == 3; inner, outer = sides(pieces, V, F, N, three)
    if not outer.any() or V[F[outer]][..., 1].min() > .92: return
    u, at = np.unique(np.round(V, 5), axis=0, return_inverse=True); at = at.ravel(); T = at[F[outer]]; mine = np.unique(T); w = np.zeros((len(u), W.shape[1])); np.add.at(w, at, W); w /= w.sum(1, keepdims=True); low = np.clip((1.02 - u[mine, 1]) / .10, 0, 1)
    link = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    # near along the cloth, not across the opening: the two fronts are neighbours in the air only
    from scipy.sparse.csgraph import dijkstra; e = np.unique(link, axis=0); back = np.full(len(u), -1); back[mine] = np.arange(len(mine)); G = coo_matrix((np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1), back[e].T), (len(mine),) * 2).tocsr(); 
    # each front goes with its own leg: whose a place is says the way along the cloth from either hip
    from mh import BI; x = u[mine]; left = np.sign((w[mine][:, BI["thighL"]] * x[:, 0]).sum()) or 1; side = np.stack([np.minimum(dijkstra(G, False, indices=np.argmin(((x - [e_ * .30, .95, 0]) ** 2).sum(1))), 9) for e_ in (left, -left)]); share = smooth(-.25, .25, (side[0] - side[1]) / np.maximum(side[0] + side[1], 1e-6)); h = w[mine]
    for a in ("thigh", "shin", "foot"): both = h[:, BI[a + "L"]] + h[:, BI[a + "R"]]; h[:, BI[a + "L"]] += (both * (1 - share) - h[:, BI[a + "L"]]) * low; h[:, BI[a + "R"]] += (both * share - h[:, BI[a + "R"]]) * low
    # the band along the front is a cloth of its own, and so are scraps: they go where the large one beside them goes
    lone = connected_components(G, False)[1]; big = np.bincount(lone)[lone] > .35 * np.bincount(lone).max(); h[~big] = h[big][cKDTree(x[big]).query(x[~big])[1]] if big.any() and not big.all() else h[~big]
    w[mine] = h; D = dijkstra(G, False, limit=2 * far); g = np.where(np.isfinite(D), np.exp(-(np.minimum(D, 1) / far) ** 2), 0); area = np.zeros(len(u)); q = u[T]; np.add.at(area, T, (.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1))[:, None]); g = g * area[mine]; new = g @ w[mine] / np.maximum(g.sum(1), 1e-12)[:, None]; new[~big] = new[big][cKDTree(x[big]).query(x[~big])[1]] if big.any() and not big.all() else new[~big]; w[mine] += (new - w[mine]) * low[:, None]
    W = W.copy(); on = np.unique(F[outer]); W[on] = w[at[on]]; rest = F[three & ~inner & ~outer]
    if len(rest):
        t = at[rest]; part = connected_components(coo_matrix((np.ones(len(t) * 2), (t[:, [0, 1]].ravel("F"), t[:, [1, 2]].ravel("F"))), (len(u),) * 2), False)[1]; tree = cKDTree(u[mine]); r = np.unique(rest)
        for c in np.unique(part[at[r]]):
            j = r[part[at[r]] == c]
            if V[j][:, 1].mean() > 1.02: continue
            W[j] = w[mine[tree.query(V[j].mean(0) if np.ptp(V[j], axis=0).max() < .05 else V[j])[1]]]
    z[f"w{k}"] = W


def narrow(z, k, pieces):
    """a narrow skirt is pulled along by the thighs, it has no width to swing: with half of its hold at the hips the front leg came out through it at every step"""
    from mh import BI
    if not any(q["kind"] == "skirt" for q in pieces): return
    V, F, N, p, w = (z[f"{q}{k}"] for q in "vfnpw"); on = p[F[:, 0]] == 3; j = np.unique(F[sides(pieces, V, F, N, on, True)[1] & ~sides(pieces, V, F, N, on)[1]]); low = V[j, 1].min()
    if np.ptp(V[j[V[j, 1] < low + .06], 0]) > .44: return
    w = w / w.sum(1, keepdims=True); L, R = BI["thighL"], BI["thighR"]; y, x = V[j, 1], V[j, 0]; t = np.maximum(.93 * smooth(.98, .70, y), w[j, L] + w[j, R]); a = smooth(-.075, .075, x); new = w[j] * ((1 - t) / np.maximum(1e-6, 1 - w[j, L] - w[j, R]))[:, None]; new[:, L], new[:, R] = t * (1 - a), t * a; w[j] = new; z[f"w{k}"] = w


def swing(z, k, pieces):
    """a wide skirt that hangs down to the calves is pushed by the calves, not by the thighs alone: at the end of a step the lower leg stood out behind it. Its lower half goes with the shin of its
    side, the rest stretches between the two; a quarter wider at the hem, for a leg is as thick as it is"""
    from mh import BI
    if not any(q["kind"] == "skirt" for q in pieces): return
    V, F, N, p, w = (z[f"{q}{k}"] for q in "vfnpw"); on = p[F[:, 0]] == 3; j = np.unique(F[sides(pieces, V, F, N, on, True)[1] & ~sides(pieces, V, F, N, on)[1]]); low = V[j, 1].min()
    if low > .35 or np.ptp(V[j[V[j, 1] < low + .06], 0]) <= .44: return
    w = w / w.sum(1, keepdims=True); x, y = V[j, 0], V[j, 1]; a = smooth(-.08, .08, x); g = smooth(.80, .40, y); t = smooth(.62, .40, y); new = np.zeros((len(j), w.shape[1])); new[:, BI["spare"]] = .3
    for S, e in (("L", 1 - a), ("R", a)): new[:, BI["thigh" + S]] = .7 * (1 - t) * e; new[:, BI["shin" + S]] = .7 * t * e
    w[j] = w[j] * (1 - g[:, None]) + new * g[:, None]; V = V.copy(); V[j] += (V[j] - [0, 0, V[j, 2].mean()]) * [1, 0, 1] * (.26 * smooth(.70, .30, y))[:, None]
    leg = np.isin(p, (0, 4)) & (V[:, 1] < .75)                                    # and the calves under it are thinner than those one sees
    for d in (-1, 1):
        i = np.flatnonzero(leg & (V[:, 0] * d > 0)); h = V[i, 1]; b = np.round(h / .02).astype(int); c = np.zeros((len(i), 2))
        for q in np.unique(b): m = V[i[np.abs(h - q * .02) < .02]][:, [0, 2]]; c[b == q] = (m.max(0) + m.min(0)) / 2
        V[i[:, None], [0, 2]] += (c - V[i][:, [0, 2]]) * (.25 * smooth(low - .05, low + .01, h) * smooth(.72, .55, h))[:, None]
    z[f"v{k}"], z[f"w{k}"] = V, w


def evened(z, k, pieces, far=.24):
    """a wide skirt or a dress: where the middle went forward with one leg and the side back with the other within two fingers' breadth, the cloth between them turned inside out at every step. Below
    the hips the turns pass on over a hand and more, measured along the cloth"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import dijkstra; from mh import BI
    V, F, N, p, W = (z[f"{a}{k}"] for a in "vfnpw"); W = W / W.sum(1, keepdims=True); of = p[F[:, 0]]; low = V[F][..., 1].min(1) < 1.02; arm = W[:, [BI[a + b] for a in ("uarm", "farm", "hand") for b in "LR"]].sum(1)[F].max(1) > .05; on = np.zeros(len(F), bool)
    if any(q["kind"] == "skirt" for q in pieces):
        skirt = sides(pieces, V, F, N, of == 3, True)[1] & ~sides(pieces, V, F, N, of == 3)[1]; x = V[np.unique(F[skirt])] if skirt.any() else np.zeros((1, 3))
        if np.ptp(x[x[:, 1] < x[:, 1].min() + .06, 0]) > .44: on |= skirt          # (a narrow one is `narrow`'s)
    if any(q["kind"] == "dress" for q in pieces): on |= of == 2
    on &= low & ~arm
    if not on.any(): return
    u, at = np.unique(np.round(V, 5), axis=0, return_inverse=True); at = at.ravel(); T = at[F[on]]; mine = np.unique(T); back = np.full(len(u), -1); back[mine] = np.arange(len(mine)); w = np.zeros((len(u), W.shape[1])); np.add.at(w, at, W); w /= w.sum(1, keepdims=True)
    e = np.unique(np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0); D = dijkstra(coo_matrix((np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1), back[e].T), (len(mine),) * 2).tocsr(), False, limit=2.5 * far); g = np.where(np.isfinite(D), np.exp(-(np.minimum(D, 1) / far) ** 2), 0); area = np.zeros(len(u)); q = u[T]; np.add.at(area, T, (.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1))[:, None])
    g = g * area[mine]; w[mine] += (g @ w[mine] / np.maximum(g.sum(1), 1e-12)[:, None] - w[mine]) * np.clip((1 - u[mine, 1]) / .12, 0, 1)[:, None]; W = W.copy(); i = np.unique(F[on]); W[i] = w[at[i]]; z[f"w{k}"] = W


def relined(z, k, pieces):
    """below the hips the inner side of a coat is, from here on, the outer one's own triangles turned round, half a centimetre behind it: with large triangles of its own it came through at every
    step, for these bend where the outer ones don't. It keeps its place in the picture"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree; from bake import Scene, strewn
    most = (15950, 2990)[k]; V, F, U, N, p, W = (z[f"{a}{k}"] for a in "vfunpw"); inner, outer = sides(pieces, V, F, N, p[F[:, 0]] == 3, True); c = V[F].mean(1); band = np.zeros(len(F), bool)
    if outer.any(): band = bands(V, F, N, outer) & (c[:, 1] < 1.02); inner, outer = inner | band, outer & ~band
    z.pop(f"_behind{k}", None)
    edge = strips(pieces, V, F, p)
    if inner.sum() < 8 or not outer.any(): return ""
    t, b = strewn(V, F[inner], .004); I = F[inner]; X, UV = (V[I[t]] * b[..., None]).sum(1), (U[I[t]] * b[..., None]).sum(1); M = norm((N[I[t]] * b[..., None]).sum(1)); isle = connected_components(coo_matrix((np.ones(len(I) * 2), (I[:, [0, 1]].ravel("F"), I[:, [1, 2]].ravel("F"))), (len(V), len(V))), False)[1][I[t][:, 0]]
    o = np.flatnonzero(outer); no = norm(N[F[o]].sum(1)); d, m = cKDTree(X).query(c[o], 12, distance_upper_bound=.03, workers=4); ok = np.isfinite(d); ok &= (M[np.where(ok, m, 0)] * -no[:, None]).sum(-1) > .5; has = ok.any(1) & (Scene(V, F[np.isin(p[F[:, 0]], (2, 4))]).hit(c[o] + no * 1e-4, no, .15)[0] < 0); pick = m[np.arange(len(o)), ok.argmax(1)]
    # (the band behind the front edge belongs to the outer cloth but looks at the body: no copy of that)
    u, at = np.unique(np.round(V, 5), axis=0, return_inverse=True); at = at.ravel(); e = np.sort(at[F[o]][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); e, many = np.unique(e, axis=0, return_counts=True); rim = np.zeros(len(u), bool); rim[e[many == 1].ravel()] = True
    for low in np.arange(1.0, .55, -.05):
        take = has & (c[o][:, 1] < low); gone = inner & (c[:, 1] < low - .02); total = len(F) + take.sum() - gone.sum() - (edge & (c[:, 1] < low)).sum()
        if total <= most: break
    else: return ""
    if take.sum() < 5: return ""
    T, of = F[o[take]], isle[pick[take]]; g, w = np.zeros((len(u), 3)), np.zeros((len(u), W.shape[1])); np.add.at(g, at[T], no[take][:, None]); g = norm(g); np.add.at(w, at[T], W[T]); w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    key, j = np.unique(np.c_[at[T].ravel(), np.repeat(of, 3)], axis=0, return_inverse=True); q = u[key[:, 0]]; uv = np.zeros((len(key), 2))
    for a in np.unique(key[:, 1]): r = key[:, 1] == a; s = isle == a; uv[r] = UV[s][cKDTree(X[s]).query(q[r], workers=4)[1]]
    n = g[key[:, 0]]; v = q - n * np.where(rim[key[:, 0]], .0008, .005)[:, None]; f = j.reshape(-1, 3)[:, ::-1] + len(V); F = np.vstack([F[~gone & ~(edge & (c[:, 1] < low))], f]); V, U, N, p, W = np.vstack([V, v]), np.vstack([U, uv]), np.vstack([N, -n]), np.r_[p, np.full(len(v), 3)], np.vstack([W, w[key[:, 0]]]); keep, F = np.unique(F, return_inverse=True)
    for a, x in zip("vfunpw", (V[keep], F.reshape(-1, 3), U[keep], N[keep], p[keep], W[keep])): z[f"{a}{k}"] = x
    z[f"_behind{k}"] = keep >= len(V) - len(v); return f"l{k} the inner side below %.2f m new, %d triangles for %d, now %d" % (low, take.sum(), gone.sum(), len(F))


def clear(z, k, look, pieces, folder, rounds=8):
    """in its own clips an under layer comes through what lies over it, a few square centimetres of a shirt at the hem of a cardigan or a knee through a coat: there, where it is covered when they
    stand at rest, it draws back by as much as it stood out; and what of a leg is not under it then pushes the coat or the skirt out. Gives the square centimetres before and after"""
    import json; from scipy.spatial import cKDTree; from bake import Scene, strewn; from mh import BI; from saddle import go
    P = json.load(open(folder + "people.json")); B = np.memmap(folder + P["files"]["moves"], "<f2", mode="r").reshape(P["bodies"], P["moments"], 24, 3, 4); L = next(l for l in P["looks"] if l["name"] == look["name"]); V, F, N, W, p = z[f"v{k}"], z[f"f{k}"], z[f"n{k}"], z[f"w{k}"], z[f"p{k}"]; W = W / W.sum(1, keepdims=True)
    of = p[F[:, 0]]; body = W[:, [BI[a + b] for a in ("uarm", "farm", "hand") for b in "LR"]].sum(1)[F].mean(1) < .4; clips = [L["clips"]["walk"], *L["clips"].get("stand", []), *L["clips"].get("talk", [])]
    M = [np.asarray(B[L["body"], P["clips"][c]["first"] + t], float) for c in dict.fromkeys(clips) for t in np.linspace(0, P["clips"][c]["moments"], 25 if c == clips[0] else 7)[:-1].astype(int)]; sums = []
    PT = np.array([[1, 1, 1], [2.2, .4, .4], [.4, 2.2, .4], [.4, .4, 2.2]]) / 3          # the middle alone misses a corner that stands out
    def beyond(v, m, i, o, rest=False):          # a leg looks any way, and hangs a hand behind the back of a coat: it is out where it lies before the nearest place of the cloth
        if id(o) not in strewn_:
            a, b = strewn(V, o, .012); at = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel()[o]; e = np.sort(at[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); w = o[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2); _, j, m_ = np.unique(e, axis=0, return_index=True, return_counts=True); w = V[w[j[m_ == 1]]]; h = np.linspace(0, 1, 12)[:, None, None]
            strewn_[id(o)] = a, b, cKDTree((w[None, :, 0] * (1 - h) + w[None, :, 1] * h).reshape(-1, 3)).query((V[o[a]] * b[..., None]).sum(1))[0] > .014 if len(w) else np.ones(len(a), bool)          # beside an edge of the cloth, or below its hem, nothing is before or behind it
        a, b, within = strewn_[id(o)]; X = (v[o[a]] * b[..., None]).sum(1); mo = norm(m[o].sum(1)); q = v[F[i]]; c = np.einsum("pk,nkj->npj", PT, q).reshape(-1, 3); d, j = cKDTree(X).query(c, distance_upper_bound=.2 if rest else .12); j = np.where(np.isfinite(d), j, 0); t = ((c - X[j]) * mo[a[j]]).sum(1); A = .5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) * 1e4
        return (np.isfinite(d) & (t < -.3 * d)).reshape(-1, 4) if rest else (np.zeros((len(i), 4), bool), (np.isfinite(d) & (t > .5 * d) & (t > .001) & within[j]).reshape(-1, 4), t.reshape(-1, 4), A, a[j].reshape(-1, 4))
    strewn_ = {}
    def test(v, m, i, o, line=False):
        if line == 2: return beyond(v, m, i, o)
        S = Scene(v, o); q = v[F[i]]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); A = .5 * np.linalg.norm(f, axis=1) * 1e4; f = norm(f) * np.sign((f * m[F[i]].sum(1)).sum(1))[:, None]; c = np.einsum("pk,nkj->npj", PT, q).reshape(-1, 3); f = np.repeat(-f if line else f, 4, 0); mo = norm(m[o].sum(1)); far = .012 if line else .15 if of[i[0]] > 2 else .04          # (trousers hang a hand behind the back of a coat)
        def meets(d, t_): j, _, _, t = S.hit(c + d * 1e-4, d, t_); return ((j >= 0) & ((mo[j] * f).sum(1) > .5)).reshape(-1, 4), t.reshape(-1, 4), j.reshape(-1, 4)          # the side of it that looks the same way: not the other leg, nor the far side of a fold
        up = S.hit(c + f * 1e-4, f, far)[0].reshape(-1, 4) >= 0 if not line else meets(f, far)[0]; dn, t, on = meets(-f, .012 if line else (.06, 0, .025, .10, .10)[of[i[0]]]); dn &= (t < .025) | (V[F[i]][..., 1].mean(1) < 1.25)[:, None]; return up, dn, t, A, on
    # the inner side of a jacket is a cloth of its own, looks at the body and has the outer one behind it
    q = V[F]; f = norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); f *= np.sign((f * N[F].sum(1)).sum(1))[:, None]; c = q.mean(1); done = z.pop(f"_behind{k}", np.zeros(len(V), bool)); inside = sides(pieces, V, F, N, (of == 3) & body)[0] | done[F].all(1); i = np.flatnonzero(inside); o = F[(of == 3) & body & ~inside]
    if len(i) and len(o):                                                      # and goes where that goes: with turns of its own it came through at every step of a long coat
        S = Scene(V, o); j = np.unique(F[i]); h, a, b, t = S.hit(V[j] + N[j] * 2e-3, -N[j], .035); ok = (h >= 0) & ((norm(N[o].sum(1))[h] * -N[j]).sum(1) > .3); w = np.stack([1 - a - b, a, b], 1)[..., None]; new = (W[o[h]] * w).sum(1); d, m_ = cKDTree(V[np.unique(o)]).query(V[j], 3); m_ = np.unique(o)[m_]; d = 1 / np.maximum(d, 1e-5); near = (W[m_] * d[..., None]).sum(1) / d.sum(1)[:, None]; W = W.copy(); W[j] = np.where((ok & (d.max(1) < 2e4))[:, None], new, near); W[done] = z[f"w{k}"][done]; z[f"w{k}"] = W
    side = np.zeros(len(V)); side[np.unique(F[i])] = 1; u, same = np.unique(np.c_[np.round(V, 5), side], axis=0, return_inverse=True); same = same.ravel(); g = np.zeros((len(u), 3)); np.add.at(g, same, N); way = norm(g)[same] * np.where(side > 0, 1, -1)[:, None]; back = np.zeros(len(u)); best = (back, back)
    _, at, many = np.unique(u[:, :3], axis=0, return_inverse=True, return_counts=True); most = np.where(many[at.ravel()] > 1, 0., np.where(u[:, 3] > 0, .012, .008 + .034 * smooth(1.34, 1.22, u[:, 1])))          # where the two sides meet at the hem nothing moves: no slit; an inner side has no room, there may be a skirt under it; nor has a collar at the neck
    skirt = sides(pieces, V, F, N, (of == 3) & body, True)[1] & ~sides(pieces, V, F, N, (of == 3) & body)[1] & ~inside; coat = (of == 3) & body & ~inside & ~skirt; over = skirt | coat | (of == 2) & body & any(q["kind"] == "dress" for q in pieces); top, legs, skin = ((of == a) & body for a in (2, 4, 0)); skin &= V[F][..., 1].max(1) > .16          # (feet stay as they are)
    pairs = [(np.flatnonzero(a), F[b], False) for a, b in ((top, coat), (top, skirt), (skirt, coat), (skirt, top), (legs, top), (skin, top | legs)) if a.any() and b.any()]; pairs += [(np.flatnonzero(a), F[b], 2) for a, b in ((legs, over), (skin & (V[F][..., 1].max(1) < .95), over)) if a.any() and b.any()]; new = i[~done[F[i]].all(1)]; pairs += [(new, o, True)] if len(new) and len(o) else []; covered = [beyond(V, N, i, o, True) if l == 2 else test(V, N, i, o, l)[0] for i, o, l in pairs]
    link = np.unique(np.sort(same[F][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0); reach = np.linalg.norm(u[link[:, 0], :3] - u[link[:, 1], :3], axis=1)
    leg_ = np.zeros(len(u), bool); leg_[same[F[legs]].ravel()] = True; bare = np.zeros(len(u), bool); bare[same[F[skin]].ravel()] = True; most = np.where(leg_, np.minimum(most, .026), np.where(bare & (most > 0), .016 + .026 * smooth(1.34, 1.22, u[:, 1]), most))          # trousers keep their form at the opening of a coat
    # the cloth over the legs: how far out it is pushed. Its inner side and what sits on it goes with the nearest place of it
    mine = np.unique(same[F[over]]) if over.any() else np.zeros(0, int); free = np.zeros(len(u)); near = np.full(len(u), -1); push = np.zeros(len(u)); away = np.zeros((len(V), 3))
    if len(mine):
        free[mine] = .07 * smooth(.98, .74, u[mine, 1]); on = np.unique(same[F[(of == 3) | over]]); near[on] = mine[cKDTree(u[mine, :3]).query(u[on, :3])[1]]; g_ = norm(g * [1, 0, 1] + 1e-12); hold = near[same]
        # which way is out is the same for a hand's breadth of it: at a front edge each corner looked elsewhere
        a_ = np.zeros(len(u), bool); a_[mine] = True; l_ = link[a_[link].all(1)]
        for _ in range(25): n_ = g_ * .5; np.add.at(n_, l_[:, 0], g_[l_[:, 1]]); np.add.at(n_, l_[:, 1], g_[l_[:, 0]]); g_ = norm(n_ + 1e-12)
        away = np.where((hold >= 0)[:, None], g_[hold], 0)
    def shape(back, push): return V + way * back[same][:, None] + away * push[hold][:, None] if len(mine) else V + way * back[same][:, None]
    for r in range(rounds + 1):
        add, out = np.zeros(len(u)), np.zeros(len(u)); total = 0
        for m in M:
            v, n = go(m, W, shape(back, push), N)
            for (i, o, l), cov in zip(pairs, covered):
                up, dn, t, A, on = test(v, n, i, o, l); b = cov & ~up & dn; total += (A[:, None] * b)[:, :].sum() / 4
                if r > 0 and l != 1 and (A[:, None] * b).sum() > 8:
                    for c in range(3): np.maximum.at(out, same[o[on[b]][:, c]], .8 * t[b] + .005)
                d = np.where(b, t + .0025, 0).max(1); b = d > 0
                for c in range(3): np.maximum.at(add, same[F[i[b]][:, c]], d[b])
        sums.append(total / len(M)); best = (back, push) if r == 0 or total / len(M) < .8 * min(sums[:-1]) - .3 else best          # (nothing is pushed about for a fingernail)
        if r == rounds or total < .3 * len(M): break
        wide = add.copy()                                                          # what lies beside it follows by half: no step in the cloth
        for a, b in ((0, 1), (1, 2), (2, 0)): np.maximum.at(wide, same[F[:, a]], .5 * add[same[F[:, b]]]); np.maximum.at(wide, same[F[:, b]], .5 * add[same[F[:, a]]])
        inner = np.zeros(len(u), bool)
        for (i, _, _), cov in zip(pairs, covered): inner[same[F[i[cov.any(1)]]].ravel()] = True
        back = np.minimum(back + wide * inner, most)
        for _ in range(8): slope = back[link] - .6 * reach[:, None]; new = back.copy(); np.maximum.at(new, link[:, 0], slope[:, 1]); np.maximum.at(new, link[:, 1], slope[:, 0]); back = np.minimum(new, most)          # a dent and no step, also where it comes out from under the cloth
        if out.any():
            push = np.minimum(push + np.minimum(out, .02), free)
            for _ in range(12): slope = push[link] - .35 * reach[:, None]; new = push.copy(); np.maximum.at(new, link[:, 0], slope[:, 1]); np.maximum.at(new, link[:, 1], slope[:, 0]); push = np.minimum(new, free)
    # where a shirt was drawn back from under a coat the skin has to follow, or it shows in a few brown specks: only that pair once more, and to the end
    two = [(q_, c) for q_, c in zip(pairs, covered) if len(q_[0]) and skin[q_[0][0]] and q_[2] is False]; back, push = best; spots = []
    if two:
        from scipy.spatial import cKDTree; (i, o, _), cov = two[0]; co = np.unique(same[o]); room = np.where(bare & (many[at.ravel()] < 2), np.maximum(most, back[co[cKDTree(u[co, :3]).query(u[:, :3])[1]]] + .010), 0); held = back.copy(); least = 1e9
        for r in range(7):
            add = np.zeros(len(u)); total = 0
            for m in M: v, n = go(m, W, shape(held, push), N); up, dn, t, A, _ = test(v, n, i, o); b = cov & ~up & dn; total += (A[:, None] * b).sum() / 4; d = np.where(b, t + .0025, 0).max(1); b = d > 0; [np.maximum.at(add, same[F[i[b]][:, c]], d[b]) for c in range(3)]
            spots.append(total / len(M))
            if spots[-1] < least: least = spots[-1]; back = held.copy()
            if spots[-1] < .02: break
            wide = add.copy()
            for a, b in ((0, 1), (1, 2), (2, 0)): np.maximum.at(wide, same[F[:, a]], .5 * add[same[F[:, b]]]); np.maximum.at(wide, same[F[:, b]], .5 * add[same[F[:, a]]])
            only = np.zeros(len(u), bool); only[same[F[i[cov.any(1)]]].ravel()] = True; held = np.maximum(held, np.minimum(held + wide * only, room))
        best = (back, push)
    X = z[f"v{k}"] = shape(*best); last = min(sums); cloth = skirt.copy()
    if os.environ.get("SPOTS"): print(look["name"], k, "skin through the shirt", np.round(spots, 2), flush=True)
    if any(q["kind"] == "dress" for q in pieces): cloth |= (of == 2) & body & (X[F][..., 1].max(1) < .95)
    if cloth.any():
        # a skirt is closed all round, and what of the leg comes out through it at a long step is not missed inside: that much of the leg is left out, unless it is seen under the hem at another moment
        hem = X[F[cloth]][..., 1].min() + .06; i = np.flatnonzero(np.isin(of, (0, 4)) & body & (X[F][..., 1].max(1) < .9) & (X[F][..., 1].min(1) > hem)); out, seen = np.zeros(len(i), bool), np.zeros(len(i), bool); T = [np.asarray(B[L["body"], P["clips"][clips[0]]["first"] + t], float) for t in range(P["clips"][clips[0]]["moments"])]
        for m in T:
            v, n = go(m, W, X, N); S = Scene(v, F[cloth]); mo = norm(n[F[cloth]].sum(1)); q = v[F[i]]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); f = f * np.sign((f * n[F[i]].sum(1)).sum(1))[:, None]; h = norm(f * [1, 0, 1] + 1e-12); c = q.mean(1); a = S.hit(c + h * 1e-4, h, .6)[0] < 0; b = S.hit(c - h * 1e-4, -h, .25)[0]; out |= a & (b >= 0) & ((mo[b] * h).sum(1) > .4); seen |= a & (b < 0)
        keep = np.ones(len(F), bool); keep[i[out & ~seen]] = False; z[f"f{k}"] = F[keep]; last = 0
        for m in M:
            v, n = go(m, W, X, N)
            for (i, o, l), cov in zip(pairs, covered): up, dn, t, A, _ = test(v, n, i, o, l); last += (A[:, None] * (cov & ~up & dn) * keep[i][:, None]).sum() / 4 / len(M)
    return sums[0], last


def one(a):
    n, again, folder = a; from bake import lift; from face import faces; from looks import LOOKS; from riders import RIDERS
    f = WORK + f"baked/{n}/baked.npz"; g = WORK + f"baked/{n}/touch.npz"; z = dict(np.load(f)); names = [q + k for q in PICTURES for k in "01"]; o = []
    if again and "touch" in z: z |= dict(np.load(g)); z.pop("touch"); z.pop("clear", None)
    look = next(l for l in LOOKS + list(RIDERS) if l["name"] == n)
    P = pickle.load(open(WORK + f"made/{n}.pkl", "rb"))["pieces"]
    if "touch" not in z:
        np.savez(g + ".new.npz", **{q: z[q] for q in names}); os.replace(g + ".new.npz", g); lift(P[0], look); was = z["colour0"]; touch(z, P[0], look); o.append(" and ".join({q for q in (faces(z, k, P, look) for k in (0, 1)) if q}) + ", "); [(eyes(z, k, P[0], look), edged(z, k, P), under(z, k, P)) for k in (0, 1)]; o.append("%.2f %% of the picture" % (100 * (np.abs(z["colour0"] - was).max(-1) > .01).mean()))
    if folder and "clear" not in z: [(trimmed(z, k, P), calmed(z, k, P), narrow(z, k, P), swing(z, k, P), evened(z, k, P)) for k in (0, 1)]; o += [relined(z, k, P) for k in (0, 1)]; o.append("through the cloth, cm2 a moment: " + ", ".join("%.1f -> %.1f" % clear(z, k, look, P, folder) for k in (0, 1))); z["clear"] = 1
    for k in "01": z.pop("_behind" + k, None)
    if o: np.savez(f + ".new.npz", **z); os.replace(f + ".new.npz", f)
    return n + ": " + ("; ".join(q for q in o if q) or "has it")


if __name__ == "__main__":
    a = [n for n in sys.argv[1:] if not n.startswith("-") and not n.endswith("/")]
    with ProcessPoolExecutor(min(int(os.environ.get("N", 6)), len(a))) as e:
        for r in e.map(one, [(n, "--again" in sys.argv, next((n for n in sys.argv[1:] if n.endswith("/")), "")) for n in a]): print(r, flush=True)
