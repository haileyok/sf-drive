"""Hair as cards: hair.py <person> -> WORK/<person>_hair.npz: v n t (along the hair) uv, occ (0 deep inside, 1 on top), root (0 at the skin, 1 at the tip), tail (0 on the head, then 0..1 down the tail), tint; f; band: the tie.
   A layer on the scalp that closes everything, locks over it running to the tie, a tail, loose locks before the ears, short hair along the edge, single hairs that stand off, brows, lashes."""
import sys, os
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
from skin import L68, hairline
import texel as T

COLS = 8
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Skull:
    """the head under the hair as a distance from its middle by direction: ears and face left out, smooth"""
    def __init__(s, v, l):
        s.c = np.array([0, -.035, 1.535]); ear = [v[np.argmax(v[:, 0] * k * (v[:, 2] > 1.47))] for k in (-1, 1)]; s.ear = ear
        ok = (v[:, 2] > 1.455) & (np.min([np.linalg.norm(v - e, axis=1) for e in ear], 0) > .034) & ((v[:, 1] > -.10) | (v[:, 2] > l[27][2] * 1e-3 + .02)); p = v[ok] - s.c; r = np.linalg.norm(p, axis=1)
        s.L = 9; A = s.basis(p / r[:, None]); reg = np.concatenate([[1e-4 * (1 + k * k) ** 2] * (2 * k + 1) for k in range(s.L + 1)]); s.w = np.linalg.solve(A.T @ A + np.diag(reg * len(r)), A.T @ r)
        print("skull fits to %.2f mm" % (np.abs(A @ s.w - r).mean() * 1e3))

    def basis(s, d):
        from scipy.special import sph_harm_y
        th, ph = np.arccos(np.clip(d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0]); o = []
        for l in range(s.L + 1):
            for m in range(-l, l + 1): y = sph_harm_y(l, abs(m), th, ph); o.append(y.real if m >= 0 else y.imag)
        return np.stack(o, -1)

    def r(s, d): return s.basis(d) @ s.w
    def at(s, d, off=0.): return s.c + d * (s.r(d) + off)[..., None]
    def normal(s, d, e=.03):
        a = unit(np.cross(d, [0, .3, 1.])); b = np.cross(d, a); p = lambda q: s.at(unit(q)); return unit(np.cross(p(d + a * e) - p(d - a * e), p(d + b * e) - p(d - b * e)))


class Mesh:
    def __init__(s): s.v, s.n, s.t, s.uv, s.occ, s.root, s.tail, s.tint, s.fade, s.f, s.k = [[] for _ in range(11)]; s.at = 0

    def strip(s, p, side, nor, w, col, occ, root=(0, 1), tail=None, tint=0., curl=.0, vr=(0., 1.), cols=3, flip=False, u=(0., 1.), fade=None):
        """p (m,3): the middle line; side: across, nor: outwards; w: width (m)"""
        m = len(p); a = np.linspace(-1, 1, cols); t = unit(np.gradient(p, axis=0)); side = unit(side - t * (side * t).sum(-1, keepdims=True)); w = np.broadcast_to(w, m)
        h = (1 - a * a)[None, :, None] * curl * w[:, None, None]; V = p[:, None] + side[:, None] * (a[None, :, None] * w[:, None, None] * .5) + nor[:, None] * h
        N = unit(nor[:, None] + side[:, None] * a[None, :, None] * .45); q = np.linspace(0, 1, m); uu = np.linspace(*(u if not flip else u[::-1]), cols)
        s.v.append(V.reshape(-1, 3)); s.n.append(N.reshape(-1, 3)); s.t.append(np.repeat(t, cols, 0)); s.uv.append(np.stack(np.broadcast_arrays((col + .5 + (uu[None] - .5) * .97) / COLS, 1 - (vr[0] + (vr[1] - vr[0]) * q[:, None])), -1).reshape(-1, 2))
        k = m * cols; s.occ.append(np.repeat(np.broadcast_to(occ, m), cols)); s.root.append(np.repeat(root[0] + (root[1] - root[0]) * q, cols)); s.tail.append(np.repeat(np.zeros(m) if tail is None else tail, cols)); s.tint.append(np.full(k, tint)); s.fade.append(np.ones(k) if fade is None else np.repeat(fade, cols))
        i = np.arange(m - 1)[:, None] * cols + np.arange(cols - 1)[None] + s.at; i = i.ravel(); s.f.append(np.concatenate([np.stack([i, i + 1, i + cols], 1), np.stack([i + 1, i + cols + 1, i + cols], 1)])); s.k.append(np.full(len(i) * 2, col)); s.at += k

    def out(s):
        c = lambda a, d=np.float32: np.concatenate(a).astype(d); v, n, f = c(s.v), c(s.n), c(s.f, np.int32); a, b, d = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        w = (np.cross(b - a, d - a) * n[f].sum(1)).sum(1) < 0; f[w] = f[w][:, ::-1]                  # front towards the outside
        return dict(v=v, n=n, t=c(s.t), uv=c(s.uv), occ=c(s.occ), root=c(s.root), tail=c(s.tail), tint=c(s.tint), fade=c(s.fade), f=f, col=c(s.k, np.int32))


def slerp(a, b, t):
    w = np.arccos(np.clip(a @ b, -1, 1)); return (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)


def wavy(rg, m, amp, waves):
    t = np.linspace(0, 1, m); return amp * sum(rg.normal() / k * np.sin(2 * np.pi * (waves * k * t + rg.random())) for k in (1, 2.3)) * np.clip(t * 5, 0, 1)


def build(name):
    H = PEOPLE[name]["hair"]; rg = np.random.default_rng(H["seed"]); D = np.load(f"{WORK}/{name}_head.npz"); head = D["v"][:11248]; l = D["v"][L68] * 1e3; S = Skull(head, l); M = Mesh()
    tie = unit(np.array([0, 1, H.get("tie", .12)])); P0 = S.at(tie, .009); ears = S.ear; back = unit(np.array([0, 1, .10]))
    inside = lambda p: hairline((p * 1e3).reshape(1, -1, 3), l)[0]                                     # mm behind the edge of the hair
    up = unit(np.cross([1., 0, 0], tie) * np.sign(np.cross([1., 0, 0], tie)[2])); right = np.array([1., 0, 0])

    def over_ear(p, lift=.004):
        """hair that comes from the temple passes above the ear, not through it"""
        for e in ears:
            near = (p[:, 0] * e[0] > 0) & (np.abs(p[:, 1] - e[1]) < .034); top = e[2] + .012 + .030 * np.sqrt(np.clip(1 - ((p[:, 1] - e[1]) / .034) ** 2, 0, 1)) - .010
            z = np.where(near, np.maximum(p[:, 2], top), p[:, 2]); p = np.stack([p[:, 0], p[:, 1], z], 1)
        d = unit(p - S.c); r = np.linalg.norm(p - S.c, axis=1); return d

    def on_head(d0, m, lift, sway=0., stop=.012, rise=.012):
        """from a root over the skull into the tie; returns places, normals, sides"""
        w = np.arccos(np.clip(d0 @ tie, -1, 1)); g = np.linspace(0, 1, m) ** .92; d = slerp(d0, tie, g * max(.3, 1 - stop / max(w * .09, .02))); L = w * .092
        if d0[1] < .2: d = over_ear(S.at(d))
        x = np.cross(d, unit(np.gradient(d, axis=0))); d = unit(d + x * wavy(rg, m, sway, .8)[:, None]); q = g * L
        o = .0012 + lift * np.clip(q / rise, 0, 1) ** .7 * np.clip((L - q) / .03 + .45, 0, 1); p = S.at(d, o); n = S.normal(d); return p, n, np.cross(n, unit(np.gradient(p, axis=0)))

    # the layer on the scalp: rays round the tie, dense, soft at the edge of the hair (its own column has short hair there)
    NR = 120; ang = np.linspace(0, 2 * np.pi, NR + 1)[:-1]; rays = []
    for a in ang:
        c = np.cos(a) * right + np.sin(a) * up; t = np.radians(np.arange(4, 178, .7)); d = np.cos(t)[:, None] * tie + np.sin(t)[:, None] * c; h = inside(S.at(d)); i = np.flatnonzero(h < -1.5); i = i[0] if len(i) else len(t) - 1; rays.append(t[max(i, 3)])
    rays = np.array(rays); rays = np.minimum(np.minimum(rays, np.roll(rays, 1) + .07), np.roll(rays, -1) + .07); n = 15; grid = []
    for k, a in enumerate(np.r_[ang, 2 * np.pi]):
        c = np.cos(a) * right + np.sin(a) * up; e = rays[k % NR]; t = np.r_[np.linspace(e, e - .12, 5)[:-1], np.linspace(e - .12, .07, n - 4)]; d = np.cos(t)[:, None] * tie + np.sin(t)[:, None] * c; grid.append((d, e))
    for k in range(NR):
        d0, d1 = grid[k][0], grid[k + 1][0]; p = np.stack([S.at(d, .0015 + .0015 * np.clip(np.arange(n) / 5, 0, 1)) for d in (d0, d1)], 1); fd = np.clip((inside(p) + 1.) / 9, 0, 1); nn = np.stack([S.normal(d) for d in (d0, d1)], 1); tt = unit(np.gradient(p, axis=0)); u0 = (k * .37) % .70; L = np.linalg.norm(np.diff(p[:, 0], axis=0), axis=1).sum(); q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, 0], axis=0), axis=1))]; q /= q[-1]
        M.v.append(p.reshape(-1, 3)); M.n.append(nn.reshape(-1, 3)); M.t.append(tt.reshape(-1, 3)); M.uv.append(np.stack([(.05 + (u0 + np.array([0, .2]))[None].repeat(n, 0)) / COLS, 1 - np.broadcast_to((.02 + q * min(L / .16, .95))[:, None], (n, 2))], -1).reshape(-1, 2)); M.occ.append(np.full(n * 2, .18)); M.root.append(np.repeat(q * .5, 2)); M.tail.append(np.zeros(n * 2)); M.tint.append(np.full(n * 2, 0.)); M.fade.append(fd.ravel())
        i = np.arange(n - 1) * 2 + M.at; M.f.append(np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)])); M.k.append(np.zeros((n - 1) * 2)); M.at += n * 2
    # roots: along the edge first, then rows behind it
    N = 4000; g = np.arange(N) + .5; ph = np.pi * (1 + 5 ** .5) * g; z = 1 - 2 * g / N; dirs = np.stack([np.cos(ph) * np.sqrt(1 - z * z), np.sin(ph) * np.sqrt(1 - z * z), z], 1); hs = inside(S.at(dirs)); w = np.arccos(np.clip(dirs @ tie, -1, 1)); ok = (hs > -1.5) & (w > .16); dirs, hs, w = dirs[ok], hs[ok], w[ok]

    def pick(sel, dist, most):
        c = np.flatnonzero(sel); rg.shuffle(c); got = []
        for i in c:
            if all(np.linalg.norm(dirs[i] - dirs[j]) > dist for j in got): got.append(i)
            if len(got) >= most: break
        return got
    kt = rg.normal(0, 1, (4, 40))

    def shade(d, own=.35):
        """lighter and darker locks that run on from card to card: by the way round the tie"""
        a = (np.arctan2(d @ up, d @ right) / (2 * np.pi)) % 1; o = 0
        for k, m in enumerate((9, 23, 40)): q = a * m; i = int(q); f = q - i; f = f * f * (3 - 2 * f); o += (kt[k, i % m] * (1 - f) + kt[k, (i + 1) % m] * f) * (.6, .55, .4)[k]
        return o + own * rg.normal()

    def rootfade(p, a=.004, b=.014): q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return np.clip(.12 + q / rg.uniform(a, b), 0, 1)
    crown = lambda d: np.clip(d[2], 0, 1) ** 1.5 * H.get("lift", .009)
    first = pick(hs < 5, .13, 60)
    for i in first:                                            # the visible front row: full locks, two on each root
        for c, ex, wd in ((1, 0, .026), (2, .0022, .021)):
            L = w[i] * .092; m = max(6, int(L / .013)); p, nn, sd = on_head(unit(dirs[i] + rg.normal(0, .02, 3)), m, .0035 + ex + crown(dirs[i]), .035); q = np.linspace(0, 1, m); M.strip(p, sd, nn, wd * (1 - .70 * q ** 1.3), c, .55 + 12 * ex * 10 * .5, tint=shade(dirs[i]), curl=.10, vr=(.0, min(.95, L / .19)), flip=rg.random() < .5, root=(0, .6), fade=rootfade(p, .010, .022))
    for sel, dist, most, cs, lay, oc, wd in (((hs >= 5) & (hs < 40), .15, 60, (1, 2), .0050, .72, .024), ((hs >= 40), .20, 45, (1, 2, 3), .0062, .85, .022), ((hs < 60), .22, 34, (3, 4), .0085, 1., .024)):
        for i in pick(sel, dist, most):
            L = w[i] * .092; m = max(5, int(L / .013)); p, nn, sd = on_head(dirs[i], m, lay + crown(dirs[i]) + abs(rg.normal(0, .0012)), .05); q = np.linspace(0, 1, m); M.strip(p, sd, nn, wd * (1 - .72 * q ** 1.3), rg.choice(cs), oc, tint=shade(dirs[i]), curl=.12, vr=(.0, min(.95, L / .19)), flip=rg.random() < .5, root=(0, .6), fade=rootfade(p, .010, .022))
    for i in pick(hs > 3, .24, 26):                            # single hairs that stand off
        L = w[i] * .092; m = max(6, int(L / .014)); p, nn, sd = on_head(dirs[i], m, .010 + crown(dirs[i]) + rg.uniform(0, .007), .10, rise=.05); M.strip(p, sd, nn, .026, 5, 1., tint=rg.normal(), vr=(0, 1), cols=2)
    # short hair along the edge: brow and temples combed back, nape hanging
    edge = np.flatnonzero((hs < 3.5) & (hs > -1.)); rg.shuffle(edge); got = []
    for i in edge:
        if all(np.linalg.norm(dirs[i] - dirs[j]) > .060 for j in got): got.append(i)
    for i in got:
        nape = dirs[i][1] > .35; d0 = unit(dirs[i] - (0 if nape else .025) * unit(tie - dirs[i] * (tie @ dirs[i]))); L = rg.uniform(.014, .030); m = 5
        if nape: way = unit(np.array([rg.normal(0, .35), .25, -1]))
        else: way = unit(unit(tie - d0 * (tie @ d0)) + rg.normal(0, .30, 3))
        t = np.linspace(0, 1, m); d = unit(d0 + way * (t * L / .095)[:, None]); p = S.at(d, .0008 + (.004 + .006 * rg.random()) * t ** 1.5); nn = S.normal(d); M.strip(p, np.cross(nn, way), nn, .020, 6, .7, root=(0, .5), tint=rg.normal() * .5 - .4, vr=(0, .95), cols=2)
    # loose locks before the ears
    for sg in (-1, 1):
        for k in range(H.get("loose", 4)):
            y0 = rg.uniform(-.098, -.070); cand = np.flatnonzero((dirs[:, 0] * sg > .55) & (hs < 7)); r0 = S.at(dirs[cand]); j = cand[np.argmin(np.linalg.norm(r0 - [sg * .072, y0, 1.565 + .02 * rg.normal()], axis=1))]; a = S.at(dirs[j], .002)
            ln = rg.uniform(.75, 1.1); b = a + [sg * .016, -.004, .004]; c = np.array([sg * (.088 + .006 * rg.normal()), a[1] - .008 + .006 * rg.normal(), 1.50]); e = np.array([sg * (.071 + .008 * rg.normal()), a[1] + .004 + .010 * rg.normal(), 1.50 - .085 * ln])
            t = np.linspace(0, 1, 13)[:, None]; p = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * e; p[:, 0] += wavy(rg, 13, .003, 1.3); p[:, 1] += wavy(rg, 13, .005, 1.1); tw = rg.uniform(-.6, .6) + np.linspace(0, rg.normal(0, .8), 13); out = np.array([sg * 1., -.25, 0]); fr = np.cross(unit(np.gradient(p, axis=0)), out)
            sd = np.cos(tw)[:, None] * fr + np.sin(tw)[:, None] * out; M.strip(p, sd, np.cross(unit(np.gradient(p, axis=0)), sd) * -1, .013 * (1 - .55 * t[:, 0]), (2, 3, 3, 4)[k % 4], .95, tint=.4 + rg.normal() * .6, curl=.15, vr=(0, .98))
    # the tail
    kp = rg.normal(0, 1, 13); Lt = H.get("length", .36); B = [P0 - back * .004, P0 + back * .040 + [0, 0, .004], P0 + [0, .050, -.085], P0 + [0, .030, -Lt + .02]]; m = 17; t = np.linspace(0, 1, m)[:, None]
    mid = (1 - t) ** 3 * B[0] + 3 * (1 - t) ** 2 * t * B[1] + 3 * (1 - t) * t * t * B[2] + t ** 3 * B[3]; tg = unit(np.gradient(mid, axis=0)); ex = np.tile(right, (m, 1)); ey = np.cross(tg, ex); R = np.interp(t[:, 0], [0, .07, .2, .42, .72, 1], [.0090, .0108, .0230, .0330, .0325, .0190]) * H.get("volume", 1)
    def tail(phi, rho, wd, c, oc, spread=0., ln=1., n=m):
        q = t[:, 0]; ph_ = phi + wavy(rg, m, .22, .9) + q * rg.normal(0, .25); rr = np.clip(rho + wavy(rg, m, .10, 1.4) + spread * q, 0, 1.6) * R; p = mid + ex * (np.cos(ph_) * rr * 1.18)[:, None] + ey * (np.sin(ph_) * rr * .88)[:, None]; wv = H.get('wave', .0095) * np.clip((q - .12) / .4, 0, 1) * rg.uniform(.7, 1.3); th = 2 * np.pi * H.get('turns', 1.9) * q + phi * .8 + rho * 2 + rg.normal(0, .35); g = p + ex * (np.cos(th) * wv)[:, None] + ey * (np.sin(th) * wv)[:, None]; k = np.linspace(0, ln, n); p = np.stack([np.interp(k, q, g[:, j]) for j in range(3)], 1); nn = np.stack([np.interp(k, q, (ex * np.cos(ph_)[:, None] + ey * np.sin(ph_)[:, None])[:, j]) for j in range(3)], 1)
        T_ = unit(np.gradient(p, axis=0)); nn = unit(nn - T_ * (nn * T_).sum(-1, keepdims=True)); ww = wd * np.interp(k, [0, .07, .25, .7, 1], [.42, .46, .85, 1, .62]); M.strip(p, np.cross(nn, T_), nn, ww, c, oc * np.interp(k, [0, .1, .3], [.55, .75, 1]), root=(.35, 1), tail=k * .98 + .02, tint=.8 * np.interp((phi / (2 * np.pi)) % 1 * 12, np.arange(13), np.r_[kp[:12], kp[0]]) + .4 * rg.normal(), curl=.16, vr=(.0, 1.), flip=rg.random() < .5)
    for k in range(16): tail(k / 16 * 2 * np.pi + rg.normal(0, .2), .30, .026, 1, .30, ln=rg.uniform(.62, .86))
    for k in range(26): tail(k / 26 * 2 * np.pi + rg.normal(0, .15), .72, .025, rg.choice([1, 2]), .60, ln=rg.uniform(.62, .95))
    for k in range(34): tail(k / 34 * 2 * np.pi + rg.normal(0, .12), .97, .021, rg.choice([2, 2, 3]), .88, spread=rg.normal(0, .12), ln=rg.uniform(.58, 1.0))
    for k in range(18): tail(rg.uniform(0, 6.28), 1.10, .022, rg.choice([3, 4]), 1., spread=rg.uniform(0, .3), ln=rg.uniform(.7, 1.05))
    for k in range(12): tail(rg.uniform(0, 6.28), 1.15, .026, 5, 1., spread=rg.uniform(.1, .7), ln=rg.uniform(.6, 1.05))
    hair = M.out(); print("hair", len(hair["v"]), "corners", len(hair["f"]), "triangles")
    # brows: short cards along the bone, hairs growing outwards and up, flatter at the end
    M = Mesh(); tr = cKDTree(head); hn = T.normals(head, D["f"][:11144])
    for ids, sg in ((range(17, 22), -1), (range(26, 21, -1), 1)):
        c = l[list(ids)] / 1e3; c = c[::-1]; k = np.linspace(0, 1, 5); q = np.linspace(0, 1, 15)      # from the nose outwards
        for a in q:
            for row in (-1, 0, 1):
                if a > .82 and row: continue
                b = np.array([np.interp(a, k, c[:, j]) for j in range(3)]) + [rg.normal(0, .0006), 0, .0006 + row * .0024 * (1 - .75 * a)]; r = np.radians(np.interp(a, [0, .15, .5, 1], [72, 52, 24, -8]) - row * 16 + rg.normal(0, 7)); way = np.array([sg * np.cos(r), .25 * a, np.sin(r)]); ln = np.interp(a, [0, .3, 1], [.0072, .0092, .0070]); p = b + way * np.linspace(-.12, .88, 4)[:, None] * ln
                i = tr.query(p)[1]; nn = hn[i]; p = p - nn * ((p - head[i]) * nn).sum(1)[:, None] + nn * np.array([.0001, .0006, .0010, .0011])[:, None]; M.strip(p, np.cross(nn, way), nn, .0085, 6, .8, vr=(.02, .98), cols=2, tint=-.3 + rg.normal() * .3, u=(0, 1))
    b = M.out(); print("brows", len(b["f"]))
    # lashes: ICT's strips, which follow the lids when they close
    f, u = D["f"][25304:26384], D["u"][25304:26384] - [6, 0]; ids = np.unique(f[f >= 0]); m = np.full(len(D["v"]), -1); m[ids] = np.arange(len(ids)); uv = np.zeros((len(ids), 2))
    for j in range(4): k = f[:, j] >= 0; uv[m[f[k, j]]] = u[k, j]
    np.savez(f"{WORK}/{name}_hair.npz", **{"h_" + k: a for k, a in hair.items()}, **{"b_" + k: a for k, a in b.items()}, l_ids=ids, l_uv=uv, l_f=T.tri(np.where(f >= 0, m[f.clip(0)], -1))[0], tie=P0, tie_way=back, mid=mid)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "girl")
