"""Hair as cards: hair.py <person> -> WORK/<person>_hair.npz: v n t (along the hair) uv, occ (0 deep inside, 1 on top), root (0 at the skin, 1 at the tip), tail (0 on the head, then 0..1 down the tail), tint; f; band: the tie.
   A layer on the scalp that closes everything, locks over it running to the tie, a tail, loose locks before the ears, short hair along the edge, single hairs that stand off, lashes.
   The finest hairs along the edge and the brows are in the skin's picture (skin.py)."""
import sys, os
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
from skin import L68, hairline, off_ear, ears_middle
import texel as T

COLS = 8
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Skull:
    """the head under the hair as a distance from its middle by direction: ears and face left out, smooth"""
    def __init__(s, v, l):
        s.c = np.array([0, -.035, 1.535]); ear = [v[np.argmax(v[:, 0] * k * (v[:, 2] > 1.47))] for k in (-1, 1)]; s.ear = ear
        ok = (v[:, 2] > 1.455) & (np.min([np.linalg.norm(v - e, axis=1) for e in ear], 0) > .034) & ((v[:, 1] > -.10) | (v[:, 2] > l[27][2] * 1e-3 + .016)); p = v[ok] - s.c; r = np.linalg.norm(p, axis=1)
        s.L = 9; A = s.basis(p / r[:, None]); reg = np.concatenate([[1e-4 * (1 + k * k) ** 2] * (2 * k + 1) for k in range(s.L + 1)]); s.w = np.linalg.solve(A.T @ A + np.diag(reg * len(r)), A.T @ r)
        s.res = r - A @ s.w; s.tree = cKDTree(p / r[:, None])           # what the smooth shape misses is added back, blurred over 4 mm
        print("skull fits to %.2f mm" % (np.abs(A @ s.w - r).mean() * 1e3))

    def basis(s, d):
        from scipy.special import sph_harm_y
        th, ph = np.arccos(np.clip(d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0]); o = []
        for l in range(s.L + 1):
            for m in range(-l, l + 1): y = sph_harm_y(l, abs(m), th, ph); o.append(y.real if m >= 0 else y.imag)
        return np.stack(o, -1)

    def r(s, d):
        q, i = s.tree.query(d, 24); w = np.exp(-(q / .045) ** 2) + 1e-6; far = np.clip((.10 - q[..., 0]) / .05, 0, 1); return s.basis(d) @ s.w + far * np.clip((w * s.res[i]).sum(-1) / w.sum(-1), -.005, .005)
    def at(s, d, off=0.): return s.c + d * (s.r(d) + off)[..., None]
    def normal(s, d, e=.03):
        a = unit(np.cross(d, [0, .3, 1.])); b = np.cross(d, a); p = lambda q: s.at(unit(q)); return unit(np.cross(p(d + a * e) - p(d - a * e), p(d + b * e) - p(d - b * e)))


class Mesh:
    def __init__(s): s.v, s.n, s.t, s.uv, s.occ, s.root, s.tail, s.tint, s.fade, s.f, s.k = [[] for _ in range(11)]; s.at = 0

    def strip(s, p, side, nor, w, col, occ, root=(0, 1), tail=None, tint=0., curl=.0, vr=(0., 1.), cols=3, flip=False, u=(0., 1.), fade=None, bow=.20):
        """p (m,3): the middle line; side: across, nor: outwards; w: width (m)"""
        m = len(p); a = np.linspace(-1, 1, cols); t = unit(np.gradient(p, axis=0)); side = unit(side - t * (side * t).sum(-1, keepdims=True)); w = np.broadcast_to(w, m)
        h = (1 - a * a)[None, :, None] * curl * w[:, None, None]; V = p[:, None] + side[:, None] * (a[None, :, None] * w[:, None, None] * .5) + nor[:, None] * h
        N = unit(nor[:, None] + side[:, None] * a[None, :, None] * bow); q = np.linspace(0, 1, m); uu = np.linspace(*(u if not flip else u[::-1]), cols)
        s.v.append(V.reshape(-1, 3)); s.n.append(N.reshape(-1, 3)); s.t.append(np.repeat(t, cols, 0)); s.uv.append(np.stack(np.broadcast_arrays((col + .5 + (uu[None] - .5) * .97) / COLS, 1 - (vr[0] + (vr[1] - vr[0]) * q[:, None])), -1).reshape(-1, 2))
        k = m * cols; s.occ.append(np.repeat(np.broadcast_to(occ, m), cols)); s.root.append(np.repeat(root[0] + (root[1] - root[0]) * q, cols)); s.tail.append(np.repeat(np.zeros(m) if tail is None else tail, cols)); s.tint.append(np.full(k, tint)); s.fade.append(np.ones(k) if fade is None else np.repeat(fade, cols))
        i = np.arange(m - 1)[:, None] * cols + np.arange(cols - 1)[None] + s.at; i = i.ravel(); s.f.append(np.concatenate([np.stack([i, i + 1, i + cols], 1), np.stack([i + 1, i + cols + 1, i + cols], 1)])); s.k.append(np.full(len(i) * 2, col)); s.at += k

    def out(s):
        c = lambda a, d=np.float32: np.concatenate(a).astype(d); v, n, f = c(s.v), c(s.n), c(s.f, np.int32); a, b, d = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        w = (np.cross(b - a, d - a) * n[f].sum(1)).sum(1) < 0; f[w] = f[w][:, ::-1]                  # front towards the outside
        return dict(v=v, n=n, t=c(s.t), uv=c(s.uv), occ=c(s.occ), root=c(s.root), tail=c(s.tail), tint=c(s.tint), fade=c(s.fade), f=f, col=c(s.k, np.int32))


def tie_axes(P):
    """middle of the skull, way to the tie, and the two directions across it"""
    tie = unit(np.array([0, 1, P["hair"].get("tie", .12)])); up = unit(np.cross([1., 0, 0], tie) * np.sign(np.cross([1., 0, 0], tie)[2])); return np.array([0, -.035, 1.535]), tie, np.array([1., 0, 0]), up


def slerp(a, b, t):
    w = np.arccos(np.clip(a @ b, -1, 1)); return (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)


def wavy(rg, m, amp, waves):
    t = np.linspace(0, 1, m); return amp * sum(rg.normal() / k * np.sin(2 * np.pi * (waves * k * t + rg.random())) for k in (1, 2.3)) * np.clip(t * 5, 0, 1)


def build(name):
    H = PEOPLE[name]["hair"]; rg = np.random.default_rng(H["seed"]); D = np.load(f"{WORK}/{name}_head.npz"); head = D["v"][:11248]; l = D["v"][L68] * 1e3; S = Skull(head, l); M = Mesh()
    tie = unit(np.array([0, 1, H.get("tie", .12)])); P0 = S.at(tie, .009); ears = S.ear; back = unit(np.array([0, 1, .10]))
    mids = ears_middle(head); print('ears', [m.round(1) for m in mids]); inside = lambda p: hairline((p * 1e3).reshape(1, -1, 3), l)[0] - off_ear((p * 1e3).reshape(-1, 3), mids)                                     # mm behind the edge of the hair
    up = unit(np.cross([1., 0, 0], tie) * np.sign(np.cross([1., 0, 0], tie)[2])); right = np.array([1., 0, 0])

    def over_ear(p, lift=.004):
        """hair that comes from the temple passes above the ear, not through it"""
        for e in mids:
            e = e / 1e3; q = np.clip((p[:, 1] - e[1]) / .050, -1, 1); top = e[2] - .012 + .043 * np.cos(q * np.pi / 2) ** 2; h = np.clip(.5 + .5 * (top - p[:, 2]) / .009, 0, 1); z = p[:, 2] * (1 - h) + top * h + .009 * h * (1 - h)
            z = np.where((p[:, 0] * e[0] > 0) & (np.abs(q) < 1), z, p[:, 2]); p = np.stack([p[:, 0], p[:, 1], z], 1)
        for _ in range(2): p[1:-1] = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25
        d = unit(p - S.c); r = np.linalg.norm(p - S.c, axis=1); return d

    def on_head(d0, m, lift, sway=0., stop=.012, rise=.012, bend=.7):
        """from a root over the skull into the tie; returns places, normals, sides"""
        w = np.arccos(np.clip(d0 @ tie, -1, 1)); g = np.linspace(0, 1, m) ** .92; d = slerp(d0, tie, g * max(.3, 1 - stop / max(w * .09, .02))); L = w * .092
        if S.at(d0)[1] < mids[0][1] / 1e3: d = over_ear(S.at(d))
        x = np.cross(d, unit(np.gradient(d, axis=0))); d = unit(d + x * wavy(rg, m, sway, .8)[:, None]); q = g * L
        o = .0012 + lift * np.clip(q / rise, 0, 1) ** bend * np.clip((L - q) / .03 + .45, 0, 1); p = S.at(d, o); n = S.normal(d); return p, n, np.cross(n, unit(np.gradient(p, axis=0)))

    # the layer on the scalp: rays round the tie, dense, soft at the edge of the hair (its own column has short hair there)
    NR = 120; ang = np.linspace(0, 2 * np.pi, NR + 1)[:-1]; rays = []
    for a in ang:
        c = np.cos(a) * right + np.sin(a) * up; t = np.radians(np.arange(4, 178, .7)); d = np.cos(t)[:, None] * tie + np.sin(t)[:, None] * c; h = inside(S.at(d)); i = np.flatnonzero(h < 8); i = i[0] if len(i) else len(t) - 1; rays.append(t[max(i, 3)])
    rays = np.array(rays); rays = np.minimum(np.minimum(rays, np.roll(rays, 1) + .07), np.roll(rays, -1) + .07); n = 15; grid = []
    for k, a in enumerate(np.r_[ang, 2 * np.pi]):
        c = np.cos(a) * right + np.sin(a) * up; e = rays[k % NR]; t = np.r_[np.linspace(e, e - .12, 5)[:-1], np.linspace(e - .12, .07, n - 4)]; d = np.cos(t)[:, None] * tie + np.sin(t)[:, None] * c; grid.append((d, e))
    for k in range(NR):
        d0, d1 = grid[k][0], grid[k + 1][0]; p = np.stack([S.at(d, .0015 + .0015 * np.clip(np.arange(n) / 5, 0, 1)) for d in (d0, d1)], 1); fd = np.clip((inside(p) - 8) / 22, 0, 1); nn = np.stack([S.normal(d) for d in (d0, d1)], 1); tt = unit(np.gradient(p, axis=0)); u0 = (k * .37) % .70; L = np.linalg.norm(np.diff(p[:, 0], axis=0), axis=1).sum(); q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, 0], axis=0), axis=1))]; q /= q[-1]
        M.v.append(p.reshape(-1, 3)); M.n.append(nn.reshape(-1, 3)); M.t.append(tt.reshape(-1, 3)); M.uv.append(np.stack([(.05 + (u0 + np.array([0, .2]))[None].repeat(n, 0)) / COLS, 1 - np.broadcast_to((.02 + q * min(L / .16, .95))[:, None], (n, 2))], -1).reshape(-1, 2)); M.occ.append(np.interp(inside(p).ravel(), [8, 40], [.62, .20])); M.root.append(np.repeat(q * .5, 2)); M.tail.append(np.zeros(n * 2)); M.tint.append(np.full(n * 2, 0.)); M.fade.append(fd.ravel())
        i = np.arange(n - 1) * 2 + M.at; M.f.append(np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)])); M.k.append(np.zeros((n - 1) * 2)); M.at += n * 2
    # roots: along the edge first, then rows behind it
    N = 15000; g = np.arange(N) + .5; ph = np.pi * (1 + 5 ** .5) * g; z = 1 - 2 * g / N; dirs = np.stack([np.cos(ph) * np.sqrt(1 - z * z), np.sin(ph) * np.sqrt(1 - z * z), z], 1); hs = inside(S.at(dirs)); w = np.arccos(np.clip(dirs @ tie, -1, 1)); ok = (hs > -1.5) & (w > .16); dirs, hs, w = dirs[ok], hs[ok], w[ok]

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
    crown = lambda d: np.clip(d[2], 0, 1) ** 1.5 * H.get("lift", .0055)
    half = lambda c, k: (c, ((0., .5), (.5, 1.))[k % 2])                  # half a column: a lock of 8 to 13 mm
    def lock(i, col, wd, lay, occ, own=.5, sway=.035, rise=.050, bend=1.15, fade=(.012, .034), turn=.02, step=.0135, taper=.62, cols=2):
        d0 = unit(dirs[i] + rg.normal(0, turn, 3)); L = np.arccos(np.clip(d0 @ tie, -1, 1)) * .092; m = max(6, int(L / step)); p, nn, sd = on_head(d0, m, lay + crown(d0), sway, rise=rise, bend=bend); q = np.linspace(0, 1, m); c, u = half(col, rg.integers(2))
        tw = rg.normal(0, .15) * np.sin(np.pi * q); s_ = sd * np.cos(tw)[:, None] + nn * np.sin(tw)[:, None]                          # locks lie a little on edge, so that there are grooves between them
        M.strip(p, s_, nn, wd * (1 - taper * q ** 1.4) * (.75 + .25 * np.clip(q * 6, 0, 1)), c, occ, tint=shade(d0, own), curl=.16, vr=(rg.uniform(0, .10), min(.97, L / .19 + .05)), flip=rg.random() < .5, root=(0, .6), fade=rootfade(p, *fade), cols=cols, u=u, bow=.42)
    # what starts at the edge of the hair runs over what starts behind it, so no lock seems to begin in the middle of the head
    for i in pick(hs >= 26, .15, 70): lock(i, rg.choice((1, 2)), rg.uniform(.014, .020), .0014 + abs(rg.normal(0, .0006)), .42, fade=(.008, .02))
    for i in pick((hs >= 10) & (hs < 30), .085, 120): lock(i, rg.choice((1, 2, 2)), rg.uniform(.012, .018), .0026 + abs(rg.normal(0, .0009)), .62, fade=(.008, .024))
    for i in pick((hs >= 3) & (hs < 13), .066, 130): lock(i, rg.choice((2, 2, 3)), rg.uniform(.010, .016), .0040 + abs(rg.normal(0, .0011)), .82, fade=(.012, .030))
    for i in pick((hs >= 0) & (hs < 8), .070, 100): lock(i, rg.choice((3, 3, 4)), rg.uniform(.009, .014), .0050 + abs(rg.normal(0, .0013)), .95, own=.7, fade=(.012, .032), turn=.03)
    for i in pick(hs > 3, .17, 60):                            # single hairs that stand off
        far = abs(rg.normal(0, .0045)); L = w[i] * .092; m = max(7, int(L / .014)); p, nn, sd = on_head(dirs[i], m, .0065 + crown(dirs[i]) + far, .16, rise=.05); c, u = half(5, rg.integers(2)); M.strip(p, sd, nn, .017, c, 1., tint=.4 + rg.normal() * .8, vr=(0, 1), cols=2, u=u)
    top = pick((dirs[:, 2] > .15) & (hs > 6), .13, 46)          # and short ones that broke off or are growing back: the light catches them round the head
    for i in top:
        d0 = dirs[i]; way = unit(unit(tie - d0 * (tie @ d0)) + rg.normal(0, .55, 3)); L = rg.uniform(.03, .075); t = np.linspace(0, 1, 6); d = unit(d0 + way * (t * L / .1)[:, None]); p = S.at(d, .003 + crown(d0) + rg.uniform(.004, .013) * np.sin(np.pi * np.clip(t * rg.uniform(.5, .95), 0, 1))); nn = S.normal(d); u0 = rg.uniform(0, .75); M.strip(p, np.cross(nn, way), nn, .010, 5, 1., root=(.1, .9), tint=.6 + rg.normal() * .7, vr=(0, .95), cols=2, u=(u0, u0 + .25))
    # short hair along the edge: brow and temples combed back, nape hanging or curling up
    edge = np.flatnonzero((hs < 5) & (hs > -1.)); rg.shuffle(edge); got = []
    for i in edge:
        if all(np.linalg.norm(dirs[i] - dirs[j]) > .040 for j in got): got.append(i)
    for i in got:
        nape = dirs[i][1] > .35; d0 = unit(dirs[i] - (0 if nape else .015) * unit(tie - dirs[i] * (tie @ dirs[i]))); L = rg.uniform(.016, .046); m = 5
        if nape: way = unit(np.array([rg.normal(0, .55), .25, rg.choice((-1, -1, .6))]))
        else: way = unit(unit(tie - d0 * (tie @ d0)) + rg.normal(0, .34, 3))
        t = np.linspace(0, 1, m); d = unit(d0 + way * (t * L / .095)[:, None]); p = S.at(d, .0006 + (.0025 + .007 * rg.random() ** 2) * t ** 1.5); nn = S.normal(d); u0 = rg.uniform(0, .55); M.strip(p, np.cross(nn, way), nn, .010, rg.choice((6, 5)), .85, root=(0, .5), tint=rg.normal() * .5 + .3, vr=(0, .95), cols=2, fade=np.interp(t, [0, .5, 1], [.35, .8, 1]), u=(u0, u0 + .45))
    # a few long ones that escaped the tie, at the nape
    for k in range(H.get("nape", 9)):
        cand = np.flatnonzero((dirs[:, 1] > .45) & (hs < 9) & (np.abs(dirs[:, 0]) < .75)); j = rg.choice(cand); a = S.at(dirs[j], .002); sg = np.sign(a[0]) or 1; ln = rg.uniform(.05, .11); t = np.linspace(0, 1, 12)[:, None]
        b = a + dirs[j] * .012 + [0, 0, -.006]; c = a + dirs[j] * [.010, .014, 0] + [0, 0, -ln * .6]; e = a + [rg.normal(0, .010), rg.uniform(-.002, .010), -ln]; p = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * e; p[:, 0] += wavy(rg, 12, .003, 1.2); p[:, 1] += np.abs(wavy(rg, 12, .003, 1.)); out = unit(dirs[j] * [1, 1, 0]); fr = np.cross(unit(np.gradient(p, axis=0)), out); u0 = rg.uniform(0, .6)
        M.strip(p, fr, np.tile(out, (12, 1)), .009 * (1 - .4 * t[:, 0]), rg.choice((4, 5)), .8, tint=.3 + rg.normal() * .6, curl=.1, vr=(0, .97), cols=2, u=(u0, u0 + .4))
    def off_skin(p, least=.0028):
        d = unit(p - S.c); r = np.linalg.norm(p - S.c, axis=1); out = np.where(p[:, 2] > 1.47, np.maximum(r, S.r(d) + least * np.clip(np.arange(len(p)) / 3, .2, 1)), r); return S.c + d * out[:, None]
    # loose locks before the ears
    for sg in (-1, 1):
        for k in range(H.get("loose", 6)):
            y0 = rg.uniform(-.090, -.056); cand = np.flatnonzero((dirs[:, 0] * sg > .55) & (hs < 7)); r0 = S.at(dirs[cand]); j = cand[np.argmin(np.linalg.norm(r0 - [sg * .072, y0, 1.575 + .02 * rg.normal()], axis=1))]; a = S.at(dirs[j], .002)
            ln = rg.uniform(.75, 1.1); b = a + [sg * .016, -.004, .004]; c = np.array([sg * (.088 + .006 * rg.normal()), a[1] - .008 + .006 * rg.normal(), 1.50]); e = np.array([sg * (.071 + .008 * rg.normal()), a[1] + .004 + .010 * rg.normal(), 1.50 - .085 * ln])
            t = np.linspace(0, 1, 18)[:, None]; p = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * e; p[:, 0] += wavy(rg, 18, .0025, 1.1); p[:, 1] += wavy(rg, 18, .004, .9); p = off_skin(p); tw = rg.uniform(-.6, .6) + np.linspace(0, rg.normal(0, .8), 18); out = np.array([sg * 1., -.25, 0]); fr = np.cross(unit(np.gradient(p, axis=0)), out)
            sd = np.cos(tw)[:, None] * fr + np.sin(tw)[:, None] * out; M.strip(p, sd, np.cross(unit(np.gradient(p, axis=0)), sd) * -1, rg.uniform(.006, .010) * (1 - .45 * t[:, 0]), (4, 5, 4, 5, 5, 3, 4)[k % 7], .95, tint=.4 + rg.normal() * .6, curl=.15, vr=(0, .98), cols=2, u=((.0, .45), (.5, .95))[k % 2], fade=np.interp(t[:, 0], [0, .1, .6, 1], [.4, 1, 1, .5]))
    # and a few that fell out in front, beside the brow
    for sg in (-1, 1):
        for k in range(H.get("wisps", 3)):
            cand = np.flatnonzero((dirs[:, 0] * sg > .15) & (hs < 6) & (dirs[:, 1] < -.3)); r0 = S.at(dirs[cand]); j = cand[np.argmin(np.linalg.norm(r0[:, [0, 2]] - [sg * (.040 + .010 * k), 9], axis=1) + 0 * r0[:, 0])] if False else cand[np.argmin(np.abs(r0[:, 0] - sg * (.050 + .009 * k)) - .1 * r0[:, 2])]; a = S.at(dirs[j], .002); ln = rg.uniform(.7, 1.15)
            b = a + [sg * .012, -.016, .010]; c = np.array([sg * rg.uniform(.080, .090), a[1] - .012, a[2] - .045]); e = np.array([sg * (.077 + .006 * rg.normal()), a[1] + .022 + .006 * rg.normal(), a[2] - .105 * ln]); t = np.linspace(0, 1, 18)[:, None]; p = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * e
            p[:, 0] += wavy(rg, 18, .0018, 1.0); p[:, 1] += wavy(rg, 18, .003, .8); p = off_skin(p); out = np.array([sg * .8, -.6, 0]); fr = np.cross(unit(np.gradient(p, axis=0)), out); M.strip(p, fr, np.cross(unit(np.gradient(p, axis=0)), fr) * -1, rg.uniform(.005, .009) * (1 - .5 * t[:, 0]), (4, 5, 4)[k % 3], .95, tint=.5 + rg.normal() * .5, curl=.1, vr=(0, .98), cols=2)
    # the tail
    kp = rg.normal(0, 1, 13); Lt = H.get("length", .36); B = [P0 - back * .004, P0 + back * .040 + [0, 0, .004], P0 + [0, .050, -.085], P0 + [0, .030, -Lt + .02]]; m = 17; t = np.linspace(0, 1, m)[:, None]
    mid = (1 - t) ** 3 * B[0] + 3 * (1 - t) ** 2 * t * B[1] + 3 * (1 - t) * t * t * B[2] + t ** 3 * B[3]; tg = unit(np.gradient(mid, axis=0)); ex = np.tile(right, (m, 1)); ey = np.cross(tg, ex); R = np.interp(t[:, 0], [0, .07, .2, .42, .72, 1], [.0090, .0108, .0230, .0330, .0325, .0190]) * H.get("volume", 1)
    from scipy.interpolate import CubicSpline

    def tail(phi, rho, wd, c, oc, spread=0., ln=1., n=m):
        q = t[:, 0]; ph_ = phi + wavy(rg, m, .22, .9) + q * rg.normal(0, .25); rr = np.clip(rho + wavy(rg, m, .10, 1.4) + spread * q, 0, 1.6) * R; p = mid + ex * (np.cos(ph_) * rr * 1.18)[:, None] + ey * (np.sin(ph_) * rr * .88)[:, None]; wv = H.get('wave', .0095) * np.clip((q - .12) / .4, 0, 1) * rg.uniform(.7, 1.3); th = 2 * np.pi * H.get('turns', 1.9) * q + phi * .8 + rho * 2 + rg.normal(0, .35); g = p + ex * (np.cos(th) * wv)[:, None] + ey * (np.sin(th) * wv)[:, None]; k = np.linspace(0, ln, n); p = CubicSpline(q, g)(k); nn = np.stack([np.interp(k, q, (ex * np.cos(ph_)[:, None] + ey * np.sin(ph_)[:, None])[:, j]) for j in range(3)], 1)
        T_ = unit(np.gradient(p, axis=0)); nn = unit(nn - T_ * (nn * T_).sum(-1, keepdims=True)); ww = wd * np.interp(k, [0, .07, .25, .7, 1], [.42, .46, .85, 1, .62]); M.strip(p, np.cross(nn, T_), nn, ww, c, oc * np.interp(k, [0, .1, .3], [.55, .75, 1]), root=(.35, 1), tail=k * .98 + .02, tint=.55 * np.interp((phi / (2 * np.pi)) % 1 * 12, np.arange(13), np.r_[kp[:12], kp[0]]) + .4 * rg.normal(), curl=.16, vr=(.0, 1.), flip=rg.random() < .5, fade=np.interp(np.linspace(0, 1, n), [0, .08, .70, 1], [.35, 1, 1, .20]))
    for k in range(16): tail(k / 16 * 2 * np.pi + rg.normal(0, .2), .30, .026, 1, .30, ln=rg.uniform(.62, .86))
    for k in range(26): tail(k / 26 * 2 * np.pi + rg.normal(0, .15), .72, .025, rg.choice([1, 2]), .60, ln=rg.uniform(.62, .95))
    for k in range(34): tail(k / 34 * 2 * np.pi + rg.normal(0, .12), .97, .021, rg.choice([2, 2, 3]), .88, spread=rg.normal(0, .12), ln=rg.uniform(.58, 1.0))
    for k in range(18): tail(rg.uniform(0, 6.28), 1.10, .022, rg.choice([3, 4]), 1., spread=rg.uniform(0, .3), ln=rg.uniform(.7, 1.0), n=25)
    for k in range(12): tail(rg.uniform(0, 6.28), 1.15, .026, 5, 1., spread=rg.uniform(.1, .7), ln=rg.uniform(.6, 1.0), n=25)
    # a few fine ones that came loose at the front edge (a draw of their own, so that the rest stays as it was): two of three leave the hairline
    # and bow off the hair on their way back, the third falls onto the forehead or the temple
    rf = np.random.default_rng(H["seed"] + 101); c = np.flatnonzero((hs > -.6) & (hs < 2.5) & (dirs[:, 1] < -.30) & (np.abs(dirs[:, 0]) < .75)); rf.shuffle(c); got = []
    for i in c:
        if all(np.linalg.norm(dirs[i] - dirs[j]) > .045 for j in got): got.append(i)
        if len(got) >= H.get("fly", 12): break
    for k, i in enumerate(got):
        d0 = dirs[i]; t = np.linspace(0, 1, 10); u0 = rf.uniform(0, .7)
        if k % 3:
            L = rf.uniform(.035, .085); w0 = np.arccos(np.clip(d0 @ tie, -1, 1)); d = slerp(d0, tie, t * min(.9, L / max(w0 * .092, .02))); x = np.cross(d, unit(np.gradient(d, axis=0)))
            d = unit(d + x * (.05 * rf.normal() * np.sin(np.pi * t * rf.uniform(.5, 1.2)))[:, None]); p = S.at(d, .0012 + crown(d0) * t + rf.uniform(.003, .011) * np.sin(np.pi * np.clip(t * rf.uniform(.6, 1.), 0, 1)) ** .7)
        else:
            way = unit(-unit(tie - d0 * (tie @ d0)) + np.array([rf.normal(0, .5), 0, 0])); L = rf.uniform(.015, .040); d = unit(d0 + way * (t * L / .095)[:, None])
            p = off_skin(S.at(d, .0008 + rf.uniform(.002, .005) * np.sin(np.pi * t) ** .6 + .0006 * t))
        nn = S.normal(unit(p - S.c)); tg = unit(np.gradient(p, axis=0)); M.strip(p, np.cross(nn, tg), nn, .0055, 5, 1., root=(.1, .9), tint=.5 + rf.normal() * .5, vr=(0, .95), cols=2, u=(u0, u0 + .28), fade=np.interp(t, [0, .15, 1], [.5, 1, 1]))
    hair = M.out(); print("hair", len(hair["v"]), "corners", len(hair["f"]), "triangles")
    # brows are drawn into the skin (skin.py)
    b = {k: a[:0] for k, a in hair.items()}
    lv, ln_, lb, lf, solid = lashes(D, rg)
    np.savez(f"{WORK}/{name}_hair.npz", **{"h_" + k: a for k, a in hair.items()}, **{"b_" + k: a for k, a in b.items()}, l_v=lv.astype(np.float32), l_n=ln_.astype(np.float32), l_blink=lb.astype(np.float32), l_uv=np.tile(solid, (len(lv), 1)), l_y=np.tile(np.repeat([0, .33, .68, 1.], 2), len(lv) // 8), l_f=lf, tie=P0, tie_way=back, mid=mid)


def lashes(D, rg):
    """the lashes alone, for a head of head.py's (D: its npz): corners, normals, shifts when the lids close, triangles, the place on hair_atlas.png that is solid"""
    # lashes: single ribbons, two or three leaning together, laid out over ICT's strips, which follow the lids when they close
    from scipy.interpolate import RegularGridInterpolator
    f, u = D["f"][25304:26384], D["u"][25304:26384] - [6, 0]; ids = np.unique(f[f >= 0]); m = np.full(len(D["v"]), -1); m[ids] = np.arange(len(ids)); uv = np.zeros((len(ids), 2)); A = np.asarray(__import__("PIL.Image", fromlist=["a"]).open(f"{WORK}/hair_atlas.png")).astype(float); from scipy.ndimage import uniform_filter
    full = np.unravel_index(uniform_filter(A[..., 3] * (A[..., 0] > 90), 9).argmax(), A.shape[:2]); solid = np.array([(full[1] + .5) / A.shape[1], 1 - (full[0] + .5) / A.shape[0]])
    for j in range(4): k = f[:, j] >= 0; uv[m[f[k, j]]] = u[k, j]
    band = np.array([(.848, .988), (.682, .822), (.516, .656), (.346, .486), (.18, .32), (.014, .154)]); jb = np.abs(uv[:, 1:] - band.mean(1)[None]).argmin(1); lv, ln_, lb, lf, at = [], [], [], [], 0
    for b_ in range(6):
        for h_ in (0, 1):
            q = (jb == b_) & ((uv[:, 0] > .5) == h_); y = np.round((uv[q, 1] - band[b_, 0]) / (band[b_, 1] - band[b_, 0]) * 5).astype(int); xs, xi = np.unique(np.round(uv[q, 0], 3), return_inverse=True); G, Gb = np.zeros((len(xs), 6, 3)), np.zeros((len(xs), 6, 3)); G[xi, y] = D["v"][ids[q]]; Gb[xi, y] = D["m_blink"][ids[q]]; G, Gb = G[:, ::-1], Gb[:, ::-1]      # from the lid outwards
            ax = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, 0], axis=0), axis=1))]; ax /= ax[-1]; ip, ib = (RegularGridInterpolator((ax, np.linspace(0, 1, 6)), g, bounds_error=False, fill_value=None) for g in (G, Gb)); upper = b_ < 3; n = 44 if upper else 21; pull = rg.uniform(0, 1, n // 3 + 1)
            for i in range(n):
                x0 = np.clip((i + .5 + rg.uniform(-.4, .4)) / n * .96 + .02, .01, .99); grp = np.clip((i // 3 * 3 + 1.5) / n, 0, 1); L = rg.uniform(.78, 1.10) * np.interp(x0, [0, .25, .75, 1], [.62, .95, 1.05, .72]) * (1 if upper else rg.uniform(.45, .8)); t = np.array([0, .33, .68, 1.]); x = x0 + (grp - x0) * .75 * pull[i // 3] * t ** 1.3 + rg.normal(0, .006) * t; o = np.stack([np.clip(x, 0, 1), t * L], 1); p = ip(o); p[:, 2] += (.0006 if upper else -.0002) * t ** 2 * L
                g = unit(np.gradient(p, axis=0)); sd = unit(np.cross(g, [0, -1., 0])); wd = np.array([.17, .15, .10, .025]) * 1e-3 * (1 if upper else .75); lv.append(np.stack([p - sd * wd[:, None] / 2, p + sd * wd[:, None] / 2], 1).reshape(-1, 3)); lb.append(np.repeat(ib(o), 2, 0)); ln_.append(np.repeat(unit(np.cross(sd, g)) * 1., 2, 0)); k = np.arange(3) * 2 + at; lf.append(np.concatenate([np.stack([k, k + 1, k + 2], 1), np.stack([k + 1, k + 3, k + 2], 1)])[:6]); at += 8
    lv, ln_, lb, lf = map(np.concatenate, (lv, ln_, lb, lf)); s = np.sign(-ln_[:, 1:2]); ln_ = ln_ * np.where(s == 0, 1, s); a, b2, c = (lv[lf[:, i]] for i in range(3)); w = (np.cross(b2 - a, c - a) * ln_[lf[:, 0]]).sum(1) < 0; lf[w] = lf[w][:, ::-1]; print("lashes", len(lf))
    return lv, ln_, lb, lf, solid


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "girl")
