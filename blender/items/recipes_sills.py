"""Boxes of plants under the windows of houses: eight sorts of box, each planted in two ways (looks 2 i and 2 i + 1 hang side by side on one house). The wall is y = 0; the foot of the box z = 0, about 0.3 m
under the sill."""
import math

import numpy as np
from itemkit import LABELS, LEAVES, TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import clay, sprig
from recipes_doorstep import BAR, DROP, IRON, SOIL, flowers, mounds, on, planting, rosettes, tufts
from recipes_flora import GLOSS, LEAF, LIVING, PETAL, ball, blooms, discs, few, fol, unit
from recipes_litter import LANCE, OVAL, SPOON

HEART = lambda t: np.where(t < .15, .55 + t * 3, 1.05 * (1 - t) ** .8)  # noqa: E731
HEARTS = ("heart_0", "heart_1", "heart_2")


OLD = ("#c8b850", "#b89a40", "#8a6a3c", "#7a5a38")                          # leaves going yellow, and dead ones
VEIN = Mat("leaf", "#ffffff", .62, wear=0, dirt=.04, var=.04, dust=.03, cut=True)       # petals with the veins of the leaf picture
WIDE = ("leaf_6", "leaf_7", "leaf_8", "leaf_9")                                          # green leaves that lie across their picture, the stalk on the right
NARROW = ("laurel_0", "laurel_1", "laurel_2")                                            # upright, the stalk below
SERE = ("litter_3", "litter_1", "litter_0")                                              # yellow, orange, brown: across, the stalk on the left
GREY = ("ivyleaf_2", "ivyleaf_0")                                                        # the palest, for silver leaves
MEAN = {"leaf_6": (.170, .229, .037), "leaf_7": (.126, .232, .045), "leaf_8": (.121, .229, .049), "leaf_9": (.179, .233, .027), "laurel_0": (.121, .183, .073),
        "laurel_1": (.117, .181, .075), "laurel_2": (.126, .194, .075), "litter_3": (.550, .344, .051), "litter_1": (.345, .165, .071), "litter_0": (.239, .129, .073),
        "ivyleaf_0": (.224, .302, .145), "ivyleaf_2": (.309, .415, .226), "heart_0": (.150, .243, .069), "heart_1": (.168, .247, .071), "heart_2": (.151, .230, .066),
        "fern_0": (.143, .264, .010), "fern_1": (.143, .263, .010)}                                                                           # what a picture comes to
DARK = .72                                                                               # leaves of the coarse forms: a little darker, from far off a box is no pale heap of paper


def tone(tints, names):
    """colours as fol() would make them -> the tints that make them of these pictures"""
    m = np.mean([MEAN[q] for q in names], 0)
    return [np.clip((lin(c) * .8 + .2 * (lin(c) @ [.2126, .7152, .0722])) * LIVING / m, 0, 1) for c in tints]


def cards(k, names, P, D, U, L, tints, cup=.25, droop=.12, seed=3, share=.4, mid=False, light=None, rough=.55, petal=False, cells=2):
    """scanned leaves or florets, from their stalk at P (mid: their middle) along D, the face towards U, L long (as wide as the picture says): cupped, the end hanging.
    One part for each picture; in the coarse forms fewer and larger, of two triangles"""
    g = np.random.default_rng((k.seed, seed))
    P, D, U = (np.asarray(a, float).reshape(-1, 3) for a in (P, D, U))
    n = len(P)
    if not n:
        return
    D, U = np.broadcast_to(D, (n, 3)), np.broadcast_to(U, (n, 3))
    L = np.broadcast_to(np.asarray(L, float), n) * g.uniform(.8, 1.2, n)
    lab = g.integers(0, len(names), n)
    col = np.array([lin(t) for t in tints])[g.integers(0, len(tints), n)] * g.uniform(.75, 1.15, (n, 1)) * g.uniform(.95, 1.05, (n, 3))
    if light is not None:
        col = col * np.asarray(light, float).reshape(-1, 1)
    if k.lod:
        q, f = few(k, g, n, share)
        P, D, U, L, lab, col = P[q], D[q], U[q], L[q] * min(f, 1.7), lab[q], col[q] * (1 if petal else DARK)
        n = len(P)
        if not names[0].startswith(LEAVES):                                                # pictures the coarse forms would simplify as solid: green leaves of the same tone
            col = np.clip(col * np.mean([MEAN[q] for q in names], 0) / np.mean([MEAN[q] for q in WIDE], 0), 0, 1)
            names, lab = WIDE, lab % len(WIDE)
    D = unit(D)
    S = np.cross(D, U)
    S = unit(np.where(np.linalg.norm(S, axis=1, keepdims=True) < .1, np.cross(D, (.6, .8, .1)), S))
    N = np.cross(S, D)
    nu = nv = cells if not k.lod else 1
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    u, v = u.ravel(), v.ravel()
    side = [q.startswith(("leaf_", "litter_")) for q in names]                             # these lie across their pictures
    asp = np.array([LABELS[q]["m"][1] / LABELS[q]["m"][0] if a else LABELS[q]["m"][0] / LABELS[q]["m"][1] for q, a in zip(names, side)])[lab]
    W = L * asp
    o = P - D * (L * .5)[:, None] if mid else P
    X = (o[:, None] + (v[None] * L[:, None])[..., None] * D[:, None] + ((u[None] - .5) * W[:, None])[..., None] * S[:, None]
         + ((((2 * u - 1) ** 2)[None] + (((2 * v - 1) ** 2)[None] if mid else 0)) * cup * W[:, None] * .5)[..., None] * N[:, None] - (droop * L[:, None] * v[None] ** 2)[..., None] * np.array([0, 0, 1.]))
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
    F = np.stack([i * (nu + 1) + j, i * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j], -1).reshape(-1, 4)
    m, C = (nu + 1) * (nv + 1), np.column_stack([u, v])
    for li in range(len(names)):
        w = np.nonzero(lab == li)[0]
        if len(w):
            at = len(k.parts)
            c = C if not side[li] else np.column_stack([1 - v, u]) if names[li].startswith("leaf_") else np.column_stack([v, u])
            k.add(X[w].reshape(-1, 3), (F[None] + (np.arange(len(w)) * m)[:, None, None]).reshape(-1, 4), Mat(label=names[li], rough=rough, wear=0, dirt=.05, var=.05, dust=.02, cut=True),
                  np.tile(c[F].reshape(-1, 2), (len(w), 1)), tint=np.repeat(col[w], m, 0), sharp=70, solid=False)
            for p in k.parts[at:] if petal else ():
                p["petal"] = True


def pictures(k, at=0):
    """coarse forms: the leaves that fol() made from part `at` on (kites of two triangles) become pictures of leaves of the same size and colour, a little darker: green ones
    upright or across by their shape, silver ones the palest, yellow and brown ones dry. Petals, blades, stalks, pictures and what is marked `keep` stay as they are"""
    if not k.lod:
        return
    g = np.random.default_rng((k.seed, 404))
    stay, cards_ = [], {}
    for p in k.parts[at:]:
        m, V, T, c = p["mat"], p["V"], p["T"], p["tint"]
        if m.label or m.layer != "leaf" or m.rough > .6 or p.get("keep") or p.get("petal") or not isinstance(c, np.ndarray) or c.ndim != 2 or len(V) % 4 or len(T) * 2 != len(V):
            stay.append(p)
            continue
        Q, C = V.reshape(-1, 4, 3), c.reshape(-1, 4, 3)
        B, E, S = Q[:, 0], Q[:, 3], Q[:, 2] - Q[:, 1]
        L, W = np.linalg.norm(E - B, axis=1), np.linalg.norm(S, axis=1)
        a = C.mean(1)
        ok = (W > L * .2) & (a[:, 2] <= a[:, 1] * 1.05)                                     # stalks and needles stay, and so do blue and purple ones (flowers)
        if not ok.any():
            stay.append(p)
            continue
        if not ok.all():
            keep = np.repeat(~ok, 4)
            o = np.cumsum(keep) - 1
            Tk = T[keep[T].all(1)]
            stay.append(dict(p, V=V[keep], T=o[Tk], uv=p["uv"][keep[T].all(1)], tint=c[keep]))
        for i in np.nonzero(ok)[0]:
            l = like(a[i], W[i] > L[i] * .5)
            q = l[g.integers(0, len(l))]
            cards_.setdefault(q, []).append((B[i], E[i], S[i] * .55, C[i, 0], C[i, 3]))
    k.parts[at:] = stay
    for q, l in cards_.items():
        B, E, S, c0, c1 = (np.array(x) for x in zip(*l))
        X = np.stack([B - S, B + S, E + S, E - S], 1)
        t = np.clip(np.stack([c0, c0, c1, c1], 1) * DARK / MEAN[q], 0, 1)
        uv = {"leaf_": [(1, 0), (1, 1), (0, 1), (0, 0)], "litter": [(0, 0), (0, 1), (1, 1), (1, 0)]}.get(q[:6] if q.startswith("litter") else q[:5], [(0, 0), (1, 0), (1, 1), (0, 1)])
        n = len(B)
        k.add(X.reshape(-1, 3), np.arange(n * 4).reshape(-1, 4), Mat(label=q, rough=.55, wear=0, dirt=.05, var=.05, dust=.02, cut=True), np.tile(uv, (n, 1)), tint=t.reshape(-1, 3),
              sharp=70, solid=False)


def like(c, wide=True):
    """the pictures for leaves of the colour c (linear): yellow or brown ones dry, silver ones the palest, green ones upright or across"""
    r, g, b = c
    if r > .09 and (r >= g * 1.15 or r >= g * .8 and b < g * .5):                         # a dark red leaf is a green picture made darker
        return SERE[:1] if r < g * 1.1 else SERE[1:2] if r < g * 1.6 else SERE[2:]
    return GREY if b >= g * .55 else WIDE if wide else NARROW


def keep(k, at):
    """what was made from part `at` on keeps its own leaves in the coarse forms (succulents, a cactus)"""
    for p in k.parts[at:]:
        p["keep"] = True


def trumpets(k, C, N, r, tints, throat=None, seed=7, share=.6, spent=.08, calyx="#56743a"):
    """petunias: a funnel that opens into five joined lobes, dark and veined in the throat, a green calyx behind; `spent`: a share withered to a brown twist.
    In the coarse forms a shallow cone of five triangles, the throat dark in its point"""
    g = np.random.default_rng((k.seed, seed))
    C, N = np.asarray(C, float).reshape(-1, 3), unit(np.asarray(N, float).reshape(-1, 3))
    n = len(C)
    if not n:
        return
    r = np.broadcast_to(np.asarray(r, float), n) * g.uniform(.8, 1.15, n)
    col = np.array([lin(t) for t in tints])[g.integers(0, len(tints), n)] * g.uniform(.8, 1.08, (n, 1)) * g.uniform(.96, 1.04, (n, 3))
    th_ = lin(throat) if throat else None
    white = col.min(1, keepdims=True) > .5
    dark = (th_ * g.uniform(.8, 1.2, (n, 1))) if th_ is not None else np.where(white, lin("#b4b070"), col * [.42, .3, .45])        # white ones are yellow-green inside
    dead = g.random(n) < spent
    col = np.where(dead[:, None], lin("#6a4a3e") * g.uniform(.7, 1.2, (n, 1)), col)
    dark = np.where(dead[:, None], col * .7, dark)
    e1 = unit(np.cross(N, g.normal(0, 1, (n, 3))))
    e2 = np.cross(N, e1)
    if k.lod:
        q, f = few(k, g, n, share)
        C, N, r, col, dark, e1, e2 = C[q], N[q], r[q] * f ** .5, col[q], dark[q], e1[q], e2[q]
        a = np.arange(5) / 5 * TAU
        rim = (np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]) * r[:, None, None] + N[:, None] * (r * .05)[:, None, None]
        V = np.concatenate([(C - N * (r * .5)[:, None])[:, None], C[:, None] + rim], 1)
        F = np.array([[0, 1 + i, 1 + (i + 1) % 5] for i in range(5)])
        uv = np.concatenate([[[.5, .05]], np.column_stack([.5 + .45 * np.cos(a), .9 + 0 * a])])
        T = np.concatenate([dark[:, None] * .7, np.repeat(col[:, None], 5, 1)], 1)
        k.add(V.reshape(-1, 3), (F[None] + (np.arange(len(C)) * 6)[:, None, None]).reshape(-1, 3), PETAL, np.tile(uv[F].reshape(-1, 2), (len(C), 1)), tint=T.reshape(-1, 3), sharp=60, solid=False)
        return
    M = 10
    th = (np.arange(M) / M * TAU)[None] + g.uniform(0, TAU, (n, 1))
    rho = np.array([.16, .52, 1.0])
    dep = np.array([-.55, -.14, .04])
    lobe = np.where(np.arange(M) % 2 == 0, 1.0, .83)[None] * g.uniform(.94, 1.06, (n, M))
    wave = g.normal(0, .07, (n, M))
    sh = np.where(dead, .35, 1.0)[:, None]
    R = np.stack([np.full((n, M), rho[0]), np.full((n, M), rho[1]) * (.6 + .4 * sh), rho[2] * lobe * sh], 1)       # n x 3 x M
    Z = np.stack([np.full((n, M), dep[0]), np.full((n, M), dep[1]), dep[2] + wave - (1 - sh) * .5], 1)
    ring = (np.cos(th)[:, None, :, None] * e1[:, None, None] + np.sin(th)[:, None, :, None] * e2[:, None, None]) * R[..., None] + N[:, None, None] * Z[..., None]
    V = np.concatenate([(C - N * (.78 * r)[:, None])[:, None], (C[:, None, None] + ring * r[:, None, None, None]).reshape(n, 3 * M, 3)], 1)      # n x (1 + 3M)
    T = np.concatenate([dark[:, None] * .55, np.repeat(dark[:, None], M, 1), np.repeat((col * .55 + dark * .45)[:, None], M, 1), np.repeat(col[:, None] * 1.04, M, 1)], 1)
    F, UV = [], []
    for j in range(M):
        j1 = (j + 1) % M
        ua, ub = (.5, 1.0) if j % 2 == 0 else (0.0, .5)
        F.append((0, 1 + j, 1 + j1, 1 + j1))
        UV += [(.5, .01), (ua, .17), (ub, .17), (ub, .17)]
        for a in range(2):
            p, q = 1 + a * M, 1 + (a + 1) * M
            F.append((p + j, q + j, q + j1, p + j1))
            UV += [(ua, rho[a]), (ua, rho[a + 1] * .98), (ub, rho[a + 1] * .98), (ub, rho[a])]
    F, UV = np.array(F), np.array(UV)
    tri = F[:, 2] == F[:, 3]
    o = (np.arange(n) * (1 + 3 * M))[:, None, None]
    FF = (F[None] + o)
    quads, tris = FF[:, ~tri].reshape(-1, 4), FF[:, tri][..., :3].reshape(-1, 3)
    uq, ut = np.tile(UV.reshape(-1, 4, 2)[~tri].reshape(-1, 2), (n, 1)), np.tile(UV.reshape(-1, 4, 2)[tri][:, :3].reshape(-1, 2), (n, 1))
    for f, uv in ((quads, uq), (tris, ut)):
        k.add(V.reshape(-1, 3), f, VEIN, uv, tint=T.reshape(-1, 3), sharp=80, solid=False)
    a = np.arange(5) / 5 * TAU
    out = (np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]).reshape(-1, 3)
    B = np.repeat(C - N * (.66 * r)[:, None], 5, 0)
    fol(k, B, out * .9 - np.repeat(N, 5, 0) * .55, np.repeat(r * .75, 5), .16, (calyx,), up=np.repeat(N, 5, 0) * -1, curl=.1, fold=.3, shape=LANCE, nt=1, share=.2, seed=seed + 1)


def trail(k, W, D, z, n, L, leaf, w, tints, per=14, seed=5, shape=OVAL, bloom=None, share=.35, spread=1.0, nt=2, mat=LEAF, curl=.25, scan=None, old=1):
    """threads that creep over the front of a box and hang down, up to L; bloom: (radius, petals, colours, one of so many leaves, eye), petunias from a radius of 2 cm on;
    scan: pictures for the leaves (their tints multiply them); old: one leaf in so many tens yellow or dead"""
    g = np.random.default_rng((k.seed, seed))
    x = ((np.arange(n) + .5) / n - .5) * W * spread + g.normal(0, W / n * .35, n)
    x, l = np.clip(x, -W / 2 + .01, W / 2 - .01)[:, None], (g.uniform(.35, 1, n) * L)[:, None]
    s = np.linspace(.02, 1, per)[None]
    q = np.minimum(1, s * 4)
    X = x + g.normal(0, .045, (n, 1)) * s + .007 * np.sin(s * 9 + g.uniform(0, 6, (n, 1)))
    Y = -D * (.60 + .44 * q) - .012 - .022 * np.sin(np.clip(s, 0, 1) * 3) * g.uniform(.4, 1.5, (n, 1))
    Z = z + .035 * np.sin(q * math.pi) - l * np.clip(s - .18, 0, 1) / .82
    Q = np.stack([X, Y, Z + 0 * X], -1)
    if not k.lod:
        for a in Q:
            k.tube(np.concatenate([a[:-1:2], a[-1:]]), .0011, Mat("straw", "#6d7f45", .8, wear=0, dirt=0), 3, detail=True)
    P = Q.reshape(-1, 3) + g.normal(0, .004, (n * per, 3))
    e = np.tile(np.where(np.arange(per) % 2, 1.0, -1.0), n)
    Dl = np.column_stack([e * .8 + g.normal(0, .25, len(P)), -.55 + 0 * e, g.uniform(-.55, .15, len(P))])
    small = np.tile(1 - .35 * np.linspace(0, 1, per), n)                                  # smaller towards the end of a thread
    if not scan and leaf < .025:                                                          # small leaves: pictures, one card each
        scan = like(np.mean([lin(c) for c in tints], 0) * LIVING, shape not in (DROP, BAR, LANCE))
        tints = tone(tints, scan)
    if scan:
        cards(k, scan, P, Dl, (0, -.8, .6) + g.normal(0, .3, (len(P), 3)), leaf * small * 1.15, tints, cup=.3, droop=.25, seed=seed + 1, share=share, cells=1 if leaf < .025 else 2,
              rough=.3 if mat is GLOSS else .55)
    else:
        t = tuple(tints) * (10 * old) + OLD[:2] if old and not k.lod else tuple(tints)
        fol(k, P, Dl, leaf * small, w, t, up=(0, -.8, .6), curl=curl, shape=OVAL if shape is DROP else shape, nt=max(nt, 2), share=share, seed=seed + 1, mat=mat)
    if bloom:
        r, m, c, each, eye = bloom
        if r >= .02:
            i = g.permutation(len(P))[: max(1, len(P) // (each * 2))]
            trumpets(k, P[i] + [0, -.02, .006], np.column_stack([g.normal(0, .45, len(i)), -np.ones(len(i)), g.uniform(-.1, .7, len(i))]), r, c, None, seed=seed + 2, share=.6)
        else:                                                                               # small ones: pictures of florets in their colours
            i = g.permutation(len(P))[: max(1, len(P) // each)]
            f = np.column_stack([g.normal(0, .45, len(i)), -np.ones(len(i)), g.uniform(-.1, .7, len(i))])
            cards(k, ("floret_0", "floret_1"), P[i] + [0, -.016, .004] + g.normal(0, .006, (len(i), 3)), np.cross(f, g.normal(0, 1, (len(i), 3))), f, r * 2.3, c, cup=.25, droop=0,
                  seed=seed + 2, share=.6, mid=True, petal=True, cells=1)
    return P


def heads(k, T, tints, seed, double=False, n=13, r=.022, faded=.15):
    """heads of geranium florets at T (one colour each from tints), a few green buds below; `faded`: a share gone over, brown at the rims"""
    g = np.random.default_rng((k.seed, seed))
    for i, t in enumerate(np.asarray(T, float).reshape(-1, 3)):
        e = unit(ball(n, -.25, g)) + g.normal(0, .12, (n, 3))
        c = lin(tints[i % len(tints)]) * (lin("#b89a88") if g.random() < faded else 1)
        cards(k, ("floret_3", "floret_4") if double else ("floret_0", "floret_1", "floret_0"), t + e * r, np.cross(e, g.normal(0, 1, (n, 3))), e, r * 1.18, [c, c * .85, c * 1.1], cup=.2, droop=0,
              seed=seed + 5 + i * 3, share=.5, mid=True, petal=True, cells=1)
        cards(k, ("floret_1",), t + unit(g.normal(0, 1, (3, 3))) * r * .55 - [0, 0, r * .36], [0, 0, 1], g.normal(0, 1, (3, 3)), .012, ["#8aa060", "#a8a060"], cup=.4, droop=0,
              seed=seed + 6 + i * 3, share=.2, mid=True, cells=1)


def zonals(k, C, tints, R=.10, H=.15, balls=4, seed=70, leaf=("#dce8cc", "#cfe0bf", "#e6eed8")):
    """balcony geraniums: round scalloped leaves (the scan) in a loose mound, a few yellow or dead below, heads of florets on bare stalks, one gone over now and then"""
    g = np.random.default_rng((k.seed, seed))
    C = np.asarray(C, float) + g.normal(0, .01, (len(C), 3)) * [1, 1, 0]
    sz = g.uniform(.8, 1.2, len(C))
    m = 30
    d = np.concatenate([ball(m, -.3, g) for _ in C])
    B = np.repeat(C, m, 0)
    f = g.uniform(.55, 1.0, (len(d), 1))
    rr = np.repeat(sz, m)[:, None] * [R, R, H]
    light = (.5 + .5 * f[:, 0]) * (.65 + .35 * np.clip(d[:, 2] + .3, 0, 1))
    cards(k, ("bigleaf_3",), B + d * rr * f, d * [.5, .5, .25] + [0, -.2, .55] + g.normal(0, .2, d.shape), d * [.3, .3, .1] + [0, -.35, 1], .072, leaf, cup=.32, droop=.18,
          seed=seed + 1, share=.4, light=light)
    o = g.random(len(d)) < .09 * (1.4 - np.clip(d[:, 2] + .3, 0, 1))                       # old leaves low in the plant
    if o.any():
        discs(k, (B + d * rr * f * .9)[o], (d * [.6, .6, .2] + [0, 0, .6])[o], .028, OLD, "#6a5a34", seed=seed + 2, share=.3)
    for j, p in enumerate(C):
        for i in range(balls):
            a = i * 2.39996 + j
            t = p + [math.cos(a) * R * .85, math.sin(a) * R * .7 - .03, H * sz[j] + g.uniform(.03, .11)]
            k.tube([p + [math.cos(a) * R * .4, math.sin(a) * R * .3, H * .6], (p + t) / 2 + [0, 0, .02], t], .0019, Mat("straw", "#6f8a48", .8, wear=0, dirt=0), 3, detail=True)
            heads(k, t[None], [tints[(i + j) % len(tints)]], seed + 5 + j * 9 + i, (j + seed) % 3 == 0)


def petunias(k, C, tints, R=.11, H=.10, per=7, seed=80, eye=None, r=.029):
    """soft cushions of hairy oval leaves, a few yellow, and trumpets in clumps that mostly look towards the street; some gone over"""
    g = np.random.default_rng((k.seed, seed))
    C = np.asarray(C, float) + g.normal(0, .012, (len(C), 3)) * [1, 1, 0]
    m = 30
    d = np.concatenate([ball(m, -.4, g) for _ in C])
    f = g.uniform(.55, 1.0, (len(d), 1))
    light = (.45 + .55 * f[:, 0]) * (.7 + .3 * np.clip(d[:, 2] + .3, 0, 1))
    o = g.random(len(d)) < .07                                                                # a few going yellow
    for q, names, t in ((~o, WIDE, tone(("#6f8f4a", "#7a9a52", "#628444"), WIDE)), (o, SERE[:1], ("#e8e0c0", "#d8c8a0"))):
        cards(k, names, (np.repeat(C, m, 0) + d * [R, R, H] * f)[q], (d + [0, 0, .3] + g.normal(0, .25, d.shape))[q], (d * [.3, .3, .1] + [0, -.35, 1])[q], .05, t, cup=.35, droop=.2,
              seed=seed + 1 + int(names is WIDE), share=.32, light=light[q])
    n = len(C) * per
    c = np.repeat(np.arange(len(C)), per)
    hub = unit(np.column_stack([g.normal(0, .8, len(C) * 2), g.normal(-.9, .4, len(C) * 2), g.uniform(.2, 1, len(C) * 2)]))       # two clumps on each cushion
    d = unit(hub[c * 2 + g.integers(0, 2, n)] + g.normal(0, .38, (n, 3)))
    d[:, 2] = np.abs(d[:, 2]) * .8 + .1
    col = np.array(tints)[g.integers(0, len(tints), n)] if len(tints) > 1 else np.array(tints * n)
    for j, t in enumerate(tints):
        q = col == t
        if q.any():
            trumpets(k, np.repeat(C, per, 0)[q] + d[q] * [R, R, H] * 1.15, d[q] + [0, -.35, .15], r, (t,), eye, seed=seed + 3 + j, share=.75)


def lobelia(k, W, D, z, tints, n=34, L=.17, seed=90):
    trail(k, W * .94, D, z, n, L, .020, .30, ("#7f9f4e", "#6f9044"), 9, seed, DROP, (.0085, 5, tints, 1, "#f2f0ea"), share=.3, nt=1)
    trail(k, W, D * .8, z + .03, n // 2, L * .4, .016, .3, ("#7f9f4e",), 7, seed + 4, DROP, (.0085, 5, tints, 1, "#f2f0ea"), share=.3, nt=1)


def irons(k, W, D, y=0.0):
    """two brackets of flat iron under a box"""
    for x in (-W * .34, W * .34):
        k.box((x, -.003, -.075), (.022, .005, .17), IRON, .001), k.box((x, -D / 2 - y, -.004), (.022, D + 2 * y, .006), IRON, .001)
        k.tube(spline([(x, -.006, -.145), (x, -D * .35, -.115), (x, -D * .80 - y, -.008)], 5), .0045, IRON, 6)


def soil(k, W, D, z):
    k.grid(lambda u, v: np.column_stack([(u - .5) * W, -D / 2 + (v - .5) * D, z + .012 * vnoise(np.column_stack([u * W, v * D, 0 * u]), .05, 4)]), 12, 3, SOIL, solid=True)


def shell(k, W, D, H, m, t=.016, rows=1, t2=.0):
    """four walls and a floor, open above"""
    for i in range(rows):
        h = H / rows
        z = (i + .5) * h
        for y in (-t / 2 - .004, -D + t / 2):
            k.box((0, y, z), (W, t, h - t2), m, .003, (4, 1, 1), grain=0)
        for s in (-1, 1):
            k.box((s * (W - t) / 2, -D / 2, z), (t, D - 2 * t - .002, h - t2), m, .003, grain=1)
    k.box((0, -D / 2, .010), (W - 2 * t, D - 2 * t, .012), m, 0)


@kind("window_garden", 19, {"wall_high": 6, "balcony": 3}, "plants", mount=(3.0, 8), scale=(.97, 1.03), budget=5400, coarse=900, grown=True)
def window_garden(k):
    """cedar, white panels, a hay rack with coir, clay, zinc, black boards, pots on an iron shelf, painted scallops; geraniums, petunias, succulents, herbs, grasses, ferns, cacti, nasturtiums.
    16-18 in the boxes of sorts 0, 5 and 4: ivy geraniums, a box left to itself, white petunias with periwinkle and alyssum"""
    n = k.n
    b = n // 2 if n < 16 else (0, 5, 4)[n - 16]
    k.ops.append(lambda V: np.column_stack([V[:, 0], np.where(V[:, 1] > .02, .02 + (V[:, 1] - .02) * .2, V[:, 1]), V[:, 2]]))      # leaves lean on the pane, none of them grows through it
    g = np.random.default_rng((k.seed, 3))
    W, D, H = [(1.00, .20, .185), (1.06, .21, .200), (.96, .20, .17), (.82, .19, .17), (.92, .18, .165), (1.08, .20, .22), (.92, .17, .13), (.98, .20, .19)][b]
    z = H - .028
    if b == 0:
        m = Mat("wood", ["#a5734a", "#96683f"][n % 2] if n < 16 else "#8c8376", .8, wear=.3, dirt=.6, var=.12)      # 16 gone grey
        shell(k, W, D, H, m, .018, 2, .004), irons(k, W, D)
        for x in (-W / 2 + .03, W / 2 - .03):
            k.box((x, -D - .006, H / 2), (.034, .012, H + .004), m.but(tint=m.tint * .85), .002, grain=2)
    elif b == 1:
        m = Mat("wood_paint", ["#ece7da", "#dfe3df"][n % 2], .5, wear=.7, dirt=.45)
        shell(k, W, D, H, m, .018)
        for y, h in ((H - .010, .022), (.012, .026)):                                       # mouldings above and below, three panels between
            k.box((0, -D - .008, y), (W + .03, .020, h), m, .006, (4, 1, 1), grain=0)
            for s in (-1, 1):
                k.box((s * (W / 2 + .006), -D / 2, y), (.016, D, h), m, .005, grain=1)
        for i in range(3):
            x, w = (i - 1) * W * .322, W * .27
            for a, c, e, f in ((0, H / 2 + .048, w, .012), (0, H / 2 - .040, w, .012), (-w / 2, H / 2 + .004, .012, .098), (w / 2, H / 2 + .004, .012, .098)):
                k.box((x + a, -D - .005, c), (e, .012, f), m, .003, detail=True)
        for x in (-W * .36, W * .36):                                                       # corbels
            with k.at(x, 0, 0, ry=90):
                p = [(0, 0), (0, -D * .86), (.028, -D * .84), (.045, -D * .62), (.060, -D * .52), (.095, -D * .42), (.125, -D * .20), (.150, -D * .16), (.165, 0)]
                k.prism(p, -.022, .022, m, .003)
    elif b == 2:                                                                            # a basket of iron with a lining of coir
        t = np.linspace(0, 1, 9)
        cy, cz = -D * np.sin(t * math.pi / 2) ** .9, .0 + H * (1 - np.cos(t * math.pi / 2)) ** .95
        coir = Mat("straw", "#6f4f30", .98, wear=0, dirt=.2, cut=False)
        fn = lambda u, v: np.column_stack([(u - .5) * (W - .02), np.interp(v, t, cy) + .012 * (vnoise(np.column_stack([u * W, v * .3, 0 * u]), .05, 7) - .3), np.interp(v, t, cz) + .010 * (vnoise(np.column_stack([u * W, v * .3, 0 * u + 3]), .06, 9) - .3)])  # noqa: E731
        k.grid(fn, 26 if not k.lod else 9, 8 if not k.lod else 4, coir, thick=.012)
        for s in (-1, 1):
            q = np.column_stack([0 * t + s * (W / 2 - .012), cy, cz])
            k.grid(lambda u, v, q=q: np.column_stack([0 * u + q[0, 0], np.interp(u, t, cy) * v, H + (np.interp(u, t, cz) - H) * (.3 + .7 * v)]), 8, 3, coir, thick=.008)
        for i in range(13):
            x = -W / 2 + W * i / 12
            k.tube(np.column_stack([0 * t + x, cy - .010, cz - .004]), .0036, IRON, 5)
        for a, c in ((-D - .010, H - .002), (-D * .93 - .012, H * .55), (-.006, H - .002), (-.006, .0)):
            k.tube([(-W / 2, a, c), (W / 2, a, c)], .0048, IRON, 6)
        for s in (-1, 1):
            k.tube([(s * W / 2, 0, H - .002), (s * W / 2, -D - .010, H - .002)], .0048, IRON, 6)
    elif b == 3:
        m = Mat("terracotta", ["#a8643f", "#b5764f"][n % 2], .92, wear=.35, dirt=.6)
        t, cl = .020, clay(m.tint, H, k.seed % 991)
        for y0, y1 in ((-.004, -t), (-D + t, -D)):
            fw = lambda u, v, y1=y1: np.column_stack([(u - .5) * (W - .04 * (1 - v)), 0 * u + y1 + (.014 * (1 - v) if y1 < -.1 else 0), v * H])  # noqa: E731
            k.grid(fw, 8, 4, m, thick=t, tint=lambda u, v, fw=fw: cl(fw(u, v)))
        for s in (-1, 1):
            k.box((s * (W / 2 - t / 2 - .008), -D / 2, H / 2), (t, D - .02, H), m, .004, tint=cl)
        k.box((0, -D / 2, .010), (W - .05, D - .03, .016), m, .002)
        k.box((0, -D - .002, H - .014), (W + .012, .018, .030), m, .006, (4, 1, 1))
        for s in (-1, 1):
            k.box((s * W / 2, -D / 2, H - .014), (.018, D, .030), m, .006)
        for i in range(9):                                                                 # garlands in relief
            x = (i - 4) * W / 9.4
            k.tube([(x + (W / 9.4 - .012) * (a - .5), -D - .002, H * .62 - .030 * math.sin(a * math.pi)) for a in np.linspace(0, 1, 7)], .0042, m, 5, detail=True)
        irons(k, W, D)
    elif b == 4:
        m = Mat("galv", ["#8d9293", "#9aa09f"][n % 2], .42, wear=.35, dirt=.4)
        shell(k, W, D, H, m, .004)
        k.tube([(-W / 2, -.004, H), (-W / 2, -D, H), (W / 2, -D, H), (W / 2, -.004, H)], .0065, m, 7)
        for h in (.30, .36):
            k.tube([(-W / 2, -D - .001, H * h), (W / 2, -D - .001, H * h)], .0035, m, 5)
        for x in (-W * .30, W * .30):                                                       # rings
            k.box((x, -D - .003, H * .74), (.030, .004, .020), m, .001), k.tube(np.column_stack([x + .026 * np.cos(np.linspace(0, TAU, 15)[:-1]), np.full(14, -D - .011), H * .74 - .028 + .026 * np.sin(np.linspace(0, TAU, 15)[:-1])]), .0032, m, 5, closed=True)
        irons(k, W, D)
    elif b == 5:
        m = Mat("paint", ["#26282a", "#3a3f3c"][n % 2], .5, .2, wear=.35 if n < 16 else .7, dirt=.45 if n < 16 else .75)
        shell(k, W, D, H, m, .012)
        k.box((0, -D / 2, -.012), (W * .86, D * .7, .020), IRON, .002)
        for x in (-W * .4, W * .4):
            k.box((x, -.010, H * .5), (.04, .012, H * .8), IRON, .001)
    elif b == 6:                                                                           # pots on a shelf of iron
        for y in np.linspace(-.012, -D + .006, 6):
            k.box((0, y, .004), (W, .014, .005), IRON, .001)
        k.tube([(-W / 2, -.004, .062), (-W / 2, -D, .062), (W / 2, -D, .062), (W / 2, -.004, .062)], .0045, IRON, 6)
        for x in np.linspace(-W / 2, W / 2, 6):
            k.tube([(x, -D, .003), (x, -D, .062)], .0036, IRON, 5)
        irons(k, W, D)
    else:
        m = Mat("wood_paint", ["#3a8a8c", "#d9a32e"][n % 2], .55, wear=.75, dirt=.45)
        shell(k, W, D, H, m, .016)
        N = 11                                                                             # a scalloped edge before the lower half
        a = np.linspace(math.pi, TAU, 7)
        p = [(-W / 2, H * .55)] + [((i + .5) / N * W - W / 2 + W / N / 2 * math.cos(e), H * .14 + W / N / 2 * .8 * math.sin(e)) for i in range(N) for e in a] + [(W / 2, H * .55)]
        with k.at(0, -D, 0, rx=90):
            k.prism(p, .001, .012, Mat("wood_paint", "#efe6d2", .55, wear=.6, dirt=.4), .002)
        irons(k, W, D)
    X = lambda m, y=-.52, h=0.0: np.column_stack([((np.arange(m) + .5) / m - .5) * (W - .05) + g.normal(0, .012, m), D * y + g.normal(0, .010, m), np.full(m, z + h)])  # noqa: E731
    w, d = W - .04, D - .04
    if b != 6:
        soil(k, w, d, z) if b != 2 else soil(k, W - .03, D - .015, z - .004)
    if n == 0:
        zonals(k, X(6), ("#c4201c", "#d23428"), .10, .16, 5), trail(k, w, D, z, 13, .42, .040, .42, ("#b4c4a4", "#a8ba98", "#c0ccb0"), 13, 21, HEART, scan=HEARTS)
    elif n == 1:
        zonals(k, X(6), ("#e07a9a", "#f0ece6", "#e8a0b4"), .10, .15, 5)
        trail(k, w, D, z, 30, .15, .017, .25, ("#8fa86a",), 8, 22, DROP, (.0070, 4, ("#f4f2ec",), 1, "#e0d890"), nt=1, share=.3)
    elif n == 2:
        petunias(k, X(6), ("#5a3a9a", "#efeaf2", "#7a4ab0")), lobelia(k, w, D, z, ("#4a5ac8", "#5f70d8"))
    elif n == 3:
        petunias(k, X(6, -.45, .02), ("#b8246a", "#c83a80", "#e8b0cc"), H=.13)
        trail(k, w, D, z, 11, .36, .062, .46, ("#f0f4a0", "#e0e890", "#f8f8b4"), 9, 24, HEART, scan=HEARTS)
    elif n == 4:
        petunias(k, X(7), ("#e88aa8", "#e8604a", "#f0a4b8"), per=8)
        trail(k, w, D, z, 20, .40, .030, .30, ("#7f9f56", "#6f9048"), 11, 25, OVAL, (.027, 5, ("#e88aa8", "#e8604a", "#f0b0c0"), 4, "#f0e0a0"))
    elif n == 5:
        petunias(k, X(7), ("#f0a01c", "#e8602a", "#f2cc3a"), per=11, r=.018, eye="#7a3a1c")
        trail(k, w, D, z, 18, .55, .019, .52, ("#b9c8c4", "#a9bab8"), 21, 26, OVAL, curl=.1)
    elif n == 6:
        at = len(k.parts)
        rosettes(k, X(7, -.52, .028), g.uniform(.065, .095, 7), ("#a9c2b4", "#c9a6a6", "#93a9b8", "#b7c99a"), 16, tip="#c98a8a"), rosettes(k, X(6, -.25, .055), g.uniform(.06, .08, 6), ("#7f8f5a", "#6a3a44"), 14, seed=13)
        keep(k, at)
        mounds(k, X(5, -.8), .05, .035, ("#c9a23c", "#9fb84a"), 40, .020, .42, seed=23)
        trail(k, w, D, z, 26, .45, .0135, .52, ("#9fb87a", "#8fac6e"), 28, 27, OVAL, nt=2, mat=GLOSS, share=.3, curl=-.2)
    elif n == 7:
        C = X(6)
        mounds(k, C[:1], .10, .20, ("#6f8a68", "#5f7c5c"), 170, .035, .06, BAR, 31, up=.9), mounds(k, C[1:2], .10, .12, ("#6fa04a", "#82b056"), 90, .034, .40, OVAL, 32, up=.5, nt=2)
        tufts(k, C[2:3], .24, ("#7fa060", "#6c9152"), 34, .013, .35, .30, 33), mounds(k, C[3:4], .10, .15, ("#9fb29a", "#b0c0a8"), 80, .045, .24, OVAL, 34, up=.7, nt=2)
        mounds(k, C[4:5], .10, .13, ("#4f8a3c", "#5f9a46"), 130, .024, .42, OVAL, 35, up=.5), mounds(k, C[5:], .09, .09, ("#7a9a62", "#93ac78"), 150, .014, .30, DROP, 36)
        trail(k, w * .9, D, z, 14, .30, .022, .07, ("#6f8a68", "#5f7c5c"), 26, 28, BAR, (.007, 5, ("#a8b4e0",), 9, None), nt=1, share=.3)
    elif n == 8:
        tufts(k, X(5, -.35), .30, ("#a9b88c", "#c2b478"), 50, .010, .55, .60, 41, "#d9c78c")
        mounds(k, X(5, -.65), .09, .10, ("#7fa04e", "#8fae5c"), 60, .045, .14, DROP, 42, up=.7), flowers(k, X(6, -.7), .09, .25, 8, .026, 10, ("#f4f1ea",), "#e8b830", seed=43, lean=.9)
        trail(k, w, D, z, 14, .22, .020, .30, ("#a9b8a0",), 10, 44, OVAL)
    elif n == 9:
        C = X(6, -.45)
        mounds(k, C, .085, .13, ("#a9b79a", "#93a586", "#b9c3a8"), 60, .060, .085, DROP, 45, up=1.0, low=.0)
        m = len(C) * 15
        a, s = g.uniform(0, TAU, m), np.sqrt(g.uniform(0, 1, m))
        q = np.column_stack([np.cos(a) * s * .45, np.sin(a) * s * .45 - .1, np.ones(m)])
        B, L = np.repeat(C + [0, 0, .06], 15, 0) + q * [.08, .08, 0], g.uniform(.16, .25, m)
        cards(k, ("lavender_0", "lavender_1"), B, q, np.column_stack([g.normal(0, .5, m), -np.ones(m), .2 + 0 * L]), L, ("#f0f0f0", "#e0e4f0", "#d8d8e8"), cup=.05, droop=.03, seed=61,
              share=.5, petal=True)
        lobelia(k, w, D, z, ("#5a6ad0", "#8a9ae8", "#efeef6"), 24, .15)
    elif n in (10, 11):
        a = np.arange(9) * 2.39996
        q = np.linspace(0, 1, 6)
        F = X(5) if n == 10 else X(3, -.45)[::2]                                           # fronds: pictures that rise and arch over
        e = (a[None] + g.uniform(-.3, .3, (len(F), 9))).ravel()
        o = unit(np.column_stack([np.cos(e), np.sin(e) * .6 - .2, 0 * e]))                   # most of them lean out over the front
        cards(k, ("fern_0", "fern_1"), np.repeat(F, 9, 0) + o * .01, o * .6 + [0, 0, .9] + g.normal(0, .12, (len(e), 3)), o * [.3, .3, 0] + [0, -.25, 1], g.uniform(.20, .30, len(e)),
              tone(("#6f9a44", "#5f8a3a", "#7fa64e", "#88a850"), ("fern_0", "fern_1")), cup=.12, droop=.6, seed=50 + n, share=.55, cells=3)
        if n == 10:
            trail(k, w, D, z, 16, .50, .036, .42, ("#d8dcb8", "#c4cca8", "#e4e4c4"), 14, 52, HEART, scan=HEARTS)
        else:
            C = X(5)
            mounds(k, C, .11, .14, ("#6a3a30", "#7f4a38", "#5f6a34"), 60, .058, .46, OVAL, 53, up=.5, nt=2, mat=GLOSS)
            m = 60
            d_ = ball(m, .0, g)
            blooms(k, np.repeat(C, 12, 0) + d_ * [.11, .11, .15] + [0, -.012, .015], d_ + [0, -.6, .2], .0165, 4, ("#f0c8cc", "#e88a94", "#f4eee8"), cup=.25, wide=1.0, eye="#e8c040", seed=54, share=.55)
            trail(k, w, D, z, 12, .30, .030, .40, ("#b8c4a4", "#a4b490"), 11, 55, HEART, scan=HEARTS)
    elif n == 16:                                                                          # ivy geraniums: shield leaves and heads of florets on long shoots over the front
        P = trail(k, w, D, z, 15, .46, .05, .4, ("#e4ecd8", "#d4dec8", "#c8d4bc"), 11, 61, scan=("ivyleaf_0", "ivyleaf_1", "ivyleaf_2", "ivyleaf_3"))
        C = X(5, -.5)
        d = np.concatenate([ball(26, -.4, g) for _ in C])
        cards(k, ("ivyleaf_0", "ivyleaf_1", "ivyleaf_2", "ivyleaf_3"), np.repeat(C, 26, 0) + d * [.1, .08, .07], d * [.5, .5, .2] + [0, -.3, .5], d * [.3, .3, .1] + [0, -.4, 1], .05,
              ("#e4ecd8", "#d4dec8", "#c8d4bc"), cup=.3, droop=.15, seed=62, share=.4)
        i = g.permutation(len(P))[:9]
        tops = np.concatenate([P[i] + [0, -.03, .02], np.repeat(C, 2, 0) + g.normal(0, .04, (10, 3)) * [1, .6, .3] + [0, -.04, .08]])
        heads(k, tops, ("#d8408a", "#c83070", "#e06aa0"), 63, n=11, r=.02)
    elif n == 17:                                                                          # left to itself: a leggy geranium half dead, dry grass, weeds, a dead stalk
        C = X(4, -.5)
        zonals(k, C[1:2], ("#b8281c",), .07, .20, 2, 120)
        discs(k, C[1] + ball(10, -.2, g) * [.06, .06, .1] + [0, 0, .05], ball(10, .2, g) + [0, 0, .5], .03, OLD, "#5a4a30", seed=121, share=.3)
        tufts(k, C[2:4], .24, ("#b8a878", "#a89868", "#c8b888", "#8a8a5a"), 30, .010, .42, .6, 122, "#8a7a58")
        mounds(k, X(3, -.75), .05, .035, ("#6f8f42", "#7f9a4a", "#a8a050"), 26, .016, .5, OVAL, 123, up=.6, nt=2)
        for i in range(3):
            x = C[0, 0] + g.normal(0, .03)
            k.tube(spline([(x, C[0, 1], z), (x + g.normal(0, .02), C[0, 1] - .01, z + .12), (x + g.normal(0, .05), C[0, 1] - .03, z + g.uniform(.2, .3))], 4), np.linspace(.0035, .0015, 9),
                   Mat("wood_grey", "#7a6a52", .9, wear=0, dirt=.3), 4)
        fol(k, C[0] + g.normal(0, .04, (8, 3)) * [1, 1, 2] + [0, 0, .1], g.normal(0, 1, (8, 3)) + [0, 0, -.6], .05, .3, OLD[2:], curl=.6, fold=.6, shape=OVAL, nt=2, share=.3, seed=124)
    elif n == 18:                                                                          # white petunias, periwinkle hanging over the front, sweet alyssum in between
        petunias(k, X(5), ("#f2eeea", "#ece6ee", "#f4f0e8"), per=6, seed=130)
        m = 10 if not k.lod else 5
        for i in range(m):
            x = (i + .5 - m / 2) * w / m + g.normal(0, .02)
            sprig(k, f"twig_vinca_{i % 2}", (x, -D - .01 - g.uniform(0, .02), z + .01), (g.normal(0, .35), -.55, -1), g.uniform(.15, .26), (g.normal(0, .6), -1, g.uniform(-.3, .9)), -.12, .25,
                  lin("#e8eedc") * g.uniform(.7, 1.05), 3)
        B = X(9, -.8, .02)
        cards(k, ("floret_0", "floret_1"), np.repeat(B, 14, 0) + g.normal(0, 1, (126, 3)) * [.025, .02, .012], [0, -.4, 1], g.normal(0, 1, (126, 3)), .011, ("#f4f2ee", "#ecead8"),
              cup=.2, droop=0, seed=131, share=.3, mid=True, petal=True, cells=1)
        mounds(k, B, .035, .025, ("#6f8f4a", "#7a9a52"), 10, .015, .3, OVAL, 132, up=.4, nt=2)
    elif b == 6:
        for i in range(4):
            x, r, h = (i - 1.5) * W * .245 + g.normal(0, .008), .074 + .006 * (i % 2), .128 + .012 * ((i * 7 + n) % 3)
            with k.at(x, -D / 2, .007):
                c = lin("#a8643f") * g.uniform(.75, 1.25)
                k.lathe(fillet([(0, .0), (r * .70, 0), (r * .93, h - .028), (r * 1.04, h - .027), (r * 1.06, h), (r * .95, h), (r * .92, h - .02), (0, h - .02)], .002), Mat("terracotta", c, .92, wear=.35, dirt=.65), 20,
                        tint=clay(c, h, k.seed % 991 + i))
                k.lathe([(0, h - .017), (r * .92, h - .018)], SOIL, 14)
            p = np.array([[x, -D / 2, h - .012]])
            at = len(k.parts)
            if n == 12:
                zonals(k, p, ([["#c4201c"], ["#f0ece6"], ["#e88a74"], ["#d8487a"]][i]), .095, .16, 5, 70 + i * 40)
            elif i == 0:                                                                    # a column with ribs
                with k.at(x, -D / 2, h - .02):
                    t = np.linspace(0, math.pi / 2, 5)
                    k.lathe([(.026, 0), (.031, .08), (.030, .16)] + [(.030 * math.cos(e), .16 + .030 * math.sin(e)) for e in t[1:]], Mat("leaf", "#4f7a4a", .7, wear=0, dirt=.1, cut=False), 12)
                    a = np.arange(9) / 9 * TAU
                    P = np.array([(.032 * math.cos(e), .032 * math.sin(e), h_) for e in a for h_ in np.linspace(.02, .17, 8)])
                    fol(k, P, P * [1, 1, 0] + [0, 0, .006], .012, .06, ("#e8dcb8",), curl=0, shape=BAR, nt=1, share=.25, seed=71)
            elif i == 1:
                rosettes(k, p + [0, 0, .015], .11, ("#8fa58a",), 22, .22, 72, tip="#a8705a")
            elif i == 2:                                                                    # jade
                for j in range(5):
                    a = j * 2.4
                    k.tube([p[0], p[0] + [math.cos(a) * .035, math.sin(a) * .035, .07], p[0] + [math.cos(a) * .06, math.sin(a) * .06, .13]], [.007, .005, .003], Mat("wood", "#7a6a4a", .9, wear=0), 5)
                d_ = ball(80, .0, g)
                fol(k, p + d_ * [.085, .085, .085] + [0, 0, .085], d_ + [0, 0, .5], .034, .55, ("#5f8a4a", "#6f9a54", "#87a85e"), curl=-.1, shape=SPOON, nt=2, share=.4, mat=GLOSS, seed=73, tip="#a85a44")
            else:
                d_ = ball(90, .1, g)
                fol(k, p + d_ * .012, d_ + [0, 0, .4], .13, .045, ("#7f9a7a", "#8fa886"), curl=.12, fold=.5, shape=DROP, nt=1, share=.35, mat=GLOSS, seed=74, tip="#c9b48a")
            if n != 12:
                keep(k, at)
    elif n == 14:
        m = 120
        q = g.uniform(-.5, .5, (m, 2)) * [w * 1.05, D * 1.05] - [0, D / 2 + .012]
        h = g.uniform(.05, .17, m)
        N = np.column_stack([g.normal(0, .35, m), g.normal(-.45, .35, m), np.ones(m)])
        R = ("#e8f4e0", "#d8e8d0", "#f4fcec")                                              # round leaves on their stalks: the scalloped picture
        cards(k, ("bigleaf_3",), np.column_stack([q, z + h]), np.cross(N, g.normal(0, 1, (m, 3))), N, .068, R, cup=.18, droop=0, seed=3, share=.45, mid=True)
        fol(k, np.column_stack([q, z + 0 * h]), np.column_stack([0 * h, 0 * h, h]) + .001, h, .010, ("#a9b86a",), curl=0, shape=BAR, nt=1, share=.2, seed=4)
        trumpets(k, np.column_stack([q, z + h + .03])[::7], N[::7] + [0, -.6, 0], .026, ("#f07a1c", "#e8481c", "#f2b02a"), "#9a3010", seed=5, share=.7)
        s = np.linspace(.05, 1, 9)                                                          # shoots that hang down with the same round leaves
        for i in range(11):
            x, L = (i - 5) * w / 11 + g.normal(0, .02), g.uniform(.14, .42)
            Q = np.column_stack([x + g.normal(0, .05) * s, -D - .02 - .03 * np.sin(s * 3), z + .02 - L * s])
            k.tube(Q, .0016, Mat("straw", "#a9b86a", .8, wear=0, dirt=0), 3, detail=True)
            f = np.column_stack([g.normal(0, .4, 9), -np.ones(9), g.uniform(.2, .8, 9)])
            cards(k, ("bigleaf_3",), Q + g.normal(0, .016, Q.shape) + [0, -.02, 0], np.cross(f, g.normal(0, 1, (9, 3))), f, .064, R, cup=.18, droop=0, seed=100 + i, share=.5, mid=True)
            trumpets(k, Q[3::4] + [0, -.045, .01], np.tile([0, -1, .3], (len(Q[3::4]), 1)), .024, ("#f07a1c", "#f2b02a"), "#9a3010", seed=140 + i, share=.8)
    else:
        C = X(6, -.42)
        mounds(k, C, .085, .12, ("#5f8a3c", "#6f9a48"), 60, .046, .10, DROP, 56, up=.6)
        d_ = ball(42, .25, g)
        for j, t in enumerate(("#f08a1c", "#f2b82a")):                                      # marigolds: rows of petals one upon the other
            for f, e in ((1, .22), (.72, .5), (.45, .9)):
                blooms(k, (np.repeat(C, 7, 0) + d_ * [.085, .085, .125] + [0, -.01, .02])[j::2] + [0, 0, .004 * (1 - f)], d_[j::2] + [0, -.3, .5], .022 * f, 9, (t,), cup=e, wide=1.1, seed=57 + j, share=.6 if f == 1 else .01)
        V = X(9, -.86)
        mounds(k, V, .055, .045, ("#6f9a48",), 26, .026, .34, OVAL, 58)
        blooms(k, np.repeat(V, 4, 0) + g.normal(0, .028, (36, 3)) * [1, .6, .5] + [0, -.02, .05], np.column_stack([g.normal(0, .3, 36), -np.ones(36), .5 + 0 * g.random(36)]), .0165, 5, ("#5a3a9a", "#f0d84a", "#efeaf4"), cup=.12, wide=1.2, eye="#3a1f5a", seed=59, share=.6)
        trail(k, w, D, z, 26, .16, .013, .25, ("#8fa86a",), 8, 60, DROP, (.0070, 4, ("#f4f2ec",), 1, "#e0d890"), nt=1, share=.3)
    pictures(k)


# ------------------------------------------------------------------ what a house says beside its door and its garage
FIT = {"wall_door": 6, "alley": 1}
ENAMEL = lambda c: Mat("ceramic", c, .28, wear=.25, dirt=.4)  # noqa: E731


def plate(k, w, h, m, lines, rim=None, r=.012, shape=None, screws="#8d9190", bend=.0, t=.0025):
    """a small sign on the wall, its middle at the origin. lines: (words, font, height of a capital, ink, z, how wide at most)"""
    g = np.random.default_rng((k.seed, 5))
    with k.at(0, -bend, 0, rx=math.degrees(bend * 1.2 / h), ry=g.normal(0, 1.1)):               # one that hangs by its upper edge stands off the wall below
        with k.at(0, 0, 0, rx=90):
            p = shape if shape is not None else _round(w, h, r)
            k.prism(p, 0, t, m, .0006)
            if rim:
                i = .0065
                k.prism(_round(w - i * 2, h - i * 2, max(.002, r - i)) if shape is None else [(x * (1 - 2 * i / w), y * (1 - 2 * i / h)) for x, y in shape], t, t + .0004, Mat("paint", rim, .4, wear=.3, dirt=.3), 0,
                        holes=[_round(w - i * 2 - .008, h - i * 2 - .008, max(.002, r - i - .004)) if shape is None else [(x * (1 - 2 * (i + .004) / w), y * (1 - 2 * (i + .004) / h)) for x, y in shape]])
        for a, font, s, c, z, q in lines:
            with k.at(0, -t - .0004, z, rx=90):
                k.letters(a, font, s, .0004, Mat("paint", c, .45, wear=.25, dirt=.2), width=w * q)
    if screws:
        for x in (-1, 1):
            for z in (-1, 1) if h > .16 else (0,):
                with k.at(x * (w / 2 - .011), -t - bend, z * (h / 2 - .011), rx=90):
                    k.lathe([(0, .0022), (.0028, .0020), (.0040, .0004), (.0040, -.003)], Mat("steel", screws, .4, wear=.4, dirt=.5), 9, detail=True)


def _round(w, h, r, n=4):
    a = np.linspace(0, math.pi / 2, n + 1)
    return [(sx * (w / 2 - r) + r * math.cos(e + o), sz * (h / 2 - r) + r * math.sin(e + o)) for (sx, sz), o in zip(((1, 1), (-1, 1), (-1, -1), (1, -1)), (0, math.pi / 2, math.pi, 1.5 * math.pi)) for e in a]


def paint_on(k, P, c, t=.0036, holes=()):
    """a flat shape on a sign: points (x, z)"""
    a = np.array(P)
    if np.sum(a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1)) < 0:
        P = P[::-1]
    with k.at(rx=90):
        k.prism(P, t, t + .0004, Mat("paint", c, .45, wear=.25, dirt=.2), 0, holes=holes)


def ring_(r, n=20, x=0.0, z=0.0, f=1.0, o=0.0):
    return [(x + r * math.cos(a + o), z + r * f * math.sin(a + o)) for a in np.arange(n) / n * TAU]


@kind("door_sign", 20, FIT, "sign", mount=(1.35, 1.75), scale=(.95, 1.05), budget=3000, coarse=260)
def door_sign(k):
    """enamel, brass, slate, wood and paper beside front doors: no menus, the bell is broken, the cat is in charge"""
    n = k.n
    B, M, H, R, D, G, O, P = "BarlowCondensed-Bold", "BarlowCondensed-Medium", "GochiHand", "CaveatBrush", "DMSerifDisplay", "PermanentMarker", "Oswald", "PlayfairDisplay"
    if n == 0:
        plate(k, .20, .125, ENAMEL("#efece2"), [("NO SOLICITING", B, .021, "#1f3f7a", .016, .82), ("thank you", D, .013, "#1f3f7a", -.022, .5)], "#1f3f7a")
    elif n == 1:
        plate(k, .17, .085, Mat("steel", "#b08d4a", .32, wear=.5, dirt=.5), [("DELIVERIES", D, .013, "#3a2c14", .012, .8), ("ring twice", D, .0105, "#3a2c14", -.014, .6)], r=.004, screws="#b08d4a", bend=.0008)
    elif n == 2:
        plate(k, .19, .16, Mat("wood", "#a98254", .8, wear=.3, dirt=.45), [("please take", R, .021, "#f2ead6", .042, .84), ("off your", R, .021, "#f2ead6", .004, .6), ("shoes", R, .029, "#f2ead6", -.040, .6)], r=.010, t=.010, bend=.0005)
    elif n == 3:
        plate(k, .22, .15, ENAMEL("#17191c"), [("BEWARE", B, .026, "#f0ece0", -.022, .80), ("of the cat", D, .015, "#f0ece0", -.052, .6)], "#f0ece0")
        paint_on(k, [(-.040, .012), (-.040, .030), (-.030, .044), (-.012, .046), (.004, .040), (.012, .050), (.014, .062), (.022, .054), (.031, .056), (.036, .063), (.040, .050), (.038, .040), (.030, .034), (.027, .012), (.021, .012), (.019, .026), (-.018, .026), (-.022, .012)], "#f0ece0")
        k.tube([(-.040, -.0042, .034), (-.052, -.0042, .042), (-.056, -.0042, .058), (-.050, -.0042, .066)], .0022, Mat("paint", "#f0ece0", .45), 5)
    elif n == 4:
        plate(k, .24, .16, Mat("paint", "#e8b820", .45, wear=.6, dirt=.45), [("DOG IN YARD", B, .029, "#17181a", -.040, .86)], "#17181a")
        for x, z, r in ((0, .012, .021), (-.026, .034, .0088), (-.010, .046, .0095), (.010, .046, .0095), (.026, .034, .0088)):
            paint_on(k, ring_(r, 14, x, z, .9 if r > .02 else 1.25), "#17181a")
    elif n == 5:
        plate(k, .216, .14, Mat("paper", "#f0ede2", .8, wear=0, dirt=.25), [("BELL BROKEN", G, .017, "#1c1c22", .030, .82), ("please knock", G, .014, "#1c1c22", -.004, .74), ("loudly!", H, .015, "#b0281c", -.038, .4)], r=.002, screws=None, bend=.006, t=.0006)
        for x in (-1, 1):
            with k.at(x * .100, -.0085, .066, ry=x * 40):
                k.box((0, 0, 0), (.050, .0006, .017), Mat("plastic", "#3a6aa8", .5, wear=.1), 0)
    elif n == 6:
        plate(k, .23, .12, Mat("concrete", "#3f4548", .75, wear=.3, dirt=.35), [("welcome", R, .040, "#efeadd", 0, .8)], r=.003, t=.008, bend=.0005)
        k.tube([(-.085, -.004, .058), (0, -.006, .120), (.085, -.004, .058)], .0016, Mat("straw", "#8a7350", .95), 5)
    elif n == 7:
        plate(k, .18, .18, Mat("plastic", "#efede6", .4, wear=.3, dirt=.45), [("NO MENUS", B, .024, "#c42a1e", .050, .84), ("NO FLYERS", B, .024, "#c42a1e", .010, .84), ("no exceptions", M, .014, "#26282c", -.030, .72), ("coupons are ok", H, .012, "#26282c", -.060, .74)], "#c42a1e", r=.018)
    elif n == 8:
        plate(k, .28, .09, Mat("wood_grey", "#8f7f69", .9, wear=.3, dirt=.5), [("upstairs flat", H, .024, "#1f2420", .010, .72)], r=.006, t=.014)
        paint_on(k, [(-.05, -.030), (.045, -.030), (.045, -.036), (.062, -.027), (.045, -.018), (.045, -.024), (-.05, -.024)], "#1f2420", .0152)
    elif n == 9:
        plate(k, .22, .14, ENAMEL("#24457a"), [("PACKAGES", B, .026, "#f2efe6", .034, .82), ("side door", M, .018, "#f2efe6", -.002, .6)], "#f2efe6")
        paint_on(k, [(.06, -.036), (-.035, -.036), (-.035, -.026), (-.064, -.041), (-.035, -.056), (-.035, -.046), (.06, -.046)], "#f2efe6")
    elif n == 10:
        plate(k, .22, .12, ENAMEL("#1f4f3a"), [("GARDEN", P, .024, "#efe6c8", .018, .8), ("ENTRANCE", P, .016, "#efe6c8", -.026, .7)], "#efe6c8", r=.020)
    elif n == 11:
        plate(k, .20, .15, Mat("paper", "#cfe0ea", .8, wear=0, dirt=.2), [("baby sleeping", H, .019, "#26407a", .036, .84), ("do NOT ring", G, .018, "#c4342a", 0, .8), ("we will see you", H, .012, "#26407a", -.036, .66)], r=.002, screws=None, bend=.005, t=.0006)
        for x in (-1, 1):
            k.box((x * .088, -.008, .064), (.040, .0006, .014), Mat("plastic", "#e8dfb8", .5, wear=0), 0)
    elif n == 12:
        plate(k, .26, .08, Mat("paint", "#2b2d2f", .5, wear=.7, dirt=.4), [("POST NO BILLS", O, .026, "#e8e4d6", 0, .86)], r=.004)
    elif n == 13:
        plate(k, .22, .17, Mat("wood_paint", "#dfe6e2", .6, wear=.8, dirt=.5), [("CLOSE", B, .032, "#1f5a58", .046, .7), ("THE GATE", B, .024, "#1f5a58", .002, .8), ("the dog is faster than you", H, .012, "#8a3a2a", -.048, .88)], r=.004, t=.009)
    elif n == 14:
        plate(k, .16, .16, ENAMEL("#1f3568"), [("UNITS", M, .018, "#f2efe6", .036, .7), ("1 - 4", B, .046, "#f2efe6", -.020, .76)], "#f2efe6")
    elif n == 15:
        plate(k, .21, .13, Mat("rust", "#4f8a78", .75, .2, wear=.2, dirt=.4), [("BUILT", D, .014, "#1d3a30", .034, .4), ("1907", D, .038, "#1d3a30", -.012, .66)], r=.004, shape=ring_(.105, 28, f=.64), screws=None, bend=.0006, t=.006)
    elif n == 16:
        plate(k, .30, .075, Mat("paint", "#e8b820", .45, wear=.6, dirt=.4), [("MIND YOUR HEAD", B, .030, "#17181a", 0, .84)], r=.003)
    elif n == 17:
        plate(k, .20, .20, Mat("wood_paint", "#e8a0ac", .6, wear=.6, dirt=.4), [("a quiet", R, .023, "#4a1f3a", .056, .6), ("knitting", R, .030, "#4a1f3a", .012, .8), ("house", R, .023, "#4a1f3a", -.036, .5)], r=.030, t=.008)
        k.tube(np.column_stack([np.linspace(-.05, .05, 13), np.full(13, -.0095), -.072 + .008 * np.sin(np.linspace(0, 6 * math.pi, 13))]), .0020, Mat("fleece", "#c42a5a", .95), 5)
    elif n == 18:
        plate(k, .22, .17, Mat("paint", "#f0ede2", .5, wear=.4, dirt=.35), [("EVERYONE", B, .026, "#1c1c22", -.026, .84), ("welcome", R, .023, "#1c1c22", -.060, .6)], r=.010)
        for i, c in enumerate(("#d8342a", "#f08a24", "#f0cc3a", "#3f9a4a", "#2f6fb8", "#7a4aa0")):
            paint_on(k, [(-.095, .070 - i * .0125), (-.095, .0578 - i * .0125), (.095, .0578 - i * .0125), (.095, .070 - i * .0125)], c)
    else:
        plate(k, .22, .15, Mat("paint", "#dfe9ee", .5, wear=.5, dirt=.4), [("POWERED BY", M, .015, "#2a4f6a", -.002, .7), ("FOG", B, .034, "#2a4f6a", -.036, .5)], "#2a4f6a", r=.014)
        for x, z, r in ((-.030, .036, .016), (-.008, .044, .020), (.018, .038, .017), (.036, .033, .012)):
            paint_on(k, ring_(r, 16, x, z), "#8fb0c4", .0032 + r * .05)
        paint_on(k, [(-.044, .020), (.046, .020), (.046, .031), (-.044, .031)], "#8fb0c4")


@kind("garage_sign", 16, {"wall_door": 1, "driveway": 6}, "sign", mount=(1.45, 1.85), scale=(.95, 1.05), budget=3000, coarse=260)
def garage_sign(k):
    """a driveway is in use, day and night: tin, enamel, boards painted by hand, an old number plate"""
    n = k.n
    B, M, H, R, D, G, O = "BarlowCondensed-Bold", "BarlowCondensed-Medium", "GochiHand", "CaveatBrush", "DMSerifDisplay", "PermanentMarker", "Oswald"
    W, K, E = "#efece2", "#17181a", "#c42a1e"
    tin = lambda c, w=.6, d=.45: Mat("paint", c, .42, wear=w, dirt=d)  # noqa: E731
    if n == 0:
        plate(k, .30, .22, tin(W), [("NO", B, .044, E, .062, .3), ("PARKING", B, .044, E, .006, .86), ("driveway in use", M, .021, K, -.056, .8)], E, bend=.006)
    elif n == 1:
        plate(k, .34, .20, tin(E), [("DO NOT BLOCK", B, .036, W, .046, .86), ("DRIVEWAY", B, .044, W, -.012, .8), ("day or night", M, .020, W, -.064, .5)], W, bend=.005)
    elif n == 2:
        plate(k, .26, .26, tin("#e8b820"), [("KEEP", O, .050, K, .062, .66), ("CLEAR", O, .050, K, -.008, .76), ("24 HOURS", M, .026, K, -.076, .6)], K, bend=.004)
    elif n == 3:
        plate(k, .36, .27, Mat("wood", "#b08a5c", .8, wear=.3, dirt=.5), [("please don't", H, .033, "#23382f", .082, .8), ("park here", H, .040, "#23382f", .022, .76), ("our car is small", H, .021, "#8a2f22", -.040, .7), ("but it does move", H, .021, "#8a2f22", -.082, .72)], r=.004, t=.012, bend=.0008)
    elif n == 4:
        plate(k, .30, .13, ENAMEL("#22407c"), [("GARAGE IN USE", B, .038, "#f2efe6", 0, .84)], "#f2efe6", r=.016)
    elif n == 5:                                                                           # the round one with a bar across a car
        plate(k, .26, .30, tin(W), [("DRIVEWAY", B, .030, K, -.116, .8)], None)
        paint_on(k, ring_(.088, 34, 0, .040), E, .0030, holes=[ring_(.070, 30, 0, .040)])
        paint_on(k, [(-.050, .020), (-.050, .038), (-.034, .042), (-.022, .062), (.020, .062), (.034, .042), (.050, .038), (.050, .020)], K, .0030)
        for x in (-.028, .028):
            paint_on(k, ring_(.0095, 12, x, .018), K, .0034)
        with k.at(0, 0, .040, ry=45):
            paint_on(k, [(-.076, -.0075), (.076, -.0075), (.076, .0075), (-.076, .0075)], E, .0040)
    elif n == 6:
        plate(k, .30, .20, Mat("rust", "#7a4a30", .85, .3, wear=.3, dirt=.6), [("NO", B, .050, "#d9cdb4", .042, .36), ("PARKING", B, .050, "#d9cdb4", -.036, .84)], r=.006, screws="#5a4636", bend=.009)
    elif n == 7:
        plate(k, .30, .26, tin(W), [("TOW AWAY", B, .044, E, -.028, .84), ("any time", M, .026, E, -.088, .5)], E)
        paint_on(k, [(-.075, .040), (-.075, .058), (-.045, .058), (-.045, .082), (-.022, .082), (-.010, .060), (.022, .060), (.066, .092), (.071, .085), (.036, .050), (.036, .040)], E)
        for x in (-.052, .012):
            paint_on(k, ring_(.0125, 14, x, .038), E, .0038)
    elif n == 8:
        plate(k, .28, .12, tin("#1f2123", .4), [("PRIVATE GARAGE", D, .028, "#d9c99a", 0, .84)], "#d9c99a", r=.004)
    elif n == 9:
        plate(k, .30, .22, Mat("wood_paint", "#e88aa0", .6, wear=.35, dirt=.45), [("ACTIVE", G, .038, "#26203a", .062, .7), ("DRIVEWAY", G, .038, "#26203a", .006, .84), ("yes, even right now", H, .020, "#26203a", -.060, .8)], r=.004, t=.010, bend=.0008)
    elif n == 10:
        plate(k, .28, .28, tin("#e8e4d6", .8, .6), [("NO PARKING", B, .035, "#1f3a78", .080, .86), ("not even", R, .036, E, .020, .7), ("for a", R, .030, E, -.030, .4), ("minute", R, .036, E, -.080, .66)], "#1f3a78", bend=.007)
    elif n == 11:
        plate(k, .34, .15, tin("#e8b820"), [("CAUTION", B, .040, K, .026, .6), ("cars backing out", M, .024, K, -.036, .8)], K, bend=.003)
    elif n == 12:
        plate(k, .30, .20, tin("#2a5a44"), [("BIKES & KIDS", B, .032, "#f0ead6", .044, .84), ("COMING OUT", B, .032, "#f0ead6", -.002, .84), ("slowly, but still", H, .020, "#e8c84a", -.056, .76)], "#f0ead6", bend=.003)
    elif n == 13:                                                                          # an old number plate, pressed
        plate(k, .305, .152, tin("#24407a", .8, .6), [], None, r=.010, screws="#7a5a44")
        with k.at(0, -.0045, .000, rx=90):
            k.letters("DNT BLOK", "ShareTechMono", .062, .0045, tin("#e8b83a", .7), width=.262)
        words = [("GARAGE", B, .016, "#e8b83a", .058, .4), ("DAY AND NIGHT", M, .012, "#e8b83a", -.060, .5)]
        for a, f, s, c, z, q in words:
            with k.at(0, -.0052, z, rx=90):
                k.letters(a, f, s, .0004, tin(c, .5), width=.305 * q)
    elif n == 14:
        plate(k, .22, .30, tin(W), [("P", B, .110, "#c9c5ba", .052, .5), ("NOT HERE", B, .032, E, -.060, .84), ("the one next door", M, .015, K, -.100, .7), ("isn't one either", M, .015, K, -.122, .66)], K, bend=.004)
    else:
        plate(k, .40, .10, Mat("wood_grey", "#8f7f69", .9, wear=.4, dirt=.5), [("no parking please", R, .034, "#e8e2d0", .002, .86)], r=.004, t=.014, bend=.0008)
