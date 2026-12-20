"""What grows on San Francisco's untended hills: coyote brush, toyon, coffeeberry, French broom, silver lupine, poison oak, blackberry, sagebrush and dead brush, each as large as it is in life
(placed at .8 to 1.25 of that). A bush is a heap of round lobes: inside, a solid body with the picture of twig over twig (scrub_mass_*), and on it hundreds of modelled twigs (twigs.py) that grow
up and out. Far away the bodies are the bush and a few large twigs fray their outline. pipeline/items_wild.py says what grows where."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, kind, lin, spline, vnoise

MASS = {"coyote": 0, "toyon": 1, "sage": 2, "blackberry": 3}
BARK = Mat("wood_grey", "#7d7062", .95, wear=0, dirt=.3, var=.1)
HILL = {}                                       # only items_wild.py knows where they stand


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def ball(n, low, g):
    i = np.arange(n) + .5
    z = 1 - (1 - low) * i / n
    a = i * 2.39996 + g.uniform(-.5, .5, n)
    q = np.sqrt(np.clip(1 - z * z, 0, 1))
    return np.column_stack([np.cos(a) * q, np.sin(a) * q, z])


def full(d):
    """a sphere's direction on a body with rounder shoulders than a sphere has"""
    return d * (np.abs(d) ** 2.6).sum(-1, keepdims=True) ** (-1 / 2.6)


def heap(k, W, D, H, n, top=.78, side=(.27, .38)):
    """lobes [centre, half axes]: a large one and n around it that reach the ground; as large as W, D, H together"""
    g = np.random.default_rng((k.seed, 71))
    L = [(np.array([g.normal(0, .07) * W, g.normal(0, .07) * D, H * .46]), np.array([W * .35, D * .35, H * .50]))]
    a0 = g.uniform(0, TAU)
    for i in range(n):
        a, s = a0 + (i + g.uniform(-.25, .25)) * TAU / n, g.uniform(*side)
        h = H * g.uniform(top - .26, top + .18)
        r = np.array([s * W, s * D, h * .56])
        L.append((np.array([math.cos(a) * (W / 2 - r[0]), math.sin(a) * (D / 2 - r[1]), h * .46]), r))
    return L


def cards(k, label, P, E, N, L, tint, nv=2, droop=.12):
    """twigs from P along E, L long, their face towards N; tint for each"""
    m = LABELS[label]["m"]
    E, n = unit(E), len(P)
    S = unit(np.cross(E, N) + 1e-6)
    N = np.cross(S, E)
    t, u = np.repeat(np.linspace(0, 1, nv + 1), 2), np.tile([-.5, .5], nv + 1)
    L = np.broadcast_to(L, n)
    V = P[:, None] + E[:, None] * (t[None] * L[:, None])[..., None] + S[:, None] * (u[None] * L[:, None] * m[0] / m[1])[..., None]
    V = V - np.array([0, 0, 1]) * (droop * L[:, None] * t[None] ** 2)[..., None]
    F = np.array([[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2] for i in range(nv)])
    uv = np.column_stack([u + .5, t])
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * len(t))[:, None, None]).reshape(-1, 4), Mat(label=label, rough=.75, wear=0, dirt=0, var=.0, dust=0, cut=True), np.tile(uv[F].reshape(-1, 2), (n, 1)), sharp=180, solid=False,
          tint=np.repeat(tint, len(t), 0))


def tri(x):
    return 1 - np.abs(1 - x % 2)


def lump(k, lobes, mass, share, tint):
    """far away all lobes are one body: how far the heap reaches in each direction from its middle"""
    C, R = np.array([c for c, _ in lobes]), np.array([r for _, r in lobes]) * share
    H = (C + R)[:, 2].max()
    o, t = np.array([*np.average(C[:, :2], 0, R[:, 0] * R[:, 1]), H * .42]), lin(tint) * (1.5 if mass in (0, 2) else 1.8)
    T = np.linspace(.05, 1.6, 60) * np.linalg.norm((np.abs(C - o) + R).max(0))

    def fn(u, v):
        up = np.maximum(0, 1 - v / .76) * math.pi / 2                                       # the last row stands on the ground
        d = np.column_stack([np.cos(u * TAU) * np.cos(up), np.sin(u * TAU) * np.cos(up), np.sin(up)])
        Q = o + d[:, None] * T[None, :, None]
        hit = (np.abs((Q[:, :, None] - C) / R) ** 2.6).sum(-1).min(-1) < 1
        P = o + d * np.where(hit.any(1), T[hit.shape[1] - 1 - hit[:, ::-1].argmax(1)], T[0])[:, None]
        P[:, 2] = np.where(v > .85, -.05, P[:, 2])
        P[:, :2] = np.where((v > .85)[:, None], o[:2] + (P[:, :2] - o[:2]) * .58, P[:, :2])
        return P
    with k.rounded(lambda V: unit((V - o) / [1, 1, H / 2]) + [0, 0, .25], .7):
        n = 7 if H < .62 else 8
        k.grid(fn, 2 * n, 8, Mat(label=f"scrub_mass_{mass}", rough=.9, wear=0, dirt=0, var=.06, dust=0), closed_u=True, solid=True, sharp=180, uvfn=lambda u, v: (tri(u * n), tri(v * 1.6)), tint=lambda u, v: t[None] * np.interp(v, [0, .5, .76, 1], [1.0, .86, .55, .3])[:, None])


def body(k, lobes, mass, share, tint, foot=-.05):
    """the solid inside; the picture lies on it mirrored, as large as it is"""
    if k.lod == 2:
        return lump(k, lobes, mass, share, tint)
    pic, sd = LABELS[f"scrub_mass_{mass}"]["m"][0], k.seed % 997
    m = Mat(label=f"scrub_mass_{mass}", rough=.9, wear=0, dirt=0, var=.08, dust=0)
    for j, (c, r) in enumerate(lobes):
        r = r * share
        su = max(2, 2 * round(TAU * max(r[0], r[1]) / pic / 2))
        sv = max(1, round(math.pi * r[2] / pic * .8))
        nu, nv = su * (3 if su < 6 else 2), 6 if max(r) < .7 else 8
        sv = min(sv, 2)

        def fn(u, v, c=c, r=r, j=j):
            z = np.cos(v * math.pi)
            q = np.sin(v * math.pi)
            d = np.column_stack([np.cos(u * TAU) * q, np.sin(u * TAU) * q, z])
            f = 1 + .34 * (vnoise(d + j * 3.1, .55, sd, 2) - .5)
            P = c + full(d) * r * f[:, None]
            if foot is not None:                                                            # below its middle it goes straight down into the ground
                low = np.clip(-d[:, 2], 0, 1)
                P[:, 2] = np.where(d[:, 2] < 0, c[2] + (foot - c[2]) * np.minimum(1, low * 1.35), P[:, 2])
                P[:, :2] = np.where((d[:, 2] < 0)[:, None], c[:2] + d[:, :2] / np.maximum(q, 1e-6)[:, None] * r[:2] * (f * np.where(low < .98, 1 - .5 * low, 0))[:, None], P[:, :2])
            return P
        lo, t = .5, lin(tint)
        k.grid(fn, nu, nv, m, closed_u=True, solid=True, sharp=85, uvfn=lambda u, v, su=su, sv=sv: (tri(u * su), tri(v * sv)), tint=lambda u, v: t[None] * (lo + (1 - lo) * (.5 + .5 * np.cos(v * math.pi)) - lo * .55 * np.clip(v * 2 - 1, 0, 1))[:, None])


def twigs(k, lobes, labels, n, size, up=.7, out=.55, tint="#ffffff", lift=.35, spread=.28, low=-.92, deep=.35, seed=5, hang=False, keep=(.34, .16), droop=.12, reach=.40, glow=.25):
    """n twigs over the lobes. size: their length as a factor on the picture's own; up, out: which way they grow; reach: how much of a twig stands out of the body"""
    g = np.random.default_rng((k.seed, seed))
    A = np.array([r[0] * r[1] + (r[0] + r[1]) * r[2] for _, r in lobes])
    P, D, W = [], [], []
    for (c, r), a in zip(lobes, A):
        d = ball(max(4, int(n * 1.5 * a / A.sum())), low, g)
        f = np.where(g.random(len(d)) < deep, g.uniform(.62, .84, len(d)), g.uniform(.86, 1.02, len(d)))
        q, e = c + full(d) * r * f[:, None], unit(d / r)
        if not hang:                                                                       # a skirt down to the ground
            u, s = d[:, 2] < 0, np.clip(-d[:, 2] / -low, 0, 1)
            h = unit(d * [1, 1, 0])
            q[u] = (c * [1, 1, 0] + h * r * (f * (1 - .28 * s))[:, None] + np.outer(c[2] * (1 - s ** .8) + .03, [0, 0, 1]))[u]
            e[u] = h[u]
        P.append(q), D.append(e), W.append(f)
    P, D, W = np.concatenate(P), np.concatenate(D), np.concatenate(W)
    inside = np.zeros(len(P), int)
    for c, r in lobes:
        inside += (((P - c) / r) ** 2).sum(1) < .62
    q = np.flatnonzero((P[:, 2] > .02) & (inside == 0) | (W < .84) & (inside < 2) & (P[:, 2] > .02))
    q = g.permutation(q)[:n]
    P, D, W = P[q], D[q], W[q]
    n, bends = len(P), (W > .85) & (D[:, 2] > .15) & (k.lod == 0)
    H = max(c[2] + r[2] for c, r in lobes)
    E = unit(D * out + [0, 0, up] + g.normal(0, spread, (n, 3)))
    E = unit(E + [0, 0, 1] * np.clip(1 - P[:, 2:] / .35, 0, 1) * (0 if hang else .45))                          # what starts near the ground grows up
    N = D + [0, 0, lift] + g.normal(0, .35, (n, 3))
    lab = g.integers(0, len(labels), n)
    L = size * g.uniform(.78, 1.18, n)
    T = lin(tint) * (g.uniform(.74, 1.18, n) * (.72 + .30 * np.clip(P[:, 2] / H, 0, 1)) * np.interp(W, [.62, .84, .9, 1], [.5, .72, .95, 1.0 + glow * .3]))[:, None] * g.uniform(.95, 1.05, (n, 3))
    if k.lod:
        s = keep[k.lod - 1]
        m = max(6, min(round(n * s), int(26 + 9 * A.sum()) if k.lod == 2 else 10 ** 6, 60 if k.lod == 2 else 10 ** 6))
        P, D, E, N, lab, L, T, bends = (a[:m] for a in (P, D, E, N, lab, L, T, bends))
        L = L * (1.45 if k.lod == 1 else 2.2)
    C, R = np.array([c for c, _ in lobes]), np.array([r for _, r in lobes])

    def around(V):                                                                         # light as on the lobe that is nearest
        q = (((V[:, None] - C) / R) ** 2).sum(2).argmin(1)
        return unit((V - C[q]) / R[q] ** 2 * R[q].mean(1)[:, None] ** 1) + [0, 0, .25]
    with k.rounded(around, .8):
        for i, l in enumerate(labels):
            w = lab == i
            h = LABELS[l]["m"][1]
            for nv in (2, 1) if k.lod == 0 else (1,):                                      # only the outer ones on top bend
                q = w & (bends if nv == 2 else ~bends)
                if q.any():
                    cards(k, l, P[q] - E[q] * (L[q] * h * (1 - reach))[:, None], E[q], N[q], L[q] * h, T[q], nv, droop)


def stems(k, lobes, r, n, m=BARK, spreadout=.35, ring=2.2):
    g = np.random.default_rng((k.seed, 9))
    if k.lod == 2:
        return
    for i in range(n if not k.lod else (n + 1) // 2):
        c, q = lobes[i % len(lobes)]
        a = g.uniform(0, TAU)
        b = np.array([math.cos(a), math.sin(a), 0]) * r * ring * g.uniform(.4, 1.2)
        t = c + g.normal(0, .25, 3) * q
        P = spline([b * 1.0 - [0, 0, .06], b + (t - b) * [spreadout, spreadout, .45] + g.normal(0, .03, 3), t], 5)
        k.tube(P, np.linspace(r, r * .45, len(P)), m, 7)


COYOTE, SAGE = [f"twig_coyote_{i}" for i in range(3)], ["twig_sage_0", "twig_sage_1"]


# ------------------------------------------------------------------ coyote brush in three ages
@kind("coyote_low", 5, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def coyote_low(k):
    """knee high, wide and dense: where the wind keeps it down"""
    W, D, H, n = k.each([(1.0, .9, .52, 3), (1.4, 1.1, .48, 5), (.8, .75, .60, 3), (1.7, 1.3, .55, 6), (1.2, 1.2, .42, 4)])
    L = heap(k, W, D, H, n, .75)
    body(k, L, 0, .72 if k.lod < 2 else .82, k.each(["#c4c4bc", "#bcc0b4", "#c8c4b8", "#b8bcb0", "#c0c0b8"]))
    twigs(k, L, COYOTE, int(270 + 200 * W * D), .62, up=.55, out=.7, tint=k.each(["#dedfd2", "#ced6c8", "#e6e0cc", "#ccd2c4", "#d6d8ca"]), reach=.45)


@kind("coyote_brush", 6, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def coyote_brush(k):
    """a man's hip to his chest, rounded and uneven; look 4 half dead inside, look 5 in white fluff"""
    W, D, H, n = k.each([(1.5, 1.3, 1.15, 4), (1.9, 1.6, 1.3, 6), (1.3, 1.3, 1.35, 3), (2.3, 1.7, 1.1, 6), (1.7, 1.5, 1.2, 5), (1.6, 1.6, 1.25, 5)])
    L = heap(k, W, D, H, n)
    body(k, L, 0, .74 if k.lod < 2 else .82, k.each(["#c4c4bc", "#bcc0b4", "#c8c4b8", "#b8bcb0", "#b4aa98", "#ccccc0"]))
    stems(k, L, .018, 6)
    twigs(k, L, COYOTE, int(480 + 215 * W * D), .82, tint=k.each(["#dcdccf", "#ccd4c6", "#e4decb", "#c6d0c0", "#dacfb4", "#eae8da"]))
    if k.n == 4:
        twigs(k, L, ["twig_deadtwig_0", "twig_deadtwig_1"], 60, .8, tint="#f0e8dc", seed=17, reach=.55)


@kind("coyote_tall", 5, HILL, "scrub", scale=(.8, 1.2), budget=8000, grown=True)
def coyote_tall(k):
    """old ones, higher than a man, with bare feet"""
    W, D, H, n = k.each([(2.5, 2.2, 2.2, 5), (3.0, 2.4, 2.05, 7), (2.1, 2.0, 2.5, 4), (3.3, 2.7, 2.3, 7), (2.6, 2.6, 1.9, 6)])
    L = heap(k, W, D, H, n)
    body(k, L, 0, .78 if k.lod < 2 else .82, k.each(["#bcbcb4", "#b4b8ac", "#c0bcb0", "#b0b4a8", "#b8b8b0"]))
    stems(k, L, .034, 9)
    twigs(k, L, COYOTE, min(1650, int(690 + 190 * W * D)), 1.08, tint=k.each(["#d4d6c8", "#c6d0c0", "#dcd6c2", "#c2ccbc", "#d0d0c2"]), deep=.28)


@kind("sagebrush", 4, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def sagebrush(k):
    """California sagebrush: feathers of grey"""
    W, D, H, n = k.each([(1.0, .9, .85, 3), (1.4, 1.2, 1.05, 5), (.8, .8, .65, 3), (1.6, 1.2, .9, 5)])
    L = heap(k, W, D, H, n, .7)
    body(k, L, 2, .60 if k.lod < 2 else .82, k.each(["#989a90", "#90968a", "#9c9a8c", "#929488"]))
    stems(k, L, .012, 6)
    twigs(k, L, SAGE, int(300 + 240 * W * D), .95, up=.8, out=.55, tint=k.each(["#c8cabe", "#bcc4b6", "#ceccbc", "#c2c6b6"]), reach=.55)


# ------------------------------------------------------------------ large leaves
@kind("toyon", 5, HILL, "scrub", scale=(.8, 1.2), budget=8000, grown=True)
def toyon(k):
    """Christmas berry: an evergreen with several stems, 2 to 3.5 m, in winter full of red bunches (looks 0, 2 and 4)"""
    W, D, H, n = k.each([(2.3, 2.1, 2.6, 4), (2.8, 2.4, 3.1, 5), (1.9, 1.8, 2.1, 4), (3.1, 2.8, 2.8, 6), (2.4, 2.4, 3.4, 5)])
    L = heap(k, W, D, H, n, .84)
    L = [(c + [0, 0, H * .06], r * [1, 1, .94]) for c, r in L]
    body(k, L, 1, .74 if k.lod < 2 else .82, k.each(["#c0c4b4", "#b8bcac", "#c4c4b4", "#b4baa8", "#bcc0b0"]), None)
    stems(k, L, .036, 9, BARK.but(tint=lin("#6e645a")), .55, 7)
    twigs(k, L, ["twig_toyon_0", "twig_toyon_1"] + (["twig_toyon_2"] if k.n % 2 == 0 else []), min(1500, int(420 + 150 * W * D)), 1.0, up=.5, out=.7, tint=k.each(["#fffff0", "#f0f4e4", "#fffcec", "#ecf0e0", "#f8f8e8"]), low=-.7, deep=.3, droop=.2, hang=True)


@kind("coffeeberry", 4, HILL, "scrub", scale=(.8, 1.2), budget=8000, grown=True)
def coffeeberry(k):
    """dull green on red twigs, 1.4 to 2.4 m, with dark berries on looks 1 and 3"""
    W, D, H, n = k.each([(1.7, 1.5, 1.6, 4), (2.2, 1.9, 2.0, 5), (1.5, 1.4, 1.3, 4), (2.5, 2.0, 2.3, 6)])
    L = heap(k, W, D, H, n)
    body(k, L, 1, .74 if k.lod < 2 else .82, k.each(["#d0d4bc", "#c8ccb4", "#d4d4bc", "#c4cab0"]))
    stems(k, L, .026, 7)
    twigs(k, L, ["twig_coffeeberry_0"] + (["twig_coffeeberry_1"] if k.n % 2 else []), min(1550, int(470 + 230 * W * D)), .95, up=.55, out=.7, tint=k.each(["#fffff2", "#f4f6e6", "#fffaea", "#eef2e0"]), droop=.18)


@kind("french_broom", 6, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def french_broom(k):
    """upright wands, a head high; looks 0, 2 and 4 in yellow flower"""
    W, D, H, n = k.each([(1.2, 1.1, 1.7, 4), (1.4, 1.2, 1.9, 5), (.9, .9, 1.35, 3), (1.7, 1.3, 1.6, 5), (1.3, 1.3, 2.1, 5), (.8, .8, 1.1, 3)])
    L = heap(k, W, D, H, n, .74, (.24, .32))
    body(k, L, 0, .58 if k.lod < 2 else .82, k.each(["#a4b48c", "#9cb088", "#acb890", "#98ac84", "#a4b48c", "#a0b088"]), -.05)
    stems(k, L, .010, 14, BARK.but(tint=lin("#5f6a40")), .5, 9)
    bloom = k.n % 2 == 0
    twigs(k, L, ["twig_broom_0", "twig_broom_1", "twig_broom_2"] if bloom else ["twig_broom_0"], int(330 + 230 * W * D), .92, up=1.1, out=.35, spread=.20, tint=k.each(["#eeead4", "#d8dcc0", "#f0e8cc", "#d2d6ba", "#eae6cc", "#dadcc0"]), reach=.6, lift=.0, droop=.06)


@kind("bush_lupine", 5, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def bush_lupine(k):
    """silver leaves in stars, knee to hip high; looks 0, 2 and 3 with violet candles"""
    W, D, H, n, c = k.each([(1.0, .9, .62, 4, 22), (1.3, 1.1, .75, 5, 0), (.8, .7, .5, 3, 13), (1.4, 1.3, .85, 6, 34), (.65, .65, .42, 3, 0)])
    L = heap(k, W, D, H, n, .78)
    body(k, L, 2, .64 if k.lod < 2 else .82, "#909a86")
    twigs(k, L, ["twig_lupine_0", "twig_lupine_1"], int(270 + 250 * W * D), .74, up=.6, out=.6, tint=k.each(["#ccccba", "#c2c6b2", "#d0ccba", "#bcc2ae", "#c6c8b4"]), reach=.5)
    if c:
        g = np.random.default_rng((k.seed, 31))
        d = ball(c, .25, g)
        P = np.concatenate([[q[0] * [1, 1, 1] + d[i] * q[1] * .96] for i, q in ((i, L[i % len(L)]) for i in range(c))])
        P = P[: c if k.lod == 0 else c * 2 // 3 if k.lod == 1 else c // 3]
        a, m = g.uniform(0, TAU, len(P)), len(P)
        for i, turn in enumerate((0, math.pi / 2) if k.lod == 0 else (0,)):
            cards(k, f"twig_lupine_spike_{i}", P - [0, 0, .03], np.column_stack([g.normal(0, .12, m), g.normal(0, .12, m), np.ones(m)]), np.column_stack([np.cos(a + turn), np.sin(a + turn), 0 * a]), LABELS["twig_lupine_spike_0"]["m"][1] * g.uniform(.8, 1.1, m) * (1 if k.lod < 2 else 1.5),
                  np.full((m, 3), .95), 1, 0)


@kind("poison_oak", 6, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def poison_oak(k):
    """leaves of three, green, copper or red, low and sprawling; look 4 climbs as high as a man"""
    W, D, H, n, red = k.each([(1.5, 1.2, .5, 5, 1), (1.1, 1.0, .42, 4, 0), (1.9, 1.3, .6, 6, 2), (1.2, 1.1, .75, 4, 1), (1.2, 1.0, 1.5, 4, 2), (2.2, 1.5, .5, 7, 0)])
    L = heap(k, W, D, H, n, .75)
    body(k, L, 3, .64 if k.lod < 2 else .82, k.each(["#c8b494", "#b4b88c", "#d49a78", "#c4b490", "#cc9c78", "#b8b88c"]))
    twigs(k, L, [["twig_poisonoak_0", "twig_poisonoak_0", "twig_poisonoak_1"], ["twig_poisonoak_0", "twig_poisonoak_1", "twig_poisonoak_2"], ["twig_poisonoak_1", "twig_poisonoak_2"]][red], int(240 + 150 * W * D), .82, up=.45, out=.65, lift=.8, tint="#c4c8b4", reach=.5, droop=.2)


@kind("blackberry", 5, HILL, "scrub", scale=(.8, 1.2), budget=8000, grown=True)
def blackberry(k):
    """a tangle one can't get through: waist high, wide, with canes that arch out of it"""
    W, D, H, n = k.each([(2.4, 1.9, 1.05, 6), (3.2, 2.2, 1.3, 8), (1.8, 1.6, .85, 5), (2.9, 2.6, 1.15, 8), (2.1, 1.5, 1.5, 5)])
    L = heap(k, W, D, H, n, .75)
    body(k, L, 3, .74 if k.lod < 2 else .82, k.each(["#c0c4b0", "#b4bca4", "#c4c4b0", "#b8c0a8", "#bcc0ac"]))
    lab = ["twig_blackberry_0", "twig_blackberry_1"]
    twigs(k, L, [lab[0], lab[0], lab[1]], min(1350, int(370 + 150 * W * D)), .82, up=.35, out=.7, lift=.7, tint=k.each(["#f4f6e8", "#e8eedc", "#faf6e6", "#ecf0de", "#f0f2e2"]), droop=.25)
    g = np.random.default_rng((k.seed, 41))
    for i in range((13, 7, 0)[k.lod]):
        c, r = L[i % len(L)]
        a = g.uniform(0, TAU)
        o, l = np.array([math.cos(a), math.sin(a), 0]), g.uniform(.55, 1.05)
        s = c + [0, 0, r[2] * .5]
        P = spline([s, s + o * l * .5 + [0, 0, r[2] * .5 + .22], s + o * l + [0, 0, r[2] * .5 + .12], s + o * l * 1.45 - [0, 0, .12]], 6)
        P[:, 2] = np.maximum(P[:, 2], .03)
        k.tube(P, np.linspace(.0065, .003, len(P)), Mat("straw", "#7a4a42", .7, wear=0), 5)
        t = np.arange(2, len(P) - 1, 2)
        with k.rounded(lambda V: np.column_stack([V[:, 0], V[:, 1], V[:, 2] + .6]), .8):
            q = np.array([lab[(i + j) % 2] for j in range(len(t))])
            for l_ in lab:
                w = t[q == l_]
                if len(w):
                    e = np.column_stack([g.normal(0, .6, len(w)), g.normal(0, .6, len(w)), g.uniform(-.2, .5, len(w))]) + o * .6
                    cards(k, l_, P[w], e, np.tile([0, 0, 1.0], (len(w), 1)) + g.normal(0, .3, (len(w), 3)), LABELS[l_]["m"][1] * g.uniform(.4, .6, len(w)), np.full((len(w), 3), .9), 1, .2)


@kind("dead_brush", 6, HILL, "scrub", scale=(.8, 1.25), budget=8000, grown=True)
def dead_brush(k):
    """a bush that has died: grey branches that fork, bare twigs"""
    W, H, n = k.each([(1.1, .8, 9), (1.6, 1.3, 13), (.8, .6, 8), (1.9, 1.7, 14), (1.4, .7, 12), (1.2, 1.5, 11)])
    g = np.random.default_rng((k.seed, 51))
    m, lab = BARK.but(tint=lin(k.each(["#6e665c", "#645d55", "#786f62", "#6a6259", "#736859", "#6e665c"]))), ["twig_deadtwig_0", "twig_deadtwig_1", "twig_deadtwig_2"]
    P, E = [], []

    def branch(b, t, r, depth):
        S = spline([b, b + (t - b) * [.4, .4, .55] + g.normal(0, .06, 3) * np.linalg.norm(t - b), t], 5)
        if k.lod < 2 or depth == 0:
            k.tube(S, np.linspace(r, r * .45, len(S)), m, (6, 4, 3)[k.lod] if depth == 0 else (5, 3, 3)[k.lod])
        for z in np.linspace(.35, 1, 6 if depth == 0 else 4):
            j = z * (len(S) - 1)
            q = S[int(j)] + (S[min(len(S) - 1, int(j) + 1)] - S[int(j)]) * (j % 1)
            P.append(q), E.append(unit(t - b) * .7 + g.normal(0, .45, 3) + [0, 0, .3])
            if depth == 0 and .4 < z < .95:
                branch(q, q + (unit(unit(t - b) + g.normal(0, .55, 3)) + [0, 0, .15]) * np.linalg.norm(t - b) * g.uniform(.3, .5), r * .55, 1)
    for i in range(n):
        a, q = i * 2.39996 + g.uniform(-.3, .3), math.sqrt((i + .6) / n)
        o = np.array([math.cos(a), math.sin(a), 0])
        branch(o * .05 * g.uniform(.5, 1.6) - [0, 0, .05], o * q * W * .36 + [0, 0, H * g.uniform(.5, .8) * (1.1 - .45 * q)], .0085 * (1 + .4 * H) * g.uniform(.7, 1.2), 0)
    P, E = np.array(P), np.array(E)
    o = g.permutation(len(P))[: (len(P) * 4 // 5, len(P) * 40 // 100, 44)[k.lod]]
    P, E = P[o], E[o]
    q, u = g.integers(0, 3, len(P)), g.uniform(.5, .85, len(P)) * (1, 1.25, 1.7)[k.lod] * min(1.0, .5 + .35 * H)
    with k.rounded(lambda V: V + [0, 0, .3], .5):
        for i, l in enumerate(lab):
            w = q == i
            if w.any():
                cards(k, l, P[w], E[w], g.normal(0, 1, (w.sum(), 3)), LABELS[l]["m"][1] * u[w], np.full((w.sum(), 3), .62) * g.uniform(.7, 1.15, (w.sum(), 1)), 2 if k.lod == 0 else 1, .05)
