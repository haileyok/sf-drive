"""What people make of the strip of pavement before their own house: borders round the street trees and what they sow in them, long beds beside the kerb, benches with a box of plants at each end, and very small
scenes for whoever looks down: a fairy's door, dinosaurs, a road for toy cars. Where they stand: pipeline/items_stories.py."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise, vnoise3
from itemparts import lump
from recipes_flora import BLADE, GLOSS, LEAF, ball, blooms, fol, unit
from recipes_litter import LANCE, OVAL, SPOON

BAR = lambda t: 1 + 0 * t  # noqa: E731  a stalk; and a leaf of one piece, broad at its foot
DROP = lambda t: .95 - .80 * t  # noqa: E731

CEDAR, OLD = Mat("wood", "#a5734a", .85, wear=.25, dirt=.6, var=.1), Mat("wood_grey", "#8d7d68", .92, wear=.3, dirt=.7, var=.1)
CORTEN = Mat("rust", "#8a4a2a", .85, .25, wear=.2, dirt=.4)
IRON = Mat("paint", "#1e2422", .45, .3, wear=.5, dirt=.45)
STONES = "#8f8d86 #7a7872 #a39d90 #6f706e #b1a996 #857a6c".split()
SOIL = Mat("soil", "#3a2c1f", .97, wear=0, dirt=0, cut=False)


# ------------------------------------------------------------------ what grows
def spots(k, W, D, step, seed=1, hole=0.0, edge=.05):
    """places for plants on W x D, `step` apart, none nearer than `hole` to the middle, where a trunk may stand"""
    g = np.random.default_rng((k.seed, seed))
    a = [(x + (.5 * step if j % 2 else 0), y) for j, y in enumerate(np.arange(-D / 2 + step * .4, D / 2, step * .87)) for x in np.arange(-W / 2 + step * .3, W / 2, step)]
    P = np.array(a) + g.uniform(-.22, .22, (len(a), 2)) * step
    P = P[(np.abs(P[:, 0]) < W / 2 - edge) & (np.abs(P[:, 1]) < D / 2 - edge) & (np.hypot(*P.T) > hole)]
    return P[g.permutation(len(P))]


def rosettes(k, C, R, tints, n=17, w=.34, seed=11, tip=None):
    """fat leaves in a spiral round each place: echeveria, aeonium, houseleek"""
    g = np.random.default_rng((k.seed, seed))
    i, m = np.arange(n), len(C)
    R = np.broadcast_to(R, m)
    a = (i * 2.39996)[None] + g.uniform(0, TAU, (m, 1))
    e = np.radians(np.interp(i / n, [0, .4, 1], [82, 52, 14]))[None] + g.normal(0, .06, (m, n))
    d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], -1)
    P = np.repeat(C[:, None], n, 1) + d * [.12, .12, .05] * R[:, None, None]
    c = np.repeat(g.integers(0, len(tints), m), n)
    for j, t in enumerate(tints):
        q = c == j
        if q.any():
            fol(k, P.reshape(-1, 3)[q], d.reshape(-1, 3)[q], (R[:, None] * (.62 + .42 * i / n)[None]).ravel()[q], w, (t,), curl=-.30, fold=.34, shape=SPOON, nt=2, share=.45, mat=GLOSS, seed=seed + j, tip=tip)


def mounds(k, C, R, H, tints, n=60, L=.045, w=.30, shape=DROP, seed=21, up=.35, nt=1, mat=LEAF, low=-.1, curl=.25, tip=None, share=.3):
    """round cushions of small leaves, R wide and H high"""
    g = np.random.default_rng((k.seed, seed))
    m = len(C)
    R, H = np.broadcast_to(R, m), np.broadcast_to(H, m)
    d = np.concatenate([ball(n, low, g) for _ in range(m)])
    s = np.column_stack([np.repeat(R, n), np.repeat(R, n), np.repeat(H, n)])
    f = g.uniform(.55, 1.0, (m * n, 1))
    fol(k, np.repeat(C, n, 0) + d * s * f, d + [0, 0, up] + g.normal(0, .25, (m * n, 3)), L, w, tints, curl=curl, shape=shape, nt=nt, share=share, mat=mat, seed=seed, light=(.45 + .55 * f[:, 0]) * (.7 + .3 * np.clip(d[:, 2] + .3, 0, 1)), tip=tip)


def tufts(k, C, L, tints, n=34, w=.018, spread=.55, curl=.55, seed=31, tip=None):
    """grass: blades from one place that bend outwards"""
    g = np.random.default_rng((k.seed, seed))
    m = len(C)
    a, s = g.uniform(0, TAU, m * n), spread * np.sqrt(g.uniform(.02, 1, m * n))
    d = np.column_stack([np.cos(a) * s, np.sin(a) * s, np.ones(m * n)])
    fol(k, np.repeat(C, n, 0) + d * [.03, .03, 0], d, np.repeat(np.broadcast_to(L, m), n) * g.uniform(.6, 1, m * n), w, tints, curl=curl, fold=.5, shape=LANCE, nt=2, share=.4, mat=BLADE, seed=seed, tip=tip)


def flowers(k, C, R, H, per, r, m, tints, eye=None, seed=41, cup=.25, stem="#6f8a48", lean=.5, wide=.6):
    """per flowers over each place, on stalks H high, R apart from the middle at most"""
    g = np.random.default_rng((k.seed, seed))
    n = len(C) * per
    a, s = g.uniform(0, TAU, n), np.sqrt(g.uniform(0, 1, n))
    B = np.repeat(C, per, 0)
    d = np.column_stack([np.cos(a) * s, np.sin(a) * s, 0 * a])
    T = B + d * R + [0, 0, 1] * (np.repeat(np.broadcast_to(H, len(C)), per) * g.uniform(.72, 1.08, n))[:, None]
    v = T - (B + d * R * .35)
    ln = np.linalg.norm(v, axis=1)
    fol(k, T - v, v, ln, .0019 / ln, (stem,), curl=.02, fold=0, shape=BAR, nt=1, share=.35, seed=seed + 1)
    blooms(k, T, d * lean + [0, 0, 1] + g.normal(0, .22, (n, 3)), r, m, tints, cup=cup, wide=wide, eye=eye, seed=seed, share=.6)


def on(P, z):
    return np.column_stack([P, np.full(len(P), z)])


def planting(k, W, D, z, what, hole=0.0):
    """a bed of W x D whose soil is at z; what: one of the gardens that one sees again and again"""
    g = np.random.default_rng((k.seed, 77))
    P = spots(k, W, D, .15, 2, hole)
    n = len(P)
    if what == "succulent":
        P = spots(k, W, D, .135, 2, hole)
        n = len(P)
        rosettes(k, on(P[:n * 3 // 4], z), g.uniform(.060, .115, n * 3 // 4), ("#a9c2b4", "#b7c99a", "#c9a6a6", "#8fa56a", "#93a9b8"), 15, tip="#c98a8a")
        mounds(k, on(P[n * 3 // 4:], z), .085, .055, ("#8fb04a", "#c9a23c", "#9a5a4a"), 60, .026, .42, seed=23)
        for p in P[:6]:
            stone(k, p[0] + .07, p[1] + .04, z, g.uniform(.018, .034), g)
    elif what == "daisies":
        mounds(k, on(P, z), .10, .11, ("#7fa04e", "#8fae5c", "#6f9244"), 44, .062, .17, DROP, 23, up=.8)
        flowers(k, on(P[:n * 2 // 3], z), .09, .27, 4, .026, 9, ("#f0a02a", "#f2c23a", "#e8742a", "#f4efe4"), "#6a4a1c")
        flowers(k, on(P[n * 2 // 3:], z), .09, .38, 4, .030, 8, ("#d8487a", "#f0e4ea", "#a8388a"), "#e0b030", seed=45)
    elif what == "fern":
        a = np.arange(9) * 2.39996
        q = np.linspace(0, 1, 6)
        for i, p in enumerate(spots(k, W, D, .27, 2, hole)):
            for j in range(8 if not k.lod else 5):
                L, e = g.uniform(.20, .32), a[j] + g.uniform(-.3, .3)
                o = np.array([math.cos(e), math.sin(e), 0])
                R = np.array([p[0], p[1], z]) + o * (L * .85 * q)[:, None] + [0, 0, 1] * (L * np.sin(q * 2.3) * .62)[:, None]
                s = np.linspace(.12, .98, 9 if not k.lod else 5)
                Q = np.column_stack([np.interp(s, q, R[:, c]) for c in range(3)])
                T = unit(np.gradient(Q, axis=0))
                S = unit(np.cross(T, (0, 0, 1)))
                for t in (-1, 1):
                    fol(k, Q, S * t + T * .45, L * .20 * np.sin(np.clip(s + .1, 0, 1) * math.pi) ** .6 + .006, .24, ("#7fa84a", "#6a963e"), curl=.2, shape=DROP, nt=1, share=1, seed=i * 20 + j * 2 + (t > 0))
        mounds(k, on(spots(k, W, D, .16, 5, hole), z), .085, .035, ("#5f8a44", "#76a050"), 40, .042, .45, seed=27)
        flowers(k, on(spots(k, W, D, .24, 6, hole), z), .08, .06, 5, .012, 5, ("#6a4aa8", "#8a6ac8", "#efe9f4"), "#e8c23a", seed=47)
    elif what == "grasses":
        P = spots(k, W, D, .20, 2, hole)
        n = len(P)
        tufts(k, on(P[:n // 2], z), .24, ("#9fb6b4", "#8aa6a8", "#b4c4ba"), 46, .010, .75, .45)
        tufts(k, on(P[n // 2:], z), .40, ("#a9a45c", "#8f9a4c", "#c2ae6e"), 38, .009, .50, .70, 35, "#d9c78c")
        flowers(k, on(P[::2], z), .13, .25, 4, .030, 4, ("#f0901c", "#f2a62e"), None, seed=43, cup=.75, wide=1.0)
    elif what == "nasturtium":
        m = int(560 * W * D)
        q = g.uniform(-.5, .5, (m, 2)) * [W * 1.08, D * 1.08]
        q = q[np.hypot(*q.T) > hole * .7]
        h = g.uniform(.05, .20, len(q)) * (1 - .55 * (2 * np.abs(q) / [W * 1.08, D * 1.08]).max(1) ** 4)
        N = np.column_stack([g.normal(0, .35, len(q)), g.normal(0, .35, len(q)), np.ones(len(q))])
        blooms(k, np.column_stack([q, z + h]), N, .036, 7, ("#8fb45a", "#7da34a", "#9cc066"), cup=-.10, wide=1.05, eye=None, seed=3, share=.45, fine=False)
        fol(k, np.column_stack([q, z + 0 * h]), np.column_stack([0 * h, 0 * h, h]) + .001, h, .012, ("#a9b86a",), curl=0, shape=BAR, nt=1, share=.2, seed=4)
        f = q[::9]
        blooms(k, np.column_stack([f, z + h[::9] + .035]), N[::9] + [0, -.4, 0], .026, 5, ("#f07a1c", "#e8481c", "#f2b02a"), cup=.55, wide=.95, eye="#8a2a10", seed=5, share=.7)
    elif what == "strawberry":
        P = spots(k, W, D, .17, 2, hole)
        n = len(P)
        a = g.uniform(0, TAU, n * 7)
        B = np.repeat(on(P, z), 7, 0) + np.column_stack([np.cos(a) * .065, np.sin(a) * .065, g.uniform(.05, .11, n * 7)]) * g.uniform(.5, 1.2, (n * 7, 1))
        for j in range(3):                                                                # leaves of three; the same seed, so that the three stay together
            b = a + (j - 1) * 1.25
            fol(k, B, np.column_stack([np.cos(b), np.sin(b), 0 * b + .15]), .055, .40, ("#6f9a44", "#82ad52"), curl=.25, fold=.3, shape=OVAL, nt=2, share=.3, seed=51)
        flowers(k, on(P, z), .08, .09, 3, .013, 5, ("#f4f2ea",), "#e8c84a", seed=53)
        for p in P[: n * 2 // 3]:
            for i in range(2 if not k.lod else 1):
                e = g.uniform(0, TAU)
                k.lathe([(0, .026), (.008, .020), (.012, .008), (.010, 0), (0, -.003)], Mat("ceramic", str(g.choice(["#c4201c", "#d23a20", "#e8d8b0"])), .3, wear=0, dirt=0, dust=0), 7, least=5, c=(p[0] + .09 * math.cos(e), p[1] + .09 * math.sin(e), z + .004), detail=True)
    elif what == "lavender":
        P = spots(k, W, D, .25, 2, hole)
        mounds(k, on(P, z), .11, .15, ("#a9b79a", "#93a586", "#b9c3a8"), 66, .075, .085, DROP, 24, up=1.0, low=.0)
        m = len(P) * 17
        a, s = g.uniform(0, TAU, m), np.sqrt(g.uniform(0, 1, m))
        d = np.column_stack([np.cos(a) * s * .5, np.sin(a) * s * .5, np.ones(m)])
        B, L = np.repeat(on(P, z + .10), 17, 0) + d * [.10, .10, 0], g.uniform(.18, .27, m)
        fol(k, B, d, L, .006, ("#9aa87e",), curl=.03, shape=BAR, nt=1, share=.4, seed=61)
        E = B + unit(d) * L[:, None]
        for j in range(2):                                                                # the ears
            fol(k, E - unit(d) * .012, d + g.normal(0, .08, (m, 3)), .062, .13, ("#8a74c4", "#7560b4", "#a08ad2"), curl=0, fold=.8, shape=OVAL, nt=2, share=.6, seed=62 + j)
        mounds(k, on(spots(k, W, D, .15, 7, hole), z), .095, .030, ("#93a880", "#a9b895"), 46, .024, .40, seed=29)
    elif what == "kitchen":
        m = max(3, round(W / .24))
        for i, x in enumerate((np.arange(m) + .5) / m * (W - .12) - W / 2 + .06):
            for j, y in enumerate((-D * .23, D * .23)):
                if math.hypot(x, y) < hole:
                    continue
                t = (i + j * 2) % 4
                C = np.array([[x + g.uniform(-.02, .02), y + g.uniform(-.02, .02), z]])
                if t == 3:                                                                # onions, chives
                    tufts(k, C, .27, ("#7fa060", "#6c9152"), 24, .013, .30, .25, 70 + i * 2 + j)
                else:
                    rosettes(k, C + [0, 0, .01], .15 if t else .13, (["#a9c866", "#4f6f5c", "#8a4a52"][t],), 26, .42 if t != 1 else .30, 70 + i * 2 + j)
        mounds(k, on(spots(k, W, D, .30, 8, hole), z), .05, .02, ("#8fae5c",), 18, .03, .4, seed=30)
    elif what == "wild":
        tufts(k, on(P[: n // 2], z), .23, ("#93a052", "#b0a866", "#7f9444"), 26, .013, .7, .7, 36, "#cdbb84")
        mounds(k, on(P[n // 2:], z), .10, .07, ("#7f9a4a", "#93ab5a"), 40, .066, .20, DROP, 25, up=.2)
        flowers(k, on(P[::2], z), .10, .19, 3, .024, 4, ("#f0901c", "#f2a62e"), None, seed=44, cup=.7, wide=1.0)
        flowers(k, on(P[1::3], z), .10, .15, 4, .009, 8, ("#efe9dc", "#e8c84a"), "#d8b030", seed=48)


def stone(k, x, y, z, s, g, tint=None):
    sd = int(g.integers(9999))
    with k.at(x, y, z + s * .30, rz=g.uniform(0, 180)), k.warp(lambda V: V + vnoise3(V, s * 1.1, sd, 1) * s * .35):
        t = np.linspace(-math.pi / 2, math.pi / 2, 7 if s > .04 else 5)
        k.lathe(np.column_stack([s * np.cos(t), s * .62 * np.sin(t)]), Mat("concrete", lin(tint or STONES[int(g.integers(len(STONES)))]) * g.uniform(.75, 1.15), .85, wear=.1, dirt=.4), 10 if s > .04 else 7, least=5, sy=g.uniform(.65, .9), sharp=100)


def earth(k, W, D, z, dome=.02, base=-.01):
    """soil from the ground up to z, a little higher in the middle"""
    def fn(u, v):
        rim = np.minimum(np.minimum(u, 1 - u) * W, np.minimum(v, 1 - v) * D) < 1e-6
        h = z + dome * (1 - (2 * u - 1) ** 4) * (1 - (2 * v - 1) ** 4) + .018 * (vnoise(np.column_stack([u * W, v * D, 0 * u]), .09, 3, 3) - .5)
        return np.column_stack([(u - .5) * W, (v - .5) * D, np.where(rim, base, h)])
    a = (.10, .28, 9)[k.lod]
    k.grid(fn, max((6, 4, 2)[k.lod], int(W / a)), max((5, 4, 2)[k.lod], int(D / a)), SOIL, uvfn=lambda u, v: (u * W, v * D))


def border(k, W, D, h, how):
    """an edge round W x D, outside measure, h high; -> the thickness it takes"""
    g = np.random.default_rng((k.seed, 9))
    sides = [((0, -D / 2), 0, W), ((0, D / 2), 180, W), ((-W / 2, 0), 270, D), ((W / 2, 0), 90, D)]       # each seen from outside with its front to -y
    if k.lod and how not in ("cedar", "old", "painted", "steel", "hoops"):                 # what is laid or driven in piece by piece: a few larger pieces without gaps, from far one a side
        w, t, m, e = {"brick": (.21, .10, Mat("terracotta", "#8a4833", .95, wear=.3, dirt=.7, var=.1, scale=.5), 1.0), "sett": (.21, .10, Mat("concrete", "#7c7c7a", .9, wear=.3, dirt=.5), .98), "block": (.40, .10, Mat("concrete", "#a9a59a", .95, wear=.3, dirt=.6), 1.0),
                      "stones": (.15, .13, Mat("concrete", "#a39d90", .85, wear=.1, dirt=.4), .85), "logs": (.17, .07, OLD, 1.05), "wattle": (9, .04, Mat("wood", "#7a5a3c", .9, wear=.1, dirt=.5), 1.05)}[how]
        for i, ((x, y), rz, L) in enumerate(sides):
            l = L if i < 2 else L - 2 * t
            n = max(1, round(l / w)) if k.lod == 1 else 1
            with k.at(x, y, 0, rz=rz):
                for q in range(n):
                    f, z = (g.uniform(.72, 1.22), g.uniform(.86, 1.12)) if n > 1 else (1, 1)
                    if how == "stones" and k.lod == 1:
                        with k.at((q + .5) * l / n - l / 2, t / 2, h * .1, rz=g.uniform(0, 60)):
                            k.lathe([(l / n * .60, -.02), (l / n * .52, h * .42 * z), (0, h * .62 * z)], m.but(tint=lin(STONES[int(g.integers(len(STONES)))]) * f), 6, least=6, sy=g.uniform(.7, .9), sharp=100)
                    else:
                        k.box(((q + .5) * l / n - l / 2, t / 2 + (g.uniform(-.008, .008) if n > 1 else 0), h * e * z / 2 - .01), (l / n - (.010 if n > 1 else 0), t, h * e * z + .02), m.but(tint=m.tint * f), 0, grain=2 if how == "logs" else 0)
                if how == "wattle" and k.lod == 1:
                    for a in (np.arange(6) / 5 - .5) * (L - .03):
                        k.box((a, .014, h * .56), (.018, .022, h * 1.16), OLD, 0, grain=2)
        return {"stones": .13, "logs": .07, "wattle": .03}.get(how, t)
    if how in ("cedar", "old", "painted"):
        t = .038
        base = CEDAR if how == "cedar" else OLD
        for i, ((x, y), rz, L) in enumerate(sides):
            with k.at(x, y, 0, rz=rz):
                l = L if i < 2 else L - 2 * t
                n = 2 if h > .2 else 1
                for j in range(n):
                    m = base.but(tint=base.tint * g.uniform(.8, 1.15)) if how != "painted" else Mat("wood_paint", ["#d8b23a", "#3f7f9a", "#c4553a", "#5a9466"][i], .6, wear=.5, dirt=.5)
                    k.box((0, t / 2, (j + .5) * h / n - .01), (l, t, h / n - .003), m, .004, (max(3, int(l / .25)) if not k.lod else 1, 1, 1), grain=0)
                if how == "painted" and not k.lod:                                          # dots, waves and suns by several hands
                    for q in range(int(l / .115)):
                        s = g.uniform(.020, .032)
                        with k.at(-l / 2 + .07 + q * .115, -.0008, h * .48, rx=90):
                            k.lathe([(0, .0008), (s, .0008), (s, 0)], Mat("paint", ["#f2ead8", "#e8d24a", "#e0702e", "#7ac0c8", "#e890a8"][int(g.integers(5))], .6, wear=.4, dirt=.3), 9 if q % 3 else 5, detail=True)
        if how != "painted" and not k.lod:
            for x in (-1, 1):
                for y in (-1, 1):
                    k.box((x * (W / 2 - t - .022), y * (D / 2 - t - .022), h * .55), (.044, .044, h * 1.1), OLD, .004, grain=2, detail=True)
        return t
    if how == "steel":
        for (x, y), rz, L in sides:
            with k.at(x, y, 0, rz=rz):
                k.box((0, .003, h / 2 - .01), (L, .005, h + .02), CORTEN, .001, (max(4, int(L / .15)) if not k.lod else 1, 1, 1))
        return .006
    if how in ("brick", "sett", "block"):
        w, t = {"brick": (.068, .10), "sett": (.105, .10), "block": (.395, .10)}[how]
        for i, ((x, y), rz, L) in enumerate(sides):
            l = L if i < 2 else L - 2 * t
            n = max(1, round(l / w))
            with k.at(x, y, 0, rz=rz):
                for q in range(n):
                    with k.at((q + .5) * l / n - l / 2, t / 2 + g.uniform(-.006, .006), 0, ry=(18 if how == "brick" else 0) + g.normal(0, 2.0), rz=g.normal(0, 2)):
                        if how == "brick":
                            k.box((0, 0, h * .45), (.056, t, h * 1.15), Mat("terracotta", lin("#8a4833") * g.uniform(.6, 1.25), .95, wear=.3, dirt=.7, var=.1, scale=.5), .004)
                        elif how == "sett":
                            with k.warp(lump(.006, .05, q + i * 40)):
                                k.box((0, 0, h * .45), (l / n - .008, t, h * 1.05), Mat("concrete", lin("#7c7c7a") * g.uniform(.75, 1.2), .9, wear=.3, dirt=.5), .010, (2, 2, 2))
                        else:
                            k.box((0, 0, h * .5), (l / n - .006, t, h), Mat("concrete", "#a9a59a", .95, wear=.3, dirt=.6), .006, (4, 1, 2))
        return t
    if how == "stones":
        for i, ((x, y), rz, L) in enumerate(sides):
            end = L / 2 - (.03 if i < 2 else .12)
            a = -end
            with k.at(x, y, 0, rz=rz):
                while a < end:
                    s = g.uniform(.055, .088)
                    stone(k, a + s, .075 + g.uniform(-.012, .012), -.004, s, g)
                    a += s * 1.8
        return .13
    if how == "logs":
        for i, ((x, y), rz, L) in enumerate(sides):
            end = L / 2 - (0 if i < 2 else .06)
            a = -end
            with k.at(x, y, 0, rz=rz):
                while a < end - .03:
                    r = min(g.uniform(.024, .036), (end - a) / 2)
                    with k.at(a + r, .036, -.01, rx=g.normal(0, 2), ry=g.normal(0, 2)):
                        k.lathe(fillet([(0, 0), (r, 0), (r, h * g.uniform(.85, 1.25)), (0, h * 1.05)], .004), OLD.but(tint=OLD.tint * g.uniform(.75, 1.2)), 9, least=5)
                    a += 2 * r
        return .07
    if how == "hoops":
        for (x, y), rz, L in sides:
            n = max(2, round(L / (.21, .21, .42)[k.lod]))
            with k.at(x, y, 0, rz=rz):
                for q in range(n):
                    c, r, e = (q + .5) * L / n - L / 2, L / n * .56, .008 * (q % 2)
                    k.tube([(c - r, e, -.02)] + [(c - r * math.cos(b), e, h * .62 + h * .42 * math.sin(b)) for b in np.linspace(0, math.pi, (9, 4, 3)[k.lod])] + [(c + r, e, -.02)], .0042 * (1, 1.3, 1.6)[k.lod], IRON, 6 if not k.lod else 3)
                k.tube([(-L / 2, .004, h * .34), (L / 2, .004, h * .34)], .0036, IRON, 5 if not k.lod else 3)
        return .02
    if how == "wattle":
        for i, ((x, y), rz, L) in enumerate(sides):
            n = max(3, round(L / .16))
            with k.at(x, y, 0, rz=rz):
                for a in (np.arange(n + 1) / n - .5) * (L - .02):
                    k.tube([(a, .012, -.01), (a + g.uniform(-.004, .004), .012, h * g.uniform(1.0, 1.35))], [.009, .007], OLD, 6)
                t = np.linspace(-L / 2, L / 2, n * 3 + 1)
                for j in range(int(h / .017)):
                    k.tube(np.column_stack([t, .012 + .013 * np.cos((t / (L / n) + .5 * n) * math.pi) * (1 if j % 2 else -1), .012 + j * .017 + .003 * np.sin(t * 9 + j)]), .0075 * g.uniform(.8, 1.1), Mat("wood", lin("#7a5a3c") * g.uniform(.7, 1.3), .9, wear=.1, dirt=.5), 4, simplify=False)
        return .03


BEDS = dict(scale=(.95, 1.05), budget=8600, coarse=1900, grown=True, own=1)          # own: nothing is left out of a border


@kind("tree_border", 10, {}, "beds", **BEDS)
def tree_border(k):
    """somebody looks after the foot of a street tree: a border and what they sowed in it; the trunk comes up through the middle"""
    W, D, h, how, what = k.each([(1.30, 1.10, .16, "cedar", "succulent"), (1.25, 1.10, .13, "brick", "daisies"), (1.35, 1.15, .10, "stones", "fern"), (1.20, 1.05, .20, "hoops", "grasses"), (1.25, 1.10, .17, "painted", "nasturtium"),
                                 (1.20, 1.05, .15, "logs", "strawberry"), (1.30, 1.10, .11, "sett", "lavender"), (1.40, 1.10, .15, "steel", "grasses"), (1.25, 1.05, .14, "old", "wild"), (1.30, 1.10, .15, "wattle", "daisies")])
    t = border(k, W, D, h, how)
    z = h * .62 if how not in ("hoops", "stones") else .055
    earth(k, W - 2 * t + .02, D - 2 * t + .02, z)
    planting(k, W - 2 * t, D - 2 * t, z, what, .27)
    if k.n in (5, 8):                                                                      # the name of a plant on a stick
        for x in (-W * .33, W * .30):
            k.box((x, -D / 2 + t + .06, z + .07), (.014, .004, .19), Mat("wood", "#d2bd92", .8, wear=.1), 0, detail=True)


@kind("kerb_garden", 9, {}, "beds", **BEDS)
def kerb_garden(k):
    """a strip of paving that has become a bed: two metres and more beside the kerb"""
    W, D, h, how, what = k.each([(2.40, .62, .14, "steel", "grasses"), (2.20, .60, .19, "cedar", "lavender"), (2.10, .66, .11, "stones", "succulent"), (2.30, .60, .13, "brick", "daisies"), (2.00, .62, .20, "block", "kitchen"),
                                 (2.20, .58, .16, "wattle", "fern"), (1.90, .60, .17, "old", "wild"), (2.30, .62, .11, "sett", "nasturtium"), (2.00, .58, .24, "cedar", "strawberry")])
    t = border(k, W, D, h, how)
    z = h * .66 if how != "stones" else .055
    earth(k, W - 2 * t + .02, D - 2 * t + .02, z)
    planting(k, W - 2 * t, D - 2 * t, z, what)


@kind("planter_bench", 5, {}, "beds", **BEDS)
def planter_bench(k):
    """neighbours have built a seat between two boxes of plants: larch, painted boards, concrete cubes, baskets of stone, old crates"""
    n = k.n
    g = np.random.default_rng((k.seed, 4))
    s, L, H = k.each([(.46, 1.25, .44), (.42, 1.10, .46), (.45, 1.40, .43), (.48, 1.20, .45), (.40, 1.00, .42)])
    what = k.each(["lavender", "daisies", "grasses", "succulent", "strawberry"])
    top = H + k.each([.10, .06, 0, .02, .08])
    wire = Mat("galv", "#8d9190", .45, wear=.2, dirt=.3)
    for q in (-1, 1):
        with k.at(q * (L / 2 + s / 2), 0, 0):
            if n in (0, 1, 4):
                m = (5 if n != 4 else 4) if k.lod < 2 else 1
                for i in range(m):
                    c = [CEDAR.but(tint=CEDAR.tint * g.uniform(.8, 1.15)), Mat("wood_paint", ["#3f6f7a", "#e3ddcc"][int(q > 0) ^ (i % 2)], .6, wear=.7, dirt=.5), None, None, OLD.but(tint=OLD.tint * g.uniform(.75, 1.2))][n]
                    for t, (x, y, rz) in enumerate(((0, -s / 2 + .011, 0), (0, s / 2 - .011, 0), (-s / 2 + .011, 0, 90), (s / 2 - .011, 0, 90))):
                        with k.at(x, y, .02 + (i + .5) * (top - .02) / m, rz=rz):
                            k.box((0, 0, 0), (s if t < 2 else s - .044, .022, (top - .02) / m - .006), c, .002, grain=0)
            elif n == 2:
                for x, y, a, b in ((0, -s / 2 + .025, s, .05), (0, s / 2 - .025, s, .05), (-s / 2 + .025, 0, .05, s - .1), (s / 2 - .025, 0, .05, s - .1)):
                    k.box((x, y, top / 2), (a, b, top), Mat("concrete", "#a6a39b", .85, wear=.25, dirt=.5), .006, (3, 1, 3))
            else:
                m = (78, 27, 12)[k.lod]
                k.box((0, 0, top / 2 - .02), (s - .17, s - .17, top - .05), Mat("concrete", "#55524c", .95, wear=0, dirt=.6), .02)
                for i in range(m):
                    a = i * 2.39996
                    f = max(abs(math.cos(a)), abs(math.sin(a)))
                    stone(k, math.cos(a) / f * (s / 2 - .045), math.sin(a) / f * (s / 2 - .045), .02 + i / m * (top - .06), (.052, .072, .10)[k.lod], g)
                for i in range((6, 4, 0)[k.lod]):
                    z, e = .01 + i * (top - .01) / (5 if not k.lod else 3), -s / 2 + i * s / (5 if not k.lod else 3)
                    k.tube([(-s / 2, -s / 2, z), (s / 2, -s / 2, z), (s / 2, s / 2, z), (-s / 2, s / 2, z)], .002 if not k.lod else .004, wire, 4 if not k.lod else 3, closed=True, detail=not k.lod)
                    k.tube([(e, -s / 2, 0), (e, -s / 2, top), (e, s / 2, top), (e, s / 2, 0)], .002 if not k.lod else .004, wire, 4 if not k.lod else 3, detail=not k.lod)
            earth(k, s - .05, s - .05, top - .05, .015, top - .12)
            seed, k.seed = k.seed, k.seed + (q > 0)
            planting(k, s - .03, s - .03, top - .05, what)
            k.seed = seed
    m, base = 3 if n != 4 else 2, CEDAR if n in (0, 2, 3) else OLD
    for i in range(m):                                                                     # the seat
        with k.warp(lambda V: V - [0, 0, 1] * (.004 * (1 - (V[:, 0] / L * 2) ** 2))[:, None]):
            k.box((0, (i - (m - 1) / 2) * (s - .06) / m, H - .02), (L - .004, (s - .06) / m - .010, .040), base.but(tint=base.tint * g.uniform(.85, 1.12)), .005, (6 if not k.lod else 2, 1, 1), grain=0)
    for x in (-L / 4, L / 4):
        k.box((x, 0, H - .062), (.05, s - .10, .044), OLD, .003, grain=1)
    k.touch((0, -.10, H), .45, .5)


# ------------------------------------------------------------------ for whoever looks down
def dino(k, x, y, s, rz, c, how):
    """a dinosaur of plastic, s long: how = neck, horn, plates, two legs"""
    m = Mat("plastic", c, .45, wear=.15, dirt=.35, dust=.1)
    P, r = {"neck": ([(-.52, 0, .16), (-.28, 0, .27), (0, 0, .34), (.18, 0, .36), (.32, 0, .52), (.42, 0, .70), (.50, 0, .72)], [.012, .055, .105, .095, .045, .034, .030]),
            "horn": ([(-.48, 0, .15), (-.25, 0, .27), (0, 0, .32), (.20, 0, .30), (.34, 0, .30), (.46, 0, .24)], [.012, .065, .125, .115, .085, .035]),
            "plate": ([(-.50, 0, .16), (-.25, 0, .29), (0, 0, .36), (.18, 0, .28), (.32, 0, .20), (.42, 0, .19)], [.012, .060, .115, .075, .036, .024]),
            "rex": ([(-.52, 0, .34), (-.28, 0, .38), (-.02, 0, .42), (.10, 0, .56), (.17, 0, .70), (.27, 0, .72), (.38, 0, .69)], [.012, .050, .100, .085, .065, .072, .040])}[how]
    e = 3 if not k.lod else 2
    with k.at(x, y, 0, rz=rz, s_=s):
        S = spline(P, e)
        k.tube(S, np.interp(np.linspace(0, 1, len(S)), np.linspace(0, 1, len(P)), r), m, 9, least=5, sharp=100)
        for a, w in ((-.14, .09), (.17, .085)) if how != "rex" else ((-.02, .085),):
            for t in (-1, 1):
                k.tube([(a, t * w, .26 if how != "rex" else .40), (a + .03 * t, t * w * 1.1, .13), (a, t * w * 1.05, 0)], [.050, .034, .032], m, 7, least=4, sharp=100)
                if how == "rex" and not k.lod:
                    k.tube([(.14, t * .05, .53), (.21, t * .06, .50)], [.018, .008], m, 5)
                    k.box((a + .04, t * w * 1.05, .012), (.12, .06, .024), m, .008)
        if k.lod:
            return
        if how == "plate":
            for i in range(6):
                q = -.32 + i * .10
                with k.at(q, (i % 2 - .5) * .03, .36 - abs(q + .02) * .30, rx=90):
                    k.prism([(-.045, 0), (.045, 0), (.02, .11), (-.02, .11)], -.006, .006, m.but(tint=lin(c) * .6), .0, detail=True)
        elif how == "horn":
            with k.at(.27, 0, .33, ry=65):
                k.lathe([(0, 0), (.10, .008), (.12, .02), (0, .03)], m.but(tint=lin(c) * .7), 12)
            for p, d in (((.38, .035, .36), (.10, .01, .07)), ((.38, -.035, .36), (.10, -.01, .07)), ((.47, 0, .27), (.03, 0, .05))):
                k.tube([p, np.array(p) + d], [.012, .002], Mat("plastic", "#e8e0c8", .4), 5, detail=True)


@kind("tiny_scene", 8, {}, "tiny", scale=(.95, 1.1), budget=5200, coarse=380, far=False)
def tiny_scene(k):
    """a fairy's door with a path, dinosaurs among stones, a road for toy cars, a village of blocks, shells from the beach, animals of clay, a race of walnut shells, a camp of small people"""
    n = k.n
    g = np.random.default_rng((k.seed, 8))
    if n == 0:
        c = Mat("wood_paint", "#a8322c", .55, wear=.4, dirt=.4)
        out = lambda w, h, r: [(-w, 0), (w, 0), (w, h)] + [(w * math.cos(a), h + r * math.sin(a)) for a in np.linspace(0, math.pi, 9)[1:-1]] + [(-w, h)]  # noqa: E731
        with k.at(0, .12, 0, rx=-7), k.at(rx=90):
            k.prism(out(.066, .118, .056), -.010, 0, Mat("wood", "#6a5038", .85, wear=.3, dirt=.5), .002)
            k.prism(out(.050, .115, .042), 0, .008, c, .002)
            for i in range(2):
                k.box((0, .04 + i * .065, .009), (.090, .010, .003), IRON, .001, detail=True)
            k.lathe([(0, .016), (.005, .014), (.005, .008)], Mat("steel", "#c9a24a", .3), 8, c=(.034, .066, 0), detail=True)
            with k.at(0, .125, .008):
                k.lathe([(0, .002), (.013, .002), (.013, 0)], Mat("ceramic", "#7ab0b8", .1), 10, detail=True)
        for i in range(11):
            stone(k, .020 * math.sin(i * 1.1), .08 - i * .032, 0, g.uniform(.010, .017), g, ["#d9d6cc", "#a9b8b0", "#c9c4b6"][i % 3])
        for x, h, r in ((-.12, .055, .028), (-.15, .035, .018), (.13, .045, .024)):
            k.lathe([(0, 0), (.007, 0), (.006, h), (0, h)], Mat("ceramic", "#efe9dc", .5), 7, c=(x, .06, 0)), k.lathe([(r, h - .004), (r * .8, h + r * .45), (0, h + r * .72)], Mat("ceramic", "#c4281e", .3, wear=0), 11, c=(x, .06, 0))
            for i in range(5 if not k.lod else 0):
                a = i * 1.26 + x * 9
                k.lathe([(0, .0015), (.003, 0)], Mat("ceramic", "#f2eee2", .4), 5, c=(x + r * .55 * math.cos(a), .06 + r * .55 * math.sin(a), h + r * .52), detail=True)
        k.tube([(.095, .03, 0), (.095, .03, .075), (.080, .02, .082)], .0025, IRON, 5), k.box((.080, .018, .066), (.016, .016, .024), Mat("plastic", "#f0c860", .3), .002)
        k.box((-.03, -.27, .008), (.09, .06, .016), Mat("wood", "#b08a58", .8), .001)
    elif n == 1:
        for x, y, s, rz, c, how in ((-.13, .05, .20, 20, "#4f8a4a", "neck"), (.10, .08, .17, 200, "#c4702c", "rex"), (.02, -.09, .15, -30, "#3f7f9a", "horn"), (.20, -.07, .14, 120, "#8a5a9a", "plate"), (-.22, -.10, .09, 70, "#c9b23a", "neck")):
            dino(k, x, y, s, rz, c, how)
        for i in range(12 if not k.lod else 5):
            a = i * TAU / 12
            stone(k, .33 * math.cos(a), .21 * math.sin(a), 0, g.uniform(.022, .042), g)
        a = np.arange(9) * .7
        fol(k, np.array([[-.02, .13, 0]] * 9), np.column_stack([np.cos(a), np.sin(a), 0 * a + 1.2]), .13, .12, ("#5f9a4a",), curl=.7, shape=LANCE, nt=3, share=.6)
    elif n == 2:
        for (x, y, w, d) in ((0, -.02, .74, .10), (.20, .12, .09, .20)):
            k.box((x, y, .001), (w, d, .004), Mat("rubber", "#3a3a3c", .9, wear=.1, dirt=.5), 0)
        for i in range(9):
            k.box((-.33 + i * .083, -.02, .0036), (.035, .006, .0012), Mat("paint", "#e8c23a", .6), 0, detail=True)
        for x, y, rz, c, l in ((-.22, -.045, 0, "#c4281e", .072), (-.07, .008, 180, "#2f6fb0", .068), (.20, .13, 90, "#e8b52a", .085), (.28, -.045, 0, "#e9e6de", .070)):
            with k.at(x, y, .004, rz=rz):
                k.box((0, 0, .015), (l, .030, .014), Mat("paint", c, .25, .2, wear=.35, dirt=.2), .004), k.box((-.004, 0, .027), (l * .52, .026, .013), Mat("ceramic", "#1c2226", .1), .004)
                for a in (-1, 1):
                    for b in (-1, 1):
                        with k.at(a * l * .30, b * .0145, .0075, rx=90):
                            k.lathe([(0, -.003), (.0075, -.003), (.0075, .003), (0, .003)], Mat("rubber", "#1a1a1a", .8), 9, least=5, detail=True)
        for x, z, w, h, c in ((-.15, .02, .03, .04, "#c4442e"), (-.02, .02, .03, .04, "#3f7f4a"), (-.085, .047, .17, .014, "#d8b23a")):      # a bridge of blocks
            k.box((x, .10, z), (w, .04, h), Mat("wood_paint", c, .5, wear=.4), .002)
        for x, y in ((-.36, .06), (.34, .06), (.12, -.12)):
            k.lathe([(.013, 0), (.013, .002), (.007, .003), (.002, .030), (0, .030)], Mat("plastic", "#e8641c", .5), 9, c=(x, y, 0), detail=True)
    elif n == 3:
        P = [(-.24, .06, .07, .085, "#c4553a", 10), (-.12, .10, .06, .12, "#e3d9b8", -5), (.02, .07, .08, .075, "#3f7f9a", 0), (.15, .10, .06, .10, "#d8b23a", 14), (.25, .03, .065, .07, "#6f9a5a", -20), (-.18, -.07, .055, .065, "#b78aa8", 30), (.09, -.06, .06, .08, "#d9d2c4", -14)]
        for x, y, w, h, c, rz in P:
            with k.at(x, y, 0, rz=rz):
                k.box((0, 0, h / 2), (w, w * .8, h), Mat("wood_paint", c, .55, wear=.45, dirt=.35), .002)
                with k.at(0, 0, h, rx=90):
                    k.prism([(-w * .60, 0), (w * .60, 0), (0, w * .52)], -w * .46, w * .46, Mat("wood_paint", ["#5a3a30", "#8a2f28", "#3a3c40"][int(g.integers(3))], .6, wear=.4), .001)
                k.box((0, -w * .4 - .001, h * .24), (w * .26, .002, h * .42), Mat("paint", "#4a2f22", .5), 0, detail=True)
                for e in (-1, 1):
                    k.box((e * w * .27, -w * .4 - .001, h * .68), (w * .2, .002, h * .2), Mat("paint", "#f0e2a8", .4), 0, detail=True)
        for i in range(13 if not k.lod else 0):
            k.box((-.30 + i * .05, -.15, .016), (.008, .004, .034), Mat("wood_paint", "#ece8dc", .6, wear=.4), .001, detail=True)
        k.box((0, -.15, .020), (.62, .003, .005), Mat("wood_paint", "#ece8dc", .6, wear=.4), 0, detail=True)
        for x, y in ((-.04, -.02), (.20, -.09), (-.29, -.03)):                              # trees of pine cones
            k.lathe([(.026, .006), (.030, .014), (.020, .028), (.022, .032), (.012, .048), (.013, .052), (0, .075)], Mat("wood", "#5f7a4a", .9), 9, c=(x, y, 0))
    elif n == 4:
        for i in range(26 if not k.lod else 10):
            a, r = i * .72, .05 + i * .0098
            x, y = r * math.cos(a), r * math.sin(a) * .8
            if i % 4 == 3:
                k.lathe([(0, .008), (.010, .006), (.011, 0)], Mat("ceramic", ["#8fc4b0", "#6fa8b8", "#b8d4a8"][i % 3], .5, wear=.2, dirt=.1), 7, c=(x, y, 0))
                continue
            s = g.uniform(.020, .034)
            with k.at(x, y, 0, rz=math.degrees(a) + 90):
                k.grid(lambda u, v, s=s: np.column_stack([s * v * np.sin((u - .5) * 2.5), -s * v * np.cos((u - .5) * 2.5) + s * .5, s * .42 * np.sin(np.clip(v, 0, 1) * 2.6) * (1 + .10 * np.cos(u * 50)) + .001]), 13 if not k.lod else 5, 4,
                       Mat("ceramic", ["#e9dfcc", "#d8b09a", "#c9bfae", "#e8cdb8"][i % 4], .5, wear=.1, dirt=.15), thick=.0015)
        S = spline([(-.36, -.12, .022), (-.12, -.20, .030), (.16, -.19, .024), (.34, -.10, .040)], 5)
        k.tube(S, np.interp(np.linspace(0, 1, len(S)), [0, .3, 1], [.010, .021, .007]), Mat("wood_grey", "#b0a494", .95, wear=.3, dirt=.2), 8)
    elif n == 5:
        cl = lambda c: Mat("ceramic", c, .35, wear=.1, dirt=.3, dust=.1)  # noqa: E731
        with k.at(-.20, 0, 0, rz=20):                                                      # a snail
            S = spline([(-.07, 0, .010), (0, 0, .014), (.06, 0, .016), (.075, 0, .045)], 4)
            k.tube(S, np.interp(np.linspace(0, 1, len(S)), [0, .3, .8, 1], [.004, .016, .015, .012]), cl("#c9a27a"), 8)
            t = np.linspace(0, 1, 34)
            k.tube(np.column_stack([-.005 + .038 * (1 - .9 * t) * np.cos(t * 15), .010 * t, .052 + .038 * (1 - .9 * t) * np.sin(t * 15)]), .017 * (1 - .6 * t), cl("#4f8a8f"), 8, simplify=False)
        with k.at(.02, .05, 0, rz=-30):                                                    # a hedgehog
            with k.warp(lump(.008, .02, 3)):
                k.lathe([(0, 0), (.045, .004), (.055, .030), (.035, .062), (0, .070)], cl("#7a5238"), 14, sy=.8)
            for d in ball(64, .05, g) if not k.lod else ():
                p = d * [.050, .042, .066]
                k.tube([p, p + d * .017], [.0045, .001], cl("#5a3a28"), 3, detail=True)
            k.tube([(.045, 0, .022), (.082, 0, .016)], [.022, .006], cl("#c9a27a"), 8)
        with k.at(.20, -.02, 0, rz=60):                                                    # a cat that has gone wrong
            k.lathe([(0, 0), (.032, 0), (.036, .02), (.022, .065), (0, .070)], cl("#d8752c"), 12), k.lathe([(0, .060), (.022, .066), (.027, .084), (.018, .103), (0, .108)], cl("#d8752c"), 11)
            for e in (-1, 1):
                k.tube([(e * .014, 0, .100), (e * .020, 0, .123)], [.009, .001], cl("#d8752c"), 5)
                k.lathe([(0, .002), (.004, 0)], cl("#1a1a1a"), 6, c=(e * .009, -.0255, .085), detail=True)
            k.tube([(.02, .03, .012), (.06, .045, .02), (.07, .02, .05)], [.010, .008, .006], cl("#d8752c"), 7)
        with k.at(.08, -.13, 0, rz=-10):                                                   # a nest with three eggs
            for i in range(26 if not k.lod else 8):
                a, r = g.uniform(0, TAU), g.uniform(.030, .045)
                k.tube([(r * math.cos(a + q), r * math.sin(a + q), .006 + .022 * ((i * .37) % 1)) for q in (0, .7, 1.4)], .0022, Mat("straw", "#8a6a42", .9), 3, detail=i > 12)
            for i in range(3):
                k.lathe([(0, .012), (.010, .018), (.0125, .026), (.008, .036), (0, .040)], cl("#a9cdd0"), 9, c=(.012 * math.cos(i * 2.1), .012 * math.sin(i * 2.1), 0))
    elif n == 6:
        for i in range(7):                                                                 # walnut shells with sails, in a tray of water
            with k.at(-.19 + (i % 4) * .115 + (i // 4) * .05, .05 - (i // 4) * .11, .024, rz=g.uniform(-40, 40)):
                k.lathe([(0, -.012), (.012, -.009), (.018, 0), (.016, 0), (.010, -.007), (0, -.009)], Mat("wood", "#a87a48", .8, wear=.1), 10, sy=.75)
                k.tube([(0, 0, -.006), (0, 0, .045)], .0012, Mat("wood", "#d8bd8a", .8), 4)
                k.grid(lambda u, v: np.column_stack([.002 + .024 * u * (1 - v), .008 * np.sin(u * 3) * (1 - v), .008 + .034 * v]), 3, 3, Mat("paper", ["#e9e4d4", "#c4553a", "#e8c24a", "#5a90a8"][i % 4], .8), thick=.0006)
        W, D, tray = .60, .34, Mat("plastic", "#3f7f9a", .5, wear=.3, dirt=.4)
        for x, y, a, b in ((0, -D / 2, W + .012, .012), (0, D / 2, W + .012, .012), (-W / 2, 0, .012, D), (W / 2, 0, .012, D)):
            k.box((x, y, .020), (a, b, .040), tray, .004)
        k.box((0, 0, .008), (W, D, .010), tray, 0), k.box((0, 0, .0185), (W - .01, D - .01, .001), Mat("ceramic", "#4f6a72", .03, wear=0, dirt=0), 0)
    else:
        with k.at(-.06, .05, 0, rz=15):                                                    # a tent of a handkerchief, a fire of twigs, four people of pegs
            m = Mat("canvas", "#c9744a", .9, wear=.1, dirt=.2)
            for e in (-1, 1):
                k.grid(lambda u, v, e=e: np.column_stack([e * .080 * (1 - v), (u - .5) * .17, .095 * v - .010 * np.sin(v * math.pi)]), 5, 5, m, thick=.0012)
                k.tube([(-.004 * e, e * .090, .100), (.0, e * .088, 0)], .0028, Mat("wood", "#8a6a48", .9), 5)
        for i in range(6):
            a = i * TAU / 6
            k.tube([(.18 + .035 * math.cos(a), -.06 + .035 * math.sin(a), .003), (.18, -.06, .034)], .0035, Mat("wood", "#6a4a34", .9), 5)
            stone(k, .18 + .055 * math.cos(a + .5), -.06 + .055 * math.sin(a + .5), 0, .013, g)
        for x, y, c in ((.09, -.10, "#c4281e"), (.26, -.12, "#2f6fb0"), (.27, .01, "#e8b52a"), (.14, .03, "#4f8a4a")):
            k.lathe([(0, 0), (.009, 0), (.010, .022), (.007, .034), (0, .035)], Mat("wood_paint", c, .5, wear=.3), 9, c=(x, y, 0)), k.lathe([(0, .033), (.007, .035), (.0095, .043), (.007, .051), (0, .053)], Mat("wood", "#e0bd92", .6), 9, c=(x, y, 0))
        for i in range(10 if not k.lod else 4):
            stone(k, -.24 + i * .05, -.17 + .02 * math.sin(i * 2), 0, g.uniform(.012, .022), g)
