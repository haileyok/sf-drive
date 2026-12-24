"""The seventh set, first part: what else grows between the ocean and the bay. Weeds of the vacant lots and the railway (fennel, mustard, wild radish), natives of the hills that gardens have
too, and what the nurseries here sell by the thousand: kangaroo paws, lomandra, red hot pokers, foxgloves, cosmos, cranesbill, mats of thyme between stones; two climbers.
Leaf by leaf as in recipes_flora.py; roots at z = 0, no pots."""
import math

import numpy as np
from itemkit import TAU, Mat, kind, lin, spline, vnoise
from recipes_flora import BLADE, GREEN, LEAF, PETAL, YARD, YARDS, along, ball, blooms, discs, double, few, fol, litter, mound, on, pics, unit
from recipes_front import WALLS, blob, climber, ragged
from recipes_litter import EGG, LANCE, OVAL, SPOON
from recipes_scrub import cards

STRAW = Mat("straw", "#b39a66", .85, wear=0, dirt=.1)
STEM = Mat("straw", "#7f9458", .75, wear=0, dirt=.05)


def ring(a, q=1.0, z=0.0):
    """points at the angles a, q from the middle"""
    a = np.asarray(a, float)
    return np.column_stack([np.cos(a) * q, np.sin(a) * q, 0 * a + z])


def fan(k, g, n, R, H, w, tints, spread=.5, curl=.45, seed=2, share=.35, light=None, tip=None):
    """a tuft of blades out of a foot of radius R: n of them, about H long, 2 w H wide, leaning out by `spread`"""
    a, q = g.uniform(0, TAU, n), np.sqrt(g.uniform(.02, 1, n))
    out = ring(a)
    fol(k, out * (R * q)[:, None], out * (q * spread)[:, None] + [0, 0, 1] + g.normal(0, .07, (n, 3)), H * g.uniform(.7, 1.12, n), w, tints, up=-out + [0, 0, .3], curl=curl, fold=.25, shape=lambda t: (1 - t ** 2.2) * .95 + .05, nt=4,
        share=share, mat=BLADE, seed=seed, light=(.55 + .5 * q) if light is None else light, tip=tip)


def stalk(k, P, r, m=STEM, n=5, **kw):
    P = spline(P, 4)
    k.tube(P, np.linspace(r, r * .45, len(P)), m, n if not k.lod else 3, **kw)
    return P


def pea(k, c, r, m, seg=7, rows=4):
    """a small ball"""
    a = np.linspace(-math.pi / 2, math.pi / 2, rows + 1)
    k.lathe([(r * math.cos(t) if 0 < i < rows else 0, r * math.sin(t)) for i, t in enumerate(a)], m, seg, c=tuple(c), sharp=180, least=4)


def underlay(k, z, edge, c, layer="coir", rows=(.35, .65, .88, 1.0), seg=16):
    """the dark inside of a low plant: a bumpy cushion, z(points) high, edge(angles) wide, so that one sees no ground between its leaves"""
    seg, rows = (seg, rows) if not k.lod else (10, (.6, 1.0))
    a = np.arange(seg) / seg * TAU
    V = np.concatenate([[[0, 0, 0.0]], *(ring(a, q * edge(a)) for q in rows)])
    V[:, 2] = np.where(np.arange(len(V)) >= len(V) - seg, -.004, z(V))
    F = [[0, 1 + i, 1 + (i + 1) % seg] for i in range(seg)]
    Q = [[1 + j * seg + i, 1 + (j + 1) * seg + i, 1 + (j + 1) * seg + (i + 1) % seg, 1 + j * seg + (i + 1) % seg] for j in range(len(rows) - 1) for i in range(seg)]
    k.add(V, np.array([f + [f[2]] for f in F] + Q), Mat(layer, c, .95, wear=0, dirt=0, cut=False), None, sharp=180, solid=False)


def cushion(k, z, edge, c, pic=0, tile=.19, n=8):
    """like underlay(), for mats of tiny leaves: it wears the picture of twig over twig, made small enough to be a mat; `c` is the colour that a leaf in the light has"""
    n = n if not k.lod else 4
    P, Q = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    X, Y = (P * np.sqrt(1 - Q ** 2 / 2)).ravel(), (Q * np.sqrt(1 - P ** 2 / 2)).ravel()      # a square net drawn onto a round piece, its lines stay lines
    a, q = np.arctan2(Y, X), np.hypot(X, Y)
    V = ring(a, q * edge(a))
    V[:, 2] = np.where(q > .999, -.004, z(V))
    i = np.arange(n * (n + 1)).reshape(n, n + 1)[:, :n].reshape(-1, 1)
    F = i + np.array([[0, 1, n + 2, n + 1]])
    fold = lambda t: 1 - np.abs(1 - t % 2)      # the picture and its mirror image in turn
    uv = np.column_stack([fold((P.ravel() + 1) * n / 4), fold((Q.ravel() + 1) * n / 4)])
    mean = np.array([(.106, .122, .052), (.072, .090, .036)][pic])
    with k.rounded(lambda V: V * [1, 1, 0] * .8 + [0, 0, .6], .5):
        k.add(V, F, Mat(label=f"scrub_mass_{pic}", rough=.9, wear=0, dirt=0, var=.08, dust=0, cut=True), uv=uv[F.reshape(-1)], sharp=180, solid=False, tint=np.tile(np.clip(lin(c) * .62 / mean, 0, 1)[None], (len(V), 1)))


def saucers(k, C, N, r, m, tints, cup=.3, wide=1.0, share=.5, seed=2, eye=None, eye_r=.22, dark=.8, notch=.0):
    """like blooms(), but with petals that are broad and round at their end, for flowers as large as a hand; notch: the end is drawn in a little"""
    if k.lod:
        return blooms(k, C, N, r, m, tints, cup, min(wide, 1.2), share, seed, eye, eye_r, dark)
    g = np.random.default_rng((k.seed, seed))
    C, N = np.asarray(C, float), unit(np.asarray(N, float))
    n = len(C)
    r = np.broadcast_to(np.asarray(r, float), n) * g.uniform(.85, 1.15, n)
    col = np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)] * g.uniform(.85, 1.15, (n, 1))
    e1 = unit(np.cross(N, g.normal(0, 1, (n, 3))))
    e2 = np.cross(N, e1)
    a = (np.arange(m) / m * TAU)[None] + g.uniform(0, TAU, (n, 1)) + g.normal(0, .06, (n, m))
    h = math.pi / m * wide * 1.18
    X = np.array([(0, .03), (-.62, .42), (-1, .78), (-.55, 1.0), (0, 1.0 - notch), (.55, 1.0), (1, .78), (.62, .42)])      # angle, distance
    t, s = a[..., None] + X[:, 0] * h, X[:, 1] * g.uniform(.93, 1.07, (n, m, 1))
    up = cup * s ** 1.4 * g.uniform(.75, 1.25, (n, m, 1)) + .05 * np.abs(X[:, 0]) * np.where(np.arange(m) % 2, 1, -1)[None, :, None]
    V = C[:, None, None] + (np.cos(t)[..., None] * e1[:, None, None] + np.sin(t)[..., None] * e2[:, None, None]) * (s * r[:, None, None])[..., None] + N[:, None, None] * (up * r[:, None, None])[..., None]
    T = col[:, None, None] * np.array([dark, dark * .5 + .5, 1.03, 1.08, 1.08, 1.08, 1.03, dark * .5 + .5])[None, None, :, None]
    uv = np.column_stack([.5 + .22 * X[:, 0], .24 + .5 * X[:, 1]])
    k.add(V.reshape(-1, 3), np.arange(n * m * 8).reshape(-1, 8), PETAL, np.tile(uv, (n * m, 1)), tint=np.broadcast_to(T, (n, m, 8, 3)).reshape(-1, 3), sharp=60)
    if eye:
        b = np.arange(6) / 6 * TAU
        W = C[:, None] + ((np.cos(b)[None, :, None] * e1[:, None] + np.sin(b)[None, :, None] * e2[:, None]) * eye_r + N[:, None] * (.06 + cup * .12)) * r[:, None, None]
        k.add(W.reshape(-1, 3), np.arange(n * 6).reshape(-1, 6), PETAL, np.tile(np.column_stack([.5 + .2 * np.cos(b), .5 + .2 * np.sin(b)]), (n, 1)), tint=np.tile(lin(eye), (n * 6, 1)), sharp=60)


# ------------------------------------------------------------------ weeds of the lots and the tracks
@kind("fennel", 5, {"alley": .4}, "wild", scale=(.8, 1.2), budget=7800, grown=True)
def fennel(k):
    """wild fennel, taller than a man, with plates of yellow on ribbed canes; look 2 young and all plumes, look 3 last year's, brown with seed, look 4 a bronze one"""
    n = k.n
    m, H, R = k.each([(9, 1.75, .42), (6, 1.35, .30), (9, .75, .30), (8, 1.65, .36), (7, 1.45, .32)])
    g = np.random.default_rng((k.seed, 1))
    tone = lin(k.each(["#f2f4dc", "#ecf0d4", "#f6f8e2", "#d8b47c", "#b08a78"]))
    s = {3: STRAW.but(tint=lin("#96784c")), 4: STEM.but(tint=lin("#7a5a50"))}.get(n, STEM.but(tint=lin("#86a06a")))
    P, E, L, C, U = [], [], [], [], []
    for i in range(m):
        a = i * 2.39996 + g.uniform(-.3, .3)
        o, h = ring([a])[0], H * g.uniform(.78, 1.1)
        S = stalk(k, [o * R * .12, o * R * .3 + [0, 0, h * .4], o * R * g.uniform(.5, 1.0) + [0, 0, h]], .0085 if n != 2 else .006, s, 6)
        c = {3: 7, 2: 15}.get(n, 13)
        t = np.linspace(.03, .80 if n != 2 else .98, c)
        b = np.arange(c) * 2.6 + a
        P.append(along(S, t)), E.append(ring(b) + [0, 0, .75 if n != 2 else 1.1]), L.append(g.uniform(.20, .34, c) * (1.25 - .55 * t))
        if n != 2:                                                                         # each branch ends in a plate of small plates
            for j in range(4 if n != 1 else 3):
                p = along(S, [1.0 if j == 0 else .60 + .11 * j])[0]
                e = p + ([0, 0, .03] if j == 0 else ring([a + j * 2.1])[0] * g.uniform(.10, .18) + [0, 0, g.uniform(.14, .24)])
                if j:
                    k.tube([p, (p + e) / 2 + ring([a + j * 2.1])[0] * .02, e], .0028, s, 4, detail=True)
                q = 15 if not k.lod else 6
                f = ring(np.arange(q) * 2.39996, np.sqrt((np.arange(q) + .5) / q) * g.uniform(.045, .070)) + [0, 0, .040]
                if not k.lod:
                    for v in f[::2]:
                        k.tube([e, e + v], .0007, s, 3, detail=True)
                C.append(e + f - [0, 0, 1] * (np.linalg.norm(f[:, :2], axis=1) ** 2 * 2.6)[:, None]), U.append(f * [4, 4, 12])
    P, E, L = np.concatenate(P), np.concatenate(E), np.concatenate(L)
    q = np.arange(len(P)) if not k.lod else np.arange(0, len(P), 2 if k.lod == 1 else 4)
    lab = q % 2
    for i in (0, 1):
        w = q[lab == i] if not k.lod else q[(q // 2) % 2 == i]
        if len(w):
            cards(k, f"twig_fennel_{i}", P[w], E[w], g.normal(0, .5, (len(w), 3)) + [0, 0, 1], L[w] * (1 if not k.lod else 1.35), tone * g.uniform(.7, 1.15, (len(w), 1)) * (.62 + .4 * P[w][:, 2:] / H), 2 if not k.lod else 1, .30)
    if C:
        C, U = np.concatenate(C), np.concatenate(U)
        col = {3: ("#8a6a3c", "#9a7a48", "#6f5430"), 4: ("#c8a83a", "#d8b84a")}.get(n, ("#d8c83a", "#e4d44a", "#c8b830"))
        blooms(k, C, U, .0155 if n != 3 else .011, 3 if n != 3 else 2, col, cup=.25, wide=1.2, seed=5, share=.5)


@kind("wild_radish", 6, {"alley": .4, "tree_bed": .5}, "wild", scale=(.8, 1.25), budget=6500, grown=True)
def wild_radish(k):
    """mustard and radish run wild: thin branches with crosses of four petals over rough leaves. Yellow, white and pink, violet, low yellow, gone to straw with pods, a large yellow one"""
    n = k.n
    m, H, R, c = k.each([(8, .95, .32, ("#f0d030", "#f4dc4a")), (9, .62, .38, ("#ece6ea", "#e0c8d8", "#d8b0cc")), (8, .70, .34, ("#b890c8", "#c8a4d4", "#dcc8e0")), (7, .38, .28, ("#f0d030", "#e8c428")), (8, .80, .32, ("#d8c04a",)), (12, 1.25, .42, ("#f0d030", "#f4dc4a"))])
    g = np.random.default_rng((k.seed, 1))
    a = np.arange(26) * 2.39996
    fol(k, ring(a, .02), ring(a) + [0, 0, 1] * g.uniform(.15, .9, (26, 1)), g.uniform(.11, .20, 26) * (1 if n != 3 else .8), .22, ("#6f8a4a", "#7f9656", "#5f7a42") if n != 4 else ("#a08a52", "#8a7a48"), curl=.55, fold=.3, shape=lambda t: OVAL(t ** 1.4) * (.72 + .28 * np.cos(t * 26)), nt=5, seed=2, share=.4)
    s = STEM if n != 4 else STRAW
    C, U, P, E = [], [], [], []
    for i in range(m):
        b = i * 2.39996
        o, h = ring([b])[0], H * g.uniform(.7, 1.1)
        S = stalk(k, [o * .02, o * R * .35 + [0, 0, h * .5], o * R * g.uniform(.5, 1.05) + [0, 0, h]], .0036, s, 5)
        for j in range(5):
            p = along(S, [.35 + .13 * j])[0]
            d = ring([b + j * 2.4])[0]
            e = p + d * g.uniform(.06, .15) + [0, 0, g.uniform(.08, .20) * (h / .8)]
            k.tube([p, (p + e) / 2 + d * .015, e], [.0018, .0014, .0009], s, 3 if k.lod else 4, detail=True)
            P.append(p), E.append(d + [0, 0, .5])
            for t in ((e,) if j < 4 else (e, S[-1])):
                q = g.integers(4, 7) if n != 4 else 2
                C.append(t + g.normal(0, .014, (q, 3)) + [0, 0, .006]), U.append(g.normal(0, .5, (q, 3)) + [0, 0, 1])
        if n in (4, 5) or i % 2 == 0:                                                      # pods along the stalk
            t = np.linspace(.4, .95, 12)
            fol(k, along(S, t), ring(np.arange(12) * 2.4) + [0, 0, 1.3], .040, .07, ("#b39a66", "#a08a58") if n == 4 else ("#7f9458", "#8fa066"), curl=-.05, shape=LANCE, nt=2, seed=30 + i, share=.4)
    fol(k, np.array(P), np.array(E), .055, .20, ("#7f9656", "#8fa264") if n != 4 else ("#a08a52",), curl=.4, nt=2, seed=3, share=.4)
    C, U = np.concatenate(C), np.concatenate(U)
    blooms(k, C, U, .0125 if n != 4 else .009, 4, c, cup=.12, wide=.92, seed=4, share=.45, eye=None)


@kind("naked_ladies", 5, {"park": .6, "front_yard": .5, "tree_bed": .4}, "flowers", scale=(.85, 1.2), budget=6500, grown=True)
def naked_ladies(k):
    """belladonna lilies: they flower in late summer without a single leaf, pink trumpets on bare purple stems; look 3 in spring, only leaves; look 4 a wide group"""
    n = k.n
    m, R = k.each([(6, .16), (10, .26), (4, .12), (0, .22), (15, .42)])
    g = np.random.default_rng((k.seed, 1))
    if n == 3:
        for i in range(6):
            o = ring([i * 2.39996], math.sqrt(i / 6) * R)[0]
            a = np.linspace(0, math.pi, 9)
            fol(k, np.tile(o, (18, 1)), np.concatenate([ring(a * .4 + i), -ring(a * .4 + i)]) * 1.0 + [0, 0, .8], .38, .042, ("#5f8a3e", "#6f9a4a", "#7fa656"), curl=.62, fold=.2, shape=lambda t: (1 - t ** 3) * .97 + .03, nt=5, seed=20 + i, share=.5, mat=BLADE)
        return
    old = ring(g.uniform(0, TAU, 30), 1)
    fol(k, old * R * g.uniform(.3, 1, (30, 1)) + [0, 0, .006], old + [0, 0, .08], .20, .045, ("#a8905a", "#b8a06a", "#8f7a4c"), curl=.1, shape=LANCE, nt=3, seed=2, share=.3, mat=BLADE)      # last spring's
    s = Mat("leaf", "#7a4a50", .5, wear=0, dirt=.05)
    P, N = [], []
    for i in range(m):
        a = i * 2.39996
        o = ring([a], math.sqrt((i + .4) / m) * R)[0]
        t = o * 1.15 + [g.normal(0, .02), g.normal(0, .02), g.uniform(.46, .66)]
        k.tube([o, (o + t) / 2, t], [.0085, .0075, .007], s, 7)
        q = int(g.integers(6, 10))
        b = np.arange(q) / q * TAU + g.uniform(0, 1)
        d = ring(b) + [0, 0, .42]
        for v in d:                                                                         # the tube of each flower
            k.tube([t, t + v * .030, t + v * .062 + [0, 0, .004]], [.0025, .0036, .0085], Mat("leaf", "#dca0b8", .6, wear=0, dirt=0), 5, detail=True)
        P.append(t + d * .060), N.append(d)
    P, N = np.concatenate(P), np.concatenate(N)
    blooms(k, P, N, .052, 6, ("#e890b4", "#f0a8c4", "#e07fa8", "#f4c0d4"), cup=.62, wide=.72, seed=4, share=.8, eye="#f0e4c0", eye_r=.16, dark=1.15)


# ------------------------------------------------------------------ natives
@kind("monkeyflower", 5, YARD | {"tree_bed": 1.5}, "flowers", scale=(.8, 1.25), budget=8000, grown=True)
def monkeyflower(k):
    """sticky monkeyflower: narrow glossy leaves and pairs of trumpets, apricot on the hills, in gardens red, yellow and white too"""
    r, h, n, c = k.each([(.36, .55, 46, ("#e8a24a", "#f0b464", "#e0943c")), (.50, .75, 66, ("#e8a24a", "#e89a40", "#f0b464")), (.32, .42, 40, ("#b83a24", "#c84a2c")), (.38, .5, 46, ("#f0c83a", "#f4d45a")), (.34, .46, 44, ("#f0e8d4", "#f4ecdc", "#f0d8b0"))])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "salvia", 0, "#c4d098", "#6c7a50", .62, 1.45, up=.85, out=.5, n=150)
    q = g.permutation(150)[:n]
    q = q[d[q][:, 2] > -.02]
    o = d[q] + g.normal(0, .5, (len(q), 3)) + [0, 0, .1]
    blooms(k, on(d, f, r, h, q, 1.03), o, .021, 5, c, cup=.18, wide=1.15, seed=5, share=.6, eye=k.each(["#d8782c", "#d8782c", "#7a1c14", "#d89a2c", "#e8b04a"]), eye_r=.26)


@kind("douglas_iris", 5, YARD | {"tree_bed": 3, "park": .6}, "flowers", scale=(.85, 1.2), budget=7000, grown=True)
def douglas_iris(k):
    """clumps of narrow swords with irises among them: lilac, dark violet, cream, wine and gold, and one without flowers"""
    n = k.n
    m, H, R, F = k.each([(110, .36, .20, 9), (150, .42, .28, 13), (100, .33, .18, 7), (120, .38, .22, 9), (140, .40, .26, 0)])
    g = np.random.default_rng((k.seed, 1))
    fan(k, g, m, R, H, .013, ("#5f8a42", "#6f9a4e", "#527a3a", "#83a45c"), .55, .42, 2, .4)
    c, th, ey = k.each([(("#8a7ac0", "#9a8acc"), "#a89ad4", "#e8c84a"), (("#4a3a98", "#5a48a8"), "#6a58b8", "#f0d050"), (("#ece4c0", "#f0e8cc"), "#f4eed8", "#d8a83a"), (("#7a3040", "#8a3a44"), "#c89a4a", "#e8c04a"), ((), "", "")]) if n < 4 else ((), "", "")
    for i in range(F):
        o = ring([i * 2.39996], math.sqrt((i + .3) / F) * R * .9)[0]
        t = o * 1.25 + [0, 0, H * g.uniform(.82, 1.12)]
        k.tube([o, (o + t) / 2, t], .0026, STEM, 4, detail=True)
        a = np.arange(3) / 3 * TAU + g.uniform(0, 2)
        fol(k, np.tile(t, (3, 1)), ring(a) + [0, 0, .42], .056, .30, c, curl=.75, fold=-.12, shape=SPOON, nt=4, mat=PETAL, seed=20 + i, share=1)
        fol(k, np.tile(t + [0, 0, .001], (3, 1)), ring(a) + [0, 0, .46], .022, .12, (ey,), curl=.5, shape=OVAL, nt=2, mat=PETAL, seed=50 + i, share=1)
        fol(k, np.tile(t, (3, 1)), ring(a + math.pi / 3) * .55 + [0, 0, 1], .047, .22, (th,), up=-ring(a + math.pi / 3), curl=-.30, fold=.25, shape=SPOON, nt=3, mat=PETAL, seed=80 + i, share=1)


@kind("matilija_poppy", 3, YARDS | {"park": .5}, "flowers", scale=(.85, 1.15), budget=8000, grown=True)
def matilija_poppy(k):
    """the fried egg flower: canes with grey lobed leaves, white crepe as wide as a hand and a ball of yolk"""
    m, H, R, F = k.each([(11, 1.55, .42, 13), (13, 1.8, .55, 17), (8, 1.25, .34, 8)])
    g = np.random.default_rng((k.seed, 1))
    C, N = [], []
    for i in range(m):
        a = i * 2.39996
        o, h = ring([a])[0], H * g.uniform(.75, 1.08)
        S = stalk(k, [o * R * .35, o * R * .55 + [0, 0, h * .5], o * R * g.uniform(.7, 1.1) + [0, 0, h]], .0062, STEM.but(tint=lin("#93a88c")), 5)
        c = 24 if m < 13 else 20
        t, b = np.linspace(.08, .97, c), np.arange(c) * 2.39996 + a
        for s in (-.55, 0, .55):                                                            # lobes of one leaf
            fol(k, along(S, t) + ring(b, .02), ring(b + s) + [0, 0, .35], (.105 if s == 0 else .078) * (1.15 - .45 * t), .17, ("#8fa88e", "#9fb59c", "#7f9a80"), curl=.4, fold=.2, shape=LANCE, nt=2, seed=20 + i, share=.3, light=.45 + .6 * t)
        if i < F:
            C.append(S[-1] + [0, 0, .02]), N.append(o * .5 + [g.normal(0, .3), g.normal(0, .3), .8])
        if m + i < F:
            p, e = along(S, [.82])[0], ring([a + 1.7])[0]
            k.tube([p, p + e * .08 + [0, 0, .12]], .003, STEM, 4, detail=True), C.append(p + e * .08 + [0, 0, .13]), N.append(e * .6 + [0, 0, .8])
    C, N = np.array(C), unit(np.array(N))
    for q, (r, cu) in enumerate(((.075, .20), (.068, .42))):
        saucers(k, C, N, r, 3, ("#f2f0ea", "#f6f4f0"), cup=cu, wide=1.1, seed=5 + q, share=1, dark=.9, notch=.12)
    for c, e in zip(C, N):
        pea(k, c + e * .016, .0165, Mat("fleece", "#e8b02c", .95, wear=0, dirt=0), 9, 6)


# ------------------------------------------------------------------ what every nursery here sells
@kind("kangaroo_paw", 6, YARD | {"tree_bed": 4, "restaurant": .6}, "flowers", scale=(.85, 1.2), budget=7800, grown=True)
def kangaroo_paw(k):
    """fans of swords and high over them stalks with woolly claws: yellow, orange, red, pink, green and red, a dwarf in gold"""
    n = k.n
    m, H, R, F, c = k.each([(95, .50, .16, 9, ("#d8b83a", "#e0c84a")), (110, .55, .18, 11, ("#e07a2c", "#e8923c")), (90, .46, .15, 8, ("#a82a24", "#b83a2c")), (80, .38, .14, 8, ("#d87a94", "#e094a8")), (105, .52, .17, 10, ("#7fa04a", "#93b05c")), (85, .28, .15, 10, ("#e0b83a", "#e8a83a"))])
    g = np.random.default_rng((k.seed, 1))
    fan(k, g, m, R, H, .014, ("#6f9448", "#7fa256", "#5f843e", "#93ae68"), .42, .25, 2, .4)
    s = Mat("fleece", ("#8f8a3c", "#94603a", "#7a2c26", "#9a6070", "#a83a2c", "#9c8a3c")[n], .9, wear=0, dirt=0)
    P, E = [], []
    for i in range(F):
        a = i * 2.39996
        o, h = ring([a])[0], H * g.uniform(1.75, 2.35)
        S = stalk(k, [o * R * .5, o * R * .9 + [0, 0, h * .55], o * R * g.uniform(1.0, 1.9) + [0, 0, h]], .0042, s, 5)
        for j in range(5):                                                                 # the stalk forks, on each end sits a paw
            p = along(S, [.76 + .058 * j])[0]
            d = unit(ring([a + (j % 2 * 2 - 1) * 1.2])[0] + [0, 0, .5])
            e = p + d * (.090 - .011 * j)
            k.tube([p, e], .0022, s, 4, detail=True)
            q = 7
            b = np.linspace(-1.0, 1.0, q)
            x = unit(np.cross(d, [0, 0, 1]))
            P.append(np.tile(e, (q, 1)) - d * .006), E.append(d * np.cos(b)[:, None] + x * np.sin(b)[:, None] + [0, 0, .35] + g.normal(0, .14, (q, 3)))
    P, E = np.concatenate(P), np.concatenate(E)
    fol(k, P, E, .046, .16, c, curl=-.25, fold=.5, shape=lambda t: .55 + .45 * np.sin(math.pi * np.clip(t, 0, 1) ** .5), nt=2, mat=PETAL, seed=5, share=.35, tip="#a8b85a" if n != 4 else "#c8d08a")


@kind("lomandra", 5, YARD | {"tree_bed": 6, "restaurant": .4}, "greens", scale=(.85, 1.2), budget=6500, grown=True)
def lomandra(k):
    """mat rush, the grass that the city plants when nothing else lives: bright fountains, a grey one, a tall one with old straw, a yellow-edged one, one that a dog has lain in"""
    n = k.n
    m, H, R, w, sp = k.each([(330, .52, .12, .0052, .62), (300, .46, .11, .0052, .72), (340, .72, .14, .0046, .5), (260, .42, .11, .0070, .6), (300, .50, .14, .0052, 1.3)])
    g = np.random.default_rng((k.seed, 1))
    c = k.each([("#6f9a3e", "#7fa84a", "#5f8a34", "#93b45c"), ("#8aa394", "#9ab0a0", "#7a9484"), ("#6f8f44", "#7f9a4e", "#a89a5c", "#b8a468"), ("#7f9f4a", "#a8b45c", "#c8c47c"), ("#6f9a3e", "#7f9f48", "#a89a5c")])
    fan(k, g, m, R, H, w, c, sp, .60, 2, .30)
    if n in (0, 2, 4):
        q = 9 if n != 2 else 15
        for i in range(q):                                                                 # spikes of straw-coloured flowers low among the blades
            o = ring([i * 2.39996])[0]
            t = o * R * 1.5 + [0, 0, H * g.uniform(.5, .75)]
            k.tube([o * R * .4, t], .002, STRAW, 3, detail=True)
            s = np.linspace(.45, 1, 9)
            fol(k, o * R * .4 + (t - o * R * .4) * s[:, None], ring(np.arange(9) * 2.4) + [0, 0, .5], .018, .30, ("#c8b478", "#b8a468", "#d4c48c"), curl=0, nt=2, seed=30 + i, share=.4)


@kind("hot_poker", 5, YARD | {"tree_bed": 1.5, "park": .4}, "flowers", scale=(.85, 1.2), budget=7800, grown=True)
def hot_poker(k):
    """torch lilies: keeled leaves that lie over each other and torches, red above and yellow below, all orange, lemon, coral with cream; look 4 with most of them burnt out"""
    n = k.n
    m, H, R, F = k.each([(120, .62, .18, 8), (150, .70, .22, 12), (100, .55, .16, 7), (110, .58, .17, 8), (130, .66, .2, 9)])
    lo, hi = k.each([("#f0c83a", "#e0401c"), ("#f0962c", "#e8641c"), ("#e8dc6a", "#d8d04a"), ("#f0dcb0", "#e87a54"), ("#c8a04a", "#d8501c")])
    g = np.random.default_rng((k.seed, 1))
    fan(k, g, m, R, H, .013, ("#6f9250", "#7f9f5c", "#5f8244", "#93a86c"), .75, .75, 2, .4)
    lo, hi, dry = lin(lo), lin(hi), lin("#8a6a3c")
    for i in range(F):
        a = i * 2.39996 + .4
        o = ring([a])[0]
        t = o * R * g.uniform(.8, 1.5) + [0, 0, H * g.uniform(1.35, 1.75)]
        k.tube(spline([o * R * .3, o * R * .6 + [0, 0, H * .8], t], 4), .0062, STEM, 6)
        ax, l = unit(t - (o * R * .6 + [0, 0, H * .8])), g.uniform(.12, .18)
        q, old = 74 if F < 10 else 54, n == 4 and i % 3
        s = np.linspace(0, 1, q)
        b = np.arange(q) * 2.39996
        x = unit(np.cross(ax, [.3, .1, 1.]))
        y = np.cross(ax, x)
        O = np.cos(b)[:, None] * x + np.sin(b)[:, None] * y
        r = .016 * np.sin(math.pi * (.10 + .86 * s)) ** .6
        for part in range(3):                                                              # the colour goes from yellow to red in three steps
            w = (s >= part / 3) & (s <= (part + 1) / 3)
            col = (lo * (1 - part / 2) + hi * part / 2) if not old else dry * (.8 + .2 * part)
            v = np.clip(np.asarray(col), 0, 1)
            h = "#" + "".join(f"{int(round(255 * (12.92 * z if z <= .0031308 else 1.055 * z ** (1 / 2.4) - .055))):02x}" for z in v)
            fol(k, t - ax * .01 + ax * (l * s[w])[:, None] + O[w] * r[w][:, None], O[w] * .75 - ax * (1.0 - 1.5 * s[w])[:, None], .034 * (1.1 - .55 * s[w]) * (1 if not old else .6), .13, (h,), up=ax, curl=.1, fold=.5, shape=lambda t: .75 + .25 * t, nt=2, mat=PETAL, seed=20 + i * 3 + part, share=.35)


@kind("foxglove", 6, YARD | {"tree_bed": 1.5}, "flowers", scale=(.85, 1.2), budget=7800, grown=True)
def foxglove(k):
    """soft leaves in a rosette and spires with bells down one side: purple, white, pink, apricot, three colours together, one that has just begun"""
    n = k.n
    F, H, c = k.each([(3, 1.15, ("#a84a94", "#b85fa4")), (3, 1.2, ("#ece8e0", "#f0ece4")), (4, 1.05, ("#e0a0b8", "#d88aa8")), (2, 1.1, ("#ecc0a0", "#e8b490")), (5, 1.15, None), (2, .7, ("#a84a94", "#c88ab8"))])
    g = np.random.default_rng((k.seed, 1))
    m = 30 if n != 4 else 42
    a = np.arange(m) * 2.39996
    q = np.sqrt((np.arange(m) + .5) / m)
    fol(k, ring(a, .09 * q), ring(a) * q[:, None] + [0, 0, 1] * (1.05 - .75 * q)[:, None], .24 * g.uniform(.8, 1.15, m), .20, ("#6f8f58", "#7f9c66", "#8fa876", "#5f8048"), curl=.55, fold=.25, nt=4, seed=2, share=.6, light=.55 + .5 * q)
    for i in range(F):
        b = i * 2.39996 + .5
        o, h = ring([b])[0] * (.06 if F > 1 else 0), H * g.uniform(.82, 1.08)
        t = o * 2.0 + [0, 0, h]
        S = stalk(k, [o, o * 1.4 + [0, 0, h * .5], t], .0065, STEM, 6)
        cc = c or (("#a84a94", "#b85fa4"), ("#ece8e0",), ("#e0a0b8",))[i % 3]
        w = np.arange(12)
        fol(k, along(S, .06 + w * .028), ring(w * 2.4) + [0, 0, .7], .12 - .007 * w, .22, ("#7f9c66", "#6f8f58"), curl=.5, nt=2, seed=60 + i, share=.5)
        q = {2: 31, 3: 29, 4: 23, 5: 19}[F]
        s = np.linspace(.40 if n != 5 else .62, .97, q)
        face = b + g.uniform(-.4, .4)
        for j in range(q):                                                                 # bells, buds above
            p = along(S, [s[j]])[0]
            e = ring([face + ((j * .618) % 1 - .5) * 3.3])[0]
            z = np.clip(1.25 - 1.15 * (s[j] - .4) / .57, .16, 1)
            d = unit(e + [0, 0, -.62 + .9 * (z < .4)])
            v = Mat("leaf", cc[j % len(cc)] if z > .3 else "#a8b888", .55, wear=0, dirt=0, dust=0)
            L = .057 * z
            if k.lod and j % 2:
                continue
            k.tube([p + e * .006, p + e * .008 + d * L * .45, p + e * .008 + d * L * .92, p + e * .008 + d * L], [.0045 * z + .001, .0118 * z, .0130 * z, .0172 * z], v, 7 if not k.lod else 4)
            if z > .45 and not k.lod:
                k.tube([p + e * .008 + d * (L * .99), p + e * .008 + d * (L + .0004)], .0143 * z, v.but(tint=lin(cc[0]) * .30), 6, detail=True)


@kind("hollyhock", 5, YARDS | {"tree_bed": .8, "alley": .3}, "flowers", scale=(.85, 1.15), budget=8000, grown=True)
def hollyhock(k):
    """stems higher than the fence with flowers like saucers: red, pink, almost black, yellow, a mixed row"""
    n = k.n
    F, H, c, ey = k.each([(4, 1.75, ("#b82a3a", "#c83a44"), "#e8d47a"), (4, 1.9, ("#e09ab4", "#e8b0c4"), "#f0e8a8"), (3, 1.7, ("#4a1a28", "#5a2030"), "#e8d47a"), (3, 1.65, ("#ecd890", "#f0e0a4"), "#c8b04a"), (6, 1.85, None, "#ecdc8a")])
    g = np.random.default_rng((k.seed, 1))
    C, N = [], []
    P, D, L = [], [], []
    for i in range(F):
        o = ring([i * 2.39996], .06 + .05 * i if n != 4 else 0)[0] + ([(i - 2.5) * .22, g.normal(0, .03), 0] if n == 4 else [0, 0, 0])
        h = H * g.uniform(.72, 1.08)
        S = stalk(k, [o, o + [g.normal(0, .02), g.normal(0, .02), h * .5], o * 1.2 + [g.normal(0, .06), g.normal(0, .06), h]], .0095, STEM, 6)
        q = 22
        t = np.linspace(.02, .82, q)
        b = np.arange(q) * 2.39996 + i
        e = ring(b)
        P.append(along(S, t) + e * (.09 * (1.2 - t))[:, None] + [0, 0, .03]), D.append(e + [0, 0, .5]), L.append(.085 * (1.35 - t))
        if not k.lod:
            for j in range(q):
                p = along(S, [t[j]])[0]
                k.tube([p, p + e[j] * .09 * (1.2 - t[j]) + [0, 0, .03]], .0018, STEM, 3, detail=True)
        s = np.linspace(.42, .93, 13)
        b = np.arange(13) * 2.39996 + 2 * i
        C.append((along(S, s) + ring(b, .024), np.where(s < .84, 1.0, .5), i)), N.append(ring(b) + [0, 0, .25])
        s = np.linspace(.86, 1, 8)
        fol(k, along(S, s), ring(np.arange(8) * 2.4) + [0, 0, .8], .022, .4, ("#8fa066",), nt=2, seed=80 + i, share=.5)
    P, D, L = np.concatenate(P), np.concatenate(D), np.concatenate(L)
    for q in range(3):
        a = (q - 1) * .85
        x = unit(np.cross(D, [0, 0, 1.0]))
        fol(k, P, unit(D) * math.cos(a) + x * math.sin(a), L * (1 if q == 1 else .85), .42, ("#6f9248", "#7f9f56", "#5f823e"), curl=.3, fold=.15, shape=SPOON, nt=2, seed=3, share=.45)
    for (p, z, i), d in zip(C, N):
        cc = c or (("#b82a3a",), ("#e09ab4",), ("#ecd890",), ("#4a1a28",), ("#f0e8e4",), ("#c85a7a",))[i]
        saucers(k, p, d, .052 * z, 5, cc, cup=.36, wide=1.22, seed=20 + i, share=.8, eye=ey, eye_r=.17, dark=.62)


@kind("cosmos", 6, YARD | {"tree_bed": 4}, "flowers", scale=(.8, 1.25), budget=7800, grown=True)
def cosmos(k):
    """summer flowers from a packet of seed: feathered leaves and saucers that nod, pink and white, magenta, orange, white, cornflowers in blue, zinnias.
    The leaves are thickest low down and the lowest have gone brown; buds, and flowers that have dropped their petals and keep the dark seeds"""
    n = k.n
    F, H, R = k.each([(26, .68, .30), (22, .55, .26), (28, .75, .32), (20, .60, .26), (34, .58, .28), (20, .48, .24)])
    c = k.each([("#e090b8", "#f0e4ec", "#c84a8a", "#eab0cc"), ("#b82a6a", "#c83a7a"), ("#f08a24", "#f0a03a", "#f0b83a"), ("#f4f0ec",), ("#4a62c8", "#5a74d4", "#6a58c0"), ("#d83a34", "#f07a2c", "#e85a94", "#f0c83a")])
    g = np.random.default_rng((k.seed, 1))
    C, N, P, E, SS = [], [], [], [], []
    for i in range(F):
        a = i * 2.39996
        o, h = ring([a])[0] * math.sqrt((i + .5) / F), H * g.uniform(.6, 1.12)
        S = stalk(k, [o * R * .5, o * R * .75 + [0, 0, h * .55], o * R * 1.1 + [g.normal(0, .02), g.normal(0, .02), h]], .0021, STEM, 4, detail=i % 2 == 1)
        C.append(S[-1]), N.append(o * .5 + [g.normal(0, .35), g.normal(0, .35), .9]), SS.append((S, a))
        q = 9 if n != 5 else 8
        P.append(along(S, np.linspace(.04, .8, q))), E.append(ring(np.arange(q) * 2.39996 + a) + [0, 0, .7])
    P, E, C, N = np.concatenate(P), np.concatenate(E), np.array(C), unit(np.array(N))
    lit = .5 + .5 * np.clip(P[:, 2] / H, 0, 1)
    if n == 5:
        fol(k, P, E, .058, .30, ("#6f8f48", "#7f9c56"), curl=.3, shape=EGG, nt=2, seed=2, share=.35, light=lit, under=.8, dead=.08)
        for i, (p, d) in enumerate(zip(C, N)):
            double(k, p, d, .032, (c[i % 4],), ((1, 14, 80), (.72, 10, 58)), w=.30, seed=20 + i, tip=None)
        return
    for s in (-.8, .8) if n != 4 else (0, .5):
        x = unit(np.cross(E, [0, 0, 1.0]))
        fol(k, P, unit(E) + x * s, .085 if n != 4 else .07, .022 if n != 4 else .045, ("#7f9f52", "#8fae60", "#6f8f46") if n != 4 else ("#8a9f86", "#9aae94"), curl=.3, fold=0, shape=LANCE, nt=2, seed=2 + (s > 0), share=.22, light=lit,
            under=.6 if n == 4 else 0, dead=.07)
    if n != 4:                                                                             # the feathered leaves, most of them low on the stalks
        h2 = np.random.default_rng((k.seed, 3))
        Q, D, U, L = [], [], [], []
        for j, (S, a) in enumerate(SS[::1 if not k.lod else 2]):
            t = np.array([.12, .26, .40, .55])
            Q.append(along(S, t)), D.append(ring(a + np.arange(4) * 2.39996 + h2.uniform(-.4, .4, 4)) * .85 + [0, 0, .6]), U.append(h2.normal(0, .4, (4, 3)) + [0, 0, 1]), L.append(.15 * (1.15 - t) * h2.uniform(.8, 1.2, 4))
        Q, D, U, L = map(np.concatenate, (Q, D, U, L))
        tone = lin("#d0e0b8") * h2.uniform(.68, 1.08, (len(Q), 1)) * (.55 + .45 * np.clip(Q[:, 2:] / H, 0, 1))
        dry = h2.random(len(Q)) < .1 * (1.4 - Q[:, 2] / H)
        tone[dry] = lin("#c8a070") * h2.uniform(.7, 1, (dry.sum(), 1))
        cards(k, f"twig_fennel_{n % 2}", Q, D, U, L * (1 if not k.lod else 1.3), tone, 2 if not k.lod else 1, .18)
    seed = np.arange(F) % 9 == 8                                                            # the petals have fallen, the dark seeds stay
    (saucers if n != 4 else blooms)(k, C[~seed], N[~seed], .036 if n != 4 else .021, 8, c, cup=.10 if n != 4 else .5, wide=.86 if n != 4 else .7, seed=5, share=.7, eye="#e0b02c" if n != 4 else "#3a2a78", eye_r=.20)
    blooms(k, C[seed] + [0, 0, .004], N[seed], .011, 12, ("#4a3a24", "#5a4a2c"), cup=1.6, wide=.35, seed=6, share=.5)
    for j in range(5 if not k.lod else 0):                                                 # buds on short stalks
        S, a = SS[(j * 5 + 2) % F]
        p = along(S, [.62])[0]
        e = unit(ring([a + 1.2 + j])[0] * .4 + [0, 0, 1])
        t = p + e * g.uniform(.08, .14)
        k.tube([p, (p + t) / 2 + ring([a])[0] * .01, t], .0013, STEM, 3, detail=True)
        pea(k, t, .0055, Mat("fleece", "#6f8a48" if n != 4 else "#7a8a7a", .8, wear=0, dirt=0), 6, 3)


@kind("cranesbill", 6, YARD | {"tree_bed": 3}, "flowers", scale=(.8, 1.25), budget=7800, grown=True)
def cranesbill(k):
    """geraniums that spread over the ground: violet-blue, pink, white, magenta with grey leaves, and two of the red and salmon ones that others keep in pots.
    A loose mound, lower on one side, of round leaves on stalks, a few gone red or yellow; spent flowers and the long seed beaks. The zonal ones stand on fleshy stems
    gone woody at the foot, yellow leaves low down, heads of flowers on long stalks and one or two that have gone brown"""
    n = k.n
    r, h, m, F, c, ey = k.each([(.38, .26, 165, 34, ("#7468b4", "#8478c0"), "#e8e4f0"), (.32, .20, 160, 30, ("#d88ab0", "#e09cbc"), "#f0e0e8"), (.30, .18, 170, 26, ("#f0ecec",), "#e8c8d0"), (.34, .20, 160, 32, ("#a8246a", "#b8347a"), "#4a1430"), (.34, .46, 190, 9, ("#c8241c", "#d8342a"), None), (.38, .52, 210, 11, ("#e88a74", "#f0a48c"), None)])
    g = np.random.default_rng((k.seed, 1))
    sd = k.seed % 991
    zonal = n > 3
    lean = g.uniform(0, TAU)
    rim = lambda a: (.70 + .40 * vnoise(ring(a) * 1.1, .45, sd)) * (1 + .10 * np.cos(a - lean))      # no two sides alike  # noqa: E731
    top = lambda a: (.62 + .5 * vnoise(ring(a) * 1.4 + 5, .35, sd + 3)) * (1 - .16 * np.cos(a - lean))  # noqa: E731
    M = int(m * (2.3 if not zonal else 1.35))
    d = ball(M, .0 if not zonal else .1, g)
    a = np.arctan2(d[:, 1], d[:, 0])
    deep = g.uniform(.74, 1.0, M) ** .7                                                    # leaves at all depths, the inner ones in shade
    P = d * np.column_stack([r * rim(a), r * rim(a), h * top(a)]) * deep[:, None]
    if zonal:                                                                              # they leave the foot of their stems bare
        P[:, 2] = h * top(a) * (.2 + .8 * d[:, 2]) * deep
    P[:, 2] = np.maximum(P[:, 2], .012 + .02 * g.random(M))
    if not zonal:
        underlay(k, lambda V: h * .55 * np.sqrt(np.clip(1 - (V[:, 0] ** 2 + V[:, 1] ** 2) / (r * .80) ** 2, 0, 1)) * top(np.arctan2(V[:, 1], V[:, 0])), lambda a: r * .74 * rim(a), ("#1e2a14", "#222c16", "#202e16", "#2a3026")[n])
    N = unit(d * [.75, .75, .3] + [0, 0, .85] + g.normal(0, .3, (M, 3)))
    out = unit(d * [1, 1, 0] + [0, 0, .25])
    tone = k.each(["#d4e0bc", "#dce6c4", "#d8e4c0", "#c8ccbc", "#dfe8c4", "#d8e4bc"])
    shade = .42 + .62 * deep ** 3 * (.55 + .45 * d[:, 2])
    with k.rounded(lambda V: (V - [0, 0, -.25 * h]) / [r, r, h * 1.25], .45):
        pics(k, "frond_0", P, N, .060 if not zonal else .084, (tone, lin(tone) * [1.04, .98, .9], lin(tone) * [.92, 1, .96]), up=out, cup=.22 if not zonal else .12, share=.38, seed=5, mid=(0, 0),
             dead=.035 if not zonal else .10, sear=("#e8a070", "#d8805c", "#f0c070") if not zonal else ("#f0d878", "#e8c868", "#c8a060"), light=shade)
    w = np.flatnonzero(deep > .9)[:14 if not k.lod else 4]
    for q in w:                                                                            # leaf stalks where one sees under the edge
        k.tube([P[q] * [.2, .2, 0], P[q] * [.7, .7, .6], P[q] * .97], .0016 if not zonal else .0024, GREEN, 3, detail=True)
    litter(k, r * float(rim(np.array([lean + math.pi]))[0]), 6 if not zonal else 9, .03 if not zonal else .042, .38, OVAL, seed=70, tints=("#8a5a3a", "#9a6a40", "#6e5034") if not zonal else ("#b89a50", "#9a7a40", "#7a5c36"), q0=.7, q1=1.08)
    if zonal:                                                                              # fleshy stems, woody where they leave the ground
        wood, fl = Mat("wood_grey", "#7a6c58", .95, wear=0, dirt=.25, var=.12), GREEN.but(tint=lin("#7a8a50"))
        for j in range(7):
            b = j * 2.39996 + lean
            o, u = ring([b])[0], g.uniform(.25, .55)
            S = spline([o * .015, o * r * u * .5 + [0, 0, h * .18], o * r * u + [g.normal(0, .02), g.normal(0, .02), h * g.uniform(.45, .62)]], 4)
            k.tube(S[:len(S) // 2 + 1], np.linspace(.0085, .0065, len(S) // 2 + 1), wood, 6 if not k.lod else 3)
            k.tube(S[len(S) // 2:], np.linspace(.0065, .0045, len(S) - len(S) // 2), fl, 5 if not k.lod else 3)
    i = np.flatnonzero((d[:, 2] > .3) & (deep > .85))
    i = i[g.permutation(len(i))[:F]]
    if zonal:                                                                              # balls of flowers on long stalks over the leaves
        for j, q in enumerate(i):
            t = P[q] * [1.02, 1.02, 1] + unit(d[q] * [.5, .5, 0] + [0, 0, 1]) * g.uniform(.09, .14)
            k.tube(spline([P[q] * .8, P[q] * .95 + [0, 0, .04], t], 3), .0022, GREEN, 4)
            e = unit(ball(16, .0, g) + d[q] * .3)
            spent = j % 5 == 3
            blooms(k, t + e * (.026 if not spent else .018), e if not spent else e - [0, 0, .6], .0165 if not spent else .011, 5, c if not spent else ("#8a5a40", "#7a4c36", "#9a6a48"), cup=.15 if not spent else .6, wide=1.1, seed=40 + j, share=.6)
    else:
        f = P[i] * 1.02 + unit(d[i] * [.3, .3, 0] + [0, 0, 1]) * g.uniform(.022, .05, (len(i), 1))
        for q, t in zip(i[:F if not k.lod else 0], f):
            k.tube([P[q] * .92, (P[q] * .92 + t) / 2 + [0, 0, .006], t], .0011, GREEN, 3, detail=True)
        old = np.arange(len(i)) % 6 == 5
        saucers(k, f[~old], N[i][~old] + g.normal(0, .3, ((~old).sum(), 3)), .0205, 5, c, cup=.18, wide=1.05, seed=7, share=.6, eye=ey, eye_r=.22)
        fade = [lin(x) * .6 + lin("#d8ccc4") * .35 for x in c]
        blooms(k, f[old] - [0, 0, .008], N[i][old] + [0, 0, -.5], .013, 5, fade, cup=.55, wide=1.0, seed=8, share=.3)
        for j, q in enumerate(np.flatnonzero((d[:, 2] > .2) & (deep > .88))[:12 if not k.lod else 0]):   # the long beaks the seeds sit in
            b = P[q] * 1.02 + [0, 0, .01]
            e = unit(d[q] * [.25, .25, 0] + [0, 0, 1] + g.normal(0, .12, 3))
            k.tube([b, b + e * .014, b + e * .03], [.0012, .0009, .0004], GREEN.but(tint=lin("#7a7448" if j % 3 else "#8a6a48")), 3, detail=True)


@kind("sea_thrift", 4, YARD | {"tree_bed": 4}, "flowers", scale=(.8, 1.25), budget=6000, grown=True)
def sea_thrift(k):
    """tight cushions of needles with pink balls on bare stalks, as on the bluffs; white ones; look 3 gone over, papery and brown. The cushion is dense, browner at its foot,
    a little hollow where it is old; a few heads have gone to paper"""
    n = k.n
    m, R, F, c = k.each([(300, .15, 20, ("#d87aa8", "#e08cb4")), (360, .20, 30, ("#c85a94", "#d86aa0", "#e094b8")), (280, .14, 16, ("#f0ecec",)), (320, .17, 22, ("#c8a890", "#b89478"))])
    g = np.random.default_rng((k.seed, 1))
    sd = k.seed % 991
    edge = lambda a: R * .66 * (.84 + .3 * vnoise(ring(a) * 1.3, .3, sd))  # noqa: E731
    hump = lambda V: .004 + R * .36 * np.clip(1 - (np.hypot(V[:, 0], V[:, 1]) / edge(np.arctan2(V[:, 1], V[:, 0]))) ** 2, 0, 1) ** .6 * (.78 + .4 * vnoise(V * [1, 1, 0], .06, sd + 1))  # noqa: E731
    cushion(k, hump, edge, "#4f7438" if n != 3 else "#5f6e3c", 0, n=11)
    d = ball(m, .0, g)
    a = np.arctan2(d[:, 1], d[:, 0])
    q = np.sqrt(np.clip(1 - d[:, 2] ** 2, 0, 1)) * g.uniform(.55, 1.0, m)
    P = np.column_stack([np.cos(a) * q, np.sin(a) * q, 0 * q]) * edge(a)[:, None]
    P[:, 2] = hump(P) * .8
    fol(k, P, d * [1, 1, .8] + [0, 0, .45], .055, .028, ("#527a3a", "#5f8a42", "#486c34", "#6a8a48"), curl=.3, fold=0, shape=LANCE, nt=2, seed=2, share=.28, light=.5 + .5 * d[:, 2], mat=BLADE,
        dead=.10 if n != 3 else .25, sear=("#8a7a4a", "#6e5c3a", "#9a8a5a", "#5a4a30"))
    head = Mat("fleece", c[0], .95, wear=0, dirt=0, var=.08)
    for i in range(F):
        o = ring([i * 2.39996], math.sqrt((i + .4) / F) * R * .8)[0]
        t = o * 1.62 + [g.normal(0, .012), g.normal(0, .012), g.uniform(.15, .24)]
        b = o + [0, 0, float(hump(o[None])[0]) * .9]
        k.tube([b, (b + t) / 2 + [g.normal(0, .004), g.normal(0, .004), 0], t], .0011, STEM if n != 3 else STRAW, 3, detail=i % 2 == 1)
        spent = n == 3 or i % 7 == 6
        col = c if not spent else ("#c8b49a", "#b8a084", "#a89070")
        if not k.lod:                                                                      # the ball itself, the florets sit on it
            pea(k, t + [0, 0, .006], .0075, head.but(tint=lin(col[i % len(col)]) * (.8 if not spent else .9)), 6, 3)
        e = unit(ball(9, -.3, g) + [0, 0, .2])
        blooms(k, t + [0, 0, .006] + e * .0075, e, .0078, 4, col, cup=.3, wide=1.3, seed=20 + i, share=.32)


@kind("ground_mat", 6, YARD | {"tree_bed": 5}, "greens", scale=(.85, 1.25), budget=6500, grown=True, coarse=700)
def ground_mat(k):
    """what fills the joints between stepping stones: dymondia, silver under its curled leaves; woolly thyme in flower; Irish moss with stars; chamomile; baby tears; clover"""
    n = k.n
    m, R = k.each([(520, .36), (620, .38), (640, .34), (420, .34), (560, .34), (262, .36)])
    g = np.random.default_rng((k.seed, 1))
    a, q = np.arange(m) * 2.39996 + g.uniform(-.4, .4, m), np.sqrt((np.arange(m) + .5) / m)
    rim = lambda a: .74 + .30 * vnoise(ring(a) * .9, .5, k.seed % 991) + .22 * vnoise(ring(a) * .9, .13, k.seed % 977)      # it creeps out in tongues, no cut edge  # noqa: E731
    edge = rim(a)
    q = np.where(q > .90, q + .22 * g.random(m) ** 2, q)                                  # and a few shoots are ahead of the rest
    P = ring(a, q * R * edge)
    P[:, 2] = .006 + k.each([.012, .022, .026, .05, .016, .05]) * (vnoise(P, .09, k.seed % 983) * (1 - np.minimum(q, 1) ** 4))
    b = g.uniform(0, TAU, m)
    top = k.each([.012, .022, .026, .05, .016, .05])
    cushion(k, lambda V: .004 + top * 1.25 * vnoise(V * [1, 1, 0] + [0, 0, .006], .09, k.seed % 983) * (1 - np.clip(np.hypot(V[:, 0], V[:, 1]) / R, 0, 1) ** 4), lambda a: R * .97 * rim(a),
            ("#66705e", "#5c6b50", "#527034", "#546e36", "#4f6e34", "#466232")[n], n % 2, n=15)
    if n == 0:
        fol(k, P, ring(b) + [0, 0, .25], .036, .10, ("#8f9f86", "#a8b4a0", "#7f9076", "#c0c8bc"), curl=.12, fold=.4, shape=LANCE, nt=2, seed=2, share=.35), blooms(k, P[g.permutation(m)[:7]] + [0, 0, .006], np.tile([0, 0, 1.0], (7, 1)), .015, 10, ("#e8c83a",), cup=.05, wide=.8, seed=3, share=1, eye="#d8a82c")
    elif n in (1, 2):
        c = ("#6f8268", "#7d8f74", "#8c9c80") if n == 1 else ("#547a36", "#60883e", "#6e944a")
        fol(k, P, ring(b) + [0, 0, .9], .017 if n == 1 else .015, .26 if n == 1 else .12, c, curl=.1, nt=1, seed=2, share=.45, shape=lambda t: .7 + .3 * (1 - t))
        f = g.permutation(m)[:(70 if n == 1 else 60)]
        blooms(k, P[f] + [0, 0, .011], g.normal(0, .2, (len(f), 3)) + [0, 0, 1], .0072 if n == 1 else .0058, 4 if n == 1 else 5, ("#d8a0c4", "#c88ab4", "#e4bcd4") if n == 1 else ("#f4f4f0",), cup=.1, wide=1.0, seed=3, share=.3)
    elif n == 3:
        for s in (-.7, 0, .7):
            fol(k, P, ring(b + s) + [0, 0, .75], .030, .05, ("#6a8644", "#78944e", "#5e7a38"), curl=.2, nt=1, seed=2, share=.27, shape=lambda t: 1 - .6 * t)
        f = g.permutation(m)[:20]
        for p in P[f][:20 if not k.lod else 0]:
            k.tube([p, p + [0, 0, .07]], .0008, STEM, 3, detail=True)
        blooms(k, P[f] + [0, 0, .072], g.normal(0, .2, (20, 3)) + [0, 0, 1], .0115, 9, ("#f4f2ea",), cup=-.1, wide=.85, seed=3, share=.6, eye="#e8c02c", eye_r=.4)
    elif n == 4:
        discs(k, P + [0, 0, .004], g.normal(0, .35, (m, 3)) + [0, 0, 1], .0095, ("#64883e", "#72964a", "#587a34"), "#90ac68", seed=2, share=.4)
    else:
        for s in range(3):
            fol(k, P + [0, 0, .012], ring(b + s * TAU / 3) + [0, 0, .22], .0175, .42, ("#527636", "#5e823e", "#6c8e48"), curl=.1, fold=.1, shape=SPOON, nt=2, seed=2, share=.3)
        f = g.permutation(m)[:21]
        for j, p in enumerate(P[f]):
            e = unit(ball(12, -.1, g))
            blooms(k, p + [0, 0, .030] + e * .008, e, .008, 3, ("#f0ecec", "#ecd8e0"), cup=.3, wide=1.0, seed=20 + j, share=.35)


# ------------------------------------------------------------------ shrubs
@kind("grevillea", 5, YARDS | {"park": .5, "tree_bed": 1}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def grevillea(k):
    """needles in combs and flowers like spiders, red, coral, yellow, pink with cream; look 4 low and wide"""
    r, h, F, c, tip = k.each([(.55, .95, 34, ("#c8243a", "#d83a48"), "#f0a0a8"), (.65, 1.25, 33, ("#e87a54", "#f0906a"), "#f0d08a"), (.5, .85, 30, ("#e8c44a", "#f0d46a"), "#f0a83a"), (.55, 1.0, 34, ("#e094a0", "#e8a8b0"), "#f0e4cc"), (.75, .45, 36, ("#c8243a", "#b81c30"), "#e88a8a")])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "grevillea", 2, "#eef0dc", "#707c58", .78, 1.4, up=.7, out=.65, share=.60)
    q = np.flatnonzero(d[:, 2] > .02)
    for i, j in enumerate(q[g.permutation(len(q))[:F]]):
        p, e = on(d, f, r, h, np.array([j]), 1.03)[0], unit(d[j] + [g.normal(0, .3), g.normal(0, .3), .1])
        s = unit(np.cross(e, [0, 0, 1.0]))
        u = np.linspace(-1, 1, 13)
        o = e + s * (u * 1.0)[:, None] + g.normal(0, .12, (13, 3))
        fol(k, p + s * (u * .012)[:, None], o + [0, 0, .5], .042, .040, c, up=e, curl=.85, fold=0, shape=lambda t: 1 + 0 * t, nt=3, mat=PETAL, seed=20 + i, share=.35, tip=tip)


@kind("rockrose", 5, YARDS | {"park": .6, "tree_bed": 1}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def rockrose(k):
    """cistus: crumpled paper over dull leaves, for one day each: pink, white with maroon spots, magenta, small white ones, low"""
    r, h, F, c, ey, z = k.each([(.5, .7, 26, ("#d87ab0", "#e08cbc"), "#e8b83a", .034), (.6, .9, 24, ("#f2efec",), "#7a1c34", .040), (.5, .75, 26, ("#b83a80", "#c84a8c"), "#e8b83a", .032), (.55, .6, 40, ("#f2efec",), "#e8c04a", .021), (.7, .4, 34, ("#dca0c4", "#e4b0cc"), "#e8b83a", .026)])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "salvia", 0, "#c8d0a8", "#747c5c", .66, 1.35, up=.7, out=.65)
    q = np.flatnonzero(d[:, 2] > -.02)
    q = q[g.permutation(len(q))[:F]]
    P, N = on(d, f, r, h, q, 1.03), d[q] + g.normal(0, .3, (len(q), 3)) + [0, 0, .3]
    saucers(k, P, N, z, 5, c, cup=.20, wide=1.2, seed=5, share=.7, eye=ey, eye_r=.24 if k.n != 1 else .34)
    if k.n == 1:
        blooms(k, P + unit(N) * .008, N, .009, 5, ("#e8b83a",), cup=.2, wide=1.1, seed=5, share=.2)


@kind("lantana", 5, YARD | {"tree_bed": 2}, "flowers", scale=(.8, 1.25), budget=8000, grown=True)
def lantana(k):
    """heads of small flowers that change their colour with age: orange and yellow, pink and yellow, the trailing violet one, white, red and orange"""
    r, h, F, a, b = k.each([(.42, .5, 40, "#f0c83a", "#e8601c"), (.45, .55, 40, "#f0dc7a", "#e07a9a"), (.55, .28, 46, "#b88ad0", "#a878c8"), (.4, .4, 34, "#f4f2ea", "#f0e8b0"), (.4, .55, 38, "#f0a02c", "#c82a1c")])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "velvet", 0, "#ccd8a8", "#66784a", .42, 1.5, up=.6, out=.7)
    q = np.flatnonzero(d[:, 2] > .16)
    for i, j in enumerate(q[g.permutation(len(q))[:F]]):
        p, e = on(d, f, r, h, np.array([j]), .99)[0], unit(d[j] + [0, 0, .5])
        x = unit(np.cross(e, [.2, .1, 1.0]))
        y = np.cross(e, x)
        for m, z, l, c in ((5, .0065, .006, a), (10, .0135, .001, b)):
            if k.lod and m == 5:                                                           # from afar only the outer ones
                continue
            t = np.arange(m) / m * TAU
            blooms(k, p + (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y) * z + e * l, np.tile(e, (m, 1)) + (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y) * .5, .0062, 4, (c,), cup=.05, wide=1.1, seed=20 + i, share=.2)


@kind("nandina", 5, YARD | {"tree_bed": 2, "restaurant": .6}, "shrub", scale=(.85, 1.2), budget=8000, grown=True)
def nandina(k):
    """heavenly bamboo: canes with airy leaves that turn red in the sun, sprays of red berries or white flowers; look 2 a low red one"""
    n = k.n
    m, H, R = k.each([(9, 1.15, .30), (12, 1.4, .36), (12, .55, .28), (8, 1.05, .28), (10, 1.25, .32)])
    g = np.random.default_rng((k.seed, 1))
    first = {0: (0, 0, 1), 1: (0, 0, 1), 2: (2, 2, 1), 3: (1, 2, 2), 4: (0, 1, 1)}[n]
    P, E, L, W, C = [], [], [], [], []
    for i in range(m):
        a = i * 2.39996
        o, h = ring([a])[0], H * g.uniform(.62, 1.05)
        S = stalk(k, [o * R * .3, o * R * .42 + [0, 0, h * .5], o * R * g.uniform(.5, .9) + [0, 0, h * .88]], .0065, Mat("wood", "#8a6a50", .9, wear=0, dirt=.2), 6)
        q = 9 if n != 2 else 8
        t = np.linspace(.30 if n != 2 else .1, 1, q)
        b = np.arange(q) * 2.39996 + a
        P.append(along(S, t)), E.append(ring(b) * (1.15 - .5 * t)[:, None] + [0, 0, .65]), L.append(g.uniform(.24, .36, q) * (1 if n != 2 else .72)), W.append(np.array([first[int(z)] for z in g.integers(0, 3, q)]))
        if n in (0, 1, 4) and i % 2 == 0:
            C.append(S[-1] + o * .03 + [0, 0, .10])
    P, E, L, W = (np.concatenate(v) for v in (P, E, L, W))
    s = np.arange(len(P)) if not k.lod else np.arange(0, len(P), 2 if k.lod == 1 else 4)
    for z in range(3):
        w = s[W[s] == z]
        if len(w):
            cards(k, f"twig_nandina_{z}", P[w], E[w], g.normal(0, .35, (len(w), 3)) + [0, 0, 1], L[w] * (1 if not k.lod else 1.4), np.ones(3) * g.uniform(.75, 1.15, (len(w), 1)) * (.65 + .4 * P[w][:, 2:] / H), 2 if not k.lod else 1, .22)
    for i, c in enumerate(C):                                                              # sprays above the leaves; the berries hang
        e = unit(ball(30, -.5, g)) * [.052, .052, .075]
        if n == 4:
            blooms(k, c + e, e, .0085, 5, ("#f0ece4", "#ecdcd8"), cup=.2, wide=.9, seed=20 + i, share=.4)
        else:
            q = e[::1 if not k.lod else 4]
            for v in q:
                pea(k, c + v - [0, 0, .06], .0048 if not k.lod else .010, Mat("plastic", "#b81c1c", .3, wear=0, dirt=0), 6 if not k.lod else 4, 4 if not k.lod else 3)
        k.tube([c - [0, 0, .12], c - [0, 0, .02]], .002, STEM.but(tint=lin("#8a4a3a")), 3, detail=True)


@kind("breath_of_heaven", 4, YARD | {"tree_bed": 2}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def breath_of_heaven(k):
    """coleonema: a cloud of threads with thousands of pink stars; the golden one; a white one; one shorn round"""
    r, h, F, c, t = k.each([(.45, .75, 230, ("#e0a0bc", "#e8b4cc", "#d48cac"), "#dce4b0"), (.5, .6, 150, ("#e0a0bc", "#e8b4cc"), "#f4ec8c"), (.45, .8, 230, ("#f0ecec",), "#e0e8b8"), (.42, .7, 120, ("#e0a0bc",), "#d4e0a8")])
    g = np.random.default_rng((k.seed, 1))
    e, f = mound(k, r, h, "fennel", 2, t, "#7c8a54", .60, 1.6, up=.9, out=.6, share=.62, droop=.25)
    q = g.integers(0, len(e), F)                                                          # on the leaves, not beside them
    d = e[q]
    blooms(k, np.maximum(on(e, f, r, h, q, .93) + g.normal(0, .028, (F, 3)), [-9, -9, .08]), d + g.normal(0, .5, (F, 3)), .0085, 5, c, cup=.15, wide=.95, seed=5, share=.25)


@kind("variegated_shrub", 6, YARDS | {"tree_bed": .8, "restaurant": .4}, "shrub", scale=(.85, 1.25), budget=8000, grown=True)
def variegated_shrub(k):
    """leaves with an edge of cream or gold, as they stand before half of the houses: pittosporum, euonymus in gold, mirror bush in copper, a white-edged one clipped round, silver, a tall one"""
    r, h, tw, z, a, b = k.each([(.55, 1.0, "lemon", .55, "#f4f4e4", "#8a9478"), (.40, .6, "box", 1.0, "#f4e88c", "#8c8c48"), (.45, .8, "laurel", .45, "#d08a64", "#7a4c3c"), (.45, .75, "box", 1.0, "#e4ecd8", "#8a9880"), (.5, .85, "coffeeberry", .7, "#dce8dc", "#8a988c"), (.55, 1.7, "lemon", .55, "#ecf0d0", "#848e6c")])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, tw, 1, a, b, z, 1.25, up=.6, out=.75, share=.72)
    n = 330 if k.n != 1 else 260                                                           # bright edges: single pale leaves over the dark ones
    q = g.integers(0, len(d), n)
    P, d = np.maximum(on(d, f, r, h, q, .90) + g.normal(0, .028, (n, 3)), [-9, -9, .06]), d[q]
    c = k.each([("#e8e8c8", "#f0f0d8"), ("#f0dc6a", "#f0e48a"), ("#c86a4a", "#e0a07a"), ("#f0f0e4",), ("#ccd8cc", "#dce4dc"), ("#e4e8b8", "#ecf0c8")])
    fol(k, P, d + g.normal(0, .6, (n, 3)) + [0, 0, .3], k.each([.036, .026, .045, .024, .034, .036]), .26, c, curl=.15, nt=2, seed=5, share=.28, shape=EGG)


# ------------------------------------------------------------------ climbers
@kind("potato_vine", 5, WALLS, "flowers", scale=(.95, 1.15), budget=8000, grown=True, mount=(0, 0))
def potato_vine(k):
    """over fences and garages in every quarter: clouds of white stars, violet ones, bower vine with pink throats, honeysuckle, a white one that hides everything"""
    W, H, F, c, ey = k.each([(2.0, 2.3, 130, ("#f0eef2", "#e4e0ec"), "#e8c83a"), (2.3, 2.5, 120, ("#8a7ad0", "#9a8ada"), "#e8c83a"), (1.9, 2.4, 70, ("#f0d8e0", "#f4e8ec"), "#b83a6a"), (2.2, 2.1, 110, ("#f0e8c0", "#f0d88a", "#f0ecdc"), None), (2.9, 2.7, 200, ("#f0eef2", "#ece8f0"), "#e8c83a")])
    f = k.each([blob(k, .5, .7, .58, .44), blob(k, .5, .72, .6, .42), blob(k, .48, .6, .5, .52), blob(k, .5, .6, .62, .50), blob(k, .5, .66, .62, .50)])
    pts = climber(k, W, H, "potato", k.each(["#c0d09e", "#bacb98", "#a8c08a", "#c8d2a2", "#bacb98"]), f, .17)
    g = np.random.default_rng((k.seed, 1))
    P, N = [], []
    for i in range(F // 4):                                                                # they come in clusters
        u, v, d = pts[(i * 7) % len(pts)]
        p = np.array([(u - .5) * W + g.uniform(-.12, .12), -.13 - .16 * max(0, d) * g.uniform(.4, 1), v * H + g.uniform(-.1, .1)])
        for _ in range(4):
            P.append(p + g.normal(0, .028, 3) * [1, .5, 1]), N.append((g.uniform(-.6, .6), -1, g.uniform(-.3, .7)))
    blooms(k, np.array(P), unit(np.array(N)), k.each([.0165, .018, .030, .019, .0165]), 5, c, cup=k.each([.05, .05, .4, .5, .05]), wide=k.each([.8, .9, 1.1, .5, .8]), seed=5, share=.35, eye=ey, eye_r=.22)


@kind("creeping_fig", 5, WALLS, "greens", scale=(.95, 1.15), budget=7000, grown=True, mount=(0, 0))
def creeping_fig(k):
    """small leaves flat on the wall like a green plaster, with fingers at the edge where it still climbs; look 3 with bare old stems below, look 4 young"""
    n = k.n
    W, H, m = k.each([(2.2, 2.4, 620), (3.0, 1.7, 620), (1.6, 3.2, 620), (2.4, 2.9, 560), (1.3, 1.5, 320)])
    f = k.each([blob(k, .48, .34, .47, .62, .55), blob(k, .54, .25, .50, .68, .6), blob(k, .46, .42, .48, .60, .6), blob(k, .5, .56, .50, .50, .55), blob(k, .52, .28, .44, .66, .75)])
    f = ragged(k, W, f, H)
    g = np.random.default_rng((k.seed, 1))
    if n == 3:                                                                             # an old one with a bare foot
        for i in range(9):
            x = g.uniform(-.32, .32) * W
            S = spline([(x * .8, -.012, 0), (x + g.uniform(-.06, .06), -.014, H * .12), (x * 1.1, -.014, H * .24), (x * 1.2 + g.uniform(-.2, .2), -.014, H * .5)], 6)
            k.tube(S, np.linspace(.015, .007, len(S)), Mat("wood_grey", "#7a6a58", .95, wear=0, dirt=.2), 5)
    climber(k, W, H, "fig", ("#a4b880", "#9cb07a", "#a8ba84", "#92a672", "#b8c88e")[n], f, .035, False)
    P = []
    i = 0
    while len(P) < m and i < m * 12:
        i += 1
        u, v = (i * .7548777) % 1, (i * .5698403) % 1
        d = f(u, v)
        if 0 < d < .30:                                                                 # single leaves only where it thins out
            P.append(((u - .5) * W + g.normal(0, .012), -.008 - .030 * min(1, max(0, d) * 1.6) * g.random() ** .7, max(.01, v * H + g.normal(0, .012))))
    P = np.array(P)
    if k.lod:                                                                              # from afar one sees the green, not the leaves
        q, z = few(k, g, len(P), .22)
        P = P[q]
    c = ("#5f7f3e", "#6f8f4a", "#527038", "#7f9c58") if n != 4 else ("#7f9f4e", "#8fae5c", "#a08a5c")
    N = np.column_stack([g.normal(0, .35, len(P)), -np.ones(len(P)), g.normal(.25, .3, len(P))])
    D = np.column_stack([g.normal(0, 1, len(P)), -.15 + 0 * P[:, 0], g.normal(-.2, .8, len(P))])
    e = unit(D)
    S = unit(np.cross(e, unit(N)))
    s = (.030 if not k.lod else .030 * z * .95) * g.uniform(.75, 1.2, len(P))
    col = np.array([lin(v) for v in c])[g.integers(0, len(c), len(P))] * g.uniform(.45, .80, (len(P), 1)) * (.65 + .35 * np.clip(-P[:, 1:2] / .03, 0, 1))
    V = np.stack([P, P + (e * .45 + S * .36) * s[:, None], P + e * s[:, None], P + (e * .45 - S * .36) * s[:, None]], 1)
    V[:, 1:3, 1] = np.minimum(V[:, 1:3, 1], -.004)
    V[:, 3, 1] = np.minimum(V[:, 3, 1], -.004)
    with k.rounded(lambda V: np.tile([0, -1.0, .25], (len(V), 1)), .6):
        k.add(V.reshape(-1, 3), np.arange(len(P) * 4).reshape(-1, 4), LEAF, np.tile([[.5, .02], [.05, .5], [.5, .98], [.95, .5]], (len(P), 1)), tint=np.repeat(col, 4, 0), sharp=80)
