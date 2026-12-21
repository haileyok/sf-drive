"""What grows and hangs on the walls that hold up the gardens of a hilly city (pipeline/items_walls.py puts it there).

What hangs down has its origin on the upper front edge of the wall: z < 0 is before it, y > 0 behind the edge on the soil of the terrace."""
import math

import numpy as np
from itemkit import Mat, fillet, kind, lin, spline, vnoise
from recipes_climb import OLD
from recipes_flora import GREEN, PETAL, TAU, blooms, discs, few, fol, unit
from recipes_front import CLIMB, shell, sprig
from recipes_scrub import cards

FLAKE = lambda t: np.interp(t, [0, 1], [1.0, .5])  # noqa: E731     a leaf of two cells, as wide at its foot as in the middle
EDGE = {}                                                                                  # only items_walls.py knows where they are


def fall(k, W, drop, rag=.55, end=.30):
    """how far it hangs down at x (metres from the middle): in fingers, less at both ends"""
    sd, a = k.seed % 971, k.u(-.25, .25)

    def L(x):
        x = np.atleast_1d(x)
        q = vnoise(np.column_stack([x * 2.1, 0 * x, 0 * x + 3]), .5, sd) * .7 + vnoise(np.column_stack([x * 6.0, 0 * x, 0 * x + 9]), .5, sd + 5) * .5
        side = np.clip((W / 2 - np.abs(x + a * W * .2)) / (end * W), .05, 1) ** .6
        return drop * np.clip(1 - rag + rag * 2.0 * (q - .32), .10, 1.05) * side
    return L


def curtain(k, W, drop, back, n, L, seed=3):
    """n points on a plant that lies on the terrace and hangs over its edge -> points, how far along each is (< 0 on top, 0..1 down to its end), its normal"""
    g = np.random.default_rng((k.seed, seed))
    U = (np.arange(1, 4 * n + 1)[:, None] * [.7548777, .5698403] + g.random(2)) % 1
    x, s = (U[:, 0] - .5) * W, U[:, 1] * (back + drop) - back
    l = L(x)
    ok = (s < l) & (s > -back * np.clip(l / drop * 1.7, .3, 1))
    x, s, l = (q[ok][:n] for q in (x, s, l))
    top = s < 0
    P = np.column_stack([x, np.where(top, -s, 0), np.where(top, 0, -s)])
    N = np.where(top[:, None], [0, -.35, 1.0], [0, -1.0, .35])
    return P, np.where(top, s / back, s / np.maximum(l, .05)), unit(N)


def inner(P, t, W, every):
    """points for the dark leaves behind the others: not at the hem, where one would see them"""
    i = np.flatnonzero((t < .72) & (np.abs(P[:, 0]) < .43 * W))
    return i[::every]


def leaves(k, sp, W, drop, back, L, thick=.09, tint=None, most=760, dense=1.0, long=1.0, rise=0.0):
    """twigs of one sort (recipes_front.CLIMB) over the edge -> points and normals of the outside, for flowers"""
    twigs, size, own, m, under = CLIMB[sp]
    size, flat, tint = size * long, sp in ("ivy", "fig", "vinca"), lin(tint or own)
    P, t, N = curtain(k, W, drop, back, int(min(most, 1.15 * dense * m * W * (back + .62 * drop))), L)
    g = np.random.default_rng((k.seed, 4))
    n = len(P)
    q = inner(P, t, W, 6 if k.lod < 2 else 9)
    shell(k, under, [(P[i] + N[i] * .012, N[i], .1) for i in q], .20 if k.lod == 0 else .30, "#%02x%02x%02x" % tuple(int(255 * min(1, c) ** .4545) for c in tint), .22, -.03, .28, up=(0, 0, 1), n_=1)
    s, z = few(k, g, n, .24) if k.lod else (np.arange(n), 1)
    P, t, N, n = P[s], t[s], N[s], len(s)
    top, r = t < 0, g.random(n) ** .7
    body = thick * (1 - .55 * np.clip(t, 0, 1)) * r
    down = np.where(top, g.uniform(-.1, .7, n), -g.uniform(.25, 1.3, n) * (1 - rise) + rise * g.uniform(-.5, .9, n) * np.clip(t * 1.5, .3, 1))
    E = unit(np.column_stack([g.normal(0, .62, n), np.where(top, -g.uniform(.1, 1.1, n), -g.uniform(.1, .75, n) * (.35 if flat else 1)), down]))
    l = size * z * g.uniform(.75, 1.25, n)
    B = P + N * (body + .006)[:, None] - E * (l * .42)[:, None]
    B[:, 1] = np.where(B[:, 2] < -.01, np.minimum(B[:, 1], -.004), B[:, 1])                # not into the wall
    col = tint * (1.38 * g.uniform(.72, 1.18, n) * (.46 + .54 * r))[:, None] * g.uniform(.94, 1.06, (n, 3)) * np.where((t > .75)[:, None], [1.16, 1.12, .92], 1)
    w = g.integers(0, len(twigs), n)
    F = unit(N + [0, 0, .3] + g.normal(0, .3, (n, 3)))
    for i, name in enumerate(twigs):
        c = np.flatnonzero(w == i)
        if len(c):
            cards(k, name, B[c], E[c], F[c], l[c], np.clip(col[c], 0, 1.25), 2 if k.lod == 0 and not flat else 1, .16 if not flat else .06)
    return P + N * (body + .02)[:, None], N, t


def runners(k, W, L, m, r=.006, mat=OLD):
    """stems that come over the edge and hang down"""
    g = np.random.default_rng((k.seed, 8))
    for x in np.linspace(-.42, .42, m) * W + g.uniform(-.06, .06, m):
        l = float(L(x)[0]) * g.uniform(.5, .85)
        k.tube(spline([(x + g.uniform(-.1, .1), .20, .02), (x, .03, .035), (x + g.uniform(-.03, .03), -.022, -.03), (x + g.uniform(-.08, .08), -.02, -l * .5), (x + g.uniform(-.12, .12), -.028, -l)], 4), np.linspace(r, r * .35, 17), mat, 5, detail=True)


@kind("hanging_ivy", 5, EDGE, "greens", scale=(.9, 1.12), budget=8000, grown=True, mount=(0, 0))
def hanging_ivy(k):
    """ivy or periwinkle that has run over the edge of a retaining wall and hangs down before it"""
    k.wall = False
    W, d, sp, t = k.each([(1.5, .75, "ivy", "#b4c29c"), (1.9, 1.15, "ivy", "#a2b48a"), (1.2, .45, "ivy", "#bcc08c"), (1.6, .62, "vinca", "#b8cc94"), (2.2, .85, "ivy", "#acbc90")])
    L = fall(k, W, d)
    P, N, _ = leaves(k, sp, W, d, k.each([.22, .28, .2, .3, .24]), L, .06, t, 1000, .95)
    runners(k, W, L, 4, .004)
    if sp == "vinca":
        g = np.random.default_rng((k.seed, 6))
        i = g.integers(0, len(P), 34 if k.lod else 40)
        blooms(k, P[i] + N[i] * .015, N[i] + g.normal(0, .3, (len(i), 3)), .019, 5, ("#7a78d8", "#8f8ce6"), cup=.1, wide=1.1, share=.7, eye="#e8e6f4", eye_r=.16)


@kind("hanging_bloom", 8, EDGE, "flowers", scale=(.9, 1.12), budget=8200, grown=True, mount=(0, 0))
def hanging_bloom(k):
    """a cascade in flower over the edge of a wall: magenta and coral bougainvillea, star jasmine, white potato vine, nasturtiums, trumpet vine"""
    k.wall = False
    sp, W, d, back = k.each([("bougainvillea", 1.7, 1.15, .34), ("nasturtium", 1.3, .55, .3), ("jasmine", 1.4, .75, .26), ("coral", 1.4, .85, .3), ("nasturtium", 2.0, .95, .36), ("potato", 1.6, .9, .3), ("bougainvillea", 2.3, .75, .4), ("trumpet", 1.5, 1.0, .3)])
    g, L = np.random.default_rng((k.seed, 6)), fall(k, W, d, .5)
    if sp == "nasturtium":
        P, t, N = curtain(k, W, d, back, k.each([250, 250, 0, 0, 430]) or 300, L)
        n = len(P)
        C = P + N * (.03 + .07 * g.random(n) * (1 - .5 * np.clip(t, 0, 1)))[:, None]
        q = inner(P, t, W, 7 if k.lod < 2 else 10)
        shell(k, "mat_leaf_4", [(P[i] + N[i] * .01, N[i], .1) for i in q], .17 if not k.lod else .28, "#8fae5c", .2, -.03, .3, up=(0, 0, 1), n_=1)
        discs(k, C, N * .8 + [0, 0, .75] + g.normal(0, .32, (n, 3)), .041, ("#6f9240", "#809f4c", "#5c8238", "#8fa85a"), "#b8c890", seed=5, share=.40)
        runners(k, W, L, 6, .0028, GREEN)
        i = g.integers(0, n, 30 if d < .7 else 44)
        blooms(k, C[i] + N[i] * .035 + g.normal(0, .012, (len(i), 3)), N[i] + [0, 0, .25] + g.normal(0, .35, (len(i), 3)), .028, 5, ("#e8641c", "#f0b428", "#d8481c") if k.n == 1 else ("#f0b428", "#e8641c", "#c83a1c", "#f0c838"), cup=.55, wide=.95, seed=6, share=.75, eye="#7a2414", eye_r=.25)
        return
    far = (1, 2.2, 3.2)[k.lod]
    P, N, t = leaves(k, "bougainvillea" if sp == "coral" else sp, W, d, back, L, .13, None, 640 if sp in ("bougainvillea", "coral") else 740)
    runners(k, W, L, 5, .009)
    if sp in ("bougainvillea", "coral"):
        for i in range(k.each([900, 0, 0, 760, 0, 0, 960, 0]) // (1, 8, 19)[k.lod]):
            j = g.integers(0, len(P))
            sprig(k, "bract_0" if sp != "coral" else "bract_1", P[j] + N[j] * g.uniform(0, .04) + g.normal(0, .04, 3), unit(N[j] + g.normal(0, .5, 3) - [0, 0, .3 * (t[j] > 0)]), g.uniform(.075, .125) * far * (1, 1.2, 1.2)[k.lod], unit(N[j] + [0, -.2, .5] + g.normal(0, .3, 3)), .35, .2, np.clip(g.uniform(.65, 1.15) * np.ones(3), 0, 1.2),
                  2 if k.lod < 2 else 1, rough=.7)
        return
    r, c, cup, wide, eye, m = {"jasmine": (.012, ("#f4f2ea", "#ece8e0"), .05, .7, "#e8e0b0", 230), "trumpet": (.034, ("#d8381c", "#e8562c"), .5, .8, "#f0a83a", 70), "potato": (.017, ("#f0eef2", "#e4e0ec"), .05, .8, "#e8c83a", 190)}[sp]
    i = np.repeat(g.integers(0, len(P), m // 4), 4)
    blooms(k, P[i] + N[i] * .025 + g.normal(0, .032, (len(i), 3)), N[i] + g.normal(0, .35, (len(i), 3)), r, 5, c, cup=cup, wide=wide, seed=5, share=.4, eye=eye, eye_r=.22)


@kind("hanging_rosemary", 4, EDGE, "greens", scale=(.88, 1.12), budget=8200, grown=True, mount=(0, 0))
def hanging_rosemary(k):
    """creeping rosemary: grey green ropes over the edge, their ends turned up again, small blue flowers"""
    k.wall = False
    W, d, back, fl = k.each([(1.3, .60, .34, 90), (1.8, .95, .4, 60), (1.0, .38, .28, 130), (2.2, .65, .4, 100)])
    g, L = np.random.default_rng((k.seed, 6)), fall(k, W, d, .6)
    P, t, N = curtain(k, W, d, back, int(min(1100, 700 * W * (back + .62 * d))), L)
    n = len(P)
    q = inner(P, t, W, 7 if k.lod < 2 else 11)
    shell(k, "mat_leaf_4", [(P[i] + N[i] * .012, N[i], .1) for i in q], .17 if not k.lod else .28, "#8a9a80", .22, -.03, .32, up=(0, 0, 1), n_=1)
    s, z = few(k, g, n, .24) if k.lod else (np.arange(n), 1)
    P, t, N, n = P[s], t[s], N[s], len(s)
    r = g.random(n)
    turn = np.clip(t, 0, 1) ** 2
    E = unit(np.column_stack([g.normal(0, .45, n), -.25 - .6 * r, np.where(t < 0, g.uniform(.1, .9, n), -.9 + turn * 1.5 * r + g.normal(0, .25, n))]))
    l = g.uniform(.09, .16, n) * z
    col = lin("#b3c0a2") * (g.uniform(.8, 1.25, n) * (.55 + .5 * r))[:, None] * g.uniform(.95, 1.05, (n, 3))
    B = P + N * (.012 + .07 * r * (1 - .5 * np.clip(t, 0, 1)))[:, None] - E * (l * .4)[:, None]
    B[:, 1] = np.where(B[:, 2] < -.01, np.minimum(B[:, 1], -.004), B[:, 1])
    w = g.integers(0, 2, n)
    F = unit(N + g.normal(0, .5, (n, 3)))
    for i in range(2):
        c = np.flatnonzero(w == i)
        cards(k, f"twig_olive_{i}", B[c], E[c], F[c], l[c], np.clip(col[c], 0, 1.2), 2 if not k.lod else 1, .02)
    runners(k, W, L, 6, .006)
    i = g.integers(0, n, fl)
    blooms(k, B[i] + E[i] * (l[i] * g.uniform(.4, .95, fl))[:, None] + N[i] * .012, N[i] + g.normal(0, .4, (fl, 3)), .0085, 4, ("#8a9ae0", "#a8b2ec", "#7484d0"), cup=.3, wide=1.0, seed=4, share=.5)


@kind("hanging_iceplant", 4, EDGE, "flowers", scale=(.88, 1.12), budget=8200, grown=True, mount=(0, 0))
def hanging_iceplant(k):
    """ice plant over a wall: a thick mat of fat fingers, red where it is dry, with flowers of a hundred rays"""
    k.wall = False
    W, d, back, f, c = k.each([(1.2, .42, .3, 14, ("#c83a9a", "#d84fa8")), (1.7, .75, .36, 24, ("#d8c43a", "#e8d458")), (1.5, .55, .3, 60, ("#b82a8a", "#d84fa8", "#c83a9a")), (.9, .3, .26, 5, ("#e06ab0",))])
    g, L = np.random.default_rng((k.seed, 6)), fall(k, W, d, .45)
    P, t, N = curtain(k, W, d, back, int(min(1280, 1750 * W * (back + .62 * d))), L)
    n = len(P)
    q = inner(P, t, W, 9 if k.lod < 2 else 12)
    shell(k, "mat_leaf_4", [(P[i] + N[i] * .010, N[i], .1) for i in q], .17 if not k.lod else .27, "#8fa066", .2, -.03, .5, up=(0, 0, 1), n_=1)
    D = N * g.uniform(.4, 1.1, n)[:, None] + g.normal(0, .55, (n, 3)) + np.column_stack([0 * t, 0 * t, np.where(t > 0, -.45, .1)])
    fol(k, P + N * (.008 + .03 * g.random(n))[:, None], D, .078, .13, ("#6f9a4a", "#7faa58", "#8a9a4a", "#5f8a42", "#7f9a50", "#9a7444") if k.n != 1 else ("#7f9a52", "#93a05a", "#6f8a48"), curl=-.25, fold=.7, shape=lambda s: np.interp(s, [0, 1], [1, .45]), nt=1, seed=3, share=.21)
    i = g.integers(0, n, f)
    blooms(k, P[i] + N[i] * .07, N[i] + [0, 0, .3] + g.normal(0, .2, (f, 3)), .030 if k.n != 2 else .02, 18 if f < 30 else 12, c, cup=.15, wide=.8, seed=4, share=1, eye="#f0e08a", eye_r=.24)


@kind("daisy_tuft", 5, EDGE, "flowers", scale=(.75, 1.25), budget=7000, grown=True)
def daisy_tuft(k):
    """Santa Barbara daisy, which sows itself into every joint of these walls and steps: a loose cloud of small white daisies that turn pink"""
    R, h, m, c = k.each([(.26, .16, 110, ("#f2f0ea", "#ecdfe2", "#e6b8c8")), (.36, .20, 170, ("#f2f0ea", "#f2f0ea", "#e8c4d0")), (.18, .12, 44, ("#f2f0ea", "#e2a8bc")), (.30, .14, 90, ("#f2f0ea",)), (.42, .17, 160, ("#f2f0ea", "#eccfd8", "#d89ab2"))])
    g, el = np.random.default_rng((k.seed, 6)), k.each([.8, .6, 1, .7, .55])
    n = int(min(1050, 1050 * (R / .36) ** 1.2))
    a, q = g.uniform(0, TAU, n), np.sqrt(g.random(n))
    dome = lambda s: h * (1 - s ** 2.4)  # noqa: E731
    P = np.column_stack([np.cos(a) * q * R, np.sin(a) * q * R * el, dome(q) * g.uniform(.1, .92, n)])
    D = np.column_stack([np.cos(a) * q, np.sin(a) * q, .9 - .3 * q]) + g.normal(0, .35, (n, 3))
    fol(k, P, D, .044, .13, ("#6f8c46", "#829a54", "#5f7c3c"), curl=.2, fold=.2, shape=FLAKE, nt=1, seed=3, share=.2)
    shell(k, "mat_leaf_4", [((R * .8 * math.cos(t) * q, R * .8 * el * math.sin(t) * q, h * .12 + h * .3 * (1 - q)), (math.cos(t) * q * .4, math.sin(t) * q * .4, 1), .2) for t, q in zip(np.arange(9) * 2.4, .7 * np.sqrt(np.arange(9) / 9))], R * .5, "#7f9a5a", .2, -.1, .35, n_=1)
    b, w = np.arange(m) * 2.39996 + .3, np.sqrt((np.arange(m) + .5) / m) * 1.04
    C = np.column_stack([np.cos(b) * w * R, np.sin(b) * w * R * el, dome(np.minimum(w, .97)) + g.uniform(.01, .05, m)])
    N = np.column_stack([.55 * np.cos(b) * w, .55 * np.sin(b) * w, np.ones(m)]) + g.normal(0, .25, (m, 3))
    if not k.lod:
        for i in range(0, m, 2):
            k.tube([C[i] * [.8, .8, .15], C[i] - [0, 0, .003]], .0011, GREEN, 3, detail=True)
    blooms(k, C, N, .0115, 9, c, cup=.12, wide=.75, seed=4, share=.6, eye="#d8b83a", eye_r=.36)


def liver(k, x, z, w, l, n, seed):
    """the small green that lives where water runs down a wall: pennywort and liverwort in a streak from x, z down, l long"""
    g = np.random.default_rng((k.seed, seed))
    t = g.random(n) ** 1.3
    P = np.column_stack([x + g.normal(0, 1, n) * w * (.75 - .45 * t), -.004 - .010 * g.random(n) * (1 - t), z - l * t])
    discs(k, P, np.column_stack([g.normal(0, .35, n), -np.ones(n), .35 + g.normal(0, .35, n)]), .0085, ("#4f6a2c", "#5f7a34", "#43592a", "#6a8238"), "#6f8a44", seed=seed, share=.45)


@kind("wall_fern", 4, EDGE, "greens", scale=(.7, 1.25), budget=5500, grown=True, mount=(.2, 1.6))
def wall_fern(k):
    """what finds a joint or a weep hole in an old wall: small ferns, ivy-leaved toadflax, a cushion of moss under them"""
    g = np.random.default_rng((k.seed, 6))
    n, L, t = k.each([(15, .20, ("#7f9a4e", "#6c8a42")), (9, .15, ("#8aa456", "#7a9648")), (22, .24, ("#6f8f46", "#5f8040")), (0, .0, ())])
    if not n:
        liver(k, 0, .02, .02, .04, 40, 77)
    for i in range(n):                                                                    # maidenhair spleenwort: a black rib and small round leaves in two rows
        a = math.pi * (i + .5) / n + g.normal(0, .12)
        l = L * g.uniform(.65, 1.1)
        A = np.array([math.cos(a) * .8, -.75, math.sin(a) * 1.0 - .15])
        Q = spline([(0, -.012, 0), A * l * .5, A * l * .8 - [0, 0, .06 * l], A * l - [0, .0, .30 * l]], 5)
        k.tube(Q, .0012, Mat("straw", "#2c211a", .6, wear=0, dirt=0), 3, detail=True)
        m = (17 if n < 20 else 12, 8, 4)[k.lod]
        s = np.linspace(.14, .98, m)
        B = np.column_stack([np.interp(s, np.linspace(0, 1, len(Q)), Q[:, j]) for j in range(3)])
        T = unit(np.gradient(B, axis=0))
        S = unit(np.cross(T, [0, -.7, .7]))
        w = (L * .105 * np.sin(np.clip(s, .1, 1) * 2.6 + .35) + .007) * (1, 1.3, 1.5)[k.lod]
        for e in (-1, 1):
            fol(k, B, S * e + T * .35, w * 1.1, .23, t, up=(0, -.7, .7), curl=.2, fold=.12, nt=2, seed=10 + i * 2 + (e > 0), share=1 if k.lod == 0 else .69)
    if not n:                                                                             # toadflax: a mat that hangs, tiny lilac flowers
        m, E = 190, g.normal(0, .075, 13)                                                  # along threads out of one joint, every leaf on a stalk of its own
        Q = [spline([(0, -.008, .03), (x * .55, -.030, .035 + g.uniform(-.02, .03)), (x, -.040, -.07), (x * 1.25, -.028, -.30 * math.exp(-(x / .11) ** 2) - g.uniform(.02, .08))], 8) for x in E]
        for q in Q:
            k.tube(q, .0009, GREEN, 3, detail=True)
        a, b = g.integers(0, len(Q), m), g.random(m) ** .8
        P = np.array([Q[i][int(u * (len(Q[i]) - 1))] for i, u in zip(a, b)]) + np.column_stack([g.normal(0, .011, m), -g.uniform(0, .016, m), g.normal(0, .010, m)])
        discs(k, P, np.column_stack([g.normal(0, .3, m), -np.ones(m), .4 + g.normal(0, .3, m)]), .0125, ("#7f9a52", "#8fa85c", "#6a8a44"), "#a8bc7c", seed=5, share=.45)
        i = g.integers(0, m, 26)
        blooms(k, P[i] + [0, -.012, 0], np.column_stack([g.normal(0, .4, 26), -np.ones(26), .3 + 0 * i]), .006, 4, ("#b8a4d8", "#cabcE4"), cup=.3, wide=1, seed=4, share=.5, eye="#f0e8c0")


PVC, CLAY = Mat("plastic", "#d9d7d0", .5, wear=.3, dirt=.6, dust=.3), Mat("terracotta", "#a4603f", .9, wear=.3, dirt=.5)
VOID = Mat("rubber", "#0b0b0a", .95, wear=0, dirt=0)


def stub(k, x, z, r, out, mat, t=.004, cut=0.0):
    """the end of a pipe that sticks out of the wall; cut: its mouth is sawn at a slant"""
    s = max(8, 18 // (1 + k.lod))
    a = np.arange(s) / s * TAU
    ring = lambda q, y: np.column_stack([x + q * np.cos(a), y - cut * np.sin(a) * q if y < 0 else 0 * a + y, z + q * np.sin(a)])  # noqa: E731
    k.loft([ring(r, .002), ring(r, -out), ring(r - t, -out), ring(r - t, -.012)], mat, caps=(False, False), solid=False)
    k.loft([ring(r - t, -.0125), ring((r - t) * .02, -.0122)], VOID, caps=(False, False), solid=False)


@kind("weep_pipes", 6, EDGE, "wall", scale=(1, 1), budget=2600, mount=(.10, .30))
def weep_pipes(k):
    """where the water behind a retaining wall comes out: rows of pipes low in its face, plastic, clay, iron; under some of them it has turned green"""
    n, gap, r, out, m = k.each([(3, .9, .030, .035, PVC), (2, 1.3, .052, .05, CLAY), (1, 1, .055, .09, PVC), (4, .62, .021, .02, Mat("rust", "#7a4a30", .85, wear=.4, dirt=.4)), (1, 1, .08, .12, Mat("galv", "#8f9292", .6, wear=.6, dirt=.6)), (3, .75, .036, .03, Mat("plastic", "#2c2d2e", .5, wear=.3, dirt=.6))])
    for i in range(n):
        x = (i - (n - 1) / 2) * gap + k.u(-.02, .02)
        z = k.u(-.008, .008)
        stub(k, x, z, r, out, m, .006 if m is CLAY else .003, .25 if k.n == 2 else 0)
        if i % 2 == 0:
            liver(k, x, z - r * .8, r * .7, .17, 70, 40 + i)


@kind("terrace_rail", 6, EDGE, "fence", scale=(1, 1), budget=5200)
def terrace_rail(k):
    """2 m pieces that tile along x, on top of a wall that one could fall off: galvanised pipe, black bars, cedar boards, white pickets, steel cables with a wooden cap, welded mesh in a frame"""
    L, H = 2.0, 1.07
    tall = lambda x, w, m, h=H, b=.003: k.box((x, 0, h / 2), (w, w, h), m, b, (1, 1, 3), grain=2)  # noqa: E731
    along = lambda z, w, h, m, y=0, b=.002: k.box((0, y, z), (L - .001, w, h), m, b, (4, 1, 1), grain=0)  # noqa: E731
    foot = lambda x, m, w=.12: (k.box((x, 0, .005), (w, w * .8, .010), m, .002), [k.lathe(fillet([(0, 0), (.009, 0), (.009, .008), (0, .010)], .002), m, 6, c=(x + a * w * .36, b * w * .27, .010), detail=True) for a in (-1, 1) for b in (-1, 1)])  # noqa: E731
    if k.n == 0:
        m = Mat("galv", "#9da1a1", .5, .8, wear=.4, dirt=.5)
        for x in (-.5, .5):
            k.tube([(x, 0, 0), (x, 0, H - .02)], .024, m, 14)
            foot(x, m)
            for z in (H * .52, H - .02):
                k.lathe(fillet([(.0, -.035), (.030, -.035), (.030, .035), (0, .035)], .004), m, 14, c=(x, 0, z), detail=True)
        for z in (H * .52, H - .02):
            k.tube([(-L / 2 + .0005, 0, z), (L / 2 - .0005, 0, z)], .021, m, 14, caps=False)
    elif k.n == 1:
        m = Mat("paint", "#1f2224", .45, .3, wear=.5, dirt=.5)
        for x in (-.5, .5):
            tall(x, .045, m)
            foot(x, m)
        along(.09, .035, .030, m), along(H - .015, .055, .030, m, b=.004), along(H - .16, .022, .022, m)
        for i in range(18):
            x = -L / 2 + (i + .5) * L / 18
            if min(abs(x - .5), abs(x + .5)) > .04:
                k.box((x, 0, (H + .07) / 2), (.016, .016, H - .09), m, .0008, grain=2)
    elif k.n == 2:
        m, p = Mat("wood_finish", "#a8764c", .7, wear=.3, dirt=.45, var=.08), Mat("paint", "#26282a", .5, .3, wear=.4, dirt=.4)
        for x in (-.5, .5):
            tall(x, .05, p)
            foot(x, p)
        for i in range(7):
            k.box((0, -.034, .11 + i * .142), (L - .004, .019, .128), m.but(tint=m.tint * k.u(.82, 1.12)), .002, (5, 1, 1), grain=0)
        along(H + .012, .10, .024, m)
    elif k.n == 3:
        m = Mat("wood_paint", "#e8e5da", .6, wear=.8, dirt=.6, var=.03, fade=.1)
        for x in (-.5, .5):
            tall(x, .09, m, H + .06, .006)
            k.box((x, 0, H + .075), (.115, .115, .025), m, .006)
            k.pillow((x, 0, H + .105), (.075, .075, .05), m, .03, (5, 5, 3))
        along(.12, .04, .07, m), along(H - .06, .04, .06, m), along(H - .022, .095, .026, m, b=.005)
        for i in range(16):
            x = -L / 2 + (i + .5) * L / 16
            if min(abs(x - .5), abs(x + .5)) > .055:
                k.box((x, 0, (H + .06) / 2), (.034, .034, H - .24), m, .002, grain=2)
    elif k.n == 4:
        s, w = Mat("galv", "#b9bcbd", .32, .9, wear=.1, dirt=.3), Mat("wood_finish", "#8f5f3c", .55, wear=.3, dirt=.35, var=.06)
        for x in (-.5, .5):
            tall(x, .042, s)
            foot(x, s, .10)
        along(H + .015, .11, .034, w, b=.006)
        for i in range(9):
            z = .10 + i * .105
            k.tube([(-L / 2 + .0005, 0, z), (L / 2 - .0005, 0, z)], .003, s, 5, caps=False)
            for x in (-.5, .5):
                k.lathe(fillet([(0, -.026), (.007, -.026), (.007, .026), (0, .026)], .002), s, 6, c=(x, 0, z), detail=True)
    else:
        m, s = Mat("wood", "#8a6a4a", .85, wear=.3, dirt=.5, var=.08), Mat("galv", "#a3a7a6", .5, .7, wear=.3, dirt=.4)
        for x in (-.5, .5):
            tall(x, .088, m, H, .005)
        along(.10, .038, .088, m), along(H - .05, .038, .088, m), along(H + .017, .14, .034, m, b=.004)
        for i in range(20):
            x = -L / 2 + (i + .5) * L / 20
            if min(abs(x - .5), abs(x + .5)) > .045:
                k.tube([(x, .0, .14), (x, .0, H - .09)], .0026, s, 4, caps=False)
        for i in range(8):
            z = .19 + i * .10
            k.tube([(-L / 2 + .0005, .005, z), (L / 2 - .0005, .005, z)], .0026, s, 4, caps=False)


ALU = Mat("galv", "#b4b7b8", .42, .85, wear=.4, dirt=.4)


@kind("hung_ladder", 4, EDGE, "yard", scale=(1, 1), budget=5200, mount=(.95, 1.35))
def hung_ladder(k):
    """a ladder that lives on two hooks along the wall behind the house: aluminium in two parts, orange fibreglass, an old wooden one with a rope over it"""
    L, w, two, m, r = k.each([(3.4, .42, True, ALU, ALU), (2.9, .40, True, Mat("plastic", "#d8701c", .5, wear=.7, dirt=.5), ALU), (2.4, .36, False, Mat("wood_grey", "#a08a68", .9, wear=.4, dirt=.5), Mat("wood_grey", "#ae9874", .85, wear=.6, dirt=.4)), (2.1, .38, False, ALU, ALU)])
    wood = k.n == 2
    y = [-.075, -.145] if two else [-.075]
    for j, a in enumerate(y):
        b, x0 = w - .05 * j, .10 * j
        for z in (-b, 0):                                                                 # the stiles; it hangs from the upper one
            z = z - .025 * j
            if wood:
                k.box((x0, a, z), (L, .032, .058), m, .004, (6, 1, 1), grain=0)
            else:                                                                         # a channel
                k.box((x0, a, z), (L, .0035, .066), m, .0008, (6, 1, 1), grain=0)
                for e in (-1, 1):
                    k.box((x0, a - .012, z + e * .0315), (L, .026, .003), m, .0006, (6, 1, 1), grain=0)
        n = int(L / .305)
        for i in range(n):
            x = x0 + (i - (n - 1) / 2) * .305
            k.tube([(x, a - .010, -b - .025 * j), (x, a - .010, -.025 * j)], .0165 if not wood else .015, r, 9 if not wood else 8, flat=.85 if not wood else 1)
        if not wood:
            for z in (-b - .025 * j, -.025 * j):
                k.pillow((x0 - L / 2 - .02, a - .008, z), (.055, .035, .075), Mat("rubber", "#232322", .9, wear=.2, dirt=.5), .012, (3, 3, 3))
    hook = Mat("paint", "#30332f", .5, .5, wear=.5, dirt=.4) if not wood else Mat("rust", "#6f4630", .85, wear=.4)
    for x in (-L * .3, L * .3):
        k.box((x, -.004, .0), (.045, .008, .16), hook, .001)
        k.tube(spline([(x, -.008, -.045), (x, -.06, -.047), (x, min(y) - .045, -.040), (x, min(y) - .055, .02)], 5), .008, hook, 8)
    if wood or k.n == 0:                                                                  # a rope wound up over its end
        rope, g = Mat("canvas", "#c9b48a" if wood else "#3f6fae", .9, wear=.1, dirt=.4), np.random.default_rng(k.seed)
        for i in range(5):
            a = np.linspace(0, TAU, 19)[:-1]
            rr, c = .13 + g.uniform(-.012, .012), L * .22 + g.uniform(-.02, .02)
            k.tube(np.column_stack([c + rr * .62 * np.cos(a), min(y) - .045 - .012 * i + .004 * np.sin(2 * a), -.13 + rr * 1.1 * np.sin(a)]), .006, rope, 6, closed=True)


@kind("garden_tools", 4, EDGE, "yard", scale=(1, 1), budget=7000, mount=(1.45, 1.6))
def garden_tools(k):
    """a board with pegs and on it what a garden needs: spade, rakes, hoe, fork, broom, shears"""
    g = np.random.default_rng((k.seed, 6))
    row = k.each([("spade", "rake", "hoe", "broom"), ("leaf rake", "fork", "spade"), ("broom", "hoe", "leaf rake", "fork", "rake"), ("shears", "spade", "fork")])
    n = len(row)
    W = .24 * n + .16
    k.box((0, -.011, 0), (W, .022, .09), Mat("wood", "#8f7350", .85, wear=.4, dirt=.4), .003, (4, 1, 1), grain=0)
    steel, iron = Mat("steel", "#8d8f8e", .5, .8, wear=.8, dirt=.6), Mat("rust", "#6a4a38", .8, .3, wear=.6, dirt=.5)
    for i, what in enumerate(row):
        x = (i - (n - 1) / 2) * .24
        ash = Mat("wood_finish", ("#b58f5c", "#a17a4a", "#c2a06a", "#8a3a2a", "#3f6a4a")[g.integers(0, 5)], .6, wear=.5, dirt=.4)
        for e in (-.024, .024):                                                           # two pegs hold each
            k.tube([(x + e, -.02, .012), (x + e, -.085, .020)], .006, Mat("wood", "#a58a62", .8, wear=.3), 7)
        L, tilt = g.uniform(1.12, 1.26) if what != "shears" else 0, g.normal(0, 1.2)
        with k.at(x, -.058, .02, ry=tilt):
            if what in ("spade", "fork"):                                                 # hangs from its handle, the blade below
                h = .72
                k.tube([(0, 0, -.02), (0, 0, -h)], .0145, ash, 10)
                k.tube([(-.055, 0, .055), (.055, 0, .055)], .013, ash, 9)
                for e in (-1, 1):
                    k.tube(spline([(e * .05, 0, .055), (e * .042, 0, .02), (0, 0, -.045)], 4), .007, iron, 6)
                k.lathe([(0, -h - .06), (.013, -h - .06), (.019, -h + .10), (.0165, -h + .14)], iron, 10)
                if what == "spade":
                    f = lambda u, v: np.column_stack([(u - .5) * .185 * (1 - .10 * v), -.004 - .020 * (4 * (u - .5) ** 2) + .012 * v, -h - .05 - .27 * v - .02 * (1 - 4 * (u - .5) ** 2) * v])  # noqa: E731
                    k.grid(f, 6, 5, steel, thick=.0025, solid=True)
                    for e in (-1, 1):
                        k.box((e * .06, -.006, -h - .05), (.07, .022, .003), steel, .0008)
                else:
                    k.box((0, 0, -h - .06), (.17, .016, .018), iron, .003)
                    for q in np.linspace(-.078, .078, 4):
                        k.tube(spline([(q, 0, -h - .06), (q, -.004, -h - .19), (q, .012, -h - .33)], 4), np.linspace(.0055, .0022, 9), iron, 6)
            elif what == "shears":
                for e in (-1, 1):
                    k.tube(spline([(e * .075, 0, .03), (e * .055, 0, -.10), (e * .012, 0, -.21)], 5), .011, Mat("rubber", "#b5402a", .7, wear=.4, dirt=.4), 8)
                    with k.at(0, e * .003, -.22, ry=e * -4):
                        k.box((e * .006, 0, -.14), (.024, .0032, .28), steel, .0006, taper=.5)
            else:                                                                         # its head is above and rests on the pegs
                k.tube([(0, 0, .05), (0, 0, -L)], .0125, ash, 10)
                if what == "rake":
                    k.box((0, 0, .055), (.36, .016, .014), iron, .003)
                    for q in np.linspace(-.17, .17, 13):
                        k.tube([(q, 0, .055), (q, -.012, .055), (q, -.075, .045)], [.004, .0035, .0018], iron, 5)
                elif what == "hoe":
                    k.tube(spline([(0, 0, .04), (0, -.004, .10), (0, -.05, .125)], 5), .007, iron, 7)
                    k.box((0, -.10, .10), (.155, .0035, .10), steel, .0008)
                elif what == "leaf rake":
                    c = Mat("wood_finish", "#c8a468", .7, wear=.3, dirt=.4) if k.n else Mat("plastic", "#3f8a4a", .5, wear=.4, dirt=.4)
                    m = 17
                    for a in np.linspace(-.62, .62, m):
                        d = np.array([math.sin(a), 0, math.cos(a)])
                        k.tube(spline([(0, 0, .03), d * .16 + [0, 0, .03], d * .36 + [0, -.004, .03], d * .40 + [0, -.045, .02]], 3), .0030, c, 4, flat=.6)
                    k.box((0, -.002, .17), (.19, .010, .012), c, .002)
                    k.box((0, -.002, .27), (.31, .010, .012), c, .002)
                else:
                    k.box((0, 0, .06), (.30, .05, .035), Mat("wood", "#a5794a", .8, wear=.4, dirt=.4), .006, grain=0)
                    b = Mat("straw", ("#b8923e", "#3a3a3a")[k.n == 2], .9, wear=0, dirt=.3)
                    k.box((0, 0, .115), (.30, .055, .078), b, .006, (8, 2, 3), grain=2, taper=1.12)


@kind("wall_pots", 6, EDGE, "plants", scale=(.95, 1.08), budget=8300, grown=True, mount=(1.0, 1.5))
def wall_pots(k):
    """pots in iron rings on a garden wall: geraniums, succulents, blue and white ones, herbs in tins"""
    g = np.random.default_rng((k.seed, 6))
    ring = Mat("paint", "#26292a", .5, .5, wear=.4, dirt=.4)
    P = k.each([[(-.42, 0), (0, 0), (.42, 0)], [(-.2, .24), (.2, .24), (-.2, -.16), (.2, -.16)], [(-.36, .16), (0, .26), (.36, .16), (-.18, -.16), (.18, -.16)], [(-.3, 0), (0, 0), (.3, 0)], [(-.55, .1), (-.2, -.08), (.18, .12), (.55, -.05)], [(0, 0)]])
    for i, (x, z) in enumerate(P):
        r, h = (.075, .13) if k.n != 5 else (.12, .19)
        if k.n in (3, 4):                                                                 # tins
            c = g.choice(["#c8342c", "#2a78b8", "#d9a441", "#4f9a48", "#e6e2d6"])
            pot = Mat("paint", c, .45, .2, wear=.7, dirt=.4)
            r, h = .058, .125
            prof = [(0, 0), (r, 0), (r + .0015, .004), (r, .012), (r, h * .33), (r + .0015, h * .36), (r, h * .39), (r, h * .63), (r + .0015, h * .66), (r, h * .69), (r, h), (r - .002, h), (r - .002, h - .02)]
        else:
            pot = CLAY.but(tint=CLAY.tint * g.uniform(.85, 1.2)) if k.n != 2 else Mat("ceramic", "#e6e6e0", .25, wear=.1, dirt=.3)
            prof = fillet([(0, 0), (r * .66, 0), (r * .92, h * .76), (r * 1.06, h * .77), (r * 1.10, h), (r * .98, h), (r * .94, h - .02)], .004)
        y = -(r * 1.12 + .02)
        k.lathe([(a, b + z) for a, b in prof], pot, 20, c=(x, y, 0))
        if k.n == 2:                                                                      # painted bands and a row of leaves
            blue = Mat("ceramic", "#23508a", .25, wear=.1, dirt=.3)
            for q, w in ((.12, .008), (.66, .008), (.90, .014)):
                a = np.interp(q * h, [0, h * .76, h * .77, h], [r * .66, r * .92, r * 1.06, r * 1.10])
                k.lathe([(a + .0012, z + q * h), (a + .0016 + (r * .26 / h) * w * .3, z + q * h + w)], blue, 20, c=(x, y, 0))
            for a in np.arange(9) / 9 * TAU:
                q = r * .80 + .0018
                with k.at(x + q * math.cos(a), y + q * math.sin(a), z + h * .40, rz=math.degrees(a) + 90):
                    k.box((0, 0, 0), (.013, .0012, .040), blue, .0002, detail=True)
        k.lathe([(0, z + h - .02), (r * .95, z + h - .02)], Mat("soil", "#2c2118", 1, wear=0), 12, c=(x, y, 0))
        t = np.arange(24) / 24 * TAU                                                      # its ring and the arm to the wall
        q = r * .97 if k.n not in (3, 4) else r + .003
        zr = z + (h * .72 if k.n not in (3, 4) else h * .62)
        k.tube(np.column_stack([x + (q + .004) * np.cos(t), y + (q + .004) * np.sin(t), 0 * t + zr]), .0035, ring, 5, closed=True)
        k.box((x, -.003, zr - .03), (.03, .006, .12), ring, .001)
        k.beam((x, -.004, zr), (x, y + q, zr), .016, .004, ring)
        k.tube(spline([(x, -.005, zr - .075), (x, y * .45, zr - .055), (x, y * .62, zr - .004)], 4), .003, ring, 5, detail=True)
        O = np.array([x, y, z + h - .015])
        kind_ = k.each([0, 1, 0, 2, 3, 4])
        if kind_ in (0, 4):                                                               # geraniums: round leaves, heads of small flowers
            m = (46 if k.n == 0 else 36) if kind_ == 0 else 120
            R = r * (2.0 if kind_ == 0 else 2.3)
            a, w = np.arange(m) * 2.39996, np.sqrt((np.arange(m) + .5) / m)
            C = O + np.column_stack([np.cos(a) * w * R, np.sin(a) * w * R, .06 + (.09 if kind_ == 0 else .14) * (1 - w ** 2) * g.uniform(.5, 1.1, m) - .05 * w ** 3])
            C[:, 1] = np.minimum(C[:, 1], -.02)
            discs(k, C, np.column_stack([np.cos(a) * w * .8, np.sin(a) * w * .8, np.ones(m)]) + g.normal(0, .2, (m, 3)), .030 if kind_ == 0 else .034, ("#6f8f46", "#7f9c50", "#5f8040"), "#8f9a5c", seed=20 + i, share=.5)
            c = [("#d0282c", "#e03a34"), ("#e87aa0", "#f094b4"), ("#f2ecec", "#ece4e6"), ("#d8481c", "#e8602c")][(k.seed + i) % 4 if k.n != 5 else 1]
            for j in range(4 if kind_ == 0 else 9):
                b, w = g.uniform(0, TAU), g.uniform(.2, .95)
                c0 = O + [math.cos(b) * w * R, min(math.sin(b) * w * R, -y - .03), .14 + .10 * (1 - w) + g.uniform(0, .04)]
                k.tube([O + [math.cos(b) * w * R * .3, math.sin(b) * w * R * .3, .02], c0], .0016, GREEN, 3, detail=True)
                d = unit(g.normal(0, 1, (17, 3)) + [0, 0, .7])
                blooms(k, c0 + d * [.028, .028, .020], d, .0135, 5, c, cup=.2, wide=1.0, seed=40 + 10 * i + j, share=.35, fine=False)
        elif kind_ == 1:                                                                  # rosettes and what trails over the rim
            for j in range(4):
                b, w = j * 1.7 + i, (.0 if j == 0 else .6) * r
                m, R = 30, (.048 if j == 0 else .032) * g.uniform(.85, 1.2)
                a, el = np.arange(m) * 2.39996, np.linspace(1.25, .15, m)
                c0 = O + [math.cos(b) * w, math.sin(b) * w, .008]
                D = np.column_stack([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
                fol(k, c0 + D * [.006, .006, 0], D, R, .26, [("#8fae9a", "#9dbca8"), ("#a8b87c", "#98ac6c"), ("#9a8aa0", "#8f8ea8")][(i + j) % 3], curl=-.25, fold=.3, nt=2, seed=20 + 5 * i + j, tip="#b86a5a" if (i + j) % 3 == 1 else None, share=.4)
            for b in np.linspace(3.5, 5.9, 6):                                           # string of pearls
                Q = spline([O + [math.cos(b) * r * .8, math.sin(b) * r * .8, .012], O + [math.cos(b) * r * 1.16, math.sin(b) * r * 1.16, .008], O + [math.cos(b) * r * 1.22, math.sin(b) * r * 1.22, -g.uniform(.10, .26)]], 9)
                S = Q[::1 if not k.lod else 3]
                fol(k, S, g.normal(0, 1, S.shape) + [0, -.4, -.3], .013, .42, ("#8fae78", "#7f9e68"), curl=-.2, fold=.5, nt=1, seed=60 + int(b * 9) + i, share=1 if k.lod == 0 else .69)
        else:                                                                             # herbs
            m = 150
            a, w = g.uniform(0, TAU, m), np.sqrt(g.random(m))
            h2 = (.17, .12, .20, .14)[i % 4]
            C = O + np.column_stack([np.cos(a) * w * r * 1.35, np.sin(a) * w * r * 1.35, h2 * g.random(m) * (1.05 - .6 * w ** 2)])
            fol(k, C, np.column_stack([np.cos(a) * (.3 + w), np.sin(a) * (.3 + w), .55 + g.normal(0, .3, m)]), (.030, .045, .022, .034)[i % 4], (.30, .16, .34, .26)[i % 4], (("#6f9a48", "#7fa856"), ("#8fa08a", "#a0ae98"), ("#5f8a3e", "#6f9a4a"), ("#7a5a78", "#6a7a4a"))[i % 4], shape=FLAKE, nt=1, seed=20 + i, share=.32)


@kind("yard_plaque", 9, EDGE, "ornament", scale=(.9, 1.15), budget=5000, mount=(1.3, 1.75))
def yard_plaque(k):
    """what people hang up outside: barn stars, a sun of clay, a school of ceramic fish, painted plates, butterflies of sheet metal, an old wagon wheel, a wreath, four tiles in a frame"""
    g = np.random.default_rng((k.seed, 6))

    def star(x, z, r, m, a0=90.0):
        for i in range(5):
            a, b, c = (math.radians(a0 + 72 * i + s) for s in (0, 36, -36))
            O, T = np.array([x, -.10 * r / .3, z]), np.array([x + r * math.cos(a), -.004, z + r * math.sin(a)])
            for q in (b, c):
                E = np.array([x + r * .40 * math.cos(q), -.004, z + r * .40 * math.sin(q)])
                F = [[0, 1, 2]] if q == c else [[0, 2, 1]]
                k.add([O, T, E], F, m.but(tint=m.tint * (1.0 if q == b else .93)), sharp=10, solid=False)

    def sheet(pts, x, z, m, y=-.012, t=.0022, rz=0.0, s_=1.0, tilt=0.0):
        with k.at(x, y, z, rx=90 + tilt, ry=0, s_=s_):
            c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
            k.prism([(a * c - b * s, a * s + b * c) for a, b in pts], 0, t, m, .0004 if t < .005 else .003, steps=2 if t >= .005 else 1)
    if k.n in (0, 1):
        star(0, 0, .30 if k.n == 0 else .22, Mat("rust", "#8a4a2c", .8, .3, wear=.7, dirt=.4) if k.n == 0 else Mat("paint", "#3f6a86", .55, .3, wear=.9, dirt=.5))
        if k.n == 1:
            star(.36, -.26, .13, Mat("paint", "#d8d2c0", .55, .3, wear=.9, dirt=.5), 100), star(-.30, -.30, .10, Mat("paint", "#a8382c", .55, .3, wear=.9, dirt=.5), 80)
    elif k.n == 2:                                                                        # sun
        m = CLAY.but(tint=lin("#c07a44"))
        for i in range(16):
            a = i / 16 * TAU
            l, w = (.30, .036) if i % 2 == 0 else (.24, .030)
            d, s = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
            P = [d * .13 + s * w - [0, .004, 0], d * .13 - s * w - [0, .004, 0], d * .13 - [0, .024, 0], d * l + s * (.02 if i % 2 else 0) - [0, .008, 0]]
            k.add(P, [[2, 0, 3], [1, 2, 3]], m, sharp=30, solid=False)
        with k.at(0, 0, 0, rx=90):
            k.lathe(fillet([(0, .052), (.07, .046), (.115, .030), (.135, .006), (.150, .012), (.158, 0)], .006), m, 30)
        face = m.but(tint=m.tint * .72)
        for e in (-1, 1):
            k.tube(spline([(e * .025, -.052, .022), (e * .05, -.050, .012), (e * .075, -.043, .024)], 4), .0035, face, 5)
            k.tube(spline([(e * .02, -.052, .045), (e * .05, -.050, .056), (e * .082, -.040, .044)], 4), .0045, m, 6)
        k.tube(spline([(0, -.052, .04), (0, -.064, .0), (0, -.060, -.018)], 4), [.006, .007, .008, .009, .010, .011, .012, .012, .009], m, 8)
        k.tube(spline([(-.045, -.046, -.045), (0, -.052, -.062), (.045, -.046, -.045)], 5), .0045, face, 5)
    elif k.n == 3:                                                                        # fish
        body = [(-.13, 0), (-.10, .035), (-.03, .058), (.04, .045), (.085, .015), (.13, .05), (.118, 0), (.13, -.05), (.085, -.015), (.04, -.045), (-.03, -.055), (-.10, -.035)]
        body = [tuple(q) for q in spline([*body, body[0]], 4)[:-1]]
        for i, (x, z, c) in enumerate(((-.34, .14, "#2f8a9a"), (0, .02, "#d8a33a"), (.32, .17, "#3a5fa8"), (.05, -.22, "#c8503a"), (-.30, -.16, "#7fb08a"))):
            m = Mat("ceramic", c, .2, wear=.05, dirt=.25)
            sheet(body, x, z, m, -.004, .016, g.uniform(-12, 12), g.uniform(.85, 1.15))
            with k.at(x - .085, -.0215, z + .012, rx=90):
                k.lathe([(.0085, 0), (.007, .003), (0, .0038)], Mat("ceramic", "#f0eee6", .2, wear=0), 8, detail=True)
    elif k.n == 4:                                                                        # plates
        for i, (x, z, r) in enumerate(((-.30, .06, .13), (.02, .15, .15), (.33, .04, .12), (-.12, -.20, .11), (.17, -.19, .13))):
            a, b, c = [("#23508a", "#e8b52a", "#c8502c"), ("#2f7a4a", "#e8b52a", "#23508a"), ("#c8502c", "#23508a", "#2f7a4a")][i % 3]
            white = Mat("ceramic", "#eeebe0", .2, wear=.05, dirt=.2)
            with k.at(x, -.004, z, rx=90 - 2):
                h = lambda q: .004 + .022 * max(0, q - .55) / .45  # noqa: E731
                k.lathe([(0, .004), (r * .55, .004), (r * .72, h(.72)), (r, h(1.0)), (r * 1.004, h(1.0) - .003), (r * .7, h(.72) - .005), (0, 0)], white, 32)
                for q0, q1, t in ((.92, 1.0, a), (.58, .63, a), (.0, .10, b)):
                    k.lathe([(r * q0, h(q0) + .0008), (r * q1, h(q1) + .0008)] if q0 else [(0, .0052), (r * q1, .0052)], Mat("ceramic", t, .2, wear=.05, dirt=.2), 32)
                for j in range(12):
                    w = TAU * j / 12 + i
                    for q, s, t in ((.775, .030, b if j % 2 else c), (.32, .030, a if j % 2 else c)):
                        if q < .5 and j % 2:
                            continue
                        with k.at(r * q * math.cos(w), r * q * math.sin(w), h(q) + .0012, rz=math.degrees(w)):
                            k.lathe([(0, 0), (s * r / .15 * .62, -.0002)], Mat("ceramic", t, .2, wear=.05, dirt=.2), 8, sy=.6, detail=True)
    elif k.n == 5:                                                                        # butterflies
        w1, w2 = [(0, .01), (.03, .09), (.10, .135), (.155, .12), (.15, .06), (.10, .02), (.01, 0)], [(0, 0), (.08, .0), (.12, -.04), (.10, -.10), (.055, -.115), (.02, -.06)]
        w1, w2 = ([tuple(q) for q in spline([*w, w[0]], 4)[:-1]] for w in (w1, w2))
        for i, (x, z, c, s) in enumerate(((-.30, -.10, "#d8782c", 1.0), (.10, .16, "#3a78b8", 1.25), (.38, -.16, "#b83a5a", .85))):
            m, d = Mat("paint", c, .4, .3, wear=.6, dirt=.4), Mat("paint", "#1f2022", .5, .3, wear=.4)
            for e in (-1, 1):
                for w in (w1, w2):
                    V = np.array([(e * a * math.cos(.45), -.02 - a * math.sin(.45), b) for a, b in w]) * s + [x, 0, z]
                    I = np.array([(e * (.012 + a * .76) * math.cos(.45), -.0215 - (.012 + a * .76) * math.sin(.45), .004 + b * .76) for a, b in w]) * s + [x, 0, z]
                    f = [[0, j, j + 1] for j in range(1, len(w) - 1)]
                    f = f if e > 0 else [q[::-1] for q in f]
                    k.add(V, f, d, sharp=20, solid=False), k.add(I, f, m, sharp=20, solid=False)
            k.tube([(x, -.022, z - .07 * s), (x, -.030, z), (x, -.024, z + .055 * s)], [.004, .009, .006], d, 8)
            for e in (-1, 1):
                k.tube(spline([(x, -.026, z + .05 * s), (x + e * .02 * s, -.04, z + .10 * s), (x + e * .045 * s, -.045, z + .13 * s)], 3), .0014, d, 4, detail=True)
    elif k.n == 6:                                                                        # an old wagon wheel
        w, i_ = Mat("wood_grey", "#8f7a5e", .95, wear=.4, dirt=.5, var=.12), Mat("rust", "#5a3d2e", .9, .3, wear=.5, dirt=.4)
        R, n, y = .46, 12, -.05
        with k.at(0, y, 0, rx=90):
            k.lathe([(R - .062, -.024), (R - .002, -.024), (R - .002, .024), (R - .062, .024), (R - .062, -.024)], w, 48)
            k.lathe([(R - .002, -.027), (R + .007, -.027), (R + .007, .027), (R - .002, .027), (R - .002, -.027)], i_, 48)
            k.lathe(fillet([(0, -.055), (.050, -.055), (.072, -.02), (.072, .02), (.050, .07), (0, .07)], .006), w, 18)
            for z in (-.052, .050):
                k.lathe([(.049, z), (.056, z), (.056, z + .014), (.049, z + .014)], i_, 18)
            k.lathe([(0, .078), (.026, .078), (.030, .069)], i_, 12)
        for j in range(n):
            a = (j + .5) / n * TAU
            d = np.array([math.cos(a), 0, math.sin(a)])
            k.tube([d * .066 + [0, y, 0], d * .16 + [0, y, 0], d * .30 + [0, y, 0], d * (R - .055) + [0, y, 0]], [.017, .015, .0125, .015], w.but(tint=w.tint * g.uniform(.85, 1.15)), 8)
        for e in (-.10, .10):
            k.tube([(e, -.0, R - .072), (e, -.09, R - .070)], .005, i_, 6)
    elif k.n == 7:                                                                        # a wreath of twigs and dry flowers
        for i in range(26):
            a0, r = g.uniform(0, TAU), .19 + g.normal(0, .016)
            a = a0 + np.linspace(0, g.uniform(1.2, 2.6), 9)
            k.tube(np.column_stack([np.cos(a) * r * (1 + .04 * np.sin(3 * a)), -.030 + .018 * np.sin(2 * a + i), np.sin(a) * r]), np.linspace(.0045, .0018, 9), Mat("wood_grey", "#6a5240", .95, wear=0, dirt=.2), 5)
        m = 130
        a = np.concatenate([g.normal(4.2, .75, m)])
        P = np.column_stack([np.cos(a) * .19, -.05 - .02 * g.random(m), np.sin(a) * .19]) + g.normal(0, .016, (m, 3)) * [1, .4, 1]
        fol(k, P, np.column_stack([-np.sin(a), 0 * a - .5, np.cos(a)]) + g.normal(0, .6, (m, 3)), .05, .2, ("#9aa58a", "#aab49c", "#8a967a"), up=(0, -1, 0), nt=2, seed=5, share=.4)
        blooms(k, P[:26] + [0, -.02, 0], np.column_stack([g.normal(0, .4, 26), -np.ones(26), g.normal(.1, .4, 26)]), .02, 9, ("#c89a4a", "#b8604a", "#d8c8a0"), cup=.3, seed=6, share=.7)
    else:                                                                                 # four tiles in an iron frame
        iron, white = Mat("paint", "#26292a", .5, .5, wear=.5, dirt=.4), Mat("ceramic", "#ece8da", .2, wear=.05, dirt=.25)
        for x in (-.077, .077):
            for z in (-.077, .077):
                k.box((x, -.010, z), (.152, .012, .152), white, .002)
                a, b = [("#23508a", "#e0a030"), ("#2f7a4a", "#c8502c")][(x > 0) ^ (z > 0)]
                for q, w, c in ((0, .030, b), (.047, .013, a)):
                    for j in range(1 if q == 0 else 8):
                        t = j / 8 * TAU
                        with k.at(x + q * math.cos(t), -.0163, z + q * math.sin(t), rx=90, rz=0):
                            k.lathe([(0, .0004), (w, 0)], Mat("ceramic", c, .2, wear=.05, dirt=.2), 12 if q == 0 else 8)
        for e in (-1, 1):
            k.box((e * .161, -.011, 0), (.012, .022, .334), iron, .002), k.box((0, -.011, e * .161), (.31, .022, .012), iron, .002)
        k.tube(spline([(-.09, -.012, .165), (-.06, -.012, .215), (0, -.012, .235), (.06, -.012, .215), (.09, -.012, .165)], 5), .005, iron, 7)


@kind("wall_fountain", 3, EDGE, "garden", scale=(1, 1), budget=6500, mount=(0, 0))
def wall_fountain(k):
    """water that runs out of a garden wall: a lip of copper over a slab of slate, a niche of cast stone with a bowl like a shell, a tap over a trough of tiles"""
    wet = Mat("plastic", "#22302e", .04, wear=0, dirt=0, dust=0)
    if k.n == 0:
        s, c = Mat("concrete", "#4b4f52", .6, wear=.1, dirt=.25, var=.12), Mat("rust", "#8a5a3a", .45, .8, wear=.4, dirt=.2)
        k.box((0, -.022, .78), (.62, .044, 1.56), s, .003, (3, 1, 6), grain=2)
        k.box((0, -.075, 1.28), (.36, .11, .012), c, .001), k.box((0, -.05, 1.26), (.38, .06, .05), c, .002)
        for x, y, w, d in ((0, -.42, .80, .03), (0, -.035, .80, .03)):
            k.box((x, y, .17), (w, d, .34), c, .002, (4, 1, 2))
        for e in (-1, 1):
            k.box((e * .385, -.228, .17), (.03, .36, .34), c, .002)
        k.box((0, -.0455, .80), (.34, .003, .92), Mat("plastic", "#23292b", .05, wear=0, dirt=0, dust=0, var=.02), .001)      # the slab is wet where it runs
        rain = np.random.default_rng(k.seed)
        for x in np.linspace(-.165, .165, 23):
            y = -.128 + rain.uniform(-.003, .003)
            k.tube(spline([(x, -.12, 1.287), (x, y - .004, 1.275), (x + rain.uniform(-.004, .004), y - .012, .9), (x + rain.uniform(-.008, .008), y - .016, rain.uniform(.30, .62))], 3), [.0022, .0026, .0024, .0022, .002, .0018, .0016, .0014, .0012, .001], Mat("film", "#9fb0b4", .04, wear=0, dirt=0, dust=0), 4)
        k.box((0, -.228, .285), (.74, .36, .004), wet, .0005)
        g = np.random.default_rng(k.seed)
        for i in range(26):
            k.pillow((g.uniform(-.33, .33), g.uniform(-.38, -.07), .292), g.uniform(.05, .10, 3) * [1, .8, .4], Mat("concrete", "#6a6c6a", .5, wear=0, dirt=.2, var=.2), .02, (4, 4, 2))
    elif k.n == 1:
        s = Mat("concrete", "#b8ae98", .9, wear=.2, dirt=.6, var=.1)
        a = np.linspace(0, math.pi, 13)
        arch = [(-.34, .0), (.34, .0)] + [(.34 * math.cos(t), .98 + .34 * math.sin(t)) for t in a]
        with k.at(0, 0, 0, rx=90):
            k.prism(arch, 0, .05, s, .008, steps=2)
            k.prism([(x * .80, .52 + (z - .52) * .86) for x, z in arch if z > .5] + [(-.27, .52), (.27, .52)], .05, .062, s.but(tint=s.tint * .9), .004)
        half = [(0, .34), (.10, .35), (.24, .42), (.36, .56), (.385, .60), (.40, .60), (.40, .62), (.365, .62), (.33, .57), (.20, .46), (0, .42)]
        k.lathe(half, s, 26, a0=180, a1=360, c=(0, -.05, 0))
        k.lathe([(0, .555), (.33, .555)], wet, 22, a0=180, a1=360, c=(0, -.05, 0))
        k.lathe(fillet([(.17, 0), (.17, .05), (.10, .09), (.085, .28), (.12, .34), (0, .36)], .008), s, 18, a0=180, a1=360, c=(0, -.05, 0))
        with k.at(0, -.060, .93, rx=90):                                                  # a rosette round the spout
            k.lathe(fillet([(0, .030), (.035, .030), (.045, .012), (.115, .012), (.125, .028), (.150, .028), (.160, 0)], .006), s, 30)
            for i in range(12):
                a = i / 12 * TAU
                k.pillow((.080 * math.cos(a), .080 * math.sin(a), .014), (.036, .036, .022), s.but(tint=s.tint * 1.06), .012, (4, 4, 3))
        k.tube(spline([(0, -.085, .93), (0, -.155, .935), (0, -.178, .912)], 4), .011, Mat("rust", "#6a7f6a", .6, .4, wear=.3), 8)
        k.tube(spline([(0, -.180, .908), (0, -.20, .76), (0, -.21, .556)], 5), .0045, Mat("film", "#c6d2d4", .05, wear=0, dirt=0, dust=0), 6)
    else:
        p, br = Mat("concrete", "#d9cdb4", .95, wear=.2, dirt=.4), Mat("rust", "#a8803a", .4, .9, wear=.4, dirt=.3)
        k.box((0, -.03, .70), (.72, .06, 1.40), p, .012, (3, 1, 5))
        g, cs = np.random.default_rng(k.seed), ("#23507a", "#e8e2d0", "#3f7f9a", "#d8a03a")
        for i in range(6):
            for j in range(8):
                k.box(((i - 2.5) * .098, -.0635, .47 + j * .098), (.094, .009, .094), Mat("ceramic", cs[0 if i in (0, 5) or j in (0, 7) else 1 + (i + j) % 2], .2, wear=.05, dirt=.25), .001)
        for y, d in ((-.50, .06), (-.085, .05)):
            k.box((0, y, .19), (.86, d, .38), p, .008)
        for e in (-1, 1):
            k.box((e * .40, -.29, .19), (.06, .38, .38), p, .008)
        for i in range(8):
            k.box(((i - 3.5) * .102, -.533, .28), (.098, .008, .098), Mat("ceramic", cs[i % 2], .2, wear=.05, dirt=.3), .001)
        k.box((0, -.29, .315), (.76, .38, .004), wet, .0005)
        k.tube(spline([(0, -.06, .98), (0, -.13, .985), (0, -.15, .95)], 4), .012, br, 9)
        k.lathe(fillet([(0, 0), (.02, 0), (.02, .012), (0, .012)], .002), br, 12, c=(0, -.085, .995))
        k.box((0, -.085, 1.025), (.07, .012, .012), br, .003)
        k.tube([(0, -.152, .945), (0, -.156, .70), (0, -.158, .318)], .004, Mat("film", "#c6d2d4", .05, wear=0, dirt=0, dust=0), 6)
