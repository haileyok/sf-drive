"""More of what grows in San Francisco's front yards, tree beds, rear yards and cracks: whole shrubs and small trees built leaf by leaf. Leaves and petals of a plant are one part each,
with a colour of their own at every point. Roots at z = 0, no pots."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, kind, lin, spline, vnoise
from itemparts import sprig
from recipes_scrub import body, cards, heap, twigs
from recipes_front import DARK, WALLS, YARD, blob, climber
from recipes_litter import EGG, LANCE, OVAL, SPOON

LEAF = Mat("leaf", "#ffffff", .5, wear=0, dirt=.08, var=.05, dust=.08, cut=True)
GLOSS = LEAF.but(rough=.3)
PETAL = Mat("leaf", "#ffffff", .7, wear=0, dirt=.02, var=.03, dust=0, cut=True)
BLADE = Mat("blade", "#ffffff", .5, wear=0, dirt=.08, var=.05, dust=.08, cut=True)
WOOD = Mat("wood_grey", "#8a7a66", .95, wear=0, dirt=.3, var=.1)
GREEN = Mat("straw", "#6d7f45", .8, wear=0, dirt=.1)
YARDS = {"front_yard": 3, "yard": 2}
LIVING = .62                                     # a green as one names it is a leaf against the light; what lies in the sun sends back an eighth of it


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def ball(n, low=-.2, g=None):
    """n directions evenly over a ball, down to z = low"""
    i = np.arange(n) + .5
    z = 1 - (1 - low) * i / n
    a = i * 2.39996 + (g.uniform(-.3, .3, n) if g is not None else 0)
    q = np.sqrt(np.clip(1 - z * z, 0, 1))
    return np.column_stack([np.cos(a) * q, np.sin(a) * q, z])


def few(k, g, n, share):
    """for the coarse and the far form: which of n leaves stay, and how much larger they get so that the plant stays as dense"""
    m = min(n, max(5 if k.lod == 1 else 3, round(n * min(1, share * (1.45 if k.lod == 1 else .5)))))
    return np.sort(g.permutation(n)[:m]), min(2.6, (n / m) ** .5)


def fol(k, P, D, L, w, tints, up=(0, 0, 1), curl=.3, fold=.2, shape=OVAL, nt=3, share=.3, mat=LEAF, seed=1, light=None, tip=None, under=0.0, dead=0.0, sear=None, mid=(0, 0)):
    """leaves from P along D: L long, w = half the width as part of the length; they bend down by curl and rise at the edges by fold; light: how bright each is; tip: colour of the end;
    share: how many stay in the coarse form, there with 2 or 3 triangles each. under: leaves that show their back to someone on the walk take the paler, greyer colour of it
    (a card has one colour for both sides); dead: the share of yellowed and brown ones, most of them low down, in the colours `sear`; mid: where the plant stands"""
    g = np.random.default_rng((k.seed, seed))
    P, D = np.asarray(P, float), unit(np.asarray(D, float))
    n = len(P)
    w = np.broadcast_to(np.asarray(w, float), n)
    L = np.broadcast_to(np.asarray(L, float), n) * g.uniform(.8, 1.2, n)
    col = np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)] * g.uniform(.78, 1.2, (n, 1)) * g.uniform(.95, 1.05, (n, 3))
    if mat is not PETAL:
        col = (col * .8 + .2 * (col @ [.2126, .7152, .0722])[:, None]) * LIVING
    U = unit(np.asarray(up, float) + g.normal(0, .25, (n, 3)))
    wide, cu = g.uniform(.85, 1.15, n), curl * g.uniform(.4, 1.5, n)
    if under or dead:
        col, cu = aged(k, seed, P, D, U, col, cu, under, dead, sear, mid, mat is not PETAL)
    if light is not None:
        col = col * np.asarray(light, float).reshape(-1, 1)
    if k.lod:
        q, f = few(k, g, n, share)
        thin = np.mean(w) < .07                                                            # blades get wider, leaves larger
        P, D, L, col, U, w, wide, cu = (a[q] for a in (P, D, L, col, U, w, wide, cu))
        n, w, L = len(P), w * (f ** 2 if thin else 1.0), L * (1 if thin else min(f, 1.9))
        w = np.minimum(w * (1 if thin else (f / min(f, 1.9)) ** 2) * (1.5 if not thin else 1.1), .6)
    S = unit(np.cross(D, U))
    N = np.cross(S, D)
    if k.lod:                                                                              # base, the two sides, end
        m = np.linspace(0, 1, 3)[:, None, None]
        t = np.array([0, .5, .5, 1.0]) if not thin or k.lod == 2 else np.array([0, .55, .55, 1.0])
        u = np.array([0, -1.0, 1, 0]) * (1 if not thin else .8)
        F = np.array([[0, 1, 3], [0, 3, 2]])
        if thin and k.lod == 1:
            t, u, F = np.array([0, 0, .6, .6, 1.0]), np.array([-.8, .8, -.8, .8, 0]), np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])
    else:
        r = np.linspace(0, 1, nt + 1)
        h = np.maximum(shape(r), .04)
        t, u = np.repeat(r, 3), (np.array([-1., 0, 1])[None] * h[:, None]).ravel()
        i, j = np.meshgrid(np.arange(nt), np.arange(2), indexing="ij")
        F = np.stack([i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3], -1).reshape(-1, 4)
    a, b = t[None] * L[:, None], u[None] * (w * wide * L)[:, None]
    c = np.abs(b) * fold - (cu * L)[:, None] * t[None] ** 2
    V = P[:, None] + a[..., None] * D[:, None] + b[..., None] * S[:, None] + c[..., None] * N[:, None]
    uv = np.column_stack([.5 + .5 * np.sign(u), t])
    T = col[:, None] * (.72 + .33 * np.clip(t * 2, 0, 1))[None, :, None]
    if tip is not None:
        e = np.clip(t * 2.2 - 1.1, 0, 1)[None, :, None] * (.5 if k.lod else 1)      # there it runs down half of the leaf
        T = T * (1 - e) + lin(tip) * e
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * len(t))[:, None, None]).reshape(-1, F.shape[1]), mat, np.tile(uv[F].reshape(-1, 2), (n, 1)), tint=T.reshape(-1, 3), sharp=70)


SEAR = ("#b4a44c", "#c0a448", "#9a7a40", "#7a5c36", "#5e4830", "#b89c6c")       # yellowing, then brown and dry
DRY = ("#e8c070", "#d8a060", "#b08858", "#c8b088")                                  # the same as tints of a green picture


def backs(N, P, mid=(0, 0)):
    """how much of its back one sees of a leaf with the face N at P, 0..1: from the walk, at the height of the eyes, at a metre or two"""
    o = np.asarray(P, float) - [mid[0], mid[1], 0]
    o[:, 2] = 0
    v = unit(unit(o) * .75 + [0, 0, .66])
    return np.clip(.42 - 1.9 * np.einsum("ij,ij->i", unit(np.asarray(N, float)), v), 0, 1)


def pale(col):
    """the back of a leaf: paler, greyer, a little blue"""
    y = col @ [.2126, .7152, .0722]
    return (col * .42 + y[:, None] * .58) * [1.34, 1.38, 1.52]


def aged(k, seed, P, D, U, col, cu, under, dead, sear, mid, leafy):
    """fol(): backs and dead leaves, from random numbers of their own so that the rest stays as it was"""
    g = np.random.default_rng((k.seed, seed, 77))
    n = len(P)
    col = col.copy()
    if under:
        S = unit(np.cross(D, U))
        q = backs(np.cross(S, D), P, mid)[:, None] * under
        col = col * (1 - q) + pale(col) * q
    if dead:
        z = P[:, 2]
        low = 1 - (z - z.min()) / max(float(np.ptp(z)), 1e-6)
        m = g.random(n) < dead * (.35 + 1.3 * low)                                       # the lowest and oldest go first
        s = np.array([lin(c) for c in (sear or SEAR)])[g.integers(0, len(sear or SEAR), n)] * g.uniform(.75, 1.15, (n, 1))
        if leafy:
            s = (s * .8 + .2 * (s @ [.2126, .7152, .0722])[:, None]) * LIVING
        col[m] = s[m]
        cu = cu.copy()
        cu[m] = cu[m] * 1.7 + .12                                                          # they hang and curl
    return col, cu


def litter(k, R, n, L, w=.3, shape=OVAL, seed=90, tints=None, mid=(0, 0), q0=.15, q1=1.05, mat=None):
    """dead leaves of the plant itself on the ground round its foot: n of them, L long, from q0 to q1 of R out"""
    g = np.random.default_rng((k.seed, seed))
    a, q = g.uniform(0, TAU, n), R * np.sqrt(g.uniform(q0 ** 2, q1 ** 2, n))
    P = np.column_stack([mid[0] + q * np.cos(a), mid[1] + q * np.sin(a), g.uniform(.002, .006, n)])
    D = np.column_stack([g.normal(0, 1, (n, 2)), g.uniform(-.05, .12, n)])
    fol(k, P, D, L, w, tints or ("#8a6c44", "#6e5636", "#a08a5a", "#5a4630", "#9a8450"), up=(0, 0, 1), curl=-.05, fold=.45, shape=shape, nt=2, share=.25, seed=seed + 1, light=g.uniform(.55, .85, n), mat=mat or LEAF)


def pics(k, label, P, N, w, tints, up=None, cup=.25, share=.4, seed=3, under=1.0, dead=0.0, sear=None, mid=(0, 0), light=None, stalk=False, droop=0.0, rough=.6, fine=2):
    """printed leaves, card() for many at once: the picture `label` at P facing N, w high; tints multiply the picture. stalk: P is the lower edge;
    under, dead, sear, mid as in fol() (a dead one is the green picture made brown); light: how bright each is; fine: rows of the sheet near by"""
    g = np.random.default_rng((k.seed, seed))
    P, N = np.asarray(P, float).reshape(-1, 3), unit(np.asarray(N, float).reshape(-1, 3))
    n = len(P)
    if not n:
        return
    w = np.broadcast_to(np.asarray(w, float), n) * g.uniform(.8, 1.2, n)
    col = np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)] * g.uniform(.82, 1.15, (n, 1)) * g.uniform(.96, 1.04, (n, 3))
    U = (g.normal(0, 1, (n, 3)) if up is None else np.asarray(up, float) + g.normal(0, .3, (n, 3)))
    cu = cup * g.uniform(.6, 1.4, n)
    if under:
        q = backs(N, P, mid)[:, None] * under
        col = col * (1 - q) + pale(col) * q
    if dead:
        h = np.random.default_rng((k.seed, seed, 77))
        z = P[:, 2]
        low = 1 - (z - z.min()) / max(float(np.ptp(z)), 1e-6)
        m = h.random(n) < dead * (.35 + 1.3 * low)
        s = np.array([lin(c) for c in (sear or DRY)])[h.integers(0, len(sear or DRY), n)] * h.uniform(.8, 1.1, (n, 1))
        col[m], cu[m] = s[m], cu[m] * 1.6 + .2
    if light is not None:
        col = col * np.asarray(light, float).reshape(-1, 1)
    col = np.clip(col, 0, 1)
    if k.lod:
        q, f = few(k, g, n, share)
        P, N, w, col, U, cu = P[q], N[q], w[q] * min(f, 1.9), col[q], U[q], cu[q]
        n = len(P)
    U = U - N * np.einsum("ij,ij->i", U, N)[:, None]
    bad = np.linalg.norm(U, axis=1) < 1e-3
    U[bad] = np.cross(N[bad], (1, .3, 0))
    U = unit(U)
    S = np.cross(U, N)
    s = fine if not k.lod else 1
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, s + 1), np.linspace(0, 1, s + 1)))
    x, y = u * 2 - 1, v * 2 - 1
    bow = x ** 2 + (y ** 2 if not stalk else .3 - .8 * v ** 2)
    O = P + (U * w[:, None] / 2 if stalk else 0)
    ax = LABELS[label]["m"][0] / LABELS[label]["m"][1]                                   # w is the height of the picture, its width keeps the picture's shape
    V = (O[:, None] + (S[:, None] * (x * ax)[None, :, None] + U[:, None] * y[None, :, None]) * (w / 2)[:, None, None] + N[:, None] * (bow[None] * (cu * w / 2)[:, None])[..., None]
         - np.array([0, 0, 1.0]) * (droop * w[:, None] * (v[None] if stalk else (y[None] + 1) / 2) ** 2)[..., None])
    i, j = np.meshgrid(np.arange(s), np.arange(s), indexing="ij")
    a = (i * (s + 1) + j).ravel()
    F = np.stack([a, a + 1, a + s + 2, a + s + 1], -1)
    uv = np.column_stack([u, v])[F].reshape(-1, 2)
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * (s + 1) ** 2)[:, None, None]).reshape(-1, 4), Mat(label=label, rough=rough, wear=0, dirt=.05, var=.06, dust=0, cut=True), np.tile(uv, (n, 1)),
          tint=np.repeat(col, (s + 1) ** 2, 0), sharp=70)


def blooms(k, C, N, r, m, tints, cup=.3, wide=.55, share=.5, seed=2, eye=None, eye_r=.22, dark=.8, fine=True):
    """flowers of m petals at C, facing N, radius r (`blooms_`). The coarse forms of what is no plant of its own are made of the leaves of the fine form (itemkit._leaves): there every flower goes as
    the star that it is from 14 m on, not as petals that would be the smallest leaves and the first to go"""
    at = len(k.parts)
    blooms_(k, C, N, r, m, tints, cup, wide, share, seed, eye, eye_r, dark, fine)
    if k.lod:
        return
    for p in k.parts[at:]:
        p["petal"] = True
    at, was = len(k.parts), k.serial
    k.lod = 1
    try:
        blooms_(k, C, N, r, m, tints, cup, wide, 1, seed, eye, eye_r, dark, fine)
    finally:
        k.lod, k.serial = 0, was
    k.stars += [dict(p, star=True) for p in k.parts[at:]]
    del k.parts[at:]


def starred(k, at, C, N, r, tint, eye):
    """flowers that a recipe has built itself, everything since part `at`: in the coarse form they are stars, too, with the middle in the colour `eye`"""
    if k.lod:
        return
    for p in k.parts[at:]:
        p["petal"] = True
    at, was = len(k.parts), k.serial
    k.lod = 1
    try:
        blooms_(k, C, N, r, 5, [tint], .1, .84, 1, 2, None, .22, .8, True)
    finally:
        k.lod, k.serial = 0, was
    for p in k.parts[at:]:
        T = np.array(p["tint"], float)
        T[::6] = lin(eye)
        k.stars.append(dict(p, star=True, tint=T))
    del k.parts[at:]


def blooms_(k, C, N, r, m, tints, cup, wide, share, seed, eye, eye_r, dark, fine):
    """flowers of m petals at C, facing N, radius r; eye: colour of the middle. In the coarse form a star of five, far away a square"""
    g = np.random.default_rng((k.seed, seed))
    C, N = np.asarray(C, float), unit(np.asarray(N, float))
    n = len(C)
    r = np.broadcast_to(np.asarray(r, float), n) * g.uniform(.85, 1.15, n)
    col = np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)] * g.uniform(.85, 1.15, (n, 1))
    e1 = unit(np.cross(N, g.normal(0, 1, (n, 3))))
    e2 = np.cross(N, e1)
    if k.lod:
        q, f = few(k, g, n, share)
        C, N, r, col, e1, e2 = C[q], N[q], r[q] * f * min(1, wide * m / 4.2) ** .5, col[q], e1[q], e2[q]
        if k.lod == 1:                                                                    # a star of five with its middle: from 14 m on squares look like cut paper
            a = np.arange(5) / 5 * TAU
            rim = (np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None] + N[:, None] * cup * .7) * (1.08 * r[:, None, None])
            V, F = np.concatenate([C[:, None], C[:, None] + rim], 1), np.array([[0, 1 + i, 1 + (i + 1) % 5] for i in range(5)])
            uv = np.concatenate([[[.5, .3]], np.column_stack([.5 + .4 * np.cos(a), .55 + .35 * np.sin(a)])])
            T = np.repeat(col[:, None] * 1.04, 6, 1)
            e = np.minimum(.18, col.max(1, keepdims=True) * .45)                                    # next to nothing in a dark flower
            T[:, 0] = col * .8 if not eye else col * (1 - e) + lin(eye) * e                        # it colours a third of the star, the eye of the real flower a twentieth
            k.add(V.reshape(-1, 3), (F[None] + (np.arange(len(C)) * 6)[:, None, None]).reshape(-1, 3), PETAL, np.tile(uv[F].reshape(-1, 2), (len(C), 1)), tint=T.reshape(-1, 3), sharp=60)
            return
        s = 4
        a = np.arange(s) / s * TAU
        V = C[:, None] + ((np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]) + N[:, None] * abs(cup) * .4 * np.sign(cup)) * r[:, None, None]
        F = np.array([[0, i, i + 1] for i in range(1, s - 1)])
        uv = np.column_stack([.5 + .4 * np.cos(a), .5 + .4 * np.sin(a)])
        e = lin(eye) if eye else 0
        k.add(V.reshape(-1, 3), (F[None] + (np.arange(len(C)) * s)[:, None, None]).reshape(-1, 3), PETAL, np.tile(uv[F].reshape(-1, 2), (len(C), 1)), tint=np.repeat(col * .96 * (1 - .06 * bool(eye)) + .06 * e, s, 0), sharp=60)
        return
    a = (np.arange(m) / m * TAU)[None] + g.uniform(0, TAU, (n, 1))
    q = math.pi / m * wide * 1.6
    ray = lambda ang, s: (np.cos(ang)[..., None] * e1[:, None] + np.sin(ang)[..., None] * e2[:, None]) * (r[:, None, None] * s)  # noqa: E731
    lift = lambda s: N[:, None] * (r[:, None, None] * s)  # noqa: E731
    if fine and np.mean(r) > .028 and n * m <= 480:                                                 # large ones that are looked at: petals with a round outline, hollow along the middle, tips bent back
        s = g.uniform(.9, 1.1, (n, m))[..., None]
        V = np.stack([C[:, None] + 0 * ray(a, 1), C[:, None] + ray(a - q * .92, .50) + lift(cup * .42), C[:, None] + ray(a, .52) + lift(cup * .30), C[:, None] + ray(a + q * .92, .50) + lift(cup * .42),
                      C[:, None] + ray(a - q * .55, .86) * s + lift(cup * .90), C[:, None] + ray(a, .88) * s + lift(cup * .80), C[:, None] + ray(a + q * .55, .86) * s + lift(cup * .90), C[:, None] + ray(a, 1.02) * s + lift(cup * .93)], 2)
        F = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [2, 5, 6], [2, 6, 3], [4, 7, 5], [5, 7, 6]])
        uv = np.array([[.5, .02], [.15, .45], [.5, .5], [.85, .45], [.22, .82], [.5, .85], [.78, .82], [.5, .99]])
        T = col[:, None, None] * np.array([dark, .97, .88, .97, 1.08, 1.0, 1.08, 1.1])[None, None, :, None]
        k.add(V.reshape(-1, 3), (F[None] + (np.arange(n * m) * 8)[:, None, None]).reshape(-1, 3), PETAL, np.tile(uv[F].reshape(-1, 2), (n * m, 1)), tint=np.broadcast_to(T, (n, m, 8, 3)).reshape(-1, 3), sharp=75)
    else:
        blooms_small(k, C, n, m, ray, lift, a, q, cup, dark, col)
    if eye:
        blooms_eye(k, C, N, n, r, cup, eye, eye_r, ray, lift)


def blooms_small(k, C, n, m, ray, lift, a, q, cup, dark, col):
    V = np.stack([C[:, None] + 0 * ray(a, 1), C[:, None] + ray(a - q, .66) + lift(cup * .5), C[:, None] + ray(a, 1) + lift(cup), C[:, None] + ray(a + q, .66) + lift(cup * .5)], 2)
    T = col[:, None, None] * np.array([dark, 1, 1.08, 1])[None, None, :, None]
    k.add(V.reshape(-1, 3), np.arange(n * m * 4).reshape(-1, 4), PETAL, np.tile([[.5, .1], [.1, .5], [.5, .9], [.9, .5]], (n * m, 1)), tint=np.broadcast_to(T, (n, m, 4, 3)).reshape(-1, 3), sharp=60)


def blooms_eye(k, C, N, n, r, cup, eye, eye_r, ray, lift):
    s = 5 if np.mean(r) < .028 else 8
    b = (np.arange(s) / s * TAU)[None] + 0 * r[:, None]
    E = np.concatenate([(C + N * (r * (max(0, cup) * .25 + .10))[:, None])[:, None], C[:, None] + ray(b, eye_r) + lift(max(0, cup) * .2 + .03)], 1)
    f = np.stack([np.zeros(s, int), 1 + np.arange(s), 1 + (np.arange(s) + 1) % s], -1)
    uv = np.concatenate([[[.5, .5]], np.column_stack([.5 + .3 * np.cos(b[0]), .5 + .3 * np.sin(b[0])])])
    k.add(E.reshape(-1, 3), (f[None] + (np.arange(n) * (s + 1))[:, None, None]).reshape(-1, 3), PETAL.but(tint=lin(eye)), np.tile(uv[f].reshape(-1, 2), (n, 1)), sharp=60)


def discs(k, C, N, r, tints, middle, seed=2, share=.5):
    """round leaves with their stalk in the middle, pale there and a little hollow"""
    g = np.random.default_rng((k.seed, seed))
    C, N = np.asarray(C, float), unit(np.asarray(N, float))
    n = len(C)
    r = r * g.uniform(.6, 1.3, n)
    col = np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)] * g.uniform(.8, 1.2, (n, 1)) * LIVING
    e1 = unit(np.cross(N, g.normal(0, 1, (n, 3))))
    e2 = np.cross(N, e1)
    s = (9, 5, 4)[k.lod]
    if k.lod:
        q, f = few(k, g, n, share)
        C, N, r, col, e1, e2 = C[q], N[q], r[q] * f, col[q], e1[q], e2[q]
    n = len(C)
    a = np.arange(s) / s * TAU
    w = r[:, None] * g.uniform(.9, 1.1, (n, s))
    E = C[:, None] + (np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]) * w[..., None] + N[:, None] * (r[:, None] * g.uniform(.02, .24, (n, s)))[..., None]
    f = np.array([[0, 1 + i, 1 + (i + 1) % s] for i in range(s)])
    uv = np.concatenate([[[.5, .5]], np.column_stack([.5 + .45 * np.cos(a), .5 + .45 * np.sin(a)])])
    T = np.concatenate([(lin(middle) * .6 * LIVING + col * .4)[:, None], np.repeat(col[:, None], s, 1)], 1)
    k.add(np.concatenate([C[:, None], E], 1).reshape(-1, 3), (f[None] + (np.arange(n) * (s + 1))[:, None, None]).reshape(-1, 3), LEAF, np.tile(uv[f].reshape(-1, 2), (n, 1)), tint=T.reshape(-1, 3), sharp=80)


def double(k, c, n, r, tints, rings=((1, 11, 82), (.72, 9, 58), (.45, 6, 32)), w=.36, seed=3, tip=None, leaves=False):
    """a full flower: rings of petals (length, how many, degrees from the axis); leaves: a rosette of leaves, in the coarse form a star with eight points"""
    n = unit(np.asarray(n, float))
    e1 = unit(np.cross(n, (.3, .2, 1) if abs(n[2]) < .9 else (1, .2, 0)))
    e2 = np.cross(n, e1)
    if k.lod:                                                                              # a low cone
        s = (6 if not leaves else 16) if k.lod == 1 else 4
        a, g = np.arange(s) / s * TAU, np.random.default_rng((k.seed, seed))
        q = (r * .88 if not leaves or k.lod > 1 else r * np.where(np.arange(s) % 2, .60, 1.08))
        V = np.concatenate([[np.asarray(c, float) + n * r * (.5 if not leaves else .16)], np.asarray(c, float) + (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2) * np.broadcast_to(q, s)[:, None] + n * np.broadcast_to(r * .1 if not leaves or k.lod > 1 else r * np.where(np.arange(s) % 2, .02, .30), s)[:, None]])
        F = np.array([[0, 1 + i, 1 + (i + 1) % s] for i in range(s)])
        uv = np.concatenate([[[.5, .5]], np.column_stack([.5 + .4 * np.cos(a), .5 + .4 * np.sin(a)])])
        t = lin(tints[int(g.integers(0, len(tints)))])
        w = np.ones((s, 1)) if not leaves or k.lod > 1 else np.where(np.arange(s) % 2, .38, .92)[:, None]           # dark between the leaves
        k.add(V, F, PETAL, uv[F].reshape(-1, 2), tint=np.concatenate([[t * (.8 if not leaves else .7)], np.tile(t if tip is None else t * .55 + lin(tip) * .45, (s, 1)) * w]), sharp=90)
        return
    P, D, L = [], [], []
    for q, (l, m, a) in enumerate(rings):
        for i in range(m):
            b = i * TAU / m + q * .4
            o = math.cos(b) * e1 + math.sin(b) * e2
            D.append(o * math.sin(math.radians(a)) + n * math.cos(math.radians(a))), P.append(np.asarray(c, float) + o * r * .06), L.append(l * r)
    fol(k, P, D, np.array(L), w, tints, up=n, curl=-.25, fold=.25, shape=SPOON, nt=2, share=1, mat=PETAL, seed=seed, tip=tip)


CLIPPED = ("twig_coyote_0", "twig_coyote_1", "twig_coyote_2")


def mound(k, r, h, twig, mass, tone, dark, size=.8, m=1.0, z0=0.0, low=-.05, up=.55, out=.7, lobes=4, n=180, seed=11, hang=False, droop=.15, reach=.42, top=.8, share=.66):
    """a shrub or, with `hang`, the crown of a small tree, made like the scrub of the hills (recipes_scrub.py): lobes with a solid inside and modelled twigs on them.
    -> n directions and how far out the leaves are there, for flowers and fruit"""
    g = np.random.default_rng((k.seed, seed))
    names = [q for q in LABELS if q.rsplit("_", 1)[0] in ["twig_" + t for t in ([twig] if isinstance(twig, str) else twig)] or q in (twig if not isinstance(twig, str) else ())]
    L = heap(k, 2 * r, 2 * r, h * (1 - low) if hang else h, lobes, top)
    if hang:
        L = [(c + [0, 0, z0 + low * h], q) for c, q in L]
    card = np.mean([LABELS[q]["m"][0] * LABELS[q]["m"][1] for q in names]) * size ** 2
    first = len(k.parts)
    body(k, L, mass, share, dark, None if hang else -.05)
    twigs(k, L, names, int(min(1300, max(110, m * 9 * math.pi * r * (r + 1.7 * h) / card))), size, up=up, out=out, tint=tone, low=-.8 if hang else -.92, deep=.3, droop=droop, reach=reach, hang=hang, spread=.46, keep=.29, grow=1.65)
    d = ball(n, low, g)
    V = (np.concatenate([p["V"] for p in k.parts[first:]]) - [0, 0, z0 if hang else 0]) / [r, r, h]
    q = np.linalg.norm(V, axis=1)
    near = d @ (V / np.maximum(q, 1e-6)[:, None]).T > .965                                # as far as the twigs really go there
    return d, np.array([np.quantile(q[m], .88) if m.sum() > 6 else .9 for m in near])


def on(d, f, r, h, idx, k=1.02):
    return d[idx] * np.array([r, r, h]) * f[idx][:, None] * k


def along(P, t):
    """points of a line at the shares t of its length in points"""
    s = np.linspace(0, 1, len(P))
    return np.column_stack([np.interp(t, s, P[:, q]) for q in range(3)])


def trunk(k, P, r0, r1, m=WOOD, n=9):
    P = spline(P, 5)
    k.tube(P, np.linspace(r0, r1, len(P)), m, n)
    return P


# ------------------------------------------------------------------ shrubs with flowers
@kind("echium", 4, YARD | {"tree_bed": 2, "park": 1}, "flowers", scale=(.8, 1.25), budget=8000, grown=True)
def echium(k):
    """pride of Madeira: a grey-green mound with blue and violet cones as long as an arm; look 3 has flowered"""
    r, h, n = k.each([(.55, .55, 9), (.75, .7, 13), (.45, .5, 6), (.62, .6, 8)])
    g = np.random.default_rng((k.seed, 1))
    mound(k, r, h, "salvia", 2, "#d8dccc", "#687062", 1.05, 1.35, up=.8, out=.6, share=.56)
    d = ball(n, .25, g)
    blue, violet, dry = ("#7280bd", "#8f94cc", "#6070aa", "#a6a4d6"), ("#8d79b6", "#a593c8", "#7867a2", "#bba9d6"), ("#8a7658", "#a08c6a", "#6e5c44", "#77694e")
    for i in range(n):
        e, l = unit(d[i] * [.8, .8, 1] + [0, 0, .55] + g.normal(0, .06, 3)), g.uniform(.34, .52)
        c = dry if k.n == 3 else (blue, violet, (blue, violet)[i % 2])[k.n]
        spire(k, d[i] * [r, r, h] * .84, e, l, .12 * l * g.uniform(.9, 1.15), c, g)


def spire(k, a, e, l, R, tints, g, n=170, size=.034):
    """a cone of small flowers: a dark body, and the flowers that stand out of it in rows round and round, smaller towards the tip"""
    x = unit(np.cross(e, (.2, .3, 1)))
    y = np.cross(e, x)
    w = lambda t: R * np.minimum(1, t * 7 + .5) * (1 - t) ** .62
    n, size = (n, size) if not k.lod else (max(8, n // 8), size * 2.5)
    t = 1 - (1 - (np.arange(n) + g.random(n)) / n * .99) ** .62
    c = np.arange(n) * 2.39996 + g.normal(0, .15, n)
    o = np.outer(np.cos(c), x) + np.outer(np.sin(c), y)
    s = size * g.uniform(.8, 1.2, n) * (1 - .5 * t)
    T = np.array([lin(q) for q in tints])[g.integers(0, len(tints), n)] * (g.uniform(.75, 1.2, n) * (.8 + .25 * t))[:, None]
    with k.rounded(lambda V: (V - a) - np.outer((V - a) @ e, e) + .25 * R * e, .75):
        k.grid(lambda u, v: a + np.outer(v * l, e) + (np.outer(np.cos(u * TAU), x) + np.outer(np.sin(u * TAU), y)) * (w(v) * .66)[:, None], 7, 5, Mat("leaf", "#ffffff", .8, wear=0, dirt=0, var=.25, cut=True), closed_u=True, sharp=180,
               tint=lambda u, v: np.tile(lin(tints[2]) * .16 + lin("#4a5240") * .2, (len(u), 1)))
        cards(k, "floret_1", a + np.outer(t * l, e) + o * (w(t) * g.uniform(.78, 1.08, n))[:, None] - unit(e + o * .4) * (s * .3)[:, None], unit(e * .75 + o * g.uniform(.35, 1.0, (n, 1))), o * .8 + e * .25 + g.normal(0, .3, (n, 3)), s, T, 1, 0)


@kind("nasturtium", 5, YARD | {"tree_bed": 5, "alley": 1}, "flowers", scale=(.8, 1.3), budget=6500, grown=True)
def nasturtium(k):
    """round leaves on thin stalks, orange, yellow and red flowers; it runs over everything"""
    n, R, cs = k.each([(120, .5, ("#e8641c", "#f08a24")), (170, .7, ("#f0b428", "#e8641c", "#c83a1c")), (90, .38, ("#f0c838", "#f0b428")), (210, .85, ("#e8641c", "#f0b428", "#d8481c")), (140, .55, ("#b8281c", "#d8481c"))])
    g = np.random.default_rng((k.seed, 1))
    a, q = np.arange(n) * 2.39996, np.sqrt((np.arange(n) + .4) / n) * g.uniform(.75, 1.12, n) * R
    C = np.column_stack([q * np.cos(a), q * np.sin(a) * k.each([1, .7, 1, .6, .9]), .05 + .17 * (1 - (q / R / 1.12) ** 2) * g.uniform(.4, 1.1, n)])
    N = np.column_stack([g.normal(0, .3, n) + .3 * np.cos(a), g.normal(0, .3, n) + .3 * np.sin(a), np.ones(n)])
    discs(k, C, N, .043, ("#6f9240", "#809f4c", "#5c8238", "#8fa85a"), "#b8c890", seed=5, share=.45)
    if not k.lod:
        for i in range(0, n, 3):
            k.tube([C[i] * [.93, .93, 0] + [0, 0, .004], C[i] - [0, 0, .004]], .0016, GREEN, 3, detail=True)
    m = k.each([14, 22, 10, 26, 16])
    i = g.integers(0, n, m)
    blooms(k, C[i] + [0, 0, .045] + g.normal(0, .02, (m, 3)), N[i] + g.normal(0, .5, (m, 3)), .029, 5, cs, cup=.55, wide=.95, seed=6, share=.8, eye="#7a2414", eye_r=.25)


@kind("poppies", 5, YARD | {"tree_bed": 5, "park": 1}, "flowers", scale=(.8, 1.3), budget=6500, grown=True)
def poppies(k):
    """California poppies: blue-green threads and cups of orange; look 3 pale yellow, look 4 gone to seed"""
    n, R, f = k.each([(260, .36, 16), (340, .5, 26), (200, .28, 10), (260, .38, 15), (240, .34, 4)])
    g = np.random.default_rng((k.seed, 1))
    a, q = g.uniform(0, TAU, n), np.sqrt(g.uniform(0, 1, n)) * R
    P = np.column_stack([q * np.cos(a), q * np.sin(a), g.uniform(0, .05, n)])
    fol(k, P, np.column_stack([np.cos(a) * .7 * q / R, np.sin(a) * .7 * q / R, np.ones(n) * .8]) + g.normal(0, .35, (n, 3)), .15, .055, ("#7f9f86", "#90ad92", "#6f917a"), curl=.5, shape=SPOON, nt=2, seed=2, light=.6 + .5 * q / R, share=.3)
    cs = k.each([("#f08a1c", "#f5a02a"), ("#f07a14", "#f5a02a"), ("#f08a1c",), ("#f5e08a", "#f0d060"), ("#f08a1c",)])
    a, q = np.arange(f) * 2.39996 + .5, np.sqrt((np.arange(f) + .5) / f) * R * 1.05
    C = np.column_stack([q * np.cos(a), q * np.sin(a), g.uniform(.17, .30, f)])
    for i in range(f):
        k.tube([C[i] * [.7, .7, 0], C[i] * [.95, .95, .6], C[i]], .0015, GREEN, 3, detail=i % 2 == 1)
    blooms(k, C, np.column_stack([g.normal(0, .3, f), g.normal(0, .3, f), np.ones(f)]), .030, 4, cs, cup=.75, wide=1.15, seed=3, share=1, eye="#d8640c", eye_r=.3, dark=.75)
    if k.n == 4:
        for i in range(26):
            b = np.array([g.normal(0, R * .5), g.normal(0, R * .5), 0])
            k.tube([b, b + [0, 0, .22], b + [.01, 0, .30]], [.0016, .003, .0008], Mat("straw", "#b8a070", .8), 3)


@kind("fuchsia", 4, YARDS | {"stoop": .3}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def fuchsia(k):
    """an arching shrub hung with small lanterns, pink and purple; it likes the fog"""
    r, h, n = k.each([(.42, .85, 34), (.55, 1.25, 52), (.35, .7, 24), (.5, 1.0, 44)])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "fuchsia", 1, "#e8e8d8", "#b4bc9c", .85, .9, up=.3, out=.8, droop=.45)
    a, b = k.each([("#d8285a", "#6a3aa8"), ("#c81e3c", "#8a2a6a"), ("#f0a8b8", "#f0ece8"), ("#e04a7a", "#e8e0f0")])
    i = g.permutation(150)[:n]
    C = on(d, f, r, h, i, 1.02)
    dn = np.column_stack([g.normal(0, .15, n), g.normal(0, .15, n), -np.ones(n)])
    for q in range(n if not k.lod else 0):
        k.tube([C[q] + [0, 0, .035], C[q] - [0, 0, .012]], [.001, .0035], Mat("leaf", a, .6, wear=0), 4, detail=True)
    blooms(k, C - [0, 0, .010], -dn, .024, 4, (a,), cup=-.25, wide=.7, seed=4, share=.6)
    blooms(k, C - [0, 0, .014], dn, .017, 4, (b,), cup=.9, wide=1.1, seed=5, share=.6)


@kind("camellia", 5, YARDS, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def camellia(k):
    """a dense dark shrub with polished leaves and full flowers, some of them on the ground"""
    r, h, n, c = k.each([(.5, 1.3, 11, ("#c8283c", "#d83a4a")), (.6, 1.7, 16, ("#e88aa0", "#f0a4b4")), (.42, 1.1, 8, ("#f0ece2", "#f5f1e8")), (.55, 1.5, 13, ("#d84a6a", "#e8a0b0")), (.7, 2.1, 17, ("#b81e32", "#c8283c"))])
    g = np.random.default_rng((k.seed, 1))
    trunk(k, [(0, 0, 0), (.02, .01, .2), (0, 0, .4)], .03, .02)
    d, f = mound(k, r, h * .92, "laurel", 1, "#e8ece0", "#8c9884", .62, 1.1)
    for i in range(n):
        q = int(g.integers(8, 110))
        double(k, on(d, f, r, h * .92, np.array([q]), 1.0)[0], d[q] + [0, 0, .2], g.uniform(.034, .046), c, seed=30 + i)
    for i in range(5):
        a, q = g.uniform(0, TAU), r * g.uniform(.7, 1.2)
        double(k, (q * math.cos(a), q * math.sin(a), .008), (0, 0, 1), .038, c if i % 2 else ("#a8684a",), ((1, 9, 86), (.6, 6, 70)), seed=60 + i)


@kind("rhododendron", 4, YARDS, "flowers", scale=(.85, 1.3), budget=8000, grown=True)
def rhododendron(k):
    """long leaves in whorls and heads of a dozen bells"""
    r, h, n, c = k.each([(.55, 1.0, 13, ("#c84a8a", "#d8649c")), (.7, 1.35, 19, ("#e8a0b8", "#f0c0cc")), (.5, .9, 11, ("#a83a9a", "#b84fae")), (.62, 1.2, 14, ("#e8562c", "#f0784a"))])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "laurel", 1, "#f4f6e4", "#a0a890", .85, 1.0, n=64)
    for i in g.permutation(44)[:n]:
        c0 = d[i] * [r, r, h] * f[i] * 1.0
        b = unit(ball(11 if n < 19 else 8, .0, g) + d[i] * .5)
        blooms(k, c0 + b * .045, b, .030, 5, c, cup=.5, wide=.95, seed=40 + int(i), share=.6)


@kind("ceanothus", 3, YARDS | {"park": 1.5, "tree_bed": 1}, "flowers", scale=(.8, 1.3), budget=8000, grown=True)
def ceanothus(k):
    """California lilac: small dark leaves under a haze of blue"""
    r, h, n, c = k.each([(.65, 1.0, 85, ("#6077b8", "#7288c4", "#5068a4")), (.9, .7, 110, ("#7a8fc8", "#8c9fd0", "#667cb4")), (.5, 1.4, 75, ("#5063ac", "#6074ba"))])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, ("ceanothus", "box"), 1, "#e6eadc", "#8c9884", .72, 1.55, share=.58)
    n = round(n * 1.7) if not k.lod else n
    d, f = ball(n, .0, g), .84 + .12 * g.random(n)
    C, e = d * [r, r, h] * f[:, None], unit(d + [0, 0, .45] + g.normal(0, .3, (n, 3)))
    x = unit(np.cross(e, g.normal(0, 1, (n, 3))))
    y, L = np.cross(e, x), g.uniform(.06, .11, n)
    T = np.array([lin(q) for q in c])[g.integers(0, len(c), n)] * g.uniform(.95, 1.35, (n, 1))
    with k.rounded(lambda V: V / np.array([r, r, h]) ** 2, .7):
        if k.lod:
            for q in (x, y):
                cards(k, "twig_echium_0", C, e, q, L * 1.7, np.clip(T * 5, 0, 1.6), 1, 0)
        else:                                                                              # each panicle a dozen tufts round its stalk, narrower towards the tip
            m = 12
            s, a = (np.arange(m) + g.random((n, m))) / m, g.uniform(0, TAU, (n, m))
            o = np.cos(a)[..., None] * x[:, None] + np.sin(a)[..., None] * y[:, None]
            P = C[:, None] + e[:, None] * (s * L[:, None])[..., None] + o * (.017 * (1 - .75 * s))[..., None]
            w, up = g.uniform(.013, .021, n * m), unit((e[:, None] * .6 + o * g.uniform(.2, 1, (n, m, 1))).reshape(-1, 3))
            cards(k, "floret_0", P.reshape(-1, 3) - up * (w / 2)[:, None], up, o.reshape(-1, 3) + g.normal(0, .4, (n * m, 3)), w, (T[:, None] * g.uniform(.75, 1.25, (n, m, 1))).reshape(-1, 3), 1, 0)


@kind("mexican_sage", 3, YARD | {"tree_bed": 2}, "flowers", scale=(.85, 1.25), budget=7500, grown=True)
def mexican_sage(k):
    """grey leaves and arching wands of violet velvet, whiter towards the tip"""
    r, h, n = k.each([(.45, .5, 20), (.6, .62, 30), (.38, .42, 14)])
    g = np.random.default_rng((k.seed, 1))
    mound(k, r, h, "salvia", 2, "#dcdcd0", "#6a7064", .8, 1.35, up=.8, out=.6, share=.56)
    d = ball(n, .15, g)
    for i in range(n):
        a = d[i] * [r, r, h] * .8
        L = g.uniform(.35, .55)
        P = spline([a, a + unit(d[i] + [0, 0, .7]) * L * .5, a + unit(d[i] + [0, 0, .25]) * L], 5)
        k.tube(P, .0028, GREEN, 4, detail=i % 3 > 0)
        m = 26
        t = np.linspace(.25, 1, m)
        o = unit(g.normal(0, 1, (m, 3)))
        blooms(k, along(P, t) + o * .009 * (1.2 - .6 * t)[:, None], o, .014, 3, ("#6a3aa8", "#7f4fbc", "#5a2f94", "#d8cfe4"), cup=.3, wide=1.1, seed=30 + i, share=.3)


@kind("princess_flower", 4, YARDS, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def princess_flower(k):
    """Tibouchina: velvet leaves with red edges, wide violet flowers; looks 1 and 3 are small trees"""
    tree = k.n % 2
    r, h, z0, n = k.each([(.55, 1.2, .1, 20), (.7, .9, 1.0, 26), (.45, .95, .08, 14), (.85, 1.05, 1.2, 32)])
    g = np.random.default_rng((k.seed, 1))
    trunk(k, [(0, 0, 0), (.04, .02, z0 * .6), (0, 0, z0 + h * .35)], .035 if tree else .02, .018)
    if tree:
        for a in (0, 2.1, 4.2):
            trunk(k, [(0, 0, z0 * .9), (r * .4 * math.cos(a), r * .4 * math.sin(a), z0 + h * .3), (r * .7 * math.cos(a), r * .7 * math.sin(a), z0 + h * .6)], .018, .006, n=6)
    d, f = mound(k, r, h, "velvet", 1, "#e4e8d8", "#acb898", .72, 1.0, z0=z0, low=-.35 if tree else -.05, hang=bool(tree))
    i = g.permutation(150)[:n]
    blooms(k, on(d, f, r, h, i, 1.0) + [0, 0, z0 if tree else 0], d[i] + [0, 0, .3] + g.normal(0, .2, (n, 3)), .045, 5, ("#5a2ab0", "#6a38c0", "#4a2298"), cup=.12, wide=1.15, seed=4, share=.7, eye="#e8d8e0", eye_r=.12)


@kind("angel_trumpet", 4, YARDS, "flowers", scale=(.85, 1.2), budget=8000, grown=True)
def angel_trumpet(k):
    """Brugmansia: a small tree with hanging trumpets as long as a hand, peach, yellow or white"""
    H, r, n, c = k.each([(1.9, .75, 15, "#f0b88a"), (2.3, .9, 22, "#f0d88a"), (1.6, .6, 11, "#f2eee2"), (2.1, .85, 18, "#e8a0a0")])
    g = np.random.default_rng((k.seed, 1))
    for i in range(3):
        a = i * 2.2 + .4
        trunk(k, [(.03 * math.cos(a), .03 * math.sin(a), 0), (.12 * math.cos(a), .12 * math.sin(a), H * .4), (r * .5 * math.cos(a), r * .5 * math.sin(a), H * .78), (r * .75 * math.cos(a), r * .75 * math.sin(a), H * .92)], .035, .012)
    d = ball(190, -.25, g)
    f = g.uniform(.45, 1, 190) ** .5
    C = d * [r, r, H * .26] * f[:, None] + [0, 0, H * .80]
    fol(k, C, d * [1, 1, .3] + [0, 0, -.1] + g.normal(0, .35, (190, 3)), .23, .23, ("#5f8a3f", "#73a04c", "#4f7834", "#8aa858"), shape=EGG, curl=.45, nt=3, light=.5 + .6 * f, seed=3)
    m = Mat("leaf", "#ffffff", .7, wear=0, dirt=.03, var=.03, dust=0)
    t0, ang = lin(c), np.arange(n) * 2.39996
    for i in range(n):
        q = r * (.35 + .6 * math.sqrt((i + .5) / n))
        x, y, z = q * math.cos(ang[i]), q * math.sin(ang[i]), H * g.uniform(.66, .86)
        l, s = g.uniform(.20, .27), 10 if k.lod < 2 else 6
        with k.at(x, y, z, rx=g.uniform(-14, 14), ry=g.uniform(-14, 14)):
            wide = lambda u, v: np.interp(v, [0, .2, .6, .85, 1], [.008, .011, .018, .035, .062]) * (1 + .12 * np.cos(5 * u * TAU) * v ** 3)  # noqa: E731
            k.grid(lambda u, v, l=l: (wide(u, v) * np.cos(u * TAU), wide(u, v) * np.sin(u * TAU), -l * v - .01 * np.cos(5 * u * TAU) * v ** 4), s, 5 if k.lod < 2 else 2, m, closed_u=True,
                   tint=lambda u, v: lin("#7f9a4a") * (1 - np.clip(v * 3, 0, 1))[:, None] + t0 * np.clip(v * 3, 0, 1)[:, None], thick=.0008 if not k.lod else 0)
            k.tube([(0, 0, .04), (0, 0, -.005)], .004, GREEN, 5, detail=True)


@kind("dahlias", 5, YARDS | {"tree_bed": 1.5}, "flowers", scale=(.85, 1.2), budget=8000, grown=True)
def dahlias(k):
    """the city's own flower: full heads as large as a plate or a ping-pong ball"""
    r, h, n, s, c, tip = k.each([(.34, .62, 9, .062, ("#c8283c", "#a81e32"), None), (.42, .8, 11, .085, ("#f0a83a", "#f0c05a"), "#e8641c"), (.3, .5, 12, .042, ("#8a2a8a", "#a83a9c"), None), (.4, .75, 8, .098, ("#f0c8d0", "#e8a4b8"), "#f5ece4"), (.36, .66, 13, .046, ("#e8562c", "#d83a28"), "#f0b43a")])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "dahlia", 3, "#d2d4c4", "#8c927c", .62, 1.2)
    for i in range(n):
        q = int(g.integers(0, 80))
        a = d[q] * [r, r, h] * f[q]
        t = a * [1.08, 1.08, 1] + [0, 0, g.uniform(.08, .2)]
        k.tube([a * .8, t], .004, GREEN, 5)
        double(k, t, d[q] * [1, 1, .4] + [0, 0, .7], s * g.uniform(.85, 1.15), c, ((1, 13, 92), (.86, 11, 68), (.62, 9, 45), (.36, 6, 20)), w=.21, seed=30 + i, tip=tip)


@kind("sunflowers", 4, YARDS | {"tree_bed": 1.5}, "flowers", scale=(.85, 1.2), budget=7500, grown=True)
def sunflowers(k):
    """a few taller than a man; look 2 small ones with many heads, look 3 hangs its head, full of seeds"""
    n, H, R = k.each([(3, 1.75, .10), (5, 2.1, .12), (6, 1.1, .06), (3, 1.9, .13)])
    g = np.random.default_rng((k.seed, 1))
    old = k.n == 3
    for i in range(n):
        x, y, h = (i - (n - 1) / 2) * .26 + g.uniform(-.05, .05), g.uniform(-.12, .12), H * g.uniform(.8, 1.08)
        face = unit(np.array([g.uniform(-.4, .4), -1, .35 if not old else -.9]))
        P = spline([(x, y, 0), (x + g.normal(0, .035), y + g.normal(0, .03), h * .5), (x, y, h * .93), np.array([x, y, h]) + face * .05], 5)
        k.tube(P, np.linspace(.015, .009, len(P)), Mat("straw", "#7f9a4a" if not old else "#9a8a50", .85, wear=0), 7)
        m = 15
        t, a = np.linspace(.08, .92, m), np.arange(m) * 2.39996
        if k.lod:
            fol(k, along(P, t), np.column_stack([np.cos(a), np.sin(a), .55 - .5 * t]), (.30 - .13 * t) * h / 1.7, .43, ("#5a8a3a", "#6a9a46", "#4d7a32") if not old else ("#8a8a4a", "#7a7038"), shape=EGG, curl=.45, nt=3, seed=20 + i, share=.7)
        else:                                                                              # rough hearts on long stalks, the lower ones hang and turn yellow
            for j, (p, u, b) in enumerate(zip(along(P, t), t, a)):
                L = (.29 - .15 * u) * h / 1.7 * g.uniform(.85, 1.15)
                d = np.array([math.cos(b), math.sin(b), .75 - .35 * u])
                e = p + unit(d) * L * .42
                k.tube([p, p + unit(d + [0, 0, .25]) * L * .24, e], [.0042, .0034, .0028], GREEN.but(tint=lin("#7f9a4a" if not old else "#8a7f48")), 4, simplify=False)
                sprig(k, f"heart_{j % 3}", e - unit(d) * L * .02, d * [1, 1, 0] + [0, 0, .12 - .5 * (1 - u) * (1.6 if old else 1)], L, (g.normal(0, .3), g.normal(0, .3), 1), .30 + .25 * (1 - u), .22, lin("#a9c47e" if not old else "#b8a060") * g.uniform(.70, 1.05) if j > 1 or old else lin("#d8cc6a") * .9, 4, wide=1.3)
        c = P[-1]
        r = R * g.uniform(.85, 1.1)
        e1 = unit(np.cross(face, (0, 0, 1)))
        e2 = np.cross(e1, face)
        b = np.arange(20) * TAU / 20
        o = np.cos(b)[:, None] * e1 + np.sin(b)[:, None] * e2
        fol(k, c + o * r * .85, o + face * .15, r * .85, .17, ("#f0b41c", "#f0c43a", "#e8a414") if not old else ("#b8862c", "#8a6a2c"), up=face, curl=-.1 if not old else -.6, nt=2, mat=PETAL, seed=40 + i, share=.8)
        k.grid(lambda u, v, c=c, r=r, e1=e1, e2=e2, face=face: c + e1 * (np.cos(u * TAU) * r * .95 * v)[:, None] + e2 * (np.sin(u * TAU) * r * .95 * v)[:, None] + face * (.012 + .012 * (1 - v ** 2))[:, None], 18, 4, Mat("soil", "#4a2f1a", .9, wear=0), closed_u=True,
               tint=lambda u, v: lin("#6a4a22") * (1 - v)[:, None] + lin("#2f1d10") * v[:, None])


# ------------------------------------------------------------------ large leaves and strange ones
@kind("strelitzia", 5, YARD | {"tree_bed": 2, "front_yard": 5}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def strelitzia(k):
    """bird of paradise: grey paddles on long stalks, orange and blue beaks. Look 4 is the giant one, white and as tall as a room"""
    n, H, f = k.each([(22, .85, 5), (32, 1.05, 8), (16, .7, 3), (26, .95, 0), (14, 2.3, 3)])
    big = k.n == 4
    g = np.random.default_rng((k.seed, 1))
    a = np.arange(n) * 2.39996
    q = np.sqrt((np.arange(n) + .5) / n)
    B = np.column_stack([np.cos(a), np.sin(a), 0 * a]) * (q * (.16 if not big else .2))[:, None]
    T = np.column_stack([np.cos(a) * q, np.sin(a) * q, 0 * a]) * (.42 if not big else .55) + [0, 0, 1] * (H * g.uniform(.6, .85, n))[:, None]
    for i in range(n):
        k.tube([B[i], (B[i] + T[i]) / 2 + [0, 0, .04], T[i]], [.010 if not big else .03, .007 if not big else .02, .005 if not big else .011], GREEN.but(tint=lin("#7f9468")), 5)
    D = np.column_stack([np.cos(a) * q * .9, np.sin(a) * q * .9, 0 * a + .9]) + g.normal(0, .12, (n, 3))
    fol(k, T, D, .36 if not big else .95, .19 if not big else .22, ("#6f8f68", "#7f9f74", "#5f8058"), up=np.column_stack([-np.cos(a), -np.sin(a), 0 * a + .3]), curl=.12 if not big else .3, fold=.35, nt=5, seed=3, share=.8)
    for i in range(f):
        b = i * 2.39996 + 1
        t = np.array([math.cos(b) * .30, math.sin(b) * .30, H * g.uniform(.9, 1.1)]) * ([1, 1, 1] if not big else [.7, .7, .8])
        o = np.array([math.cos(b), math.sin(b), .12])
        k.tube([(math.cos(b) * .08, math.sin(b) * .08, 0), t * [.8, .8, .6], t], .0075, GREEN, 6)
        k.tube([t, t + o * .06, t + o * .19], [.009, .013, .002], Mat("leaf", "#7a5a5a" if not big else "#3a3a4a", .5, wear=0), 7)
        m = np.arange(5)
        fol(k, t + o * .035 + o * (m * .012)[:, None], np.column_stack([o[0] * (.1 + .22 * m), o[1] * (.1 + .22 * m), np.ones(5)]), .10, .13, ("#f0861c", "#f5962a") if not big else ("#eceae4",), curl=-.1, shape=LANCE, nt=2, mat=PETAL, seed=50 + i, share=1)
        k.tube([t + o * .05, t + o * .06 + [0, 0, .05], t + o * .13 + [0, 0, .075]], [.004, .004, .001], Mat("leaf", "#2a48c0", .5, wear=0), 5)


@kind("tree_fern", 5, YARDS, "greens", scale=(.85, 1.2), budget=8000, grown=True)
def tree_fern(k):
    """a trunk of brown fibres and a parasol of fronds, 1.5 to 3 m high"""
    H, n, L = k.each([(.95, 15, 1.05), (1.6, 17, 1.25), (.55, 13, .9), (2.1, 18, 1.35), (1.25, 14, 1.15)])
    g = np.random.default_rng((k.seed, 1))
    ph = k.u(0, 9)
    rad = lambda u, v: .10 + .03 * (1 - v) + .012 * np.sin(u * 9 * TAU + v * 30) + .008 * np.sin(v * 70 + ph)  # noqa: E731
    k.grid(lambda u, v: (rad(u, v) * np.cos(u * TAU) + .05 * np.sin(v * 2), rad(u, v) * np.sin(u * TAU), v * H), 20, 14 if not k.lod else 4, Mat("wood_grey", "#403228", .98, wear=0, dirt=.35), closed_u=True)
    stub = Mat("wood_grey", "#5f4a38", .95, wear=0, dirt=.2, var=.12)
    for i in range(int(H * (48 if not k.lod else 10))):                                   # what is left of last years' fronds, in a spiral all the way up
        v = (i + .5) / int(H * (48 if not k.lod else 10))
        a = i * 2.39996
        o = np.array([math.cos(a), math.sin(a), 0])
        q = np.array([.05 * math.sin(v * 2), 0, v * H]) + o * float(rad(a / TAU % 1, v)) * .93
        l = g.uniform(.045, .095)
        k.tube([q, q + o * l * .55 + [0, 0, l * .75], q + o * l * .75 + [0, 0, l * 1.35]], [.014, .011, .004] if not k.lod else [.024, .018, .006], stub, 3)
    top = np.array([.05 * math.sin(2), 0, H])
    m = 17 if not k.lod else 7
    P, D, W, li, up = [], [], [], [], []
    for i in range(n if not k.lod else n - 4):
        a = i * 2.39996 + g.uniform(-.2, .2)
        rise = np.interp(i / n, [0, 1], [1.15, .35]) + g.uniform(-.1, .1)
        o = np.array([math.cos(a), math.sin(a), 0])
        t = np.linspace(0, 1, 9)
        R = top + o * (L * (np.sin(t * 1.5) * (.55 + .35 * (1 - rise))))[:, None] + [0, 0, 1] * (L * (rise * .55 * np.sin(t * 2.2) - .28 * t ** 2.4))[:, None]
        k.tube(R, np.linspace(.011, .002, 9), Mat("straw", "#7a7a3f", .8, wear=0), 5)
        s = np.linspace(.12, .98, m)
        Q = along(R, s)
        T = unit(np.gradient(Q, axis=0))
        side = unit(np.cross(T, (0, 0, 1)))
        for e in (-1, 1):
            P.append(Q), D.append(side * e + T * .35 - [0, 0, .12]), W.append(L * .24 * np.sin(np.clip(s * 1.02 + .08, 0, 1) * math.pi) ** .7 + .02), li.append(.65 + .5 * s), up.append(np.cross(side, T))
    fol(k, np.concatenate(P), np.concatenate(D), np.concatenate(W), .13 if not k.lod else .24, k.each([("#5f9a3c", "#6faa48"), ("#558c38", "#66a044"), ("#6fa84a", "#80b858"), ("#4f8434", "#5f963e"), ("#649e40", "#78ae50")]), up=np.concatenate(up), curl=.25, fold=.1, shape=LANCE, nt=2, light=np.concatenate(li), seed=3, share=1)
    for i in range(6):                                                                     # old fronds hang down along the trunk
        a = i * 1.05 + .5
        o = np.array([math.cos(a), math.sin(a), 0])
        P_ = spline([top, top + o * .22 + [0, 0, .02], top + o * .26 - [0, 0, H * .35], top + o * .20 - [0, 0, H * .62]], 5)
        k.tube(P_, .004, Mat("straw", "#8a6a42", .9, wear=0), 4)
        s = np.arange(3, len(P_))
        for e in (-1, 1):
            fol(k, P_[s], np.column_stack([-o[1] * e * np.ones(len(s)), o[0] * e * np.ones(len(s)), -np.ones(len(s))]), .10, .15, ("#8a6a42", "#775a38"), nt=2, seed=60 + i * 2 + (e > 0), share=.5, shape=LANCE)


@kind("banana_plant", 4, YARDS, "greens", scale=(.85, 1.2), budget=8000, grown=True)
def banana_plant(k):
    """leaves as long as a man, torn by the wind; look 3 is the red Abyssinian one"""
    st, red = k.each([(((0, 0, 1.25, 8),), 0), (((0, 0, 1.6, 8), (.35, .2, .9, 6)), 0), (((0, 0, .8, 7), (-.25, .2, .6, 5), (.2, .3, .5, 4)), 0), (((0, 0, .9, 9),), 1)])
    g = np.random.default_rng((k.seed, 1))
    pal = ("#6fa03c", "#82b048", "#5f9034") if not red else ("#6a3a34", "#7a4a3a", "#5a6a34")
    sd = 20
    for x, y, h, n in st:
        k.tube([(x, y, 0), (x, y, h * .5), (x + .02, y, h)], [.10 * h ** .4, .075 * h ** .4, .045], Mat("straw", "#8f9a5a" if not red else "#7a4038", .7, wear=.1, dirt=.3), 12)
        for i in range(n):
            a, L = i * 2.39996 + x * 9, h * g.uniform(.85, 1.1) + .25
            up = np.interp(i / n, [0, 1], [.95, .2])
            o = np.array([math.cos(a), math.sin(a), 0])
            t = np.linspace(0, 1, 10)
            R = np.array([x + .02, y, h * .93]) + o * (L * np.sin(t * (1.75 - up * .6)) * .62)[:, None] + [0, 0, 1] * (L * (up * 1.05 * t + .22 * np.sin(t * 3) - .75 * (1.05 - up * .6) * t ** 2.2))[:, None]
            k.tube(R, np.linspace(.018, .004, 10), Mat("straw", "#a9b86a" if not red else "#8a4a40", .6, wear=0), 5)
            m = 15 if not k.lod else 6
            s = np.linspace(.2, .97, m)
            Q = along(R, s)
            T = unit(np.gradient(Q, axis=0))
            side = unit(np.cross(T, (0, 0, 1)))
            w = L * .17 * np.sin(np.clip(s * .98 + .02, 0, 1) * math.pi) ** .45 + .01
            for e in (-1, 1):                                                              # strips beside each other: torn along the veins
                sd += 1
                fol(k, Q, side * e + T * .28 + [0, 0, .25], w, L * .77 / m * .58 / w, pal, up=np.cross(side, T), curl=.45, fold=.05, shape=lambda v: np.where(v < .97, 1, .7), nt=2, seed=sd, share=1, light=np.full(m, 1 + .12 * e))


@kind("pampas_grass", 3, YARDS | {"park": .6, "alley": .5}, "greens", scale=(.8, 1.2), budget=7500, grown=True)
def pampas_grass(k):
    """a fountain of thin blades with plumes like foxtails high above"""
    n, H, f = k.each([(230, 1.1, 9), (250, 1.35, 13), (200, .9, 5)])
    g = np.random.default_rng((k.seed, 1))
    a, q = g.uniform(0, TAU, n), g.uniform(.15, 1, n)
    fol(k, np.column_stack([np.cos(a), np.sin(a), 0 * a]) * (.16 * q)[:, None], np.column_stack([np.cos(a) * q * .75, np.sin(a) * q * .75, 0 * a + 1]), H * g.uniform(.8, 1.15, n), .007, ("#8aa05a", "#9aae6a", "#7a9250", "#b8b078"), up=np.column_stack([-np.cos(a), -np.sin(a), 0 * a + .3]), curl=.62, fold=.1, shape=lambda t: 1 - t ** 2.5 * .9, nt=4, mat=BLADE, light=.6 + .5 * q, share=.28, seed=3)
    for i in range(f):
        b, l = i * 2.39996, g.uniform(.38, .55)
        o = np.array([math.cos(b), math.sin(b), 0]) * g.uniform(.1, .3)
        t = o + [0, 0, H * g.uniform(1.3, 1.6)]
        k.tube([o * .2, o * .6 + [0, 0, H * .8], t], .005, Mat("straw", "#b8a878", .8, wear=0), 5)
        m = 34 if not k.lod else 9
        s = np.linspace(0, 1, m)
        e = np.array([o[0], o[1], 1.2]) / 1.3
        c = np.arange(m) * 2.39996
        fol(k, t - e * .05 + e * (l * s)[:, None], np.column_stack([np.cos(c), np.sin(c), 0 * c + 1.1]), .15 * (1.1 - .6 * s), .14, ("#e4d8bc", "#ece2ca", "#d4c4a0"), curl=.5, shape=LANCE, nt=2, seed=20 + i, share=1)


@kind("bamboo_clump", 4, YARDS, "greens", scale=(.85, 1.15), budget=8000, grown=True)
def bamboo_clump(k):
    """culms up to 3.4 m, golden, green or black"""
    n, H, R, c = k.each([(13, 2.7, .28, "#b8a84a"), (19, 3.3, .4, "#7f9a4a"), (11, 2.3, .22, "#2f2a24"), (24, 3.0, .5, "#9aa44a")])
    g = np.random.default_rng((k.seed, 1))
    P, D = [], []
    for i in range(n):
        a, q, h = i * 2.39996, R * math.sqrt((i + .5) / n), H * g.uniform(.7, 1.05)
        o = np.array([math.cos(a), math.sin(a), 0])
        S = spline([o * q, o * (q + .05) + [0, 0, h * .5], o * (q + .22 * g.uniform(.4, 1.5)) + [0, 0, h]], 6)
        k.tube(S, np.linspace(.014, .004, len(S)), Mat("straw", c, .35, wear=.1, dirt=.2, var=.15), 6)
        at = lambda z, S=S: np.column_stack([np.interp(z, S[:, 2], S[:, w]) for w in range(3)])  # noqa: E731
        for z in np.arange(.2, h * .8, .3) if not k.lod else ():
            p = at(np.array([z]))[0]
            k.tube([p - [0, 0, .004], p + [0, 0, .004]], .0155 * (1 - z / h * .5), Mat("straw", "#d8d0a0", .5, wear=0), 6, detail=True)
        for z in g.uniform(.3, .97, 9 if not k.lod else 3) * h:
            e = unit(np.array([g.normal(), g.normal(), g.uniform(-.1, .7)]))
            sprig(k, "twig_bamboo_0" if g.random() < .5 else "twig_bamboo_1", at(np.array([z]))[0], e, g.uniform(.30, .46) * (1 + .5 * bool(k.lod)), (0, 0, 1), .45, .2, "#a6a88a", 2)
        m = min(18, 330 // n)
        z, b = h * g.uniform(.28, 1, m) ** .8, g.uniform(0, TAU, m)
        e = np.column_stack([np.cos(b), np.sin(b), g.uniform(-.1, .5, m)])
        P.append(at(z) + e * g.uniform(.02, .22, m)[:, None]), D.append(e * [.8, .8, .3] - [0, 0, .25])
    fol(k, np.concatenate(P), np.concatenate(D), .13, .085, ("#6f9a3f", "#80aa4a", "#5f8a36", "#a0ae58"), shape=LANCE, curl=.5, nt=2, share=.28, seed=3)


@kind("horsetail", 3, YARDS | {"tree_bed": 1.5}, "greens", scale=(.9, 1.15), budget=5500, grown=True)
def horsetail(k):
    """straight green rods, close together, as architects plant them: cards with a dozen rods each, turned every way"""
    n, H, a, b = k.each([(70, .92, .5, .13), (62, 1.12, .30, .22), (84, .78, .7, .12)])
    g = np.random.default_rng((k.seed, 1))
    with k.rounded(lambda V: np.column_stack([V[:, 0] / a * .5, V[:, 1] / b * .5, .25 + V[:, 2] / H * .7]), .8):
        for i in range((n, n // 2, n // 6)[k.lod]):
            x, y, h, t = g.uniform(-a, a) * .92, g.uniform(-b, b) * .9, H * g.uniform(.74, 1.06), g.uniform(0, math.pi)
            w, c = .065 * (1, 1.3, 2.2)[k.lod], np.array([math.cos(t), math.sin(t), 0])
            p, l = np.array([x, y, -.01]), np.append(g.normal(0, .03, 2), 1) * h
            f, m = np.array([-c[1], c[0], 0]) * g.normal(0, .03), (3, 2, 2)[k.lod]           # each a little bent and hollow, so that no card is seen as a board
            V = np.array([p + c * w * u * (1 + .1 * v) + l * v + f * (v * v + .5 * u * u) for v in np.linspace(0, 1, m) for u in (-1, 0, 1)[::1 if k.lod == 0 else 2]])
            q = 3 if k.lod == 0 else 2
            F = np.array([[i_ + j * q, i_ + 1 + j * q, i_ + 1 + (j + 1) * q, i_ + (j + 1) * q] for j in range(m - 1) for i_ in range(q - 1)])
            uv = np.array([(u, v) for v in np.linspace(0, 1, m) for u in np.linspace(0, 1, q)])[F.reshape(-1)]
            k.add(V, F, Mat(label=f"twig_horsetail_{i % 2}", rough=.6, wear=0, dirt=0, cut=True, var=.10), uv, tint=lin("#ffffff") * g.uniform(.78, 1.12), sharp=180, solid=False)


@kind("prickly_pear", 4, YARDS | {"front_yard": 2}, "greens", scale=(.8, 1.25), budget=8000, grown=True)
def prickly_pear(k):
    """pads that grow out of pads, with red fruit; it fills the corner of many a yard"""
    n, s, c = k.each([(17, .14, "#7f9468"), (21, .15, "#8a9e78"), (12, .11, "#8a9a96"), (21, .17, "#70885c")])
    g = np.random.default_rng((k.seed, 1))
    m = Mat("leather", "#ffffff", .55, wear=.1, dirt=.15, var=.08)
    pads = [(np.array([x * s, y * s, -.01]), unit(np.array([x * .3, y * .3, 1.0])), a, s * 1.1) for x, y, a in ((0, 0, 0.0), (1.5, .5, .5), (-1.4, .7, -.6))]
    for i in range(3, n):
        for _ in range(30):
            b, d, y, r = pads[int(g.integers(0, len(pads)))]
            t = g.uniform(-1.0, 1.0)
            S = unit(np.cross((math.cos(y), math.sin(y), 0), d))
            e = unit(d * math.cos(t) + S * math.sin(t) + [0, 0, .25])
            p = b + d * r + (d * math.cos(t) + S * math.sin(t)) * r * .93
            if all(np.linalg.norm(p + e * r - (q[0] + q[1] * q[3])) > r * 1.0 for q in pads) and p[2] < s * 5:
                pads.append((p, e, y + g.uniform(-.9, .9), s * g.uniform(.75, 1.05)))
                break
    t0 = lin(c)
    for i, (b, d, y, r) in enumerate(pads):
        x = np.array([math.cos(y), math.sin(y), 0])
        N = unit(x - d * (x @ d))
        S = np.cross(d, N)
        k.grid(lambda u, v, b=b, d=d, r=r, N=N, S=S: b + d * (r * (1 - np.cos(v * math.pi)))[:, None] + S * (np.cos(u * TAU) * r * .78 * np.sin(v * math.pi) ** .85)[:, None] + N * (np.sin(u * TAU) * r * .13 * np.sin(v * math.pi) ** .6)[:, None],
               14, 9, m, closed_u=True, solid=True, tint=t0 * g.uniform(.85, 1.15), sharp=80)
        if not k.lod:                                                                      # spines
            q = 20
            u, v = g.uniform(0, 1, q), g.uniform(.12, .92, q)
            sg = np.where(g.random(q) < .5, 1, -1)
            p = b + d * (r * (1 - np.cos(v * math.pi)))[:, None] + S * ((u * 2 - 1) * r * .7 * np.sin(v * math.pi))[:, None] + N * (sg * r * .11)[:, None]
            fol(k, p, N * sg[:, None] + g.normal(0, .5, (q, 3)), .022, .05, ("#ece4c8",), nt=1, seed=100 + i)
        if i > n * .5 and k.n != 2:
            for j in range(3):
                t = (j - 1) * .5 + g.uniform(-.1, .1)
                e = unit(d * math.cos(t) + S * math.sin(t))
                p = b + d * r + e * r * .96
                k.tube([p - e * .01, p + e * .02, p + e * .05], [.010, .017, .011], Mat("leather", "#a8283c" if j % 2 else "#c8583a", .5, wear=0), 7)


@kind("column_cactus", 4, YARDS, "greens", scale=(.85, 1.2), budget=7000, grown=True)
def column_cactus(k):
    """ribbed columns, a group of barrels with gold spines, one old giant with arms"""
    g = np.random.default_rng((k.seed, 1))
    m, t0 = Mat("leather", "#ffffff", .6, wear=.05, dirt=.2, var=.08), lin(k.each(["#6f8f68", "#5f8450", "#7f9f6a", "#8aa088"]))
    serial = iter(range(200, 300))

    def col(P, r, ribs=9, spines=60):
        P = np.asarray(P, float)
        T = unit(np.gradient(P, axis=0))
        S = unit(np.cross(T, (0, 1, .01)))
        N = np.cross(S, T)

        top = 1 - r / np.linalg.norm(np.diff(P, axis=0), axis=1).sum()

        def fn(u, v):
            a = u * TAU
            e = np.clip((v - .62) / .38, 0, 1) * math.pi / 2
            v = np.where(v < .62, v / .62 * top, top + (1 - top) * np.sin(e))
            q = r * np.maximum(np.cos(e), .02) * (.84 + .16 * np.abs(np.cos(a * ribs / 2)))
            return along(P, v) + along(S, v) * (np.cos(a) * q)[:, None] + along(N, v) * (np.sin(a) * q)[:, None]
        k.grid(fn, ribs * (2 if k.lod else 4), (len(P) + 5, 5 if k.n == 3 else min(len(P) + 5, 11), 5)[k.lod], m, closed_u=True, sharp=50, tint=lambda u, v: t0[None] * (.62 + .5 * np.abs(np.cos(u * TAU * ribs / 2)))[:, None])
        sd = next(serial)
        if not k.lod:
            v, a = g.uniform(.02, .95, spines), g.integers(0, ribs, spines) / ribs
            p = fn(a, v)
            fol(k, p, unit((p - along(P, v)) * [1, 1, .3] + .001) + g.normal(0, .5, (spines, 3)), r * .28, .04, ("#ece0b0", "#d8b850"), nt=1, seed=sd)
    if k.n == 0:
        for x, y, h, r in ((0, 0, 1.5, .065), (.16, .05, 1.1, .055), (-.13, .08, .8, .055), (.05, -.14, .5, .05), (-.10, -.10, 1.25, .06)):
            col(np.column_stack([np.linspace(x, x * 1.15, 8), np.linspace(y, y * 1.15, 8), np.linspace(0, h, 8)]), r, 7, 90)
    elif k.n == 1:
        for x, y, r in ((0, 0, .17), (.33, .06, .13), (-.29, .10, .14), (.10, -.27, .11), (-.16, -.24, .09), (.24, .30, .10)):
            rib = lambda u: np.abs(np.cos(u * TAU * 9))  # noqa: E731
            k.grid(lambda u, v, x=x, y=y, r=r: (x + r * (.88 + .12 * rib(u)) * np.sin(v * 2.6) * np.cos(u * TAU), y + r * (.88 + .12 * rib(u)) * np.sin(v * 2.6) * np.sin(u * TAU), r * .86 + r * .95 * np.cos(v * 2.6)), 36 if k.lod < 2 else 18, 9 if k.lod < 2 else 6, m, closed_u=True,
                   tint=lambda u, v: t0[None] * (.6 + .5 * rib(u))[:, None] + (lin("#c9a94a") - t0[None]) * np.clip(rib(u) * 6 - 5, 0, 1)[:, None] * .75)
            if not k.lod:                                                              # a star of gold spines every two centimetres along each rib
                nz = max(5, round(r * 52))
                a, v = np.repeat(np.arange(18) * TAU / 18, nz), np.tile(np.linspace(.12, 2.2, nz), 18) + g.normal(0, .02, 18 * nz)
                a, v = np.repeat(a, 2), np.repeat(v, 2)
                o = np.column_stack([np.cos(a) * np.sin(v), np.sin(a) * np.sin(v), np.cos(v)])
                fol(k, o * r * .985 + [x, y, r * .90], o * .8 + g.normal(0, .62, (len(a), 3)), .034, .15, ("#f0d870", "#fff4cc"), nt=1, seed=next(serial))
    elif k.n == 2:
        col(np.column_stack([np.zeros(12), np.zeros(12), np.linspace(0, 2.2, 12)]), .11, 11, 160)
        for s, z, h in ((1, .9, .8), (-1, 1.15, .6)):
            col(spline([(0, 0, z), (s * .24, 0, z + .02), (s * .32, 0, z + .22), (s * .32, 0, z + h)], 4), .075, 9, 90)
    else:
        for i in range(9):
            a, q, h = i * 2.39996, .24 * math.sqrt(i / 9), g.uniform(.25, .7)
            x, y = q * math.cos(a), q * math.sin(a)
            col(np.column_stack([np.linspace(x, x * 1.5, 6), np.linspace(y, y * 1.5, 6), np.linspace(0, h, 6)]), .038, 8, 40)


@kind("yucca", 4, YARDS | {"tree_bed": 1}, "greens", scale=(.85, 1.2), budget=8000, grown=True)
def yucca(k):
    """swords in heads on grey trunks; looks 1 and 3 in flower, look 3 without a trunk"""
    st, fl = k.each([(((0, 0, 1.3), (.22, .1, .8)), 0), (((0, 0, .9), (-.2, .12, .5), (.18, .2, 1.5)), 1), (((0, 0, 1.9), (.15, -.1, 1.2), (-.25, .05, .6)), 0), (((0, 0, .05), (.35, .1, .04)), 1)])
    g = np.random.default_rng((k.seed, 1))
    for j, (x, y, h) in enumerate(st):
        if h > .2:
            k.tube([(x * .5, y * .5, 0), (x * .8, y * .8, h * .5), (x, y, h)], [.075, .06, .05], Mat("wood_grey", "#8a7c6a", .95, wear=0, dirt=.3), 9)
        n = int(300 / len(st))
        d = ball(n, -.55 if h > .2 else -.05, g)
        fol(k, np.array([x, y, h]) + d * .04, d, .48, .034, k.each([("#6f8f5a", "#7f9d68"), ("#7a9470", "#8aa480"), ("#64864e", "#748f5c"), ("#7f9a8a", "#90a898")]), up=(0, 0, 1), curl=.08, fold=.5, shape=lambda t: np.interp(t, [0, .3, 1], [.7, 1, .05]), nt=3, mat=BLADE, light=.55 + .4 * (d[:, 2] + .5), share=.3, seed=5 + j)
        if fl and j == 0:
            k.tube([(x, y, h), (x, y, h + 1.15)], [.016, .006], GREEN, 6)
            m = 80
            t, a = np.linspace(.25, 1, m), np.arange(m) * 2.39996
            o = np.column_stack([np.cos(a), np.sin(a), 0 * a - .4])
            blooms(k, np.array([x, y, h + .25]) + [0, 0, .9] * t[:, None] + o * (.13 * (1.05 - t) + .02)[:, None], -o + [0, 0, -1.4], .026, 4, ("#f0ecd8", "#e8e4c4"), cup=-.8, wide=1.1, seed=9, share=.5)


@kind("aeonium", 5, YARD | {"tree_bed": 4, "front_yard": 4}, "greens", scale=(.8, 1.25), budget=8000, grown=True)
def aeonium(k):
    """rosettes on bare branching stems, green, red-edged or nearly black; look 3 in yellow flower"""
    n, R, H, c, tip = k.each([(19, .32, .36, ("#68833d", "#759048"), "#97833d"), (26, .44, .5, ("#3a1f28", "#4a2630"), "#4a572b"), (13, .22, .22, ("#758f55", "#839a64"), "#a4423d"), (19, .36, .4, ("#5b7e38", "#698a42"), None), (28, .5, .42, ("#687e42", "#57302b", "#341a21"), "#713030")])
    g = np.random.default_rng((k.seed, 1))
    for i in range(n):
        a, q = i * 2.39996, R * math.sqrt((i + .3) / n)
        h, r = H * (1 - .55 * (q / R) ** 2) * g.uniform(.8, 1.08), g.uniform(.062, .105)
        t = np.array([q * math.cos(a), q * math.sin(a), h])
        k.tube([(t[0] * .25, t[1] * .25, 0), (t[0] * .8, t[1] * .8, h * .55), t], [.010, .006, .007], Mat("wood_grey", "#75695a", .95, wear=0, dirt=.2), 6)
        N = unit(np.array([t[0], t[1], .55]))
        double(k, t, N, r, (c[i % len(c)],) if k.n == 4 else c, ((1, 12, 80), (.80, 10, 58), (.55, 7, 32)), w=.30, seed=20 + i, tip=tip, leaves=True)
        if k.n == 3 and i % 3 == 0:
            m = 40
            z, b = np.linspace(0, 1, m), np.arange(m) * 2.39996
            o = np.column_stack([np.cos(b), np.sin(b), 0 * b])
            k.tube([t, t + [0, 0, .22]], .006, GREEN, 5)
            blooms(k, t + [0, 0, .05] + [0, 0, .19] * z[:, None] + o * (.065 * (1.05 - z))[:, None], o + [0, 0, .5], .014, 5, ("#f0c828", "#e8b81c"), cup=.2, wide=1.05, seed=60 + i, share=.3)


@kind("ice_plant", 4, YARD | {"tree_bed": 3, "park": 1}, "flowers", scale=(.8, 1.3), budget=7000, grown=True)
def ice_plant(k):
    """a mat of fat three-sided fingers, red at the ends, with flowers of a hundred rays"""
    n, R, f, c = k.each([(640, .5, 9, ("#c83a9a", "#d84fa8")), (700, .62, 16, ("#d8c43a", "#e8d458")), (480, .38, 5, ("#e06ab0",)), (660, .55, 22, ("#b82a8a", "#d84fa8"))])
    g = np.random.default_rng((k.seed, 1))
    a, q = g.uniform(0, TAU, n), np.sqrt(g.uniform(0, 1, n)) * R * g.uniform(.8, 1.1, n)
    el = k.each([.8, .6, 1, .75])
    P = np.column_stack([q * np.cos(a), q * np.sin(a) * el, g.uniform(.005, .05, n) * (1.15 - q / R).clip(.3, 1) + .004])
    D = np.column_stack([g.normal(0, 1, n), g.normal(0, 1, n), g.uniform(.3, 1.5, n)])
    fol(k, P, D, .065, .11, ("#6f9a4a", "#7faa58", "#8a9a4a", "#5f8a42"), curl=-.25, fold=.9, shape=lambda t: np.interp(t, [0, .5, .85, 1], [.8, 1, .7, .1]), nt=2, seed=3, tip="#a8503a" if k.n in (0, 3) else None, share=.34)
    b, w = np.arange(f) * 2.39996 + .3, np.sqrt((np.arange(f) + .5) / f) * R * .9
    blooms(k, np.column_stack([w * np.cos(b), w * np.sin(b) * el, g.uniform(.055, .08, f)]), np.column_stack([g.normal(0, .2, f), g.normal(0, .2, f), np.ones(f)]), .034, 18, c, cup=.15, wide=.8, seed=4, share=1, eye="#f0e08a", eye_r=.24)


@kind("blue_fescue", 4, YARD | {"tree_bed": 5}, "greens", scale=(.85, 1.2), budget=7000, grown=True)
def blue_fescue(k):
    """hedgehogs of thin blue grass, planted in rows by a designer; look 2 is black mondo grass, look 3 a yellow sedge"""
    S, c, L = k.each([(((-.26, 0), (.0, .05), (.27, -.02)), ("#8fa8a8", "#7f9a9c", "#a0b4b0"), .20), (((0, 0),), ("#8fa8a8", "#86a09c"), .26), (((-.18, .08), (.02, -.10), (.2, .1), (.0, .2)), ("#26242a", "#322c34"), .16), (((-.16, 0), (.18, .04)), ("#c8c45a", "#b8b84a", "#d8d480"), .28)])
    g = np.random.default_rng((k.seed, 1))
    n = int(560 / len(S))
    for j, (x, y) in enumerate(S):
        d = ball(n, .02, g)
        fol(k, np.array([x, y, 0]) + d * [.035, .035, .01], d + [0, 0, .35], L, .018, c, curl=.35, fold=.1, shape=lambda t: 1 - t ** 3 * .9, nt=3, mat=BLADE, light=.55 + .55 * d[:, 2] ** .5, share=.25, seed=5 + j)
        if k.n in (0, 1):
            for i in range(7):
                a = i * 2.4 + j
                k.tube([(x, y, 0), (x + .10 * math.cos(a), y + .10 * math.sin(a), L * 1.25), (x + .16 * math.cos(a), y + .16 * math.sin(a), L * 1.5)], [.001, .001, .003], Mat("straw", "#c8b888", .8, wear=0), 3, detail=True)


@kind("euphorbia", 4, YARD | {"tree_bed": 3}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def euphorbia(k):
    """blue-green bottle brushes that end in a yellow-green cloud; look 2 dark red"""
    n, H, R = k.each([(12, .5, .3), (15, .68, .40), (12, .45, .28), (9, .45, .22)])
    g = np.random.default_rng((k.seed, 1))
    pal = ("#7a9a88", "#8aa898", "#6a8a78") if k.n != 2 else ("#5a2f34", "#6a3a3a", "#4a4a38")
    for i in range(n):
        a, q = i * 2.39996, R * math.sqrt((i + .5) / n)
        o = np.array([math.cos(a), math.sin(a), 0])
        T = o * q + [0, 0, H * g.uniform(.75, 1.05)]
        S = np.array([o * q * .35, T * [.8, .8, .5], T])
        k.tube(S, .0042, GREEN if k.n != 2 else GREEN.but(tint=lin("#7a4038")), 5)
        m = 58 if n < 14 else 45
        t, b = np.linspace(.10, 1, m), np.arange(m) * 2.39996
        fol(k, along(S, t), np.column_stack([np.cos(b), np.sin(b), 0 * b + .25]), .095, .15, pal, shape=SPOON, curl=.45, nt=2, light=.4 + .65 * t, seed=20 + i, share=.4)
        if k.n != 3:
            e = ball(22, .0, g)
            blooms(k, T + e * [.062, .062, .05] + [0, 0, .02], e + [0, 0, .6], .0135, 3, ("#c8d04a", "#b8c43a", "#d8dc6a") if k.n != 2 else ("#c8a84a", "#a8b04a"), cup=.35, wide=1.25, seed=60 + i, share=.45, eye="#8a9a2a", eye_r=.35)


@kind("protea", 4, YARDS | {"tree_bed": 1.5}, "flowers", scale=(.85, 1.25), budget=8000, grown=True)
def protea(k):
    """shrubs from the Cape that grow here as at home: pincushions, king proteas, conebush in red and yellow"""
    r, h, n = k.each([(.42, .75, 14), (.55, 1.0, 7), (.45, .85, 26), (.5, .7, 20)])
    g = np.random.default_rng((k.seed, 1))
    d, f = mound(k, r, h, "cape", 0, "#e4e8d8" if k.n != 3 else "#f0dca0", "#6c7462" if k.n != 3 else "#807a5c", .75, 1.3, up=.9, out=.5, share=.56)
    for i, q in enumerate(g.permutation(90)[:n]):
        c, N = on(d, f, r, h, np.array([q]), 1.0)[0], unit(d[q] + [0, 0, .5])
        if k.n == 0:                                                                       # pincushion: a ball of curved pins
            b = unit(ball(46, -.1, g) + N * .35)
            fol(k, c + b * .012, b, .046, .04, ("#f07a2c", "#f0963c", "#e85a24"), up=N, curl=-.5, shape=lambda t: 1 + 0 * t, nt=2, mat=PETAL, seed=20 + i, share=.35, tip="#f0c84a")
        elif k.n == 1:
            double(k, c, N, .085, ("#e8a8b0", "#d8808c"), ((1, 14, 70), (.95, 12, 52), (.85, 9, 34)), w=.16, seed=20 + i, tip="#f0dcd8")
            b = unit(ball(24, .2, g) + N)
            fol(k, c + b * .01, b, .038, .10, ("#f0ece0", "#e8d8d0"), up=N, curl=0, nt=2, mat=PETAL, seed=60 + i, share=.4)
        else:
            double(k, c, N, .05, ("#b83a2c", "#c8583a") if k.n == 2 else ("#e8d44a", "#f0e07a"), ((1, 8, 60), (.8, 6, 34)), w=.24, seed=20 + i, tip="#8a2424" if k.n == 2 else "#c8a03a")


# ------------------------------------------------------------------ small trees of yards
@kind("lemon_tree", 5, YARDS | {"yard": 4, "front_yard": 1.5}, "greens", scale=(.85, 1.15), budget=8000, grown=True)
def lemon_tree(k):
    """a Meyer lemon, as every second yard has one: dark shine and yellow fruit all year; look 2 oranges, look 4 limes"""
    H, r, n, c = k.each([(1.7, .6, 22, "#f0c428"), (2.2, .8, 30, "#f0cc38"), (1.9, .7, 20, "#f0861c"), (1.35, .48, 14, "#f0c428"), (1.6, .55, 18, "#8fae3a")])
    g = np.random.default_rng((k.seed, 1))
    z = H * .28
    trunk(k, [(0, 0, 0), (.02, .01, z * .7), (0, 0, z + r * .6)], .035, .02)
    for a in (0, 1.6, 3.1, 4.7):
        trunk(k, [(0, 0, z * .9), (r * .35 * math.cos(a), r * .35 * math.sin(a), z + r * .4), (r * .7 * math.cos(a), r * .7 * math.sin(a), z + r)], .016, .005, n=5)
    h = H - z
    d, f = mound(k, r, h / 2, "lemon", 1, "#f0f4dc", "#a8b490", .68, 1.0, z0=z + h / 2, low=-.95, hang=True, up=.35, out=.8, droop=.25)
    m, s, e = Mat("leather", c, .45, wear=0, dirt=.03, var=.05), .031 if k.n != 2 else .036, 1.28 if k.n != 2 else 1
    for i in range(n if not k.lod else n // 2):
        q = int(g.integers(12, 165))
        p = d[q] * [r, r, h / 2] * f[q] * .94 + [0, 0, z + h / 2 - .03]
        k.grid(lambda u, v, p=p: (p[0] + s * np.sin(v * math.pi) ** .9 * np.cos(u * TAU), p[1] + s * np.sin(v * math.pi) ** .9 * np.sin(u * TAU), p[2] + s * e * np.cos(v * math.pi)), 8, 6, m, closed_u=True, solid=True, sharp=85)
    for i in range(3):
        a, q = i * 2.4, r * g.uniform(.4, .9)
        k.grid(lambda u, v, a=a, q=q: (q * math.cos(a) + .035 * np.cos(v * math.pi), q * math.sin(a) + .029 * np.sin(v * math.pi) * np.cos(u * TAU), .028 + .029 * np.sin(v * math.pi) * np.sin(u * TAU)), 8, 6, m.but(tint=lin(c) * .8), closed_u=True, solid=True, sharp=85, detail=True)


@kind("japanese_maple", 5, YARDS | {"front_yard": 4}, "greens", scale=(.85, 1.2), budget=8000, grown=True)
def japanese_maple(k):
    """fine leaves in flat clouds, wine red, green or autumn orange"""
    H, r, c = k.each([(1.8, .75, ("#7a2430", "#8f3038", "#5f1c26")), (2.2, .9, ("#7f9f44", "#92b052", "#6f8f3a")), (1.1, .7, ("#7a2028", "#a03a34", "#641c24")), (2.0, .8, ("#d8762c", "#c8502a", "#e0a03a")), (1.6, .65, ("#a83a34", "#7a2430", "#7f8f3a"))])
    g = np.random.default_rng((k.seed, 1))
    pads = []
    for i in range(6):
        a, q, z = i * 2.39996, r * (.25 + .4 * (i % 3) / 2), H * (.55 + .38 * ((i * 3) % 6) / 5)
        e = np.array([q * math.cos(a), q * math.sin(a), z])
        trunk(k, [(0, 0, 0) if i < 2 else (.02, 0, H * .22), (e[0] * .35, e[1] * .35, z * .55), (e[0] * .8, e[1] * .8, z * .9), e], .028 if i < 2 else .014, .004, Mat("wood_grey", "#7a6a5c", .95, wear=0, dirt=.2), 6)
        pads.append((e, r * g.uniform(.42, .58)))
    P, N, m = [], [], 110
    for e, q in pads:
        a, w = g.uniform(0, TAU, m), np.sqrt(g.uniform(0, 1, m)) * q
        P.append(e + np.column_stack([w * np.cos(a), w * np.sin(a), .10 * (1 - (w / q) ** 2) + g.normal(0, .035, m) - .16 * (w / q) ** 2])), N.append(np.column_stack([np.cos(a) * w / q * .8, np.sin(a) * w / q * .8, np.ones(m)]) + g.normal(0, .35, (m, 3)))
    blooms(k, np.concatenate(P), np.concatenate(N), .044, 5, c, cup=-.25, wide=.55, seed=3, share=.32, dark=.75)
    if not k.lod:
        a, w = g.uniform(0, TAU, 30), np.sqrt(g.uniform(0, 1, 30)) * r
        blooms(k, np.column_stack([w * np.cos(a), w * np.sin(a), .006 + 0 * a]), np.column_stack([g.normal(0, .15, 30), g.normal(0, .15, 30), np.ones(30)]), .038, 5, c, cup=-.1, wide=.55, seed=4)


@kind("pompon_tree", 5, YARDS | {"front_yard": 4}, "shrub", scale=(.85, 1.15), budget=8000, grown=True)
def pompon_tree(k):
    """juniper, box or pine clipped into balls and plates on bare branches: the pride of the Sunset's front yards"""
    B = k.each([((0, 0, 1.75, .24), (.32, .05, 1.35, .19), (-.30, .10, 1.15, .20), (.10, -.28, .95, .17), (.28, .22, .72, .16), (-.22, -.18, .60, .15)), ((0, 0, 1.45, .22), (0, 0, .98, .27), (0, 0, .42, .33)), ((-.1, 0, 1.9, .20), (.25, .1, 1.6, .20), (-.35, .05, 1.42, .18), (.42, -.05, 1.15, .18), (-.15, -.2, 1.05, .16), (-.42, .1, .85, .17), (.2, .2, .7, .15)),
                ((0, 0, 1.15, .34),), ((.05, 0, 1.3, .26), (-.36, .05, 1.0, .24), (.4, .1, .82, .24), (0, -.3, .62, .2))])
    flat = k.each([.72, .95, .6, 1, .42])
    top = max(b[2] for b in B)
    w = Mat("wood_grey", "#7a6450", .95, wear=0, dirt=.3)
    trunk(k, [(0, 0, 0), (.05, .02, top * .3), (-.04, .01, top * .6), (B[0][0], B[0][1], top)], .045, .018, w)
    for x, y, z, r in B:
        if abs(x) + abs(y) > .1:
            trunk(k, [(.02, 0, z * .62), (x * .5, y * .5, z * .82), (x, y, z)], .02, .009, w, 6)
        ball_ = [(np.array([x, y, z]), np.array([r, r, r * flat]) * .97)]
        body(k, ball_, 0, .90, k.each(["#8c9a7c", "#94a480", "#808e74", "#94a480", "#86947a"]), None)
        twigs(k, ball_, CLIPPED, int(1500 * r * r / sum(q[3] ** 2 for q in B)), .27, up=.12, out=.95, tint=k.each(["#c4d0b0", "#ccd8b4", "#b8c4a8", "#ccd8b4", "#c0ccb0"]), low=-.97, deep=.15, hang=True, reach=.30, spread=.35)


@kind("spreading_juniper", 4, YARDS | {"tree_bed": 1.5, "park": .5}, "shrub", scale=(.8, 1.3), budget=8000, grown=True)
def spreading_juniper(k):
    """feathery arms that lean over the wall, blue-green or golden; look 2 twisted like a flame"""
    g = np.random.default_rng((k.seed, 1))
    tall = k.n == 2
    n, L, c = k.each([(17, .75, ("#5f7466", "#6d8272", "#52675a")), (22, .95, ("#7d8a50", "#8c985a", "#6e7a4a")), (20, 1.0, ("#52684a", "#5f7654", "#485e44")), (14, .6, ("#7f9aa0", "#8faab0", "#6f8a90"))])
    P, D, li = [], [], []
    tone = k.each(["#a8a09c", "#bcac84", "#a29480", "#a8a0a8"])
    for i in range(n):
        a, q = i * 2.39996, (i + .5) / n
        e = np.array([math.cos(a), math.sin(a), 0]) * (.95 - .5 * (1 - q) if not tall else .28 + .1 * q)
        l = L * g.uniform(.75, 1.1) * (1 if not tall else .8 + .6 * (1 - q))
        z = (.32 - .2 * q) if not tall else 1.3
        S = spline([(0, 0, .04), e * l * .5 + [0, 0, l * z * .75], e * l + [0, 0, l * z + .05]], 6)
        k.tube(S, np.linspace(.014, .003, len(S)), Mat("wood_grey", "#6a5040", .95, wear=0), 5)
        m = 12
        for z in np.linspace(.22, 1, 13 if not k.lod else 4):
            A = along(S, np.array([z, min(1, z + .02) + 1e-3 * (z >= 1)]))
            e = unit(S[-1] - S[-3]) * .8 + g.normal(0, .5, 3) + [0, 0, .25]
            sprig(k, f"twig_fir_{int(g.integers(3))}", A[0], e, g.uniform(.20, .30) * (1.25 - .4 * z) * (1 + .6 * bool(k.lod)), (0, 0, 1), .1, .3, np.array(lin(tone)) * g.uniform(.6, 1.15) * (.6 + .5 * z), 2)
        t = np.linspace(.18, 1, m)
        A = along(S, t)
        P.append(A), D.append(unit(np.gradient(A, axis=0)) * .9 + g.normal(0, .55, (m, 3)) + [0, 0, .25]), li.append(.45 + .65 * t)
    fol(k, np.concatenate(P), np.concatenate(D), .11, .06, c, shape=LANCE, curl=.1, fold=.5, nt=3 if len(P) < 18 else 2, light=np.concatenate(li), seed=3, share=.45)


@kind("artichoke", 3, YARDS | {"tree_bed": 1}, "greens", scale=(.85, 1.2), budget=6500, grown=True)
def artichoke(k):
    """silver leaves cut deep, buds like maces and a violet thistle"""
    n, L, b = k.each([(22, .62, 3), (28, .8, 5), (16, .5, 1)])
    g = np.random.default_rng((k.seed, 1))
    P, D, W, li = [], [], [], []
    for i in range(n):
        a, q = i * 2.39996, (i + .5) / n
        o = np.array([math.cos(a), math.sin(a), 0])
        t = np.linspace(0, 1, 8)
        l = L * g.uniform(.8, 1.1)
        R = o * (l * (.25 + .6 * q) * t)[:, None] + [0, 0, 1] * (l * (1.0 - .55 * q) * np.sin(t * 2.3) * .8)[:, None]
        k.tube(R, np.linspace(.008, .002, 8), Mat("straw", "#b8c4a8", .7, wear=0), 4)
        s = np.linspace(.18, 1, 9)
        A = along(R, s)
        T = unit(np.gradient(A, axis=0))
        side = unit(np.cross(T, (0, 0, 1)))
        for e in (-1, 1):
            P.append(A), D.append(side * e + T * .8), W.append(l * .20 * np.sin(np.clip(s, 0, .96) * math.pi) ** .6 + .02), li.append(.65 + .45 * s)
    fol(k, np.concatenate(P), np.concatenate(D), np.concatenate(W), .22, ("#9aac94", "#a9baa2", "#8a9e86"), shape=LANCE, curl=.35, nt=2, light=np.concatenate(li), seed=3, share=.6)
    for i in range(b):
        a = i * 2.4 + .7
        t = np.array([.14 * math.cos(a), .14 * math.sin(a), L * g.uniform(1.25, 1.6)])
        k.tube([(0, 0, 0), t * [.6, .6, .5], t], [.014, .011, .010], GREEN.but(tint=lin("#93a584")), 7)
        double(k, t, (0, 0, 1), .062, ("#7f9a68", "#8fa878"), ((1, 9, 62), (.95, 8, 45), (.85, 7, 28), (.8, 5, 12)), w=.34, seed=20 + i, tip="#7a5a6a")
        if i % 2 == 0:
            d = ball(40, .55, g)
            fol(k, t + d * .02 + [0, 0, .03], d, .05, .05, ("#7a4ad0", "#8f60e0"), curl=0, nt=2, mat=PETAL, seed=40 + i, share=.5)


# ------------------------------------------------------------------ in cracks and corners
@kind("crack_weeds", 10, {}, "weeds", far=False, scale=(.8, 1.25), budget=2600, grown=True, coarse=280)
def crack_weeds(k):
    """what grows in the joint between the wall and the walk or along the kerb: 0.9 m along x, the wall at +y .04. Grass, plantain, thistle, moss, clover, dry stalks"""
    g = np.random.default_rng((k.seed, 1))
    n = k.n
    dens = k.each([.8, .5, 1, .7, .9, .6, 1, .8, .5, .9])
    for j, x in enumerate(np.sort(g.uniform(-.44, .44, int(9 * dens) + 2))):
        s, y = g.uniform(.5, 1.25), .02 - abs(g.normal(0, .012))
        t = (n + j) % 5 if n < 7 else n - 7
        if t in (0, 3) or n in (2, 6):                                                      # grass
            d = ball(int(26 * s), .15, g) * [1, .8, 1]
            fol(k, np.array([x, y, 0]) + d * [.02, .008, 0], d + [0, -.1, .5], (.10 if n != 6 else .16) * s, .02, ("#7f9a44", "#92a850", "#b8a860", "#6f8c3c") if n not in (4, 9) else ("#c8b070", "#b89a58"), curl=.4, shape=lambda q: 1 - q ** 2 * .9, nt=2, mat=BLADE, seed=10 + j, share=.4)
        if t == 1:                                                                         # plantain, a flat rosette
            a = np.arange(9) * TAU / 9 + j
            fol(k, np.array([[x, y - .01, .004]] * 9), np.column_stack([np.cos(a), np.sin(a) * .8 - .15, 0 * a + .22]), .075 * s, .24, ("#5f8a3c", "#6f9a48"), curl=.35, nt=3, seed=20 + j, share=.7)
            for i in range(2):
                p = np.array([x + g.uniform(-.02, .02), y - .02, 0])
                k.tube([p, p + [g.uniform(-.02, .02), -.01, .10 * s], p + [g.uniform(-.03, .03), -.015, .15 * s]], [.001, .0012, .003], Mat("straw", "#8a7a4a", .9, wear=0), 4, detail=True)
        if t == 2:                                                                         # sow thistle: a stalk with yellow heads
            h = .24 * s
            k.tube([(x, y, 0), (x + .01, y - .01, h * .6), (x + .02, y - .03, h)], .003, GREEN, 5)
            q, a = np.linspace(.05, .85, 9), np.arange(9) * 2.4
            fol(k, np.column_stack([x + .015 * q, y - .02 * q, h * q]), np.column_stack([np.cos(a), np.sin(a) * .8 - .1, 0 * a + .35]), .085 * s * (1.15 - .6 * q), .17, ("#6f9250", "#80a05c"), shape=LANCE, curl=.4, nt=3, seed=30 + j, share=.7)
            blooms(k, np.array([[x + .02, y - .03, h + .006], [x - .01, y - .04, h * .9]]), [[0, -.3, 1], [-.4, -.3, 1]], .012, 9, ("#f0c828",), cup=.2, wide=.8, seed=40 + j, share=1)
        if t == 4:                                                                         # clover, low
            m = 22
            blooms(k, np.column_stack([x + g.normal(0, .035, m), y - abs(g.normal(0, .018, m)), g.uniform(.008, .035, m)]), np.column_stack([g.normal(0, .3, m), g.normal(-.2, .3, m), np.ones(m)]), .010, 3, ("#5f9a3c", "#70aa48"), cup=.2, wide=1.1, seed=50 + j, share=.4)
    if n in (0, 3, 5, 8, 9):                                                               # moss in the joint
        k.grid(lambda u, v: ((u - .5) * .9, .035 - v * (.018 + .022 * vnoise(np.column_stack([u * 9, 0 * u, 0 * u]), .3, k.seed % 97)), .001 + .006 * np.sin(v * math.pi) * vnoise(np.column_stack([u * 30, v * 3, 0 * u]), .3, k.seed % 89)), 30, 3, Mat("soil", "#5a6a2c", .98, wear=0, dirt=.2))


# ------------------------------------------------------------------ on walls
@kind("wisteria_wall", 3, WALLS, "flowers", scale=(.95, 1.15), budget=8000, grown=True, mount=(0, 0))
def wisteria_wall(k):
    """ropes of stems and hanging grapes of lilac"""
    W, H, n, c = k.each([(2.0, 2.7, 34, ("#8a78d0", "#a090e0", "#7060b8")), (2.8, 2.9, 50, ("#9a88d8", "#b8a8e8")), (1.7, 2.5, 26, ("#ece8f0", "#d8d0ec"))])
    f = k.each([blob(k, .5, .85, .6, .30), blob(k, .5, .85, .6, .28), blob(k, .45, .82, .6, .32)])
    pts = climber(k, W, H, "wisteria", None, f, .15)
    g = np.random.default_rng((k.seed, 1))
    for i in range(n if not k.lod else n // 2):
        u, v, d = pts[(i * 5) % len(pts)]
        p = np.array([(u - .5) * W + g.uniform(-.1, .1), -.09 - .12 * g.random(), v * H - .04])
        l, m = g.uniform(.16, .30), min(26, 900 // n)
        t, a = np.linspace(0, 1, m), np.arange(m) * 2.39996
        o = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        blooms(k, p - [0, 0, 1] * (l * t)[:, None] + o * (.034 * (1.08 - t) ** .7)[:, None], o + [0, 0, -.3], .019, 3, c, cup=.3, wide=1.1, seed=20 + i, share=.35)


@kind("trumpet_vine", 4, WALLS, "flowers", scale=(.95, 1.15), budget=8000, grown=True, mount=(0, 0))
def trumpet_vine(k):
    """over a garage or a fence: blood-red trumpets, passion flowers, morning glories, yellow jasmine"""
    W, H, n, c, eye = k.each([(2.2, 2.6, 70, ("#d8381c", "#e8562c"), "#f0a83a"), (2.6, 2.5, 60, ("#d86a9a", "#e88ab0"), "#f0ece0"), (1.8, 2.2, 90, ("#3a4fc8", "#5a5ad8"), "#ece4f4"), (2.4, 2.8, 110, ("#f0c838", "#f0d458"), "#e8a41c")])
    f = k.each([blob(k, .5, .75, .58, .40), blob(k, .5, .7, .6, .42), blob(k, .45, .6, .55, .52), blob(k, .5, .75, .6, .38)])
    pts = climber(k, W, H, "trumpet" if k.n != 2 else "vinca", k.each(["#b8c88e", "#aec488", None, "#bccb90"]), f, .16)
    g = np.random.default_rng((k.seed, 1))
    P, N = [], []
    for i in range(n):
        u, v, d = pts[(i * 7) % len(pts)]
        P.append(((u - .5) * W + g.uniform(-.14, .14), -.11 - .15 * max(0, d) * g.uniform(.4, 1), v * H + g.uniform(-.12, .12))), N.append((g.uniform(-.6, .6), -1, g.uniform(-.5, .5)))
    P, N = np.array(P), unit(np.array(N))
    blooms(k, P, N, k.each([.034, .042, .038, .026]), 5, c, cup=k.each([.5, .1, .35, .3]), wide=k.each([.8, .8, 1.2, .9]), seed=5, share=.5, eye=eye, eye_r=.25)
    if k.n == 0:                                                                           # their tubes
        for i in range(0, n, 2):
            k.tube([P[i], P[i] - N[i] * .06], [.010, .004], Mat("leaf", c[0], .6, wear=0), 5, detail=True)
