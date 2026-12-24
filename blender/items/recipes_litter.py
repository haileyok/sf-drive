"""What lies on the ground: the leaves, needles, bark and fruit of the tree that stands there (pipeline/items_place.py takes the kind that belongs to the tree), what the gutter collects,
and what people drop. Hundreds of small pieces are one part each, with a colour of their own at every point."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, kind, lin, rrect, spline, vnoise
from itemparts import crumple, lump
from recipes_home import _boot
from recipes_life import shoe

LEAF = Mat("leaf", "#ffffff", .62, wear=0, dirt=.18, var=.06, dust=.15, cut=True)
DRY = LEAF.but(rough=.8, dirt=.3)


# ------------------------------------------------------------------ shapes: half the width along the leaf, from the stalk (0) to the tip (1)
OVAL = lambda t: np.sin(math.pi * np.clip(t, 0, 1) ** .85) ** .8  # noqa: E731
EGG = lambda t: np.sin(math.pi * np.clip(t, 0, 1) ** .62) ** .75  # noqa: E731
SPOON = lambda t: np.sin(math.pi * np.clip(t, 0, 1) ** 1.35) ** .7  # noqa: E731
LANCE = lambda t: np.sin(math.pi * np.clip(t, 0, 1) ** .7) ** 1.15  # noqa: E731


def dull(c, q=.76):
    """what lies in the street has lost some of its colour"""
    y = c @ np.array([.21, .72, .07])
    return y[:, None] + (c - y[:, None]) * q


def scatter(g, n, R, flat=1.0, ring=False, heap=0.0):
    """n places in a round patch, denser in the middle; ring: swept outwards, heap: share of them in one small heap"""
    a, q = g.uniform(0, TAU, n), R * np.sqrt(g.uniform(.25 if ring else 0, 1, n)) * g.uniform(.6, 1.15, n)
    P = np.column_stack([q * np.cos(a), q * np.sin(a) * flat])
    if heap:
        m = g.random(n) < heap
        P[m] = P[m] * .3 + g.normal(0, R * .06, 2)
    return P


def leaves(k, P, L, w, tints, shape=OVAL, bend=0.0, curl=.2, fold=.15, tilt=9.0, seed=1, mat=LEAF, nt=5, size=(.7, 1.2), back=None, share=.25, z=.0012, heap=.0):
    """leaves at the points P, each a strip with a rib: L long, w = half the width as part of the length; bend: sideways like a sickle; back: colour of the underside, for the half that lies the other way up"""
    g = np.random.default_rng((k.seed, seed))
    n = len(P)
    ln, yaw = L * g.uniform(*size, n), g.uniform(0, TAU, n)
    cu, fo, tw = curl * g.normal(.5, .7, n), fold * g.uniform(-.4, 1.3, n), np.radians(g.normal(0, tilt, n))
    bd, wd, col = bend * g.uniform(.4, 1.3, n) * np.where(g.random(n) < .5, 1, -1), w * g.uniform(.8, 1.2, n), np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)]
    if back is not None:
        col = np.where((g.random(n) < .5)[:, None], col, lin(back))
    col = dull(col) * g.uniform(.72, 1.25, (n, 1)) * g.uniform(.94, 1.06, (n, 3))
    ds, up = np.hypot(*(P - P.mean(0)).T), g.uniform(0, .004, n)
    up = up + heap * np.exp(-(ds / max(ds.max() * .35, 1e-6)) ** 2) * g.uniform(0, 1, n)
    grow = 1.0
    if k.lod:
        m = np.arange(n) < max(6, n * share)
        P, ln, yaw, cu, fo, tw, bd, wd, col, up = (q[m] for q in (P, ln, yaw, cu, fo, tw, bd, wd, col, up))
        n, nt, grow = len(P), max(2, nt // 2), 1.25
    t = np.linspace(0, 1, nt + 1)
    h = np.maximum(shape(t), .03)
    x = np.stack([-h, 0 * h, h], 1)[None] * wd[:, None, None] * grow                         # leaf, along, across
    y = np.repeat(t[None, :, None] - .5, 3, 2)
    x = x + bd[:, None, None] * ((2 * y) ** 2 - .33)
    zz = cu[:, None, None] * ((2 * y) ** 2 - .3) * .5 + fo[:, None, None] * np.abs(np.stack([h, 0 * h, h], 1)[None] * wd[:, None, None]) + np.tan(tw)[:, None, None] * x * .6
    V = np.stack([x, np.repeat(y, n, 0), zz], -1) * ln[:, None, None, None]
    V[..., 2] += z + up[:, None, None] - V[..., 2].min((1, 2))[:, None, None]
    c, s = np.cos(yaw)[:, None, None], np.sin(yaw)[:, None, None]
    V = np.stack([V[..., 0] * c - V[..., 1] * s + P[:, 0][:, None, None], V[..., 0] * s + V[..., 1] * c + P[:, 1][:, None, None], V[..., 2]], -1)
    i, j = np.meshgrid(np.arange(nt), np.arange(2), indexing="ij")
    F = np.stack([i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3], -1).reshape(-1, 4)
    U = np.stack([np.stack([0 * h, 0 * h + .5, 0 * h + 1], 1), np.repeat(t[:, None], 3, 1)], -1).reshape(-1, 2)
    edge = np.clip(1.06 - .22 * np.abs(U[:, 1] * 2 - 1) ** 3, 0, 2)                         # dry at the tip and the stalk
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * (nt + 1) * 3)[:, None, None]).reshape(-1, 4), mat, np.tile(U[F].reshape(-1, 2), (n, 1)), tint=(col[:, None] * edge[None, :, None]).reshape(-1, 3), sharp=60)


def lobed(k, P, L, tints, seed=1, outline=None, mat=LEAF, curl=.25, share=.4, z=.0012, size=(.7, 1.15), stalk=.6, heap=.0, ring=True):
    """leaves with an outline [(x, y)] round the point where the stalk ends, 1 = the length of the leaf"""
    g = np.random.default_rng((k.seed, seed))
    O = np.asarray(outline, float)
    if k.lod:
        O = O[::2]
    m, n = len(O), len(P)
    ln, yaw, col = L * g.uniform(*size, n), g.uniform(0, TAU, n), dull(np.array([lin(c) for c in tints])[g.integers(0, len(tints), n)], .8) * g.uniform(.7, 1.25, (n, 1))
    cu, ph, up = curl * g.uniform(.1, 1.2, n), g.uniform(0, TAU, n), g.uniform(0, .005, n)
    ds = np.hypot(*(P - P.mean(0)).T)
    up = up + heap * np.exp(-(ds / max(ds.max() * .35, 1e-6)) ** 2) * g.uniform(0, 1, n)
    if k.lod:
        q = np.arange(n) < max(5, n * share)
        P, ln, yaw, col, cu, ph, up = (a[q] for a in (P, ln, yaw, col, cu, ph, up))
        n, ln = len(P), ln * 1.2
    X = np.concatenate([[[0, 0]], O * .55, O] if ring else [[[0, O[:, 1].max() * .3]], O])     # stalk, a ring inside, the rim
    r2, an = (X ** 2).sum(1), np.arctan2(X[:, 1], X[:, 0])
    zz = cu[:, None] * r2 * (.55 + .45 * np.cos(2 * an[None] + ph[:, None])) + .05 * np.sin(5 * an[None] + 2 * ph[:, None]) * r2
    V = np.stack([np.repeat(X[None, :, 0], n, 0), np.repeat(X[None, :, 1], n, 0), zz], -1) * ln[:, None, None]
    V[..., 2] += z + up[:, None] - V[..., 2].min(1)[:, None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    V = np.stack([V[..., 0] * c - V[..., 1] * s + P[:, :1], V[..., 0] * s + V[..., 1] * c + P[:, 1:], V[..., 2]], -1)
    i = np.arange(m)
    j = (i + 1) % m
    F = np.concatenate([np.column_stack([0 * i, 1 + i, 1 + j]), np.column_stack([1 + i, 1 + m + i, 1 + m + j]), np.column_stack([1 + i, 1 + m + j, 1 + j])]) if ring else np.column_stack([0 * i, 1 + i, 1 + j])
    U = X / np.ptp(X, 0).max() + [.5, .12]
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * len(X))[:, None, None]).reshape(-1, 3), mat, np.tile(np.clip(U[F].reshape(-1, 2), .02, .98), (n, 1)),
          tint=(col[:, None] * np.r_[1.12, np.full(m, 1.02), np.full(m, .86)][[0, *range(1 + m * (not ring), 2 * m + 1)]][None, :, None]).reshape(-1, 3), sharp=60)
    if stalk and not k.lod:
        rods(k, P + np.column_stack([np.sin(yaw), -np.cos(yaw)]) * (ln * stalk / 2)[:, None], ln * stalk, yaw, .0011, col * .7, z=.004)


def rods(k, P, ln, yaw, w, col, z=.002, seed=5, lift=0.0, mat=None):
    """needles, stalks and twigs as single slivers, middle at P, along yaw (0 = +y)"""
    g = np.random.default_rng((k.seed, seed))
    n = len(P)
    ln, yaw, col = np.broadcast_to(ln, n), np.broadcast_to(yaw, n), np.broadcast_to(col, (n, 3))
    d, a = np.column_stack([-np.sin(yaw), np.cos(yaw), 0 * yaw]), np.column_stack([np.cos(yaw), np.sin(yaw), 0 * yaw])
    M = np.column_stack([P, z + g.uniform(0, .003, n)])
    e, up = d * (ln / 2)[:, None], np.array([0, 0, 1.]) * (lift * g.uniform(0, 1, n))[:, None]
    V = np.stack([M - e - a * w / 2, M - e * .1 + a * w, M + e + up, M - e * .1 - a * w * .2], 1)
    V[:, 1:, 2] += w * .7
    F = np.array([(0, 1, 3), (1, 2, 3)])
    k.add(V.reshape(-1, 3), (F[None] + np.arange(n)[:, None, None] * 4).reshape(-1, 3), mat or Mat("straw", "#ffffff", .85, wear=0, dirt=.2, cut=True), np.tile([[0, 0], [1, .5], [.5, .5], [1, .5], [.5, 1], [.5, .5]], (n, 1)) * .05,
          tint=np.repeat(col, 4, 0), sharp=80)


def beads(k, P, r, tints, seed=9, squash=.8, mat=None, share=.6, split=False):
    """berries, seeds, gumnuts: little eight-sided things, many in one part"""
    g = np.random.default_rng((k.seed, seed))
    if k.lod:
        P = P[:max(3, int(len(P) * share))]
    n = len(P)
    R = r * g.uniform(.75, 1.2, n) * (1.25 if k.lod else 1)
    q = 5 if k.lod else 7
    a = np.linspace(0, TAU, q, endpoint=False)
    rings = [(.55, 0), (1, .55), (1, 1.1), (.5, 1.75)]
    B = np.concatenate([np.column_stack([s * np.cos(a), s * np.sin(a), np.full(q, h)]) for s, h in rings] + [[[0, 0, 1.9 if not split else .8]]])
    F = [(i * q + j, i * q + (j + 1) % q, (i + 1) * q + (j + 1) % q, (i + 1) * q + j) for i in range(3) for j in range(q)]
    T = np.array([t for f in F for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))] + [(3 * q + j, 3 * q + (j + 1) % q, 4 * q) for j in range(q)])
    yaw = g.uniform(0, TAU, n)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    X = B[None] * R[:, None, None] * [1, 1, squash]
    V = np.stack([X[..., 0] * c - X[..., 1] * s + P[:, :1], X[..., 0] * s + X[..., 1] * c + P[:, 1:], X[..., 2] + .0004], -1)
    col = np.array([lin(t) for t in tints])[g.integers(0, len(tints), n)] * g.uniform(.75, 1.2, (n, 1))
    k.add(V.reshape(-1, 3), (T[None] + (np.arange(n) * len(B))[:, None, None]).reshape(-1, 3), mat or Mat("plastic", "#ffffff", .4, wear=0, dirt=.2), tint=np.repeat(col, len(B), 0), sharp=55)


def twigs(k, n, R, tint="#6a5236", seed=3, flat=1.0, long=(.05, .2), r=.0018):
    g = np.random.default_rng((k.seed, seed))
    for i in range(n):
        x, y, a, l = g.uniform(-R, R) * .8, g.uniform(-R, R) * .8 * flat, g.uniform(0, TAU), g.uniform(*long)
        c, s = math.cos(a), math.sin(a)
        b = g.normal(0, .12, 2) * l
        k.tube([(x, y, r), (x + l * .4 * c - b[0] * s, y + l * .4 * s + b[0] * c, r + .004), (x + l * c, y + l * s, r)], [r * 1.3, r, r * .5], Mat("straw", tint, .9, wear=0, dirt=.3), 4, detail=i % 2 == 1)


def cone(k, x, y, L, R, tint, tip, wide=.35, lie=True, rz=0.0, n=70):
    """the cone of a pine: scales in a spiral round a core"""
    if k.lod:
        with k.at(x, y, R * .8 if lie else 0, rx=90 if lie else 0, rz=rz):
            k.lathe([(0, 0), (R * .8, L * .12), (R, L * .35), (R * .6, L * .8), (0, L)], Mat("wood", tint, .9, wear=0, dirt=.3), 7, least=6)
        return
    prof = lambda t: np.interp(t, [0, .15, .4, .8, 1], [.55, .92, 1, .6, .2])  # noqa: E731
    V, F, C = [], [], []
    for i in range(n):
        t = (i + .5) / n
        a, r = i * 2.39996, R * prof(t)
        d, e, z = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]), t * L * .9
        w, o = r * wide * 1.15, wide * L * .22 * (1 - .5 * t)
        q = len(V) * 5
        V.append([d * r * .25 + [0, 0, z], d * r * .8 + e * w * .8 + [0, 0, z + o * .3], d * r + [0, 0, z + o], d * r * .8 - e * w * .8 + [0, 0, z + o * .3], d * r * .93 + [0, 0, z + o * .1]])
        F += [(q, q + 1, q + 2), (q, q + 2, q + 3), (q + 4, q + 2, q + 1), (q + 4, q + 3, q + 2)]
        C += [lin(tint) * .45, lin(tint), lin(tip), lin(tint), lin(tip) * .8]
    with k.at(x, y, R * .82 if lie else 0, rx=90 if lie else 0, rz=rz), k.at(0, 0, -L / 2 if lie else 0):
        k.lathe([(0, 0), (R * .45, L * .05), (R * .5, L * .5), (0, L * .95)], Mat("wood", tint, .9, wear=0, dirt=.5), 8)
        k.add(np.concatenate(V), np.array(F), Mat("wood", "#ffffff", .8, wear=0, dirt=.15, cut=True, scale=.3), tint=np.array(C), sharp=20)


def bark(k, x, y, L, w, tint, inside, rz, roll=2.4, seed=0, r=None):
    """a strip that the tree has shed, rolled up along its length"""
    r = r or w / roll
    sd = (k.seed + seed) % 997
    for s, c in ((1, tint), (-1, inside)):
        def fn(u, v):
            a = (u - .5) * roll * (.8 + .5 * vnoise(np.column_stack([v * 3, 0 * v, 0 * v]), .6, sd, 2))
            wv = 1 - .75 * np.abs(2 * v - 1) ** 3
            q = r * (1 + .25 * np.sin(v * 5 + sd))
            return np.column_stack([q * np.sin(a) * wv + .05 * L * np.sin(v * 3 + sd), (v - .5) * L, .003 + q * (1 - np.cos(a)) * wv + .04 * L * np.clip(np.abs(2 * v - 1) - .4, 0, 1) ** 2 * (sd % 3 == 0) - (.0007 if s < 0 else 0)])
        with k.at(x, y, 0, rz=rz):
            k.grid(fn if s > 0 else (lambda u, v: fn(1 - u, v)), 4, 9, Mat("wood", c, .85, wear=0, dirt=.3, cut=False, scale=.6), sharp=60, solid=False, uvfn=None)


# ------------------------------------------------------------------ leaves from the photographs
TIP = {"leaf_": (0, 0), "litter_": (0, 1), "laurel_": (1, 1)}      # where the tip of the leaf is on its picture: (0 along u, 1 along v; at 0 or at 1)
FILL = {"leaf_": .95, "litter_": 1.0, "laurel_": .92}             # how much of the long side of the picture the leaf takes
DRYING = ["#d8c8b0", "#c9b9a0", "#b8ac98", "#cdbfa6"]             # what the street does to a leaf: greyer, browner, dustier (it multiplies the picture)


def scanned(k, P, L, names, tints=DRYING, size=.28, curl=.3, cup=.3, crumple=.35, wet=.12, grime=.3, torn=.12, narrow=1.0, z=.0012, heap=0.0, yaw=None, tilt=None, seed=11,
            rough=.8, light=(.6, 1.05), bigger=.1, bound=None):
    """fallen leaves from the photographs (labels leaf_, litter_, laurel_) at P (n x 2, or n x 3 with a height), each a card of 3 x 2 cells: curled along (curl > 0: the ends up),
    cupped across (cup > 0: a boat, < 0: a roof), crumpled, a share torn short; wet ones dark and glossy, grimy ones trodden. L: the usual length, size: how much it varies (log),
    bigger: a share half as long again; tints multiply the picture (near white keeps it); yaw: the direction of each in radians (None: any); tilt: degrees by which each leans up
    on its +y side (against a kerb); bound: no leaf goes beyond this y (the kerb's face)"""
    g = np.random.default_rng((k.seed, seed))
    P = np.asarray(P, float)
    n = len(P)
    if not n:
        return
    P = np.column_stack([P, np.zeros(n)]) if P.shape[1] == 2 else P
    ln = L * np.clip(np.exp(g.normal(0, size, n)), .5, 1.5) * np.where(g.random(n) < bigger, g.uniform(1.15, 1.35, n), 1)
    lab = g.integers(0, len(names), n)
    pre = [next(p for p in TIP if q.startswith(p)) for q in names]
    asp = np.array([min(LABELS[q]["m"]) / max(LABELS[q]["m"]) for q in names])[lab]
    fill = np.array([FILL[p] for p in pre])[lab]
    Lc = ln / fill
    Wc = Lc * asp * narrow * g.uniform(.88, 1.12, n)
    cut = np.where(g.random(n) < torn, g.uniform(.45, .8, n), 1.0)                          # torn off at the tip
    slant = g.uniform(-.14, .14, n) * (cut < 1)
    cu, cp = curl * g.normal(.45, .7, n), cup * g.normal(.4, .8, n)
    tw, cr = g.normal(0, .35, n), crumple * g.uniform(.15, 1, n)
    nu, nv = 3, 2
    s = np.linspace(0, 1, nu + 1)[None, None, :]                                           # along the card, 0 at the stalk's end
    t = np.linspace(0, 1, nv + 1)[None, :, None]                                           # across
    a = np.clip(s * cut[:, None, None] + slant[:, None, None] * (t - .5) * s, 0, 1)        # how far along the picture each point is, the tear a little askew
    x = (a - .5 * cut[:, None, None]) * Lc[:, None, None]
    y = (t - .5) * Wc[:, None, None] + 0 * s
    e, f = 2 * (a - .5), 2 * (t - .5)
    zz = (cu[:, None, None] * .34 * e ** 2 * Lc[:, None, None] + cp[:, None, None] * .45 * np.abs(f) * Wc[:, None, None] + tw[:, None, None] * .10 * e * f * Lc[:, None, None]
          + cr[:, None, None] * .30 * Wc[:, None, None] * g.normal(0, 1, (n, nv + 1, nu + 1)) * (.35 + .65 * np.abs(f)))
    V = np.stack(np.broadcast_arrays(x, y, zz), -1)
    if tilt is not None:                                                                   # leaning on its long side, its upper edge 6 cm up at most
        q = np.minimum(np.radians(np.broadcast_to(np.asarray(tilt, float), n)), np.arcsin(np.clip(.06 / Wc, 0, 1)))[:, None, None]
        V = np.stack([V[..., 0], V[..., 1] * np.cos(q) - V[..., 2] * np.sin(q), V[..., 1] * np.sin(q) + V[..., 2] * np.cos(q)], -1)
    ya = g.uniform(0, TAU, n) if yaw is None else np.asarray(yaw, float)
    c, sn = np.cos(ya)[:, None, None], np.sin(ya)[:, None, None]
    ds = np.hypot(*(P[:, :2] - P[:, :2].mean(0)).T)
    up = g.uniform(0, .003, n) + heap * np.exp(-(ds / max(ds.max() * .35, 1e-6)) ** 2) * g.uniform(0, 1, n)
    V = np.stack([V[..., 0] * c - V[..., 1] * sn + P[:, 0, None, None], V[..., 0] * sn + V[..., 1] * c + P[:, 1, None, None], V[..., 2]], -1)
    V[..., 2] += (z + up + P[:, 2])[:, None, None] - V[..., 2].min((1, 2))[:, None, None]
    if bound is not None:
        V[..., 1] -= np.maximum(V[..., 1].max((1, 2)) - bound, 0)[:, None, None]
    col = np.array([lin(q) for q in tints])[g.integers(0, len(tints), n)] * g.uniform(*light, (n, 1)) * g.uniform(.95, 1.05, (n, 3))
    state = np.where(g.random(n) < wet, 2, np.where(g.random(n) < grime, 1, 0))           # 0 dry, 1 trodden, 2 wet
    col = col * np.array([1, .82, .5])[state][:, None]
    tip = np.array([TIP[p] for p in pre])[lab]
    al = np.broadcast_to(np.where(tip[:, 1, None, None] == 1, a, 1 - a), (n, nv + 1, nu + 1))       # along the picture, from the stalk's end
    tt = np.broadcast_to(t, al.shape)
    UV = np.where((tip[:, 0] == 0)[:, None, None, None], np.stack([al, tt], -1), np.stack([tt, al], -1))
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
    F = np.stack([i * (nu + 1) + j, i * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j], -1).reshape(-1, 4)
    m = (nu + 1) * (nv + 1)
    for li in range(len(names)):
        for st in (0, 1, 2):
            w = np.nonzero((lab == li) & (state == st))[0]
            if not len(w):
                continue
            mat = Mat(label=names[li], rough=(rough, rough, .3)[st], wear=0, dirt=(.22, .5, .3)[st], var=.08, dust=.1, cut=True)
            k.add(V[w].reshape(-1, 3), (F[None] + (np.arange(len(w)) * m)[:, None, None]).reshape(-1, 4), mat, UV[w].reshape(-1, m, 2)[:, F].reshape(-1, 2),
                  tint=np.repeat(col[w], m, 0), sharp=70, solid=False)


def drifts(g, n, X, kerb, spread, piles, share=.65, out=.05):
    """n places along a kerb at y = kerb, x within +-X: most in a few drifts where the water left them, the rest strewn; spread: how far out from the kerb the strewn ones go"""
    m = int(n * share)
    c = g.uniform(-X * .8, X * .8, piles)
    w = g.uniform(.10, .28, piles)
    j = g.integers(0, piles, m)
    x = np.concatenate([c[j] + g.normal(0, 1, m) * w[j], g.uniform(-X, X, n - m)])
    y = kerb - np.concatenate([np.abs(g.normal(0, out, m)) * (1 + .6 * np.abs(x[:m] - c[j]) / w[j]), np.abs(g.normal(0, spread, n - m))])
    return np.column_stack([np.clip(x, -X, X), y]), np.r_[np.ones(m, bool), np.zeros(n - m, bool)]


# ------------------------------------------------------------------ what each tree drops
def under(name, looks, budget=1700, coarse=190):
    return kind(name, looks, {}, "nature", far=False, scale=(.85, 1.2), budget=budget, coarse=coarse)


@under("pine_litter", 5)
def pine_litter(k):
    """long needles in pairs, some cones: Monterey pine"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(330, .42), (240, .30), (420, .62), (260, .5), (380, .36)])
    if k.lod:
        n = int(n * .24)
    P = scatter(g, n, R, k.each([.8, 1, .55, 1, .9]), heap=k.each([0, .3, 0, 0, .55]))
    yaw = g.uniform(0, TAU, n)
    pal = np.array([lin(c) for c in ("#8a5a30", "#a06c3a", "#74492a", "#b08a54", "#5e6a34")])
    col = pal[g.choice(5, n, p=[.35, .3, .2, .1, .05])] * g.uniform(.7, 1.2, (n, 1))
    for q in (0, 1):                                                                       # two from one sheath
        rods(k, P + g.normal(0, .003, (n, 2)), g.uniform(.08, .14, n), yaw + g.normal(0, .10, n) * q, .0014 * (2.4 if k.lod else 1), col, seed=7 + q, z=.0015 + .002 * q)
    for i in range(k.each([1, 2, 1, 0, 3])):
        cone(k, k.u(-R, R) * .55, k.u(-R, R) * .4, k.u(.08, .115), k.u(.034, .044), k.pick("#6a4a30 #7a5638 #5a4230"), "#9a7a54", rz=k.u(0, 360))
    twigs(k, 3, R, "#5a4632", 4)


@under("cypress_litter", 4)
def cypress_litter(k):
    """scaly sprays gone brown and small round cones; look 3 is a redwood's: flat sprays and cones like olives"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(34, .4), (46, .52), (26, .3), (44, .5)])
    P = scatter(g, n, R, .8)
    if k.lod:
        P = P[:n // 3]
    red = k.n == 3
    A, L, Y, C = [], [], [], []
    for p in P:                                                                            # a spray: an axis and its side shoots
        a, l = g.uniform(0, TAU), g.uniform(.05, .11)
        c = lin(["#7a5230", "#8f6238", "#5f6a3a", "#6a4628"][g.integers(4)]) * g.uniform(.7, 1.2)
        A.append(p), L.append(l), Y.append(a), C.append(c)
        m = 3 if k.lod else 9
        for i in range(m):
            t = (i + .5) / m - .5
            q = p + np.array([-math.sin(a), math.cos(a)]) * t * l
            for s in (-1, 1):
                b = a + s * (1.1 if red else .7)
                w = l * (.24 if red else .34) * (1 - abs(t)) * g.uniform(.7, 1.2)
                A.append(q + np.array([-math.sin(b), math.cos(b)]) * w / 2), L.append(w), Y.append(b), C.append(c * g.uniform(.8, 1.2))
    rods(k, np.array(A), np.array(L), np.array(Y), .0022 * (1.8 if k.lod else 1), np.array(C), lift=.006)
    beads(k, scatter(g, k.each([7, 12, 4, 9]), R * .9), .011 if red else .014, ["#6f5a42", "#8a7356", "#54432f"], squash=1.0, mat=Mat("wood", "#ffffff", .85, wear=0, dirt=.3))
    twigs(k, 4, R, "#5f4a38", 4)


@under("gum_litter", 5)
def gum_litter(k):
    """sickle leaves, strips of bark, the woody caps: blue gum"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(52, .5), (70, .62), (34, .38), (44, .72), (60, .45)])
    P = scatter(g, n, R, k.each([.9, .6, 1, .8, 1]), heap=k.each([0, 0, .3, 0, .4]))
    leaves(k, P, .165, .085, ["#a5794a", "#8c6a4a", "#b08a58", "#8f4f34", "#7f8a62", "#c2a878"], LANCE, bend=.14, curl=.12, fold=.2, back="#a89878", nt=6, heap=.012)
    for i in range(k.each([2, 4, 1, 5, 3])):
        bark(k, k.u(-R, R) * .7, k.u(-R, R) * .5, k.u(.22, .62), k.u(.022, .055), k.pick("#a08a72 #8a7460 #b5a48c"), k.pick("#b98f66 #a87a55 #c4a27a"), k.u(0, 360), seed=i)
    beads(k, scatter(g, k.each([12, 18, 7, 9, 22]), R), .009, ["#7a6a55", "#8f8672", "#5d4e3e"], squash=.8, split=True, mat=Mat("wood", "#ffffff", .8, wear=0, dirt=.3))
    twigs(k, 4, R, "#7a5a44", 4, long=(.08, .3))


FAN = [(.03, .02), (.20, .10), (.44, .22), (.64, .38), (.66, .50), (.54, .62), (.38, .72), (.18, .77), (.05, .76), (0, .58), (-.05, .76), (-.18, .77), (-.38, .72), (-.54, .62), (-.66, .50), (-.64, .38), (-.44, .22), (-.20, .10), (-.03, .02), (0, 0.0)]
PLANE = [(.05, -.05), (.30, -.10), (.34, .06), (.56, .10), (.50, .26), (.70, .42), (.44, .42), (.42, .66), (.18, .52), (.15, .80), (0, 1.02), (-.15, .80), (-.18, .52), (-.42, .66), (-.44, .42), (-.70, .42), (-.50, .26), (-.56, .10),
         (-.34, .06), (-.30, -.10), (-.05, -.05), (0, .02)]


@under("ginkgo_litter", 5)
def ginkgo_litter(k):
    """yellow fans, thick under the tree when it lets go"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(60, .5), (95, .55), (32, .4), (80, .8), (110, .42)])
    lobed(k, scatter(g, n, R, k.each([.8, 1, .7, .9, 1]), heap=k.each([0, .3, 0, 0, .5])), .062, k.each([("#e0b52a", "#ecc84a", "#d2a024"), ("#e6bd30", "#d8a628", "#b8a238"), ("#c8b23c", "#9aa544", "#e0b52a"), ("#e6bd30", "#ecc84a"), ("#dba828", "#e8c040", "#b98a30")]),
          outline=FAN, curl=.35, heap=.02, stalk=.9, share=.3, ring=False)


@under("plane_litter", 6, budget=2600)
def plane_litter(k):
    """big dry leaves like a maple's, and the balls of the plane tree"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(24, .5), (38, .65), (15, .4), (30, .85), (44, .5), (20, .6)])
    lobed(k, scatter(g, n, R, k.each([.8, .7, 1, .8, 1, .5]), heap=k.each([0, .2, 0, 0, .5, 0])), .118, k.each([("#a5753f", "#8a5c30", "#b98a4a"), ("#8a5c30", "#744a28", "#a5753f", "#b5973f"), ("#b5973f", "#8f9a42", "#c49a45"), ("#9a6a38", "#80552f"), ("#8f6233", "#a87a45", "#6e4626"),
          ("#c0a045", "#a58a3a", "#8a6a34")]), outline=PLANE, mat=DRY, curl=.55, heap=.05, stalk=.45, share=.55)
    beads(k, scatter(g, k.each([3, 5, 2, 4, 6, 2]), R), .014, ["#7d6440", "#927a52"], squash=1.0, mat=Mat("straw", "#ffffff", .95, wear=0, dirt=.2))
    twigs(k, 3, R, "#6a5a44", 4)


@under("magnolia_litter", 5)
def magnolia_litter(k):
    """leather: big stiff leaves, brown on one side and rusty on the other, and the cones with their red seeds"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(20, .5), (32, .62), (12, .36), (26, .8), (36, .5)])
    leaves(k, scatter(g, n, R, k.each([.8, .6, 1, .9, 1]), heap=k.each([0, 0, 0, 0, .5])), .17, .24, ["#8a5a34", "#a0713f", "#6f4a2e", "#b08a3c", "#5f6a34"], SPOON, curl=.35, fold=.35, tilt=14, back="#8f5a3a", mat=LEAF.but(rough=.45), nt=7, heap=.04, share=.6)
    for i in range(k.each([1, 2, 0, 1, 2])):
        x, y, a = k.u(-R, R) * .5, k.u(-R, R) * .4, k.u(0, 360)
        cone(k, x, y, .085, .022, "#7a5a40", "#a58562", rz=a, n=40)
        beads(k, np.array([x, y]) + g.normal(0, .03, (7, 2)), .0055, ["#c22a1c", "#d8402a"], seed=20 + i)
    if k.n in (1, 3):                                                                      # petals of a late flower, brown at the rims
        leaves(k, scatter(g, 6, R * .5), .10, .30, ["#e8dcc0", "#d8b98a", "#c9a070"], EGG, curl=.7, fold=.5, seed=4, nt=5, share=1)


@under("ficus_litter", 4)
def ficus_litter(k):
    """small shiny leaves, yellow and brown, and figs that have been walked on"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(64, .5), (90, .65), (40, .36), (76, .8)])
    leaves(k, scatter(g, n, R, k.each([.8, .7, 1, 1]), heap=k.each([0, .3, 0, 0])), .072, .24, ["#c9a83a", "#a57a3a", "#8a5f34", "#5f7a34", "#6f4a2e", "#d8bc4e"], OVAL, curl=.2, fold=.25, mat=LEAF.but(rough=.4), nt=4)
    beads(k, scatter(g, k.each([26, 40, 14, 30]), R), .0052, ["#5a2a2c", "#7a3a30", "#8f6a3a", "#3f2226"], squash=.75)
    for i in range(k.each([2, 4, 1, 3])):
        k.decal(f"splat_{(i + k.n) % 5}", (k.u(-R, R) * .7, k.u(-R, R) * .5, 0), (0, 0, 1), w=k.u(.05, .10), tint="#3a2426", rough=.6, detail=True)


@under("cherry_litter", 5)
def cherry_litter(k):
    """leaves of cherries and pears: yellow, orange, wine red"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(56, .5), (80, .6), (36, .4), (66, .8), (96, .45)])
    leaves(k, scatter(g, n, R, k.each([.8, .6, 1, 1, .9]), heap=k.each([0, .2, 0, 0, .5])), .078, .27, k.each([("#d08a2c", "#c45a28", "#dba83a", "#9a3a24"), ("#8f2f26", "#b8482a", "#6a2a24", "#cf7a2c"), ("#c9a83a", "#8f9a42", "#d8b84a"), ("#b8602c", "#8a5230", "#d89a3a"),
           ("#a83a26", "#d07a2c", "#e0b040", "#74302a")]), EGG, curl=.3, fold=.3, nt=5, heap=.02)
    twigs(k, 3, R, "#5a4036", 4)


@under("plum_litter", 4)
def plum_litter(k):
    """burgundy leaves and small dark plums"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(60, .5), (84, .62), (36, .36), (70, .78)])
    leaves(k, scatter(g, n, R, k.each([.8, .65, 1, 1]), heap=k.each([0, .3, 0, 0])), .058, .27, ["#5a2430", "#4a2028", "#74343a", "#8a4a3a", "#3f1c26"], EGG, curl=.3, fold=.3, nt=4)
    beads(k, scatter(g, k.each([5, 9, 3, 6]), R), .012, ["#5a1c2c", "#7a2430", "#3a1826"], squash=1.0, mat=Mat("ceramic", "#ffffff", .3, wear=0, dirt=.2))
    for i in range(k.each([1, 3, 0, 2])):
        k.decal(f"splat_{(i + k.n) % 5}", (k.u(-R, R) * .6, k.u(-R, R) * .5, 0), (0, 0, 1), w=k.u(.06, .11), tint="#4a2028", rough=.45, detail=True)


@under("olive_litter", 4)
def olive_litter(k):
    """narrow grey leaves, black olives and the stains they leave"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(64, .45), (96, .6), (40, .34), (76, .75)])
    leaves(k, scatter(g, n, R, k.each([.8, .7, 1, 1])), .056, .10, ["#8a7f4a", "#a5954f", "#7a6a44", "#6f7a4e", "#b8a868"], LANCE, curl=.15, fold=.2, back="#a5a58c", nt=2)
    beads(k, scatter(g, k.each([16, 34, 8, 22]), R), .0082, ["#231a24", "#33202e", "#4a3a34", "#5f6a3a"], squash=1.0, mat=Mat("ceramic", "#ffffff", .3, wear=0, dirt=.25))
    for i in range(k.each([4, 7, 2, 5])):
        k.decal(f"splat_{(i + k.n) % 5}", (k.u(-R, R) * .75, k.u(-R, R) * .6, 0), (0, 0, 1), w=k.u(.05, .13), tint="#2a1f2a", rough=.55, detail=True)


@under("elm_litter", 5)
def elm_litter(k):
    """many small toothed leaves, yellow to brown"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(90, .5), (130, .62), (56, .38), (110, .85), (150, .45)])
    leaves(k, scatter(g, n, R, k.each([.8, .6, 1, 1, .9]), heap=k.each([0, .25, 0, 0, .5])), .045, .30, k.each([("#c9a43a", "#a57a34", "#8a6a34"), ("#8a6234", "#6f4c2c", "#a5803f"), ("#9aa044", "#c9b04a", "#7f8a3a"), ("#b88a3a", "#d0a840", "#8a5f34"), ("#7a5530", "#94703c", "#b8923e")]),
           EGG, curl=.3, fold=.3, nt=2, heap=.018, share=.3)
    twigs(k, 4, R, "#5f5040", 4)


@under("brisbane_litter", 4)
def brisbane_litter(k):
    """broad leaves in orange and red, woody cups, now and then a white flower"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(34, .5), (50, .62), (22, .36), (44, .8)])
    leaves(k, scatter(g, n, R, k.each([.8, .7, 1, 1]), heap=k.each([0, .25, 0, 0])), .125, .20, ["#b5622c", "#a03f26", "#c98a3a", "#8a5a34", "#7a7f3c", "#d0a045"], SPOON, curl=.3, fold=.3, mat=LEAF.but(rough=.5), nt=5, heap=.02)
    beads(k, scatter(g, k.each([14, 24, 8, 18]), R), .006, ["#7a6248", "#8f7a5c"], squash=1.1, split=True, mat=Mat("wood", "#ffffff", .8, wear=0, dirt=.3))
    twigs(k, 4, R, "#7a5644", 4)


@under("pohutukawa_litter", 4)
def pohutukawa_litter(k):
    """the red threads of the flowers of a metrosideros, its small stiff leaves"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(260, .42), (380, .55), (160, .32), (300, .7)])
    m = n // 4 if k.lod else n
    P = scatter(g, m, R, k.each([.8, .7, 1, 1]), heap=k.each([.2, .4, 0, 0]))
    rods(k, P, g.uniform(.014, .030, m) * (1.7 if k.lod else 1), g.uniform(0, TAU, m), .0009 * (3 if k.lod else 1), np.array([lin(c) for c in ("#a81c1c", "#c22a22", "#7a1c1c", "#8f3a2a")])[g.integers(0, 4, m)], lift=.004)
    leaves(k, scatter(g, n // 9, R * 1.1), .056, .24, ["#8a6a3a", "#a5803f", "#6f5a34", "#6a7044"], OVAL, curl=.2, fold=.2, back="#b5b09a", nt=3, seed=3, share=.6)


@under("pittosporum_litter", 5)
def pittosporum_litter(k):
    """wavy narrow leaves and orange capsules that have split, with sticky seeds"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(46, .45), (70, .6), (28, .34), (58, .78), (80, .42)])
    leaves(k, scatter(g, n, R, k.each([.8, .6, 1, 1, .9]), heap=k.each([0, .2, 0, 0, .5])), .10, .15, ["#b89a3a", "#8f7a34", "#a5703a", "#7a5a34", "#7f8a3c", "#c9b04a"], LANCE, bend=.03, curl=.25, fold=.3, nt=4, heap=.015)
    beads(k, scatter(g, k.each([18, 30, 9, 22, 26]), R), .0062, ["#c9702a", "#b8562a", "#8a4a2c", "#d08a3a"], squash=.9, split=True)
    twigs(k, 3, R, "#5f5240", 4)


@under("palm_boots", 4, budget=2600)
def palm_boots(k):
    """what a palm sheds in small: fibres, bases of leaves, orange dates"""
    g = np.random.default_rng((k.seed, 1))
    n, R = k.each([(120, .5), (180, .6), (70, .4), (140, .7)])
    m = n // 3 if k.lod else n
    P = scatter(g, m, R, .8)
    rods(k, P, g.uniform(.06, .30, m), g.uniform(0, TAU, m), .0022 * (2 if k.lod else 1), np.array([lin(c) for c in ("#a5814f", "#8a6640", "#b8996a", "#6f5236")])[g.integers(0, 4, m)], lift=.02)
    for i in range(k.each([2, 3, 1, 4])):                                                  # the foot of a leaf, sawn off: a shallow trough with a broad end
        L, w, x, y, a, sd = k.u(.18, .34), k.u(.05, .08), k.u(-R, R) * .6, k.u(-R, R) * .5, k.u(0, 360), i
        with k.at(x, y, 0, rz=a):
            k.grid(lambda u, v: ((u - .5) * 2 * w * (.45 + .55 * v ** 2), (v - .5) * L, .006 + .5 * w * (2 * u - 1) ** 2 * (.5 + .5 * v) + .05 * L * v ** 2), 6, 6, Mat("wood", k.pick("#9a7a50 #7d5f40 #b0905f"), .85, wear=.2, dirt=.4, scale=.5), thick=.010)
    beads(k, scatter(g, k.each([36, 60, 20, 44]), R), .0085, ["#c9722a", "#b85a26", "#8a4a2a", "#d8923a"], squash=1.0)


def frond_feather(k, L, W, tint, n, arch=.12, droop=.7, dry=.0):
    """a feather of a palm along +x, lying on the ground: a rib and its leaflets"""
    g = np.random.default_rng((k.seed, 2))
    ax = lambda t: np.column_stack([(t - .42) * L, arch * L * .5 * np.sin(t * 2.6 + .3) - arch * L * .25, .022 + .10 * L * arch * np.sin(math.pi * np.clip(t, 0, 1))])  # noqa: E731
    t = np.linspace(0, 1, 6 if k.lod else 14)
    k.tube(ax(t), np.interp(t, [0, .2, 1], [.024, .013, .003]), Mat("wood", lin(tint) * .9, .6, wear=.1, dirt=.25, scale=.6), 6, flat=.7, up=(0, 0, 1))
    if k.lod:
        n = n // 3
    V, F, U, C = [], [], [], []
    m = 2 if k.lod else 4
    for i in range(n):
        q = .13 + .86 * (i + .5) / n
        o, d = ax(np.array([q]))[0], (ax(np.array([q + .01])) - ax(np.array([q - .01])))[0]
        d /= np.linalg.norm(d)
        for s in (-1, 1):
            l = W * np.interp(q, [.13, .3, .7, 1], [.55, 1, .9, .28]) * g.uniform(.8, 1.12)
            e = np.array([-d[1], d[0], 0]) * s
            a = math.radians(np.interp(q, [.13, 1], [62, 28]) + g.normal(0, 7))
            D = d * math.cos(a) + e * math.sin(a)
            wd, b, lift, c = (.013 if not k.lod else .034) * g.uniform(.8, 1.2), g.normal(0, .12), g.uniform(.0, .10), lin(tint) * g.uniform(.72, 1.25)
            h = np.array([-D[1], D[0], 0])
            j0 = len(V)
            for j in range(m + 1):
                u = j / m
                p = o + D * l * u + h * b * l * u * u
                p[2] = max(.003, o[2] * (1 - u) ** 1.2 + lift * l * math.sin(u * 3.0) * (1 - droop * u) * 1.4 + .004)
                w = wd * (1 - u) ** .6 * (.6 + .4 * min(1, u * 6)) + .0006
                V += [p - h * w / 2, p + h * w / 2 + [0, 0, w * .4]]
                U += [(0, u), (1, u)]
                C += [c * (1 - .15 * u)] * 2
            F += [(j0 + 2 * j, j0 + 2 * j + 1, j0 + 2 * j + 3, j0 + 2 * j + 2) for j in range(m)]
    F, U = np.array(F), np.array(U)
    k.add(np.array(V), F, Mat("blade", "#ffffff", .6, wear=0, dirt=.2, dust=.15, cut=True), U[F].reshape(-1, 2), tint=np.array(C), sharp=60)


def frond_fan(k, x, y, R, stalk, tint, rz, crush=.5, seed=2):
    """a fan of a Washingtonia: a stalk with thorns and a pleated fan, half closed"""
    g = np.random.default_rng((k.seed, seed))
    with k.at(x, y, 0, rz=rz):
        k.tube([(0, -stalk, .010), (.01, -stalk * .5, .016), (0, 0, .024)], [.021, .015, .011], Mat("wood", lin(tint) * .8, .6, wear=.1, dirt=.25, scale=.6), 6, flat=.6, up=(0, 0, 1))
        if not k.lod:
            a = np.arange(16)
            rods(k, np.column_stack([np.where(a % 2, 1, -1) * .020, -stalk + stalk * (a + .5) / 17]), .016, np.where(a % 2, -1, 1) * 1.0, .003, lin(tint) * .5, z=.012)
        n = 16 if k.lod else 36
        V, F, U, C = [], [], [], []
        m = 2 if k.lod else 5
        for i in range(n):
            a = math.radians(np.interp(i, [0, n - 1], [-125, 125]) * (1 - .35 * crush) + g.normal(0, 3))
            l, c = R * (.72 + .28 * math.cos(a * .6)) * g.uniform(.86, 1.06), lin(tint) * g.uniform(.72, 1.22)
            D, h = np.array([math.sin(a), math.cos(a), 0]), np.array([math.cos(a), -math.sin(a), 0])
            b, zz, j0 = g.normal(0, .10), g.uniform(.01, .10) * crush, len(V)
            for j in range(m + 1):
                u = j / m
                p = D * l * u + h * b * l * u ** 3 * .6
                p[2] = .020 * (1 - u) + .004 + zz * R * math.sin(min(u * 1.25, 1) * math.pi) + .06 * R * crush * (i % 2) * u * (1 - u)
                w = (.036 * R / .75 * (2.2 if k.lod else 1)) * np.interp(u, [0, .35, .65, 1], [.18, .95, 1, .04])
                V += [p - h * w / 2, p + [0, 0, w * .35], p + h * w / 2]
                U += [(0, u), (.5, u), (1, u)]
                C += [c * (1.05 - .2 * u)] * 3
            F += [(j0 + 3 * j + q, j0 + 3 * j + q + 1, j0 + 3 * j + q + 4, j0 + 3 * j + q + 3) for j in range(m) for q in (0, 1)]
        F, U = np.array(F), np.array(U)
        k.add(np.array(V), F, Mat("blade", "#ffffff", .7, wear=0, dirt=.2, dust=.15, cut=True), U[F].reshape(-1, 2), tint=np.array(C), sharp=60)


@kind("palm_frond", 9, {}, "nature", scale=(.85, 1.12), budget=4200, coarse=700)
def palm_frond(k):
    """fronds that the wind has brought down, along x: 0-2 fans, 3-5 the long feathers of a Canary palm, 6-8 those of a queen palm"""
    c = k.each(["#b5955f", "#a58a58", "#9a9a54", "#b08a4e", "#a57a44", "#8f9450", "#b08e58", "#a8844e", "#8a9a50"])
    if k.n < 3:
        for i in range([1, 3, 2][k.n]):
            frond_fan(k, k.u(-.25, .25) * (i > 0), .1 + .25 * i, k.u(.62, .8), k.u(.6, .95), c, [-80, 95, -100][i] + k.u(-12, 12), k.u(.3, .8), 2 + i)
    elif k.n < 6:
        frond_feather(k, k.each([2.9, 2.3, 2.6] * 3), .46, c, 62, arch=k.each([.10, .22, -.14] * 3))
    else:
        frond_feather(k, k.each([2.3, 1.9, 2.6] * 3), .52, c, 74, arch=k.each([.16, -.12, .24] * 3), droop=1.0)


# the colour of each look of gutter_leaves is that of a tree (pipeline/items_place.py FALL): what pictures, how long, which tints, how many
GUTTER = [(("leaf_1", "leaf_2", "leaf_3", "litter_0", "litter_1"), .10, ("#c8bcae", "#b8ad9e", "#d0c4b0", "#a89c8c"), 52),                 # plane
          (("litter_0", "leaf_6", "leaf_8", "litter_1", "litter_0"), .12, ("#a8987c", "#94866c", "#b8a88c", "#c8bca4"), 44),               # magnolia, metrosideros
          (("litter_3", "litter_2", "litter_0", "leaf_9", "litter_3"), .075, ("#e0d4bc", "#d0c4a8", "#c8bca4", "#b8ae98"), 62),            # ginkgo, pittosporum
          (("litter_1", "litter_2", "leaf_4", "leaf_5", "litter_0"), .08, ("#d8c4b4", "#c8b4a4", "#d0c0b0", "#b0a090"), 64),               # cherry, brisbane box
          (("leaf_6", "leaf_7", "laurel_0", "litter_0", "litter_3"), .065, ("#c8b890", "#b4a478", "#c0b494", "#a89c80"), 72),              # ficus, olive
          (("litter_0", "laurel_1", "litter_1"), .08, ("#b8ac98", "#a89c88"), 14),                                                         # pine and gum: needles
          (("litter_3", "litter_1", "litter_0", "leaf_9"), .05, ("#d8ccb4", "#c8bca4", "#b8ac98"), 80),                                    # elm
          (("litter_0", "leaf_4", "litter_1", "litter_0"), .062, ("#b8a0a4", "#a48c90", "#c0acac", "#988488"), 72)]                       # plum
KERB = .13


@kind("gutter_leaves", 8, {}, "nature", far=False, scale=(.85, 1.25), budget=1500, coarse=170)
def gutter_leaves(k):
    """what lies along the kerb, 1.9 m of it, the kerb's face at y = +0.13: leaves the water left in drifts against it, some leaning on it, most of them dull, a few fresh,
    some torn, some dark and wet; grit and silt in the corner, stalks, an end of a cigarette. Each look has the colour of a tree (GUTTER); 5 with needles"""
    k.centre = (0, 0)                                                                      # the kerb stays where the placement puts it
    g = np.random.default_rng((k.seed, 1))
    names, L, tints, n = GUTTER[k.n]
    piles = k.each([2, 3, 2, 4, 3, 2, 3, 2])
    P, drift = drifts(g, n, .92, KERB - .012, .10, piles, out=.035)
    lean = drift & (g.random(n) < .12) & (P[:, 1] > KERB - .05)                            # some stand up against the kerb's face
    yaw = np.where(lean | (g.random(n) < .4), np.where(g.random(n) < .5, 0, math.pi) + g.normal(0, .3, n), g.uniform(0, TAU, n))      # the water lays many along the kerb
    tilt = np.where(lean, g.uniform(30, 70, n), 0)
    P = np.column_stack([P, np.where(drift, g.uniform(0, .006, n), 0)])                    # in a drift they lie on one another
    order = np.argsort(-P[:, 1] + g.normal(0, .02, n))
    P, yaw, tilt, drift = P[order], yaw[order], tilt[order], drift[order]
    P[:, 2] += np.where(drift, np.arange(n) / n * .004, 0)
    scanned(k, P, L, names, tints, curl=.35, cup=.32, crumple=.45, wet=.22, grime=.35, torn=.16, yaw=yaw, tilt=tilt, bound=KERB, z=.0015, seed=2)
    silt, sand = lin("#3a332c"), lin("#8a7f70")
    m = 70 if k.lod else 260                                                               # grit: crumbs, thickest in the corner and in the drifts
    Q, _ = drifts(g, m, .95, KERB - .004, .05, piles + 1, share=.5, out=.018)
    c = np.where(g.random((m, 1)) < .7, silt, sand) * g.uniform(.55, 1.4, (m, 1))
    rods(k, Q, g.uniform(.005, .016, m) * (2 if k.lod else 1), g.uniform(0, TAU, m), .0035 * (1.8 if k.lod else 1), c, mat=Mat("soil", "#ffffff", .95, wear=0, dirt=.2, cut=True), seed=8)
    if k.n == 5:
        q = 50 if k.lod else 170
        Q, _ = drifts(g, q, .9, KERB - .01, .06, piles, out=.03)
        rods(k, Q, g.uniform(.07, .13, q), math.pi / 2 + g.normal(0, .5, q), .0015 * (2.2 if k.lod else 1), np.array([lin(c) for c in ("#8a6a48", "#74583c", "#9a8462", "#5a4a36")])[g.integers(0, 4, q)], lift=.006)
    if k.n in (0, 3, 4, 6) and not k.lod:
        for i in range(3):
            x, y, a = k.u(-.8, .8), k.u(.04, .11), k.u(0, TAU)
            k.tube([(x, y, .004), (x + .026 * math.cos(a), y + .026 * math.sin(a), .004)], .0036, Mat("paper", k.pick("#b8843f #dcd8cd"), .8, wear=0, dirt=.6), 6, flat=.8)
    for i in range(4):                                                                     # stalks and twigs, most along the kerb
        x, y, a, l = k.u(-.8, .8), KERB - k.u(.01, .12), k.u(-.5, .5) + math.pi * (i % 2), k.u(.05, .18)
        b = k.u(-.12, .12) * l
        P = np.array([(x, y, .0018), (x + l * .45 * math.cos(a) - b * math.sin(a), y + l * .45 * math.sin(a) + b * math.cos(a), .0058), (x + l * math.cos(a), y + l * math.sin(a), .0018)])
        P[:, 1] = np.minimum(P[:, 1], KERB - .004)
        k.tube(P, [.0024, .0018, .0009], Mat("straw", "#5a4a38", .9, wear=0, dirt=.3), 4, detail=i % 2 == 1)
    if k.n in (1, 6):
        crumple(k, (k.u(-.6, .6), .08, .018), .022, "#d8d4c8")


# ------------------------------------------------------------------ what people drop
STREET = {"sidewalk_shop": 2, "sidewalk_home": 1, "bus_stop": 2, "alley": 2}


def drop(name, looks, places=STREET, budget=2400, coarse=260):
    return kind(name, looks, places, "litter", far=False, budget=budget, coarse=coarse, scale=(.95, 1.05))


def crisp(k, x, y, W, H, tint, back, rz, seed, puff=.02, foil="#c9ccce", stripe=None, open_=.6, label=None):
    """a bag of crisps, empty: two sheets of foil that gape at one end"""
    sd = (k.seed + seed) % 991
    for s, c in ((1, tint), (-1, back)):
        def fn(u, v):
            n = np.abs(vnoise(np.column_stack([u * W * 9, v * H * 9, 0 * u]), .7, sd, 2) * 2 - 1) + .55 * np.abs(vnoise(np.column_stack([u * W * 9, v * H * 9, 0 * u + 5]), .28, sd, 1) * 2 - 1)
            belly = np.sin(math.pi * u) ** .7 * np.clip(np.interp(v, [0, .06, .5, 1], [0, .25, 1, open_ * 1.2]), 0, 2)
            z = .006 + s * (puff * belly * (.35 + 1.0 * n)) + puff * .55 * belly + .017 * n * min(1, W / .12)
            x_ = (u - .5) * W * (1 - .10 * belly * n)
            z = np.maximum(z, .0012 + (.0006 if s > 0 else 0))
            return x_, (v - .5) * H + .004 * np.sin(u * 14 + sd), z
        with k.at(x, y, 0, rz=rz):
            m = Mat("film", c, .25, .25, wear=.25, dirt=.25, scale=.5, cut=False)
            if s > 0 and label:
                m = Mat(label=label, rough=.25, wear=.2, dirt=.25)
            k.grid(fn, 14, 17, m, sharp=24)
            if s > 0 and stripe:
                for v0, v1, q in stripe:
                    k.grid(lambda u, v: (fn(.06 + .88 * u, v0 + (v1 - v0) * v)[0], fn(.06 + .88 * u, v0 + (v1 - v0) * v)[1], fn(.06 + .88 * u, v0 + (v1 - v0) * v)[2] + .0011), 11, 4, m.but(tint=q), sharp=28, detail=False)


@drop("crisp_bags", 8, STREET | {"park": 3, "parking_lot": 2, "stoop": 1})
def crisp_bags(k):
    """wrappers of snacks: crisps, a bar of chocolate, sweets"""
    c = k.each([("#c8322c", "#f2d9a0", "#7a1c1a"), ("#2f6f9a", "#f0ead8", "#1f3f5f"), ("#d8a53a", "#7a3a1c", "#f5ecd0"), ("#3f7a4c", "#e8e0b8", "#1f4a2c"), ("#6a3a7a", "#f0c84a", "#3a1f4a"), ("#26282b", "#d8523a", "#e8e2d4"), ("#e07a2c", "#fbf3e2", "#7a2c1a"), ("#c86a8c", "#f5e9e4", "#7a2a4a")])
    if k.n in (0, 1, 3, 4, 7):
        crisp(k, 0, 0, .15, .21, c[0], "#c4c7c9", k.u(0, 360), 1, k.u(.012, .026), open_=k.u(.3, 1), label=f"chips_{[0, 1, 0, 2, 3, 0, 0, 1][k.n]}")
    else:                                                                                  # bars: long and narrow, torn open
        for i in range(2 if k.n != 5 else 3):
            crisp(k, (i - .5) * .13, k.u(-.05, .05), .052, k.u(.11, .15), c[0] if i % 2 == 0 else c[2], "#cfd1d2", k.u(0, 360), 3 + i, .007, stripe=[(.3, .7, c[1])], open_=1)
    if k.n == 0 or k.n == 4:
        g = np.random.default_rng((k.seed, 4))
        leaves(k, scatter(g, 9, .13), .028, .42, ["#d8a848", "#c98f36"], OVAL, curl=.5, fold=.3, mat=Mat("cardboard", "#ffffff", .7, wear=0, dirt=.05, cut=True), nt=3)


def mask(k, x, y, rz, tint, seed, crush=.3):
    """a pleated face mask with its loops"""
    sd = (k.seed + seed) % 983
    m = Mat("fleece", tint, .9, wear=0, dirt=.3, scale=.3)

    def fn(u, v):
        n = vnoise(np.column_stack([u * 1.4, v * 1.2, 0 * u]), .5, sd, 2)
        return (u - .5) * .17 * (1 - .12 * crush * n), (v - .5) * (.085 + .05 * np.sin(math.pi * u)), .004 + .030 * crush * n * np.sin(math.pi * u) + .0022 * (np.floor(v * 6) % 2) + .012 * np.sin(math.pi * u) * np.sin(math.pi * v)
    with k.at(x, y, 0, rz=rz):
        k.grid(fn, 14, 12, m, thick=.0009, sharp=35), k.grid(lambda u, v: fn(.0 + u, .93 + .07 * v)[:2] + (fn(u, .93 + .07 * v)[2] + .0012,), 12, 1, m.but(tint=lin(tint) * 1.15), thick=.0006, detail=True)
        for s in (-1, 1):
            a, b, o = np.array([s * .085, .038, .005]), np.array([s * .085, -.038, .005]), k.u(.02, .06)
            k.tube(spline([a, (s * (.10 + o), .028 + k.u(-.02, .02), .003), (s * (.115 + o), -.008, .003), (s * (.10 + o * .5), -.03, .003), b], 4), .0013, m.but(tint="#e4e4e0"), 4, detail=True)


@drop("face_mask", 5, STREET | {"park": 1, "parking_lot": 2})
def face_mask(k):
    mask(k, 0, 0, k.u(0, 360), k.each(["#8fb8cf", "#dfe2e2", "#2c2e31", "#8fb8cf", "#c8d8e0"]), 1, k.each([.25, .8, .5, 1.1, .4]))


@drop("napkins", 5, {"sidewalk_shop": 3, "cafe": 3, "bus_stop": 1, "park": 2, "alley": 1})
def napkins(k):
    """paper napkins: a ball, one blown flat, a drift of them"""
    t = k.each(["#e9e5da", "#d8c8a4", "#f0eee6", "#e4dcc8", "#d8c8a4"])
    for i in range(k.each([1, 2, 3, 2, 4])):
        x, y, sd = k.u(-.12, .12) * (i > 0), k.u(-.12, .12) * (i > 0), k.seed % 733 + i
        if (i + k.n) % 2 == 0:
            crumple(k, (x, y, .022), k.u(.02, .03), t)
        else:
            with k.at(x, y, 0, rz=k.u(0, 360)):
                k.grid(lambda u, v: ((u - .5) * .13, (v - .5) * .125, .0015 + .035 * np.abs(vnoise(np.column_stack([u, v, 0 * u]), .5, sd, 2) * 2 - 1) ** 1.4 + .03 * np.clip(u - .7, 0, 1) * (sd % 2)), 9, 9, Mat("paper", t, .95, wear=0, dirt=.3, cut=False), thick=.0008, sharp=40)
    if k.n in (1, 4):
        k.decal("splat_1", (.03, .02, .001), (0, 0, 1), w=.06, tint="#8a3a1c", rough=.4, detail=True)


def bag(k, L, W, h, tint, seed, x=0, y=0, rz=0, handles=True, rough=.3):
    """a thin carrier bag that the wind has left: blown up at one end, flat at the other"""
    sd = (k.seed + seed) % 977
    m = Mat("film", tint, rough, wear=0, dirt=.25, scale=.6, cut=False)

    def fn(u, v):
        a = u * TAU
        e = np.column_stack([np.cos(a) * .9, np.sin(a) * .9, v * 2.4])
        n = np.abs(vnoise(e, .55, sd, 2) * 2 - 1)
        full = np.interp(v, [0, .08, .35, .7, 1], [.05, .55, 1, .55, .25])
        w = W / 2 * np.interp(v, [0, .1, .6, 1], [.8, 1, .95, .85])
        return w * np.cos(a) * (1 - .22 * n), (v - .5) * L + .03 * np.sin(3 * a + sd) * v, np.maximum(.002, h * full * (.5 + .5 * np.sin(a)) * (.45 + 1.1 * n) + .004 * np.sin(a))
    with k.at(x, y, 0, rz=rz):
        k.grid(lambda u, v: fn(1 - u, v), 26, 16, m, closed_u=True, sharp=30)
        if handles:
            for s in (-1, 1):
                k.grid(lambda u, v: (s * W * .30 + (u - .5) * .055 + .03 * s * np.sin(v * 3), L / 2 - .02 + v * .15, .004 + .025 * np.sin(v * math.pi) * (1 + .5 * np.sin(sd + s)) + .006 * np.abs(2 * u - 1)), 3, 6, m, thick=.0009, sharp=40)


@drop("plastic_bag", 7, STREET | {"park": 1, "parking_lot": 3, "yard": 0.5})
def plastic_bag(k):
    c = k.each(["#e9e9e4", "#d8dcdc", "#2a2c2e", "#e4ddc8", "#c8d4d8", "#d8a8a0", "#3a6a8a"])
    bag(k, k.u(.36, .46), k.u(.26, .32), k.each([.10, .05, .13, .03, .16, .07, .09]), c, 1, rz=k.u(0, 360))
    if k.n == 1:
        bag(k, .30, .22, .03, "#e4e4de", 5, .24, .1, 80, False)


def clear_cup(k, x, y, z, tint, rx=0, rz=0, straw="#c23a2c", crush=0.0, level=None):
    """a tall cup of clear plastic with a flat lid and a straw; the plastic takes the colour of what is behind it, as nothing here can be looked through"""
    m = Mat("film", "#c9cfd0", .10, wear=0, dirt=.15, scale=1.4, cut=False)
    sd = k.seed % 971
    fn = lambda P: P if not crush else np.column_stack([P[:, 0], P[:, 1] * (1 - crush * np.sin(np.clip(P[:, 2] / .14, 0, 1) * math.pi) * (.6 + .5 * vnoise(P, .05, sd))), P[:, 2]])  # noqa: E731
    w = lambda h: .030 + .0155 * h / .138  # noqa: E731
    with k.at(x, y, z, rx=rx, rz=rz), k.warp(fn):
        h = .138 * (level or .06)
        c = lin(tint) * .75 + lin("#c9cfd0") * .12
        k.lathe([(0, .003), (.028, .001), (.030, .004), (w(h * .5), h * .5), (w(h), h)], m.but(tint=c, rough=.08), 24, least=9)      # the drink
        if level:                                                                          # ice on top of it, then melt water running down the inside
            k.lathe([(w(h), h), (w(h + .014), h + .014)], m.but(tint=c * .5 + lin("#d4dadb") * .5), 24, least=9)
            h += .014
        k.lathe([(w(h), h), (.0455, .138), (.0475, .140), (.0455, .1405)], m, 24, least=9)
        k.lathe([(.0480, .138), (.0490, .145), (.044, .147), (.012, .1465)], m.but(tint="#dde1e1"), 24, least=9), k.lathe([(.012, .1465), (0, .1462)], m.but(tint="#3a3d3e"), 12, least=6)
        k.tube([(.002, 0, .135), (.010, .002, .15), (.017, .004, .215)], .0032, Mat("plastic", straw, .4, wear=0, dirt=.1), 6)
        for a, b in ((.098, .112), (.1155, .1175)):                                          # rings printed on it
            k.lathe([(w(a) + .0004, a), (w(b) + .0004, b)], Mat("paint", straw, .3, wear=.1, dirt=.1), 24, detail=True)


@drop("iced_drink", 6, {"sidewalk_shop": 3, "cafe": 2, "bus_stop": 4, "park": 2, "stoop": 2, "sidewalk_home": 1, "parking_lot": 2})
def iced_drink(k):
    """a cold drink in a clear cup: left standing, tipped over, run out"""
    t = k.each(["#8a5a34", "#c23a2c", "#7a4a2a", "#d8b98a", "#9ab04a", "#5a2f20"])
    if k.n in (0, 3, 4):
        clear_cup(k, 0, 0, 0, t, rz=k.u(0, 360), straw=k.each(["#2f8a5a", "#c23a2c", "#c23a2c", "#26282b", "#e8e2d4", "#2f8a5a"]), level=k.each([.35, 0, 0, .6, .25, 0]))
    else:
        k.decal(f"splat_{k.n % 5}", (.03, -.13, 0), (0, 0, 1), w=k.u(.2, .32), tint=lin(t) * .5, rough=.12)
        clear_cup(k, 0, .07, .044, t, rx=94, rz=k.u(-20, 20), crush=k.each([0, .2, .7, 0, 0, .4]))
        if k.n in (1, 5):
            g = np.random.default_rng((k.seed, 3))
            for i in range(6):
                k.box((g.normal(.02, .05), g.normal(-.13, .04), .008), (.016, .015, .014), Mat("ceramic", "#c4d0d2", .08, wear=0, dirt=0), .003, rot=g.uniform(0, 90), detail=i > 3)


@drop("takeaway_box", 7, {"sidewalk_shop": 3, "bus_stop": 3, "park": 3, "alley": 3, "stoop": 1, "parking_lot": 2}, budget=3000, coarse=260)
def takeaway_box(k):
    """clamshells and noodle boxes, open, with what is left inside"""
    g = np.random.default_rng((k.seed, 2))
    if k.n % 3 == 2:                                                                       # the folded box with a wire handle
        m = Mat("paper", "#eceae2", .6, wear=0, dirt=.25)
        lie = k.n == 5
        with k.at(0, 0, .042 if lie else 0, rx=88 if lie else 0, rz=k.u(0, 360)):
            R = [np.column_stack([np.array([-a, a, a, -a]), np.array([-b, -b, b, b]), np.full(4, z)]) for a, b, z in ((.036, .030, .002), (.050, .042, .088))]
            k.loft(R, m, caps=(True, False), sharp=30), k.loft([R[1] * [.96, .96, 1], R[0] * [.96, .96, 1] + [0, 0, .003]], m, caps=(False, True), sharp=30)
            for s, a in ((-1, 118), (1, 150)):
                with k.at(0, s * .042, .088, rx=-s * (a - 90)):
                    k.box((0, 0, .018), (.095, .0012, .036), m, 0)
            for s in (-1, 1):
                with k.at(s * .050, 0, .088, ry=s * 50):
                    k.box((0, 0, .016), (.0012, .078, .032), m, 0)
            k.tube([(-.050, 0, .072), (-.054, .01, .125), (0, .014, .142), (.054, .01, .125), (.050, 0, .072)], .0011, Mat("steel", "#b8babb", .3), 5, detail=True)
        for i in range(16 if not k.lod else 0):
            a, r = g.uniform(0, TAU), g.uniform(.02, .10)
            p = np.array([r * math.cos(a), r * math.sin(a) + (-.09 if lie else 0), .003])
            k.tube(spline([p, p + [*g.normal(0, .03, 2), .004], p + [*g.normal(0, .05, 2), 0]], 3), .0016, Mat("ceramic", "#d0a860", .5, wear=0, dirt=0), 4)
        return
    foam = k.n in (0, 3)
    m = Mat("foam", "#e9e7e0", .7, wear=.1, dirt=.3) if foam else Mat("cardboard", "#b89a6e", .85, wear=.2, dirt=.3)
    s = .20

    def half(h, flip):
        o = [np.column_stack([rrect(s * q, s * q, .02 * q, 3), np.full(16, z)]) for q, z in ((.80, 0), (1.0, h), (1.07, h), (1.07, h - .003), (.985, h - .003), (.79, .004))]
        k.loft(o, m, caps=(True, True), sharp=30)
    with k.at(rz=k.u(0, 360)), k.warp(lump(.006, .08, k.seed % 90)):
        half(.032, False)
        with k.at(0, s * .535, .034, rx=k.each([64, 95, 0, 78, 120, 0, 100])):
            with k.at(0, s * .535, 0):
                half(.032, True)
        if k.n in (0, 1, 6):                                                               # rice, salad, sauce
            beads(k, scatter(g, 60, .07), .0045, ["#e8dcc0", "#d8b878", "#c98a3a"], squash=.7, seed=6, mat=Mat("ceramic", "#ffffff", .5, wear=0, dirt=0), share=.3)
            leaves(k, scatter(g, 12, .07), .035, .35, ["#6a8a34", "#8aa044", "#c23a2c"], EGG, curl=.7, fold=.5, seed=7, nt=3, z=.006)
        k.decal("splat_2", (0, 0, .0045), (0, 0, 1), w=.12, tint="#8a3f1c", rough=.3, detail=True)
        with k.at(.03, -.01, .014, rz=35):
            fork(k, "#f0eee8")


def fork(k, c="#f0eee8", what=0):
    """a plastic fork or knife along y"""
    m = Mat("plastic", c, .35, wear=0, dirt=.1)
    P = [(-.004, -.08), (.004, -.08), (.0035, .02), (.011, .035), (.011, .07), (.0075, .07), (.0065, .045), (.003, .045), (.002, .072), (-.002, .072), (-.003, .045), (-.0065, .045), (-.0075, .07), (-.011, .07), (-.011, .035), (-.0035, .02)]
    if what:
        P = [(-.004, -.08), (.004, -.08), (.0045, .01), (.009, .02), (.009, .06), (.002, .085), (-.005, .08), (-.005, .01)]
    k.prism(P, .001, .0032, m)


@drop("cutlery", 5, {"sidewalk_shop": 2, "bus_stop": 2, "park": 3, "cafe": 1, "alley": 1}, budget=1400, coarse=150)
def cutlery(k):
    """what comes with the food: forks, chopsticks, sachets of sauce, a lid"""
    if k.n in (0, 3):
        for i in range(2):
            with k.at((i - .5) * .07, k.u(-.02, .02), .0, rz=k.u(-60, 60)):
                fork(k, k.each(["#f0eee8", "#f0eee8", "#26282b", "#26282b", "#f0eee8"]), i)
    if k.n in (1, 4):
        for i in range(2):
            k.beam((-.10, .01 + .02 * i, .003), (.105, -.012 + .035 * i, .003), .0055, .0045, Mat("wood", "#d8bc8a", .7, wear=0, dirt=.15), bev=.0006)
        k.grid(lambda u, v: ((u - .5) * .20, .06 + (v - .5) * .035, .002 + .006 * np.sin(u * 9)), 10, 2, Mat("paper", "#c8412f", .7, wear=0, dirt=.2, cut=False), thick=.0006)
    g = np.random.default_rng((k.seed, 3))
    for i in range(k.each([2, 3, 6, 2, 1])):
        x, y, a, c = *g.normal(0, .07, 2), g.uniform(0, 360), ["#c8322c", "#d8a52a", "#e9e6dc", "#6a4a2a"][int(g.integers(4))]
        with k.at(x, y, .001, rz=a):
            k.pillow((0, 0, .0028), (.030, .050, .0040), Mat("film", c, .3, .2, wear=.1, dirt=.2, scale=.5), .001, (4, 6, 1), puff=.0014), k.box((0, 0, .0016), (.034, .062, .0009), Mat("film", c, .3, .2, wear=.1, dirt=.2, scale=.5), 0)
        if i % 3 == 0:
            k.decal(f"splat_{i % 5}", (x + .02, y + .03, 0), (0, 0, 1), w=.05, tint=lin(c) * .8, rough=.3, detail=True)
    if k.n == 2:
        k.lathe([(0, .004), (.030, .004), (.033, .001), (.037, .001), (.037, .003), (.034, .006), (0, .0065)], Mat("plastic", "#e4e4e0", .3, wear=0, dirt=.2), 20)


@drop("receipts", 5, STREET | {"cafe": 1, "parking_lot": 1, "stoop": 1}, budget=1200, coarse=130)
def receipts(k):
    """slips of paper: receipts that curl, tickets, a lottery slip"""
    for i in range(k.each([1, 3, 2, 5, 2])):
        L, W, sd = k.u(.09, .24) if k.n != 3 else .06, .078 if k.n != 3 else .032, i * 7 + k.seed % 97
        c = k.pick("#ecebe4 #e4e4e2 #f0ede0") if k.n != 3 else k.pick("#d8862c #c8c4b4 #c84a3a")
        with k.at(k.u(-.12, .12) * (i > 0), k.u(-.12, .12) * (i > 0), .001 + .001 * i, rz=k.u(0, 360)):
            f = lambda u, v: ((u - .5) * W, (v - .5) * L, .001 + (.12 * L + .02) * np.abs(2 * v - 1) ** 2.4 * (.6 + .4 * np.sin(sd)) + .004 * np.sin(u * 3 + v * 7 + sd))  # noqa: E731
            k.grid(f, 3, 12, Mat("paper", c, .6, wear=0, dirt=.15, cut=False, var=.02), thick=.0004, sharp=60)
            g = np.random.default_rng((k.seed, i))
            for q in range(int(L / .009) if not k.lod else 0):                             # lines of print
                a, w = -.43, g.uniform(.3, .8)
                v0 = .06 + q * .009 / L
                if v0 > .94 or g.random() < .2:
                    continue
                k.grid(lambda u, v: f(.5 + a + w * u, v0 + .0032 / L * v)[:2] + (f(.5 + a + w * u, v0 + .0032 / L * v)[2] + .0007,), 1, 1, Mat("paint", "#55585c", .8, wear=.3, dirt=0, cut=True))


def glove(k, x, y, tint, rz, seed, m=None):
    """a knitted or rubber glove lying flat"""
    m = m or Mat("fleece", tint, .95, wear=0, dirt=.3, scale=.5)
    g = np.random.default_rng((k.seed, seed))
    with k.at(x, y, 0, rz=rz), k.warp(lump(.004, .05, seed)):
        k.loft([circle(w, 14)[:, [0, 2, 1]] * [1, 1, .30] + [0, yy, .012] for w, yy in ((.034, -.10), (.036, -.09), (.034, -.05), (.042, -.01), (.043, .02), (.036, .035))], m, sharp=50)
        for i, (a, l) in enumerate(((-13, .066), (-3, .078), (5, .073), (16, .056))):
            b = math.radians(a + g.normal(0, 5))
            o = np.array([(i - 1.5) * .021, .028, .012])
            d = np.array([math.sin(b), math.cos(b), 0])
            k.tube([o, o + d * l * .5 + [0, 0, .003], o + d * l * .92, o + d * l], [.0115, .011, .010, .005], m, 8, flat=.7, up=(0, 0, 1))
        s = -1
        k.tube([(s * .036, -.03, .012), (s * .058, .0, .013), (s * .066, .028, .011), (s * .068, .036, .010)], [.013, .0125, .011, .005], m, 8, flat=.75, up=(0, 0, 1))


@drop("lost_glove", 5, {"sidewalk_home": .5, "sidewalk_shop": .3, "bus_stop": .6, "park": .6, "stoop": .3}, budget=2600, coarse=300)
def lost_glove(k):
    """one glove: wool, a child's, a gardener's, rubber"""
    c = k.each(["#2b2f3a", "#a83f5a", "#c4a05a", "#6fa8c8", "#8a4a2f"])
    glove(k, 0, 0, c, k.u(0, 360), 3 + k.n, Mat("rubber", c, .4, wear=0, dirt=.2) if k.n == 3 else Mat("leather", c, .7, wear=.2, dirt=.3, scale=.6) if k.n in (2, 4) else None)


@drop("hubcap", 5, {"parking_lot": 2, "alley": 1}, budget=3200, coarse=320)
def hubcap(k):
    """a wheel cover that has come off: on its face, or leaned on the kerb behind it (y > 0)"""
    n, r = k.each([7, 5, 10, 6, 9]), .195
    m = Mat("plastic", k.each(["#a4a9ad", "#868b8f", "#b2b6b9", "#26282b", "#a0a6ab"]), .32, .55, wear=.35, dirt=.22, dust=.3)
    lean = k.n % 2 == 0
    with k.at(0, .10 if lean else 0, r * .93 if lean else .004, rx=-72 if lean else 0, rz=0 if lean else k.u(0, 360)):
        k.lathe([(r * .97, 0), (r, .006), (r, .018), (r * .96, .022), (r * .90, .018)], m, 40, least=14)
        for i in range(n):
            with k.at(rz=360 * i / n):
                a = math.pi / n
                q = [(r * .20 * math.cos(-a), r * .20 * math.sin(-a)), (r * .92 * math.cos(-a * .52), r * .92 * math.sin(-a * .52)), (r * .925, 0), (r * .92 * math.cos(a * .52), r * .92 * math.sin(a * .52)), (r * .20 * math.cos(a), r * .20 * math.sin(a))]
                k.prism(q, .012, .020, m, .002)
        k.lathe([(0, .030), (.030, .029), (.044, .022), (.046, .010), (0, .010)], m, 20, least=8)
        k.lathe([(0, .0315), (.018, .031), (.019, .029)], Mat("paint", k.each(["#2f5f9a", "#26282b", "#a8322c", "#c9cbcc", "#26282b"]), .3), 14, detail=True)
    k.touch((0, 0, .02), .2, .3, dirt=True)


@drop("lamp_shards", 5, {"parking_lot": 1}, budget=2200, coarse=140)
def lamp_shards(k):
    """after a bump: pieces of a tail lamp, of a mirror, of a bumper, some glass"""
    g = np.random.default_rng((k.seed, 2))
    cols = k.each([["#b01c1a", "#b01c1a", "#d8d4cc"], ["#d8702a", "#e4e6e6", "#b01c1a"], ["#b01c1a", "#26282b"], ["#e4e6e6", "#cfd4d6", "#26282b"], ["#b01c1a", "#d8702a", "#1f3f6a"]])
    n = k.each([46, 60, 34, 52, 44])
    n = n // 4 if k.lod else n
    P = np.column_stack([g.normal(0, .24, n), g.normal(0, .12, n)])
    for i, p in enumerate(P):
        s, a = g.uniform(.006, .030) * (1.7 if k.lod else 1) * (1.8 if i < 4 else 1), g.uniform(0, 360)
        q = [(s * r * math.cos(b), s * r * math.sin(b)) for r, b in zip(g.uniform(.45, 1.2, 5), np.linspace(0, TAU, 5, endpoint=False) + g.normal(0, .2, 5))]
        with k.at(*p, .0015 + .002 * g.random(), rx=g.normal(0, 14), ry=g.normal(0, 14), rz=a):
            k.prism(q, 0, .0024, Mat("ceramic", cols[int(g.integers(len(cols)))], .08, wear=0, dirt=.1))
    if k.n in (2, 4):                                                                      # a strip of trim
        k.tube(spline([(-.32, .08, .008), (-.1, .12, .014), (.14, .10, .010), (.30, .03, .008)], 4), .009, Mat("plastic", "#26282b", .45, wear=.4, dirt=.4), 6, flat=.5)


@drop("tyre_shred", 4, {"parking_lot": .5, "alley": .5}, budget=2200, coarse=300)
def tyre_shred(k):
    """tread that has come off a tyre"""
    L, W, sd = k.each([.62, .4, .9, .5]), k.each([.12, .16, .10, .18]), k.seed % 89
    m = Mat("rubber", "#26272a", .85, wear=.3, dirt=.6)
    f = lambda u, v: ((u - .5) * L * (1 - .1 * np.sin(v * 5 + sd)) + .02 * np.sin(v * 9), (v - .5) * W * (1 + .35 * np.sin(u * 11 + sd)) + .05 * np.sin(u * 3 + sd), .010 + .16 * L * (2 * np.abs(u - .5)) ** 2.2 * (.6 + .4 * np.sin(sd)) + .010 * np.sin(u * 8 + sd))  # noqa: E731
    k.grid(f, 26, 6, m, thick=.011, sharp=40)
    for i in range(22 if not k.lod else 0):
        for j in (0, 1, 2):
            u, v = (i + .6) / 23, .20 + .28 * j
            p, q = (np.column_stack(f(np.array([a]), np.array([b])))[0] for a, b in ((u - .012, v - .09), (u + .012, v + .09)))
            k.beam(p + [0, 0, .008], q + [0, 0, .008], .016, .008, m, bev=0)
    for i in range(5 if not k.lod else 0):                                                 # cords
        x = k.u(-.4, .4) * L
        k.tube(spline([(x, W * .4, .02), (x + .03, W * .4 + .05, .012), (x + .02 + k.u(-.05, .05), W * .4 + .1, .003)], 3), .0008, Mat("steel", "#8a7a68", .5), 4)


@drop("lost_ball", 6, {"yard": 2, "park": 3, "playground": 3, "sidewalk_home": .4, "parking_lot": .3, "alley": .5}, budget=1600, coarse=220)
def lost_ball(k):
    """balls: tennis, rubber, foam, a small football"""
    r = k.each([.033, .033, .062, .11, .035, .09])
    c = k.each(["#c8d83a", "#a8a83a", "#c8322c", "#e8e4d8", "#2a78b8", "#d8702a"])
    m = Mat("fleece", c, .95, wear=0, dirt=.35, scale=.3) if k.n < 2 else Mat("rubber" if k.n != 3 else "leather", c, .5, wear=.3, dirt=.4)
    a = np.linspace(-math.pi / 2, math.pi / 2, 16 if not k.lod else 7)
    sq = 1.0
    k.lathe([(max(0, r * math.cos(q)), r * sq + r * sq * math.sin(q)) for q in a], m, 28, least=10, sharp=80)
    if k.lod:
        return
    if k.n in (0, 1):
        t = np.linspace(0, TAU, 40, endpoint=False)
        A, B = .44, .5
        X = np.column_stack([np.cos(t) * (1 - A * 0) * np.cos(A * np.sin(2 * t)), np.sin(t) * np.cos(A * np.sin(2 * t)), np.sin(A * 1.7 * np.sin(2 * t))])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        k.tube(X * r * 1.004 + [0, 0, r], .0014, Mat("rubber", "#e4e4d8", .8, wear=0, dirt=.3), 4, closed=True, simplify=False)
    elif k.n in (3, 5):
        for q in range(3):
            with k.at(0, 0, r * sq, rx=60 * q, rz=40 * q, s_=(1, 1, 1)):
                t = np.linspace(0, TAU, 36, endpoint=False)
                k.tube(np.column_stack([r * 1.001 * np.cos(t), r * 1.001 * np.sin(t), 0 * t]), .0016, Mat("rubber", "#26282b", .7, wear=0, dirt=.2), 4, closed=True, simplify=False)


@drop("broken_pot", 5, {"alley": 1, "stoop": 1, "yard": 2, "sidewalk_home": .4, "front_yard": .3}, budget=3000, coarse=360)
def broken_pot(k):
    """a flower pot that fell: the foot, the shards, the soil and what grew in it"""
    c = k.each(["#b5623c", "#a8553a", "#3a5f7a", "#d8d2c4", "#b5623c"])
    m = Mat("terracotta" if k.n in (0, 1, 4) else "ceramic", c, .8 if k.n in (0, 1, 4) else .25, wear=.2, dirt=.3, cut=False)
    g = np.random.default_rng((k.seed, 2))
    R, H = k.each([.11, .14, .10, .12, .16]), k.each([.18, .22, .19, .17, .26])
    top = np.interp(np.linspace(0, 1, 25), np.linspace(0, 1, 13), g.uniform(.12, .55, 13))
    k.grid(lambda u, v: ((R * .68 + R * .32 * v * np.interp(u, np.linspace(0, 1, 25), top)) * np.cos(u * TAU), (R * .68 + R * .32 * v * np.interp(u, np.linspace(0, 1, 25), top)) * np.sin(u * TAU), .004 + v * H * np.interp(u, np.linspace(0, 1, 25), top)), 24, 4, m, closed_u=True, thick=.009, sharp=30)
    k.lathe([(0, .012), (R * .68, .012), (R * .68, .002), (0, .002)], m, 18)
    a0 = k.u(0, 360)
    for i in range(k.each([5, 7, 6, 4, 8])):                                               # shards: pieces of the wall lying on their backs
        a, w, h, sd = math.radians(a0 + g.normal(0, 55)), g.uniform(.4, 1.0), g.uniform(.05, .11), i
        d = R + g.uniform(.03, .20)
        c4 = np.array([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]) * (1 + g.uniform(-.55, .25, (4, 2)))      # four broken corners, straight edges between them
        with k.at(d * math.cos(a), d * math.sin(a), 0, rz=g.uniform(0, 360)):
            def piece(u, v, c4=c4, w=w, h=h, up=i % 3 > 0):
                q = [(1 - u) * (1 - v) * c4[0][o] + u * (1 - v) * c4[1][o] + u * v * c4[2][o] + (1 - u) * v * c4[3][o] for o in (0, 1)]
                b = R * (np.cos(q[0] * w) - math.cos(.6 * w))
                return R * np.sin(q[0] * w), q[1] * h, .005 + (b if up else R * (1 - math.cos(.6 * w)) - b)
            k.grid(piece, 5, 3, m, thick=.008, sharp=30)
    p = np.array([math.cos(math.radians(a0)), math.sin(math.radians(a0))]) * R * .9
    k.grid(lambda u, v: (p[0] + v * R * 1.35 * np.cos(u * TAU) * (1 + .25 * np.sin(u * 17)), p[1] + v * R * 1.2 * np.sin(u * TAU) * (1 + .2 * np.sin(u * 13)), .001 + .045 * (1 - v) ** 1.2 * (1 + .4 * np.sin(u * 30 + v * 9))), 22, 5, Mat("soil", "#3a2e24", .95, wear=0, dirt=.1, cut=False), closed_u=True, sharp=40)
    if k.n != 3:
        leaves(k, p + scatter(g, k.each([14, 20, 9, 0, 24]), R * 1.1), .10, .16, k.each([("#6a7a3a", "#8a8a44"), ("#8a7a44", "#a5894a"), ("#5f7a3c", "#7a8f4a"), ("#777777",), ("#6f5a34", "#8a7040")]), LANCE, curl=.5, fold=.4, seed=6, z=.02, heap=.05)


@drop("fruit_peel", 6, {"sidewalk_shop": 1.5, "bus_stop": 1.5, "park": 3, "market": 2, "alley": 1}, budget=1500, coarse=170)
def fruit_peel(k):
    """the skin of a banana, of an orange, a core, a squashed tomato"""
    g = np.random.default_rng((k.seed, 2))
    if k.n in (0, 3):                                                                      # banana: four flaps from one stalk
        c = ["#d8b02c", "#6f4a22"][k.n == 3]
        for i in range(4):
            a, sd = 90 * i + g.normal(0, 14), i
            with k.at(0, 0, 0, rz=a):
                for s, q in ((1, c), (-1, "#e4d8b0" if k.n == 0 else "#8a6a44")):      # the skin above, its pale side below
                    k.grid(lambda u, v: (-(u - .5) * .030 * (1 - .75 * v ** 2) * s, .008 + v * .125, .014 * np.exp(-v * 9) + .003 + .020 * np.sin(np.clip(v, 0, 1) * math.pi) * (.5 + .5 * np.sin(sd * 2)) - .006 * (2 * u - 1) ** 2 * (1 - v) - (.0012 if s < 0 else 0)), 3, 7, Mat("leather", q, .5, wear=0, dirt=.2, cut=False, scale=.3), sharp=60)
        k.tube([(0, 0, .010), (.004, .002, .022), (.010, .003, .034)], [.007, .005, .006], Mat("leather", "#6f5a24", .7, wear=0), 6)
    elif k.n in (1, 4):                                                                    # orange: a spiral and scraps
        for i in range(5 if k.n == 1 else 1):
            sd = i
            with k.at(*(g.normal(0, .05, 2) if k.n == 1 else (0, 0)), .0, rz=g.uniform(0, 360)):
                if k.n == 4:
                    k.grid(lambda u, v: ((.043 - .022 * v + .012 * u) * np.cos(v * 11) + .012 * v, (.043 - .022 * v + .012 * u) * np.sin(v * 11), .002 + .030 * v ** 1.3 + .010 * (1 - u)), 3, 34, Mat("leather", "#dc7a1c", .5, wear=0, dirt=.15, cut=False, scale=.2), thick=.0022)
                else:
                    k.grid(lambda u, v: ((u - .5) * .042, (v - .5) * .034 * (1 + .3 * np.sin(u * 5 + sd)), .002 + .030 * ((u - .5) ** 2 + (v - .5) ** 2) * (1 if i % 2 else .8)), 5, 5, Mat("leather", "#dc7a1c" if i % 2 else "#e8cf9a", .5, wear=0, dirt=.15, cut=False, scale=.2), thick=.0024)
    elif k.n == 2:                                                                         # a core
        k.lathe([(0, .004), (.018, .002), (.021, .010), (.010, .024), (.009, .036), (.017, .052), (.016, .060), (0, .056)], Mat("leather", "#c4a868", .6, wear=0, dirt=.2, scale=.2), 14, c=(0, 0, 0)), k.tube([(0, 0, .055), (.004, 0, .070)], .0012, Mat("wood", "#4a3422"), 4)
    else:                                                                                  # tomatoes and leaves of a market
        k.decal("splat_3", (0, 0, 0), (0, 0, 1), w=.16, tint="#a82a1a", rough=.25)
        beads(k, scatter(g, 4, .06), .022, ["#b8321c", "#c84a24"], squash=.5, mat=Mat("ceramic", "#ffffff", .3, wear=0, dirt=.1))
        leaves(k, scatter(g, 8, .16), .13, .36, ["#8aa04a", "#a5b85a", "#c4c88a"], EGG, curl=.6, fold=.4, seed=7)


@drop("feathers", 4, {"park": 3, "alley": 1, "sidewalk_shop": .7, "waterfront": 3}, budget=1200, coarse=120)
def feathers(k):
    """of pigeons and gulls"""
    g = np.random.default_rng((k.seed, 2))
    n = k.each([5, 9, 14, 6])
    P = scatter(g, n, .2 if k.n != 2 else .28)
    leaves(k, P, k.each([.12, .09, .05, .16]), .13, k.each([("#6f757c", "#8a9096"), ("#e4e4e0", "#b8bcc0"), ("#7a8086", "#c4c6c8", "#4a4e54"), ("#e8e8e4", "#5a5e64")]), SPOON, bend=.08, curl=.25, fold=.12, nt=8, mat=Mat("blade", "#ffffff", .8, wear=0, dirt=.15, cut=True), share=1)


@drop("dog_bag", 5, {"park": 2, "sidewalk_home": .8, "stoop": .3, "tree_bed": 1.5}, budget=1300, coarse=150)
def dog_bag(k):
    """a small bag, tied, that somebody meant to pick up later"""
    c = k.each(["#2f7a4c", "#26282b", "#3f7fa8", "#8a5a9a", "#c8a43a"])
    sd = k.seed % 967

    def fn(u, v):
        a = u * TAU
        n = np.abs(vnoise(np.column_stack([np.cos(a), np.sin(a), v * 2]), .5, sd, 2) * 2 - 1)
        r = np.interp(v, [0, .12, .45, .72, .80, .86, 1], [.005, .038, .045, .020, .007, .008, .026]) * (1 + .5 * (n - .3))
        return r * np.cos(a) * 1.15, r * np.sin(a) * np.interp(v, [.8, 1], [1, .35]), np.maximum(.001, np.interp(v, [0, .12, .45, .8, 1], [.001, .008, .034, .062, .098])) + .006 * np.sin(a * 3) * (v > .85)
    k.grid(fn, 22, 18, Mat("film", c, .3, wear=0, dirt=.2, scale=.5, cut=False), closed_u=True, sharp=35)


@drop("lost_shoe", 5, {"alley": 2, "sidewalk_shop": .5, "bus_stop": .7, "kerb_bulk": 1, "parking_lot": 1}, budget=3000, coarse=360)
def lost_shoe(k):
    """one shoe on its side or upright: canvas, trainer, a child's rubber boot"""
    c, sole = k.each([("#26282b", "#e4e0d4"), ("#e4e2da", "#d8d4c8"), ("#d8a52a", "#d8a52a"), ("#a8322c", "#e4e0d4"), ("#4a5a6a", "#26282b")])
    if k.n != 2:
        with k.at(0, 0, .040 if k.n in (0, 3) else 0, rx=80 if k.n in (0, 3) else 0, rz=k.u(0, 360)):
            shoe(k, c, sole, cap=k.n != 4)
            k.lod or k.tube(spline([(.0, .02, .084), (-.012, .045, .070), (.02, .064, .030), (.05, .072, .008 if k.n not in (0, 3) else .03)], 4), .0018, Mat("canvas", "#e8e4d8", .9, wear=0, dirt=.4), 4)
        return
    with k.at(0, 0, .040, ry=84, rz=k.u(0, 360)):                                          # fallen on its side
        _boot(k, Mat("rubber", c, .35, wear=.3, dirt=.4), Mat("rubber", "#8a4a2a", .7, wear=.3, dirt=.6), .175, .185, 3)


@drop("lost_toy", 7, {"sidewalk_home": .4, "park": 1, "playground": 4, "stoop": .8, "yard": 2, "bus_stop": .3}, budget=3000, coarse=420)
def lost_toy(k):
    """what falls out of a pushchair: a rabbit of plush, a dummy, a small car, a spinner, bricks, a dinosaur"""
    if k.n in (0, 4):                                                                      # plush: rabbit, bear
        m = Mat("fleece", "#8a5f3f" if k.n == 4 else "#c9b8a4", .97, wear=0, dirt=.35, scale=.35)
        ball = lambda c, r, sq=(1, 1, 1), mm=m: k.grid(lambda u, v: (c[0] + r * sq[0] * np.sin(v * math.pi) * np.cos(u * TAU), c[1] + r * sq[1] * np.sin(v * math.pi) * np.sin(u * TAU), c[2] + r * sq[2] * np.cos(v * math.pi)), 16, 10, mm, closed_u=True, solid=True, sharp=80)  # noqa: E731
        with k.at(rz=k.u(0, 360)):
            ball((0, 0, .040), .046, (1, 1.2, .85)), ball((0, .088, .038), .038, (1, 1, .95)), ball((0, .098, .068), .014, (1.1, 1, .6), m.but(tint="#e4d8c8"))
            for s in (-1, 1):
                k.tube([(s * .030, .028, .035), (s * .062, .012, .024), (s * .085, -.012, .017)], [.014, .015, .015], m, 9), k.tube([(s * .022, -.040, .028), (s * .035, -.080, .020), (s * .040, -.108, .024)], [.018, .017, .019], m, 9)
                if k.n == 0:
                    k.tube([(s * .016, .115, .044), (s * .030, .160, .022), (s * .046, .200, .012)], [.011, .015, .006], m, 9, flat=.30, up=(0, 0, 1))
                else:
                    ball((s * .030, .112, .052), .014)
                ball((s * .014, .100, .071), .0032, (1, 1, 1), Mat("ceramic", "#141414", .1))
    elif k.n == 1:                                                                         # a dummy
        c = Mat("plastic", "#7fb8a8", .3, wear=0, dirt=.15)
        k.prism([(.026 * math.cos(a) * (1 - .18 * abs(math.sin(a)) ** 3), .018 * math.sin(a)) for a in np.linspace(0, TAU, 24, endpoint=False)], .010, .0145, c, .0008), k.lathe([(0, .0145), (.007, .0145), (.007, .020), (0, .021)], c, 12)
        with k.at(0, 0, .017, rx=80):
            k.tube([(.013 * math.cos(a), .013 * math.sin(a) + .008, 0) for a in np.linspace(0, TAU, 18, endpoint=False)], .0018, c.but(tint="#e8e4d8"), 5, closed=True)
        k.lathe([(.004, .010), (.005, .004), (.0075, .002), (.006, .0005), (0, 0)], Mat("rubber", "#d8b870", .3), 10)
    elif k.n in (2, 6):                                                                    # a small car
        c = Mat("paint", "#2a78b8" if k.n == 6 else "#c8322c", .25, .3, wear=.5, dirt=.2)
        L = [(-.036, .008), (-.037, .017), (-.026, .020), (-.015, .029), (.010, .029), (.022, .020), (.036, .017), (.037, .008)]
        with k.at(0, 0, 0, rz=k.u(0, 360)), k.at(rx=90):
            k.prism(L, -.0145, .0145, c, .0015)
            k.prism([(-.023, .0200), (-.014, .0275), (.009, .0275), (.019, .0200)], -.0150, .0150, Mat("ceramic", "#1c2226", .08), 0)
            for x in (-.022, .023):
                for s in (-1, 1):
                    k.lathe([(0, s * .0155 + .002), (.0075, s * .0155 + .002), (.0075, s * .0155 - .002), (0, s * .0155 - .002)], Mat("rubber", "#1a1a1c", .6), 12, c=(x, .0075, 0))
    elif k.n == 3:                                                                         # bricks
        for i, c in enumerate(("#c8322c", "#e8b52a", "#2a78b8", "#4f9a48", "#e9e6de")):
            w = 2 if i % 2 else 4
            with k.at(*np.random.default_rng((k.seed, i)).normal(0, .06, 2), 0, rz=k.u(0, 360)):
                m = Mat("plastic", c, .25, wear=0, dirt=.1)
                k.box((0, 0, .0095), (.016 * w, .032, .019), m, .0008)
                for a in range(w):
                    for b in (0, 1):
                        k.lathe([(0, .0225), (.0048, .0225), (.0048, .019)], m, 9, c=((a - (w - 1) / 2) * .016, (b - .5) * .016, 0), detail=True)
    else:                                                                                  # a dinosaur of rubber
        m = Mat("rubber", "#5f8a4a", .5, wear=.1, dirt=.3)
        with k.at(rz=k.u(0, 360), s_=(1.15, 1.15, 1.15)):
            k.tube(spline([(0, -.095, .012), (0, -.06, .022), (0, -.02, .038), (0, .02, .044), (0, .045, .062), (0, .060, .080), (0, .078, .082)], 4), np.interp(np.linspace(0, 1, 25), [0, .25, .45, .6, .8, .92, 1], [.002, .009, .020, .019, .010, .011, .005]), m, 11, simplify=False)
            for x in (-1, 1):
                for y in (-.018, .022):
                    k.tube([(x * .012, y, .032), (x * .017, y, .014), (x * .017, y + .003, 0)], [.009, .0065, .0075], m, 7)
            for i in range(7):
                k.box((0, -.05 + .015 * i, .036 + .012 * math.sin(i / 6 * math.pi) + .010), (.002, .009, .012), m.but(tint="#c86a2c"), .0005, detail=True)


@drop("street_oddments", 8, {"sidewalk_shop": 2, "sidewalk_home": 2, "bus_stop": 1, "parking_lot": 1, "alley": 1}, budget=1800, coarse=170)
def street_oddments(k):
    """small lost things: keys, a hair tie, bottle caps, a playing card, coins, a lighter, earphones, rubber bands of the postman"""
    g = np.random.default_rng((k.seed, 2))
    st = Mat("steel", "#b8babc", .3, wear=.3, dirt=.3)
    if k.n == 0:                                                                           # keys on a ring
        k.tube([(.013 * math.cos(a), .013 * math.sin(a), .003) for a in np.linspace(0, TAU, 20, endpoint=False)], .0011, st, 5, closed=True)
        for i, a in enumerate((-40, 5, 60)):
            with k.at(0, 0, .002 + .002 * i, rz=a), k.at(0, -.012, 0):
                k.prism([(-.011, 0), (.011, 0), (.012, -.016), (.004, -.022), (.004, -.050), (.001, -.053), (-.002, -.050), (-.0035, -.046), (-.002, -.042), (-.0040, -.037), (-.002, -.033), (-.004, -.022), (-.012, -.016)], 0, .002, st if i != 1 else Mat("steel", "#c0a05a", .3))
        k.box((.02, .025, .004), (.022, .040, .006), Mat("plastic", "#c8322c", .4), .002, rot=30)
    elif k.n == 1:                                                                         # caps of bottles
        for i in range(6):
            x, y, up = *g.normal(0, .08, 2), i % 3 == 0
            with k.at(x, y, .0065 if up else 0, rx=180 if up else 0):
                c = Mat("paint", ["#c8a43a", "#a8322c", "#26282b", "#2f6f4a"][i % 4], .35, .5, wear=.4)
                k.lathe([(.0155, 0), (.0135, .0045), (.0115, .0062), (0, .0064)], c, 21, least=8, sharp=30), k.lathe([(0, .0052), (.0110, .0050), (.0142, .0005)], st, 14, detail=True)
    elif k.n == 2:                                                                         # rubber bands
        for i in range(4):
            x, y, r, sd = *g.normal(0, .07, 2), g.uniform(.018, .030), g.uniform(0, 6)
            k.tube([(x + r * math.cos(a) * (1 + .3 * math.sin(2 * a + sd)), y + r * math.sin(a) * (1 + .25 * math.sin(3 * a + sd)), .002) for a in np.linspace(0, TAU, 22, endpoint=False)], .0013, Mat("rubber", "#b06a34" if i % 2 else "#5a7fa8", .7, wear=0, dirt=.3), 4, closed=True, flat=.6)
    elif k.n == 3:                                                                         # cards
        for i in range(4):
            x, y = g.normal(0, .10, 2)
            with k.at(x, y, .0006 + .0006 * i, rz=g.uniform(0, 360)):
                f = lambda u, v: ((u - .5) * .063, (v - .5) * .088, .001 + .010 * np.abs(2 * v - 1) ** 2 * (i % 2))  # noqa: E731
                k.grid(f, 2, 4, Mat("paper", "#eceae2" if i % 3 else "#a8322c", .4, wear=0, dirt=.25, cut=False), thick=.0004)
                if i % 3:
                    q = Mat("paint", "#b8281c" if i == 1 else "#1c1d20", .5, wear=.1, dirt=0)
                    for a, b in ((-.018, .028), (.018, -.028), (0, 0), (0, .02), (0, -.02)):
                        k.prism([(a - .005, b), (a, b - .007), (a + .005, b), (a, b + .007)], .0018, .0021 + .006 * (i % 2) * abs(b / .044) ** 2, q, 0, detail=True)
    elif k.n == 4:                                                                         # a lighter, coins
        with k.at(0, 0, .006, rz=k.u(0, 360)):
            k.box((0, 0, 0), (.024, .060, .011), Mat("plastic", "#d8523a", .25, wear=0, dirt=.1), .004), k.box((0, .036, 0), (.022, .013, .010), st, .002), k.lathe([(0, -.004), (.005, -.004), (.005, .004), (0, .004)], st, 10, c=(.004, .043, 0))
        for i in range(3):
            x, y, r = *g.normal(0, .07, 2), [.0095, .0121, .0105][i]
            k.lathe([(0, .0016), (r, .0016), (r, .0002)], Mat("steel", ["#9a5f3a", "#b0b2b4", "#a8aaac"][i], .35, wear=.4, dirt=.3), 16, c=(x, y, 0), least=7)
    elif k.n == 5:                                                                         # earphones with their cord
        w = Mat("plastic", "#e8e8e4", .3, wear=0, dirt=.2)
        P = [(0, 0, .002)]
        for i in range(9):
            P.append((P[-1][0] + g.normal(.012, .03), P[-1][1] + g.normal(.0, .035), .002))
        k.tube(spline(P, 5), .0010, w, 4)
        for q in (P[0], P[-1]):
            k.lathe([(0, 0), (.007, .001), (.008, .006), (.004, .012), (0, .013)], w, 10, c=(q[0], q[1], 0))
    elif k.n == 6:                                                                         # hair ties and a clip
        for i in range(2):
            x, y = g.normal(0, .05, 2)
            k.tube([(x + .020 * math.cos(a), y + .017 * math.sin(a), .003) for a in np.linspace(0, TAU, 20, endpoint=False)], .0030, Mat("fleece", ["#26282b", "#a83f5a"][i], .95, wear=0, dirt=.3, scale=.2), 6, closed=True)
        with k.at(.06, .02, 0, rz=30):
            for s in (-1, 1):
                k.grid(lambda u, v: ((u - .5) * .07, s * (.004 + .017 * np.sin(v * math.pi * .9)), .004 + .026 * v), 6, 5, Mat("plastic", "#8a5a34", .2, wear=0, dirt=.1, cut=False), thick=.002)
    else:                                                                                  # chewed gum in its wrapper, a tooth pick, pistachio shells
        for i in range(5):
            x, y = g.normal(0, .06, 2)
            k.grid(lambda u, v: (x + .009 * np.sin(v * math.pi) * np.cos(u * math.pi), y + .013 * np.cos(v * math.pi), .001 + .007 * np.sin(v * math.pi) * np.sin(u * math.pi)), 6, 5, Mat("wood", "#d8c49a", .7, wear=0, dirt=.2, cut=False), thick=.0009, sharp=70)
        crumple(k, (.03, .05, .009), .010, "#c9ccce"), k.lathe([(0, .006), (.007, .005), (.009, .002), (.008, 0)], Mat("rubber", "#d8b8b0", .7, wear=0, dirt=.3), 9, c=(-.05, .04, 0))


@drop("party_rubbish", 5, {"park": 1.5, "sidewalk_shop": .5, "stoop": 1, "alley": 1}, budget=2600, coarse=320)
def party_rubbish(k):
    """the morning after: red cups, a burst balloon, confetti, a paper plate"""
    g = np.random.default_rng((k.seed, 2))
    if k.n in (0, 3):
        for i in range(3 + k.n // 3 * 2):
            lie, (x, y) = i != 1, g.normal(0, .14, 2)
            with k.at(x, y, .044 if lie else 0, rx=-86 if lie else 0, rz=g.uniform(0, 360)):
                k.lathe([(0, .002), (.029, 0), (.031, .003), (.045, .118), (.0475, .120), (.0445, .118), (.030, .006), (0, .005)], Mat("plastic", "#c8262a" if k.n == 0 else "#2a5a9a", .35, wear=.1, dirt=.2), 20, least=9)
    if k.n in (1, 3):
        m = 70 if k.lod else 260
        P = scatter(g, m, .45)
        rods(k, P, g.uniform(.006, .014, m), g.uniform(0, TAU, m), .005, np.array([lin(c) for c in ("#d8322c", "#e8b52a", "#2a8ac8", "#4fa84a", "#c86aa8", "#d8dce0")])[g.integers(0, 6, m)], mat=Mat("paper", "#ffffff", .4, wear=0, dirt=.05, cut=True))
    if k.n in (1, 4):
        for i, c in enumerate(("#c8326a", "#e8b52a")):
            x, y = (i - .5) * .22, .02
            k.grid(lambda u, v: (x + .035 * (.3 + v) * np.cos(u * 5) * (1 + .4 * np.sin(u * 13)), y + .040 * (.3 + v) * np.sin(u * 5), .002 + .010 * np.abs(np.sin(u * 7 + v * 4))), 14, 4, Mat("rubber", c, .3, wear=0, dirt=.1, cut=False), thick=.0009, sharp=50)
            k.tube(spline([(x, y, .003), (x + .06, y - .08, .002), (x - .02, y - .17, .002), (x + .07, y - .26, .002)], 5), .0009, Mat("canvas", "#e8e4d8", .9, wear=0), 4)
    if k.n in (2, 4):
        for i in range(2 if k.n == 2 else 1):
            with k.at(i * .12, i * .05, .002 + i * .012, rx=i * 6, rz=i * 50), k.warp(lump(.004, .1, i)):
                k.lathe([(0, .003), (.070, .003), (.083, .010), (.112, .017), (.113, .016), (.083, .008), (.070, .001), (0, .001)], Mat("paper", "#eeece4", .7, wear=0, dirt=.15), 32, least=12)
        k.decal("splat_1", (.01, .01, .0055), (0, 0, 1), w=.10, tint="#8a4a24", rough=.3, detail=True)
        beads(k, scatter(g, 12, .05), .005, ["#c98a3a", "#8a4a24"], squash=.6)
