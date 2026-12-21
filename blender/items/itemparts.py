"""Pieces that several recipes share: cartons, pots, plants, bottles, cans, books, wheels, screws. All take the Look `k` first."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, corners, fillet, lin, rrect, spline, vnoise, vnoise3

ORANGE, TERRA = "#dd3f10", "#9c6248"
CARD = "#a0805b #987651 #a98a64 #917049"


# ------------------------------------------------------------------ bends
def bulge(size, amount, seed=0, z0=0.0):
    """sides of a box pushed out in the middle and dented here and there; the box stands on z0 and is centred in x, y"""
    s = np.asarray(size, float)

    def fn(P):
        q = np.clip(np.column_stack([P[:, 0] / s[0] * 2, P[:, 1] / s[1] * 2, (P[:, 2] - z0) / s[2] * 2 - 1]), -1, 1)
        w = 1 - np.abs(q) ** 2.4
        n = vnoise(P, max(s) * .45, seed) * 2 - .75
        d = np.zeros_like(P)
        d[:, 0] = np.sign(q[:, 0]) * np.abs(q[:, 0]) ** 6 * w[:, 1] * w[:, 2] * n
        d[:, 1] = np.sign(q[:, 1]) * np.abs(q[:, 1]) ** 6 * w[:, 0] * w[:, 2] * n
        d[:, 2] = np.clip(q[:, 2], 0, 1) ** 6 * w[:, 0] * w[:, 1] * (n - .5)
        r = np.random.default_rng(seed)
        e = np.zeros_like(P)
        for c in range(8):  # knocked corners
            g = np.array([c & 1, c >> 1 & 1, c >> 2]) * 2 - 1
            k = np.exp(-(np.linalg.norm((q - g) * s / 2, axis=1) / (.09 * max(s))) ** 2) * r.uniform(0, 1) ** 2
            e -= k[:, None] * g * (1, 1, .8 if g[2] > 0 else 0)
        e += (vnoise3(P, max(s) * .3, seed + 3) * .35) * np.array([1, 1, .4]) * (np.sort(np.abs(q), 1)[:, 1:2] ** 8)
        return P + d * amount + e * amount * 1.1
    return fn


def lump(amount, size, seed=0):
    return lambda P: P + vnoise3(P, size, seed) * amount


def streaks(c, top, amount=.5, length=.7, width=.09, seed=0, soot="#2c2620"):
    """a tint for tall flat parts: rain has washed dark runs down from `top` (z in the part's own frame); needs a few cells across"""
    c, d = lin(c), lin(soot)

    def fn(V):
        t = V[:, 0] * 1.0 + V[:, 1] * 1.7
        q = np.column_stack([t, 0 * t, V[:, 2] * .06])
        n = vnoise(q, width, seed, 2)
        run = length * (.25 + 1.3 * vnoise(np.column_stack([t, 0 * t + 5, 0 * t]), width * 1.6, seed + 3, 1))
        f = amount * np.clip((n - .38) * 3.2, 0, 1) * np.clip(1 - (top - V[:, 2]) / run, 0, 1) ** .8
        f = np.clip(f + amount * .5 * np.exp(-(top - V[:, 2]) / .05), 0, .85)[:, None]
        m = vnoise(V, .3, seed + 9, 3)[:, None]
        return c * (.86 + .28 * m) * (1 - f) + d * f
    return fn


def bend(axis, about, radius):
    """roll the plane around a cylinder: axis = the direction that curls ('x' or 'y'), radius > 0 curls up"""
    i = "xy".index(axis)

    def fn(P):
        Q = P.copy()
        t = (P[:, i] - about) / radius
        r = radius - P[:, 2]
        Q[:, i], Q[:, 2] = about + r * np.sin(t), radius - r * np.cos(t)
        return Q
    return fn


# ------------------------------------------------------------------ cardboard
def panel(k, w, h, m, t=.004, curl=.0, **kw):
    """a sheet of corrugated board standing on the x axis (z up), its foot at the origin; curl bends it back"""
    n = (6, 1, 4) if max(w, h) > .25 else (3, 1, 2)
    sd = int(k.r.integers(9999))

    def fn(P):
        P = P.copy()
        P[:, 1] += curl * (P[:, 2] / h) ** 2 + (vnoise(P, w * .5, sd) - .5) * t * 2.0 * np.clip(P[:, 2] / h * 3, 0, 1)
        return P
    with k.warp(fn):
        k.box((0, 0, h / 2), (w, t, h), m, .0008, n, inset=0, grain=2, **kw)


def carton(k, w, d, h, m, flaps="closed", soft=.008, tape="tape_clear", gap=.003, word=None):
    """a moving or shipping box on the ground, centred; flaps 'closed' or 'open'. The long side w faces the front.
    word = a label written on the inside of the front flap, which shows when the box is open"""
    t = .004
    sd = int(k.r.integers(9999))
    if flaps == "closed":
        with k.warp(bulge((w, d, h), soft, sd)):
            k.box((0, 0, h / 2), (w, d, h), m, .0025, (8, 6, 6), inset=.012, grain=2)
            for s in (-1, 1):
                with k.at(0, s * d / 2, h + .0005, rx=s * k.u(.5, 3.5), rz=k.u(-.3, .3)):
                    k.box((0, -s * (d / 4 - gap / 4), t / 2), (w - .003, d / 2 - gap / 2, t), m, .001, (5, 3, 1), inset=0, grain=1)
            if tape:
                tp = Mat(label=tape, rough=.32, dirt=.35, wear=.2, var=.06)
                y = k.u(-.008, .008)
                over = k.u(.05, .1)
                x = np.linspace(-w / 2 + .004, w / 2 - .004, 11)
                P = [(-w / 2, y, h - over), (-w / 2, y, h - over / 2), (-w / 2, y, h)] + [(a, y + k.u(-.0008, .0008), h + t) for a in x] + [(w / 2, y, h), (w / 2, y, h - over / 2), (w / 2, y, h - over * k.u(.8, 1.2))]
                N = [(-1, 0, 0), (-1, 0, 0), (-.8, 0, .6)] + [(0, 0, 1)] * len(x) + [(.8, 0, .6), (1, 0, 0), (1, 0, 0)]
                k.tape(P, N, .05, tp, uv01=True)
    else:
        with k.warp(bulge((w, d, h), soft, sd)):
            for s in (-1, 1):
                with k.at(0, s * (d / 2 - t / 2)):
                    k.box((0, 0, h / 2), (w, t, h), m, .001, (6, 1, 4), inset=0, grain=2)
                with k.at(s * (w / 2 - t / 2)):
                    k.box((0, 0, h / 2), (t, d - 2 * t, h), m, .001, (1, 5, 4), inset=0, grain=2)
            k.box((0, 0, t / 2 + .001), (w - 2 * t, d - 2 * t, t), m, 0)
        for i, (a, l, s) in enumerate(((0, w, d), (180, w, d), (90, d, w), (270, d, w))):
            with k.at(rz=a):
                with k.at(0, -s / 2 + t / 2, h, rx=k.u(118, 140) if word and i == 0 else k.u(95, 160), ry=k.u(-2, 2)):
                    f = min(d, w) / 2 * (1 if i < 2 else .98)
                    panel(k, l - .006, f, m, t, k.u(-.03, .02))
                    if word and i == 0:
                        k.decal(word, (0, t / 2, f * .5), (0, 1, 0), (0, 0, -1), w=min(l * .8, f * 2.2), rot=k.u(-4, 4))


# ------------------------------------------------------------------ pots and plants
def clay(c, h, seed):
    """a tint for terracotta pots: salts that have come through the wall, green near the ground, a paler rim"""
    c = lin(c)

    def fn(V):
        z = V[:, 2] / h
        n, l = vnoise(V, .07, seed, 3), vnoise(V * [1, 1, .6] + 3, .045, seed + 5, 3)
        salt = (np.clip(l * 3 - 1.45, 0, 1) * (.25 + .5 * np.exp(-((z - .35) / .28) ** 2)))[:, None]
        alga = (np.clip(n * 2.4 - 1.0, 0, 1) * np.clip(.5 - z, 0, .5) * 1.1)[:, None]
        a = c * (.78 + .42 * n)[:, None]
        a = a * (1 - salt) + lin("#cfc3b0") * salt
        return a * (1 - alga) + lin("#59603c") * alga
    return fn


def pot(k, r, h, style="terracotta", tint=None, saucer=False, fill=.88):
    """-> height and radius of the soil"""
    aged = None
    if style == "terracotta":
        m = Mat("terracotta", tint or k.pick([TERRA, "#8f553c", "#a56d4c"]), .92, wear=.3, dirt=.6, var=.1, dust=.1)
        aged = clay(m.tint, h, k.seed % 991)
        rb, rim, th = r * .66, h * .2, max(.006, r * .06)
        p = fillet([(0, 0), (rb, 0), (r * .9, h - rim), (r, h - rim), (r * 1.03, h), (r * 1.03 - th * 1.5, h), (r * .92 - th, h * .55), (0, h * .55)], [0, .004, .002, .004, .005, .004, .01, 0])
    elif style == "glazed":
        m = Mat("ceramic", tint or k.pick("#2c4a63 #e6e1d6 #5d6f52 #1f2224 #b0673f"), .16, wear=.15, dirt=.3, var=.05, dust=.1)
        p = fillet([(0, .004), (r * .7, .004), (r * .72, 0), (r * .8, 0), (r * 1.02, h * .45), (r * .93, h * .9), (r, h), (r * .93, h), (r * .86, h * .88), (r * .9, h * .5), (0, h * .5)], [0, .002, .003, .01, h * .2, h * .08, .006, .004, .02, .02, 0], 4)
    elif style == "cylinder":
        m = Mat("ceramic", tint or k.pick("#e9e6df #33363a #c9b79c #8a9a8c"), .4, wear=.2, dirt=.35, var=.04)
        p = fillet([(0, 0), (r * .92, 0), (r, h), (r - .009, h), (r * .92 - .009, h * .5), (0, h * .5)], [0, .008, .003, .003, .01, 0], 3)
    elif style == "plastic":  # nursery pot
        m = Mat("plastic_grain", tint or k.pick("#232426 #2b2c2e #7a3b22"), .5, wear=.3, dirt=.6)
        p = fillet([(0, .004), (r * .72, .004), (r * .74, 0), (r * .8, 0), (r * .95, h * .9), (r * 1.02, h * .905), (r * 1.03, h), (r * 1.01, h), (r * .97, h * .92), (r * .9, h * .5), (0, h * .5)], .002)
    else:  # square concrete planter
        m = Mat("concrete", tint or "#a39d93", .92, wear=.5, dirt=.7, var=.08)
        i = r * .86
        k.prism([(-r, -r), (r, -r), (r, r), (-r, r)], 0, h, m, .008, holes=[[(-i, -i), (i, -i), (i, i), (-i, i)]])
        s = Mat("soil", "#4a3626", dirt=0)
        zz, rr = h * fill, i + .004
        sd = int(k.r.integers(999))
        k.grid(lambda u, v: (rr * (2 * u - 1), rr * (2 * v - 1), zz + (vnoise(np.column_stack([u, v, 0 * u]), .2, sd) - .5) * .03), 8, 8, s.but(cut=False), solid=True)
        return zz, rr
    k.lathe(p, m, 30, least=12, tint=aged)
    if saucer:
        q = r * .95
        k.lathe(fillet([(0, .0), (q * .9, 0), (q * 1.12, .026), (q * 1.12 - .007, .026), (q * .88, .006), (0, .006)], .003), m, 28, c=(k.u(-.01, .01), k.u(-.01, .01), -.004), least=12)
    zs = h * fill
    rs = np.interp(zs, [a[1] for a in p[len(p) // 2:]][::-1], [a[0] for a in p[len(p) // 2:]][::-1]) + .004
    soil(k, zs, rs)
    return zs, rs


def soil(k, z, r):
    sd = int(k.r.integers(999))
    s = Mat("soil", k.pick("#4a3626 #3b2c20 #5a4634"), dirt=0, cut=False)
    k.grid(lambda u, v: (r * v * np.cos(u * TAU), r * v * np.sin(u * TAU), z + (vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u]), .3, sd) - .5) * r * .22 * (1.1 - v)), 14, 4, s, solid=True, closed_u=True)


def blade(k, base, az, lean, length, width, m, twist=0.0, droop=0.3, fold=.25, nv=7, shape=(.55, .3), nu=2, tint=None, us=None):
    """a long leaf: base point, azimuth (deg), lean from vertical (deg), droop = how far it bends over"""
    a = math.radians(az)
    out = np.array([math.cos(a), math.sin(a), 0])
    side = np.array([-math.sin(a), math.cos(a), 0])
    s = np.linspace(0, 1, 25)
    th = np.radians(lean) + droop * s ** 1.6 * 1.6
    dl = length / 24
    X = np.concatenate([[0], np.cumsum(np.sin((th[1:] + th[:-1]) / 2) * dl)])
    Z = np.concatenate([[0], np.cumsum(np.cos((th[1:] + th[:-1]) / 2) * dl)])
    foot, belly = shape

    def fn(u, v):
        u = u if us is None else us(u)
        w = width * np.where(v < belly, foot + (1 - foot) * np.sin(v / belly * math.pi / 2), np.clip(1 - ((v - belly) / (1 - belly)) ** 2.4, 0, 1) ** .8)
        x, z, t = np.interp(v, s, X), np.interp(v, s, Z), np.interp(v, s, th)
        o = (u - .5) * w
        tw = np.radians(twist) * v
        nrm = np.stack([np.cos(t)[:, None] * out[None] - np.sin(t)[:, None] * np.array([0, 0, 1])], 0)[0]
        c = -np.abs(u - .5) * 2 * w * fold
        return np.asarray(base) + x[:, None] * out + z[:, None] * np.array([0, 0, 1]) + (o * np.cos(tw))[:, None] * side + (o * np.sin(tw) - c)[:, None] * nrm
    k.grid(fn, nu, nv, m, tint=tint)


def leaf(k, base, dirn, length, width, m, up=(0, 0, 1), curl=.3, nv=4, fold=.3, tint=None, heart=False):
    """a broad leaf from its stalk along dirn"""
    d = np.asarray(dirn, float) / np.linalg.norm(dirn)
    s = np.cross(d, up)
    s = s / max(np.linalg.norm(s), 1e-6)
    n = np.cross(s, d)

    def fn(u, v):
        w = width * (np.sin(np.clip(v, 0, 1) ** (.55 if heart else .8) * math.pi) ** .75 + .02)
        o = (u - .5) * w
        return np.asarray(base) + (v * length)[:, None] * d + o[:, None] * s + (np.abs(u - .5) * 2 * w * fold - curl * length * v ** 2)[:, None] * n
    k.grid(fn, 2, nv, m, tint=tint)


def stem_leaves(k, base, height, spread, m, stem, n=7, size=(.07, .035), heart=False, tints=None, r=.003, lean=None, curl=.3, frond=None):
    """a leaning stalk with leaves in a spiral -> its tip"""
    az = k.u(0, 360) if lean is None else lean
    tip = np.asarray(base) + np.array([math.cos(math.radians(az)) * spread, math.sin(math.radians(az)) * spread, height])
    mid = (np.asarray(base) + tip) / 2 + np.array([-math.cos(math.radians(az)), -math.sin(math.radians(az)), .3]) * spread * .3 + k.r.normal(0, spread * .08 + .002, 3)
    P = spline([base, mid, tip], 5)
    k.tube(P, np.linspace(r, r * .45, len(P)), stem, 5, detail=False)
    for i in range(n):
        t = (i + 1.0) / n * .8 + .2
        q = P[min(len(P) - 1, int(t * (len(P) - 1)))]
        a = math.radians(i * 137.5 + k.u(-20, 20) + az)
        rise = k.u(.1, .8) + .5 * t
        L = size[0] * k.u(.7, 1.15) * (1.1 - .45 * t)
        c = tints[int(k.r.integers(len(tints)))] if tints else None
        if frond is not None:  # printed leaves on short stalks
            e = np.array([math.cos(a), math.sin(a), 0])
            o = q + e * L * .45 + [0, 0, L * .3]
            k.tube([q, o], .0012, stem, 3, caps=False, detail=True)
            card(k, f"frond_{frond}", o, e * -.55 * k.u(.4, 1.5) + [0, 0, 1], L * 1.25, up=e, cup=-curl, tint=np.clip(c, 0, 1) if c is not None else "#ffffff", stalk=True)
            continue
        leaf(k, q, (math.cos(a), math.sin(a), rise), L, L * size[1] / size[0], m, curl=curl * k.u(.5, 1.3), heart=heart, tint=c, nv=3)
    return tip


def card(k, label, p, n, w, up=(0, 0, 1), cup=.2, tint="#ffffff", stalk=False, n_=2, rough=.6):
    """a printed petal, flower or leaf on a small bowl-shaped sheet facing n; stalk = p is the bottom edge instead of the middle"""
    n = np.asarray(n, float) / np.linalg.norm(n)
    u_ = np.asarray(up, float) - n * (np.asarray(up, float) @ n)
    if np.linalg.norm(u_) < 1e-3:
        u_ = np.cross(n, (1, .3, 0))
    u_ /= np.linalg.norm(u_)
    s = np.cross(u_, n)
    o = np.asarray(p, float) + (u_ * w / 2 if stalk else 0)

    def fn(u, v):
        x, y = u * 2 - 1, v * 2 - 1
        return o + (s * x[:, None] + u_ * y[:, None]) * w / 2 + n * ((x ** 2 + (y ** 2 if not stalk else -.8 * (v ** 2) + .3)) * cup * w / 2)[:, None]
    k.grid(fn, n_, n_, Mat(label=label, rough=rough, wear=0, dirt=.05, var=.06, dust=0, cut=True), tint=tint)


def sprig(k, label, p, d, L, up=None, droop=.2, fold=.2, tint="#ffffff", nv=3, rough=.55, wide=1.0):
    """a scanned twig or leaf: from its stalk at p along d, L long, hanging a little; the face looks towards `up`"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.asarray((0, 0, 1) if up is None else up, float)
    s = np.cross(d, n)
    if np.linalg.norm(s) < .15:
        s = np.cross(d, (.6, .8, .1))
    s /= np.linalg.norm(s)
    n = np.cross(s, d)
    m = LABELS[label]["m"]
    w = L * m[0] / m[1] * wide
    p = np.asarray(p, float)

    def fn(u, v):
        return p + (v * L)[:, None] * d + ((u - .5) * w)[:, None] * s + (np.abs(u - .5) * w * fold)[:, None] * n - np.outer(droop * L * v ** 2, (0, 0, 1))
    k.grid(fn, 2, nv, Mat(label=label, rough=rough, wear=0, dirt=.05, var=.05, dust=0, cut=True), tint=lin(tint))


def bush(k, c, r, labels, n, L, shape=(1, 1, 1), tint="#ffffff", low=-.35, start=.55, droop=.2, lift=.35, core="#1b2412", spread=.35, shade=.5, rough=.55, wide=1.0, nv=3):
    """twigs that point outwards from the skin of an ellipsoid with half axes r * shape; low = where it ends below (-1 = a whole ball)"""
    c, sh, t0 = np.asarray(c, float), np.asarray(shape, float) * r, lin(tint)
    if core:
        sd = int(k.r.integers(9999))
        k.grid(lambda u, v: c + (np.column_stack([np.cos(u * TAU) * np.sin(v * math.pi), np.sin(u * TAU) * np.sin(v * math.pi), np.cos(v * math.pi)]) * np.array([1, 1, 1 if low < -.9 else .8]) * sh * start * (.86 if start > .7 else 1.0))
               * (.85 + .4 * vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), v * 3]), .4, sd))[:, None], 12, 7, Mat("soil", core, dirt=0, wear=0, cut=False), solid=True, closed_u=True)
    n, L = (n, L) if k.lod == 0 else (max(6, int(n * (.26 if nv > 1 else .11))), L * (1.55 if nv > 1 else 2.1))
    for i in range(n):
        z = 1 - (1 - low) * (i + .5) / n
        a = i * 2.39996 + k.u(-.4, .4)
        q = math.sqrt(max(0, 1 - z * z))
        d = np.array([math.cos(a) * q, math.sin(a) * q, z])
        e = d + [0, 0, lift] + k.r.normal(0, spread, 3)
        f = k.u(start, .95)
        lab = labels[int(k.r.integers(len(labels)))] if not isinstance(labels, str) else labels
        sprig(k, lab, c + d * sh * f - e / np.linalg.norm(e) * L * .25, e, L * k.u(.75, 1.15), d + [0, 0, .4] + k.r.normal(0, .4, 3), droop, .2,
              np.clip(t0 * k.u(.62, 1.2) * (shade + (1 - shade) * (.35 + .65 * f) * (.75 + .3 * z)), 0, 1.2), rough=rough, wide=wide, nv=nv)


def rosette(k, c, r, tint, n=18, w=.42, tip=None, flat=66, nv=3):
    m = Mat("blade", tint, .55, wear=.1, dirt=.1, var=.12, dust=.15)
    n, w, nv = (n, w, nv) if k.lod == 0 else (n // 2, w * 1.4, min(nv, 2))
    for j in range(n):
        q = (j + 1) / n
        t = None if tip is None else (lambda u, v, a=lin(tint), b=lin(tip): a * (1 - np.clip(v * 1.8 - .9, 0, 1))[:, None] + b * np.clip(v * 1.8 - .9, 0, 1)[:, None])
        blade(k, (c[0], c[1], c[2] + (1 - q) * r * .5), j * 137.5, 12 + flat * q, r * (.35 + .65 * q), r * w, m, 0, -.18, .1, nv, (.55, .62), tint=t)


def flower_ball(k, c, r, tint, n=18, kind=0):
    """a round head of many small flowers"""
    n = n if k.lod == 0 else max(4, n // 4)
    for i in range(n):
        z = 1 - 1.55 * (i + .5) / n
        a = i * 2.39996 + k.u(-.3, .3)
        q = math.sqrt(max(0, 1 - z * z))
        d = np.array([math.cos(a) * q, math.sin(a) * q, z])
        card(k, f"floret_{kind}", np.asarray(c) + d * r * k.u(.62, 1), d + k.r.normal(0, .22, 3), r * k.u(.85, 1.15) * (1 if k.lod == 0 else 1.8), up=k.r.normal(0, 1, 3), cup=.35,
             tint=np.clip(lin(tint) * k.u(.8, 1.25) * (.8 + .3 * z), 0, 1))


# ------------------------------------------------------------------ bottles, cans, cups
def bottle(k, kind="wine", tint="#22301c", label=None, cap=None, x=0, y=0, lie=None, rz=0):
    h, r, p = {"wine": (.30, .037, [(0, .012), (.026, 0), (.037, 0), (.037, .185), (.0145, .232), (.0135, .286), (.0155, .287), (.0155, .30), (.0105, .30), (.0105, .29), (0, .285)]),
               "beer": (.23, .0305, [(0, .008), (.02, 0), (.0305, 0), (.0305, .125), (.0135, .185), (.0125, .222), (.0145, .223), (.0145, .23), (.0095, .23), (.0095, .22), (0, .215)]),
               "spirit": (.27, .045, [(0, .01), (.03, 0), (.045, 0), (.045, .17), (.018, .198), (.0155, .25), (.018, .251), (.018, .27), (.012, .27), (.012, .26), (0, .25)])}[kind]
    p = fillet(p, [0, .006, .006, .022, .02, .001, .001, .002, .002, .002, 0], 3)
    m = Mat("ceramic", tint, .05, wear=0, dirt=.2, var=.03, dust=.1)
    with k.at(x, y, r if lie is not None else 0, rx=90 if lie is not None else 0, rz=rz if lie is None else lie):
        k.lathe(p, m, 20, least=8)
        if label:
            w, hh = LABELS[label]["m"]
            a = min(300, math.degrees(w * .95 / r))
            k.wrap(label, r, h * .16, h * .16 + min(hh, h * .4), 14, 270 - a / 2, 270 + a / 2)
        if cap:
            k.lathe(fillet([(.0162, h - .045 if kind == "wine" else h - .012), (.0165, h + .001), (0, h + .001)], .002), Mat("paint", cap, .35, .6), 14, detail=True)


def can(k, label, x=0, y=0, z=0, rx=0, ry=0, rz=0, crush=0.0):
    r, h = .033, .122
    sd = int(k.r.integers(9999))

    def fn(P):
        if not crush:
            return P
        t = np.clip(P[:, 2] / h, 0, 1)
        w = np.sin(t * math.pi) ** .7
        n = vnoise(P, .03, sd, 2)
        Q = P.copy()
        Q[:, :2] *= (1 - crush * w * (.35 + .9 * n))[:, None]
        Q[:, 2] *= 1 - crush * .45
        Q[:, 0] += crush * .02 * np.sin(t * math.pi * 1.6)
        return Q
    al = Mat("steel", "#c9cbcd", .28, 1.0, wear=.1, dirt=.3)
    with k.at(x, y, z, rx, ry, rz):
        with k.warp(fn):
            k.lathe(fillet([(0, .008), (.02, .008), (.0245, 0), (.0265, 0), (r, .012), (r, .104), (.0268, .118), (.0268, h), (.0252, h), (.0235, .115), (0, .115)], [0, .002, .001, .001, .005, .005, .001, .001, .001, .001, 0]), al, 20, least=8)
            n = 1 if not crush else 7
            m = Mat(label=label, rough=.3, metal=.35, wear=.2, dirt=.25)
            for i in range(n):  # rings, so that the print follows a crushed can
                z0, z1 = .0125 + .091 * i / n, .0125 + .091 * (i + 1) / n
                _ring(k, m, r + .0003, z0, z1, i / n, (i + 1) / n)
            k.lathe([(.006, .1155), (.0063, .1172), (0, .1172)], al, 8, c=(0, -.006, 0), detail=True)


def _ring(k, m, r, z0, z1, v0, v1, seg=20, r1=None, a0=0.0):
    seg = k.seg(seg, 6)
    t = np.linspace(0, TAU, seg + 1) + math.radians(a0)
    r1 = r if r1 is None else r1
    V = np.concatenate([np.column_stack([q * np.cos(t), q * np.sin(t), np.full(seg + 1, z)]) for q, z in ((r, z0), (r1, z1))])
    F = np.array([[i, i + 1, i + seg + 2, i + seg + 1] for i in range(seg)])
    C = np.concatenate([np.column_stack([np.linspace(0, 1, seg + 1), np.full(seg + 1, v)]) for v in (v0, v1)])
    k.add(V, F, m, C[F].reshape(-1, 2), solid=False, sharp=60)


def paper_cup(k, label, lid=True, sleeve=False, crush=0.0, r0=.029, r1=.0405, h=.112):
    sd = int(k.r.integers(9999))

    def fn(P):
        t = np.clip(P[:, 2] / h, 0, 1.1)
        n = vnoise(P, .04, sd, 2)
        Q = P.copy()
        Q[:, 1] *= 1 - crush * t * (.5 + .6 * n)
        Q[:, 0] *= 1 + crush * t * .22
        Q[:, 2] -= crush * t * .03 * n
        return Q
    with k.warp(fn if crush else (lambda P: P)):
        w = Mat("paper", "#efece6", .55, wear=0, dirt=.2, var=.02)
        k.lathe(fillet([(0, .006), (r0 - .002, .006), (r0 - .001, 0), (r0, 0), (r1, h - .002), (r1 + .0016, h - .001), (r1 + .0014, h + .0018), (r1 - .0006, h + .0012), (r1 - .001, h - .004), (r0 - .001, .008), (0, .008)],
                       [0, .001, .0005, .001, .0004, .001, .001, .001, .001, .002, 0]), w, 26, least=8)
        m, skin = Mat(label=label, rough=.5, wear=.1, dirt=.25), .0011 if crush else .0003      # a crushed one bends in facets: the print has to stay outside
        for i in range(4 if crush else 1):
            n = 4 if crush else 1
            _ring(k, m, *(lambda a, b: (r0 + (r1 - r0) * a + skin, a * (h - .004) + .001, b * (h - .004) + .001, a, b))(i / n, (i + 1) / n), seg=26, r1=r0 + (r1 - r0) * (i + 1) / n + skin)
        if sleeve:
            a, b = .28, .82
            _ring(k, Mat(label="sleeve", rough=.9, dirt=.2), r0 + (r1 - r0) * a + .0016, a * h, b * h, 0, 1, 26, r0 + (r1 - r0) * b + .0016, 90)
        if lid:
            p = Mat("plastic", k.pick("#f1efea #1d1d1e #e9e4d8"), .38, wear=.1, dirt=.2)
            q = r1
            k.lathe(fillet([(q + .0012, h - .0045), (q + .003, h - .004), (q + .003, h + .002), (q - .001, h + .003), (q - .0035, h + .0125), (q - .006, h + .0125), (q - .008, h + .007), (0, h + .0065)], [0, .001, .001, .001, .0012, .0012, .002, 0]), p, 28, least=8)
            k.box((0, -(q - .0125), h + .0072), (.011, .0035, .0012), Mat("plastic", "#1a1512", .8), .0004, detail=True)


# ------------------------------------------------------------------ books and papers
def book(k, i, w=.14, h=.21, t=.025, x=0, y=0, z=0, rz=0, hard=False, rx=0, ry=0):
    """lying flat, spine towards -x, cover up"""
    b = i % 12
    cover = Mat(label=f"book_{b}", rough=.35 if not hard else .6, wear=.5, dirt=.25)
    sp = Mat(label=f"spine_{b}", rough=.4, wear=.6, dirt=.25)
    pg = Mat("paper", k.pick("#e4dcc6 #d8cba8 #eee9dc"), .9, wear=0, dirt=.3, var=.05, scale=.4)
    o = .003 if hard else 0
    ct = .0022 if hard else .0006
    plain = Mat("paper", {0: "#23415a", 1: "#d9d2c0", 2: "#e2b13c", 3: "#a32b22", 4: "#4d6b52", 5: "#e9e4da", 6: "#7b3f5c", 7: "#16181c", 8: "#e58b6b", 9: "#2f7f6d", 10: "#5a4a3a", 11: "#d6bcd0"}[b], .5, wear=.4)
    with k.at(x, y, z, rx, ry, rz):
        k.box((0, 0, t / 2), (w - 2 * o - .001, h - 2 * o, t - 2 * ct), pg, .0008, inset=0, grain=1)
        for s in (0, 1):
            k.box((0, 0, ct / 2 if not s else t - ct / 2), (w, h, ct), plain, .0003, inset=0)
        k.box((-w / 2 + ct / 2, 0, t / 2), (ct * 1.4, h, t), plain, .0005, inset=0)
        V = [(-w / 2, -h / 2, t + .0003), (w / 2, -h / 2, t + .0003), (w / 2, h / 2, t + .0003), (-w / 2, h / 2, t + .0003)]
        k.add(V, [[0, 1, 2, 3]], cover, [(0, 0), (1, 0), (1, 1), (0, 1)], solid=False)
        q = -w / 2 - .0006
        k.add([(q, -h / 2, 0), (q, -h / 2, t), (q, h / 2, t), (q, h / 2, 0)], [[0, 1, 2, 3]], sp, [(0, 0), (1, 0), (1, 1), (0, 1)], solid=False)


def note(k, i, p, n, w=.15, rot=0.0, up=(0, 0, 1), taped=True):
    """a handwritten note on a surface, with a strip of tape across its top"""
    k.decal(f"note_{i}", p, n, up, w=w, rot=rot, off=.0008, rough=.85)
    if taped:
        a, m = math.radians(rot), np.cross(up, n)
        q = np.asarray(p, float) + (np.asarray(up) * math.cos(a) - m * math.sin(a)) * w * .33
        k.decal("tape_clear", q, n, up, w=w * .7, h=.024, rot=rot + k.u(-6, 6), off=.0015, rough=.3)


def bag(k, c, r, h, m, seed=0, folds=11, neck=.026, lean=(0, 0), n=(48, 26), full=1.0, tuft=.09, tie=None, thin=False):
    """a full rubbish bag, tied at the top: bulges of what is inside, creases that run together at the neck. thin: what lies against the film
    shows through"""
    rng = np.random.default_rng(seed)
    ph = np.sort(rng.uniform(0, 1, folds))
    V, R, Z = (np.array(a) for a in zip((0, 0, 0), (.1, .5, .0), (.2, .82, .012), (.28, .97, .09), (.42, 1.0, .3), (.58, .9, .55), (.72, .68, .75), (.84, .4, .89), (.93, .17, .97), (1, .0, 1.0)))

    def fn(u, v):
        a = u * TAU
        d = np.column_stack([np.cos(a), np.sin(a), v * 2.2])
        rr = np.interp(v, V, R) * r + neck * np.clip((v - .75) / .25, 0, 1)
        z = np.interp(v, V, Z) * h
        up = np.clip((v - .3) / .6, 0, 1)
        lumps = (vnoise(d, .9, seed, 2) - .5) * .5 * full + (np.abs(vnoise(d + 5, .42, seed + 1, 1) * 2 - 1) - .45) * .16
        g = np.min([np.abs((u - p + .5 + .03 * np.sin(v * 7 + i)) % 1 - .5) for i, p in enumerate(ph)], 0) * folds * 2  # distance to the next crease
        pleat = (np.clip(g, 0, 1) ** .6 - .6) * (.05 + .42 * up ** 1.5)
        cr = -.035 * (np.abs(vnoise(d * [1, 1, 1.6] + 9, .3, seed + 2, 1) * 2 - 1) < .14)
        k0 = np.clip(v / .16, 0, 1)
        q = rr * (1 + (lumps * np.clip(1.1 - up * .7, 0, 1) + pleat + cr) * k0)
        z = z + (vnoise(d + 2, .6, seed + 3, 2) - .5) * h * .22 * np.sin(np.clip(v, .16, 1) * math.pi) * k0
        z = np.where(v < .17, np.minimum(z, .004), np.maximum(z, .002))
        return np.asarray(c) + np.column_stack([q * np.cos(a) + lean[0] * v ** 2 * h, q * np.sin(a) + lean[1] * v ** 2 * h, z])
    def inside(u, v):
        a = u * TAU
        d = np.column_stack([np.cos(a), np.sin(a), v * 2.2])
        near = np.clip((vnoise(d + 21, .55, seed + 11, 2) - .47) * 5, 0, 1) * np.clip((.8 - v) / .3, 0, 1)
        hue = vnoise(d + 33, .75, seed + 12, 1)[:, None]
        what = np.where(hue > .62, [.50, .27, .13], np.where(hue < .36, [.23, .30, .22], [.42, .40, .38]))
        return m.tint * (1 - .52 * near[:, None] * (1 - what)) * (1 - .10 * np.clip(.35 - v, 0, 1) / .35)[:, None]
    k.grid(fn, *n, m, closed_u=True, solid=True, sharp=70, **(dict(tint=inside) if thin else {}))
    top = np.asarray(c) + [lean[0] * h, lean[1] * h, h]

    def ears(u, v):  # the ruffle above the knot
        a = u * TAU
        e = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        q = neck * .8 + tuft * v * (.2 + .75 * vnoise(e, .8, seed + 7, 2) * v) * (1 + .3 * np.sin(a * folds + 3 * v))
        return top + np.column_stack([q * np.cos(a), q * np.sin(a), -.012 + tuft * (1.15 * v - .75 * v ** 3 * vnoise(e + 3, .7, seed, 2) * 1.6)])
    k.grid(ears, 44, 5, m.but(cut=True), closed_u=True, detail=False)
    t = np.linspace(0, TAU, 12, endpoint=False)
    k.tube(top + np.column_stack([neck * 1.15 * np.cos(t), neck * 1.15 * np.sin(t), .004 * np.sin(2 * t) - .006]), .006, tie or m.but(), 6, closed=True, up=(0, 0, 1))


def shelf_book(k, i, w, h, t, x, z, front):
    """standing on a shelf, spine to the front (y = front); x = its middle"""
    with k.frame([[0, 0, 1, x - t / 2], [1, 0, 0, front + w / 2], [0, 1, 0, z + h / 2], [0, 0, 0, 1]]):
        book(k, i, w, h, t)


def crumple(k, c, r, tint="#cfc3ab", seed=None, squash=.8):
    """a ball of packing paper: flat facets between sharp creases"""
    sd = int(k.r.integers(9999)) if seed is None else seed

    def fn(u, v):
        t, p = u * TAU, v * math.pi
        d = np.column_stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)])
        n = np.abs(vnoise(d + 3, .8, sd, 1) * 2 - 1) * .55 + np.abs(vnoise(d + 7, .34, sd + 1, 1) * 2 - 1) * .4 + .16 * vnoise(d, .14, sd + 2, 1)
        return np.asarray(c) + d * (r * (.62 + .62 * n))[:, None] * np.array([1, 1, squash]) + vnoise3(d, .5, sd) * r * .12
    k.grid(fn, 24, 15, Mat("paper", tint, .9, wear=0, dirt=.35, var=.05, cut=False), closed_u=True, solid=True, sharp=50)


# ------------------------------------------------------------------ hardware
def screw(k, p, n=(0, 0, 1), r=.004, m=None):
    from itemkit import mat4  # noqa: F401  (kept local: only used here)
    m = m or Mat("steel", "#9a9a98", .4)
    a = np.asarray(n, float) / np.linalg.norm(n)
    rx = math.degrees(math.acos(np.clip(a[2], -1, 1)))
    rz = math.degrees(math.atan2(a[1], a[0])) + 90
    with k.at(*p, rx=rx, rz=rz):
        k.lathe([(r, 0), (r * .85, r * .45), (0, r * .55)], m, 8, detail=True)


def caster(k, x, y, z, r=.025, turn=0, m=None):
    """twin-wheel office caster under (x, y, z)"""
    m = m or Mat("plastic", "#1c1c1e", .45, wear=.6, dirt=.8)
    with k.at(x, y, z, rz=turn):
        for s in (-1, 1):
            with k.at(s * .014, .012, -r - .012, ry=90):
                k.lathe(fillet([(0, -.008), (r * .8, -.008), (r, -.004), (r, .004), (r * .8, .008), (0, .008)], .002), m, 16)
        k.lathe(fillet([(.012, -.03), (.021, -.018), (.018, -.004), (0, 0)], .004), m, 12, detail=True)
        k.tube([(0, 0, -.01), (0, 0, .03)], .005, Mat("steel", "#8d8f90"), 6, detail=True)


def wheel(k, c, r, tyre, rim, hub, spokes=16, axis="x", w=None, spoke_mat=None):
    """bicycle wheel: tyre, rim, crossed wire spokes"""
    w = w or r * .11
    with k.at(*c, ry=90 if axis == "x" else 0, rx=90 if axis == "y" else 0):
        t = np.linspace(0, TAU, 40 if k.lod == 0 else corners(r, k.lod), endpoint=False)
        k.tube(np.column_stack([(r - w) * np.cos(t), (r - w) * np.sin(t), 0 * t]), w, tyre, 8, closed=True, up=(0, 0, 1), simplify=False)
        q = r - 2 * w
        k.lathe(fillet([(q - .012, -w * .75), (q + .006, -w * .8), (q + .006, w * .8), (q - .012, w * .75), (q - .016, 0), (q - .012, -w * .75)], .002), rim, 40, least=14 if k.lod == 0 else corners(r, k.lod))
        k.lathe(fillet([(0, -.045), (.006, -.045), (.006, -.03), (.022, -.028), (.022, -.024), (.012, -.018), (.012, .018), (.022, .024), (.022, .028), (.006, .03), (.006, .045), (0, .045)], .001), hub, 12)
        sm = spoke_mat or Mat("steel", "#b9bbbd", .3, wear=.1, dirt=.3)
        for i in range(spokes):
            a = i / spokes * TAU
            s = 1 if i % 2 else -1
            b = a + (.45 if i % 4 < 2 else -.45)
            k.tube([(.021 * math.cos(b), .021 * math.sin(b), s * .026), ((q - .01) * math.cos(a), (q - .01) * math.sin(a), 0)], .0011, sm, 3, caps=False, detail=True)
