"""Leaf sheets for the trees: every leaf is modelled (outline, fold, curl, veins), put on a modelled twig and the twig is
rendered from the front with Cycles into one cell of an atlas: albedo (with a little contact shade between the leaves),
view-space normals, alpha.

A card lies in its own XY plane: the stem enters at (0, 0), the twig grows along +Y, +Z looks at the viewer. Metres.
sheet(name, spec) -> {"albedo": png, "normal": png, "cutoff": c, "cells": [{uv:(u0,v0,u1,v1), w, h, cx, y0}]}; cached.
"""
import hashlib
import json
import math

import bpy
import numpy as np

import kit

DIR = kit.WORK / "trees/tex"
DIR.mkdir(parents=True, exist_ok=True)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.clip(c, 0, None)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


# ------------------------------------------------------------------ leaf images (sRGB floats), front and back

def fbm(shape, rng, octaves=4, base=4):
    from scipy.ndimage import zoom
    out = np.zeros(shape)
    a = 1.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.normal(size=(n + 3, n + 3))
        z = zoom(g, (shape[0] / n + .01, shape[1] / n + .01), order=3)[:shape[0], :shape[1]]
        out += z * a
        a *= .5
    return out / out.std()


def paint_strip(sp, rng, h=512, w=192):
    """leaf-space image: x = -1..1 across (fraction of the half width), y = 0 base .. 1 tip"""
    y, x = np.mgrid[0:h, 0:w]
    v = 1 - (y + .5) / h
    u = (x + .5) / w * 2 - 1
    au = np.abs(u)
    n = fbm((h, w), rng)
    n2 = fbm((h, w), rng, 5, 16)
    front, back, vein = hexc(sp["front"]), hexc(sp["back"]), hexc(sp.get("vein", sp["front"]))
    nv = sp.get("nveins", 9)
    mid = np.exp(-(au / (sp.get("midw", .05) * (1.2 - .8 * v))) ** 2)
    s = (v * nv - au * sp.get("vslope", 1.1)) % 1.0
    sec = np.exp(-((np.minimum(s, 1 - s)) / .07) ** 2) * (1 - au) ** .5
    out = {}
    for side, c in (("front", front), ("back", back)):
        img = np.repeat(np.repeat(c[None, None], h, 0), w, 1)
        img = img * (1 + sp.get("mottle", .07) * n[..., None] + .03 * n2[..., None])
        img *= (1 - .10 * (au ** 3))[..., None]                      # edges a little darker
        k = np.clip(mid * sp.get("midk", .8) + sec * sp.get("seck", .22), 0, 1)[..., None]
        img = img * (1 - k) + (vein if side == "front" else vein * .5 + c * .6) * k
        if sp.get("tipbrown"):
            t = np.clip((v - .93) / .07, 0, 1)[..., None] * sp["tipbrown"]
            img = img * (1 - t) + hexc("#7a5a33") * t
        out[side] = np.clip(img, 0, 1)
    return out


def paint_polar(sp, rng, n=512):
    """leaf-plane image: x, y in -1.05..1.05 leaf units (petiole end at the origin, tip along +y)"""
    yy, xx = np.mgrid[0:n, 0:n]
    x = ((xx + .5) / n * 2 - 1) * 1.05
    y = (1 - (yy + .5) / n * 2) * 1.05
    r = np.hypot(x, y)
    ph = np.arctan2(x, y)
    n1, n2 = fbm((n, n), rng), fbm((n, n), rng, 5, 16)
    front, back, vein = hexc(sp["front"]), hexc(sp["back"]), hexc(sp.get("vein", sp["front"]))
    k = np.zeros((n, n))
    if sp["polar"] == "palmate":
        for a, _, _ in sp["lobes"]:
            d = np.abs(np.sin(ph - a)) * r
            on = np.cos(ph - a) > 0
            k = np.maximum(k, on * np.exp(-(d / (.018 * (1.25 - r))) ** 2) * .8)
            along = r * np.cos(ph - a)
            s = (along * 9 - d * 9 * 1.0) % 1
            k = np.maximum(k, on * np.exp(-(np.minimum(s, 1 - s) / .08) ** 2) * .22 * np.exp(-(d / .22) ** 2))
    else:  # fan: fine veins from the base
        k = .18 * (.5 + .5 * np.cos(ph * 90)) ** 3
    out = {}
    for side, c in (("front", front), ("back", back)):
        img = np.repeat(np.repeat(c[None, None], n, 0), n, 1) * (1 + .07 * n1[..., None] + .03 * n2[..., None])
        kk = k[..., None]
        img = img * (1 - kk) + (vein if side == "front" else vein * .5 + c * .6) * kk
        out[side] = np.clip(img, 0, 1)
    return out


# ------------------------------------------------------------------ leaf meshes: verts in leaf units (length 1 along +y, z = upper side)

def strip_leaf(sp, rng, nu=4, nv=9):
    a, b = sp.get("a", .6), sp.get("b", .8)
    t = np.linspace(0, 1, nv + 1)
    w = t ** a * (1 - t) ** b
    w = w / w.max() * sp["w"] / 2
    w[0] = max(w[0], .004)
    w[-1] = .002
    fold = math.radians(sp.get("fold", 20) * rng.uniform(.6, 1.4))
    curl = sp.get("curl", .25) * rng.uniform(.4, 1.6)          # tip drops by this much of the length
    side = sp.get("sickle", 0) * rng.choice([-1, 1]) * rng.uniform(.6, 1.3)
    wave, nw = sp.get("wave", 0.0), sp.get("nwave", 3)
    ph = rng.uniform(0, 6.28)
    V, U = [], []
    for j, tj in enumerate(t):
        for i in range(nu + 1):
            u = i / nu * 2 - 1
            x = u * w[j] * math.cos(fold)
            z = abs(u) * w[j] * math.sin(fold) - curl * tj ** 2 + wave * abs(u) * math.sin(tj * nw * 6.28 + ph + (u > 0) * 1.3) * w[j] * 2
            V.append((x + side * tj ** 2 * .5, tj * (1 - .3 * curl * tj), z))
            U.append((i / nu, tj))
    F = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
    return np.array(V), F, np.array(U)


def polar_leaf(sp, rng, nr=5):
    if sp["polar"] == "palmate":
        lim = sp.get("span", 2.62)
        ph = np.linspace(-lim, lim, 72)
        r = np.zeros_like(ph)
        for a, ln, wd in sp["lobes"]:
            d = np.abs(ph - a) / wd
            r = np.maximum(r, ln * np.clip(1 - d ** 1.15 * .62, 0, 1))
        r = np.maximum(r, sp.get("core", .42) * (1 - .35 * (np.abs(ph) / lim) ** 3))
        r *= 1 + .045 * np.sin(ph * 23 + 1) + .03 * np.sin(ph * 41)
    else:
        lim = sp.get("span", 1.05)
        ph = np.linspace(-lim, lim, 40)
        r = .92 + .05 * np.sin(ph * 17) + .02 * np.sin(ph * 41) - .32 * np.exp(-(ph / .06) ** 2)
        r *= np.clip((lim - np.abs(ph)) / .12, .35, 1) ** .35
    cup = sp.get("cup", .10) * rng.uniform(.3, 1.6)
    droop = sp.get("curl", .22) * rng.uniform(.3, 1.7)
    fold = math.radians(sp.get("fold", 12) * rng.uniform(.4, 1.5))
    tw = rng.uniform(-1, 1, 3) * .05
    V, U = [(0, 0, 0)], [(.5, .5)]
    m = len(ph)
    for k in range(1, nr + 1):
        s = k / nr
        for p, q in zip(ph, r):
            x, y = math.sin(p) * q * s, math.cos(p) * q * s
            z = -droop * (x * x + y * y) + abs(x) * math.sin(fold) + cup * s * math.cos(p * 5) * .5 + tw[0] * math.sin(p * 3 + 1) * s + tw[1] * x
            V.append((x, y, z))
            U.append((x / 2.1 + .5, y / 2.1 + .5))
    F = [(0, 1 + i + 1, 1 + i) for i in range(m - 1)]
    for k in range(nr - 1):
        for i in range(m - 1):
            a, b = 1 + k * m + i, 1 + k * m + i + 1
            F.append((a, b, b + m, a + m))
    return np.array(V), F, np.array(U)


class Twig:
    """collects leaves and stems of one card"""

    def __init__(self, sp, rng):
        self.sp, self.rng = sp, rng
        self.V, self.F, self.U, self.var, self.mat = [], [], [], [], []
        self.n = 0
        self.variants = [None] * 5

    def add(self, V, F, U, var, mat):
        self.V.append(V)
        self.F += [tuple(i + self.n for i in f) for f in F]
        self.U.append(U)
        self.var.append(np.repeat(np.asarray(var, float)[None], len(V), 0))
        self.mat += [mat] * len(F)
        self.n += len(V)

    def leaf(self, p, d, nrm, size, var=None, kind=None, mat=1):
        """base p, direction d, upper-side normal nrm, length"""
        sp = kind or self.sp["leaf"]
        rng = self.rng
        V, F, U = (polar_leaf if "polar" in sp else strip_leaf)(sp, rng)
        d = unit(d)
        n = np.asarray(nrm, float)
        n = unit(n - d * n.dot(d))
        x = np.cross(d, n)
        pet = sp.get("petiole", .06)
        p = np.asarray(p, float)
        if pet > 0:
            q = p + d * size * pet
            pr = sp.get("petr", .0022)
            self.stem([p, (p + q) / 2 - n * .003, q], [pr, pr * .85, pr * .7], sp.get("petcol", .5))
            p = q
        W = p + (V[:, :1] * x + V[:, 1:2] * d + V[:, 2:3] * n) * size
        v = var if var is not None else (rng.normal(), rng.uniform(), 0)
        self.add(W, F, U, v, mat)

    def stem(self, P, R, col=0.0, seg=6):
        P = np.array(P, float)
        n = len(P)
        T = unit(np.gradient(P, axis=0))
        ref = np.array([0, 0, 1.0])
        N = unit(ref - T * (T @ ref)[:, None] + 1e-6)
        B = np.cross(T, N)
        a = np.arange(seg) / seg * 2 * np.pi
        V = (P[:, None] + (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]) * np.asarray(R)[:, None, None]).reshape(-1, 3)
        F = [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for i in range(n - 1) for k in range(seg)]
        self.add(V, F, np.zeros((len(V), 2)), (self.rng.normal() * .5, col, 1), 0)

    def shoot(self, p, d, ln, bend=.15, seg=8, r0=.004, r1=.0015, grav=0.0, col=0.0, wig=.05):
        """a curved stem; returns points and tangents"""
        rng = self.rng
        P = [np.asarray(p, float)]
        d = unit(d)
        b = rng.normal(size=3) * bend / seg
        b[2] *= .6
        for i in range(seg):
            d = unit(d + b + rng.normal(size=3) * wig / math.sqrt(seg) * np.array([1, 1, .5]) + np.array([0, grav / seg, 0]))
            P.append(P[-1] + d * ln / seg)
        P = np.array(P)
        self.stem(P, np.linspace(r0, r1, seg + 1), col)
        return P, unit(np.gradient(P, axis=0))


def at(P, T, t):
    f = t * (len(P) - 1)
    i = min(int(f), len(P) - 2)
    f -= i
    return P[i] * (1 - f) + P[i + 1] * f, unit(T[i] * (1 - f) + T[i + 1] * f)


def side_of(d, s):
    """in-plane perpendicular of d, to the right for s=1"""
    return unit(np.array([d[1], -d[0], 0.0])) * s


# ------------------------------------------------------------------ twig layouts

def alternate(tw, w, h, sp, rng, kind):
    """a leader with side shoots; leaves alternate left and right, most of them turned to the light (+Z)"""
    ns = sp.get("shoots", 6)
    ll = sp["len"]
    P, T = tw.shoot((0, 0, 0), (rng.uniform(-.08, .08), 1, 0), h - ll * .75, .25, 12, sp.get("r", .005), .0015, wig=.12)
    shoots = [(P, T, .12)]
    s = rng.choice([-1, 1])
    for i in range(ns):
        t = .10 + .72 * (i + rng.uniform(-.2, .2)) / max(ns - 1, 1)
        t = min(max(t, .04), .9)
        p, d = at(P, T, t)
        s = -s
        a = math.radians(rng.uniform(*sp.get("sang", (35, 60))))
        dd = d * math.cos(a) + side_of(d, s) * math.sin(a) + np.array([0, 0, rng.uniform(-.25, .25)])
        reach = (w / 2 - ll * .55) / max(math.sin(a), .5)
        ln = max(.25 * reach, reach * rng.uniform(.65, 1.05) * (1.0 - .55 * max(0, t - .45)))
        Q, S = tw.shoot(p, dd, ln, .3, 8, .003, .0012, grav=sp.get("grav", .25))
        shoots.append((Q, S, .12))
    gap = sp["gap"]
    for Q, S, t0 in shoots:
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = max(2, int(L * (1 - t0) / gap))
        s = rng.choice([-1, 1])
        for i in range(n + 1):
            t = min(1, t0 + (1 - t0) * (i + rng.uniform(-.2, .2)) / n)
            if t < 0:
                continue
            p, d = at(Q, S, t)
            pair = (-1, 1) if sp.get("opposite") else (s,)
            s = -s
            for sd in pair:
                a = math.radians(rng.uniform(*sp.get("lang", (40, 70)))) * (0.25 if i == n else 1)
                dd = d * math.cos(a) + side_of(d, sd) * math.sin(a)
                dd = dd + np.array([0, 0, rng.normal(0, sp.get("zjit", .35))]) + np.array([0, sp.get("droop", 0), 0])
                nn = np.array([rng.normal(0, .35), rng.normal(0, .35), 1.0])
                if rng.random() < sp.get("backs", .08):
                    nn[2] = -1
                size = ll * rng.uniform(.62, 1.12) * (1 - .35 * max(0, t - .7) / .3)
                tw.leaf(p + np.array([0, 0, rng.uniform(-.004, .02)]), dd, nn, size)


def rosettes(tw, w, h, sp, rng, kind):
    """shoots that carry whorls of leaves at the tip (and a few below)"""
    ll = sp["len"]
    ns = sp.get("shoots", 5)
    P, T = tw.shoot((0, 0, 0), (rng.uniform(-.1, .1), 1, 0), h - ll * .8, .3, 10, sp.get("r", .006), .003, wig=.1)
    tips = [(P, T, 1.0)]
    s = rng.choice([-1, 1])
    for i in range(ns):
        t = .08 + .7 * (i + rng.uniform(-.25, .25)) / max(ns - 1, 1)
        p, d = at(P, T, max(.03, min(t, .92)))
        s = -s
        a = math.radians(rng.uniform(*sp.get("sang", (35, 60))))
        dd = d * math.cos(a) + side_of(d, s) * math.sin(a) + np.array([0, 0, rng.uniform(-.1, .45)])
        reach = (w / 2 - ll * .7) / max(math.sin(a), .5)
        ln = max(.03, reach * rng.uniform(.55, 1.0))
        Q, S = tw.shoot(p, dd, ln, .35, 6, .004, .0022, grav=.5)
        tips.append((Q, S, rng.uniform(.8, 1.0)))
    for Q, S, k in tips:
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = int(rng.integers(*sp.get("nleaf", (8, 13))) * k)
        az = rng.uniform(0, 6.28)
        zone = min(1.0, sp.get("zone", .12) / max(L, .01))
        for i in range(n):
            f = i / max(n - 1, 1)            # 0 = the lowest leaf, 1 = the tip
            p, d = at(Q, S, 1 - zone * (1 - f) ** 1.2)
            az += 2.39996 + rng.normal(0, .15)
            x = unit(np.cross(d, np.array([.03, .02, 1.0])))
            y = np.cross(x, d)
            rad = x * math.cos(az) + y * math.sin(az)
            a = math.radians(sp.get("open0", 95) * (1 - f) + sp.get("open1", 30) * f + rng.normal(0, 7))
            dd = d * math.cos(a) + rad * math.sin(a) + np.array([0, sp.get("droop", 0), 0])
            nn = d * math.sin(a) - rad * math.cos(a) + rng.normal(0, .2, 3) + np.array([0, 0, .25])
            tw.leaf(p + rad * .004, dd, nn, ll * rng.uniform(.75, 1.1) * (1 - .3 * f ** 3), (rng.normal(), rng.uniform(), 0))
        if kind and sp.get("flower") and rng.random() < kind:
            sp["flower"](tw, Q[-1], S[-1], rng)


def needles(tw, w, h, sp, rng, kind):
    """pine: tufts of long needles along and round the shoots"""
    ll = sp["len"]
    ns = sp.get("shoots", 4)
    P, T = tw.shoot((0, 0, 0), (rng.uniform(-.1, .1), 1, 0), h - ll * .8, .3, 10, .008, .005, wig=.08)
    sh = [(P, T, .15)]
    s = rng.choice([-1, 1])
    for i in range(ns):
        t = .12 + .7 * (i + rng.uniform(-.2, .2)) / max(ns - 1, 1)
        p, d = at(P, T, t)
        s = -s
        a = math.radians(rng.uniform(35, 60))
        dd = d * math.cos(a) + side_of(d, s) * math.sin(a) + np.array([0, 0, rng.uniform(-.3, .3)])
        Q, S = tw.shoot(p, dd, max(.05, (w / 2 - ll * .7) / math.sin(a) * rng.uniform(.6, 1.0)), .3, 6, .006, .004, grav=.6)
        sh.append((Q, S, .1))
    V, F, U, vr = [], [], [], []
    for Q, S, t0 in sh:
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = int(L * (1 - t0) * sp["dens"]) + sp["dens"] // 12
        for i in range(n):
            t = 1 - (1 - t0) * rng.random() ** 1.3
            p, d = at(Q, S, t)
            az = rng.uniform(0, 6.28)
            x = unit(np.cross(d, np.array([.03, .02, 1.0])))
            y = np.cross(x, d)
            rad = x * math.cos(az) + y * math.sin(az)
            a = math.radians(rng.normal(sp.get("open", 48) * (1 - .45 * max(0, t - .8) / .2), 12))
            dd = unit(d * math.cos(a) + rad * math.sin(a))
            l = ll * rng.uniform(.7, 1.1)
            q = p + dd * l + np.array([0, sp.get("droop", -.02) * l, 0]) * 2
            m = p + dd * l * .5 + np.array([0, 0, .0])
            sd = unit(np.cross(dd, np.array([0, 0, 1.0]) + rng.normal(0, .3, 3))) * sp.get("nw", .0014)
            k = len(V) * 5
            V.append([p - sd, p + sd, m + sd, m - sd, q])
            F += [(k, k + 1, k + 2, k + 3), (k + 3, k + 2, k + 4)]
            c = (.35 + .3 * rng.random(), 0)
            U += [(.4, .1), (.6, .1), (.6, .5), (.4, .5), (.5, .95)]
            vr.append((rng.normal(), rng.uniform(), 0))
    V = np.array(V).reshape(-1, 3)
    tw.V.append(V)
    tw.F += [tuple(i + tw.n for i in f) for f in F]
    tw.U.append(np.array(U))
    tw.var.append(np.repeat(np.array(vr), 5, 0))
    tw.mat += [1] * len(F)
    tw.n += len(V)


def scales(tw, w, h, sp, rng, kind):
    """cypress: rope-like green branchlets that fork again and again"""
    def rec(p, d, ln, r, lvl):
        Q, S = tw.shoot(p, d, ln, .35, 5, r, r * .55, grav=.25, col=0 if lvl == 0 else 2.0, wig=.12)
        if lvl >= sp.get("levels", 3):
            return
        n = max(2, int(ln / sp["gap"][lvl]))
        s = rng.choice([-1, 1])
        for i in range(n):
            t = .06 + .9 * (i + rng.uniform(0, .7)) / n
            q, e = at(Q, S, min(t, 1))
            s = -s
            a = math.radians(rng.uniform(28, 55))
            z = rng.normal(0, .45)
            dd = e * math.cos(a) + side_of(e, s) * math.sin(a) + np.array([0, 0, z])
            l = ln * sp["ratio"][lvl] * rng.uniform(.6, 1.1) * (1 - .55 * t)
            if l > .012:
                rec(q, dd, l, sp["rr"][lvl], lvl + 1)
    rec(np.zeros(3), np.array([rng.uniform(-.1, .1), 1, 0]), h * .93, .005, 0)


def flat_needles(tw, w, h, sp, rng, kind):
    """redwood: flat two-ranked sprays"""
    P, T = tw.shoot((0, 0, 0), (rng.uniform(-.08, .08), 1, 0), h * .95, .25, 12, .004, .0015, wig=.06)
    sh = [(P, T, .25)]
    s = 1
    ns = sp.get("shoots", 14)
    for i in range(ns):
        t = .06 + .86 * i / (ns - 1)
        p, d = at(P, T, t)
        s = -s
        a = math.radians(rng.uniform(42, 62))
        dd = d * math.cos(a) + side_of(d, s) * math.sin(a) + np.array([0, 0, rng.uniform(-.2, .2)])
        ln = (w / 2) / math.sin(a) * rng.uniform(.75, 1) * (1 - .75 * max(0, t - .35))
        Q, S = tw.shoot(p, dd, max(ln, .03), .25, 7, .0018, .001, grav=.1, col=2.0)
        sh.append((Q, S, .04))
        if ln > .16:
            for k in range(3):
                q, e = at(Q, S, .25 + .25 * k)
                b = math.radians(rng.uniform(40, 60))
                dd = e * math.cos(b) + side_of(e, rng.choice([-1, 1])) * math.sin(b) + np.array([0, 0, rng.uniform(-.2, .2)])
                sh.append((*tw.shoot(q, dd, ln * .4, .2, 5, .0014, .001, col=2.0), .04))
    for Q, S, t0 in sh:
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = int(L / sp["gap"])
        for i in range(n):
            t = t0 + (1 - t0) * i / max(n - 1, 1)
            p, d = at(Q, S, t)
            for sd in (-1, 1):
                a = math.radians(rng.normal(55, 6) * (1 - .4 * max(0, t - .85) / .15))
                dd = d * math.cos(a) + side_of(d, sd) * math.sin(a) + np.array([0, 0, rng.normal(0, .15)])
                l = sp["len"] * (.55 + .45 * math.sin(math.pi * min(1, .12 + .8 * t))) * rng.uniform(.85, 1.1)
                q = p + unit(dd) * l
                side = side_of(unit(dd), 1) * sp.get("nw", .0016)
                m = (p + q) / 2
                V = np.array([p, m - side, q, m + side])
                tw.add(V, [(0, 1, 2, 3)][:1], np.array([(.5, 0), (.35, .5), (.5, 1), (.65, .5)]), (rng.normal() * .6, rng.uniform(), 0), 1)


def feather(tw, w, h, sp, rng, kind):
    """a palm frond seen from above; kind 1 = the sheet's odds and ends (cut leaf bases, a fruit stalk)"""
    lf = sp["leaf"]
    if kind == 1:
        return palm_bits(tw, w, h, sp, rng)
    n = sp["pairs"]
    y = np.linspace(0, h * .985, 16)
    wob = np.cumsum(rng.normal(0, .004, 16))
    tw.stem(np.stack([wob, y, 0 * y], 1), np.interp(y / h, [0, .1, 1], [sp.get("rr", .03), sp.get("rr", .03) * .7, .004]), 3.0, 6)
    t0 = sp.get("bare", .1)
    for i in range(n):
        t = t0 + (1 - t0) * (i / (n - 1)) ** .95
        for sd in (-1, 1):
            tt = min(1, t + rng.uniform(-.3, .3) / n)
            ln = sp["len"] * np.interp((tt - t0) / (1 - t0), [0, .06, .2, .45, .75, .93, 1], sp.get("lprof", [.18, .45, .82, 1, .78, .50, .40])) * rng.uniform(.88, 1.08)
            a = math.radians(np.interp(tt, [0, .5, 1], sp.get("fan", (62, 46, 14))) + rng.normal(0, sp.get("ajit", 5)))
            p = np.array([np.interp(tt * h, y, wob), tt * h * .985, .01 + rng.uniform(-.01, .01)])
            d = np.array([sd * math.sin(a), math.cos(a), rng.normal(0, .12)])
            nn = np.array([rng.normal(0, .35) - sd * .25, 0, 1.0])
            tw.leaf(p, d, nn, ln, None)


def palm_bits(tw, w, h, sp, rng):
    # a pad of cut leaf bases: fibres and orange-brown wood (sampled by the stubs of the crown shaft)
    for i in range(150):
        x = rng.uniform(-.36, .36)
        y0 = rng.uniform(-.02, .75)
        tw.stem([(x, max(y0, 0), rng.uniform(-.02, .0)), (x + rng.normal(0, .01), min(y0 + .4, .95), rng.uniform(-.02, .02))], [.03, .026], 4.0 + rng.uniform(-.4, .9), 5)
    # fruit stalk: a flat orange stem that splits into many strings
    P, T = tw.shoot((0, 1.12, 0), (0, 1, 0), 1.0, .2, 8, .016, .008, col=5.0, wig=.03)
    for i in range(46):
        p, d = at(P, T, rng.uniform(.45, 1))
        a = rng.uniform(-.75, .75)
        dd = np.array([math.sin(a), math.cos(a), rng.uniform(-.3, .3)])
        Q, S = tw.shoot(p, dd, rng.uniform(.45, .95), .35, 7, .0045, .003, col=5.0, wig=.12, grav=.3)
        for k in range(16):
            q, e = at(Q, S, rng.uniform(.3, 1))
            o = rng.normal(0, .012, 3)
            tw.stem([q + o - e * .008, q + o, q + o + e * .008], [.004, .008, .003], 5.6, 5)


LAYOUT = {"feather": feather, "alternate": alternate, "rosettes": rosettes, "needles": needles, "scales": scales, "flat": flat_needles}


# ------------------------------------------------------------------ baking

def _img(name, a):
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = a[::-1]
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()
    return im


def leaf_mats(name, sp, rng, shade=.55, shade_dist=.10):
    """[stem, leaf] as emission materials with switchable output: colour or view-space normal"""
    lf = sp["leaf"]
    pics = (paint_polar if "polar" in lf else paint_strip)(lf, rng)
    out = []
    for k in range(2 + len(sp.get("extra", []))):
        pm = kit.PM(f"{name}_{k}")
        nt = pm.nt
        var = pm.node("ShaderNodeAttribute", attribute_name="var")
        sep = pm.node("ShaderNodeSeparateXYZ")
        pm.link(var.outputs["Vector"], sep.inputs[0])
        geo = pm.node("ShaderNodeNewGeometry")
        if k == 0:
            stem = kit.srgb(sp.get("stem", "#6a5a44"))
            green = kit.srgb(sp.get("green", "#5c7238"))
            tint = kit.srgb(sp.get("rope", lf.get("front", "#3a4a2a")))
            c = pm.mix(pm.ramp(sep.outputs[1], .0, .5), stem, green)
            c = pm.mix(pm.ramp(sep.outputs[1], 1.0, 1.9), c, tint)
            for k0, key, dflt in ((2.5, "rachis", "#8f9455"), (3.3, "boot", "#8a5f38"), (3.95, "boot2", "#a9794a"), (4.8, "fruit", "#c87a22"), (5.4, "date", "#b9651c")):
                c = pm.mix(pm.math("GREATER_THAN", sep.outputs[1], k0), c, kit.srgb(sp.get(key, dflt)))
        else:
            if k >= 2:
                e = sp["extra"][k - 2]
                pics = (paint_polar if "polar" in e else paint_strip)(e, rng)
            uv = pm.node("ShaderNodeUVMap", uv_map="UVMap")
            f = pm.node("ShaderNodeTexImage", image=_img(f"{name}_f{k}", srgb2lin(pics["front"])), extension="EXTEND")
            b = pm.node("ShaderNodeTexImage", image=_img(f"{name}_b{k}", srgb2lin(pics["back"])), extension="EXTEND")
            pm.link(uv.outputs[0], f.inputs[0])
            pm.link(uv.outputs[0], b.inputs[0])
            c = pm.mix(geo.outputs["Backfacing"], f.outputs[0], b.outputs[0])
        hs = pm.node("ShaderNodeHueSaturation")
        spread = sp.get("spread", (.012, .10, .16)) if k else (.0, .05, .15)
        pm.set(hs.inputs["Hue"], pm.math("MULTIPLY_ADD", sep.outputs[0], -spread[0], .5))
        pm.set(hs.inputs["Saturation"], pm.math("MULTIPLY_ADD", sep.outputs[1], -2 * spread[1] if k else 0.0, 1 + (spread[1] if k else 0)))
        pm.set(hs.inputs["Value"], pm.math("MULTIPLY_ADD", sep.outputs[0], spread[2], 1.0))
        pm.link(c, hs.inputs["Color"])
        ao = pm.ao(shade_dist, 16)
        col = pm.mix(1.0, hs.outputs[0], pm.ramp(ao, 0, 1, 1 - shade, 1.0, smooth=False), "MULTIPLY")
        em = pm.node("ShaderNodeEmission")
        pm.link(col, em.inputs[0])
        # normals towards the viewer, in the card's frame (camera looks down -Z with +Y up, so world == card)
        nv = pm.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        pm.link(geo.outputs["Normal"], nv.inputs[0])
        nv.inputs[1].default_value = (.5, .5, .5)
        nv.inputs[2].default_value = (.5, .5, .5)
        en = pm.node("ShaderNodeEmission")
        pm.link(nv.outputs[0], en.inputs[0])
        outn = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        pm.mat["em"], pm.mat["en"], pm.mat["out"] = em.name, en.name, outn.name
        out.append(pm.mat)
    return out


def set_pass(mats, which):
    for m in mats:
        nt = m.node_tree
        nt.links.new(nt.nodes[m[which]].outputs[0], nt.nodes[m["out"]].inputs["Surface"])


def render_float(path):
    """render the scene and return linear RGBA float, top row first, colour not premultiplied"""
    s = bpy.context.scene
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_mode = "RGBA"
    s.render.image_settings.color_depth = "32"
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(path), check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(h, w, 4)[::-1].copy()
    a[..., :3] /= np.maximum(a[..., 3:], 1e-4)
    return a


def raw_scene(res, spp=24):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.view_settings.view_transform = "Raw"
    s.render.film_transparent = True
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.cycles.samples = spp
    s.cycles.use_denoising = False
    s.cycles.filter_width = 1.0
    s.cycles.max_bounces = 2
    s.cycles.transparent_max_bounces = 64
    cam = bpy.data.objects.get("_raw")
    if not cam:
        cam = bpy.data.objects.new("_raw", bpy.data.cameras.new("_raw"))
        s.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.clip_end = 500
    s.camera = cam
    return s, cam


def down(a, k):
    """area average with alpha weights"""
    h, w = a.shape[0] // k, a.shape[1] // k
    x = a[:h * k, :w * k].reshape(h, k, w, k, 4).astype(np.float64)
    al = x[..., 3].mean((1, 3))
    rgb = (x[..., :3] * x[..., 3:]).mean((1, 3)) / np.maximum(al, 1e-6)[..., None]
    return np.dstack([rgb, al])


def dilate(rgb, alpha, thr=.35, far=48):
    """fill the colour of empty texels from the nearest leaf, fading to the mean colour"""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    ok = alpha > thr
    if not ok.any():
        return rgb
    d, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
    mean = rgb[ok].mean(0)
    k = np.clip(d / far, 0, 1)[..., None]
    out = rgb[iy, ix] * (1 - k) + mean * k
    # a light blur of the filled part, so that nearest-neighbour streaks do not survive
    bl = np.dstack([gaussian_filter(out[..., i], 2) for i in range(3)])
    m = np.clip(d / 3, 0, 1)[..., None]
    return out * (1 - m) + bl * m


def mips(a, n=6):
    out = [a]
    for _ in range(n):
        a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2]
        a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
        out.append(a)
    return out


def coverage(a, c, up=4):
    """share of the picture above the cutoff with bilinear filtering"""
    from scipy.ndimage import zoom
    return float((zoom(a, up, order=1) > c).mean())


def balance_alpha(alpha, cutoff=.42, levels=5, log=None):
    """The GPU makes the mips with a box filter; an alpha test on them then thins out crowns. A soft pedestal under the
    leaves (always below the cutoff, so invisible close up) lifts the average so that the coverage stays level."""
    from scipy.ndimage import gaussian_filter
    a0 = coverage(alpha, cutoff)
    soft = np.clip(gaussian_filter(alpha, 7) * 1.6, 0, 1)
    best = None
    for p in np.linspace(0, .95, 20):
        a = np.maximum(alpha, soft * p * cutoff)
        cv = [coverage(m, cutoff) for m in mips(a, levels)[1:]]
        e = sum((x / a0 - 1.0) ** 2 * w for x, w in zip(cv, (1, 1, 1.2, 1, .6)))
        if best is None or e < best[0]:
            best = (e, p, a, cv)
    if log:
        kit.log(f"{log}: coverage {a0:.2f}, pedestal {best[1]:.2f}, mips", " ".join(f"{c:.2f}" for c in best[3]))
    return best[2]


def save(name, rgb_lin, alpha, nrm=None):
    import PIL.Image as PI
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    PI.fromarray(to8(np.dstack([lin2srgb(rgb_lin), alpha])), "RGBA").save(DIR / f"{name}_albedo.png")
    if nrm is not None:
        PI.fromarray(to8(nrm)).save(DIR / f"{name}_normal.png")


def twig_object(tw, mats, name="twig"):
    V, U, var = np.concatenate(tw.V), np.concatenate(tw.U), np.concatenate(tw.var)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], tw.F)
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array(tw.mat, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(tw.F), bool))
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", U[li].astype(np.float32).ravel())
    at_ = me.attributes.new("var", "FLOAT_VECTOR", "POINT")
    at_.data.foreach_set("vector", var.astype(np.float32).ravel())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def sheet(name, sp, force=False):
    """sp: layout, leaf, w, h (card in metres), grid (cols, rows), size (px), seed ..."""
    key = hashlib.sha1((json.dumps(sp, sort_keys=True, default=lambda o: getattr(o, "__name__", str(o))) + open(__file__).read()).encode()).hexdigest()[:16]
    meta = DIR / f"{name}.json"
    if meta.exists() and not force:
        d = json.loads(meta.read_text())
        if d.get("key") == key or kit.flag("keep-leaves"):
            return d
    cols, rows = sp.get("grid", (3, 2))
    W, H = sp.get("size", (1024, 1024))
    cw, ch = W // cols, H // rows
    ss = 3
    rng = np.random.default_rng(sp.get("seed", 1))
    rgb = np.zeros((H, W, 3))
    al = np.zeros((H, W))
    nr = np.zeros((H, W, 3)) + .5
    nr[..., 2] = 1
    cells = []
    mats = leaf_mats(name, sp, rng, sp.get("shade", .55), sp.get("shade_dist", .10))
    others = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    for o in others:
        o.hide_render = True
    for i in range(cols * rows):
        k = sp.get("kinds", [0] * 99)[i]
        tw = Twig(sp, rng)
        LAYOUT[sp["layout"]](tw, sp["w"], sp["h"], sp, rng, k)
        ob = twig_object(tw, mats)
        s, cam = raw_scene((cw * ss, ch * ss), 20)
        V = np.concatenate(tw.V)                                   # frame the twig, whatever it grew to
        xm, xM, yM = V[:, 0].min(), V[:, 0].max(), V[:, 1].max()
        cx = (xm + xM) / 2
        ppm = min((cw - 8) / (xM - xm), (ch - 6) / (yM + .012 * sp["h"]))
        cam.location = (cx, ch / ppm / 2 - .012 * sp["h"], 5)
        cam.rotation_euler = (0, 0, 0)
        cam.data.ortho_scale = max(cw, ch) / ppm
        set_pass(mats, "em")
        a = down(render_float(DIR / f"_{name}_c.exr"), ss)
        set_pass(mats, "en")
        n = down(render_float(DIR / f"_{name}_n.exr"), ss)
        bpy.data.objects.remove(ob)
        x0, y0 = i % cols * cw, i // cols * ch
        a[:2, :, 3] = a[:, :2, 3] = a[:, -2:, 3] = 0
        rgb[y0:y0 + ch, x0:x0 + cw] = dilate(a[..., :3], a[..., 3])
        nn = n[..., :3] * 2 - 1
        nn[..., 2] = np.abs(nn[..., 2]) + .15                      # a leaf seen from behind still faces the viewer
        nn = unit(nn)
        nr[y0:y0 + ch, x0:x0 + cw] = dilate(nn * .5 + .5, a[..., 3])
        al[y0:y0 + ch, x0:x0 + cw] = a[..., 3]
        ys, xs = np.nonzero(a[..., 3] > .3)
        m = 3
        px0, px1, py0, py1 = max(xs.min() - m, 0), min(xs.max() + m, cw - 1), max(ys.min() - m, 0), ch
        cy = ch / 2
        cells.append({"uv": [(x0 + px0) / W, 1 - (y0 + py1) / H, (x0 + px1 + 1) / W, 1 - (y0 + py0) / H],
                      "x0": (px0 - cw / 2) / ppm + cx, "x1": (px1 + 1 - cw / 2) / ppm + cx,
                      "y0": -.012 * sp["h"], "y1": (ch - py0) / ppm - .012 * sp["h"], "cover": float((a[..., 3] > .4).mean() * cw * ch / max((px1 - px0) * (py1 - py0), 1)),
                      "area": float(a[..., 3].sum() / ppm ** 2)})
    for o in others:
        o.hide_render = False
    cut = sp.get("cutoff", .42)
    al = balance_alpha(al, cut, log=name)
    save(name, rgb, al, nr)
    d = {"key": key, "albedo": str(DIR / f"{name}_albedo.png"), "normal": str(DIR / f"{name}_normal.png"), "cutoff": cut, "cells": cells,
         "mean": [float(x) for x in lin2srgb(rgb[al > .5].mean(0))]}
    meta.write_text(json.dumps(d))
    kit.log(f"leaf sheet {name}: {sum(c['area'] for c in cells) / len(cells):.3f} m2 of leaf per card, mean colour", [round(x, 2) for x in d["mean"]])
    return d
