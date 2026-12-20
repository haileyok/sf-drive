"""Paint on walls: tags, throw-ups, pieces, stencils, painted-over patches and murals, drawn as flat areas of colour. All names are invented.

  venv/bin/python -I blender/items/paint.py [--sheet out.png [name ...]]     -> paint.npz in the staging folder, read by recipes_paint.py
Everything of one look lies in one plane: areas are laid over each other from back to front and what is covered is cut away, so nothing flickers and
nothing is drawn twice. Every look comes in the three forms of the game with its own tolerance, instead of being crushed afterwards.
Frame: metres, x to the right as one stands before it, y up, the origin in the middle.
"""
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity as aff
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
TOL, TAU = (.0025, .015, .04), 2 * math.pi
ART = {}


def art(name, n):
    def reg(fn):
        ART[name] = (fn, n)
        return fn
    return reg


def lin(c):
    c = c.lstrip("#")
    v = np.array([int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def mix(a, b, t):
    a, b = (lin(x) if isinstance(x, str) else x for x in (a, b))
    return a * (1 - t) + b * t


# ------------------------------------------------------------------ shapes
def curve(pts, n=7, closed=False):
    """a smooth line through the points"""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return p
    q = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out if closed else [*out, q[-2]])


def blob(pts, n=7):
    return Polygon(curve(pts, n, True)).buffer(0)


def disc(x, y, r, ry=None, turn=0, q=12):
    return aff.rotate(aff.scale(Point(x, y).buffer(1, q), r, ry or r), turn)


def stroke(pts, w, nib=1.0, turn=35, ends=1.0):
    """a line of a can (nib 1) or of a wide marker held at an angle; ends < 1: it gets thinner towards both ends"""
    p = np.asarray(pts, float)
    if ends < 1 and len(p) > 4:
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        s /= s[-1]
        r = w / 2 * (ends + (1 - ends) * np.minimum(1, 5 * np.minimum(s, 1 - s)))
        return unary_union([shapely.MultiPoint([a, b]).convex_hull.buffer(0) if False else unary_union([Point(a).buffer(ra, 5), Point(b).buffer(rb, 5)]).convex_hull for a, b, ra, rb in zip(p, p[1:], r, r[1:])])
    if nib >= 1:
        return LineString(p).buffer(w / 2, 6)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    M = np.array([[c, s], [-s, c]])
    q = (p @ M.T) / [1, nib]
    return aff.affine_transform(LineString(q).buffer(w / 2, 6), [c, -s * nib, s, c * nib, 0, 0])


ABC = {
    "A": (.95, [("c", (0, -.03), (.12, .35), (.45, 1.03), (.62, .5), (.84, -.02)), ("l", (-.05, .3), (.98, .42))]),
    "B": (.9, [("l", (.08, 0), (.1, 1)), ("c", (.0, .95), (.5, 1.02), (.72, .8), (.5, .58), (.14, .52)), ("c", (.14, .52), (.66, .52), (.86, .26), (.6, .02), (0, .02))]),
    "C": (.9, [("c", (.88, .84), (.55, 1.03), (.15, .76), (.08, .3), (.42, -.02), (.92, .16))]),
    "D": (.95, [("l", (.1, 0), (.12, 1)), ("c", (0, .97), (.55, .96), (.92, .55), (.65, .08), (0, .02))]),
    "E": (.88, [("c", (.86, .94), (.32, 1.01), (.1, .8), (.3, .55), (.66, .54)), ("c", (.3, .55), (.05, .3), (.22, .02), (.92, .07))]),
    "F": (.85, [("l", (.15, -.03), (.2, 1)), ("l", (.02, .97), (.92, 1.02)), ("l", (.15, .54), (.72, .59))]),
    "G": (.95, [("c", (.86, .85), (.5, 1.03), (.12, .7), (.1, .25), (.46, -.02), (.86, .15), (.87, .46)), ("l", (.48, .45), (1.02, .48))]),
    "H": (.95, [("l", (.12, 1.02), (.1, 0)), ("l", (.86, 1.03), (.82, -.03)), ("l", (-.02, .47), (.98, .55))]),
    "I": (.42, [("l", (.2, 0), (.24, 1))]),
    "J": (.85, [("c", (.7, 1), (.72, .22), (.42, -.05), (.05, .2)), ("l", (.35, 1), (1, 1.02))]),
    "K": (.92, [("l", (.1, 0), (.12, 1.02)), ("l", (.88, 1.02), (.15, .45)), ("c", (.3, .56), (.6, .3), (.98, -.06))]),
    "L": (.8, [("c", (.18, 1.02), (.1, .1), (.2, .02), (.88, .07))]),
    "M": (1.1, [("l", (0, -.02), (.14, 1.02), (.48, .38), (.88, 1.04), (1.0, -.03))]),
    "N": (.95, [("l", (.05, -.03), (.1, 1), (.8, 0), (.88, 1.06))]),
    "O": (.95, [("c", (.55, 1.0), (.14, .74), (.08, .3), (.45, -.01), (.86, .3), (.86, .75), (.48, 1.02), (.3, .92))]),
    "P": (.86, [("l", (.12, -.04), (.14, 1)), ("c", (0, .95), (.6, 1.02), (.87, .75), (.6, .47), (.14, .44))]),
    "Q": (.98, [("c", (.55, 1.0), (.14, .74), (.08, .3), (.45, -.01), (.86, .3), (.86, .75), (.48, 1.02), (.3, .92)), ("l", (.55, .3), (1.0, -.12))]),
    "R": (.92, [("l", (.12, -.02), (.14, 1)), ("c", (0, .95), (.6, 1.02), (.87, .76), (.6, .5), (.14, .47)), ("c", (.4, .49), (.62, .22), (1.0, -.05))]),
    "S": (.88, [("c", (.87, .86), (.5, 1.03), (.14, .8), (.36, .55), (.76, .4), (.8, .15), (.45, -.03), (.03, .15))]),
    "T": (.86, [("l", (0, .95), (.98, 1.03)), ("l", (.5, 1), (.45, -.04))]),
    "U": (.95, [("c", (.1, 1.02), (.09, .25), (.45, -.02), (.86, .25), (.9, 1.04))]),
    "V": (.92, [("l", (.04, 1), (.42, -.02), (.92, 1.05))]),
    "W": (1.15, [("l", (0, 1), (.26, -.02), (.54, .68), (.78, -.02), (1.1, 1.05))]),
    "X": (.92, [("l", (.04, 1), (.92, -.02)), ("l", (.92, 1.03), (0, -.04))]),
    "Y": (.88, [("l", (.05, 1.02), (.45, .48), (.88, 1.03)), ("l", (.45, .48), (.4, -.04))]),
    "Z": (.92, [("l", (.05, .95), (.88, 1.01), (.08, .04), (.98, .03))]),
    "0": (.85, [("c", (.5, 1.0), (.12, .7), (.12, .3), (.45, 0), (.8, .3), (.8, .72), (.5, 1.0))]),
    "1": (.45, [("l", (.05, .8), (.3, 1), (.28, 0))]), "3": (.8, [("c", (.08, .9), (.55, 1.02), (.75, .8), (.35, .54), (.8, .3), (.5, -.03), (.02, .12))]),
    "5": (.8, [("l", (.8, 1), (.2, .98), (.14, .58)), ("c", (.14, .58), (.6, .62), (.8, .3), (.5, -.03), (.02, .1))]), "7": (.8, [("l", (.05, .97), (.85, 1), (.3, -.03))]),
    "8": (.8, [("c", (.75, .82), (.45, 1.02), (.15, .8), (.45, .55), (.78, .25), (.42, -.02), (.08, .24), (.4, .53), (.75, .82))]),
}


def word(r, text, h, gap=.1, arc=0.0, slant=.12, rough=.07, squeeze=1.0, smooth=True):
    """the lines of a word: [(letter number, points)], centred"""
    x, out = 0.0, []
    for i, c in enumerate(text):
        w, lines = ABC[c]
        k, up = 1 + r.normal(0, rough), r.normal(0, rough * .5)
        for ln in lines:
            p = np.array(ln[1:], float) + r.normal(0, rough * .22, (len(ln) - 1, 2))
            p = p * [squeeze * k, k] + [x, up]
            out.append((i, curve(p) if ln[0] == "c" and smooth else p))
        x += (w * k + gap) * squeeze
    for i, p in out:
        p[:, 0] += p[:, 1] * slant - (x - gap) / 2
        p[:, 1] += arc * (1 - (2 * p[:, 0] / x) ** 2) - .5
        p *= h
    return out


def drips(r, shape, n, w, length):
    """paint runs down from where the can stood still"""
    x0, y0, x1, y1 = shape.bounds
    out = []
    for _ in range(n):
        x = r.uniform(x0, x1)
        c = shape.intersection(LineString([(x, y0 - 1), (x, y1 + 1)]))
        if c.is_empty:
            continue
        ys = [y for g in shapely.get_parts(c) for _, y in g.coords]
        y = ys[int(r.integers(len(ys)))]
        q = length * r.uniform(.3, 1.3)
        out.append(LineString([(x, y), (x + r.normal(0, .004), y - q)]).buffer(w / 2, 4).union(disc(x, y - q, w * .75, w * 1.1, q=4)))
    return unary_union(out) if out else Polygon()


def specks(r, shape, n, w):
    """fine drops round a sprayed line"""
    x0, y0, x1, y1 = shape.buffer(w * 1.5).bounds
    near = shape.buffer(w * 1.6)
    out = [disc(*p, w * r.uniform(.05, .13), q=2) for p in np.column_stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n)]) if near.contains(Point(p))]
    return unary_union(out) if out else Polygon()


def star(x, y, r0, n=5, turn=0, inner=.42):
    a = np.radians(90 + turn) + np.arange(2 * n) * math.pi / n
    q = np.where(np.arange(2 * n) % 2, r0 * inner, r0)
    return Polygon(np.column_stack([x + q * np.cos(a), y + q * np.sin(a)]))


def deep(shape, d):
    """a shape pushed back along d: the side of block letters"""
    out = [shape, aff.translate(shape, *d)]
    for g in shapely.get_parts(shape):
        for ring in (g.exterior, *g.interiors):
            p = np.array(ring.coords)
            out += [q for a, b in zip(p, p[1:]) if (q := Polygon([a, b, b + d, a + d]).buffer(0)).area > 1e-7]
    return unary_union(out)


# ------------------------------------------------------------------ writing
NAMES = "KELPO NUBO FOGGE SALTR OKRA7 PLUME DRZL HUSHO TOFU5 WISPR QUIPS BRINE MOTH3 GLYF ZUMBO VOLTR LINTS CRUMB PESTO YOLK8 JINX SNORK RELIC UMBR DUSK1 HAZER".split()
INK = "#141416 #141416 #1b1b22 #ece9e2 #a5151c #1c3f8f #c8c9cc #0f5a3c #6b2380 #d0590f".split()


def flourish(r, h, W, w, kind):
    L = []
    if kind == "line":
        L += [curve([(-W * .55, -h * .72), (0, -h * .62), (W * .6, -h * .7), (W * .3, -h * .82)])]
    elif kind == "arrow":
        L += [curve([(-W * .5, -h * .75), (W * .2, -h * .66), (W * .7, -h * .5)]), np.array([(W * .7 - h * .2, -h * .42), (W * .7, -h * .5), (W * .7 - h * .13, -h * .7)])]
    elif kind == "crown":
        L += [np.array([(-h * .3, h * .66), (-h * .36, h * .98), (-h * .14, h * .78), (0, h * 1.05), (h * .14, h * .78), (h * .36, h * .98), (h * .3, h * .66), (-h * .3, h * .66)])]
    elif kind == "halo":
        L += [curve([(-h * .3, h * .82), (0, h * .92), (h * .3, h * .82), (0, h * .73), (-h * .3, h * .82)])]
    elif kind == "quotes":
        for s in (-1, 1):
            L += [np.array([(s * W * .58 + e, h * .62), (s * W * .58 + e + .02 * h, h * .42)]) for e in (-.05 * h, .06 * h)]
    elif kind == "ring":
        L += [curve([(0, h * .95), (-W * .7, h * .2), (-W * .55, -h * .75), (W * .2, -h * .92), (W * .74, -h * .1), (W * .4, h * .8), (-W * .1, h * .98)])]
    elif kind == "dots":
        L += [np.array([(W * .6 + i * .14 * h, -h * .4), (W * .6 + i * .14 * h + .012, -h * .4)]) for i in range(3)]
    return L


@art("tag_marker", 10)
def tag_marker(r, n):
    h = [.22, .3, .18, .26, .34, .2, .24, .3, .2, .28][n]
    t = NAMES[(n * 5 + 1) % len(NAMES)]
    L = word(r, t, h, gap=r.uniform(-.12, .05), arc=r.uniform(-.1, .2), slant=r.uniform(.05, .35), rough=.1, squeeze=r.uniform(.62, .9))
    w, W = h * r.uniform(.075, .12), np.ptp(np.concatenate([p for _, p in L])[:, 0])
    s = [stroke(p, w, .38, r.uniform(25, 50)) for p in [q for _, q in L] + flourish(r, h, W, w, "line arrow crown halo quotes line dots arrow quotes crown".split()[n])]
    if n in (2, 5, 8):                                                                  # a second hand beside it
        for _, p in word(r, NAMES[(n * 3 + 2) % len(NAMES)], h * .7, gap=-.05, slant=.2, rough=.12, squeeze=.7):
            s.append(stroke(p + [W * .25, -h * 1.05], w * .7, .5, 40))
    return [(unary_union(s), INK[n])]


@art("tag_spray", 12)
def tag_spray(r, n):
    h = [.55, .75, .5, .9, .62, .7, .48, .8, .6, 1.0, .55, .7][n]
    t = NAMES[(n * 7 + 3) % len(NAMES)]
    L = word(r, t, h, gap=r.uniform(-.16, .06), arc=r.uniform(-.12, .25), slant=r.uniform(0, .3), rough=.1, squeeze=r.uniform(.6, .9))
    W, w = np.ptp(np.concatenate([p for _, p in L])[:, 0]), r.uniform(.035, .055)
    s = [stroke(p, w, ends=.7) for p in [q for _, q in L] + flourish(r, h, W, w, "line crown arrow ring halo line dots arrow line quotes crown ring".split()[n])]
    a = unary_union(s)
    a = unary_union([a, drips(r, a, int(r.integers(2, 9)), .011, h * .5), specks(r, a, 60, w)])
    return [(a, INK[(n * 3 + 1) % len(INK)])]


CAN = [("#e8e6e0", "#15151a", None), ("#c5c7ca", "#15151a", "#e9e7e1"), ("#f0a3c4", "#5a1040", "#ffffff"), ("#7fd0e8", "#0f2f66", "#ffffff"), ("#f2d32c", "#b01818", "#ffffff"), ("#8ed06a", "#123c1c", "#f5f5ea"),
       ("#f08a24", "#1a1a1e", "#ffe9b0"), ("#1b1b20", "#e6e4dd", None), ("#b18be0", "#26104a", "#f3ecff"), ("#e33b2e", "#f3f0e8", "#ffd2c8")]


@art("throwup", 10)
def throwup(r, n):
    h = [1.1, 1.35, 1.0, 1.25, 1.4, 1.1, 1.2, 1.3, 1.05, 1.25][n]
    t = "NUB FOGE SLT OKR PLM HUSH TOF WSP MOTH ZUM".split()[n]
    fill, line, shine = CAN[n]
    L = word(r, t, h * .72, gap=-.06, arc=r.uniform(-.05, .12), slant=r.uniform(-.05, .15), rough=.1, squeeze=1.02)
    fat, out = h * r.uniform(.15, .18), .045
    G = []
    for i in range(len(t)):
        g = unary_union([LineString(p).buffer(fat, 8) for j, p in L if j == i]).buffer(.03).buffer(-.03)
        G.append(Polygon(max(shapely.get_parts(g), key=lambda q: q.area).exterior).difference(unary_union([Polygon(q) for p in shapely.get_parts(g) for q in p.interiors if Polygon(q).area > .012] or [Polygon()])))
    A = [(unary_union(G).buffer(out * 1.5), line, None, True)]
    if n % 3 == 1:
        A.insert(0, (unary_union(G).buffer(out * 1.5 + .06), shine or "#ffffff", None, True))
    for i, g in enumerate(G):
        A += [(g.buffer(out * .5), line), (g.buffer(-out * .45), fill)]
        if shine:                                                                       # a bright spot at the upper left
            x0, y0, x1, y1 = g.bounds
            c = LineString([(x0 - 1, y1 - h * .17), (x1 + 1, y1 - h * .17)]).intersection(g)
            if not c.is_empty:
                x = c.bounds[0]
                A.append((unary_union([disc(x + fat * .62, y1 - h * .2, .018, .06, -25), disc(x + fat * .5, y1 - h * .34, .016)]).intersection(g.buffer(-out)), shine))
    a = unary_union([a[0] for a in A])
    A.insert(0, (drips(r, a, 7, .014, h * .35).difference(a), line))
    return A


PIECE = [dict(t="KELPO", f=("#1fa7c9", "#e9f3d2"), s="#1c1440", o="#0d0b16", b="#f3a5c0", k="#ffffff"), dict(t="VOLTR", f=("#f7c51e", "#e2401f"), s="#3a0d0d", o="#17110f", b="#3a6fb0", k="#fff3d0"),
         dict(t="MOTHS", f=("#7a3fb3", "#f28bb8"), s="#143c3a", o="#0c1414", b="#c9d84a", k="#ffffff"), dict(t="BRINE", f=("#2f9e62", "#d7ec7a"), s="#5a1b12", o="#101510", b="#e9e4d5", k="#fffbe8"),
         dict(t="QUIPS", f=("#d8dadc", "#7f868e"), s="#8f1420", o="#141416", b="#1d2f52", k="#ffffff"), dict(t="HAZER", f=("#ee5f95", "#f7d36a"), s="#1f2c7a", o="#120f1e", b="#6fc3b2", k="#ffffff")]


@art("piece", 6)
def piece(r, n):
    q, h = PIECE[n], [1.7, 1.55, 1.8, 1.6, 1.7, 1.75][n]
    L = word(r, q["t"], h * .8, gap=-.02, arc=.05, slant=[.18, -.08, .1, .2, 0, -.12][n], rough=.09, smooth=n % 2 == 0)
    G = []
    for i in range(len(q["t"])):
        g = unary_union([LineString(p).buffer(h * .11, cap_style=2 if n % 2 else 1, join_style=2 if n % 2 else 1, mitre_limit=2.2) for j, p in L if j == i])
        top = np.concatenate([p for j, p in L if j == i])
        e = top[np.argmin(top[:, 1])]
        if i in (0, len(q["t"]) - 1):                                                  # the first and the last letter end in an arrow
            s = -1 if i == 0 else 1
            g = g.union(Polygon([e + [s * .0, .12], e + [s * .34, .12], e + [s * .34, .26], e + [s * .62, .02], e + [s * .34, -.2], e + [s * .34, -.08], e + [s * .0, -.08]]).buffer(.012))
        G.append(g.buffer(.02).buffer(-.02))
    U = unary_union(G)
    x0, y0, x1, y1 = U.bounds
    cloud = unary_union([disc(r.uniform(x0 - .1, x1 + .1), r.uniform(y0 + .1, y1), r.uniform(.3, .62), r.uniform(.22, .42), q=8) for _ in range(16)] + [box(x0, y0 + .15, x1, y1 - .2)])
    A = [(drips(r, cloud, 5, .016, .3), q["b"]), (cloud, q["b"], None, True)]
    A += [(disc(r.uniform(x0, x1), r.uniform(y0, y1 + .2), r.uniform(.03, .09), q=6), mix(q["b"], "#ffffff", .55)) for _ in range(14)]
    side = deep(U, np.array([.16, -.2]))
    A += [(side.buffer(.05), q["k"]), (side.buffer(.026), q["o"], None, True), (side, q["s"])]
    for i, g in enumerate(G):
        A.append((g.buffer(.024), q["o"]))
        g = g.buffer(-.004)
        A.append((g, lambda P, a=lin(q["f"][0]), b=lin(q["f"][1]): a + (b - a) * np.clip((P[:, 1:] - y0) / (y1 - y0), 0, 1), .3))
        for _ in range(5):
            x, y = r.uniform(g.bounds[0], g.bounds[2]), r.uniform(g.bounds[1], g.bounds[3])
            A.append((disc(x, y, r.uniform(.02, .06), q=5).intersection(g), q["f"][int(r.integers(2))]))
        A.append((aff.translate(g, -.022, .022).difference(aff.translate(g, 0, -.0)).buffer(0) if False else g.difference(aff.translate(g, .018, -.018)), q["k"]))
    return A


@art("buff_patch", 12)
def buff_patch(r, n):
    """the owner paints over it, in the colour that was in the cellar"""
    W, H = [(1.3, .7), (2.3, 1.1), (.9, .9), (2.8, 1.3), (1.7, .6), (1.2, 1.4), (2.6, .9), (1.0, .55), (2.0, 1.5), (1.5, 1.0), (3.0, 1.0), (1.8, .8)][n]
    col = "#8d8a83 #a39e92 #77746e #b9b3a4 #6f7678 #c4beb0 #8a7f70 #5d5f60 #9aa09b #d2cdc0 #7d6d5e #b0a08a".split()[n]
    A = []
    for q in range(1 if n % 3 else 2):
        w, h, d = W * (1 if q == 0 else .6), H * (1 if q == 0 else .55), .012
        cx, cy = (0, 0) if q == 0 else (r.uniform(-.25, .25) * W, r.uniform(-.2, .3) * H)
        rows = [(-h / 2 + i * .21, min(h / 2, -h / 2 + (i + 1) * .21 + .02)) for i in range(math.ceil(h / .21))]
        s = []
        for a, b in rows:                                                               # strips of a roller, none as long as the next
            l, m = -w / 2 + r.normal(0, .035) - (.1 if r.random() < .12 else 0), w / 2 + r.normal(0, .035) + (.1 if r.random() < .12 else 0)
            top = [(x, b + r.normal(0, d * .3)) for x in np.linspace(l, m, 7)]
            s.append(Polygon([(l, a), *[(x, y) for x, y in top], (m, a)]).buffer(.004))
        p = aff.translate(unary_union(s), cx, cy)
        c = lin(col) * (1 if q == 0 else r.uniform(.72, 1.35))
        A.append((p, lambda P, c=c, s=r.uniform(0, 9): c * (1 + .06 * np.sin(P[:, :1] * 5 + s) * np.cos(P[:, 1:] * 4 + s)), .35, q == 0))
    if n % 4 == 1:                                                                      # and somebody was there again
        L = word(r, NAMES[(n * 3) % len(NAMES)], min(.5, H * .6), gap=-.1, slant=.2, rough=.1, squeeze=.7)
        a = unary_union([stroke(p, .035) for _, p in L])
        A.append((a.union(drips(r, a, 4, .01, .25)), "#17171a" if lin(col).mean() > .2 else "#e8e6df"))
    return A


@art("stencil", 10)
def stencil(r, n):
    k, S = "#17171a #a3161b #17171a #1c3f8f #e9e6de #17171a #0f5a3c #17171a #a3161b #17171a".split()[n], []
    if n == 0:        # a pigeon with a crown
        S = [blob([(-.2, -.02), (-.08, .1), (.05, .1), (.1, .19), (.17, .2), (.2, .13), (.16, .02), (.06, -.08), (-.08, -.09), (-.3, -.08)]), Polygon([(.2, .16), (.25, .14), (.2, .13)]),
             *[LineString([(x, -.08), (x + .01, -.17), (x + .05, -.175)]).buffer(.006) for x in (-.02, .04)], Polygon([(.1, .22), (.09, .29), (.125, .255), (.15, .3), (.175, .255), (.2, .285), (.19, .22)])]
        S = [unary_union(S).difference(unary_union([disc(.155, .155, .011), stroke(curve([(-.12, .03), (0, .03), (.05, -.03)]), .012)]))]
    elif n == 1:      # a heart with a plaster on it
        S = [blob([(0, .1), (.12, .2), (.23, .12), (.19, -.03), (0, -.21), (-.19, -.03), (-.23, .12), (-.12, .2)]).difference(aff.rotate(box(-.12, -.03, .12, .03).difference(unary_union([disc(x, 0, .007) for x in (-.03, 0, .03)])), 30))]
    elif n == 2:      # a robot holding a flower
        S = [box(-.09, .06, .09, .2).difference(unary_union([disc(-.04, .14, .018), disc(.04, .14, .018), box(-.05, .085, .05, .098)])), box(-.11, -.13, .11, .045), box(-.08, -.22, -.03, -.14), box(.03, -.22, .08, -.14),
             LineString([(0, .2), (0, .25)]).buffer(.006), disc(0, .26, .014), LineString([(.12, .02), (.2, -.03), (.23, .05)]).buffer(.013), LineString([(.23, .05), (.235, .17)]).buffer(.005), star(.235, .2, .045, 7), LineString([(-.12, .02), (-.18, -.1)]).buffer(.013)]
    elif n == 3:      # waves
        S = [stroke(curve([(-.28 + i * .07, y + (.03 if i % 2 else -.03)) for i in range(9)]), .02) for y in (-.12, -.04, .04, .12)]
    elif n == 4:      # a ghost of the fog
        S = [Polygon([*curve([(-.15, -.2), (-.16, .08), (0, .24), (.16, .08), (.15, -.2)]), (.1, -.14), (.05, -.2), (0, -.14), (-.05, -.2), (-.1, -.14)]).difference(unary_union([disc(-.055, .07, .02, .03), disc(.055, .07, .02, .03), disc(0, 0, .02, .028)]))]
    elif n == 5:      # words
        S = [stroke(p, .017) for t, y in (("LOOK", .1), ("AGAIN", -.09)) for _, p in [(i, q + [0, y]) for i, q in word(r, t, .14, gap=.14, slant=0, rough=0, smooth=False)]]
    elif n == 6:      # a leaf
        S = [Polygon([*curve([(0, -.2), (.13, -.02), (.09, .13), (0, .25), (-.09, .13), (-.13, -.02), (0, -.2)])]).difference(unary_union([LineString([(0, -.2), (0, .2)]).buffer(.006), *[LineString([(0, y), (s * .1, y + .06)]).buffer(.004) for y in (-.1, -.03, .04, .11) for s in (-1, 1)]])), LineString([(0, -.2), (.02, -.28)]).buffer(.007)]
    elif n == 7:      # an eye
        e = Polygon([*curve([(-.24, 0), (-.1, .11), (.1, .11), (.24, 0)]), *curve([(.24, 0), (.1, -.1), (-.1, -.1), (-.24, 0)])]).buffer(0)
        S = [e.buffer(.012).difference(e.buffer(-.012)), disc(0, 0, .075).difference(disc(.02, .025, .02)), *[LineString([(.2 * math.cos(a) * 1.1, .1 + .07 * math.sin(a)), (.27 * math.cos(a) * 1.1, .12 + .13 * math.sin(a))]).buffer(.007) for a in np.radians((40, 65, 90, 115, 140))]]
    elif n == 8:      # words
        S = [stroke(p, .02) for t, y in (("HONK", .16), ("IF YOU", 0), ("CAN PARK", -.15)) for a in [0] for i, p in _line(r, t, .11, y)]
    else:             # a cat on a cable car bell
        S = [blob([(-.1, -.2), (-.13, -.02), (-.09, .08), (-.1, .2), (-.05, .15), (.03, .15), (.08, .2), (.07, .08), (.11, -.05), (.12, -.2)]), stroke(curve([(.1, -.18), (.22, -.14), (.22, 0), (.17, .04)]), .024)]
        S = [unary_union(S).difference(unary_union([disc(-.045, .09, .011), disc(.03, .09, .011), LineString([(-.02, .05), (.01, .05)]).buffer(.004)]))]
    a = unary_union(S)
    return [(aff.scale(a, 1.25, 1.25, origin=(0, 0)).union(specks(r, a, 40, .03)), k)]


def _line(r, text, h, y):
    """words with gaps between them, on one line"""
    out, x = [], 0
    for t in text.split():
        L = word(r, t, h, gap=.14, slant=0, rough=0, smooth=False)
        p = np.concatenate([q for _, q in L])
        a, b = p[:, 0].min(), p[:, 0].max()
        out += [(0, q + [x - a, y]) for _, q in L]
        x += b - a + h * .55
    return [(0, q - [(x - h * .55) / 2, 0]) for _, q in out]


# ------------------------------------------------------------------ murals: r, width, height, number -> areas from back to front
def sky(W, H, top, low):
    a, b = lin(top), lin(low)
    return (box(-W / 2, -H / 2, W / 2, H / 2), lambda P: b + (a - b) * np.clip(P[:, 1:] / H + .5, 0, 1) ** .8, .8)


def hill(W, H, r, y, up, n=5):
    x = np.linspace(-W * .55, W * .55, n)
    c = curve(np.column_stack([x, y + up * r.uniform(-.5, .5, n)]), 9)
    return Polygon([(-W, -H), *c, (W, -H)])


def leaf(x, y, L, w, turn):
    return aff.rotate(blob([(0, 0), (w, L * .4), (0, L), (-w, L * .4)], 6), turn, origin=(0, 0)).buffer(0) if False else aff.translate(aff.rotate(blob([(0, 0), (w, L * .42), (w * .3, L * .85), (0, L), (-w * .3, L * .85), (-w, L * .42)], 5), turn, origin=(0, 0)), x, y)


def m_poppies(r, W, H, v):
    P = [("#4a90b8", "#f6d9a0"), ("#e87a4a", "#f9dfa1"), ("#28345e", "#c86a86")][v % 3]
    A = [sky(W, H, *P), (disc(W * .22, H * .16, H * .16, q=20), "#fbe7a4" if v % 3 < 2 else "#f4e3c8")]
    for i, c in enumerate(["#8fae9a", "#5f8f6c", "#3d6f4c"] if v % 3 < 2 else ["#5d4a7e", "#3e3f6d", "#27415a"]):
        A.append((hill(W, H, r, H * (.02 - i * .11), H * .2), c))
    for i in range(int(W * 3)):
        x, y, s = r.uniform(-W / 2, W / 2), 0, r.uniform(.6, 1.25) * H * .11
        y = -H * .5 + r.uniform(.12, .5) * H
        A.append((stroke(curve([(x + r.normal(0, .1), -H * .55), (x + r.normal(0, .06), (y - H * .5) / 2), (x, y)]), .03), "#2c5a35"))
        if r.random() < .6:
            A.append((leaf(x, -H * .5 + .05, H * r.uniform(.14, .26), .05, r.uniform(-40, 40)), "#4b8a4c"))
        o, d = ("#f08418", "#cf5a10") if r.random() < .8 else ("#f7b52a", "#d98812")
        for q, t in enumerate((-48, 48, -16, 18)):
            A.append((leaf(x, y - s * .25, s * 1.25, s * .55, t + r.normal(0, 6)), d if q < 2 else o))
        A.append((disc(x, y - s * .12, s * .3, s * .14, q=6), "#7a2c10"))
    return A


def m_waves(r, W, H, v):
    P = [("#f3d9b0", "#f0a77c"), ("#dfe9e4", "#a8cfd6"), ("#141d3c", "#3a5a86")][v % 3]
    A = [sky(W, H, *P), (disc(-W * .25, H * .2, H * .17, q=20), ["#d8432a", "#f3c34a", "#f2efe0"][v % 3])]
    for i in range(6):
        y, a, L = H * (.12 - i * .115), H * (.05 + .012 * i), W / (3.5 + (i % 3))
        x = np.arange(-W * .6, W * .6, L / 12)
        off = r.uniform(0, L)
        s = ((x + off) / L) % 1
        c = np.column_stack([x + .12 * L * np.sin(TAU * s), y + a * (1 - 2 * np.abs(s - .5)) ** 1.6 * 2 - a])
        w = Polygon([(-W, -H), *c, (W, -H)]).buffer(0)
        A += [(w.buffer(.035), "#f4f1e6"), (w, ["#7fb6c4", "#4f97b3", "#2f779c", "#1f5b84", "#17446b", "#102f50"][i])]
        A += [(stroke(c[k:k + 14] - [0, H * .035], .022), "#bfe0e4") for k in range(4, len(c) - 14, 24)]
    x, y, s = W * .12, H * .02, H * .34                                                 # a whale comes up between them
    whale = blob([(x - s * 1.5, y - s * .1), (x - s * .8, y + s * .42), (x + s * .1, y + s * .5), (x + s * .9, y + s * .15), (x + s * 1.35, y + s * .35), (x + s * 1.75, y + s * .75), (x + s * 1.62, y + s * .2), (x + s * 1.2, y - s * .2), (x, y - s * .45), (x - s * 1.1, y - s * .5)])
    A.insert(-6, (whale, "#26364a"))
    A.insert(-6, (blob([(x - s * 1.45, y - s * .16), (x - s * .6, y - .0), (x + s * .4, y - s * .1), (x, y - s * .42), (x - s * 1.05, y - s * .47)]).intersection(whale), "#c9d3d4"))
    A.insert(-6, (disc(x - s * .95, y + s * .08, s * .045, q=6), "#f3f1e8"))
    return A


def m_bridge(r, W, H, v):
    P = [("#3a7fb0", "#f1e3c6"), ("#f19a5b", "#f8dfae"), ("#5b5f8e", "#e9a6a0")][v % 3]
    A = [sky(W, H, *P)]
    A += [(hill(W, H, r, -H * .1, H * .35), "#7d8f86"), (hill(W, H, r, -H * .2, H * .3), "#4f6d5e")]
    A.append((box(-W, -H, W, -H * .3), lambda Q: mix("#1f4a66", "#4c8aa0", np.clip(Q[:, 1:] / H + .5, 0, 1) * 4), .8))
    red, dark = "#c2452b", "#8a2d1c"
    xs, top, road = (-W * .23, W * .23), H * .4, -H * .12
    for s in (-1, 1):                                                                   # cables
        c = curve([(s * W * .6, road + H * .02), (s * W * .42, road + H * .16), (s * W * .23, top)], 10)
        A.append((stroke(c, .035), red))
        A += [(LineString([(p[0], road), p]).buffer(.008), red) for p in c[2:-2:3]]
    c = np.column_stack([np.linspace(*xs, 25), road + H * .05 + (top - road - H * .05) * np.linspace(-1, 1, 25) ** 2])
    A += [(stroke(c, .035), red)] + [(LineString([(p[0], road), p]).buffer(.008), red) for p in c[1:-1]]
    A += [(box(-W, road - H * .03, W, road), red), (box(-W, road - H * .045, W, road - H * .03), dark)]
    for x in xs:
        A += [(box(x + q - .05, -H * .36, x + q + .05, top + H * .02), c) for q, c in ((.13, dark), (-.13, red))]
        A += [(box(x - .16, y, x + .18, y + H * .025), red) for y in (top - H * .01, H * .24, H * .1, -H * .02)]
    for i in range(7):                                                                  # fog rolls through
        x, y = r.uniform(-W * .5, W * .5), H * r.uniform(-.24, .02)
        f = unary_union([disc(x + q, y + r.uniform(-.05, .08) * H, r.uniform(.25, .6), r.uniform(.05, .1) * H, q=8) for q in np.arange(-.9, 1, .35)])
        A.append((f, mix("#f5f0e6", P[1], r.uniform(0, .5))))
    return A


def m_parrots(r, W, H, v):
    bg, lf = [("#f3c33c", "#e8a92c"), ("#ee8fa6", "#e27590"), ("#2d6f7c", "#255e6a")][v % 3], ["#2f7d4a", "#1f5f3b", "#53a05a"]
    A = [(box(-W / 2, -H / 2, W / 2, H / 2), bg[0])]
    A += [(aff.rotate(box(-W, y, W, y + H * .05), 24), bg[1]) for y in np.arange(-H * 1.4, H * 1.4, H * .17)]
    for i in range(int(W * 7)):
        A.append((leaf(r.uniform(-W / 2, W / 2), r.choice((-.52, .52)) * H + r.uniform(-.05, .05), H * r.uniform(.16, .34), H * .045, r.uniform(-60, 60) + (180 if A and r.random() < .0 else 0)), lf[int(r.integers(3))]))
    A = [a if i < 18 or not hasattr(a[0], "centroid") or a[0].centroid.y < 0 else (aff.scale(a[0], 1, -1, origin=(a[0].centroid.x, H * .5)), a[1]) for i, a in enumerate(A)]
    A.append((stroke(curve([(-W * .6, -H * .16), (-W * .2, -H * .08), (W * .15, -H * .14), (W * .6, -H * .02)]), .09), "#5a3b26"))
    for i in range(max(2, int(W / 1.5))):
        s, d = H * r.uniform(.17, .22), 1 if i % 2 else -1
        x, y = -W / 2 + (i + .5) * W / max(2, int(W / 1.5)), -H * .06
        T = lambda g, x=x, y=y, s=s, d=d: aff.translate(aff.scale(g, s * d, s, origin=(0, 0)), x, y)  # noqa: E731
        A += [(T(blob([(-.05, .1), (-.55, -.9), (-.5, -1.5), (-.3, -1.45), (.12, -.2)])), "#256b2f"),
              (T(blob([(.0, -.1), (-.35, .5), (-.2, 1.2), (.15, 1.62), (.5, 1.5), (.55, 1.1), (.45, .3), (.25, -.1)])), "#4fae3a"),
              (T(blob([(-.3, .95), (-.42, .3), (-.38, -.55), (-.15, -.1), (.1, .55), (.0, .95)])), "#2f8a35"),
              (T(blob([(-.02, 1.25), (.1, 1.62), (.42, 1.62), (.56, 1.38), (.4, 1.15), (.2, 1.1)])), "#c8262a"),
              (T(blob([(.5, 1.5), (.72, 1.36), (.66, 1.12), (.55, 1.2)])), "#efe2bf"), (T(disc(.32, 1.38, .1, q=8)), "#f6f3ea"), (T(disc(.34, 1.38, .05, q=6)), "#141414"),
              (T(box(.02, -.18, .1, .0)), "#6b5a4a"), (T(box(.2, -.18, .28, .0)), "#6b5a4a")]
    return A


def m_quilt(r, W, H, v):
    P = [["#e4572e", "#17324d", "#f3e9d2", "#f2a541", "#2a7f7a"], ["#1b1b1f", "#f4f1e8", "#d63a2f", "#2b5fa8", "#f0c419"], ["#5b2a6e", "#f28fad", "#f9d9c0", "#2f9c95", "#f6b73c"]][v % 3]
    n = max(2, round(H / .9))
    s, m = H / n, math.ceil(W / (H / n))
    A = []
    for i in range(m):
        for j in range(n):
            x, y, c = -m * s / 2 + i * s, -H / 2 + j * s, r.permutation(5)
            A.append((box(x, y, x + s, y + s), P[c[0]]))
            t, B = int(r.integers(6)), box(x, y, x + s, y + s)
            q = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)][int(r.integers(4))]
            if t == 0:
                A += [(disc(*q, s, q=20).intersection(B), P[c[1]]), (disc(*q, s * .5, q=16).intersection(B), P[c[2]])]
            elif t == 1:
                A += [(disc(x + s / 2, y + s / 2, s * .42, q=16), P[c[1]]), (disc(x + s / 2, y + s / 2, s * .2, q=12), P[c[2]])]
            elif t == 2:
                A += [(Polygon([(x, y), (x + s, y), (x, y + s)]), P[c[1]])]
            elif t == 3:
                A += [(disc(x + s / 2, y, s / 2, q=16).intersection(B), P[c[1]]), (disc(x + s / 2, y + s / 2, s / 2, q=16).intersection(box(x, y + s / 2, x + s, y + s)), P[c[2]])]
            elif t == 4:
                A += [(box(x, y + s * k / 5, x + s, y + s * (k + 1) / 5), P[c[1]]) for k in (0, 2, 4)]
            else:
                A += [(star(x + s / 2, y + s / 2, s * .48, 4, inner=.35), P[c[1]])]
    return A


def m_robot(r, W, H, v):
    P = [("#bfe3dc", "#f6efd6"), ("#f7c9b6", "#fbeed3"), ("#2b3a67", "#8f7fb8")][v % 3]
    A = [sky(W, H, *P), (hill(W, H, r, -H * .3, H * .1), "#6d8f4e")]
    k = H / 3.2
    n = max(2, int(W / (1.5 * k)))
    for i in range(n):
        x, y = -W / 2 + (i + .5) * W / n + r.normal(0, .08), -H * .32
        if i == n // 2:                                                                 # it waters the garden
            c, d = "#d9dde0", "#8e979e"
            A += [(box(x - .5 * k, y + .55 * k, x + .5 * k, y + 1.4 * k).buffer(.05 * k), d), (box(x - .46 * k, y + .6 * k, x + .42 * k, y + 1.36 * k).buffer(.04 * k), c),
                  (box(x - .38 * k, y + 1.55 * k, x + .38 * k, y + 2.1 * k).buffer(.07 * k), d), (box(x - .34 * k, y + 1.6 * k, x + .32 * k, y + 2.06 * k).buffer(.05 * k), "#26323c"),
                  (disc(x - .16 * k, y + 1.86 * k, .08 * k), "#ffd45a"), (disc(x + .16 * k, y + 1.86 * k, .08 * k), "#ffd45a"), (stroke(curve([(x - .14 * k, y + 1.7 * k), (x, y + 1.65 * k), (x + .14 * k, y + 1.7 * k)]), .035 * k), "#ffd45a"),
                  (LineString([(x, y + 2.15 * k), (x, y + 2.4 * k)]).buffer(.02 * k), d), (disc(x, y + 2.45 * k, .06 * k), "#e4572e"),
                  *[(disc(x + q * k, y + .3 * k, .2 * k), "#3a4148") for q in (-.32, .32)], *[(disc(x + q * k, y + .3 * k, .09 * k), c) for q in (-.32, .32)], (box(x - .4 * k, y + .3 * k, x + .4 * k, y + .55 * k), d),
                  (stroke(curve([(x + .45 * k, y + 1.2 * k), (x + .8 * k, y + 1.0 * k), (x + .95 * k, y + 1.25 * k)]), .1 * k), d),
                  (Polygon([(x + .85 * k, y + 1.15 * k), (x + 1.2 * k, y + 1.1 * k), (x + 1.22 * k, y + 1.42 * k), (x + .88 * k, y + 1.45 * k)]), "#e4572e"), (stroke([(x + 1.2 * k, y + 1.2 * k), (x + 1.45 * k, y + 1.42 * k)], .05 * k), "#e4572e"),
                  (disc(x - .1 * k, y + 1.0 * k, .13 * k), "#e88aa0")]
            A += [(disc(x + (1.5 + .06 * q) * k, y + (1.3 - .16 * q) * k + r.normal(0, .02), .022 * k, .04 * k, q=4), "#5fa9cf") for q in range(6)]
        else:
            t = ["#e4572e", "#f2a541", "#d64f8a", "#7d57a8", "#f4efe0"][int(r.integers(5))]
            h = r.uniform(.8, 1.7) * k
            A.append((stroke(curve([(x, y - .2), (x + r.normal(0, .06), y + h * .5), (x, y + h)]), .05 * k), "#2f6b3a"))
            A += [(leaf(x, y + h * f, .5 * k, .12 * k, a), "#3f8a4a") for f, a in ((.2, 55), (.35, -55), (.55, 50))]
            A += [(leaf(x, y + h, .36 * k, .1 * k, a), t) for a in range(0, 360, 40)] + [(disc(x, y + h, .13 * k, q=8), "#5a3414")]
    A += [(leaf(r.uniform(-W / 2, W / 2), -H * .52, H * r.uniform(.12, .22), .05, r.uniform(-25, 25)), ["#4c7d3a", "#355f33", "#7fa552"][i % 3]) for i in range(int(W * 6))]
    return A


def m_koi(r, W, H, v):
    P = [("#1d5a63", "#2f8285"), ("#223049", "#2f4a6b"), ("#5fa39a", "#9bd0be")][v % 3]
    A = [sky(W, H, *P)]
    A += [(disc(x, y, a, a * .8, q=14).difference(disc(x, y, a - .02, (a - .02) * .8, q=14)), mix(P[1], "#ffffff", .25)) for x, y, a in zip(r.uniform(-W / 2, W / 2, 9), r.uniform(-H / 2, H / 2, 9), r.uniform(.25, .8, 9))]
    for i in range(max(3, int(W * H / 3.4))):
        x, y, s, a = -W / 2 + (i + .5) * W / max(3, int(W * H / 3.4)), r.uniform(-.3, .3) * H, r.uniform(.8, 1.15) * min(1.0, H * .27), r.uniform(0, 360)
        b = r.uniform(-.35, .35)
        body = Polygon([*curve([(-1, b), (-.55, .16 + b * .3), (.1, .26), (.7, .2), (1, 0)]), *curve([(1, 0), (.7, -.2), (.1, -.26), (-.55, -.12 + b * .3), (-1, b)])]).buffer(0)
        T = lambda g, x=x, y=y, s=s, a=a: aff.translate(aff.rotate(aff.scale(g, s * .75, s * .75, origin=(0, 0)), a, origin=(0, 0)), x, y)  # noqa: E731
        w, o = [("#f5efe2", "#e2521f"), ("#f2a02c", "#f7d79a"), ("#f3efe6", "#1c1c20")][int(r.integers(3))]
        A += [(T(leaf(-.92, b, .62, .16, 60)), w), (T(leaf(-.92, b, .62, .16, 120)), w), (T(leaf(.35, .15, .5, .12, 50)), mix(w, P[0], .25)), (T(leaf(.35, -.15, .5, .12, 130)), mix(w, P[0], .25)), (T(body), w)]
        A += [(T(blob([(q + r.normal(0, .06), e + r.normal(0, .05)) for q, e in ((c - .2, 0), (c - .05, .2), (c + .2, .16), (c + .22, -.08), (c, -.2))]).intersection(body)), o) for c in (-.45, .1, .62)]
        A += [(T(disc(.78, q, .03, q=5)), "#101010") for q in (-.1, .1)]
    for i in range(int(W * 1.1)):
        x, y, s = r.uniform(-W / 2, W / 2), r.choice((-1, 1)) * r.uniform(.3, .5) * H, r.uniform(.2, .42)
        t = r.uniform(0, 360)
        A += [(disc(x, y, s, q=12).difference(Polygon([(x, y), (x + 2 * s * math.cos(math.radians(t)), y + 2 * s * math.sin(math.radians(t))), (x + 2 * s * math.cos(math.radians(t + 28)), y + 2 * s * math.sin(math.radians(t + 28)))])), ["#4c8f4a", "#7ab05c", "#2f6f42"][i % 3])]
        if i % 3 == 0:
            A += [(leaf(x, y, s * .6, s * .2, a), "#f3a9c0") for a in range(0, 360, 45)] + [(disc(x, y, s * .16, q=6), "#f6d25a")]
    return A


def m_houses(r, W, H, v):
    P = [("#5aa0c8", "#f5e2b8"), ("#f2b98f", "#fbe9c8"), ("#1d2748", "#6a5a92")][v % 3]
    A = [sky(W, H, *P), (disc(W * .3, H * .3, H * .1, q=16), "#f8ecc0")]
    A += [(box(x, -H / 2, x + w, -H / 2 + H * r.uniform(.5, .85)), mix(P[0], "#20304a", .25)) for x, w in zip(np.linspace(-W / 2, W / 2, 9), r.uniform(.3, .7, 9))]
    n = max(3, round(W / (H * .32)))
    w = W / n
    for i in range(n):
        x, c, t = -W / 2 + i * w, ["#e58fa5", "#7fb7c9", "#f0c35a", "#9cc48a", "#c9a4d6", "#e9e2d0", "#e2784e", "#5f8fc0"][(i * 3 + v) % 8], "#f6f1e4"
        y0, h = -H / 2, H * (.56 + .05 * (i % 2)) + H * .04 * i / n
        d = mix(c, "#000000", .35)
        A += [(box(x + .01, y0, x + w - .01, y0 + h), c), (Polygon([(x - .02, y0 + h), (x + w / 2, y0 + h + H * .17), (x + w + .02, y0 + h)]), "#4a4f5c"), (Polygon([(x + .08, y0 + h), (x + w / 2, y0 + h + H * .13), (x + w - .08, y0 + h)]), c),
              (box(x - .02, y0 + h - H * .02, x + w + .02, y0 + h + H * .012), t), (disc(x + w / 2, y0 + h + H * .05, H * .024, q=8), d)]
        for y in (.18, .36):
            Y = y0 + h * (y / .36 * .5 + .18)
            A += [(box(x + w * .12, Y - H * .02, x + w * .88, Y + H * .12), t)] + [(box(x + w * a, Y, x + w * b, Y + H * .1), mix("#22303f", "#f0c35a", .6 if r.random() < .4 else 0)) for a, b in ((.17, .32), (.37, .63), (.68, .83))]
        A += [(box(x + w * .55, y0, x + w * .85, y0 + H * .14), t), (box(x + w * .6, y0, x + w * .8, y0 + H * .125), d), (box(x + w * .1, y0, x + w * .48, y0 + H * .1), t), (box(x + w * .13, y0, x + w * .45, y0 + H * .09), mix(c, "#ffffff", .3))]
    return A


def m_bands(r, W, H, v):
    P = [["#f3ead6", "#d9542b", "#ee9a3a", "#f3cf6a", "#7a2e1d"], ["#22324a", "#e9e2d0", "#58a6a6", "#e2784e", "#f1c04f"], ["#f0d9c8", "#8a4f7d", "#d8708f", "#f3b06a", "#2f4f6f"]][v % 3]
    A = [(box(-W / 2, -H / 2, W / 2, H / 2), P[0])]
    w, R = H * .1, H * .34
    x, y = -W * .18, -H * .08
    for i, c in enumerate(P[1:]):                                                       # bands run in, go round and run out
        q = R + (3 - i) * w
        half = disc(x, y, q, q=32).intersection(box(-W, y, W, H))
        A += [(half.union(box(x - q, -H, x + q, y)) if v % 2 == 0 else half.union(box(-W, y - .0, x, y + q)), c)]
    A.append((disc(x, y, R - w * .01, q=28).intersection(box(-W, y, W, H)).union(box(x - R + w * .01, -H, x + R - w * .01, y)) if v % 2 == 0 else disc(x, y, R, q=28).intersection(box(-W, y, W, H)), P[0]))
    x2 = W * .3
    A += [(disc(x2, H * .12, H * (.27 - .07 * i), q=28), c) for i, c in enumerate((P[2], P[0], P[1]))]
    A += [(box(x2 - H * .34, -H * (.26 + .06 * i), W / 2, -H * (.23 + .06 * i)), P[1 + i % 4]) for i in range(4)]
    return A


def m_monarchs(r, W, H, v):
    P = [("#8fc6d8", "#e9f0dc"), ("#f6e3c0", "#f3b7a0"), ("#123a4a", "#3f8a80")][v % 3]
    A = [sky(W, H, *P)]
    A += [(leaf(r.uniform(-W / 2, W / 2), -H * .54, H * r.uniform(.25, .5), .07, r.uniform(-22, 22)), ["#3c7a48", "#2b5c3c", "#6da35a"][i % 3]) for i in range(int(W * 6))]
    for i in range(max(3, int(W * H / 2.6))):
        s, t = r.uniform(.28, .5) * min(1.6, H * .42), r.uniform(-50, 50)
        x, y = -W / 2 + (i + .5) * W / max(3, int(W * H / 2.6)), H * r.uniform(-.2, .34)
        T = lambda g, x=x, y=y, s=s, t=t: aff.translate(aff.rotate(aff.scale(g, s, s, origin=(0, 0)), t, origin=(0, 0)), x, y)  # noqa: E731
        for d in (-1, 1):
            up = blob([(0, .1), (d * .45, .75), (d * 1.1, .85), (d * 1.05, .35), (d * .5, .02)])
            lo = blob([(0, .05), (d * .6, .0), (d * .82, -.4), (d * .5, -.72), (d * .12, -.4)])
            A += [(T(unary_union([up, lo]).buffer(.05)), "#17130f")]
            for g, o in ((up, "#ee7a1a"), (lo, "#f2952c")):
                g = g.buffer(-.05)
                ribs = unary_union([LineString([(0, .06), (d * 1.6 * math.cos(a), 1.6 * math.sin(a))]).buffer(.022) for a in np.radians((-70, -48, -24, 10, 28, 48, 66))])
                A += [(T(q), o) for q in shapely.get_parts(g.difference(ribs)) if q.area > .004]
            A += [(T(disc(d * (1.02 + .02 * k), .78 - .13 * k, .03, q=4)), "#f7f2e4") for k in range(4)]
        A += [(T(blob([(0, .28), (.06, .1), (.05, -.35), (0, -.45), (-.05, -.35), (-.06, .1)])), "#17130f")] + [(T(LineString([(0, .25), (d * .16, .6)]).buffer(.012)), "#17130f") for d in (-1, 1)]
    return A


def m_agave(r, W, H, v):
    P = [["#e9b7a0", "#2f6f66", "#79b59c", "#c9dfc0", "#d9607a"], ["#27324f", "#4f8f7f", "#9cc7a4", "#e3e7c6", "#f2a541"], ["#f1dfb6", "#5a4a86", "#9a86c4", "#d9cbe8", "#e2784e"]][v % 3]
    A = [(box(-W / 2, -H / 2, W / 2, H / 2), P[0])]
    n = max(3, int(W * H / 3.2))
    for i in range(n):
        s = r.uniform(.6, 1.05) * min(1.3, H * .36)
        x, y = -W / 2 + (i + .5) * W / n, r.uniform(-.42, .42) * H
        for ring, (k, m) in enumerate(((1.0, 11), (.76, 9), (.52, 7), (.3, 5))):
            for a in range(m):
                t = 360 * (a + .5 * (ring % 2)) / m + i * 17
                A += [(leaf(x, y, s * k, s * k * .24, t), P[1 + ring % 3]), (leaf(x, y, s * k * .8, s * k * .1, t), mix(P[1 + ring % 3], P[3], .35))]
        A.append((disc(x, y, s * .08, q=6), P[4]))
    return A


MURALS = [m_poppies, m_waves, m_bridge, m_parrots, m_quilt, m_robot, m_koi, m_houses, m_bands, m_monarchs, m_agave]


def mural(r, n, W, H, first):
    f = MURALS[(n + first) % len(MURALS)]
    A = f(r, W, H, n // len(MURALS) + n + first)
    B = box(-W / 2, -H / 2, W / 2, H / 2)
    A = [(a[0].intersection(B), *a[1:]) for a in A]
    return [A[0][:2] + (A[0][2] if len(A[0]) > 2 else None, True)] + A[1:]


@art("mural_wide", 11)
def mural_wide(r, n):
    return mural(r, n, 7.2, 3.1, 0)


@art("mural_small", 11)
def mural_small(r, n):
    return mural(r, n, 3.4, 2.3, 4)


@art("mural_tall", 11)
def mural_tall(r, n):
    return mural(r, n, 3.0, 4.8, 7)


# ------------------------------------------------------------------ from areas to triangles
def areas(g):
    return MultiPolygon([p for p in shapely.get_parts(shapely.get_parts(g)) if p.geom_type == "Polygon" and p.area > 1e-9])


def flat(A, tol, cell, whole=False):
    """areas from back to front -> triangles in one plane with a colour (linear) at every corner. An area is (shape, colour, metres between corners where the
    colour changes, whether it is a ground: whole behind all the others in the coarse forms, so that no gap shows the wall)"""
    X, C = [], []
    over = None
    for a in reversed(A):
        g, col, sub = a[0], a[1], a[2] if len(a) > 2 else None
        g = areas(shapely.set_precision(g.buffer(0).simplify(tol), 1e-4).buffer(0))
        if g.is_empty:
            continue
        seen = g if over is None else shapely.difference(g, over, grid_size=1e-4)
        if tol > .003 and not whole:
            seen = seen.buffer(-tol * .3, join_style=2).buffer(tol * .3, join_style=2)     # slivers go to what lies behind them
        seen = MultiPolygon([p for p in shapely.get_parts(areas(shapely.make_valid(seen))) if p.area > (2e-6 if tol < .003 else .45 * tol * tol)])
        over = seen if over is None else areas(shapely.union(over, seen, grid_size=1e-4))
        if sub and cell:                                                                # colour that changes needs corners inside
            x0, y0, x1, y1 = seen.bounds if not seen.is_empty else (0, 0, 0, 0)
            s = sub * cell
            seen = MultiPolygon([q for i in range(math.ceil((x1 - x0) / s) or 1) for j in range(math.ceil((y1 - y0) / s) or 1)
                                 for q in shapely.get_parts(seen.intersection(box(x0 + i * s, y0 + j * s, x0 + (i + 1) * s, y0 + (j + 1) * s))) if q.geom_type == "Polygon"])
        for p in shapely.get_parts(seen):
            t = np.array([np.asarray(q.exterior.coords)[:3] for q in shapely.get_parts(shapely.constrained_delaunay_triangles(p)) if q.area > 1e-9])
            if not len(t):
                continue
            e = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
            t[e < 0] = t[e < 0][:, ::-1]
            q = t.reshape(-1, 2)
            X.append(q)
            C.append(col(q) if callable(col) else np.broadcast_to(lin(col) if isinstance(col, str) else col, (len(q), 3)))
    return (np.concatenate(X), np.concatenate(C)) if X else (np.zeros((0, 2)), np.zeros((0, 3)))


def form(A, f, tol):
    """-> corners, colours, 0 or 1 for what lies on the plane behind"""
    ground = [a for a in A if f and len(a) > 3 and a[3]]
    X, C = flat([a for a in A if not (f and len(a) > 3 and a[3])], tol, (1, 2.2, 0)[f])
    if not ground:
        return X, C, np.zeros(len(X))
    Y, E = flat(ground, tol, (1, 1.6, 2)[f], True)
    return np.concatenate([Y, X]), np.concatenate([E, C]), np.repeat([1.0, 0.0], [len(Y), len(X)])


def sheet(D, names, out):
    from PIL import Image, ImageDraw
    P = 90
    rows = []
    for n in names:
        im, x = [], 0
        for i in range(ART[n][1]):
            for f in (0, 1, 2):
                X, C = D[f"{n}.{i}.{f}.x"], D[f"{n}.{i}.{f}.c"]
                lo, hi = X.min(0), X.max(0)
                W, H = ((hi - lo) * P + 12).astype(int)
                m = Image.new("RGB", (int(W) * 2, int(H) * 2), "#b3aea4")
                d = ImageDraw.Draw(m)
                for t, c in zip(X.reshape(-1, 3, 2), C.reshape(-1, 3, 3).mean(1)):
                    c = np.clip(np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055), 0, 1)
                    d.polygon([((x_ - lo[0]) * P * 2 + 12, (hi[1] - y_) * P * 2 + 12) for x_, y_ in t], tuple(int(v * 255) for v in c))
                im.append(m.resize((int(W), int(H)), Image.LANCZOS))
                if f == 0 and "-1" in sys.argv:
                    break
        w, line, lines = 0, [], [[]]
        for m in im:
            if w + m.width > 2400:
                lines.append([])
                w = 0
            lines[-1].append(m)
            w += m.width + 6
        for ln in lines:
            r = Image.new("RGB", (2400, max(m.height for m in ln) + 6), "#8d8880")
            x = 0
            for m in ln:
                r.paste(m, (x, 0))
                x += m.width + 6
            rows.append(r)
    S = Image.new("RGB", (2400, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        S.paste(r, (0, y))
        y += r.height
    S.save(out)


if __name__ == "__main__":
    pick = [a for a in sys.argv[1:] if a in ART]
    D = {}
    for name, (fn, n) in ART.items():
        if pick and name not in pick:
            continue
        for i in range(n):
            A = fn(np.random.default_rng(zlib.crc32(f"paint {name} {i}".encode())), i)
            tr, thin = [], name.startswith(("tag", "buff", "stencil"))
            for f, tol in enumerate(TOL):
                tol = min(tol, .016) if thin else tol
                X, C, Z = form(A, f, tol)
                most = (7000, 2200, 900)[f] if name.startswith("mural") else (7000, max(230, min(1650, .35 * (tr or [0])[0])), max(150, min(450, .14 * (tr or [0])[0])))[f]
                while len(X) // 3 > most:                                               # coarser until it is light enough
                    tol *= 1.2
                    X, C, Z = form(A, f, tol)
                for k, v in zip("xcz", (X, C, Z)):
                    D[f"{name}.{i}.{f}.{k}"] = v.astype(np.float32)
                tr.append(len(X) // 3)
            print(name, i, tr, np.ptp(D[f"{name}.{i}.0.x"], 0).round(2), flush=True)
    if not pick:
        np.savez_compressed(OUT / "paint.npz", **D)
    if "--sheet" in sys.argv:
        sheet(D, pick or list(ART), sys.argv[sys.argv.index("--sheet") + 1])
