"""Plants on untended ground (ground_wild.py), called by items_place.py. The bushes of the hills are the kinds of blender/items/recipes_scrub.py in their real size (0.8 to 1.25 of it): where the
lidar has something between knee and roof height a bush of that height stands, close together where the lidar shows a thicket; which kind it is depends on the slope to the sun, on how far the
next gully, wood or street is, and on the patch, for each has places where it rules. More of them grow at the feet of trees and in hollows; on windy tops few and low ones.
Then tufts and weeds in the dry grass, ferns and creepers along the edge of the woods."""
from __future__ import annotations

import numpy as np

import items_ground
from common import CORE, WORK
from ground_wild import grids
from heightfield import X0, Z0
from items_rnd import rnd
from items_ground import on_ground as ground
from streets_base import log

# kind: share, for each sort of ground
TUFTS = {
    1: (("bunch_grass", .67), ("dock_weeds", .10), ("sourgrass", .04), ("dandelions", .10), ("wild_radish", .06), ("naked_ladies", .015), ("douglas_iris", .015)),
    2: (("bunch_grass", .62), ("dock_weeds", .12), ("sourgrass", .04), ("dandelions", .08), ("wild_radish", .05), ("monkeyflower", .06), ("douglas_iris", .03)),
    3: (("fern_clump", .40), ("ground_cover", .27), ("periwinkle_patch", .18), ("sourgrass", .15)),
}
ROOM = {1: 15.0, 2: 13.0, 3: 15.0}      # square metres for each
EDGE = 24.0                              # so far into a wood; nobody sees the ferns behind
LOW, HIGH = .48, 3.9                     # what the lidar has between these is a bush
# how much each kind likes it at all, slopes to the south, hollows, the feet of trees, the edge of streets and gardens, windy tops
LIKES = {
    "coyote_low": (1.0, .2, -.3, -.6, 0, 1.0), "coyote_brush": (2.4, .3, .3, -.4, .2, -.4), "coyote_tall": (1.6, 0, .5, .2, 0, -1.2),
    "sagebrush": (.55, 1.3, -.4, -.5, 0, .2), "bush_lupine": (.35, .5, -.2, -.4, .1, .7), "toyon": (.55, -.2, .7, 1.4, .2, -.6), "coffeeberry": (.45, -.3, 1.0, 1.0, 0, -.5),
    "french_broom": (.15, .1, 0, .5, .9, -.3), "poison_oak": (-.25, -.1, .45, .55, .2, -.3), "blackberry": (.10, -.3, 1.6, .9, .3, -.4), "dead_brush": (.06, .15, 0, .05, 0, 0),
    "fennel": (.05, .5, -.2, -.6, 1.0, -.4),
}
KINDS = tuple(LIKES)
HARD = {"path", "asphalt", "sidewalk", "road", "paved"}      # wild.npy counts what lies under the freeways as untended, and most of it is drawn as asphalt


def patches(p, wave, n, seed):
    """n fields of soft noise at p, each evenly spread over 0..1, that change over `wave` metres"""
    from scipy.ndimage import gaussian_filter, map_coordinates

    g, step = np.random.default_rng(seed), wave / 4
    shape = (int((CORE[3] - CORE[1]) / step) + 8, int((CORE[2] - CORE[0]) / step) + 8)
    at = np.array([(p[:, 1] - CORE[1]) / step + 3, (p[:, 0] - CORE[0]) / step + 3])
    out = []
    for _ in range(n):
        f = gaussian_filter(g.normal(size=shape), 1.7)
        out.append(np.searchsorted(np.sort(f.ravel()), map_coordinates(f, at, order=1, mode="nearest")) / f.size)
    return np.array(out).T


def land():
    """what the ground is like, on the 1 m grid of the core: sort, height of what stands there, distance from what is tended, sun, hollow, top, distance from trees"""
    from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, uniform_filter

    x0, z0, x1, z1 = (int(v) for v in CORE)
    win = np.s_[z0 - int(Z0):z1 - int(Z0), x0 - int(X0):x1 - int(X0)]
    h, _, tall = grids()
    w, h, tall = np.load(WORK / "wild.npy")[win], h[win].astype(np.float32), np.nan_to_num(tall[win])
    a = gaussian_filter(h, 3)
    gz, _ = np.gradient(a)
    d = a - gaussian_filter(h, 22)                                          # above or below the land around
    return dict(w=w, tall=tall, inside=distance_transform_edt(w > 0), sun=np.clip(gz / .3, -1, 1), hollow=np.clip(-d / 2.2, 0, 1), top=np.clip((d - .6) / 1.8, 0, 1),
                tree=distance_transform_edt(~((w == 3) | (tall > 4.2) & (uniform_filter((tall > 4.2).astype(np.float32), 3) > .6))), much=uniform_filter(((tall > LOW) & (tall < HIGH)).astype(np.float32), 7),
                line=~binary_opening(tall > .4, np.ones((2, 2))))                # a fence, a rail or a post, not wider than one cell


def bushes(P, cat, near, L):
    x0, z0 = CORE[:2]
    kinds = [k for k in KINDS if "each" in cat.get(k, ())]
    look = {k: np.array(cat[k]["each"]) for k in kinds}                       # half width, half depth, height
    w, tall = L["w"], L["tall"]
    g = np.random.default_rng(77)
    # where the lidar has one; a single low spot in the grass may as well be a tussock
    k, i = np.where((w > 0) & (w != 3) & (tall > LOW) & (tall < HIGH) & (L["inside"] > 1.0))
    t = tall[k, i] * 1.06
    t = np.where(t > .7, np.clip(t * np.exp(g.normal(0, .24, len(t)) - .02), .42, HIGH), t)      # the lidar sees the mean of a square metre: bushes side by side differ more
    ok = (L["much"][k, i] > .1) | (t > .8) | (g.random(len(k)) < .5)
    ok &= ~(L["line"][k, i] & (t > .95)) & ((w[k, i] != 4) | (t > .9))                # trails stay clear
    ok &= g.random(len(k)) > .75 * L["top"][k, i] * (t < 1.3)
    A = np.column_stack([i, k, t, 0 * t])[ok]
    # what it can't see, under the crowns and beside them; low ones between the others; and the ground of gullies
    k, i = np.where((w > 0) & (w < 4) & (L["inside"] > 1.0))
    q = np.column_stack([i + x0, k + z0]).astype(float)
    n = patches(q, 26, 3, 5)
    u, tr, wd = g.random(len(k)), L["tree"][k, i], w[k, i] == 3
    foot = (wd & (L["inside"][k, i] < 16) | ~wd & (tr < 4.5)) & (n[:, 0] > .52) & (u < .12)
    hollow = ~wd & (L["hollow"][k, i] > .35) & (n[:, 1] > .60) & (u < .10)
    between = (w[k, i] == 2) & (tall[k, i] < LOW) & (n[:, 2] > .55) & (L["top"][k, i] < .5) & (u < .022 + .05 * (L["much"][k, i] > .08))
    v = g.random(len(k))
    for m, lo, hi in ((foot, .5, 2.6), (hollow, .5, 1.9), (between, .42, .95)):
        A = np.concatenate([A, np.column_stack([i[m], k[m], lo + (hi - lo) * v[m] ** 1.6, 0 * v[m] + 1])])
    p = A[:, :2] + [x0, z0] + g.uniform(-.45, .45, (len(A), 2))
    if near:
        m = ((p - near[:2]) ** 2).sum(1) < near[2] ** 2
        A, p = A[m], p[m]
    m = ~P.indoors(p, ground(p))
    A, p = A[m], p[m]
    c = (A[:, 1].astype(int), A[:, 0].astype(int))
    F = np.column_stack([np.ones(len(p)), L["sun"][c], L["hollow"][c], np.clip(1 - L["tree"][c] / 7, 0, 1), np.clip(1 - L["inside"][c] / 7, 0, 1), L["top"][c]])
    W = np.maximum(F @ np.array([LIKES[k] for k in kinds]).T, .02) * np.exp(4.2 * (patches(p, 38, len(kinds), 9) - .5))
    e = .7
    y, yx, yz = ground(p), ground(p + [e, 0]) - ground(p - [e, 0]), ground(p + [0, e]) - ground(p - [0, e])
    S = np.clip(np.nan_to_num(np.column_stack([yx, yz]) / (2 * e)), -.7, .7)
    order = np.argsort(-A[:, 2] + 6 * (A[:, 3] > 0) + g.uniform(-.25, .25, len(A)))       # tall ones first, what I add last
    grid, n = {}, {}
    # most bushes have one or two smaller ones grown into their side, of their own kind where one has the size
    todo = [(m, *p[m], A[m, 2], None) for m in order]
    todo.reverse()
    while todo:
        m, x, z, t, side = todo.pop()
        q = (int(x // 4), int(z // 4))
        r0 = min(1.2, .30 + .33 * t)
        if any((x - b[0]) ** 2 + (z - b[1]) ** 2 < ((.76 * b[2] + .46 * r0) if side is None else (.42 * b[2] + .42 * r0)) ** 2 for a in (-1, 0, 1) for d in (-1, 0, 1) for b in grid.get((q[0] + a, q[1] + d), ())) or not np.isfinite(y[m]) or not P.free((x, z), (.35 if side is None else .12) * r0) or items_ground.name((x, z)) in HARD:
            continue
        key = (round(float(x), 2), round(float(z), 2))
        fit = [[l for l in range(len(look[k])) if cat[k]["scale"][0] <= t / look[k][l, 2] <= cat[k]["scale"][1]] for k in kinds]
        s = np.array([W[m, i] * (1 if side is None or kinds[i].split("_")[0] == side else .04) if f else 0 for i, f in enumerate(fit)])
        if not s.any():
            fit, s = [[int(np.abs(look[k][:, 2] - t).argmin())] for k in kinds], np.array([W[m, i] if k in ("coyote_low", "toyon") and (k == "toyon") == (t > 1.5) else 0 for i, k in enumerate(kinds)])
        i = int(np.searchsorted(np.cumsum(s) / s.sum(), rnd("sk", *key)))
        kind, f = kinds[i], fit[i]
        there = P.seen(kind, (x, z), 7.0)
        f = [l for l in f if l not in there] or f
        l = f[int(rnd("sl", *key) * len(f))]
        lo, hi = cat[kind]["scale"]
        size = float(np.clip(t / look[kind][l, 2], lo, hi))
        r = size * (look[kind][l, 0] + look[kind][l, 1]) / 2
        if L["inside"][c[0][m], c[1][m]] < .62 * r:                              # nothing hangs over a road
            continue
        P.put(kind, np.array([x, z]), float(y[m] if side is None else ground(np.array([[x, z]]))[0]) - .04, 6.28 * rnd("wh", *key), key, "wild", (l + .5) / cat[kind]["looks"], slope=S[m], size=size)
        grid.setdefault(q, []).append((x, z, r))
        P.block((x, z), .5 * r)
        n[kind] = n.get(kind, 0) + 1
        if side is None and t > .7 and kind not in ("dead_brush", "french_broom"):
            u, a = rnd("sn", *key), 6.28 * rnd("sa", *key)
            for q in range(2 if u < .26 else 1 if u < .74 else 0):
                t2 = max(.42, t * (.36 + .42 * rnd("st", q, *key)))
                e, a = .74 * r + .20 * min(1.2, .30 + .33 * t2), a + 1.7 + 1.6 * rnd("sb", q, *key)
                x2, z2 = x + e * np.cos(a), z + e * np.sin(a)
                if 0 <= int(x2 - x0) < w.shape[1] and 0 <= int(z2 - z0) < w.shape[0] and w[int(z2 - z0), int(x2 - x0)] > 0 and not P.indoors((x2, z2), y[m])[0]:
                    todo.append((m, x2, z2, t2, kind.split("_")[0]))
    log("scrub on the hills", n)


def place(P, cat, near=None):
    if not (WORK / "wild.npy").exists():
        return
    L = land()
    w, in_ = L["w"], L["inside"]                                                         # from everything that is tended or paved
    x0, z0 = CORE[:2]
    if "coyote_brush" in cat:
        bushes(P, cat, near, L)
    n = {}
    for c, mix in TUFTS.items():
        m = (w == c) & (in_ > .8) & (in_ < EDGE if c == 3 else True)
        k, i = np.where(m)
        r = np.random.default_rng(c)
        pick = r.random(len(k)) < 1 / ROOM[c]
        p = np.column_stack([i[pick] + x0, k[pick] + z0]) + r.random((pick.sum(), 2)) - .5
        y = ground(p)
        out = ~P.indoors(p, y)
        for (x, z), yy in zip(p[out], y[out]):
            if near and (x - near[0]) ** 2 + (z - near[1]) ** 2 > near[2] ** 2 or items_ground.name((x, z)) in HARD:
                continue
            key = (round(float(x), 2), round(float(z), 2))
            u = rnd("wk", *key)
            for kind, s in mix:
                u -= s
                if u <= 0:
                    break
            if kind in cat and P.free((x, z), .3) and P.put(kind, np.array([x, z]), yy - .03, 6.28 * rnd("wh", *key), key, "wild", None, size=round(.75 + .6 * rnd("ws", *key), 3)):
                P.block((x, z), .3 * cat[kind]["size"][0])
                n[kind] = n.get(kind, 0) + 1
    log("plants on untended ground", n)
