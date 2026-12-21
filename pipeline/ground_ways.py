"""Where a public stair goes through a wall beside the sidewalk: the wall has an opening there, the front yard too, the ground in it comes down to the
sidewalk no steeper than stairs are, and what stands higher on both sides is held by cheek walls (ground_drops.py builds them with its own).

  ways() -> [dict(line=(n, 2) from the wall into the lot, half=its half width, y=height of the paving there, end=metres of it that are stairs, up)]
"""
from __future__ import annotations

import pickle

import numpy as np
import shapely

from common import WORK
from heightfield import X0, Z0

CURB_H, STEEP, FIRST = 0.15, 0.62, 0.12      # rise per metre of a stair, and what its first step may be higher
FAR = 9.0                                    # metres behind the wall that are looked at


def _at(H, p):
    from ground_yards import bil

    return bil(H, np.asarray(p, float))


def _on(L, s):
    """Points at the metres s along a line, straight on beyond its ends."""
    c = shapely.get_coordinates(L)
    s = np.atleast_1d(np.asarray(s, float))
    p = shapely.get_coordinates(shapely.line_interpolate_point(L, np.clip(s, 0, L.length)))
    a, b = c[1] - c[0], c[-1] - c[-2]
    p = p + (a / np.hypot(*a)) * np.minimum(s, 0)[:, None]
    return p + (b / np.hypot(*b)) * np.maximum(s - L.length, 0)[:, None]


def ways(street, log=print):
    import ground_extras as gx

    R = pickle.load(open(WORK / "ground_walls.pkl", "rb"))
    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    paved = lambda p: (lambda c: (c >= 1) & (c <= 3))(cls[np.rint(p[:, 1] - Z0).astype(int), np.rint(p[:, 0] - X0).astype(int)])
    tree = shapely.STRtree([shapely.LineString(r["p"]) for r in R])
    out = []
    for g, t in gx.lines():
        half, got = gx.width(t) / 2 + 0.2, {}
        for k in tree.query(g, predicate="intersects"):
            r = R[k]
            q = shapely.get_coordinates(tree.geometries[k].intersection(g))[0]
            s = shapely.line_locate_point(tree.geometries[k], shapely.Point(q))
            if np.interp(s, r["s"] - r["s"][0], np.abs(r["back"] - r["foot"])) < 0.25:
                continue
            a = float(shapely.line_locate_point(g, shapely.Point(q)))
            side = paved(_on(g, [a - 0.6, a - 1.2, a + 0.6, a + 1.2]))
            if side[:2].any() == side[2:].any():             # a wall between two terraces
                got.setdefault(0, (a, r))
                continue
            d = 1 if side[:2].any() else -1
            if d not in got or (a - got[d][0]) * d < 0:
                got[d] = (a, r)
        # where the line begins right at the wall the way goes on out to the sidewalk
        ends = [1.2 if any(e < 1.5 for e in l) else 0.0 for l in ([a for a, _ in got.values()], [g.length - a for a, _ in got.values()])]
        way = shapely.LineString(_on(g, np.unique([-ends[0], *shapely.line_locate_point(g, shapely.points(shapely.get_coordinates(g))), g.length + ends[1]]))) if got else g
        for d, (a, r) in got.items():
            w = dict(g=way, half=half, line=None, corridor=way.buffer(half, cap_style="flat"))
            if d:
                s = np.arange(0, FAR + 0.1, 0.25)
                w |= dict(line=_on(g, a + d * s), s=s, end=(g.length - a) if d > 0 else a, up=bool(r["up"]), y=float(_at(street, _on(g, [a - 0.5 * d]))[0]) + CURB_H)
            out.append(w)
    log(f"public stairs through walls beside the sidewalk: {len({id(w["g"]) for w in out})}, {sum(w['line'] is not None for w in out)} openings")
    return out


def yards(W):
    """The parts of front yards that lie on the way: ordinary ground."""
    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    F = [f[2] for f in S["faces"] if f[5] <= -10]
    t = shapely.STRtree(F)
    out = []
    for c in {w["corridor"].wkb: w["corridor"] for w in W}.values():
        for k in t.query(c, predicate="intersects"):
            out += [q for q in shapely.get_parts(shapely.set_precision(F[k].intersection(c), 0.001)) if q.geom_type == "Polygon" and q.area > 0.01]
    return out


def _across(w, l):
    """Whether a wall that ends on the way, before its middle, stands across it and not along it."""
    q = l.intersection(w["corridor"])
    if q.length < 0.15:
        return False
    c = shapely.get_coordinates(q)
    d = c[-1] - c[0]
    a = float(w["g"].project(q.centroid))
    e = np.diff(shapely.get_coordinates([w["g"].interpolate(max(a - 0.3, 0)), w["g"].interpolate(min(a + 0.3, w["g"].length))]), axis=0)[0]
    return abs(d @ e) < 0.75 * np.hypot(*d) * np.hypot(*e)


def clip(runs, W):
    """The wall's pieces without what stands on the way."""
    C = list({w["corridor"].wkb: w for w in W}.values())
    t, new, m = shapely.STRtree([w["corridor"] for w in C]), [], 0.0
    for r in runs:
        l = shapely.LineString(r["p"])
        hit = [C[k] for k in t.query(l, predicate="intersects") if C[k]["g"].intersects(l) or _across(C[k], l)]
        if not hit:
            new.append(r)
            continue
        for q in shapely.get_parts(l.difference(shapely.union_all([w["corridor"] for w in hit]))):
            if q.is_empty:
                continue
            a, b = sorted(shapely.line_locate_point(l, shapely.points(shapely.get_coordinates(q)[[0, -1]])))
            if b - a < 0.4:
                continue
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r["p"], axis=0).T))])
            v = np.r_[a, s[(s > a + 0.02) & (s < b - 0.02)], b]
            f = lambda y: np.interp(v, s, y) if y.ndim == 1 else np.column_stack([np.interp(v, s, y[:, k]) for k in range(y.shape[1])])
            new.append({**r, **{k: f(np.asarray(r[k], float)) for k in ("p", "off", "foot", "back", "top", "s")}})
            m += b - a
        m -= l.length
    return new, -m


def bounds(w, p):
    """Lowest and highest ground that is still a stair at the points p on the way."""
    s = w["s"][np.hypot(*(p[:, None] - w["line"][None]).transpose(2, 0, 1)).argmin(1)]
    return w["y"] - FIRST - STEEP * s, w["y"] + FIRST + STEEP * s


def cheeks(W, D):
    """Walls on both sides of the ways that cut into higher ground, for ground_drops.heights: from the wall by the sidewalk, or from the front yard's
    back, as far as the stair goes straight on. D: the other walls."""
    Y = yards(W)
    ty = shapely.STRtree(Y) if Y else None
    H = shapely.STRtree(list({g.wkb: g for a, _ in pickle.load(open(WORK / "ground_houses.pkl", "rb")).values() for g in a}.values()))
    other = shapely.STRtree([shapely.LineString([w["a"], w["b"]]) for w in D])
    out = []
    for i, w in enumerate(W):
        if w["line"] is None or not w["up"]:
            continue
        c, s = w["line"], w["s"]
        d = np.diff(c, axis=0)
        d /= np.hypot(*d.T)[:, None]
        for side in (1, -1):
            n = np.column_stack([-d[:, 1], d[:, 0]]) * side
            q = c[:-1] + n * (w["half"])
            k0 = 0
            if ty is not None:
                a, _ = ty.query(shapely.points(q - n * 0.05), predicate="intersects")
                k0 = int(a.max()) + 1 if len(a) else 0
            if k0 >= len(q) - 8:
                continue
            k1 = k0
            while k1 + 1 < len(q) and s[k1 + 1] < min(w["end"], 7.5) and d[k1 + 1] @ d[k0] > 0.985:
                k1 += 1
            a, b = q[k0], q[k1]
            if np.hypot(*(b - a)) < 2:
                continue
            l = shapely.LineString([a + (b - a) * 0.03, b])
            if len(H.query(l, predicate="intersects")):
                continue
            x = other.query(l, predicate="intersects")
            if len(x):
                b = a + (b - a) * (min(l.project(l.intersection(other.geometries[k]).centroid) for k in x) / l.length) * 0.97
                if np.hypot(*(b - a)) < 2:
                    continue
            a, b, tied = (a, b, (True, False)) if side > 0 else (b, a, (False, True))
            out.append(dict(a=a, b=b, off=0.0, J=1.0, sure=1.0, line=-1, kind="stair", share=1.0, w=0.0, cost=0.0, sL=0.0, sU=0.0, len=float(np.hypot(*(b - a))), rank=1.0, tied=tied, way=i))
    return out


def lower(lot, W, D, log=print):
    """The lots' field on the ways between the bounds of a stair."""
    has = {w["way"] for w in D if "way" in w}
    new, n = lot.copy(), 0
    for i, w in enumerate(W):
        if w["line"] is None:
            continue
        r = w["half"] + (0.1 if i in has else 0.7)
        q = w["line"]
        g = shapely.LineString([q[0] + (q[0] - q[1]) / np.hypot(*(q[0] - q[1])) * 1.2, *q]).buffer(r, cap_style="flat")
        x0, z0, x1, z1 = g.bounds
        X, Z = np.meshgrid(np.arange(np.floor(x0), np.ceil(x1) + 1), np.arange(np.floor(z0), np.ceil(z1) + 1))
        m = shapely.contains_xy(g, X, Z)
        p = np.column_stack([X[m], Z[m]])
        if not len(p):
            continue
        k, j = (p[:, 1] - Z0).astype(int), (p[:, 0] - X0).astype(int)
        # also under the paving: the lots' field goes on there, and the first metre behind the wall lies between both
        if len(p):
            lo, hi = bounds(w, p)
            new[k, j] = np.clip(new[k, j] + CURB_H, lo, hi) - CURB_H
            n += int((np.abs(new[k, j] - lot[k, j]) > 0.05).sum())
    log(f"{n} m2 of them moved to the height of a stair, {len(has)} openings with cheek walls")
    return new
