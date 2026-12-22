"""Patches and utility cuts in the asphalt as crews leave them (build.py), from roadwear.py's outlines, which are drawn by ruler:

- fewer of them (a few to a block), most of the long ones gone, the small ones (0.5 to 2 m) kept more often;
- a few utility trenches, narrow strips cut across a lane from the gutter, some across the whole street;
- each outline cut again as a saw leaves it: roughly straight, with small steps where the cut was begun anew, a slight wander, corners broken
  out (the patch then bulges into the hole) or crumbled away;
- each its own seam along the cut: a band of poured sealer, a joint that has opened again or a rim crumbled to pieces, drawn by the ground
  program's tar strips (their codes 0, 1 and 2), some saw cuts running on past a corner as a thin open kerf;
- its tone by age, neutral to warm: new ones nearly black, old ones hardly different from the road, most within a quarter of it.

  thin(cuts, rng) -> cuts                          the outlines kept, (polygon, tone 0 new .. 7 as old as the road)
  trenches(kerbs, road, avoid, paint, gutters, rng) -> cuts
                                                   strips across lanes, in the road, off `avoid`, ending short of paint, out of gutters
  rough(p, rng) -> polygon                         an outline cut again
  tint(tone, rng) -> (rgb 0..1, new)               its colour (linear) and whether it is new enough for the fresher asphalt
  seam(p, rgb, rng, new) -> (T, A) or None         flat triangles (m, 3, 2) and their attributes (m, 3, 5): uv for the tar program, rgb
"""
from __future__ import annotations

import math

import numpy as np
import shapely

LONG = 10.0                 # m: outlines longer than this are mostly dropped
KEEP = 0.45                 # the share kept of the others; of the small ones (under SMALL m2) more, of the long ones less
KEEP_SMALL, KEEP_LONG, SMALL = 0.65, 0.18, 2.5
STEP = (0.012, 0.022)       # m: spread and largest of the step where a saw cut was begun anew
RUN = (0.5, 1.8)            # m: how long a cut runs before the next step
CORNER = 0.6                # share of the corners broken
OVERCUT = 0.35              # share of the corners a cut runs past


def thin(cuts, rng):
    keep = []
    for p, tone in cuts:
        r = p.minimum_rotated_rectangle
        c = np.asarray(r.exterior.coords)
        long = max(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1]))
        share = KEEP_LONG if long > LONG else KEEP_SMALL if p.area < SMALL else KEEP
        if rng.random() < share:
            keep.append((p, tone))
    return keep


def trenches(kerbs, road, avoid, paint, gutters, rng, every=260.0):
    """Utility cuts across the street: from the gutter's edge to the middle of the street or across it, 0.45 to 0.9 m wide; one every
    `every` m of kerb or so, none where the street is narrower than 5 m or wider than 22 m (crossings), nor on `avoid`; a cut stops short
    of the first paint it meets (the lines are not cut through) and leaves the gutters' concrete as it is."""
    out = []
    shapely.prepare(road)
    stop = paint.buffer(0.12).union(gutters.buffer(0.02))
    for k in kerbs:
        F = np.asarray(k["foot"], float)
        if len(F) < 2:
            continue
        seg = np.linalg.norm(np.diff(F, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 25.0:
            continue
        at = rng.uniform(5.0, every)
        while at < s[-1] - 5.0:
            i = min(np.searchsorted(s, at) - 1, len(seg) - 1)
            i = max(i, 0)
            t = (F[i + 1] - F[i]) / max(seg[i], 1e-9)
            p = F[i] + t * (at - s[i])
            at += rng.uniform(0.6, 1.4) * every
            n = np.array([t[1], -t[0]])
            if not road.contains(shapely.Point(p + n * 0.6)):
                n = -n
                if not road.contains(shapely.Point(p + n * 0.6)):
                    continue
            d = 0.6
            while d < 26.0 and road.contains(shapely.Point(p + n * (d + 0.25))):
                d += 0.25
            if d < 5.0 or d > 22.0:
                continue
            a = math.radians(rng.normal(0.0, 3.0))                     # not quite square to the kerb
            u = np.array([n[0] * math.cos(a) - n[1] * math.sin(a), n[0] * math.sin(a) + n[1] * math.cos(a)])
            w = rng.uniform(0.45, 0.9)
            far = d - 0.3 if rng.random() < 0.35 else d * rng.uniform(0.42, 0.55)
            v = np.array([-u[1], u[0]]) * w / 2
            q = shapely.Polygon([p + u * 0.1 - v, p + u * far - v, p + u * far + v, p + u * 0.1 + v]).intersection(road).difference(stop)
            if q.is_empty or q.intersects(avoid):
                continue
            q = [g for g in shapely.get_parts(q) if g.geom_type == "Polygon" and g.distance(shapely.Point(p)) < 0.6]
            if not q or q[0].area < 0.6:
                continue
            q = q[0]
            out.append((q, float(rng.choice([0.0, 1.0, 2.0, 3.0, 5.0], p=[0.25, 0.2, 0.25, 0.2, 0.1]))))
            avoid = avoid.union(q.buffer(3.0))
    return out


def _main(p):
    """The outline's corners: what is left after the ruler's small bends are taken out."""
    q = p.simplify(0.03)
    return q if q.geom_type == "Polygon" and not q.is_empty and q.is_valid else p


def rough(p, rng):
    q = shapely.orient_polygons(_main(p), exterior_cw=False)
    c = np.asarray(q.exterior.coords)[:-1]
    if len(c) < 3:
        return p
    pts = []
    for i in range(len(c)):
        a, b, z = c[i - 1], c[i], c[(i + 1) % len(c)]
        ab, bz = b - a, z - b
        la, lz = np.linalg.norm(ab), np.linalg.norm(bz)
        if la < 1e-6 or lz < 1e-6:
            continue
        # the corner at b: broken out (the patch bulges into it), crumbled away, or as cut
        e = min(la, lz) * 0.3
        if rng.random() < CORNER and e > 0.05:
            r1, r2 = rng.uniform(0.03, min(0.14, e)), rng.uniform(0.03, min(0.14, e))
            pin, pout = b - ab / la * r1, b + bz / lz * r2
            out = np.array([ab[1] / la + bz[1] / lz, -(ab[0] / la + bz[0] / lz)])      # outward for a ring that turns left
            out /= max(np.linalg.norm(out), 1e-9)
            mid = (pin + pout) / 2 + (b - (pin + pout) / 2) * rng.uniform(0.0, 0.6) + out * (rng.uniform(0.02, 0.07) if rng.random() < 0.5 else 0.0)
            pts += [pin, mid + rng.normal(0, 0.01, 2), pout]
        else:
            pts.append(b)
        # the edge from b to z: cut in runs, each a little off the line, a small step between them
        nz = np.array([bz[1], -bz[0]]) / lz
        s, o = 0.0, 0.0
        while True:
            s += rng.uniform(*RUN)
            if s > lz - 0.3:
                break
            o2 = float(np.clip(rng.normal(0.0, STEP[0]), -STEP[1], STEP[1]))
            pts += [b + bz / lz * s + nz * (o + rng.normal(0, 0.003)), b + bz / lz * (s + rng.uniform(0.004, 0.02)) + nz * o2]
            o = o2
    g = shapely.make_valid(shapely.Polygon(pts))
    parts = [h for h in shapely.get_parts(g) if h.geom_type == "Polygon" and h.area > 1e-4]
    if not parts:
        return p
    r = max(parts, key=lambda h: h.area)
    return r if r.area > 0.6 * p.area else p


def tint(tone, rng):
    """Linear rgb by age, and whether it is new: the fresh ones nearly black, the old ones close to the road (most within 25 %)."""
    if tone < 0.5:
        g = rng.uniform(0.52, 0.62)
    elif tone < 1.5:
        g = rng.uniform(0.66, 0.76)
    else:
        g = 0.77 + 0.23 * min(tone - 2.0, 5.0) / 5.0 + rng.normal(0, 0.025)
    g = float(np.clip(g, 0.45, 1.03))
    warm = rng.uniform(0.0, 0.035) + (0.03 if tone < 1.5 else 0.0)      # fresh binder is browner than the scan it is laid from
    return np.array([g, g * (1 - warm * 0.4), g * (1 - warm)]), tone < 1.5


def _strip(path, hw, code, rgb, closed):
    """Two half strips (inner with the patch's colour, outer with the road's) along `path`, the tar program's uv: metres along, -1..1
    across + 4 code. Triangles (m, 3, 2) and attributes (m, 3, 5): uv, rgb."""
    P = np.asarray(path, float)
    if closed:
        P = np.vstack([P, P[:1]])
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    ok = L > 1e-4
    if ok.sum() < 1:
        return None
    P = np.vstack([P[:1], P[1:][ok]])
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    nrm = np.column_stack([d[:, 1], -d[:, 0]]) / L[:, None]          # to the right of the way: out of a ring that turns left
    if closed:
        prev = np.roll(nrm, 1, axis=0)
        m = prev + nrm
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        k = 1.0 / np.clip(np.sum(m * nrm, axis=1), 0.5, 1.0)
        N = np.vstack([m * k[:, None], (m * k[:, None])[:1]])
    else:
        m = np.vstack([nrm[:1], nrm[:-1] + nrm[1:], nrm[-1:]])
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        k = 1.0 / np.clip(np.sum(m * np.vstack([nrm, nrm[-1:]]), axis=1), 0.5, 1.0)
        N = m * k[:, None]
    s = np.concatenate([[0.0], np.cumsum(L)])
    T, A = [], []
    road = np.array([1.0, 1.0, 1.0])
    for lo, hi, ca, cb in ((-1.0, 0.0, rgb, rgb), (0.0, 1.0, road, road)):
        for i in range(len(P) - 1):
            a0, a1 = P[i] + N[i] * hw * lo, P[i] + N[i] * hw * hi
            b0, b1 = P[i + 1] + N[i + 1] * hw * lo, P[i + 1] + N[i + 1] * hw * hi
            att = lambda sv, v, c: [sv, v + 4 * code, *c]                           # noqa: E731
            T += [[a0, b0, b1], [a0, b1, a1]]
            A += [[att(s[i], lo, ca), att(s[i + 1], lo, ca), att(s[i + 1], hi, cb)], [att(s[i], lo, ca), att(s[i + 1], hi, cb), att(s[i], hi, cb)]]
    return np.asarray(T), np.asarray(A)


def seam(p, rgb, rng, new=False):
    """The seam along a patch's cut, as tar strips: poured sealer (most), an opened joint, a rim crumbled to pieces (the old ones); a few new
    ones none yet. Some cuts run on past a corner: an open kerf, a thin dark line (sealed, so short a band reads pale in sun)."""
    q = shapely.orient_polygons(_main(p), exterior_cw=False)
    c = np.asarray(q.exterior.coords)[:-1]
    if len(c) < 3:
        return None
    x = rng.random()
    if new and x < 0.3:
        return None
    if new or x < 0.6:
        code, hw = 0, rng.uniform(0.028, 0.05)
    elif x < 0.75:
        code, hw = 1, rng.uniform(0.02, 0.03)
    else:
        code, hw = 2, rng.uniform(0.06, 0.1)
    parts = [_strip(c, hw, code, rgb, True)]
    for i in range(len(c)):
        if rng.random() < OVERCUT:
            a, b = c[i - 1], c[i]
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            parts.append(_strip([b + u * 0.01, b + u * rng.uniform(0.05, 0.2)], rng.uniform(0.01, 0.014), 1, np.ones(3), False))
    parts = [t for t in parts if t is not None]
    if not parts:
        return None
    return np.concatenate([t[0] for t in parts]), np.concatenate([t[1] for t in parts])
