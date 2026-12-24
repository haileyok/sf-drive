"""Stepped walks: where the walk climbs too steeply for a ramp the city laid it as stairs (Kearny Street between Broadway and Vallejo, the
Peter Macchiarini Steps, on both sides of the roadway). From the map's steps lines that lie on the walk: the walk round each line, between
the planes across its ends, is laid as flights of level treads with risers of about 16 cm, each tread as long as the slope gives, falling 1 %
to its nosing, the nosing chamfered; where a tread stands over the walk's old line (at the kerb, at a bed, at the lots) a cheek closes it.

  zones(walk, surface, box) -> [(polygon, a, u)]       the walk taken by each flight, where it starts and which way is up
  build(zones, surface, rng) -> ({name: (V, N, F, C)}, number of treads)
"""
from __future__ import annotations

import os

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from geo import polys, rng_at, triangulate
from tiles import R7

RISE = 0.165            # the riser aimed at
FALL = 0.01             # a tread falls this share to its nosing
NOSE = 0.012            # the nosing's chamfer
HALF = 3.5              # m either side of a steps line that its flight may take


def _ways(box):
    os.environ.setdefault("SF_OUT", str(R7 / "data"))
    os.environ.setdefault("SF_WORK", str(R7 / "work"))
    from ground_osm import load
    area = shapely.box(*box)
    return [g for g, t in load()[0] if t.get("highway") == "steps" and t.get("layer", "0") == "0" and t.get("tunnel", "no") == "no"
            and t.get("bridge", "no") == "no" and g.intersects(area)]


def zones(walk, surface, box):
    """Flights on the walk: [(polygon, a, u)], a a point of the line's lower end, u the way up along it (unit, plan)."""
    out = []
    W = walk.buffer(0.3)
    for g in _ways(box):
        if g.length < 4 or shapely.intersection(g, W).length < 0.3 * g.length:
            continue                                       # stairs of their own (the round has them), not a walk laid in steps
        # (a line that runs half along the roadway, as the east flight of Kearny does in the round, still steps the walk beside it)
        c = np.asarray(g.coords)
        y = surface(c[[0, -1]])
        a, b = (c[0], c[-1]) if y[1] >= y[0] else (c[-1], c[0])
        if abs(y[1] - y[0]) < 3 * RISE:
            continue
        u = (b - a) / np.hypot(*(b - a))
        z = shapely.intersection(walk, g.buffer(HALF, cap_style="flat"))
        for p in polys(z, 1.0):
            if p.distance(g) < 0.5:
                out.append((p, a, u))
    return out


def _strip(a, u, s0, s1, far=50.0):
    n = np.array([-u[1], u[0]])
    return shapely.Polygon([a + u * s0 - n * far, a + u * s1 - n * far, a + u * s1 + n * far, a + u * s0 + n * far])


def _tone(rng):
    k = 1.0 + rng.normal(0, 0.02)
    rgb = np.clip(np.array([1.0, 1.0, 1.0]) * k, 0, 1.25) / 1.25
    return np.array([*np.clip(rgb ** (1 / 2.2) * 255, 0, 255), rng.uniform(0.15, 0.5) * 255]).round().astype(np.uint8)


def build(Z, surface, rng):
    tops, risers, sides = [], [], []
    count = 0
    for p, a, u in Z:
        q = np.concatenate([np.asarray(r.coords) for r in (p.exterior, *p.interiors)])
        ss = (q - a) @ u
        s0, s1 = float(ss.min()), float(ss.max())
        n = np.array([-u[1], u[0]])
        # the walk's old profile along the flight: at each place along it the highest point across it (so that no tread lies under the old
        # line anywhere: at the lots it would leave a slit), only ever rising
        t = np.arange(s0, s1 + 1e-9, 0.05)
        nn_ = (q - a) @ n
        S, Nn = np.meshgrid(t, np.arange(nn_.min(), nn_.max() + 1e-9, 0.2))
        pts = a + S.reshape(-1, 1) * u + Nn.reshape(-1, 1) * n
        inside = shapely.contains_xy(p.buffer(1e-3), pts[:, 0], pts[:, 1])
        h = np.full(len(t), -np.inf)
        np.maximum.at(h, np.rint((S.reshape(-1)[inside] - s0) / 0.05).astype(int).clip(0, len(t) - 1), surface(pts[inside]))
        ok = np.isfinite(h)
        h = np.interp(t, t[ok], h[ok]) if ok.any() else surface(a + np.outer(t, u))
        h = np.maximum.accumulate(h)
        H = h[-1] - h[0]
        m = max(1, int(round(H / RISE)))
        r = H / m
        L = h[0] + r * np.arange(m + 1)
        sig = np.interp(L, h + np.arange(len(h)) * 1e-9, t)
        sig[0], sig[-1] = s0, s1
        for k in range(1, m + 1):
            lo, hi = sig[k - 1], sig[k]
            if hi - lo < 0.05:
                continue
            col = _tone(rng_at(52, a + u * lo))                     # each tread its own tone, from where it lies

            def yk(s, k=k, lo=lo, hi=hi):
                return L[k] - FALL * (hi - s) - np.maximum(0.0, NOSE - (s - lo))
            for piece in (_strip(a, u, lo, lo + NOSE), _strip(a, u, lo + NOSE, hi)):
                for g in polys(shapely.intersection(p, piece), 1e-6):
                    g = orient(g)
                    V2, F = triangulate(g)
                    if not len(F):
                        continue
                    tops.append((V2, yk((V2 - a) @ u), F, col))
                    # cheeks: where the tread stands over the walk's old line, on the flight's edge
                    for ring in (g.exterior, *g.interiors):
                        c = np.asarray(ring.coords)
                        for v, w in zip(c[:-1], c[1:]):
                            sv, sw = (v - a) @ u, (w - a) @ u
                            if abs(sv - sw) < 1e-6 and min(abs(sv - lo), abs(sv - hi), abs(sv - lo - NOSE)) < 1e-6:
                                continue                       # on a riser's line or the chamfer's: no cheek
                            if shapely.distance(p.boundary, shapely.Point((v + w) / 2)) > 1e-6:
                                continue
                            yt = yk(np.array([sv, sw]))
                            yb = surface(np.array([v, w]))
                            if (yt - yb).max() < 0.002:
                                continue
                            sides.append((v, w, yt, np.minimum(yb, yt), col, None))
            # the riser under this tread's nosing, across the flight, facing down it
            cut = shapely.intersection(p, shapely.LineString([a + u * lo - n * 50, a + u * lo + n * 50]))
            for seg in shapely.get_parts(cut):
                if seg.geom_type != "LineString" or seg.length < 1e-3:
                    continue
                e = np.asarray(seg.coords)[[0, -1]]
                top = np.full(2, L[k] - FALL * (hi - lo) - NOSE)
                bot = surface(e) if k == 1 else np.full(2, L[k - 1])
                risers.append((e[0], e[1], top, np.minimum(bot, top), col, -u))
            count += 1
    out = {}
    Vs, Ns, Fs, Cs, nv = [], [], [], [], 0
    for V2, y, F, col in tops:
        V = np.column_stack([V2[:, 0], y, V2[:, 1]])
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        nn = np.cross(C - A, B - A)
        nn[nn[:, 1] < 0] *= -1
        N = np.zeros_like(V)
        for j in range(3):
            np.add.at(N, F[:, j], nn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        Vs.append(V); Ns.append(N); Fs.append(F + nv); Cs.append(np.tile(col, (len(V), 1))); nv += len(V)
    if Vs:
        out["step"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(Cs))

    def quads(items, name):
        Vs, Ns, Fs, Cs, nv = [], [], [], [], 0
        for e0, e1, yt, yb, col, facing in items:
            P = np.array([[e0[0], yt[0], e0[1]], [e1[0], yt[1], e1[1]], [e1[0], yb[1], e1[1]], [e0[0], yb[0], e0[1]]])
            d = e1 - e0
            nrm = np.array([d[1], 0.0, -d[0]]) / max(np.hypot(*d), 1e-9)
            if facing is not None and nrm[[0, 2]] @ facing < 0:
                nrm = -nrm
            Vs.append(P); Ns.append(np.tile(nrm, (4, 1))); Fs.append(np.array([[0, 1, 2], [0, 2, 3]]) + nv); Cs.append(np.tile(col, (4, 1))); nv += 4
        if Vs:
            out[name] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(Cs))
    # a cheek's normal: out of the flight (the rings run anticlockwise round the tread, holes clockwise: (dz, -dx) points out)
    quads(risers, "step riser")
    quads(sides, "step side")
    return out, count
