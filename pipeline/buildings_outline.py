"""Clean building outlines: straight walls on lot lines, right angles, no raster stairs, no bays (the facades add those)."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


class LotLines:
    """Edges of the parcels, to which walls snap. Street lines (no other parcel behind them) are marked."""

    def __init__(self, parcel_polys):
        a, b = [], []
        for g in parcel_polys:
            for q in shapely.get_parts(shapely.simplify(g, 0.08)):
                if q.geom_type != "Polygon":
                    continue
                p = np.asarray(orient(q, 1).exterior.coords)
                a.append(p[:-1])
                b.append(p[1:])
        a, b = np.concatenate(a), np.concatenate(b)
        ln = np.hypot(*(b - a).T)
        k = ln > 2.5
        self.a, self.b = a[k], b[k]
        self.d = (self.b - self.a) / ln[k][:, None]
        self.n = np.column_stack([self.d[:, 1], -self.d[:, 0]])  # out of the lot
        self.tree = shapely.STRtree(shapely.linestrings(np.stack([self.a, self.b], 1)))
        lots = shapely.STRtree(parcel_polys)
        mid = (self.a + self.b) / 2 + self.n * 0.6
        r, _ = lots.query(shapely.points(mid), predicate="intersects")
        self.street = np.ones(len(self.a), bool)
        self.street[r] = False


def axis_of(pts, lens=None):
    """Main direction (radians, modulo a quarter turn) of the edges, weighted by length."""
    d = np.roll(pts, -1, 0) - pts
    ln = np.hypot(*d.T)
    ang = np.arctan2(d[:, 1], d[:, 0]) % (np.pi / 2)
    best = ang[np.argmax([(ln * (np.abs((ang - x + np.pi / 4) % (np.pi / 2) - np.pi / 4) < 0.07)).sum() for x in ang])]
    dv = (ang - best + np.pi / 4) % (np.pi / 2) - np.pi / 4
    k = np.abs(dv) < 0.07
    return float(best + np.average(dv[k], weights=ln[k] ** 2))


def _out(e, ccw):
    """Outward normal of an edge record."""
    return np.array([e[1][1], -e[1][0]]) * ccw


def _inter(p, d, q, e):
    """Intersection of the lines p + t d and q + s e."""
    den = d[0] * e[1] - d[1] * e[0]
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


def clean_ring(pts, lots: LotLines | None, jog=0.7, short=0.8, bay=1.9):
    """pts: open ring. Returns the cleaned open ring, or None when it falls apart."""
    th = axis_of(pts)
    ax = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    nxt = np.roll(pts, -1, 0)
    ccw = np.sign(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))
    E = []  # [point on line, unit direction, length, tag, vertex at the start, is a front]
    for a, b in zip(pts, nxt):
        ln = float(np.hypot(*(b - a)))
        if ln < 1e-3:
            continue
        d = (b - a) / ln
        c = ax @ d
        for k in (0, 1):
            if abs(c[k]) > np.cos(0.2 if ln > 6 else 0.4):
                d = ax[k] * np.sign(c[k])
        E.append([(a + b) / 2, d, ln, None, a.copy(), False])
    if len(E) < 4:
        return None
    if lots is not None:
        mids = shapely.points([e[0] for e in E])
        # fronts: walls that look at a street line of their lot within a front yard's depth
        rays = shapely.linestrings([[e[0] - 2 * _out(e, ccw), e[0] + 9 * _out(e, ccw)] for e in E])
        i, j = lots.tree.query(rays, predicate="intersects")
        for a, b in zip(i, j):
            if lots.street[b] and lots.n[b] @ _out(E[a], ccw) > 0.9:
                E[a][5] = True
        i, j = lots.tree.query(shapely.buffer(mids, bay + 0.3), predicate="intersects")
        for k, e in enumerate(E):
            js = j[i == k]
            if not len(js) or e[2] < 0.9:
                continue
            n = _out(e, ccw)
            par = np.abs(lots.d[js] @ e[1]) > np.cos(0.10)
            js = js[par]
            if not len(js):
                continue
            off = (lots.a[js] - e[0]) @ n
            t = (e[0] - lots.a[js])
            along = np.einsum("ij,ij->i", t, lots.d[js])
            L = np.hypot(*(lots.b[js] - lots.a[js]).T)
            facing = lots.street[js] & (lots.n[js] @ n > 0.9)
            ok = (along > -2) & (along < L + 2) & (np.where(facing, (off > -bay) & (off < 0.7), np.abs(off) < 0.85))
            if ok.any():
                js, off = js[ok], off[ok]
                m = js[np.argmin(np.abs(off) - 0.5 * lots.street[js])]
                d = lots.d[m] * np.sign(lots.d[m] @ e[1])
                e[0], e[1], e[3] = lots.a[m] + d * ((e[0] - lots.a[m]) @ d), d, ("lot", round(float(lots.a[m] @ [-d[1], d[0]]), 1))
    # merge and drop until stable
    for _ in range(200):
        n = len(E)
        if n < 4:
            return None
        hit = False
        for k in range(n):
            e, f = E[k], E[(k + 1) % n]
            cr = e[1][0] * f[1][1] - e[1][1] * f[1][0]
            if abs(cr) < 0.09 and e[1] @ f[1] > 0:
                off = abs((f[0] - e[0]) @ [-e[1][1], e[1][0]])
                same = e[3] is not None and e[3] == f[3]
                if same or off < 0.35:
                    big, sm = (e, f) if (e[3] is not None, e[2]) >= (f[3] is not None, f[2]) else (f, e)
                    L = e[2] + f[2]
                    p = big[0]
                    if e[3] is None and f[3] is None:
                        p = (e[0] * e[2] + f[0] * f[2]) / L
                    E[k] = [p, big[1], L, big[3], e[4], e[5] or f[5]]
                    del E[(k + 1) % n]
                    hit = True
                    break
        if hit:
            continue
        # bays: a run of short edges that leaves a wall and comes back to the same line
        for k in range(n):
            e = E[k]
            run, dev = 0.0, 0.0
            nrm = _out(e, ccw)
            for m in range(1, min(8, n - 2)):
                f = E[(k + m) % n]
                if m > 1 and f[1] @ e[1] > 0.99 and abs((f[0] - e[0]) @ nrm) < 0.4:
                    out_dev = max(((E[(k + q) % n][4] - e[0]) @ nrm for q in range(2, m + 1)), default=0.0)
                    in_dev = min(((E[(k + q) % n][4] - e[0]) @ nrm for q in range(2, m + 1)), default=0.0)
                    if run < 6.5 and out_dev < 1.7 and in_dev > -0.8:
                        for r in sorted(((k + q) % n for q in range(1, m)), reverse=True):
                            del E[r]
                        hit = True
                    break
                run += f[2]
                if run > 6.5:
                    break
            if hit:
                break
        if hit:
            continue
        # short edges between two parallel walls are bays, steps or notches
        order = sorted(range(n), key=lambda k: E[k][2])
        for k in order:
            e, p, f = E[k], E[k - 1], E[(k + 1) % n]
            if e[2] > bay + 0.4:
                break
            par = abs(p[1][0] * f[1][1] - p[1][1] * f[1][0]) < 0.12
            if par and p[1] @ f[1] > 0:
                off = abs((f[0] - p[0]) @ [-p[1][1], p[1][0]])
                same = p[3] is not None and p[3] == f[3]
                if same or off < 0.35 or (off < jog and min(p[2], f[2]) < 3.5) or (off < 1.3 and p[5] and f[5]):
                    del E[k]
                    hit = True
                    break
            elif par and e[2] < short:  # tip of a thin spike: the two walls run in opposite directions
                rm = sorted({k, (k + 1) % n if f[2] < p[2] else (k - 1) % n}, reverse=True)
                for r in rm:
                    del E[r]
                hit = True
                break
            elif not par and e[2] < short and e[3] is None:
                del E[k]
                hit = True
                break
        if not hit:
            break
    # walls of the same front that differ by less than a bay go to the longer one's line
    n = len(E)
    out = []
    for k in range(n):
        e, f = E[k - 1], E[k]
        cr = e[1][0] * f[1][1] - e[1][1] * f[1][0]
        if abs(cr) > 0.3:
            x = _inter(e[0], e[1], f[0], f[1])
            if np.hypot(*(x - f[4])) < 4.0:
                out.append(x)
                continue
        out.append(e[0] + e[1] * ((f[4] - e[0]) @ e[1]))
        out.append(f[0] + f[1] * ((f[4] - f[0]) @ f[1]))
    out = np.array(out)
    keep = np.hypot(*(out - np.roll(out, 1, 0)).T) > 0.05
    out = out[keep]
    # collinear points
    for _ in range(3):
        if len(out) < 4:
            return None
        a, b = out - np.roll(out, 1, 0), np.roll(out, -1, 0) - out
        cr = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-9)
        out = out[cr > 0.004]
    return out if len(out) >= 3 else None


def trim_overhang(poly, land, deep=2.6):
    """Cut off what hangs over the lot line (bays, cornices, awnings); keep real projections deeper than `deep`."""
    over = poly.difference(land)
    if over.is_empty:
        return poly
    cut = [q for q in shapely.get_parts(over) if q.geom_type == "Polygon" and q.buffer(-deep / 2).is_empty]
    if not cut:
        return poly
    g = poly.difference(shapely.union_all(cut).buffer(0.01, join_style="mitre"))
    g = max((q for q in shapely.get_parts(g) if q.geom_type == "Polygon"), key=lambda q: q.area, default=poly)
    return g if g.area > 0.6 * poly.area else poly


def clean(poly, lots, land=None, min_iou=0.8):
    """Cleaned outline of a simplified footprint; the input itself (without tiny holes) when cleaning fails."""
    if land is not None:
        poly = trim_overhang(poly, land)
    # thin notches and spikes
    g = poly.buffer(0.35, join_style="mitre").buffer(-0.7, join_style="mitre").buffer(0.35, join_style="mitre")
    g = max((q for q in shapely.get_parts(g) if q.geom_type == "Polygon"), key=lambda q: q.area, default=poly)
    if g.area > 0.85 * poly.area:
        poly = g
    holes = [h for h in poly.interiors if Polygon(h).area > 5]
    base = Polygon(poly.exterior, holes)
    r = clean_ring(np.asarray(orient(Polygon(poly.exterior), 1).exterior.coords)[:-1], lots)
    if r is None:
        return orient(base, 1), False
    g = Polygon(r)
    if not g.is_valid:
        g = shapely.make_valid(g)
        g = max((q for q in shapely.get_parts(g) if q.geom_type == "Polygon"), key=lambda q: q.area, default=None)
        if g is None:
            return orient(base, 1), False
    for h in holes:
        hr = clean_ring(np.asarray(orient(Polygon(h), 1).exterior.coords)[:-1], None)
        hp = Polygon(hr) if hr is not None else Polygon(h)
        if hp.is_valid and hp.area > 4:
            g = g.difference(hp)
    if g.geom_type != "Polygon":
        g = max(shapely.get_parts(g), key=lambda q: q.area)
    i = g.intersection(base).area
    if i / max(g.area + base.area - i, 1e-6) < min_iou:
        return orient(base, 1), False
    return orient(g, 1), True
