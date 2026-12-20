"""Classify the walls of the building parts: street, side, party, rear; ground height, curb distance, and where a wall is hidden."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from heightfield import H

REACH = 16.0      # a wall within this distance of a curb, with nothing in between, is a street front
PARTY_GAP = 0.55  # neighbours closer than this share a party wall
SLIT = 0.05       # a wall is left out only where the neighbour is closer than this: one can look into a wider gap, and through the house
STEP = 0.7        # spacing of the probes along a wall


def edge_arrays(ring):
    a = np.asarray(ring, float)
    b = np.roll(a, -1, 0)
    d = b - a
    ln = np.hypot(d[:, 0], d[:, 1])
    return a, b, ln, np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(ln, 1e-9)[:, None]


class Surroundings:
    """Everything a wall can face: all building parts with their heights, and the curbs."""

    def __init__(self, recs, curb_lines):
        self.parts, self.top, self.rec, self.up = [], [], [], []
        for k, r in enumerate(recs):
            for p in r["parts"]:
                self.parts.append(p["poly"])
                self.top.append(p["y1"])
                self.rec.append(k)
                self.up.append(bool(r.get("canopy")) or p.get("y0", -99) > r["ground"] + 2.5)  # hangs in the air: hides nothing
        self.parts, self.top, self.rec = np.array(self.parts, object), np.array(self.top), np.array(self.rec)
        self.up = np.array(self.up)
        self.tree = shapely.STRtree(self.parts)
        segs = []
        for c in curb_lines:
            p = np.asarray(c.coords)[:, :2]
            segs += [shapely.linestrings(p[k:k + 7]) for k in range(0, len(p) - 1, 6)]
        self.curbs = np.array(segs, object)
        self.ctree = shapely.STRtree(self.curbs)

    def _hidden(self, pts, me, rec):
        """Top of the highest other part at each point (-inf where there is none), and whether it is another building."""
        r, g = self.tree.query(shapely.points(pts), predicate="intersects")
        m = (g != me) & ~self.up[g]
        r, g = r[m], g[m]
        t, other = np.full(len(pts), -np.inf), np.zeros(len(pts), bool)
        np.maximum.at(t, r, self.top[g])
        other[r[self.rec[g] != rec]] = True
        return t, other

    def walls(self, ring, me, y1, ridge):
        """ring: open CCW ring (holes clockwise) of part `me`. Splits long walls where the neighbour behind them changes.

        Returns the new ring and per edge (hidden-below elevation or -inf, touches another building, whether nobody can see it behind the neighbour)."""
        rec, cap = self.rec[me], max(y1, ridge or y1)
        a, b, ln, n = edge_arrays(ring)
        pts, close, own = [], [], []
        for k in range(len(a)):
            m = max(1, int(ln[k] / STEP))
            t = (np.arange(m) + 0.5) / m
            pts.append(a[k] + (b[k] - a[k]) * t[:, None] + n[k] * (PARTY_GAP if ln[k] > 0.8 else 0.25))
            close.append(a[k] + (b[k] - a[k]) * t[:, None] + n[k] * SLIT)
            own.append(np.full(m, k))
        tight = np.isfinite(self._hidden(np.concatenate(close), me, rec)[0])
        top, other = self._hidden(np.concatenate(pts), me, rec)
        own = np.concatenate(own)
        R, info = [], []
        for k in range(len(a)):
            s = own == k
            t, o, g = np.minimum(top[s], cap + 0.01), other[s], tight[s]
            m = len(t)
            cuts = [0]
            if m > 4:
                q = np.where(np.isfinite(t), t, -99.0)
                for i in range(1, m):
                    if abs(q[i] - q[i - 1]) > 1.2 and i - cuts[-1] >= 3 and m - i >= 3:
                        cuts.append(i)
            cuts.append(m)
            for c, d in zip(cuts[:-1], cuts[1:]):
                R.append(a[k] + (b[k] - a[k]) * (c / m))
                q = t[c:d]
                f = np.isfinite(q)
                lo = float(np.sort(q[f])[len(q[f]) // 5]) if f.mean() >= 0.8 else -np.inf
                if y1 - 0.02 < lo < cap - 0.05:
                    lo = y1 - 0.02  # a gable still shows above this neighbour
                info.append((lo, bool(o[c:d].mean() >= 0.5), bool(g[c:d].mean() >= 0.8)))
        return np.array(R), info

    def curb_distance(self, a, b, n, rec):
        """Distance straight out to the first curb, inf when a building of someone else comes first or it is far."""
        mid = (a + b) / 2
        rays = shapely.linestrings(np.stack([mid + n * 0.05, mid + n * (REACH + 1)], 1))
        o = shapely.points(mid)
        out = np.full(len(mid), np.inf)
        r, g = self.ctree.query(rays, predicate="intersects")
        if len(r):
            np.minimum.at(out, r, shapely.distance(o[r], shapely.intersection(rays[r], self.curbs[g])))
        cand = np.flatnonzero(out < REACH)
        if len(cand):
            r, g = self.tree.query(rays[cand], predicate="intersects")
            m = (self.rec[g] != rec) & ~self.up[g]
            r, g = r[m], g[m]
            if len(r):
                d = shapely.distance(o[cand][r], shapely.intersection(rays[cand][r], self.parts[g]))
                w = np.full(len(cand), np.inf)
                np.minimum.at(w, r, d)
                out[cand[w < out[cand]]] = np.inf
        return np.where(out < REACH, out, np.inf)


def classify(sur: Surroundings, parts, first, ground):
    """Edges for all parts of one building. `first` is the index of its first part in `sur`.

    Returns per part: (exterior ring, edges, [(hole ring, edges)])."""
    rec = sur.rec[first]
    todo = []
    for q, p in enumerate(parts):
        g = orient(p["poly"], 1)
        for h, ring in enumerate([g.exterior, *g.interiors]):
            r = np.asarray(ring.coords)[:-1]
            R, info = sur.walls(r, first + q, p["y1"], p["ridge"])
            todo.append((q, h, R, info))
    A, B, L, N = (np.concatenate(v) for v in zip(*(edge_arrays(t[2]) for t in todo)))
    lo = np.array([i[0] for t in todo for i in t[3]])
    nb = np.array([i[1] for t in todo for i in t[3]])
    y1 = np.concatenate([np.full(len(t[2]), parts[t[0]]["y1"]) for t in todo])
    shut = np.array([i[2] for t in todo for i in t[3]])
    party = np.isfinite(lo) & nb
    curb = sur.curb_distance(A, B, N, rec)
    street = np.isfinite(curb) & ~party
    grounded = street & ~np.isfinite(lo)
    f = None
    if grounded.any():
        # the main front: most wall per direction, closer walls count more
        w = np.where(grounded, L / (1 + curb / 10), 0)
        f = N[np.argmax([(w * (N @ n > 0.94)).sum() for n in N[grounded]])] if grounded.sum() < 2 else \
            N[grounded][np.argmax([(w * (N @ n > 0.94)).sum() for n in N[grounded]])]
        # short returns of steps look along the street: they are sides
        main = np.zeros(len(L), bool)
        for k in np.flatnonzero(street):
            main[k] = L[k] >= 1.6 or (w * (N @ N[k] > 0.9)).sum() > 2.5
        street &= main
    mid = (A + B) / 2
    out = N * 0.8
    gm, ga, gb = H.sample(*(mid + out).T), H.sample(*(A + out).T), H.sample(*(B + out).T)
    res, k = [None] * len(parts), 0
    for q, h, R, info in todo:
        es = []
        for _ in range(len(R)):
            if street[k]:
                e = {"k": "street", "w": gm[k], "wa": ga[k], "wb": gb[k], "d": curb[k]}
            elif party[k]:
                e = {"k": "party"}
            else:
                e = {"k": "side" if f is not None and N[k] @ f > -0.7 else "rear", "w": gm[k]}
            if np.isfinite(lo[k]) and lo[k] > gm[k] + 0.5 and (shut[k] or not party[k]):
                e["lo"] = min(lo[k], y1[k])
            e["_l"], e["_n"], e["_m"] = L[k], N[k], mid[k]
            es.append(e)
            k += 1
        if h == 0:
            res[q] = [R, es, []]
        else:
            res[q][2].append((R, es))
    return res, f


def main_front(res):
    """Mean ground height, length and direction of the street walls that reach the ground."""
    e = [e for r in res for e in r[1] if e["k"] == "street" and "lo" not in e]
    if not e:
        return None
    w = np.array([x["_l"] / (1 + x["d"] / 10) for x in e])
    best = max(e, key=lambda x: x["_l"] / (1 + x["d"] / 10))
    same = np.array([x["_n"] @ best["_n"] > 0.94 for x in e])
    return float(np.average([x["w"] for x in e], weights=w * same)), float(sum(x["_l"] for x, s in zip(e, same) if s)), best["_n"]
