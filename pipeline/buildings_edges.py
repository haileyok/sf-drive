"""Classify the wall edges of building parts: street, side, party, rear; ground height and curb distance."""
from __future__ import annotations

import numpy as np
import shapely

from heightfield import H

REACH = 16.0      # a wall within this distance of a curb, with nothing in between, is a street front
PARTY_GAP = 0.55  # neighbours closer than this share a party wall


def edge_table(rings):
    """rings: list of (n,2) open CCW rings (holes clockwise). Returns arrays over all edges."""
    a = np.concatenate(rings)
    b = np.concatenate([np.roll(r, -1, 0) for r in rings])
    own = np.repeat(np.arange(len(rings)), [len(r) for r in rings])
    d = b - a
    ln = np.hypot(d[:, 0], d[:, 1])
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(ln, 1e-9)[:, None]  # outward for CCW
    return a, b, own, ln, n


def _first_hit(tree, geoms, origin, direction, reach, skip=None, start=0.0):
    """Distance along each ray to the first geometry of the tree (inf when there is none)."""
    p0, p1 = origin + direction * start, origin + direction * reach
    rays = shapely.linestrings(np.stack([p0, p1], 1))
    r, g = tree.query(rays, predicate="intersects")
    if skip is not None:
        m = skip[r] != g
        r, g = r[m], g[m]
    out = np.full(len(origin), np.inf)
    if len(r):
        x = shapely.intersection(rays[r], geoms[g])
        dist = shapely.distance(shapely.points(origin[r]), x)
        np.minimum.at(out, r, dist)
    return out


class Surroundings:
    """Everything a wall can face. `solids` are all building footprints, `owner` the index used to skip oneself."""

    def __init__(self, solids, curb_lines):
        self.solids = np.asarray(solids, object)
        self.tree = shapely.STRtree(self.solids)
        self.curbs = np.asarray([shapely.segmentize(c, 60) for c in curb_lines], object)
        # short pieces make the index selective
        segs = []
        for c in self.curbs:
            p = np.asarray(c.coords)[:, :2]
            for k in range(0, len(p) - 1, 8):
                segs.append(shapely.linestrings(p[k:k + 9]))
        self.curbs = np.asarray(segs, object)
        self.ctree = shapely.STRtree(self.curbs)

    def split_at_neighbours(self, ring, own, min_len=1.6):
        """Insert vertices where a neighbour starts or stops touching a wall, so that party walls end where they should."""
        a, b, _, ln, n = edge_table([ring])
        out = []
        for k in range(len(ring)):
            out.append(ring[k])
            if ln[k] < 2 * min_len:
                continue
            m = int(ln[k] / 0.4) + 1
            t = (np.arange(m) + 0.5) / m
            p = a[k] + (b[k] - a[k]) * t[:, None] + n[k] * PARTY_GAP
            r, g = self.tree.query(shapely.points(p), predicate="intersects")
            inside = np.zeros(m, bool)
            inside[r[g != own]] = True
            ch = np.flatnonzero(inside[1:] != inside[:-1]) + 1
            last = 0.0
            for c in ch:
                s = c / m * ln[k]
                if s - last > min_len and ln[k] - s > min_len:
                    out.append(a[k] + (b[k] - a[k]) * (s / ln[k]))
                    last = s
        return np.asarray(out)

    def classify(self, rings, own):
        """own[i] is the index in `solids` of the footprint of ring i. Returns a list of edge dict lists."""
        a, b, rid, ln, n = edge_table(rings)
        own = np.asarray(own)[rid]
        mid = (a + b) / 2
        # party: most of the wall touches a neighbour
        cover = np.zeros(len(a))
        for t in (0.15, 0.38, 0.62, 0.85):
            p = a + (b - a) * t + n * PARTY_GAP
            r, g = self.tree.query(shapely.points(p), predicate="intersects")
            hit = np.zeros(len(a), bool)
            hit[r[own[r] != g]] = True
            cover += hit * 0.25
        party = cover >= 0.5
        curb = _first_hit(self.ctree, self.curbs, mid, n, 45.0)
        wall = _first_hit(self.tree, self.solids, mid, n, 45.0, skip=own, start=0.05)
        street = (curb < REACH) & (wall > curb) & ~party
        # short returns of bays and steps look along the street; they are sides
        g_mid = H.sample(*(mid + n * 0.8).T)
        ga, gb = H.sample(*(a + n * 0.8).T), H.sample(*(b + n * 0.8).T)
        out = []
        st = 0
        for i, ring in enumerate(rings):
            m = len(ring)
            s = slice(st, st + m)
            st += m
            L, N, S, C = ln[s], n[s], street[s].copy(), curb[s]
            if S.any():
                w = np.where(S, L / (1 + C / 12), 0)
                f = N[np.argmax(w)]
                for k in np.flatnonzero(S):
                    if L[k] < 1.5:
                        q = [j % m for j in (k - 1, k + 1)]
                        if not any(S[j] and L[j] >= 1.5 and N[j] @ N[k] > 0.8 for j in q) and L[k] < 0.35 * L.max():
                            S[k] = False
            else:
                f = None
            es = []
            for k in range(m):
                e = {}
                if S[k]:
                    e = {"k": "street", "w": g_mid[s][k], "wa": ga[s][k], "wb": gb[s][k], "d": C[k]}
                elif party[s][k]:
                    e = {"k": "party", "w": g_mid[s][k]}
                elif f is not None and N[k] @ f > -0.7:
                    e = {"k": "side", "w": g_mid[s][k]}
                else:
                    e = {"k": "rear", "w": g_mid[s][k]}
                e["_len"], e["_n"] = L[k], N[k]
                es.append(e)
            out.append(es)
        return out
