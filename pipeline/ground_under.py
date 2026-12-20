"""Bridges of streets that run on below a freeway: from the air one sees only the part that sticks out.

  python ground_under.py        # prints them

bridges(deck, H) -> [dict(name, p (n, 2) a point a metre, y (n,), first, last, w)]: the middle line of the street from the seen end of its bridge over the hidden one to
where the ground takes over, with the height of the roadway. The bridge itself is p[first:last + 1], the rest is street that has to be raised to it (ground_surface.py);
w: metres of the deck to the left and right of the line. ground_surface.py keeps them in WORK/ground_under.pkl, ground_decks.py builds the decks.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely

from common import CORE, WORK
from heightfield import NX, NZ, X0, Z0

STREET = ("primary", "secondary", "tertiary", "unclassified", "residential")
STEEP, FAR = 0.12, 75.0              # no bridge is steeper; so far beyond the end of the bridge on the map the ground is looked at


def cell(p):
    return np.clip(np.rint(p[..., 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(p[..., 0] - X0).astype(int), 0, NX - 1)


def unit(v):
    return v / max(np.hypot(*v), 1e-6)


def beyond(line, ends):
    """The street on from the last point of `line`, as straight as it goes, for FAR metres."""
    line = [np.asarray(q) for q in line]
    n, length = len(line), 0.0
    while length < FAR:
        u, best = unit(line[-1] - line[-2]), None
        for c in ends.get(tuple(line[-1].round(1)), ()):
            v = unit(c[1] - c[0]) @ u
            if v > 0.8 and (best is None or v > best[0]):
                best = v, c
        if best is None:
            break
        line += list(best[1][1:])
        length += shapely.LineString(best[1]).length
    return line[n:]


def bridges(deck, H):
    import ground_levels as gl
    from ground_osm import load

    zones = gl.zones_union().buffer(4)
    shapely.prepare(zones)
    ends, named = defaultdict(list), defaultdict(list)
    for g, t in load()[0]:
        if t.get("highway") in STREET:
            c = np.asarray(g.coords)[:, :2]
            ends[tuple(c[0].round(1))].append(c)
            ends[tuple(c[-1].round(1))].append(c[::-1])
            if t.get("bridge", "no") != "no" and t.get("name"):
                named[t["name"]].append((g, t))
    out = []
    for name, l in named.items():
        for g in shapely.get_parts(shapely.line_merge(shapely.union_all([g for g, _ in l]))):
            if not g.intersects(shapely.box(*CORE)) or shapely.contains_xy(zones, *shapely.get_coordinates(shapely.segmentize(g, 2.0)).T).mean() > 0.2:
                continue
            c = np.asarray(g.coords)[:, :2]
            for c in (c, c[::-1]):                                               # the seen end first
                b = np.array(beyond(c[::-1], ends)[::-1] + list(c) + beyond(c, ends))
                line = shapely.LineString(b)
                p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length)))
                s0, s1 = (int(shapely.line_locate_point(line, shapely.Point(q))) for q in (c[0], c[-1]))
                d = np.gradient(p, axis=0)
                d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
                side = np.column_stack([-d[:, 1], d[:, 0]])
                at = np.arange(-18, 19)
                q = p[:, None] + side[:, None] * at[None, :, None]
                dk, h = deck[cell(q)], H[cell(p)]
                mid = dk[:, 14:23]
                # seen: a deck that begins where the ground ends, as high as the street before it
                start = [k for k in range(max(s0 - 30, 6), min(s1, len(p) - 2)) if np.isfinite(mid[k]).any() and np.nanmin(np.abs(mid[k] - np.median(h[k - 6:k - 2]))) < 0.9]
                if not start:
                    continue
                k = seen = start[0]
                y = np.full(len(p), np.nan)
                last = np.nanmedian(np.where(np.abs(mid[k] - np.median(h[k - 6:k - 2])) < 0.9, mid[k], np.nan))
                for j in range(k, len(p)):
                    ok = np.abs(mid[j] - last) < 0.45
                    if ok.sum() >= 3:
                        y[j] = last = float(np.median(mid[j][ok]))
                        seen = j
                    elif not np.isfinite(mid[j]).any() or j - seen > 25:         # open ground, or nothing more to be seen
                        break
                if seen <= k or not np.isfinite(mid[seen + 1:seen + 4]).any() or np.nanmedian(mid[seen + 1:seen + 4]) < last + 2.5:
                    continue                                                    # nothing above it where it ends: that is its true end
                # where it comes down behind the freeway: the ground of the street there, not the one below the bridge
                best = None
                for j in range(max(s1 - 9, seen + 8), len(p) - 1):
                    a = h[j:j + 11]
                    if abs(h[j] - last) / (j - seen) <= STEEP and h[j] > a.max() - 0.35:
                        best = j
                        break
                if best is None:
                    continue
                y[best] = h[best]
                y = np.interp(np.arange(len(p)), np.flatnonzero(np.isfinite(y)), y[np.isfinite(y)])
                v = np.array([[(np.abs(dk[j] - y[j]) < 0.8)[18 + e * np.arange(19)] for e in (-1, 1)] for j in range(k, seen + 1)])
                reach = np.where(v.all(2), 18, np.argmin(v, 2)) - 1.0
                lanes = 1.7 * float(str(max((t.get("lanes", "2") for _, t in l), key=str)).split(";")[0]) + 1.8
                w = np.maximum(np.percentile(reach, 85, axis=0) + 0.5, lanes)
                e = min(max(s1 + 1, seen + 3), best)
                lo = max(k - 1, 0)
                out.append(dict(name=name, p=p[lo:best + 1], y=y[lo:best + 1], first=0, last=e - lo, seen=seen - lo, w=w))
                break
    return out


if __name__ == "__main__":
    for b in bridges(np.load(WORK / "deck.npy", mmap_mode="r"), np.load(WORK / "ground_h_final.npy", mmap_mode="r")):
        print(b["name"], b["p"][0].round(), b["p"][b["last"]].round(), b["p"][-1].round(), "y", b["y"][[0, b["seen"], b["last"], -1]].round(1), "seen", b["seen"], "bridge", b["last"],
              "raised street", len(b["p"]) - 1 - b["last"], "w", b["w"].round(1))
