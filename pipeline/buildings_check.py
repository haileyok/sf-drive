"""Numeric checks of the building data: rings, overlaps, heights against known towers, buildings on the road, sizes.

  python buildings_check.py          # prints a report, exit code 1 when a hard rule is broken
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys

import numpy as np
import shapely
from shapely.geometry import Polygon

import buildings_data as D
from common import OUT, TILE, WORK, tiles
from heightfield import H


def doubled(P0, P1, y0, y1):
    """Pairs of walls in one plane (3 cm), facing the same way and both drawn at the same height: they flicker. Returns indices and m2."""
    d = P1 - P0
    ln = np.hypot(*d.T)
    d = d / np.maximum(ln, 1e-6)[:, None]
    s = shapely.linestrings(np.stack([P0, P1], 1))
    i, j = shapely.STRtree(s).query(s, predicate="dwithin", distance=0.03)
    m = (i < j) & ((d[i] * d[j]).sum(1) > 0.995) & (np.minimum(y1[i], y1[j]) - np.maximum(y0[i], y0[j]) > 0.3)
    i, j = i[m], j[m]
    a, b = ((P0[j] - P0[i]) * d[i]).sum(1), ((P1[j] - P0[i]) * d[i]).sum(1)
    run = np.minimum(ln[i], np.maximum(a, b)) - np.maximum(0, np.minimum(a, b))
    q = P0[j] - P0[i]
    m = (run > 0.5) & (np.abs(q[:, 0] * d[i][:, 1] - q[:, 1] * d[i][:, 0]) < 0.03)
    return i[m], j[m], (run * (np.minimum(y1[i], y1[j]) - np.maximum(y0[i], y0[j])))[m]


def main():
    bad = {k: [] for k in ("ring invalid", "ring clockwise", "edges != corners", "y1 <= y0", "ridge below eaves", "hole edges", "no parts", "not finite")}
    P, own, B, top, y0s = [], [], [], [], []
    W = [[], [], [], [], []]
    size = gz = 0
    big = []
    for i, j in tiles():
        raw = (OUT / "buildings" / f"{i}_{j}.json").read_bytes()
        size += len(raw)
        gz += len(gzip.compress(raw, 6))
        big.append((len(raw), f"{i}_{j}"))
        for b in json.loads(raw, parse_constant=lambda c: bad["not finite"].append(c))["buildings"]:
            if not b["parts"]:
                bad["no parts"].append(b["id"])
            for p in b["parts"]:
                r = np.array(p["ring"]).reshape(-1, 2)
                g = Polygon(r, [np.array(h).reshape(-1, 2) for h in p.get("holes", [])])
                if len(r) != len(p["edges"]):
                    bad["edges != corners"].append(b["id"])
                if len(p.get("holes", [])) != len(p.get("holeEdges", [])):
                    bad["hole edges"].append(b["id"])
                if not g.is_valid:
                    bad["ring invalid"].append((b["id"], shapely.is_valid_reason(g)))
                    g = shapely.make_valid(g)
                elif not g.exterior.is_ccw:
                    bad["ring clockwise"].append(b["id"])
                if p["y1"] <= p["y0"] + 0.3:
                    bad["y1 <= y0"].append((b["id"], p["y0"], p["y1"]))
                if "ridge" in p["roof"] and p["roof"]["ridge"] < p["y1"]:
                    bad["ridge below eaves"].append(b["id"])
                for q, es in ((p["ring"], p["edges"]), *zip(p.get("holes", []), p.get("holeEdges", []))):
                    q = np.array(q).reshape(-1, 2) + [i * TILE, j * TILE]
                    lo = np.maximum([e.get("lo", -99) for e in es], p["y0"])
                    v = lo < p["y1"] - 0.1
                    for w, x in zip(W, (q[v], np.roll(q, -1, 0)[v], lo[v], np.full(v.sum(), p["y1"]), np.full(v.sum(), len(B)))):
                        w.append(x)
                P.append(shapely.affinity.translate(g, i * TILE, j * TILE))
                own.append(len(B))
                top.append(p["roof"].get("ridge", p["y1"]))
                y0s.append(p["y0"])
            B.append(b)
    P, own, top = np.array(P), np.array(own), np.array(top)
    print(f"{len(B)} buildings, {len(P)} parts, {size / 1e6:.1f} MB ({gz / 1e6:.1f} MB gzip), largest tiles {sorted(big)[-3:]}")
    for k, v in bad.items():
        print(f"  {k}: {len(v)}", v[:4] if v else "")
    t = shapely.STRtree(P)
    a, b = t.query(P, predicate="intersects")
    m = a < b
    a, b = a[m], b[m]
    ov = shapely.area(shapely.intersection(P[a], P[b]))
    same = own[a] == own[b]
    print(f"overlaps over 1 m2: {((ov > 1) & same).sum()} inside a building ({ov[same].sum():.0f} m2 in all), {((ov > 1) & ~same).sum()} between buildings ({ov[~same].sum():.0f} m2)")
    for k in np.argsort(-ov * ~same)[:6]:
        print("   ", B[own[a[k]]]["id"], B[own[b[k]]]["id"], round(float(ov[k]), 1), [round(v) for v in P[a[k]].centroid.coords[0]])
    W = [np.concatenate(w) for w in W]
    i, j, x = doubled(*W[:4])
    print(f"doubled walls (same plane, same side, both drawn): {len(i)} pairs of {len(W[0])} walls, {x.sum():.0f} m2, {(W[4][i] != W[4][j]).sum()} of them between buildings")
    for k in np.argsort(-x)[:8]:
        print("   ", B[W[4][i[k]]]["id"], B[W[4][j[k]]]["id"], round(float(x[k])), "m2 at", W[0][i[k]].round().tolist())
    road = D.road_pieces()
    if len(road):
        rt = shapely.STRtree(road)
        i, j = rt.query(P, predicate="intersects")
        x = shapely.area(shapely.intersection(P[i], road[j]))
        on = np.bincount(i, x, minlength=len(P))
        low = on * (np.array(y0s) < H.sample(shapely.get_x(shapely.centroid(P)), shapely.get_y(shapely.centroid(P))) + 3)
        w = np.argsort(-low)[:8]
        print(f"parts standing on the road: {(low > 2).sum()} with more than 2 m2, {low.sum():.0f} m2;", [(B[own[k]]["id"], round(float(low[k])), [round(v) for v in P[k].centroid.coords[0]]) for k in w if low[k] > 2])
    # heights
    c = shapely.centroid(P)
    tall = D.tall()
    err = []
    for x in tall:
        if x["h"] < 60 or (x["year"] or 0) > 2019:
            continue
        ids = t.query(x["poly"].buffer(4), predicate="intersects")
        if not len(ids):
            continue
        k = ids[np.argmax(top[ids])]
        g = float(H.sample(*x["poly"].centroid.coords[0]))
        err.append((float(top[k]) - g - x["h"], x["name"], round(x["h"]), round(float(top[k]) - g)))
    e = np.array([q[0] for q in err])
    print(f"against {len(e)} towers of the city list: median {np.median(e):+.1f} m, within 5 m {np.mean(np.abs(e) < 5):.0%}, within 10 m {np.mean(np.abs(e) < 10):.0%}")
    print("   worst:", [q[1:] for q in sorted(err, key=lambda q: -abs(q[0]))[:12]])
    recs = pickle.loads((WORK / "bld_shapes.pkl").read_bytes())
    e = np.array([r["err"] for r in recs if r["err"] is not None])
    print("roof fit, mean absolute error in m, percentiles 10 50 90 99:", np.percentile(e, [10, 50, 90, 99]).round(2))
    hard = sum(len(bad[k]) for k in ("ring clockwise", "edges != corners", "y1 <= y0", "not finite", "hole edges", "no parts"))
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
