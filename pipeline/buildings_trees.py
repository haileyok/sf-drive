"""Crowns over roofs, and shafts. Where a tree hangs over a small house the laser saw leaves, and a part of the house stood as a tower of 12 m in the yard; masts and
flagpoles that the city keeps among its buildings stood there as brick towers with windows. The lowest return in each cell tells the roof below from the leaves above.

buildings.py calls clear() after the attributes: styles tell belfries and glass, which beams pass as well, from trees. `python buildings_trees.py <folder>` does both to finished tiles: it
writes those that change into <folder>, from SF_OUT/buildings and SF_WORK/bld_final.pkl (neither is touched), with the walls of the neighbours made again."""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import translate

from common import OUT, WORK
from heightfield import X0, Z0

LEAFY = 30      # share of beams with several returns (0 to 255), mean of the cells
SHED = 2.8      # the roof where nothing at all was seen of it


def _under(g, hi, lo, mu):
    """Of a polygon in the lidar frame: median of the highest and upper quarter of the lowest returns, share with several returns."""
    b = g.bounds
    i0, i1, k0, k1 = int((b[0] - X0) * 2), int((b[2] - X0) * 2) + 2, int((b[1] - Z0) * 2), int((b[3] - Z0) * 2) + 2
    x, z = np.meshgrid(X0 + np.arange(i0, i1) / 2, Z0 + np.arange(k0, k1) / 2)
    m = shapely.contains_xy(g, x, z)
    if m.sum() < 4 or i0 < 0 or k0 < 0 or i1 > hi.shape[1] or k1 > hi.shape[0]:
        return None
    a, l, c = (np.asarray(v[k0:k1, i0:i1])[m] for v in (hi, lo, mu))
    f = np.isfinite(a) & np.isfinite(l)
    return (float(np.median(a[f])), float(np.percentile(l[f], 75)), float(c[f].mean())) if f.sum() >= 4 else None


def lower(recs, log=print):
    """Takes the crowns off. Returns {building: [parts]} of what changed."""
    hi, lo, mu = (np.load(WORK / f"{n}.npy", mmap_mode="r") for n in ("dsm05", "low05", "multi05"))
    out, fell = {}, []
    for k, r in enumerate(recs):
        t = str(r["tags"])
        top = max(p["ridge"] or p["y1"] for p in r["parts"]) - r["ground"]
        # belfries, open porches and glass let beams through as well
        if r.get("late") or r.get("canopy") or top > 33 or "church" in t or "place_of_worship" in t or r["style"] in ("church", "civic", "tower_glass", "tower_stone"):
            continue
        for q, p in enumerate(r["parts"]):
            A = p["poly"].area
            g = p["poly"].buffer(-0.3) if A > 12 else p["poly"]
            if g.is_empty or p["y1"] - r["ground"] < 5:
                continue
            s = _under(translate(g, -r["shift"][0], -r["shift"][1]), hi, lo, mu)
            if s is None or s[2] < LEAFY or p["y1"] - s[1] < 3:
                continue
            by = [o["y1"] for j, o in enumerate(r["parts"]) if j != q and o["poly"].distance(p["poly"]) < 0.2]
            rest = max(by) if by else None
            if p["y1"] - max(s[1], rest or -99) < 2:
                continue   # level with the roof beside it: the edge of a light well
            y = max(s[1], r["ground"] + SHED)
            front = A < 0.3 * r["poly"].area and any(e["k"] == "street" and "lo" not in e for e in r["edges"][q][1])
            if rest is not None and (front or rest - 2 < y < rest + 1):
                y = rest   # one roof
            fell.append(p["y1"] - y)
            p |= {"y1": y, "ridge": None, "kind": "flat", "axis": None}
            out.setdefault(k, []).append(q)
    log(f"crowns over roofs: {len(fell)} parts of {len(out)} buildings lowered by {np.percentile(fell, [10, 50, 90]).round(1) if fell else 0} m")
    return out


def blank(recs, low, only=None, log=print):
    """Lifts, chimneys and stairs that the city draws as buildings of their own: no windows, no doors. Sheds where a mast or a tree stood (`low`: what lower() found). Returns the shafts."""
    P = np.array([r["poly"] for r in recs])
    tree, tops, out = shapely.STRtree(P), np.array([max(p["ridge"] or p["y1"] for p in r["parts"]) for r in recs]), []
    for k in range(len(recs)) if only is None else only:
        r, A = recs[k], P[k].area
        h = tops[k] - r["ground"]
        if k in low and A < 70 and h < 3.6:
            r |= {"use": "shed", "style": "shed", "stories": 1}
        if A >= 40 or h < 9 or h / A ** 0.5 < 2.2 or r.get("wood"):
            continue
        by = tree.query(P[k], predicate="dwithin", distance=1.5)
        if max([tops[j] for j in by if j != k], default=-99) > tops[k] - 5:
            continue   # a narrow house in its row
        for _, es, hs in r["edges"]:
            for e in (*es, *(e for _, he in hs for e in he)):
                e["k"] = "party"
                for n in ("shop", "gp", "d"):
                    e.pop(n, None)
        r["shops"] = []
        out.append(k)
    log(f"shafts without windows: {len(out)}")
    return out


def clear(recs, keep, log=print):
    """Everything here, on buildings that are finished but for it: `keep` says which stay as they are. The walls of whoever changed, and of the neighbours, are found again.
    Returns ({building: [lowered parts]}, all whose walls were found again, shafts)."""
    import buildings as B
    import buildings_attrs as A
    import buildings_data as D
    import buildings_edges as E
    import buildings_ground as GR

    hold = {k: [dict(p) for p in r["parts"]] for k, r in enumerate(recs) if keep[k]}
    ch = lower(recs, log)
    for k in [k for k in ch if keep[k]]:
        recs[k]["parts"] = hold[k]
        del ch[k]
    P = shapely.STRtree([r["poly"] for r in recs])
    todo = sorted({int(j) for k in ch for j in P.query(recs[k]["poly"], predicate="dwithin", distance=1.5) if not keep[j]})
    first = np.r_[0, np.cumsum([len(r["parts"]) for r in recs])]
    sur = E.Surroundings(recs, D.curb_lines())
    for k in todo:
        r = recs[k]
        r["edges"] = E.classify(sur, r["parts"], int(first[k]), r["ground"])[0]
    GR.settle([recs[k] for k in todo], log)
    for k in todo:
        r = recs[k]
        r["front"] = E.main_front(r["edges"])
        if k in ch:
            main_ = max(r["parts"], key=lambda q: q["poly"].area)
            if any(r["parts"][q] is main_ for q in ch[k]):
                r["stories"] = int(A.decide_stories(r["style"], main_["y1"] - (r["front"][0] if r["front"] else r["ground"]), None))
        B._shop_edges(r)
    dull = blank(recs, ch, [k for k in range(len(recs)) if not keep[k]], log)
    return ch, todo, dull


def main(to):
    import buildings as B

    recs = pickle.loads((WORK / "bld_final.pkl").read_bytes())
    live = {f.stem: json.loads(f.read_text()) for f in (OUT / "buildings").glob("*_*.json")}
    old = {b["id"]: b for t in live.values() for b in t["buildings"]}
    skip = {i for i, b in old.items() if b.get("landmark")} | set(sys.argv[2:])
    B.OUT = Path(to) / "_all"
    B.emit(recs, {})
    was = {b["id"]: b for f in (B.OUT / "buildings").glob("*_*.json") for b in json.loads(f.read_text())["buildings"]}
    same = lambda a, b: all(a.get(n) == b.get(n) for n in ("parts", "base", "style", "stories"))   # noqa: E731
    print("rows made from bld_final.pkl that equal the finished tiles:", sum(same(b, old[i]) for i, b in was.items() if i in old), "of", len(old))
    keep = [r["id"] in skip or r.get("wood") or r["id"] not in was or not same(was[r["id"]], old.get(r["id"], {})) for r in recs]
    ch, todo, dull = clear(recs, keep)
    B.emit(recs, {})
    now = {b["id"]: b for f in (B.OUT / "buildings").glob("*_*.json") for b in json.loads(f.read_text())["buildings"]}
    may, n, doors = {recs[k]["id"] for k in (*todo, *dull)}, Counter(), []
    front = lambda b: [(p["ring"][2 * i:2 * i + 2], e.get("w")) for p in b["parts"] for i, e in enumerate(p["edges"]) if e["k"] == "street" and "lo" not in e] + [b["stories"], b["style"], b["base"]]   # noqa: E731
    for t, d in live.items():
        hit = 0
        for b in d["buildings"]:
            if b["id"] not in may or same(now[b["id"]], b) and now[b["id"]]["use"] == b["use"]:
                continue
            if front(b) != front(now[b["id"]]):
                doors.append(b["id"])
                for key in ("signs", "steps", "shut", "shops"):
                    b.pop(key, None)
            b |= {key: now[b["id"]][key] for key in ("parts", "base", "style", "use", "stories")}
            hit += 1
        if hit:
            (Path(to) / f"{t}.json").write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
            n[t] = hit
    (Path(to) / "_changed.json").write_text(json.dumps({"lowered": [recs[k]["id"] for k in ch], "shafts": [recs[k]["id"] for k in dull], "fronts": doors}))
    print(f"{sum(n.values())} rows in {len(n)} tiles differ; fronts that changed (doors have to be found again): {len(doors)}")


if __name__ == "__main__":
    main(sys.argv[1])
