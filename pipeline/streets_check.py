"""Check the written STREETS files against the city's data, OSM and the ground, and draw them over the aerial image.

  python streets_check.py                       # numbers, also written to WORK/streets/check.json
  python streets_check.py view castro 1450:1430 # pictures: props over the aerial, markings beside it (WORK/streets/view)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

import sfm
from common import OUT, TILE, WORK, tile_id, tile_of, tiles
from heightfield import H
from streets_base import CURB_H, base, compass, in_core, layer, log, masks, signs, tree_of, xz
from streets_data import norm_name, osm

COMPASS = {"NB": 0, "EB": 90, "SB": 180, "WB": 270}
# these stand on the asphalt by design
ON_ROAD = {"parked_car", "delineator", "scooter", "parklet", "bus_shelter", "bus_stop_pole", "bikeshare", "bollard"}


def props() -> dict[str, np.ndarray]:
    """kind -> rows [x, y, z, heading, scale, variant] in world coordinates, from the tile files."""
    out = defaultdict(list)
    for i, j in tiles():
        f = OUT / "props" / f"{tile_id(i, j)}.json"
        if f.exists():
            for k, rows in json.loads(f.read_text()).items():
                out[k] += [[r[0] + i * TILE, r[1], r[2] + j * TILE, *r[3:6]] for r in rows]
    return {k: np.array(v, float) for k, v in out.items()}


def _pair(a, b, ok, reach):
    """One-to-one matching with the smallest total distance. Returns (index in b or -1 for each a, distances)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    near = tree_of(b).query_ball_point(a, reach)
    I = [(i, j) for i, w in enumerate(near) for j in w if ok(i, j)]
    out, dist = np.full(len(a), -1), np.full(len(a), np.nan)
    if not I:
        return out, dist
    I = np.array(I)
    n = len(a) + len(b)
    _, lab = connected_components(coo_matrix((np.ones(len(I)), (I[:, 0], I[:, 1] + len(a))), shape=(n, n)), directed=False)
    by = defaultdict(list)
    for i, j in I:
        by[lab[i]].append((i, j))
    for grp in by.values():
        ia, jb = sorted({i for i, _ in grp}), sorted({j for _, j in grp})
        C = np.full((len(ia), len(jb)), 1e4)
        for i, j in grp:
            C[ia.index(i), jb.index(j)] = np.hypot(*(a[i] - b[j]))
        for r, c in zip(*linear_sum_assignment(C)):
            if C[r, c] < 1e4:
                out[ia[r]], dist[ia[r]] = jb[c], C[r, c]
    return out, dist


def _turn(h, d):
    """Angle in degrees between the traffic that a sign with heading h addresses and the compass point d of the city."""
    return abs((np.degrees(h) + 180 + 22 - COMPASS[d] + 180) % 360 - 180)


def stop_signs(P) -> dict:
    s = P["sign"]
    s = s[s[:, 5] == 0]
    q = s[:, [0, 2]]
    r = {"props": len(s)}
    # 1. the city's list of stop signs: a row names the junction and the direction of the traffic
    rows = [w for w in layer("stop_signs") if w["g"] is not None]
    p = xz(rows)
    k = in_core(p, 0)
    rows, p = [w for w, t in zip(rows, k) if t], p[k]
    m, d = _pair(p, q, lambda i, j: rows[i].get("st_facing") not in COMPASS or _turn(s[j, 3], rows[i]["st_facing"]) < 76, 36)
    r["city list"] = {"rows in the core": len(rows), "matched to one prop each": int((m >= 0).sum()), "missing": int((m < 0).sum()),
                      "props without a row": len(s) - len(set(m[m >= 0])), "metres from the junction's centre, median": round(float(np.nanmedian(d)), 1)}
    r["city list, missing"] = [f"{w.get('street')} at {w.get('x_street')}, {w.get('st_facing')}, ({a[0]:.0f},{a[1]:.0f})" for w, a, t in zip(rows, p, m) if t < 0]
    left = sorted(set(range(len(s))) - set(m.tolist()))
    r["city list, extra"] = [f"({q[j][0]:.0f},{q[j][1]:.0f})" for j in left]
    # 2. the city's sign inventory: another department's list, with a place for every plate
    inv = [w for w in signs() if w["code"] == "R1-1" and w["dir"] in COMPASS and in_core([w["p"]])[0]]
    ip = np.array([w["p"] for w in inv])
    m, d = _pair(ip, q, lambda i, j: _turn(s[j, 3], inv[i]["dir"]) < 76, 25)
    near = np.array([abs(w["sd"]) < 2.6 for w in inv])
    r["sign inventory"] = {"stop signs in the core": len(inv), "matched to one prop each": int((m >= 0).sum()), "missing": int((m < 0).sum()),
                           "props without a row": len(s) - len(set(m[m >= 0])),
                           "metres between them where the inventory gives a kerbside place, median and 90%": np.nanpercentile(d[near], [50, 90]).round(1).tolist()}
    r["sign inventory, missing"] = [f"({a[0]:.0f},{a[1]:.0f}) {w['dir']}" for w, a, t in zip(inv, ip, m) if t < 0]
    # 3. OSM's stop nodes: volunteers' work
    g, _ = base()
    ends = tree_of([g.node[n] for n in g.node])
    deg = [len(g.inc[n]) for n in g.node]
    o = [n for n in osm()["node"] if n["t"].get("highway") == "stop"]
    op = np.array([(n["x"], n["z"]) for n in o])
    k = in_core(op, -8)
    op = op[k]
    dd, jj = ends.query(op)
    junction = (dd < 1.5) & (np.array(deg)[jj] > 2)
    m, d = _pair(op[~junction], q, lambda i, j: True, 16)
    qt = tree_of(q)
    r["OSM"] = {"stop nodes on a street": int((~junction).sum()), "matched to one prop each": int((m >= 0).sum()), "missing": int((m < 0).sum()),
                "stop nodes on a junction": int(junction.sum()), "of them with a prop within 25 m": int((qt.query(op[junction])[0] < 25).sum()) if junction.any() else 0,
                "metres between them, median and 90%": np.nanpercentile(d, [50, 90]).round(1).tolist()}
    r["OSM, missing"] = [f"({a[0]:.0f},{a[1]:.0f})" for a, t in zip(op[~junction], m) if t < 0]
    # where OSM's silence means something: at junctions where OSM has at least one stop node
    seen = tree_of(op).query(q)[0] < 30
    r["OSM"]["props at junctions where OSM has stop nodes"] = int(seen.sum())
    r["OSM"]["of them without a node of their own"] = int(seen.sum() - (m >= 0).sum())
    return r


def signals() -> dict:
    S = json.loads((OUT / "signals.json").read_text())
    I = [s for s in S["intersections"] if in_core([[s["x"], s["z"]]])[0]]
    q = np.array([[s["x"], s["z"]] for s in I])
    first = np.array([s["id"] < 100000 for s in I])
    r = {"junctions": len(I), "heads": len(S["heads"])}
    rows = [w for w in layer("signals") if w["g"] is not None and w.get("type") == "SIGNAL"]
    p = xz(rows)
    k = in_core(p)
    rows, p = [w for w, t in zip(rows, k) if t], p[k]
    m, d = _pair(p, q, lambda i, j: bool(first[j]), 3)
    name = lambda w: " & ".join(x.title() for x in (w.get("street1"), w.get("street2"), w.get("street3")) if x)       # noqa: E731
    other = [w for w in layer("signals") if w["g"] is not None and w.get("type") in ("FLASHER", "OTHER")]
    fl = tree_of(xz(other)).query(q)[0] < 3
    r["city list"] = {"working signals in the core": len(rows), "matched": int((m >= 0).sum()), "missing": int((m < 0).sum()),
                      "second crossings that share a row": int((~first).sum()), "from a row of another type": int((first & fl).sum()),
                      "extra": len(I) - int((m >= 0).sum()) - int((~first).sum()) - int((first & fl).sum())}
    r["city list, missing"] = [f"{name(w)} ({a[0]:.0f},{a[1]:.0f})" for w, a, t in zip(rows, p, m) if t < 0]
    # OSM: per junction, as OSM often has one node per approach
    g, _ = base()
    ours = {a["edge"]: s["id"] for s in S["intersections"] for a in s["approaches"]}
    cl = set()
    for s in S["intersections"]:
        for a in s["approaches"]:
            e = g.edges_by_id[a["edge"]]
            cl.add(g.cluster[e.b if a["end"] else e.a])
    real = {c for c in g.clusters if len({e.id for n in g.clusters[c]["nodes"] for e, _ in g.inc[n] if e.cls != "service"}) >= 3}
    nodes = [(g.node[n], c) for c in real for n in g.clusters[c]["nodes"]]
    ct = tree_of([n for n, _ in nodes])
    o = np.array([(n["x"], n["z"]) for n in osm()["node"] if n["t"].get("highway") == "traffic_signals"])
    o = o[in_core(o, -5)]
    dd, jj = ct.query(o)
    sq = tree_of(q)
    need, lone = {}, 0
    for a, dist, j in zip(o, dd, jj):
        if dist < 40:
            need.setdefault(nodes[j][1], a)
        else:
            lone += 1
    ok = {c: c in cl or sq.query(a)[0] < 34 for c, a in need.items()}
    r["OSM"] = {"signal nodes in the core": len(o), "junctions with one": len(need), "of them with a signal here": sum(ok.values()), "missing here": len(ok) - sum(ok.values()),
                "nodes far from any junction": lone, "our junctions without an OSM node within 32 m": int((tree_of(o).query(q)[0] > 32).sum())}

    def streets(c):
        return " & ".join(sorted({e.name for n in g.clusters[c]["nodes"] for e, _ in g.inc[n] if e.name})[:3])
    r["OSM, missing here"] = [f"{streets(c)} ({need[c][0]:.0f},{need[c][1]:.0f})" for c, v in ok.items() if not v]
    far = tree_of(o).query(q)[0] > 32
    r["OSM, only the city has it"] = [f"{s['name']} ({s['x']:.0f},{s['z']:.0f})" for s, f in zip(I, far) if f]
    # faces per approach, and the timing
    n = Counter(h["group"] for h in S["heads"])
    a = [n[a["group"]] for s in I for a in s["approaches"]]
    r["approaches"] = {"all": len(a), "with 0 faces": a.count(0), "1": a.count(1), "2": a.count(2), "3 or more": sum(v > 2 for v in a)}
    cyc = [s["cycle"] for s in I]
    for s in S["intersections"]:
        assert abs(sum(p["green"] + p["yellow"] + p["allred"] for p in s["phases"]) - s["cycle"]) < .01, s["id"]
        h = {a["group"]: a["heading"] for a in s["approaches"]}
        for p in s["phases"]:
            v = [h[x] for x in p["approaches"] if x in h]
            for x in v:
                for y in v:
                    t = abs((np.degrees(x - y) + 180) % 360 - 180)
                    assert t < 33 or t > 147, f"crossing traffic is green together at {s['id']}"
    r["cycle in seconds, shortest and longest"] = [min(cyc), max(cyc)]
    return r


def placement(P) -> dict:
    """Props on the asphalt, in a building, or off the ground."""
    m = masks()
    r = {}
    tot = Counter()
    for k, v in sorted(P.items()):
        x, z = v[:, 0], v[:, 2]
        road, bld = m.curb(x, z) > 0.05, m.in_building(x, z)
        y = H.sample(x, z) + np.where(m.curb(x, z) < 0, CURB_H, 0)
        off = np.abs(v[:, 1] - y) > 0.12
        if k in ("sign", "street_blade"):
            off[:] = False                          # they hang on posts
        tot["props"] += len(v)
        if k not in ON_ROAD:
            tot["on asphalt"] += int(road.sum())
            tot["in a building"] += int(bld.sum())
        else:
            tot["on asphalt by design"] += int(road.sum())
        tot["off the ground"] += int(off.sum())
        if (road.any() and k not in ON_ROAD) or bld.any() or off.any():
            r[k] = {"n": len(v), "asphalt": int(road.sum()), "building": int(bld.sum()), "height": int(off.sum())}
    return {"total": dict(tot), "by kind": r}


def _mesh_height(tile, q):
    """Height of GROUND's asphalt at tile-local points, NaN where there is none."""
    f = OUT / "ground" / f"{tile}.sfm"
    out = np.full(len(q), np.nan)
    if not f.exists():
        return out
    for ms in sfm.read(f):
        if ms["material"] != "asphalt":
            continue
        T = ms["position"][ms["index"].reshape(-1, 3)].astype(float)
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        cell = defaultdict(list)
        lo, hi = np.floor(T[..., [0, 2]].min(1) / 8).astype(int), np.floor(T[..., [0, 2]].max(1) / 8).astype(int)
        for t in range(len(T)):
            for i in range(lo[t, 0], hi[t, 0] + 1):
                for j in range(lo[t, 1], hi[t, 1] + 1):
                    cell[i, j].append(t)
        ij = np.floor(q / 8).astype(int)
        for key in {tuple(k) for k in ij}:
            t = np.array(cell.get(key, []), int)
            s = np.where((ij == key).all(1))[0]
            if not len(t):
                continue
            A, B, C = a[t][:, [0, 2]], b[t][:, [0, 2]], c[t][:, [0, 2]]
            den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
            d = q[s][:, None] - C[None]
            with np.errstate(all="ignore"):
                u = ((B[:, 1] - C[:, 1]) * d[..., 0] + (C[:, 0] - B[:, 0]) * d[..., 1]) / den
                w = ((C[:, 1] - A[:, 1]) * d[..., 0] + (A[:, 0] - C[:, 0]) * d[..., 1]) / den
            e = 1e-4
            y = np.where((u > -e) & (w > -e) & (u + w < 1 + e), u * a[t, 1] + w * b[t, 1] + (1 - u - w) * c[t, 1], np.nan)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out[s] = np.nanmax(np.c_[out[s], np.nanmax(y, 1)], 1)
    return out


def markings(every=9) -> dict:
    """Winding of every triangle, and the clearance above GROUND's asphalt mesh on a sample of the tiles."""
    n = wrong = 0
    gap = []
    ts = list(tiles())
    for k, (i, j) in enumerate(ts):
        f = OUT / "markings" / f"{tile_id(i, j)}.sfm"
        if not f.exists():
            continue
        for ms in sfm.read(f):
            T = ms["position"][ms["index"].reshape(-1, 3)].astype(float)
            area = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 2] - T[:, 0, 2]) - (T[:, 1, 2] - T[:, 0, 2]) * (T[:, 2, 0] - T[:, 0, 0])
            n += len(T)
            wrong += int((area < 0).sum())
            if k % every == 0:
                c = np.concatenate([T.mean(1), T[:, :2].mean(1)])
                c = c[:: max(1, len(c) // 1500)]
                gap.append(c[:, 1] - _mesh_height(tile_id(i, j), c[:, [0, 2]]))
    gap = np.concatenate(gap) if gap else np.zeros(1)
    v = gap[~np.isnan(gap)]
    return {"triangles": n, "wound the wrong way": wrong, "points tested against the asphalt mesh": len(v), "not over asphalt": int(np.isnan(gap).sum()),
            "below the asphalt": int((v < 0).sum()), "clearance in mm at 1/50/99%": (np.percentile(v, [1, 50, 99]) * 1000).round(0).tolist() if len(v) else None}


def numbers() -> dict:
    P = props()
    r = {"stop signs": stop_signs(P), "signals": signals(), "placement": placement(P), "markings": markings(), "counts": {k: len(v) for k, v in sorted(P.items())}}
    f = WORK / "streets/check.json"
    f.write_text(json.dumps(r, indent=1))
    for a, v in r.items():
        for b, w in (v.items() if isinstance(v, dict) and a not in ("counts",) else [("", v)]):
            log(a, "|", b, "|", w if not isinstance(w, list) or len(w) <= 12 else f"{len(w)}: {w[:12]} ...")
    log("written to", f)
    return r


def run(_=None):
    return numbers()


if __name__ == "__main__":
    if sys.argv[1:2] == ["view"]:
        from streets_view import outputs
        outputs(sys.argv[2:])
    else:
        run()
