"""What stands today, and its shape: choose outlines (city 2010, OSM), align them, clean them, cut them into parts.

Result, cached in WORK/bld_shapes.pkl: a list of
  {id, src, mbl, osm (index or -1), poly, parts: [{poly, kind, y1, ridge, axis}], shift, err, h10, post2023}
in the frame of the parcels and curbs.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import rasterio.features as rf
import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

import buildings_data as D
from buildings_align import H5, T5, W5, ShiftField, block_shifts, high_mask
from buildings_outline import LotLines, axis_of, clean, trim_overhang
from buildings_roof import roof_parts
from common import CORE, MARGIN, WORK
from heightfield import H, X0, Z0

WIDE = shapely.box(*CORE).buffer(MARGIN - 20, join_style="mitre")
KEEP = shapely.box(*CORE).buffer(40, join_style="mitre")
PROCS = int(os.environ.get("SF_PROCS", 20))
SKIP_OSM = {"bridge", "construction", "ruins", "ship", "tent", "container", "houseboat", "elevator", "proposed", "no"}
_t0 = time.time()
G: dict = {}  # shared with the worker processes through fork


def log(*a):
    print(f"[{time.time() - _t0:4.0f}s]", *a, flush=True)


def _biggest(g):
    if g.geom_type == "Polygon":
        return g
    return max((q for q in shapely.get_parts(g) if q.geom_type == "Polygon"), key=lambda q: q.area, default=Polygon())


def _areas(g):
    """A valid version of g without the lines and points that make_valid can leave."""
    if g.is_valid and g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    return shapely.union_all([q for q in shapely.get_parts(shapely.get_parts(shapely.make_valid(g))) if q.geom_type == "Polygon"])


def split_strips(g, w=0.2):
    """Take strips narrower than 2w off a polygon. A strip's wall would lie in the wall of the neighbour it runs along, and both would flicker.

    Returns (solid pieces, strips); sharp corners stay."""
    if not g.is_valid:
        g = _biggest(shapely.make_valid(g))
    o = g.buffer(-w, join_style="mitre").buffer(w * 1.02, join_style="mitre")
    s = [q for q in shapely.get_parts(shapely.difference(g, _areas(o), grid_size=0.001)) if q.geom_type == "Polygon" and q.length > 1.6 and 2 * q.area / q.length < 2 * w]
    if not s:
        return [g], []
    r = shapely.make_valid(shapely.simplify(shapely.difference(g, _areas(shapely.union_all(s).buffer(0.002, join_style="mitre")), grid_size=0.01), 0.05))
    r = [orient(q, 1) for q in shapely.get_parts(shapely.get_parts(r)) if q.geom_type == "Polygon" and q.area > 1.0]
    return sorted(r, key=lambda q: -q.area), s


def solid(g):
    """The main piece of a polygon without its strips."""
    r = split_strips(g)[0]
    return r[0] if r else g


def lidar_stats(polys):
    """Share of cells that stand above the ground, and the median height above it, for polygons in the lidar frame."""
    lab = rf.rasterize([(p.buffer(-0.5) if p.area > 25 else p, i + 1) for i, p in enumerate(polys) if not p.buffer(-0.5).is_empty or p.area <= 25],
                       out_shape=(H5, W5), transform=T5, dtype="int32").ravel()
    idx = np.flatnonzero(lab)
    lb = lab[idx] - 1
    h = np.load(WORK / "dsm05.npy", mmap_mode="r").reshape(-1)[idx] - np.load(WORK / "ground_h.npy")[(idx // W5) // 2, (idx % W5) // 2]
    ok = np.isfinite(h)
    lb, h = lb[ok], h[ok]
    n = np.bincount(lb, minlength=len(polys))
    up = np.bincount(lb, h > 2.0, minlength=len(polys)) / np.maximum(n, 1)
    o = np.lexsort((h, lb))
    h = h[o]
    st = np.concatenate([[0], np.cumsum(n)[:-1]])
    med = np.array([h[s + c // 2] if c else np.nan for s, c in zip(st, n)])
    return up, med, n


def choose():
    """City outlines where nothing changed since 2010, OSM outlines where something did."""
    city = [f for f in D.footprints() if WIDE.contains(f["poly"].centroid)]
    osm = [b for b in D.osm()["buildings"] if WIDE.contains(b["poly"].centroid) and b["tags"]["building"] not in SKIP_OSM
           and not (str(b["tags"].get("layer", "0")).startswith("-") and "Transit Center" not in b["tags"].get("name", ""))
           and b["tags"].get("location") != "underground"]
    P, Q = np.array([f["poly"] for f in city]), np.array([b["poly"] for b in osm])
    high = high_mask()
    fc, fo = ShiftField(P, high), ShiftField(Q, high)
    del high

    def move(polys, field):
        c = shapely.centroid(polys)
        s = field.at(shapely.get_x(c), shapely.get_y(c))
        return np.array([translate(p, *t) for p, t in zip(polys, s)])

    # simplify the coverage first, so that shared walls stay shared
    P = np.array([_biggest(p) for p in shapely.coverage_simplify(P, 0.5)])
    ok = shapely.area(P) > 4
    P, city = P[ok], [c for c, k in zip(city, ok) if k]
    P, Q = move(P, fc), move(Q, fo)
    log("aligned to the lidar", len(P), len(Q))
    up, med, n = lidar_stats(P)
    uo, mo, no = lidar_stats(Q)
    h10 = np.array([f["h"] for f in city])
    ap, aq = shapely.area(P), shapely.area(Q)
    changed = (up < 0.6) | ((np.abs(med - h10) > 3.0) & (ap > 60))
    changed &= n > 8
    tree = shapely.STRtree(P)
    i, j = tree.query(Q, predicate="intersects")
    a = shapely.area(shapely.intersection(Q[i], P[j]))
    by_old = np.bincount(i, a * ~changed[j], minlength=len(Q)) / aq
    by_any = np.bincount(i, a, minlength=len(Q)) / aq
    roof = np.array([b["tags"]["building"] == "roof" for b in osm])
    tagged = np.array(["height" in b["tags"] or "building:levels" in b["tags"] for b in osm])
    take = (by_old < 0.4) & (uo > 0.6) & (aq > 9)
    # built after the 2023 flight: OSM knows it, with a height, and the lidar still shows an empty lot
    late = (by_old < 0.2) & (uo <= 0.6) & tagged & ~roof & (aq > 100)
    take |= late
    covered = np.bincount(j, a * take[i], minlength=len(P)) / ap
    keep = (up >= 0.45) & ~(changed & (covered > 0.5)) & ~(covered > 0.75)
    log(f"city {len(P)}: kept {keep.sum()}, gone {((up < 0.45) & (covered < 0.5)).sum()}, replaced {(covered >= 0.5).sum()}; "
        f"OSM taken {take.sum()} (new ground {(take & (by_any < 0.2)).sum()}, after 2023 {late.sum()})")
    out = []
    for k in np.flatnonzero(keep):
        out.append({"id": city[k]["id"], "src": "city", "mbl": city[k]["mbl"], "poly": P[k], "h10": h10[k], "med": float(med[k]), "osm": -1})
    kt = shapely.STRtree([o["poly"] for o in out])
    done = []
    dt = None
    for k in np.flatnonzero(take)[np.argsort(-aq[take])]:
        g = Q[k]
        near = [out[q]["poly"] for q in kt.query(g, predicate="intersects")]
        near += [p for p in done if p.intersects(g)]
        if near:
            g = _biggest(g.difference(shapely.union_all(near)))
        if g.area < 9 or g.area < 0.35 * aq[k]:
            continue
        done.append(g)
        out.append({"id": "o" + osm[k]["id"], "src": "osm", "mbl": None, "poly": g, "h10": None, "med": float(mo[k]), "osm": -1,
                    "late": bool(late[k]), "canopy": bool(roof[k])})
    # tags: the OSM building under each outline
    R = np.array([o["poly"] for o in out])
    qt = shapely.STRtree(Q)
    i, j = qt.query(R, predicate="intersects")
    a = shapely.area(shapely.intersection(R[i], Q[j]))
    for k in np.argsort(a):
        if a[k] > 0.35 * R[i[k]].area or a[k] > 0.5 * aq[j[k]]:
            out[i[k]]["osm"] = int(j[k])
    out = _join_split(out, Q)
    return out, osm, fo


def _join_split(out, Q):
    """The city cuts some big buildings into pieces on one lot; OSM draws them whole: join those."""
    groups = {}
    for k, o in enumerate(out):
        if o["src"] == "city" and o["osm"] >= 0 and o["poly"].area > 60:
            groups.setdefault((o["mbl"], o["osm"]), []).append(k)
    dead = set()
    for (m, q), ks in groups.items():
        if len(ks) < 2:
            continue
        g = shapely.union_all([out[k]["poly"] for k in ks])
        if Q[q].area < 350 or g.intersection(Q[q]).area < 0.75 * max(g.area, Q[q].area):
            continue
        if g.geom_type != "Polygon":
            continue
        k0 = max(ks, key=lambda k: out[k]["poly"].area)
        out[k0]["poly"] = g
        dead |= set(ks) - {k0}
    log("pieces joined:", len(dead))
    return [o for k, o in enumerate(out) if k not in dead]


def place(recs, fo):
    """Shift every block onto its lots; returns the shift field data needed for the OSM parts."""
    parc = D.parcels()
    lots = LotLines([p["poly"] for p in parc.values()])
    blocks = [b for b in D.curbs()["blocks"] if b.area > 1500 and WIDE.buffer(200).contains(b.centroid)]
    # the largest rings can hold others (the city outline): use the innermost
    P = np.array([r["poly"] for r in recs])
    raw, wt = block_shifts(blocks, shapely.simplify(P, 0.4), lots)
    cen = np.array([[b.centroid.x, b.centroid.y] for b in blocks])
    good = wt > 60
    med = np.zeros_like(raw)
    for b in range(len(blocks)):
        near = np.argsort(np.hypot(*(cen - cen[b]).T) + 1e6 * ~good)[:12]
        med[b] = np.median(raw[near], 0)
    off = np.hypot(*(raw - med).T) > 0.7
    raw[off | ~good] = med[off | ~good]
    log(f"block shifts: median {np.median(raw[good], 0).round(2)}, {off.sum()} of {good.sum()} blocks fell back to their surroundings")
    c = shapely.centroid(P)
    bt = shapely.STRtree(blocks)
    i, j = bt.query(c, predicate="intersects")
    home = np.full(len(P), -1)
    areas = np.array([b.area for b in blocks])
    for a, b in zip(i, j):
        if home[a] < 0 or areas[b] < areas[home[a]]:
            home[a] = b
    lost = np.flatnonzero(home < 0)
    if len(lost):
        home[lost] = bt.nearest(c[lost])
    for k, r in enumerate(recs):
        r["shift"] = tuple(float(v) for v in raw[home[k]])
        r["block"] = int(home[k])
        r["poly"] = translate(r["poly"], *r["shift"])
    return parc, lots


def sampler(shift, under=None):
    """Heights and their weights at points. under: outline of a small house; what stands over it with gaps, a tree or a mast, is cut off at the
    height where most of the last returns lie."""
    hi, mu, lo = G["hi"], G["mu"], G["lo"]

    def cell(x, z):
        return (np.clip(np.rint((z - shift[1] - Z0) * 2).astype(int), 0, H5 - 1), np.clip(np.rint((x - shift[0] - X0) * 2).astype(int), 0, W5 - 1))

    top = np.inf
    if under is not None:
        b = under.bounds
        x, z = np.meshgrid(np.arange(b[0], b[2] + .5, .5), np.arange(b[1], b[3] + .5, .5))
        m = shapely.contains_xy(under.buffer(-0.4), x, z)
        c = cell(x[m], z[m])
        if m.sum() > 8 and np.mean((mu[c] > 90) & (hi[c] - lo[c] > 3)) > 0.15:
            top = max(np.nanpercentile(lo[c], 80) + 0.5, _local_ground(under) + 2.8)

    def sample(x, z):
        c = cell(x, z)
        h = hi[c]
        return np.where((mu[c] > 90) & (h - lo[c] > 3), np.minimum(h, top), h), np.where(mu[c] > 110, 0.4, 1.0)
    return sample


def _outlines(ids):
    """Clean the outlines of one block and take out the overlaps that cleaning made."""
    recs, land, lots = G["recs"], G["land"], G["lots"]
    out = {}
    for k in ids:
        r = recs[k]
        p = r["poly"]
        if r["src"] == "osm":
            g, ok = orient(_biggest(shapely.make_valid(shapely.simplify(trim_overhang(p, land[r["block"]], 1.6), 0.15))), 1), True
        else:
            g, ok = clean(p, lots, land[r["block"]])
        out[k] = [shapely.set_precision(g, 0.01), ok]
    ks = list(out)
    t = shapely.STRtree([out[k][0] for k in ks])
    i, j = t.query([out[k][0] for k in ks], predicate="intersects")
    for a, b in zip(i, j):
        if a >= b:
            continue
        A, B = out[ks[a]][0], out[ks[b]][0]
        ov = (A.intersection(B) if A.is_valid and B.is_valid else _areas(A).intersection(_areas(B))).area
        if ov < 0.02:
            continue
        # the overlap goes to the building whose outline needed no fallback, else to the smaller one
        lose, win = (a, b) if (out[ks[a]][1], -A.area) < (out[ks[b]][1], -B.area) else (b, a)
        L, W = out[ks[lose]][0], out[ks[win]][0]
        g = _biggest(shapely.make_valid(L.difference(W)))
        n = g.buffer(-0.15, join_style="mitre").buffer(0.15, join_style="mitre")
        n = _biggest(n)
        out[ks[lose]][0] = n if n.area > 0.9 * g.area else g
    _close_gaps(out)
    res = []
    for k, (g, ok) in out.items():
        g = solid(_biggest(shapely.make_valid(shapely.remove_repeated_points(g, 0.05))))
        if g.area > 4:
            res.append((k, orient(g, 1), ok))
    return res


def _close_gaps(out, width=0.55):
    """Give the slits between neighbours to the one with the longer wall on them, so that rows of houses have no holes."""
    ks = list(out)
    for k in ks:
        if not out[k][0].is_valid:                       # taking an overlap out can pinch an outline
            out[k][0] = _biggest(shapely.make_valid(out[k][0]))
    P = np.array([out[k][0] for k in ks])
    u = shapely.union_all(P)
    c = u.buffer(width / 2, join_style="mitre").buffer(-width / 2, join_style="mitre")
    gaps = [q for q in shapely.get_parts(shapely.difference(_areas(c), _areas(u.buffer(0.001)), grid_size=0.0005)) if q.geom_type == "Polygon" and q.area > 0.12]
    if not gaps:
        return
    tree = shapely.STRtree(P)
    for q in gaps:
        w = _areas(q.buffer(0.03, join_style="mitre"))
        near = tree.query(w, predicate="intersects")
        if len(near) < 2:
            continue
        ln = [shapely.intersection(_areas(out[ks[i]][0]), w, grid_size=0.001).area for i in near]
        i = near[int(np.argmax(ln))]
        g = _biggest(shapely.union_all([out[ks[i]][0], q.buffer(0.015, join_style="mitre")], grid_size=0.01))
        for j in near:
            if j != i:
                g = _biggest(shapely.difference(_areas(g), _areas(out[ks[j]][0])))
        g = shapely.simplify(g, 0.08)
        if g.is_valid and g.area > 0.95 * out[ks[i]][0].area:
            out[ks[i]][0] = g


def _apart(recs):
    """Take overlaps between buildings of different blocks out of the smaller one."""
    P = np.array([r["poly"] for r in recs])
    i, j = shapely.STRtree(P).query(P, predicate="intersects")
    m = i < j
    i, j = i[m], j[m]
    ov = shapely.area(shapely.intersection(P[i], P[j]))
    n = 0
    dead = set()
    for a, b in zip(i[ov > 0.05], j[ov > 0.05]):
        s, w = (a, b) if recs[a]["poly"].area < recs[b]["poly"].area else (b, a)
        g = solid(_biggest(shapely.make_valid(recs[s]["poly"].difference(recs[w]["poly"]))))
        n += 1
        if g.area < 0.3 * recs[s]["poly"].area or g.area < 4:
            dead.add(int(s))
        else:
            recs[s]["poly"] = orient(g, 1)
    log(f"overlaps taken out: {n}, {len(dead)} outlines swallowed")
    return [r for k, r in enumerate(recs) if k not in dead]


CLEAR = 5.2  # m: clearance of buildings that really span a street
# streets in tunnels: the buildings above them stand on the hill
TUNNELS = [shapely.box(-130, 1995, 430, 2130), shapely.box(770, 1480, 850, 1800)]
# streets that pass under a building or a footbridge between buildings
UNDER = {"01ST ST": 9, "FREMONT ST": 9, "BEALE ST": 9, "MAIN ST": 9, "MINNA ST": 5, "NATOMA ST": 5, "WEBSTER ST": 10, "FRONT ST": 8, "DAVIS ST": 8,
         "DRUMM ST": 8, "BATTERY ST": 8, "CLAY ST": 8, "SACRAMENTO ST": 8, "ICEHOUSE ALY": 5}


def road_conflicts(recs):
    """Trim walls that touch the road, drop kiosks and platforms that stand on it, and note where a building spans a street."""
    road = D.road_pieces()
    if not len(road):
        log("no road surface yet: buildings are not checked against it")
        return recs
    tree = shapely.STRtree(road)
    lines = [(c["line"], UNDER[c["streetname"]]) for c in D.centerlines() if c["streetname"] in UNDER]
    P = np.array([r["poly"] for r in recs])
    i, j = shapely.STRtree(P).query([q[0] for q in lines], predicate="intersects")
    under = {}
    for a, b in zip(i, j):
        if lines[a][0].intersection(P[b]).length > 6.5:
            under.setdefault(int(b), []).append(lines[a][0].buffer(lines[a][1], cap_style="flat"))
    for b, q in under.items():
        recs[b]["span"] = shapely.union_all(q)
    out, n = [], {"trimmed": 0, "dropped": 0, "spanning": 0}
    for r in recs:
        g = r["poly"]
        ids = tree.query(g, predicate="intersects")
        if len(ids) and not any(t.contains(g.centroid) for t in TUNNELS):
            q = [c for c in shapely.get_parts(shapely.union_all(road[ids]).intersection(g)) if c.geom_type == "Polygon" and c.area > 0.05]
            a = sum(c.area for c in q)
            if a > 0.55 * g.area and not r.get("canopy") and (g.area < 130 or r["med"] < 5):
                n["dropped"] += 1
                G.setdefault("dropped", []).append((r["id"], r["tags"].get("name"), round(g.area), [round(v) for v in g.centroid.coords[0]]))
                continue
            if q and not r.get("canopy"):
                thin = [c for c in q if c.buffer(-1.25).is_empty]
                if thin:
                    h = _biggest(g.difference(shapely.union_all(thin).buffer(0.05, join_style="mitre")))
                    if h.area > 0.6 * g.area:
                        r["poly"] = orient(solid(_biggest(shapely.simplify(h, 0.05))), 1)
                        n["trimmed"] += 1
                deep = [c for c in q if not c.buffer(-1.25).is_empty]
                if deep:
                    r["span"] = shapely.union_all([*[c.buffer(0.4, join_style="mitre") for c in deep], *([r["span"]] if "span" in r else [])])
        n["spanning"] += "span" in r
        out.append(r)
    log("against the road:", n, "dropped:", G.get("dropped"), "spanning:", [(r["id"], r["tags"].get("name"), round(r["span"].area)) for r in out if "span" in r])
    return out


def _lift(parts, span, ground):
    """Raise the underside of what hangs over a street."""
    out = []
    for p in parts:
        over = p["poly"].intersection(span)
        if over.area < 4:
            out.append(p)
            continue
        c = over.centroid
        low = max(ground, float(H.sample(c.x, c.y)))
        top = p["ridge"] or p["y1"]
        for q in shapely.get_parts(p["poly"].difference(span)):
            if q.geom_type == "Polygon" and q.area > 3 and not q.buffer(-0.4).is_empty:
                out.append(p | {"poly": q})
        for q in shapely.get_parts(over):
            if q.geom_type != "Polygon" or q.area < 3 or top - low < 3.4:
                continue
            out.append(p | {"poly": q, "y0": low + CLEAR if p["y1"] - low > CLEAR + 1.5 else p["y1"] - 1.2})
    return out


def _regions(outline, parts):
    """OSM building parts -> disjoint regions in plan, the highest part on top."""
    rest, out = outline, []
    for p in sorted(parts, key=lambda p: -p["h"]):
        g = p["poly"].intersection(rest)
        for q in shapely.get_parts(g):
            if q.geom_type == "Polygon" and q.area > 6 and not q.buffer(-0.7).is_empty:
                out.append(q)
        rest = rest.difference(p["poly"].buffer(0.02, join_style="mitre"))
    for q in shapely.get_parts(rest):
        if q.geom_type == "Polygon" and q.area > 3 and not q.buffer(-0.5).is_empty:
            out.append(q)
    return out


def _hand_over(parts):
    """Give strips of a part that run along another part to that one; drop those that run along nothing."""
    out, loose = [], []
    for p in parts:
        r, s = split_strips(p["poly"])
        out += [p | {"poly": q} for q in r]
        loose += [(q, p.get("y0")) for q in s]
    for s, y0 in loose:
        w = s.buffer(0.03, join_style="mitre")
        c = [w.intersection(_areas(p["poly"])).area if p.get("y0") == y0 else 0 for p in out]
        if not c or max(c) < 0.03 * 0.4 * s.length / 2:
            continue
        i = int(np.argmax(c))
        g = shapely.union_all([out[i]["poly"], s.buffer(0.015, join_style="mitre")], grid_size=0.01)
        for j, p in enumerate(out):
            if j != i:
                g = shapely.difference(_areas(g), _areas(p["poly"]), grid_size=0.01)
        g = _biggest(shapely.make_valid(shapely.simplify(g, 0.05)))
        if g.area >= out[i]["poly"].area - 0.05 and not split_strips(g)[1]:
            out[i] = out[i] | {"poly": orient(g, 1)}
    return out


WELLS = [w | {"poly": orient(shapely.Polygon(w["ring"]), 1)} for w in json.loads(Path(__file__).with_name("buildings_wells.json").read_text())]


def _wells(r, parts):
    """Holes that the lidar can't tell from a roof, because something stands in them (buildings_wells.json): cut out of every part, with a flat roof on their floor."""
    for w in WELLS:
        if r["mbl"] != w["mbl"] or not r["poly"].intersects(w["poly"]):
            continue
        out = [p | {"poly": q} for p in parts for q in shapely.get_parts(shapely.difference(_areas(p["poly"]), w["poly"], grid_size=0.01)) if q.geom_type == "Polygon" and q.area > max(2.0, 0.02 * p["poly"].area)]
        floor = _biggest(shapely.intersection(_areas(r["poly"]), w["poly"], grid_size=0.01))
        log(f"well in {r['id']}: {floor.area:.0f} m2 at {w['floor']} m, parts {len(parts)} -> {len(out) + 1}")
        parts = [p | {"poly": orient(p["poly"], 1)} for p in out] + [{"poly": orient(floor, 1), "kind": "flat", "y1": w["floor"], "ridge": None, "dir": None}]
    return parts


def _parts(k):
    k, parts, err, ground = _parts_of(k)
    if parts and "span" in G["recs"][k]:
        parts = _lift(parts, G["recs"][k]["span"], ground)
    parts = _wells(G["recs"][k], _hand_over(parts))
    for p in parts:
        # rounding must not break a ring
        p["poly"] = _biggest(shapely.make_valid(shapely.simplify(shapely.set_precision(p["poly"], 0.01), 0.04)))
        if p["ridge"] is not None and p["poly"].area:  # eaves of a steep roof on a slope can end up in the ground
            p["y1"] = min(max(p["y1"], _local_ground(p["poly"]) + 1.0), p["ridge"])
    parts = [p for p in parts if p["poly"].area > 1.0 and (p["ridge"] or p["y1"]) - _local_ground(p["poly"]) > 1.8]
    return k, parts, err, ground


def _local_ground(g):
    q = np.asarray(g.exterior.coords)
    return float(H.sample(q[:, 0], q[:, 1]).min())


def _parts_of(k):
    r = G["recs"][k]
    g = r["poly"]
    pts = np.asarray(g.exterior.coords)
    ground = float(H.sample(pts[:, 0], pts[:, 1]).min())
    if r.get("late"):
        t = r["tags"]
        h = float(str(t.get("height", "0")).split()[0].rstrip("m") or 0) if "height" in t else 0
        h = h or 3.4 * float(str(t.get("building:levels", "3")).split(";")[0]) + 1.5
        return k, [{"poly": g, "kind": "flat", "y1": ground + h, "ridge": None, "dir": None}], None, ground
    A = g.area
    s = sampler(r["shift"], g if A < 700 else None)
    n = int(min(26, 6 + A / 130))
    lam = 6 + 0.005 * A
    th = axis_of(pts[:-1])
    slopes = (A < 1800 and r["med"] < 45) or "church" in str(r.get("tags"))
    parts, err = roof_parts(g, th, s, ground, n, lam, slopes)
    op = [p for p in G["oparts"].get(k, [])]
    if op and err is not None:
        cover = shapely.union_all([p["poly"] for p in op]).intersection(g).area / A
        if cover > 0.3:
            alt, e2, w2 = [], 0.0, 0.0
            for q in _regions(g, op):
                pp, e = roof_parts(q, th, s, ground, max(2, int(n * q.area / A) + 1), lam * 1.5, slopes, rim=0.6)
                if e is None:
                    continue
                alt += pp
                e2 += e * q.area
                w2 += q.area
            if alt and w2 > 0.7 * A and e2 / w2 < err + 0.15:
                r2 = [p for p in alt if p["poly"].area > 2]
                return k, r2, e2 / w2, ground
    return k, parts, err, ground


def build(reuse=False):
    ctx = get_context("fork")
    stage = WORK / "bld_stage1.pkl"
    if reuse and stage.exists():
        recs, osm, fo, parc, lots = pickle.loads(stage.read_bytes())
    else:
        recs, osm, fo = choose()
        parc, lots = place(recs, fo)
        stage.write_bytes(pickle.dumps((recs, osm, fo, parc, lots), 5))
    recs = [r for r in recs if KEEP.contains(r["poly"].centroid)]
    for r in recs:
        r["tags"] = osm[r["osm"]]["tags"] if r["osm"] >= 0 else {}
        if r["tags"].get("building") == "roof" and r["med"] < 12:
            r["canopy"] = True
    log("placed", len(recs))
    # private land of each block: lots that have an owner's line towards the street
    pp = np.array([p["poly"] for p in parc.values()])
    pt = shapely.STRtree(pp)
    byb = {}
    for k, r in enumerate(recs):
        byb.setdefault(r["block"], []).append(k)
    blocks = {b: shapely.box(*shapely.total_bounds([recs[k]["poly"] for k in ks])).buffer(5) for b, ks in byb.items()}
    G.update(recs=recs, lots=lots, land={b: shapely.union_all(pp[pt.query(g, predicate="intersects")]).buffer(0.02) for b, g in blocks.items()},
             hi=np.load(WORK / "dsm05.npy", mmap_mode="r"), lo=np.load(WORK / "low05.npy", mmap_mode="r"), mu=np.load(WORK / "multi05.npy", mmap_mode="r"))
    with ProcessPoolExecutor(PROCS, ctx) as ex:
        res = [q for part in ex.map(_outlines, byb.values(), chunksize=4) for q in part]
    good = 0
    alive = []
    for k, g, ok in res:
        recs[k]["poly"], recs[k]["clean"] = g, ok
        good += ok
        alive.append(k)
    recs = road_conflicts(_apart([recs[k] for k in sorted(alive)]))
    G["recs"] = recs
    log(f"outlines: {len(recs)}, cleaned {good}, corners {sum(len(r['poly'].exterior.coords) - 1 for r in recs)}")
    # OSM parts in the same frame
    P = np.array([r["poly"] for r in recs])
    tree = shapely.STRtree(P)
    oparts = {}
    for p in D.osm()["parts"]:
        c = p["poly"].centroid
        if not KEEP.contains(c):
            continue
        s = fo.at(c.x, c.y)
        q0 = translate(p["poly"], *s)
        for k in tree.query(q0, predicate="intersects"):
            q = translate(q0, *recs[k]["shift"])
            if q.intersection(P[k]).area > 0.6 * q.area:
                t = p["tags"]
                try:
                    h = float(str(t.get("height", "")).split(" ")[0].rstrip("m") or 0) or 3.5 * float(t.get("building:levels", 0))
                except ValueError:
                    h = 0
                oparts.setdefault(int(k), []).append({"poly": q, "h": h, "tags": t})
                break
    G["oparts"] = oparts
    log("buildings with OSM parts:", len(oparts))
    order = sorted(range(len(recs)), key=lambda k: -recs[k]["poly"].area)
    with ProcessPoolExecutor(PROCS, ctx) as ex:
        for k, parts, err, ground in ex.map(_parts, order, chunksize=16):
            recs[k]["parts"], recs[k]["err"], recs[k]["ground"] = parts, err, ground
    n0 = len(recs)
    recs = [r for r in recs if r["parts"]]
    log(f"roofs done: {sum(len(r['parts']) for r in recs)} parts; {n0 - len(recs)} outlines without anything above the ground")
    with open(WORK / "bld_shapes.pkl", "wb") as f:
        pickle.dump(recs, f, 5)
    e = np.array([r["err"] for r in recs if r["err"] is not None])
    log("roof error, m (mean absolute, capped at 2):", np.percentile(e, [10, 50, 90, 99]).round(2))
    return recs


if __name__ == "__main__":
    import sys

    build("--reuse" in sys.argv)
