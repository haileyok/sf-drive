"""Front yards: level or terraced beds behind a low wall at the sidewalk, with walks, steps and drives through them.

  python ground_yards.py            # after ground_curbs.py, before ground_classes.py -> WORK/ground_yards_plan.pkl

`plan` finds, for every parcel whose house stands back from the sidewalk, the strip between lot line and facade and cuts it into
flat faces: beds (one to three terraces, and sections where the street is steep), treads, landings, drives. Doors, stairs and
garages come from WORK/lotline.json (BUILDINGS). ground_classes.py puts the faces into the partition: a face's `block` is
-(10 + its number). `levels` (called by ground_surface.py) then sets the heights against the finished sidewalk and makes the
walls: WORK/ground_yards.pkl

  yards  [dict]   o, t, n   corner on the lot line, direction along it (lot on the left), direction into the lot
                  len, D    size; a, b: sidewalk height a + b u; T, by: the top terrace's height T + by u
  faces  [dict]   yard, kind (bed, flush, walk, tread, landing, drive, floor, gap: under a flight of the house), name (mesh), coef: height = c0 + c1 u + c2 d + c3 u d
                  with u, d metres along t and n from o. All heights are true surface heights
"""
from __future__ import annotations

import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
import shapely
from shapely.geometry import Polygon

from common import CORE, OUT, WORK
from ground_curbs import parcels, parts
from ground_io import put
from heightfield import NX, NZ, X0, Z0

CURB_H = 0.15
PROCS = int(os.environ.get("SF_PROCS", 18))
DMAX, DMIN = 8.0, 0.7          # setbacks that count as a front yard
LMIN = 2.2                     # shortest front
RISER, TREAD, STEEPEST = 0.17, 0.29, 0.24
WALL = 1.25                    # a higher front gets a second terrace where there is room
UNDER = 0.3                    # the beds run on under the facade
_g = {}


def bil(H, p):
    fx, fz = np.clip(p[..., 0] - X0, 0, NX - 1.001), np.clip(p[..., 1] - Z0, 0, NZ - 1.001)
    i, k = fx.astype(int), fz.astype(int)
    u, v = fx - i, fz - k
    return (H[k, i] * (1 - u) + H[k, i + 1] * u) * (1 - v) + (H[k + 1, i] * (1 - u) + H[k + 1, i + 1] * u) * v


def houses():
    """Footprints as they are drawn, from public/data/buildings."""
    out = []
    for f in sorted((OUT / "buildings").glob("*_*.json")):
        try:
            i, j = map(int, f.stem.split("_"))
        except ValueError:
            continue
        for b in json.loads(f.read_text())["buildings"]:
            for p in b["parts"]:
                if p["y0"] > b["base"] + 1.5:
                    continue
                r = np.array(p["ring"], float).reshape(-1, 2) + [i * 256, j * 256]
                if len(r) >= 3:
                    g = Polygon(r)
                    out.append(g if g.is_valid else shapely.make_valid(g))
    return [q for g in out for q in parts(g)]


def entries():
    f = WORK / "lotline.json"
    if not f.exists():
        print("no lotline.json: yards without walks", flush=True)
        return []
    d = json.loads(f.read_text())
    return d if isinstance(d, list) else d.get("records") or d.get("entries") or []


def _init():
    _g["h"] = np.load(WORK / "ground_h.npy", mmap_mode="r")


def _fronts(P, others):
    """Straight pieces of the parcel's edge that no other parcel shares: [(start, direction, length)], parcel on the left."""
    ring = np.asarray(shapely.geometry.polygon.orient(P).exterior.simplify(0.15).coords)
    out = []
    near = shapely.unary_union(others).buffer(0.25) if others else shapely.Polygon()
    for a, b in zip(ring[:-1], ring[1:]):
        v = b - a
        L = np.hypot(*v)
        if L < LMIN:
            continue
        t = v / L
        free = shapely.LineString([a, b]).difference(near) if others else shapely.LineString([a, b])
        for g in parts(free, "LineString"):
            c = (np.asarray(g.coords) - a) @ t
            if c[-1] - c[0] >= LMIN:
                # shared corners were cut by the buffer: give them back
                u0, u1 = (0.0 if c[0] < 0.6 else c[0]), (L if c[-1] > L - 0.6 else c[-1])
                out.append((a + t * u0, t, u1 - u0))
    return out


def _parcel(k):
    P, H, others, ent, blk = _g["jobs"][k]
    h = _g["h"]
    yards, used = [], []
    house = shapely.unary_union(H) if H else None
    if house is None or house.is_empty:
        return []
    shapely.prepare(house)
    for o, t, L in _fronts(P, others):
        n = np.array([-t[1], t[0]])
        # paving outside, up to a kerb
        q = shapely.Point(*(o + t * L / 2 - n * 0.8))
        if not any(b.contains(q) and b.exterior.distance(q) < 14 for b in blk):
            continue
        us = np.arange(0.25, L, 0.5)
        rays = shapely.linestrings(np.stack([o + t * us[:, None] - n * 0.1, o + t * us[:, None] + n * (DMAX + 1.5)], 1))
        x = shapely.intersection(rays, house)
        hit = ~shapely.is_empty(x)
        d = np.full(len(us), np.inf)
        d[hit] = shapely.distance(shapely.points((o + t * us[:, None])[hit]), x[hit])
        ok = d <= DMAX
        if ok.mean() < 0.45 or (d[ok] > DMIN).mean() < 0.3:
            continue
        D = float(np.percentile(d[ok], 95))
        if D < DMIN:
            continue
        # sections: level beds step down a steep street
        foot = bil(h, o + t * us[:, None] - n * 1.0)
        b, a = np.polyfit(us, foot, 1) if len(us) > 2 else (0.0, foot.mean())
        m = int(np.clip(np.ceil(L * abs(b) / 1.4), 1, 12)) if L > 9 else 1
        m = max(m, int(np.ceil(L / 25)))
        for s in range(m):
            u0, u1 = L * s / m, L * (s + 1) / m
            oo, ln = o + t * u0, u1 - u0
            sec = [i for i in range(len(us)) if u0 <= us[i] < u1 and ok[i]]
            if not sec:
                continue
            strip = Polygon([oo - n * 0.4, oo + t * ln - n * 0.4, oo + t * ln + n * (D + 0.4), oo + n * (D + 0.4)])
            # the partition's lots reach a little beyond the parcel at the street
            brow = Polygon([oo - n * 0.6, oo + t * ln - n * 0.6, oo + t * ln + n * 0.3, oo + n * 0.3])
            strip = strip.union(brow)
            body = shapely.unary_union([strip.intersection(P), brow]).difference(shapely.unary_union(others)) if others else strip.intersection(P.union(brow))
            for e in used:
                body = body.difference(e)
            free = body.difference(house.buffer(-UNDER, join_style="mitre"))
            free = shapely.unary_union([p for p in parts(free.buffer(-0.1).buffer(0.1, join_style="mitre")) if p.area > 0.8]).intersection(body)
            if free.is_empty or free.area < 1.0:
                continue
            y = dict(o=oo, t=t, n=n, len=ln, D=D, k=k)
            if _design(y, h, house):
                y["faces"] = _cut(y, free, body, [r for r in ent if (r["n"] @ n) < -0.7])
                yards.append(y)
                used.append(strip)
    return yards


def _design(y, h, house):
    """The ground at the house, and from it terraces and sections, with the sidewalk's height as the lidar has it."""
    o, t, n, L, D = y["o"], y["t"], y["n"], y["len"], y["D"]
    us = np.arange(0.4, L, 0.5)
    lo, hi = (max(0.9, D - 1.7), D - 0.2) if D > 1.6 else (0.6 * D, 0.9 * D)
    ds = np.arange(lo, hi + 0.01, 0.4)
    q = (o + t * us[:, None])[:, None] + n * ds[None, :, None]
    q = q.reshape(-1, 2)
    q = q[~shapely.contains_xy(house, *q.T)]
    if not len(q):
        return False
    y["L"] = float(np.median(bil(h, q)))
    foot = bil(h, o + t * us[:, None] - n * 1.0) + 0.0
    y["b"], y["a"] = np.polyfit(us, foot, 1) if len(us) > 2 else (0.0, float(foot.mean()))
    _level(y)
    return abs(y["L"] - y["a"] - y["b"] * L / 2) < 7


def _level(y):
    """T, by, kind and the number of terraces from a, b, L (heights), len and D."""
    L, D, a, b = y["len"], y["D"], y["a"], y["b"]
    f = lambda u: a + b * u
    mid, by = L / 2, float(np.clip(b, -0.06, 0.06))
    y["by"] = by
    m = y["L"] - f(mid)
    ends = np.array([0.0, L])
    if m < -0.45:
        y["kind"], y["nt"], y["T"] = "sunk", 1, y["L"] - by * mid
        return
    up = ends[np.argmax((b - by) * ends)]
    T = max(y["L"] - by * mid, f(up) - by * up)
    rise = T + by * ends - f(ends)
    if rise.max() < 0.26:
        y["kind"], y["nt"], y["T"], y["by"] = "flush", 1, a + max(min(m, 0.25), -0.02 * D), b
        return
    y["kind"], y["T"] = "raised", T
    room = max(int(D / 1.0), 1)
    y["nt"] = min(1 if rise.max() <= WALL else 2 if rise.mean() < 2.5 else 3, room)


def _cut(y, free, body, ent):
    """Faces of a yard: [dict(poly, kind, name, ...)], beds last so that walks are cut out of them."""
    o, t, n, L, D = y["o"], y["t"], y["n"], y["len"], y["D"]
    rnd = np.random.default_rng(int(abs(o @ [131, 57]) * 100) % (1 << 31))
    y["seed"] = int(rnd.integers(1 << 30))
    bed = "path" if rnd.random() < (0.5 if D < 1.3 else 0.28) else "lot"
    box = lambda u0, u1, d0, d1: Polygon([o + t * u0 + n * d0, o + t * u1 + n * d0, o + t * u1 + n * d1, o + t * u0 + n * d1])
    faces, taken = [], []

    def add(p, **k):
        for e in taken:
            p = p.difference(e)
        for q in parts(p):
            if q.area > 0.02:
                faces.append(dict(poly=q, **k))

    f = lambda u: y["a"] + y["b"] * u
    for r in sorted(ent, key=lambda r: r["kind"] == "garage"):
        q = r["p"] - o
        u, df = float(q @ t), float(q @ n)
        whole_flight = r["kind"] == "stairs" and (r.get("out") or 0) > df - 0.45      # their steps reach the sidewalk
        hw = r["w"] / 2 + (0.0 if whole_flight else 0.25 if r["kind"] == "garage" else 0.1)
        if u + hw < 0 or u - hw > L or not -0.2 < df < D + 1.5 or df < 0.25:
            continue
        # narrow leftovers beside a walk belong to it
        u0, u1 = u - hw, u + hw
        u0, u1 = (0.0 if u0 < 0.35 else u0), (L if u1 > L - 0.35 else u1)
        inner = df + 1.6
        whole = both_(box(u0, u1, -0.6, inner), body)
        if whole.is_empty:
            continue
        e = dict(u=u, df=df, out=float(r.get("out") or 0.0), y=r.get("y"), id=r.get("id"))
        part = lambda d0, d1: both_(box(u0, u1, d0, d1), body)
        if r["kind"] == "garage":
            add(part(-0.6, df), kind="drive", name="path", **e)
            add(part(df, inner), kind="floor", name="path", **e)
        elif whole_flight:
            add(part(-0.6, inner), kind="gap", name="path", **e)
        else:
            H = y["T"] + y["by"] * u - f(u)
            avail = df - e["out"] - (0.5 if e["out"] > 0 else 0.35)
            if y["kind"] == "sunk":
                H = -abs(H)
            if y["kind"] == "flush" or abs(H) < 0.07:
                add(part(-0.6, inner), kind="walk", name="path", **e)
            else:
                k = max(int(np.ceil(abs(H) / 0.185)), 1)
                if (k - 1) * STEEPEST > max(avail, 0):              # no room: the landing stays lower
                    k = int(max(avail, 0) / STEEPEST) + 1
                tr = min(TREAD, max(avail, 0) / (k - 1)) if k > 1 else TREAD
                e["n"] = k
                for i in range(k - 1):
                    add(part(-0.6 if i == 0 else i * tr, (i + 1) * tr), kind="tread", name="path", i=i, **e)
                add(part((k - 1) * tr if k > 1 else -0.6, inner), kind="landing", name="path", **e)
        taken.append(whole)
    nt = y["nt"]
    for k in range(nt):
        d0, d1 = -0.6 if k == 0 else D * k / nt, D + 0.5 if k == nt - 1 else D * (k + 1) / nt
        add(both_(box(-0.01, L + 0.01, d0, d1), free), kind="flush" if y["kind"] == "flush" else "bed", name=bed, k=k)
    return faces


def both_(a, b):
    try:
        return a.intersection(b)
    except shapely.errors.GEOSException:
        return shapely.intersection(shapely.make_valid(a), shapely.make_valid(b), grid_size=0.001)


def plan():
    D = pickle.load(open(WORK / "ground_faces.pkl", "rb"))
    blocks = [f for f, l in zip(D["faces"], D["label"]) if l in ("block", "sliver")]
    # condominiums are drawn many times over
    P = {(*np.round(shapely.get_coordinates(shapely.centroid(q))[0], 1), round(q.area)): q for g, _ in parcels() for q in parts(g) if 25 < q.area < 6000}
    P = list(P.values())
    H = houses()
    ent = []
    for r in entries():
        n = np.array([r["nx"], r["nz"]], float)
        ent.append(dict(r, p=np.array([r["x"], r["z"]], float), n=n / np.hypot(*n), w=float(r["w"])))
    tp, th, tb = shapely.STRtree(P), shapely.STRtree(H), shapely.STRtree(blocks)
    te = shapely.STRtree([shapely.Point(*(r["p"] + r["n"] * 0.3)) for r in ent]) if ent else None
    core = shapely.box(*CORE)
    jobs = []
    for g in P:
        if not g.intersects(core):
            continue
        near = [P[i] for i in tp.query(g.buffer(0.3)) if P[i] is not g]
        hs = [H[i] for i in th.query(g, predicate="intersects")]
        # parcels of one building on several lots, and condominiums drawn twice, are not neighbours but copies
        near = [] if not hs else [q for q in near if q.intersection(g).area < 0.5 * min(q.area, g.area)]
        es = [ent[i] for i in te.query(g.buffer(0.6), predicate="intersects")] if ent else []
        jobs.append((g, hs, near, es, [blocks[i] for i in tb.query(g)]))
    _g["jobs"] = jobs
    with Pool(PROCS, _init) as pool:
        res = pool.map(_parcel, range(len(jobs)), chunksize=32)
    yards = [y for r in res for y in r]
    faces, seen = [], None
    for k, y in enumerate(yards):
        for f in y.pop("faces"):
            f["yard"] = k
            faces.append(f)
    put(WORK / "ground_yards_plan.pkl", dict(yards=yards, faces=faces))
    kinds = {}
    for f in faces:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    ty = {}
    for y in yards:
        ty[y["kind"], y["nt"]] = ty.get((y["kind"], y["nt"]), 0) + 1
    print(f"{len(yards)} front yards on {len(jobs)} parcels, setback median {np.median([y['D'] for y in yards]):.1f} m; {len(ent)} doors and garages; faces {kinds}; {ty}")


# ---- heights -------------------------------------------------------------------------------------------------------

def height(f, y, p):
    """Height of face f of yard y at points p, and its slope (n, 2)."""
    q = p - y["o"]
    u, d = q @ y["t"], q @ y["n"]
    c = f["coef"]
    return c[0] + c[1] * u + c[2] * d + c[3] * u * d, (c[1] + c[3] * d)[:, None] * y["t"] + (c[2] + c[3] * u)[:, None] * y["n"]


def levels(street):
    """Heights for all faces against the finished sidewalks `street` (road level). Writes and returns WORK/ground_yards.pkl."""
    Y = pickle.load(open(WORK / "ground_yards_plan.pkl", "rb"))
    for y in Y["yards"]:
        us = np.arange(0.25, y["len"], 0.5)
        foot = bil(street, y["o"] + y["t"] * us[:, None] - y["n"] * 0.05) + CURB_H
        kind, nt = y["kind"], y["nt"]
        y["b"], y["a"] = (float(v) for v in np.polyfit(us, foot, 1)) if len(us) > 2 else (0.0, float(foot.mean()))
        _level(y)
        if (y["kind"] == "flush") != (kind == "flush"):         # the plan's faces were cut for the other kind
            if kind == "flush":
                y["T"], y["by"] = y["a"] + float(np.clip(y["L"] - y["a"] - y["b"] * y["len"] / 2, -0.02 * y["D"], 0.25)), y["b"]
        y["kind"], y["nt"] = kind, nt
    for f in Y["faces"]:
        y = Y["yards"][f["yard"]]
        a, b, T, by, D, L = y["a"], y["b"], y["T"], y["by"], y["D"], y["len"]
        k = f["kind"]
        if k == "flush":
            f["coef"] = (a, b, (T - a) / D, 0.0)
        elif k == "bed":
            hm = T + by * L / 2 - a - b * L / 2
            f["coef"] = (T - (y["nt"] - 1 - f["k"]) * hm / y["nt"], by, 0.0, 0.0)
        else:
            u, df = f["u"], f["df"]
            foot = a + b * u
            top = T + by * u if y["kind"] != "flush" else foot + (T - a) * df / D
            if k in ("drive", "floor"):
                g = f["y"] if f["y"] is not None and abs(f["y"] - foot) < 0.2 * df else foot + float(np.clip(top - foot, -0.14 * df, 0.14 * df))
                f["coef"] = (g, 0.0, 0.0, 0.0) if k == "floor" else (a, b, (g - a) / df, -b / df)
            elif k == "gap":
                f["coef"] = (a, b, 0.0, 0.0)
            elif k == "walk":
                f["coef"] = (a, b, (top - a) / df, -b / df)
            else:
                H = top - foot
                n = f["n"]
                H = float(np.sign(H) * min(abs(H), 0.195 * n))
                f["coef"] = (foot + H * ((f["i"] + 1) / n if k == "tread" else 1.0), 0.0, 0.0, 0.0)
    put(WORK / "ground_yards.pkl", Y)
    return Y


def walls(Y, street):
    """Runs for ground_walls.piece along the beds' outer edges: at the sidewalk, between terraces and between neighbours."""
    import ground_walls as gw

    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    faces, yards = Y["faces"], Y["yards"]
    seg, own = [], []
    for f in S["faces"]:
        if f[5] <= -10 or f[3] in gw.PAVED:
            g = shapely.geometry.polygon.orient(f[2])
            for r in [g.exterior] + list(g.interiors):
                c = np.round(np.asarray(r.coords) * 1000).astype(np.int64)
                seg.append(np.concatenate([c[:-1], c[1:]], 1))
                own.append(np.full(len(c) - 1, -10 - f[5] if f[5] <= -10 else -1))
    seg, own = np.concatenate(seg), np.concatenate(own)
    v = lambda q: np.ascontiguousarray(q).view([("", np.int64)] * 4).ravel()
    o = np.argsort(v(seg))
    key, rev = v(seg)[o], v(seg[:, [2, 3, 0, 1]])
    k = np.clip(np.searchsorted(key, rev), 0, len(o) - 1)
    hit = key[k] == rev
    other = np.where(hit, own[o[k]], -2)
    isbed = np.array([f["kind"] == "bed" for f in faces])
    plain = np.array([f["kind"] in ("bed", "flush", "drive", "floor", "walk") for f in faces])
    m = (own >= 0) & hit & isbed[np.maximum(own, 0)] & (own != other) & ((other == -1) | (other >= 0) & plain[np.maximum(other, 0)])
    groups = {}
    for s, a, b in zip(seg[m] / 1000.0, own[m], other[m]):
        groups.setdefault((a, b), []).append([(s[0], s[1]), (s[2], s[3])])
    runs = []
    for (a, b), ls in groups.items():
        fa, ya = faces[a], yards[faces[a]["yard"]]
        g = shapely.line_merge(shapely.multilinestrings([np.array(l) for l in ls]), directed=True)
        for c in shapely.get_parts(g):
            p, n, corner = gw.sample_line(np.asarray(c.coords), False)
            if len(p) < 3:
                continue
            back = height(fa, ya, p)[0]
            foot = bil(street, p) + CURB_H if b < 0 else height(faces[b], yards[faces[b]["yard"]], p)[0]
            dy = back - foot
            for sign in (1, -1):
                if sign < 0 and b >= 0:
                    continue                                    # the higher side builds the wall
                for u, w in gw.intervals(sign * dy > 0.10):
                    if (sign * dy[u:w]).max() < 0.28 or (w - u) < 3:
                        continue
                    sl = slice(u, w)
                    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[sl], axis=0).T))])
                    if s[-1] < 0.6:
                        continue
                    rnd = np.random.default_rng(ya["seed"])
                    r = dict(p=p[sl], n=n[sl], corner=corner[sl], foot=foot[sl], up=sign > 0, wild=False)
                    q = gw.piece(r, np.arange(w - u), s, back[sl], rnd)
                    q["yard"] = faces[a]["yard"]
                    runs.append(q)
    ln = np.array([r["s"][-1] for r in runs]) if runs else np.zeros(1)
    ht = np.array([np.abs(r["back"] - r["foot"]).max() for r in runs]) if runs else np.zeros(1)
    print(f"yards: {len(runs)} pieces of wall, {ln.sum() / 1000:.1f} km, height median {np.median(ht):.2f} m, p90 {np.percentile(ht, 90):.2f}, max {ht.max():.2f}")
    return runs


if __name__ == "__main__":
    plan()
