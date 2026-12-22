"""Where people walk: public/data/walks.bin, a net of lines along the kerbs and across the streets.

  python walks.py [--check out.png x z r]

Along every kerb runs a line inside the paving, one metre after the other in the middle of what is free: not in houses (their walls
as they are drawn, public/data/buildings), stairs, tree beds, poles, bins, tables. Beside it, `lo` and `hi`: how far a person may step to the left and to the right of it there. Lines are cut where crossings begin; crossings are
the painted ones of WORK/streets/crosswalks.pkl (with the pedestrian light that belongs to them) and, where nothing is painted, those between two ramps
that face each other. In parks the paths of the map come to it (steps left out), joined to the kerbs' lines where they reach the street. `shops` and `desks` say how many people an hour like noon brings here; on crossings they are the distances
from the two ends to the kerbs, in tenths of a metre. Read by src/world/people/net.ts. Run it after ground, props,
items and buildings.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects, gaussian_filter, label
from scipy.spatial import cKDTree

import ground_plazas
from common import CORE, OUT, TILE, WORK

CELL = 0.25
NX, NZ = int((CORE[2] - CORE[0]) / CELL), int((CORE[3] - CORE[1]) / CELL)
AT = Affine(CELL, 0, CORE[0], 0, CELL, CORE[1])             # row 0 = south
BODY = 0.3                                                   # half a person's width and some air
WALL = 0.35                                                  # so far from a wall the middle of a person stays
FAR, STEP = 7.0, 0.2                                         # sections: so far into the block, so fine
NEAR = 0.55                                                  # nobody walks closer to the kerb
# what stands on the paving: half length along its own x, half depth, or a radius
SIZE = dict(sign_post=.1, meter=.16, lamp_cobra=.22, lamp_cobra_tall=.25, lamp_acorn=.25, lamp_wood_arm=.2, lamp_path_of_gold=.4, lamp_golden_triangle=.35, lamp_dragon=.4, signal_post=.2,
            signal_pole=.25, signal_mast=.3, signal_cabinet=(.45, .35), utility_pole=.25, muni_pole=.2, bus_stop_pole=.12, hydrant=.28, hydrant_awss=.35, bike_rack=(.45, .3), bikeshare=(.35, .95),
            paystation=.25, bench=(.95, .4), bin=.4, mailbox=.35, news_rack=(.8, .35), bollard=.15, scooter=(.6, .3), fire_alarm_box=.2, flagpole=.15, bus_shelter=(2.1, .8), ad_column=.8, street_toilet=(1.8, 1.2),
            subway_entrance=(5.5, 2.6), delineator=.1)
TREE, PALM = .7, .4                                          # a tree with its open bed
THROUGH = {"covered_walk", "manhole_lid", "pull_box", "vault_lights", "trench_drain", "steel_plate", "cellar_door", "welcome_mat", "door_mat"}


def boxes(x, z, heading, hx, hz):
    """Oriented rectangles; heading 0 = +z, clockwise."""
    c, s = np.cos(heading), np.sin(heading)
    q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    P = np.stack([np.stack([x + a * hx * c + b * hz * s, z - a * hx * s + b * hz * c], -1) for a, b in q], 1)
    return shapely.polygons(P)


def heights():
    """(x, z) -> height of the finished ground, from a grid of 1 m that reaches past the map on all sides."""
    h = np.load(WORK / "ground_h_final.npy")
    m = (h.shape[0] - 1 - (CORE[3] - CORE[1])) / 2
    return lambda x, z: h[np.clip(np.rint(z - CORE[1] + m).astype(int), 0, h.shape[0] - 1), np.clip(np.rint(x - CORE[0] + m).astype(int), 0, h.shape[1] - 1)]


def houses(land):
    """The cells where a house stands between knee and head, WALL to spare. What begins above the head (a storey over a passage, an awning) is no obstacle."""
    out = np.zeros((NZ, NX), np.uint8)
    sure, some = [], []
    for f in sorted((OUT / "buildings").glob("*.json")):
        try:
            i, j = map(int, f.stem.split("_"))
        except ValueError:
            continue
        for b in json.loads(f.read_text())["buildings"]:
            for p in b["parts"]:
                P = [np.array(q, float).reshape(-1, 2) + [i * TILE, j * TILE] for q in [p["ring"], *p.get("holes", [])]]
                y = land(*np.vstack([P[0], P[0].mean(0)]).T)
                if p["y0"] > y.max() + 1.6 + 2 or p["y1"] < y.min() + 1.0 - 2:
                    continue
                g = shapely.make_valid(shapely.Polygon(P[0], [q for q in P[1:] if len(q) > 2])).buffer(WALL, join_style="mitre", mitre_limit=1.5)
                (sure if p["y0"] < y.min() + .6 and p["y1"] > y.max() + 2 else some).append((g, p["y0"], p["y1"]))
    rasterize([(g, 1) for g, *_ in sure if not g.is_empty], out=out, transform=AT)
    for g, y0, y1 in some:                                       # on a slope, or a low one: every cell for itself
        a, b, c, d = g.bounds
        c0, r0, c1, r1 = max(0, int((a - CORE[0]) / CELL)), max(0, int((b - CORE[1]) / CELL)), min(NX, int((c - CORE[0]) / CELL) + 2), min(NZ, int((d - CORE[1]) / CELL) + 2)
        if c1 <= c0 or r1 <= r0:
            continue
        m = rasterize([(g, 1)], out_shape=(r1 - r0, c1 - c0), transform=Affine(CELL, 0, CORE[0] + c0 * CELL, 0, CELL, CORE[1] + r0 * CELL)).astype(bool)
        r, q = np.nonzero(m)
        y = land(CORE[0] + (q + c0 + .5) * CELL, CORE[1] + (r + r0 + .5) * CELL)
        k = (y0 < y + 1.6) & (y1 > y + 1.0)
        out[r[k] + r0, q[k] + c0] = 1
    print(f"houses: {len(sure) + len(some)} parts, {len(some)} of them cell by cell")
    return out > 0


def catalogue():
    """Sizes of the items: the library of ITEMS_OUT, or the one beside the data, or the live one."""
    from common import REPO
    at = [Path(os.environ["ITEMS_OUT"])] if "ITEMS_OUT" in os.environ else [OUT.parent / "assets/items", REPO / "public/assets/items"]
    return json.loads(next(q for q in at if q.exists()).joinpath("catalogue.json").read_text())


def things(land, air=BODY * .8):
    """What ITEMS placed and what one would run into: (kind, outlines with some air) per tile."""
    cat, lost = catalogue(), set()
    for f in sorted((OUT / "items").glob("*.json")):
        try:
            i, j = map(int, f.stem.split("_"))
        except ValueError:
            continue
        d = json.loads(f.read_text())
        if not d.get("rows"):
            continue
        for k in range(len(d["kinds"])):
            name = d["kinds"][k]
            c = cat.get(name)
            a = np.array([q[2:7] for q in d["rows"] if q[0] == k], float)
            if c is None:
                lost.add(name)
            if c is None or not len(a) or name in THROUGH:
                continue
            x, z, y, s = a[:, 0] + i * TILE, a[:, 2] + j * TILE, a[:, 1], a[:, 4]
            up = y - (land(x, z) + .15)
            ok = (up + c["min"][1] * s < 1.9) & (up + c["max"][1] * s > .14) & (np.maximum(c["size"][0], c["size"][2]) * s > .12)
            if not ok.any():
                continue
            x, z, t, s = x[ok], z[ok], a[ok, 3], s[ok]
            mx, mz = (c["min"][0] + c["max"][0]) / 2 * s, (c["min"][2] + c["max"][2]) / 2 * s
            yield name, boxes(x + mx * np.cos(t) + mz * np.sin(t), z - mx * np.sin(t) + mz * np.cos(t), t, c["size"][0] / 2 * s + air, c["size"][2] / 2 * s + air)
    if lost:
        print("NOT IN THE LIBRARY, so nobody walks round them:", sorted(lost))


def obstacles(land):
    G, n = [], Counter()
    for f in sorted((OUT / "props").glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            r = TREE if k.startswith("tree_") else PALM if k.startswith("palm_") else SIZE.get(k)
            if r is None or not rows:
                continue
            a = np.array([q[:4] for q in rows], float)
            x, z = a[:, 0] + i * TILE, a[:, 2] + j * TILE
            G.append(boxes(x, z, a[:, 3], r[0] + BODY, r[1] + BODY) if isinstance(r, tuple) else shapely.buffer(shapely.points(x, z), r + BODY, quad_segs=3))
            n[k] += len(a)
    g = [b for _, b in things(land)]
    n["items"] = sum(map(len, g))
    G += g
    print("things in the way:", sum(n.values()), "of them items", n["items"])
    return np.concatenate(G)


def ground():
    """Where one can walk, where the roads are, and the faces."""
    s = pickle.loads((WORK / "surfaces.pkl").read_bytes())
    keep = os.environ.get("WALKS_CACHE")                         # for trials: the slow part of it
    if keep and os.path.exists(keep):
        c = np.load(keep)
        return (c == 1) | (c == 4), c == 2, s, (c == 3) | (c == 4)
    m = np.zeros((NZ, NX), np.uint8)
    for kinds, v in ((("road",), 2), (("sidewalk", "brick", "tactile", "curbtop", "path"), 1)):
        rasterize([(f[2], v) for f in s["faces"] if f[3] in kinds], out=m, transform=AT)
    walk = binary_erosion(m == 1, np.ones((3, 3), bool))
    t = np.zeros_like(m)
    rasterize([(f[2], 1) for f in s["faces"] if f[3] in ("path", "dirt", "sidewalk", "brick")], out=t, transform=AT)
    b = np.zeros_like(m)
    land = heights()
    rasterize([(g, 1) for g in obstacles(land)], out=b, transform=AT)
    banks = WORK / "ground_lot_banks.pkl"                         # planted slopes of the lots; the stairs beside them aren't among them
    if banks.exists():
        rasterize([(q[0], 1) for q in pickle.loads(banks.read_bytes())], out=b, transform=AT)
    if play():                                                    # no step over the border of a playground
        rasterize([(q.buffer(.2), 1) for q in play()], out=b, transform=AT)
    b[houses(land)] = 1
    walk &= b == 0
    trail = (t == 1) & (b == 0)
    if keep:
        np.save(keep, np.where(walk, 1 + 3 * trail, np.where(m == 2, 2, 3 * trail)).astype(np.uint8))
    return walk, m == 2, s, trail


def play():
    """The patches of rubber, sand and chips under play equipment; each has a border 12 cm high (WORK/play_ground.json)."""
    f = WORK / "play_ground.json"
    return [shapely.Polygon(q["ring"]).buffer(0) for q in json.loads(f.read_text())] if f.exists() else []


def around(g, patches, tree, air=.9):
    """A path that the map leads across a patch goes along its edge instead, the shorter way."""
    for k in tree.query(g, "intersects"):
        ring = shapely.Polygon(patches[k].buffer(air).exterior)
        parts = [q for q in shapely.get_parts(g.difference(ring)) if q.length > .5]
        if not parts:
            return None
        if len(parts) > 1:
            parts.sort(key=lambda q: g.project(q.interpolate(.5, True)))
            e, C = ring.exterior, [shapely.get_coordinates(parts[0])]
            for q in parts[1:]:
                D = shapely.get_coordinates(q)
                u, v = (e.project(shapely.Point(o)) for o in (C[-1][-1], D[0]))
                way = (v - u) % e.length
                n = max(2, int(min(way, e.length - way)) + 1)
                turn = np.linspace(0, way if way < e.length / 2 else way - e.length, n)
                C += [shapely.get_coordinates(shapely.line_interpolate_point(e, (u + turn) % e.length)), D]
            parts = [shapely.LineString(np.vstack(C))]
        g = parts[0]
    return g


def look(m, x, z):
    c, r = ((x - CORE[0]) / CELL).astype(int), ((z - CORE[1]) / CELL).astype(int)
    ok = (c >= 0) & (c < NX) & (r >= 0) & (r < NZ)
    return ok & m[np.clip(r, 0, NZ - 1), np.clip(c, 0, NX - 1)]


def along(P, free, closed):
    """P: points of a kerb at 1 m, the block on the left. Returns the line inside, lo, hi and where there is none."""
    n = len(P)
    ext = (lambda i: i % n) if closed else (lambda i: np.clip(i, 0, n - 1))
    k = np.arange(n)
    d = P[ext(k + 2)] - P[ext(k - 2)]
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    L = np.column_stack([-d[:, 1], d[:, 0]])
    t = np.arange(NEAR, FAR, STEP)
    m = len(t)
    F = look(free, P[:, :1] + L[:, :1] * t, P[:, 1:] + L[:, 1:] * t)
    # room to both sides of every place
    a, b = np.zeros((n, m)), np.zeros((n, m))
    for q in range(m):
        a[:, q] = np.where(F[:, q], (a[:, q - 1] if q else 0) + STEP, 0)
    for q in range(m - 1, -1, -1):
        b[:, q] = np.where(F[:, q], (b[:, q + 1] if q < m - 1 else 0) + STEP, 0)
    # the paving begins at the kerb: what lies behind a wall or in a yard doesn't belong to it
    cost = np.where(F, 1.2 * np.exp(-np.minimum(a, b) / .45) + .05 * np.maximum(0, t - 3.2) ** 2, 40.0)
    turn = np.array([1.5 * .3, .3, 0, .3, 1.5 * .3])
    order = np.r_[k, k[: min(n, 60)]] if closed else k
    best = cost[order[0]].copy()
    back = np.zeros((len(order), m), np.int8)
    for i in range(1, len(order)):
        c = np.full((5, m), 1e9)
        for q in range(-2, 3):
            lo, hi = max(0, -q), min(m, m - q)
            c[q + 2, lo:hi] = best[lo + q:hi + q] + turn[q + 2]
        w = c.argmin(0)
        back[i] = w - 2
        best = c[w, np.arange(m)] + cost[order[i]]
    o = np.zeros(len(order), int)
    o[-1] = best.argmin()
    for i in range(len(order) - 1, 0, -1):
        o[i - 1] = o[i] + back[i][o[i]]
    if closed and len(order) > n:
        o = np.r_[o[n:], o[len(order) - n:n]] if len(order) - n < n else o[-n:]
    else:
        o = o[:n]
    ok = F[k, o]
    return P + L * t[o][:, None], np.where(ok, a[k, o] - STEP, 0), np.where(ok, b[k, o] - STEP, 0), ok, L


def folds(Q, P):
    """Places where the line runs back against the kerb (inside of tight corners)."""
    d, e = np.diff(Q, axis=0), np.diff(P, axis=0)
    return np.r_[(d * e).sum(1) < .15 * (e * e).sum(1), False]


def crossings(road, nodes):
    """(from, to, half width, light or None, painted)"""
    C = pickle.loads((WORK / "streets/crosswalks.pkl").read_bytes())
    sig = json.loads((OUT / "signals.json").read_text())
    H = [h for h in sig["heads"] if h["kind"] == "signal_head_ped"]
    T = cKDTree([(h["x"], h["z"]) for h in H])
    X, lights = [], 0
    for c in C:
        A, B, u = c["c"] + c["u"] * c["a"], c["c"] + c["u"] * c["b"], c["u"]
        g = Counter()
        for end, w in ((A, -u), (B, u)):
            for i in T.query_ball_point(end, 6.5):
                h = H[i]
                if np.dot(w, (np.sin(h["heading"]), np.cos(h["heading"]))) < -.9:        # it faces those who come over
                    g[h["group"]] += 1 / (1 + np.hypot(*(end - (h["x"], h["z"]))))
        X.append((A, B, float(c["w"]) / 2, g.most_common(1)[0][0] if g else None, c["style"] is not None))
        lights += bool(g)
    ends = cKDTree(np.array([e for c in X for e in c[:2]]))
    R = [r for r in pickle.loads((WORK / "ground_ramps.pkl").read_bytes())["ramps"] if r.get("plate") and not r.get("drive")]
    p, n = np.array([r["p"] for r in R]), np.array([r["n"] for r in R])
    n *= np.sign((n[:1] * 0 + 1))
    free = ends.query(p)[0] > 4.0
    T, N = cKDTree(p), cKDTree(nodes)
    into = np.sign((look(road, *(p + n * 1.5).T).astype(float) - look(road, *(p - n * 1.5).T)))   # n points into the block or out of it: ask the ground
    out = n * np.where(into == 0, -1, into)[:, None]
    pairs = {}
    for i in np.flatnonzero(free):
        for j in T.query_ball_point(p[i], 21):
            d = p[j] - p[i]
            l = np.hypot(*d)
            if l < 5 or R[i]["block"] == R[j]["block"]:
                continue
            a, b = np.dot(d, out[i]) / l, -np.dot(d, out[j]) / l
            if a < .55 or b < .55:
                continue
            s = np.linspace(.12, .88, 13)
            Q = p[i] + d * s[:, None]
            if N.query(Q)[0].min() < 3.6 or look(road, *Q.T).mean() < .95:
                continue
            pairs.setdefault(i, []).append((l * (1.6 - .6 * min(a, b)), j))
    seen = set()
    for i, c in pairs.items():
        got = []
        for l, j in sorted(c):
            d = (p[j] - p[i]) / np.hypot(*(p[j] - p[i]))
            if any(np.dot(d, e) > .5 for e in got) or len(got) == 2:
                continue
            got.append(d)
            if (min(i, j), max(i, j)) not in seen:
                seen.add((min(i, j), max(i, j)))
                X.append((p[i], p[j], .9, None, False))
    print(f"crossings: {len(C)} on the plan ({lights} with a light), {len(X) - len(C)} between ramps")
    return X


def straight_on(lines, X, free, road):
    """Where the paving turns a corner and somebody who walks straight on comes to the next one across a narrow street: alley mouths, corners without paint or ramps."""
    done = cKDTree(np.array([(np.asarray(c[0]) + c[1]) / 2 for c in X]))
    A, D = [], []
    for P, lo, hi in lines:
        n = len(P)
        if n < 16:
            continue
        ring = np.hypot(*(P[0] - P[-1])) < .01
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
        k = np.arange(n)
        at = (lambda i: i % (n - 1)) if ring else (lambda i: np.clip(i, 0, n - 1))
        for s in (1, -1):                                        # with the line and against it
            d = t[at(k - 6 * s)] * s                            # as one comes along
            e = t[at(k + 6 * s)] * s
            c = np.flatnonzero((d * e).sum(1) < .5)
            # the last place of each corner before it turns
            if len(c):
                for g in np.split(c, np.flatnonzero(np.diff(c) > 1) + 1):
                    i = at(int(g[0] if s > 0 else g[-1]) + 3 * s)
                    A.append(P[i]); D.append(t[at(i - 7 * s)] * s)
        if not ring:
            for i, s in ((0, -1), (n - 1, 1)):
                A.append(P[i]); D.append(t[at(i - 5 * s)] * s)
    A, D = np.array(A), np.array(D)
    r = np.arange(0, 21, .25)
    Q = A[:, None] + D[:, None] * r[:, None]
    R, F = look(road, Q[..., 0], Q[..., 1]), look(free, Q[..., 0], Q[..., 1])
    out, seen = [], []
    for i in range(len(A)):
        w = np.flatnonzero(R[i])
        if not len(w) or r[w[0]] > 5:
            continue
        g = np.flatnonzero(~R[i, w[0]:])
        if not len(g):
            continue
        a, b = r[w[0]], r[w[0] + g[0]]
        f = np.flatnonzero(F[i, w[0] + g[0]:w[0] + g[0] + 12])
        if not 2.4 < b - a < 10.5 or not len(f):
            continue
        p, q = A[i] + D[i] * (a - .1), A[i] + D[i] * (b + .1)
        m = (p + q) / 2
        if done.query(m)[0] < 5.5 or any(np.hypot(*(m - z)) < 4 for z in seen):
            continue
        seen.append(m)
        out.append((p, q, 1.0, None, False))
    print(f"and {len(out)} straight on across narrow streets")
    return out


def squares(trail):
    """Ways across the squares: where paving is open for more than 4 m to all sides, lines along it every 8 m and across every 20 m."""
    n = int(1 / CELL)
    m = trail[:NZ // n * n, :NX // n * n].reshape(NZ // n, n, NX // n, n).all((1, 3))        # 1 m
    paved = [(g, 1) for g, sign, _ in ground_plazas.load() if sign != ground_plazas.LID]     # rail yards, slopes and the lids of the reservoirs are open too, but nobody walks there
    m &= rasterize(paved, out_shape=m.shape, transform=Affine(1, 0, CORE[0], 0, 1, CORE[1])) == 1
    land = heights()
    lab, _ = label(distance_transform_edt(m) > 4.2)
    out, area = [], []
    for k, (r, c) in enumerate(find_objects(lab), 1):
        if min(r.stop - r.start, c.stop - c.start) < 3:
            continue
        r, c = slice(max(0, r.start - 7), r.stop + 7), slice(max(0, c.start - 7), c.stop + 7)
        core = lab[r, c] == k
        if core.sum() < 60:
            continue
        near = (distance_transform_edt(~core) < 6.5) & m[r, c]
        z, x = np.nonzero(core)
        o = np.array([CORE[0] + c.start + .5, CORE[1] + r.start + .5])
        q = np.column_stack([x, z]) + o
        box = shapely.get_coordinates(shapely.minimum_rotated_rectangle(shapely.MultiPoint(q).buffer(.5)))[:4]
        u, v = box[1] - box[0], box[3] - box[0]
        u, v = (u, v) if np.hypot(*u) >= np.hypot(*v) else (v, u)
        L, B = np.hypot(*u), np.hypot(*v)
        u, v, mid = u / L, v / B, box.mean(0)
        for d, e, long, wide, gap in ((u, v, L, B, 8), (v, u, B, L, 20)):
            t = np.arange(-long / 2 - 9, long / 2 + 9, .5)
            w = max(1, int(round(wide / gap)))
            for i in range(w):
                P = mid + e * ((i + .5) / w - .5) * wide + d * t[:, None]
                g = np.floor(P - o + .5).astype(int)
                ok = (g >= 0).all(1) & (g[:, 0] < near.shape[1]) & (g[:, 1] < near.shape[0])
                ok[ok] = near[g[ok, 1], g[ok, 0]]
                drop = np.abs(np.diff(land(P[:, 0], P[:, 1]))) > .2                # a wall between two levels, or stairs
                ok &= ~(np.r_[drop, False] | np.r_[False, drop])
                j = np.flatnonzero(ok)
                for run in np.split(j, np.flatnonzero(np.diff(j) > 4) + 1):
                    if len(run) > 20:
                        out.append(shapely.LineString(P[[run[0], run[-1]]]))
        area.append((int(core.sum()), *mid.round().astype(int).tolist()))
    print(f"squares: {len(area)}, {sum(g.length for g in out) / 1000:.1f} km across them, the largest {sorted(area)[::-1][:8]}")
    return out


def park_paths(trail, pts):
    """The paths through the parks, cut where they meet: [points at 1 m, room to the right, room to the left, whether each end is a meeting of paths]"""
    from ground_classes import load_osm

    W = []
    for g, t in load_osm()[0]:
        if t.get("highway") not in ("footway", "path", "pedestrian", "cycleway") or t.get("footway") in ("sidewalk", "crossing", "traffic_island", "access_aisle") or t.get("bridge", "no") != "no" \
                or t.get("tunnel", "no") != "no" or t.get("covered", "no") != "no" or t.get("indoor") or t.get("layer", "0") != "0" or t.get("access") in ("private", "no"):
            continue
        W.append(g)
    patches = play()
    if patches:
        tree = shapely.STRtree(patches)
        W = [q for q in (around(g, patches, tree) for g in W) if q is not None]
    W += squares(trail)
    T, out = cKDTree(pts), []
    for g in shapely.get_parts(shapely.line_merge(shapely.unary_union(W))):
        n = max(2, int(round(g.length)) + 1)
        P = shapely.get_coordinates(shapely.line_interpolate_point(g, np.linspace(0, g.length, n)))
        ok = look(trail, *P.T) & (T.query(P)[0] > 2.2)           # beside the kerb there is a line already
        i = np.flatnonzero(ok)
        if len(i) < 8:
            continue
        for q in np.split(i, np.flatnonzero(np.diff(i) > 3) + 1):
            if len(q) < 8:
                continue
            Q = P[q[0]:q[-1] + 1]
            d = np.gradient(Q, axis=0)
            d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
            L, w = np.column_stack([-d[:, 1], d[:, 0]]), []
            for side in (-1, 1):
                k = np.arange(1, 9) * STEP
                F = look(trail, Q[:, :1] + side * L[:, :1] * k, Q[:, 1:] + side * L[:, 1:] * k)
                w.append(np.clip(np.cumprod(F, 1).sum(1) * STEP - .15, 0, None))
            out.append((Q, w[0], w[1], q[0] == 0, q[-1] == n - 1))
    print(f"parks: {len(out)} paths, {sum(len(o[0]) for o in out) / 1000:.0f} km")
    return out


def crowds():
    """People drawn by shops and by offices, on a grid of 16 m, 0..1."""
    from shapely.geometry import Polygon

    n = (int((CORE[3] - CORE[1]) / 16), int((CORE[2] - CORE[0]) / 16))
    S, D = np.zeros(n), np.zeros(n)

    def put(g, x, z, v):
        r, c = int((z - CORE[1]) / 16), int((x - CORE[0]) / 16)
        if 0 <= r < n[0] and 0 <= c < n[1]:
            g[r, c] += v

    for rows in json.loads((WORK / "shops.json").read_text()).values():
        for r in rows:
            put(S, (r[2] + r[4]) / 2, (r[3] + r[5]) / 2, min(12, np.hypot(r[4] - r[2], r[5] - r[3])))
    for f in (OUT / "buildings").glob("*.json"):
        try:
            i, j = map(int, f.stem.split("_"))
        except ValueError:
            continue
        for b in json.loads(f.read_text())["buildings"]:
            use = b.get("use")
            if use not in ("office", "commercial", "hotel", "civic", "retail", "mixed"):
                continue
            for q in b["parts"][:1]:
                g = Polygon(np.array(q["ring"]).reshape(-1, 2))
                put(D, g.centroid.x + i * TILE, g.centroid.y + j * TILE, g.area * max(1, b.get("stories") or 1) * (1 if use == "office" else .4))
    S, D = gaussian_filter(S, 2.2) / 6.5, gaussian_filter(D, 4) / 7000
    print("crowds: shops 50/90/99 %", np.percentile(S[S > .01], (50, 90, 99)).round(2), "desks", np.percentile(D[D > .01], (50, 90, 99)).round(2))
    return np.clip(S, 0, 1), np.clip(D, 0, 1)


def thin(P, lo, hi, y):
    """Leaves out the points that a straight line between their neighbours says as well."""
    keep, a = [0], 0
    n = len(P)
    while a < n - 1:
        b = min(n - 1, a + 12)
        while b > a + 1:
            t = np.linspace(0, 1, b - a + 1)[1:-1]
            Q = P[a] + (P[b] - P[a]) * t[:, None]
            if np.hypot(*(P[a + 1:b] - Q).T).max() < .08 and np.abs(y[a + 1:b] - (y[a] + (y[b] - y[a]) * t)).max() < .025 \
                    and (lo[a] + (lo[b] - lo[a]) * t - lo[a + 1:b]).max() < .12 and (hi[a] + (hi[b] - hi[a]) * t - hi[a + 1:b]).max() < .12:
                break
            b -= 1
        keep.append(b)
        a = b
    return np.array(keep)


def main():
    from ground_height import ground_y, road_y, walk_y

    free, road, surf, trail = ground()
    g = json.loads((OUT / "roadgraph.json").read_text())
    deg = Counter(k for e in g["edges"] if e["level"] == 0 for k in (e["a"], e["b"]))
    nodes = np.array([(q["x"], q["z"]) for q in g["nodes"] if deg[q["id"]] > 2])
    X = crossings(road, nodes)
    K = surf["kerbs"][0]
    chains = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(shapely.linestrings(K.reshape(-1, 2, 2))), directed=True))
    lines = []                                                   # (points, lo, hi) without a gap
    lost = kept = 0
    for c in chains:
        l = c.length
        if l < 14:
            continue
        n = max(8, int(round(l)))
        closed = c.is_closed
        P = shapely.get_coordinates(shapely.line_interpolate_point(c, np.arange(n) * l / n if closed else np.linspace(0, l, n)))
        Q, lo, hi, ok, L = along(P, free, closed)
        for _ in range(4):
            bad = ok & folds(np.vstack([Q, Q[:1]])[: len(Q) + closed][: len(Q)], P)
            if not bad.any():
                break
            ok &= ~bad                                           # leave it out; its neighbours join below
            break
        lost += (~ok).sum()
        kept += ok.sum()
        # cut where nothing is free for more than 3 m
        i = np.flatnonzero(ok)
        if len(i) < 4:
            continue
        gap = np.diff(np.r_[i, i[0] + n]) if closed else np.r_[np.diff(i), 99]
        cut = np.flatnonzero(gap > 3)
        if closed and not len(cut):
            i = np.r_[i, i[0]]
            lines.append((Q[i], lo[i], hi[i]))
            continue
        if closed:
            i = np.r_[i[cut[0] + 1:], i[: cut[0] + 1]]
            gap = np.r_[gap[cut[0] + 1:], gap[: cut[0] + 1]]
            cut = np.flatnonzero(gap > 3)
        for q in np.split(i, cut + 1):
            if len(q) > 5:
                lines.append((Q[q], lo[q], hi[q]))
    print(f"kerbs: {len(chains)} chains, {len(lines)} lines, {kept / 1000:.0f} km to walk, {lost / 1000:.0f} km without room")
    X += straight_on(lines, X, free, road)
    # the crossings join the lines
    pts = np.concatenate([l[0] for l in lines])
    own = np.concatenate([np.full(len(l[0]), i) for i, l in enumerate(lines)])
    idx = np.concatenate([np.arange(len(l[0])) for l in lines])
    T = cKDTree(pts)
    cuts = [set() for _ in lines]
    N, where = [], {}                                            # nodes

    def node(p, key=None):
        if key is not None and key in where:
            return where[key]
        N.append(p)
        if key is not None:
            where[key] = len(N) - 1
        return len(N) - 1

    def dock(p, u):
        """The place on a line where somebody who steps off at p, walking along u, comes from."""
        q = p - u * 2.0
        d, i = T.query(q, 6)
        i = i[np.isfinite(d) & (d < 6.5)]
        if not len(i):
            return None
        i = i[0]
        k, m = own[i], idx[i]
        n = len(lines[k][0])
        for z in cuts[k]:                                        # never two nodes within 1.5 m
            if abs(z - m) < 2:
                m = z
                break
        if m < 2:
            m = 0
        if m > n - 3:
            m = n - 1
        if m == n - 1 and np.hypot(*(lines[k][0][0] - lines[k][0][-1])) < .01:
            m = 0
        cuts[k].add(int(m))
        return node(lines[k][0][m], (int(k), int(m)))

    E, loose = [], []
    for A, B, w, light, painted in X:
        u = (B - A) / max(.1, np.hypot(*(B - A)))
        a, b = dock(A, u), dock(B, -u)
        if a is not None and a == b:
            continue
        q = len(E)
        E.append([a, b, np.array([A, B]), w, light, 1 if painted else 2])
        for end, s in ((0, A), (1, B)):
            if E[q][end] is None:
                loose.append((q, end, s))
    # halves that end on an island: joined there
    if loose:
        t = cKDTree([s for *_, s in loose])
        for i, (q, end, s) in enumerate(loose):
            if E[q][end] is None:
                near = [j for j in t.query_ball_point(s, 7) if loose[j][0] != q or j == i]
                k = node(np.mean([loose[j][2] for j in near], 0))
                for j in near:
                    if E[loose[j][0]][loose[j][1]] is None:
                        E[loose[j][0]][loose[j][1]] = k
    # the paths of the parks: they meet each other where they cross on the map, and the kerbs' lines where they come out
    parks = []
    for P, lo, hi, a, b in park_paths(trail, pts):
        ends = []
        for i, inside, meets in ((0, 1, a), (len(P) - 1, -2, b)):
            d, m = T.query(P[i], 1)
            s = P[i] + (pts[m] - P[i]) * np.linspace(0, 1, 12)[:, None]
            if d < 9 and (look(trail, *s.T) | look(free, *s.T)).mean() > .8:
                k, m = int(own[m]), int(idx[m])
                n = len(lines[k][0])
                m = next((z for z in cuts[k] if abs(z - m) < 3), 0 if m < 3 else n - 1 if m > n - 4 else m)
                if m == n - 1 and np.hypot(*(lines[k][0][0] - lines[k][0][-1])) < .01:
                    m = 0
                cuts[k].add(int(m))
                ends.append((node(lines[k][0][m], (k, int(m))), lines[k][0][m]))
            else:
                ends.append((node(P[i], ("park", *np.round(P[i], 1).tolist()) if meets else None), None))
        (na, A), (nb, B) = ends
        if A is not None:
            P, lo, hi = np.vstack([A, P]), np.r_[lo[0] * .5, lo], np.r_[hi[0] * .5, hi]
        if B is not None:
            P, lo, hi = np.vstack([P, B]), np.r_[lo, lo[-1] * .5], np.r_[hi, hi[-1] * .5]
        parks.append((P, lo, hi, na, nb))
    S, D = crowds()
    groups, edges, B, first = [], [], [], 0
    index = {}

    def put(a, b, P, lo, hi, y, kind, light, tilt, kerbs=None, least=0):
        nonlocal first
        k = thin(P, lo, hi, y)
        o = P[0]
        m = P[len(P) // 2]
        r, c = np.clip(int((m[1] - CORE[1]) / 16), 0, S.shape[0] - 1), np.clip(int((m[0] - CORE[0]) / 16), 0, S.shape[1] - 1)
        g = -1 if light is None else index.setdefault(light, len(index))
        u, v = (int(S[r, c] * 255), int(D[r, c] * 255)) if kerbs is None else (min(255, int(q * 10)) for q in kerbs)
        u = max(u, least)
        edges.append((a, b, first, len(k), kind, u, g, v, 0, o[0], o[1], y[0]))
        q = np.zeros(len(k), PT)
        q["x"], q["z"] = np.round((P[k] - o) * 100).T
        q["y"] = np.round((y[k] - y[0]) * 100)
        q["lo"], q["hi"], q["tilt"] = np.clip(lo[k] * 10, 0, 127), np.clip(hi[k] * 10, 0, 127), np.clip(np.round(tilt[k] * 500), -127, 127)
        B.append(q)
        first += len(k)

    for i, (P, lo, hi) in enumerate(lines):
        y = walk_y(*P.T)
        bad = np.isnan(y)
        y[bad] = ground_y(*P[bad].T)
        d = np.gradient(P, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        L = np.column_stack([-d[:, 1], d[:, 0]])
        up = walk_y(*(P + L * .4).T)
        tilt = np.nan_to_num((up - y) / .4).clip(-.15, .15)
        ok = ~np.isnan(y)
        if ok.sum() < 4:
            continue
        y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
        n = len(P)
        ring = np.hypot(*(P[0] - P[-1])) < .01
        c = sorted(cuts[i] | {0, n - 1})
        # long pieces: a node every 150 m, so that offsets fit and people can appear in between
        c = sorted({*c, *(int(a + (b - a) * q / m) for a, b in zip(c, c[1:]) for m in [int(np.ceil((b - a) / 150))] for q in range(m))})
        for a, b in zip(c, c[1:]):
            if b - a < 1:
                continue
            na, nb = node(P[a], (i, a)), node(P[b], (i, 0) if ring and b == n - 1 else (i, b))
            s = slice(a, b + 1)
            put(na, nb, P[s], lo[s], hi[s], y[s], 0, None, tilt[s])
    for P, lo, hi, a, b in parks:
        y = walk_y(*P.T)
        y = np.where(np.isnan(y), ground_y(*P.T), y)
        ok = ~np.isnan(y)
        if ok.sum() < 4:
            continue
        y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
        m = max(1, int(np.ceil(len(P) / 150)))
        c = [int((len(P) - 1) * q / m) for q in range(m + 1)]
        via = [a, *(node(P[i]) for i in c[1:-1]), b]
        for q in range(m):
            s = slice(c[q], c[q + 1] + 1)
            put(via[q], via[q + 1], P[s], lo[s], hi[s], y[s], 0, None, np.zeros(c[q + 1] + 1 - c[q]), least=60)
    for a, b, AB, w, light, kind in E:
        P = np.vstack([N[a], AB, N[b]])
        l = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        t = np.linspace(0, l[-1], max(3, int(l[-1]) + 1))
        Q = np.column_stack([np.interp(t, l, P[:, 0]), np.interp(t, l, P[:, 1])])
        on = (t > l[1]) & (t < l[2])
        y = np.where(on, road_y(*Q.T), walk_y(*Q.T))
        other = np.where(on, walk_y(*Q.T), road_y(*Q.T))
        y = np.where(np.isnan(y), other, y)
        ok = ~np.isnan(y)
        if ok.sum() < 2:
            continue
        y = np.interp(t, t[ok], y[ok])
        half = np.where(on, w * .8, .3)
        put(a, b, Q, half, half, y, kind, light, np.zeros(len(Q)), (l[1], l[3] - l[2]))
    used = {e[0] for e in edges} | {e[1] for e in edges}
    stops = []
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for k, r in json.loads(f.read_text()).items():
            if k in ("bus_shelter", "bus_stop_pole"):
                stops += [(q[0] + i * TILE, q[1], q[2] + j * TILE, q[3], k == "bus_shelter") for q in r]
    pt = np.concatenate(B)
    ed = np.array(edges, ED)
    st = np.array(stops, ST)
    # when each light is green: [cycle, offset, [[from, seconds], ...]]
    plans = {k: [] for k in index}
    for p in json.loads((OUT / "signals.json").read_text())["intersections"]:
        t = 0
        for q in p["phases"]:
            for k in q["approaches"]:
                if k in plans:
                    plans[k] = plans[k] or [p["cycle"], p["offset"], []]
                    plans[k][2].append([round(t, 1), q["green"]])
            t += q["green"] + q["yellow"] + q["allred"]
    head = json.dumps(dict(edges=len(ed), points=len(pt), stops=len(st), nodes=len(N), lights=list(plans.values())), separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    with open(OUT / "walks.bin", "wb") as f:
        f.write(np.array([len(head)], "<u4").tobytes() + head + ed.tobytes() + st.tobytes() + pt.tobytes())
    # how much of it hangs together
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c, lab = connected_components(coo_matrix((np.ones(len(ed)), (ed["a"], ed["b"])), (len(N), len(N))), False)
    w = np.bincount(lab[ed["a"]], ed["n"])
    print(f"walks.bin: {len(ed)} edges ({Counter(ed['kind'].tolist())}), {len(pt)} points, {len(used)} nodes, {len(index)} lights, {len(st)} stops, {(OUT / 'walks.bin').stat().st_size / 1e6:.1f} MB")
    print("largest connected parts, share of points:", (np.sort(w)[::-1][:6] / w.sum()).round(3))


ED = np.dtype([("a", "<u4"), ("b", "<u4"), ("first", "<u4"), ("n", "<u2"), ("kind", "u1"), ("shops", "u1"), ("group", "<i2"), ("desks", "u1"), ("pad", "u1"), ("x", "<f4"), ("z", "<f4"), ("y", "<f4")])
ST = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("heading", "<f4"), ("roof", "<f4")])
PT = np.dtype([("x", "<i2"), ("z", "<i2"), ("y", "<i2"), ("lo", "i1"), ("hi", "i1"), ("tilt", "i1"), ("pad", "i1")])


def check(out, x, z, r):
    """A plan of the net around a place."""
    from PIL import Image, ImageDraw

    b = (OUT / "walks.bin").read_bytes()
    n = int(np.frombuffer(b, "<u4", 1)[0])
    h, o = json.loads(b[4:4 + n]), 4 + n
    ed = np.frombuffer(b, ED, h["edges"], o)
    o += ed.nbytes
    st = np.frombuffer(b, ST, h["stops"], o)
    pt = np.frombuffer(b, PT, h["points"], o + st.nbytes)
    free, road, _, trail = ground()
    free |= trail
    S = 1600
    c0, r0, m = int((x - r - CORE[0]) / CELL), int((z - r - CORE[1]) / CELL), int(2 * r / CELL)
    a = np.where(free, 235, np.where(road, 120, 60)).astype(np.uint8)[r0:r0 + m, c0:c0 + m][::-1]
    im = Image.fromarray(a).convert("RGB").resize((S, S), Image.NEAREST)
    d = ImageDraw.Draw(im)
    f = lambda q: ((q[0] - x + r) / (2 * r) * S, S - (q[1] - z + r) / (2 * r) * S)
    for e in ed:
        if abs(e["x"] - x) > r + 300 or abs(e["z"] - z) > r + 300:
            continue
        p = pt[e["first"]:e["first"] + e["n"]]
        P = np.column_stack([p["x"] / 100 + e["x"], p["z"] / 100 + e["z"]])
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
        L = np.column_stack([-t[:, 1], t[:, 0]])
        if e["kind"] == 0:
            for s, w in ((-1, p["lo"]), (1, p["hi"])):
                d.line([f(q) for q in P + L * (s * w / 10)[:, None]], fill=(120, 190, 255), width=1)
        d.line([f(q) for q in P], fill=[(20, 90, 230), (0, 150, 40), (230, 120, 0)][e["kind"]] if e["group"] < 0 else (220, 0, 60), width=3)
        for q in (P[0], P[-1]):
            u = f(q)
            d.ellipse([u[0] - 4, u[1] - 4, u[0] + 4, u[1] + 4], fill=(0, 0, 0))
    im.save(out)


if __name__ == "__main__":
    if "--check" in sys.argv:
        k = sys.argv.index("--check")
        check(sys.argv[k + 1], *map(float, sys.argv[k + 2:k + 5]))
    else:
        main()
        import walk_things

        walk_things.main()
