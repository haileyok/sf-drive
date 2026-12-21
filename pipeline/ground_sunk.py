"""Squares with a floor a few steps lower than the ground around it, which the survey's terrain of 1 m shows as a bowl. The edges are drawn by hand after the lidar's
points: walls, and broad steps that nobody's map has.

  python ground_sunk.py [--dry]     after ground_drops.py, ground_fills.py and ground_hand.py, before ground_mesh.py; run again it changes nothing more
  -> WORK/ground_h_{lot,final}.npy, ground_drops.pkl, ground_drops_near.npy, ground_walls.pkl, OUT/height.bin; WORK/ground_sunk.npz: x, z, old, new of every cell that moved
  ground_extras.py takes the steps themselves from here (flights, stair).
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import shapely
from scipy.spatial import cKDTree

import ground_drops as gd
import ground_sites
import ground_walls as gw
from common import OUT, WORK
from ground_io import put
from heightfield import X0, Z0

CURB = gd.CURB_H
FIELDS = ("lot", "final")

# Heights are those of the drawn ground. edges: lines with the higher ground on their left, a level at each point above (hi) and one below (lo); `wall` ones get a
# coping, the others are the last riser of a flight. flights: the foot's line and the top's, the same number of points, and how many risers.
PEACE = dict(
    name="Peace Plaza", highest=46.55,                          # of the floor
    floor=[(-1225.2, 765.95), (-1225.35, 767.15), (-1223.3, 767.85), (-1219.4, 768.95), (-1213.6, 770.7), (-1209.7, 771.55), (-1205.8, 772.35), (-1201.9, 773.25), (-1197.9, 773.75),
           (-1195.2, 773.95), (-1194.75, 765.0), (-1186.0, 765.0), (-1182.5, 738.0), (-1216.0, 731.5), (-1223.0, 734.6), (-1220.56, 745.65), (-1223.5, 756.2)],
    edges=[
        dict(wall=True, line=[(-1223.42, 755.9), (-1225.2, 765.95), (-1225.35, 767.15)], hi=[46.97, 47.06, 47.13], lo=[46.42, 46.42, 46.42]),
        dict(wall=False, line=[(-1225.35, 767.15), (-1223.3, 767.85), (-1219.4, 768.95), (-1213.6, 770.7), (-1209.7, 771.55), (-1205.8, 772.35), (-1201.9, 773.25), (-1197.9, 773.75), (-1195.2, 773.95)],
             hi=[47.13] + [47.15] * 7 + [47.13], lo=[46.42, 46.42, 46.40, 46.38, 46.36, 46.37, 46.41, 46.41, 46.41]),
        dict(wall=True, line=[(-1195.2, 773.95), (-1195.12, 773.2), (-1194.97, 770.3), (-1194.9, 769.0), (-1194.82, 767.5), (-1194.77, 766.0), (-1194.75, 765.0)],
             hi=[47.13, 47.01, 47.01, 46.80, 46.68, 46.58, 46.47], lo=[46.41, 46.41, 46.37, 46.38, 46.39, 46.39, 46.39]),
        # where the stair comes up from Geary Boulevard beside the wall
        dict(wall=True, line=[(-1201.2, 732.8), (-1201.2, 736.05), (-1192.6, 737.6), (-1192.0, 734.3)], hi=[46.44, 46.42, 46.41, 46.40], lo=[44.15, 44.16, 44.33, 44.36]),
    ],
    flights=[dict(n=4, foot=[(-1225.0, 764.9), (-1222.8, 765.5), (-1218.8, 766.55), (-1213.1, 768.35), (-1209.2, 769.35), (-1205.4, 770.6), (-1201.6, 771.95), (-1197.7, 772.7), (-1195.15, 773.1)],
                  top=[(-1225.35, 767.15), (-1223.3, 767.85), (-1219.4, 768.95), (-1213.6, 770.7), (-1209.7, 771.55), (-1205.8, 772.35), (-1201.9, 773.25), (-1197.9, 773.75), (-1195.2, 773.95)])],
    stairs=[dict(line=[(-1201.2, 734.85), (-1194.7, 736.0)], levels=(46.43, 44.28), osm=148481451)],
    # the wall along Geary Boulevard holds the whole square, with its top at 46.5; `out`: pieces of ground_walls.pkl by a point of theirs
    street=dict(near=[(-1220.0, 729.7), (-1202.0, 732.7), (-1187.0, 735.1)], back=46.45, top=46.55, till=-1201.2),
    pit=[(-1201.2, 729.0), (-1201.2, 736.05), (-1192.6, 737.6), (-1192.0, 729.6)], pit_y=((-1201.2, 44.15), (-1192.0, 44.36)),
    # the round platform under the pagoda is part of its model (LANDMARKS): the ground lies under its paving and in front of its steps
    platform=dict(at=(-1220.563, 745.65), sector=(-102.5, 105.5), under=46.85, r=9.7, steps=11.3, middle=6.6, ground=47.15),
    bump=[(-1215.0, 731.0), (-1204.0, 733.0), (-1204.0, 737.3), (-1215.0, 736.0)],       # a planter on the square, not its ground
)
PLACES = [PEACE]


def lines():
    """[(line, hi, lo, wall)] of all pieces, straight ones."""
    for p in PLACES:
        for e in p["edges"]:
            q = np.array(e["line"], float)
            for k in range(len(q) - 1):
                yield q[k], q[k + 1], e["hi"][k:k + 2], e["lo"][k:k + 2], e["wall"]


def flights():
    """[(riser lines from the foot to the top, points (n, 2) each; level below the first at each point, level above the last)]"""
    out = []
    for p in PLACES:
        for f in p["flights"]:
            a, b = np.array(f["foot"], float), np.array(f["top"], float)
            e = next(e for e in p["edges"] if not e["wall"] and len(e["line"]) == len(b) and np.allclose(e["line"], b))
            out.append(([a + (b - a) * t for t in np.linspace(0, 1, f["n"])], np.array(e["lo"]), np.array(e["hi"])))
    return out


def stair(osm):
    """The line of a stair that the map has, foot first, and the levels of its ends, or None."""
    for p in PLACES:
        for s in p["stairs"]:
            if s["osm"] == osm:
                return shapely.LineString(s["line"][::-1]), s["levels"][::-1]
    return None


def replaced(g):
    """Is this one of the map's steps that lies in a flight of ours?"""
    return any(shapely.Polygon(np.concatenate([L[0], L[-1][::-1]])).buffer(0.8).intersection(g).length > 0.5 * g.length for L, _, _ in flights())


def samples(poly, but=None, over=-99.0, under=999.0):
    """The lidar's ground in cells of half a metre inside a polygon: places and heights."""
    x0, z0, x1, z1 = poly.bounds
    k0, i0, k1, i1 = int((z0 - Z0) * 2), int((x0 - X0) * 2), int((z1 - Z0) * 2) + 2, int((x1 - X0) * 2) + 2
    lo, hi = (np.array(np.load(WORK / f"ground05_{q}.npy", mmap_mode="r")[k0:k1, i0:i1]) for q in ("lo", "hi"))
    k, i = np.nonzero(np.isfinite(lo) & (hi - lo < 0.08))
    p, y = np.column_stack([X0 + (i + i0) / 2, Z0 + (k + k0) / 2]), (lo[k, i] + hi[k, i]) / 2
    m = shapely.contains_xy(poly, *p.T)
    if but is not None:
        m &= ~shapely.contains_xy(but, *p.T)
    m &= (y > over) & (y < under)
    return p[m], y[m]


def read(of, p, n=10):
    P, Y = of
    d, j = cKDTree(P).query(p, k=n)
    return np.median(Y[j], 1), d[:, 0]


def heights(q, F, cls, log):
    """New heights of the square: (cells k, i, height of the drawn ground there, only the lots' field)."""
    floor, D = shapely.Polygon(q["floor"]), q["platform"]
    c = np.array(D["at"])
    edges = [shapely.LineString(e["line"]) for e in q["edges"]]
    steps = shapely.union_all([shapely.Polygon(np.concatenate([L[0], L[-1][::-1]])).buffer(0.2) for L, _, _ in flights()])
    pit, disc = shapely.Polygon(q["pit"]), shapely.Point(c).buffer(D["steps"], quad_segs=32)
    low = samples(floor, shapely.union_all([steps, disc, pit.buffer(0.5), shapely.Polygon(q["bump"])]), 46.0, q["highest"])
    around = floor.union(shapely.union_all([steps, pit, disc]))
    high = samples(around.buffer(7), around.union(shapely.Polygon(q["bump"])).buffer(0.15), 46.0)
    x0, z0, x1, z1 = np.floor(np.array(around.buffer(8).bounds)).astype(int)
    zz, xx = np.meshgrid(np.arange(z0, z1 + 1), np.arange(x0, x1 + 1), indexing="ij")
    p = np.column_stack([xx.ravel(), zz.ravel()]).astype(float)
    pt = shapely.points(p)
    old = F["lot"][zz.ravel() - int(Z0), xx.ravel() - int(X0)] + CURB
    y, front = old.copy(), np.zeros(len(p), bool)
    inside = shapely.contains_xy(floor, *p.T)
    off = np.min([shapely.distance(g, pt) for g in edges], 0)
    v, _ = read(low, p)
    m = inside & (off < 5)
    y[m] = v[m]
    # above, beside the edges: what the lidar saw nearby, or else the edge's own level
    L = list(lines())
    d = np.array([shapely.distance(shapely.LineString([a, b]), pt) for a, b, *_ in L])
    own = np.empty(len(p))
    for k, (a, b, hi, _, _) in enumerate(L):
        s = d.argmin(0) == k
        own[s] = np.interp((p[s] - a) @ (b - a) / ((b - a) @ (b - a)), [0, 1], hi)
    v, near = read(high, p)
    v = np.clip(np.where(near < 1.2, v, own), own - 0.15, own + 0.15)
    f = 1 - gd.ease((off - 1.5) / 2.0)
    m = ~inside & (off < 3.5) & ~shapely.contains_xy(pit, *p.T)
    y[m] = (old * (1 - f) + v * f)[m]
    # the wall at the street: level up to it and, for the lots' field, a little further
    S = q["street"]
    W = [np.concatenate([w["fp"][[0, -1]]]) for w in street_runs(q, pickle.load(open(WORK / "ground_walls.pkl", "rb")))]
    a, b = min((w[0] for w in W), key=lambda v: v[0]), max((w[1] for w in W), key=lambda v: v[0])
    u = (b - a) / np.hypot(*(b - a))
    s, dep = (p - a) @ u, (p - a) @ np.array([-u[1], u[0]])
    on = (s > -0.3) & (s < np.hypot(*(b - a)) + 0.3) & (dep > -2.6) & (dep < 6.0) & ~shapely.contains_xy(disc, *p.T)
    v, near = read(high, p)
    w, close = read(low, p)
    v = np.where((close < near) & (close < 3), w, np.where(near < 2.5, v, S["back"]))
    f = gd.ease((dep - 0.4) / 2.0)
    v = S["back"] * (1 - f) + v * f
    f = 1 - gd.ease((dep - 4) / 2.0)
    y[on] = (old * (1 - f) + v * f)[on]
    front |= on & (dep < 0)
    m = shapely.contains_xy(pit, *p.T)
    y[m] = np.interp(p[m, 0], *zip(*q["pit_y"]))
    # under the platform and its steps
    r, th = np.hypot(*(p - c).T), np.degrees(np.arctan2(*(p - c).T[::-1]))
    m = (th > D["sector"][0]) & (th < D["sector"][1])
    e = c + (p - c) / np.maximum(r, 1e-6)[:, None] * (D["steps"] + 0.3)
    v, _ = read(low, e)
    w, near = read(high, e)
    ring = np.where(np.degrees(np.arctan2(*(p - c).T[::-1])) < -60, np.clip(w, 46.42, 46.9), v)
    s = m & (r < D["steps"] + 0.6)
    f = gd.ease((r - 8.2) / (D["r"] - 8.2))
    y[s] = (np.minimum(D["under"], 46.85) * (1 - f) + ring * f)[s]
    s = ~m & (r < D["steps"])
    y[s] = np.minimum(y[s], D["ground"])                        # boulders and shrubs in its bed
    y[r < D["middle"]] = D["under"]
    k, i = zz.ravel() - int(Z0), xx.ravel() - int(X0)
    lot = np.isin(cls[k, i], (0, 4, 5, 7, 8))
    go = (np.abs(y - old) > 0.01) & (lot | front)
    log(f"{q['name']}: {int((go & lot).sum())} cells of 1 m move, {y[go & lot].min() if (go & lot).any() else 0:.2f} .. {y[go & lot].max() if (go & lot).any() else 0:.2f} m; floor from {len(low[0])} points, ground around it from {len(high[0])}")
    return k[go], i[go], y[go], lot[go]


def street_runs(q, runs):
    P = np.array(q["street"]["near"])
    return [r for r in runs if min(np.hypot(*(np.asarray(r["fp"])[None] - P[:, None]).reshape(-1, 2).T)) < 0.8]


def street_wall(q, runs):
    """The runs along the street as high as the square, and open where its stair comes down."""
    S = q["street"]
    for r in street_runs(q, runs):
        if r["p"][0, 0] < S["till"] < r["p"][-1, 0]:
            at = lambda P, V: np.concatenate([V[P[:, 0] < S["till"]], [np.array([np.interp(S["till"], P[:, 0], c) for c in np.atleast_2d(V.T)]).squeeze()]])  # noqa: E731
            for ref, keys in (("fp", ("fn", "fy", "fp")), ("p", ("off", "foot", "back", "top", "s", "p"))):
                P = r[ref].copy()
                for k in keys:
                    r[k] = at(P, np.asarray(r[k]))
        r["back"], r["top"], r["fy"] = np.full(len(r["p"]), S["back"]), np.full(len(r["p"]), S["top"] - r["cap"]), np.full(len(r["fp"]), S["back"])
        r["deep"] = 1.2


def flush(places, R, F, cls, street, moved, log=print):
    """No walls inside these places, and the ground as high as the pavement beside them. -> the walls, `moved` gets the cells"""
    for g in places:
        R = [r for r in R if not shapely.contains_xy(g.buffer(1.0), *np.asarray(r["fp"]).T).all()]
        x0, z0, x1, z1 = np.floor(g.bounds).astype(int)
        zz, xx = (v.ravel() for v in np.meshgrid(np.arange(z0, z1 + 2), np.arange(x0, x1 + 2), indexing="ij"))
        m = shapely.contains_xy(g.buffer(0.5), xx, zz)
        x, z = xx[m], zz[m]
        k, i = z - int(Z0), x - int(X0)
        F["lot"][k, i] = street[k, i]
        m = np.isin(cls[k, i], (0, 4, 5, 7, 8))
        k, i = k[m], i[m]
        moved.append(np.column_stack([x[m], z[m], F["final"][k, i] + CURB, street[k, i] + CURB]))
        F["final"][k, i] = street[k, i]
        log("bare ground:", int(m.sum()), "cells of 1 m,", len(R), "walls at the streets left")
    return R


def terraces(R, F, cls, street, moved, log=print):
    """ground_sites.TERRACES: the walls anew, level along their tops, and the ground behind them up to that level. -> the walls, `moved` gets the cells"""
    for q in ground_sites.TERRACES:
        old = min(R, key=lambda r: np.hypot(*(np.asarray(r["fp"]) - q["old"]).T).min())
        assert np.hypot(*(np.asarray(old["fp"]) - q["old"]).T).min() < 0.3, q["name"]
        new = []
        for w in q["walls"]:
            line = np.array(w["line"], float)
            if "after" in w:
                p = np.asarray(old["fp"], float)
                line = np.concatenate([line, p[np.hypot(*(p - w["after"]).T).argmin() + 1:]])
            p, n, corner = gw.sample_line(line, False)
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            r = gw.piece(dict(p=p, n=n, corner=corner, foot=gw.bil(street, p) + CURB, up=True, wild=old["wild"]), np.arange(len(p)), s, np.full(len(p), w["level"]),
                         (old["cap"], old["over"], old["thick"], 0.09 - old["cap"], 0.0), old["look"])
            r["top"] = np.full(len(r["top"]), w["level"] + 0.10 - old["cap"])            # a hand's breadth over the ground, level all along
            r["deep"] = 0.6
            new.append(r)
        R = [r for r in R if r is not old] + new
        # the ground: the lots' field a little beyond the walls too, so that it is level right up to them
        core = shapely.Polygon(q["core"])
        ahead = shapely.union_all([shapely.LineString(w["line"]).buffer(-2.6, single_sided=True) for w in q["walls"]] + [shapely.LineString(new[0]["fp"]).buffer(-2.6, single_sided=True)])
        x0, z0, x1, z1 = np.floor(np.array(core.buffer(q["soft"] + 3).bounds)).astype(int)
        zz, xx = (v.ravel() for v in np.meshgrid(np.arange(z0, z1 + 2), np.arange(x0, x1 + 2), indexing="ij"))
        k, i, pt = zz - int(Z0), xx - int(X0), shapely.points(xx, zz)
        front = shapely.contains(ahead, pt) & ~shapely.contains(core, pt)
        w = np.where(front & (shapely.distance(core, pt) < 2.7), 1.0, 1 - gd.ease(shapely.distance(core, pt) / q["soft"]))
        lot = np.isin(cls[k, i], (0, 4, 5, 7, 8)) & ~front
        y = F["lot"][k, i] + CURB
        if len(q["walls"]) > 1:                                                          # where the wall is lower the ground runs down to that
            s = q["walls"][0]
            m = front & (shapely.distance(shapely.LineString(s["line"]), pt) < shapely.distance(shapely.LineString(q["walls"][1]["line"]), pt))
            w[m] = 0
        new = y + (np.clip(y, q["low"], q["high"]) - y) * w
        go = (np.abs(new - y) > 0.01) & (lot | front)
        F["lot"][k[go], i[go]] = new[go] - CURB
        go &= lot
        moved.append(np.column_stack([xx[go], zz[go], F["final"][k[go], i[go]] + CURB, new[go]]))
        F["final"][k[go], i[go]] = new[go] - CURB
        log(f"{q['name']}: walls of {', '.join('%.1f' % r['s'][-1] for r in R[-len(q['walls']):])} m, up to {max(float((r['top'] - r['foot']).max()) for r in R[-len(q['walls']):]):.2f} m high; {int(go.sum())} cells of 1 m, {(new - y)[go].min():+.2f} .. {(new - y)[go].max():+.2f} m")
    return R


def main(log=print, dry=False):
    D = pickle.load(open(WORK / "ground_drops.pkl", "rb"))
    R = pickle.load(open(WORK / "ground_walls.pkl", "rb"))
    F = {k: np.load(WORK / f"ground_h_{k}.npy") for k in FIELDS}
    cls = np.load(WORK / "surface_class.npy", mmap_mode="r")
    if any(w.get("kind") == "sunk" for w in D["walls"]):
        return log("is there already")
    moved = []
    for q in PLACES:
        k, i, y, lot = heights(q, F, cls, log)
        moved.append(np.column_stack([i + int(X0), k + int(Z0), F["final"][k, i] + CURB, y])[lot])
        F["lot"][k, i] = y - CURB
        F["final"][k[lot], i[lot]] = y[lot] - CURB
        street_wall(q, R)
    # where a model's own steps lie there is no wall of ours, and the ground goes on from the pavement
    street = np.load(WORK / "ground_h_street.npy", mmap_mode="r")
    R = flush((*ground_sites.BARE, *ground_sites.PAVED), R, F, cls, street, moved, log)
    log("walls drawn straight, moved by", round(ground_sites.straighten(R), 2), "m at most")
    R = terraces(R, F, cls, street, moved, log)
    base = {k: v for k, v in D["walls"][0].items()}
    for a, b, hi, lo, wall in lines():
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a))
        w = base | dict(a=a, b=b, len=float(np.hypot(*(b - a))), tied=(True, True), n=n, kind="sunk", fence=0.0)
        p = gd.samples(w)
        t = np.linspace(0, 1, len(p))
        w |= dict(p=p, g=np.ones(len(p)), hi=np.interp(t, [0, 1], hi), lo=np.interp(t, [0, 1], lo), J=float(np.mean(hi) - np.mean(lo)))
        D["walls"].append(w)
        if not wall:
            continue
        c = len(p)
        run = gw.piece(dict(p=p, n=np.tile(n, (c, 1)), corner=np.zeros(c, bool), foot=w["lo"], up=True, wild=False), np.arange(c), t * w["len"], w["hi"], (0.09, 0.0, 0.34, -0.08, -0.08), (gw.POURED, 6))
        run["top"] = np.interp(run["s"], t * w["len"], w["hi"]) - 0.08                     # level with the paving behind, whatever piece() thinks of low walls
        run["deep"] = 0.6
        gd.thin(run)
        D["runs"].append(run)
    M = np.concatenate(moved)
    if dry:
        return D, F, R, M
    for k, g in F.items():
        put(WORK / f"ground_h_{k}.npy", g)
    put(WORK / "ground_drops.pkl", D)
    put(WORK / "ground_walls.pkl", R)
    G = gd.Ground(D["walls"])
    put(WORK / "ground_drops_near.npy", G.band(gd.FADE + 0.1, 1).astype(np.uint8) + G.band(1.2, 1))
    J = json.loads((OUT / "height.json").read_text())
    q = np.frombuffer((OUT / "height.bin").read_bytes(), "<u2").reshape(J["nz"], J["nx"]).copy()
    u, v = (M[:, 1] - J["z0"]) / J["step"], (M[:, 0] - J["x0"]) / J["step"]
    g = (u % 1 == 0) & (v % 1 == 0)
    q[u[g].astype(int), v[g].astype(int)] = np.rint((M[g, 3] - CURB - J["base"]) / J["scale"]).astype("<u2")
    put(OUT / "height.bin", q.tobytes())
    log("height.bin:", int(g.sum()), "knots")
    np.savez_compressed(WORK / "ground_sunk.npz", x=M[:, 0], z=M[:, 1], old=M[:, 2], new=M[:, 3])
    return D, F, R, M


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
