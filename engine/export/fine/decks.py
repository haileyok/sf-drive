"""The roadway on the decks: freeways, their ramps, bridges of streets and footbridges (engine/export/landmarks_plan.json `decks_list`).

GROUND makes each deck's slab, 25 cm thick, flush with its outline: the top (asphalt on freeways, concrete on the others, as the round drew
them), the edge round it and the underside; LANDMARKS makes the girders below the slab, the columns, the bents and the parapets. Whoever
walks or drives finds the lower street in ground.pak and the deck in deck.pak (the same packing, 255 wherever there is no deck).

The height of a deck's top is the round's (pipeline/ground_decks.py fits each piece from the survey; its `deck` meshes carry it). Not
ground_h_deck.npy: that is the street level under the decks (it agrees with ground_h_road.npy to a few cm there). Where two decks overlap
(a ramp running on below a freeway), each takes the round's triangles that continue its own height.

  python decks.py            # the tops of all decks into CACHE (some 30 s; ground_plain.py makes them when they are missing)

CACHE (npz): n, and per deck k: h<k> heights (float32, rows to the north, 1 m apart, NaN far from the deck), o<k> the scene position of
h<k>[0, 0] (world less (830, 0, 2135)); a deck's top at scene (x, z) is h<k> read bilinearly there, its underside 25 cm lower.
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage

from tiles import R7, TILE, sfm

PLAN = Path(__file__).resolve().parents[1] / "landmarks_plan.json"
CACHE = Path(os.environ.get("SF_DECKS", Path.home() / "scratch-ref/sf-drive/work/ground/deck_tops.npz"))
VERSION = 2                   # of the cache: 2 with the pieces where roadways cross or run side by side at a step
ORIGIN = np.array([830.0, 0.0, 2135.0])
THICK = 0.25                  # m: the slab
SEG = 4.0                     # m: longest edge of the top's outline, and some 16 m2 at most a triangle, to follow the deck's curve
PAD = 3                       # m of heights kept round each outline


def plan():
    """[dict(k, poly (world xz), freeway, y0)] of the decks in LANDMARKS' plan."""
    out = []
    for k, q in enumerate(json.loads(PLAN.read_text())["decks_list"]):
        p = shapely.Polygon(np.asarray(q["outline"]) + ORIGIN[[0, 2]], [np.asarray(h) + ORIGIN[[0, 2]] for h in q["holes"]])
        out.append(dict(k=k, poly=shapely.make_valid(p) if not p.is_valid else p, freeway=bool(q["freeway"]), y0=float(q["y0"])))
    return out


SITE_IN = 0.3                 # m: the plan's sites are drawn to 0.3 m; the hole stays that much inside them, so that no slot opens at their edge


LANDMARKS = {"deck", "girder", "parapet", "column"}     # the round's deck structure: LANDMARKS' in the map's tiles (here the slab instead)


def landmarks_ground(ms, box):
    """A tile's meshes as fine/split.py has them (scene frame, float32) for the tile's box (world): without the round's deck structure, with
    holes where the landmarks lay their own ground, with the decks' slabs. Returns (meshes, the slabs' tops as slabs() gives them)."""
    import cutout
    ms = [m for m in ms if m["name"] not in LANDMARKS]
    holes = site_holes(box)
    if holes is not None:
        ms, _ = cutout.cut(ms, holes, (ORIGIN[0], ORIGIN[2]))
    more, tops_ = slabs(box)
    for m in more:
        ms.append(dict(name=m["name"], material=m["material"], position=(m["position"] - ORIGIN).astype(np.float32),
                       normal=m["normal"].astype(np.float32), index=np.asarray(m["index"], np.uint32).reshape(-1),
                       **({"color": np.asarray(m["color"], np.uint8)} if "color" in m else {})))
    return ms, tops_


def site_holes(box):
    """Where a landmark lays its own ground (the plan's `sites`: the Pyramid's park, City Hall's steps) in the box (x0, z0, x1, z1, world), less
    SITE_IN round the edge: a shapely geometry in world xz, or None."""
    B = shapely.box(*box).buffer(1.0)
    ps = []
    for l in json.loads(PLAN.read_text())["landmarks"]:
        for r in l.get("sites", []):
            p = shapely.Polygon(np.asarray(r) + ORIGIN[[0, 2]])
            p = shapely.make_valid(p) if not p.is_valid else p
            if p.intersects(B):
                ps.append(p.buffer(-SITE_IN, join_style="mitre"))
    H = shapely.union_all(ps) if ps else None
    return None if H is None or H.is_empty else H


def _round_tops(tiles):
    """The round's deck tops in the round's tiles: (m, 3, 3) world triangles that look up."""
    T = []
    for a, b in sorted(tiles):
        f = R7 / "data/ground" / f"{a}_{b}.sfm"
        if not f.exists():
            continue
        for m in sfm.read(f):
            if m["name"] != "deck":
                continue
            V = np.asarray(m["position"], np.float64) + [a * TILE, 0, b * TILE]
            t = V[np.asarray(m["index"], np.int64).reshape(-1, 3)]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            T.append(t[np.abs(n[:, 1]) > 0.9 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)])
    return np.concatenate(T) if T else np.zeros((0, 3, 3))


def _grid(poly):
    x0, z0, x1, z1 = poly.bounds
    gx0, gz0 = int(np.floor(x0)) - PAD, int(np.floor(z0)) - PAD
    return gx0, gz0, int(np.ceil(x1)) + PAD - gx0 + 1, int(np.ceil(z1)) + PAD - gz0 + 1


def _raster(T, g):
    """Heights of triangles T at the 1 m nodes of grid g (x0, z0, nx, nz), the nearest node's where none lies on one; None without T."""
    import map as gm
    gx0, gz0, nx, nz = g
    if not len(T):
        return None
    n = max(nx, nz)
    img = np.zeros((n, n, 1), np.float32)
    cov = np.zeros((n, n), np.bool_)
    gm._raster(np.ascontiguousarray(T[:, :, [0, 2]], np.float64), np.ascontiguousarray(T[:, :, 1:2], np.float64), img, cov, n, gx0 - 0.5, gz0 - 0.5, 1.0, 1)
    h, c = img[:nz, :nx, 0], cov[:nz, :nx]
    if not c.any():
        return None
    _, idx = ndimage.distance_transform_edt(~c, return_indices=True)
    return h[tuple(idx)]


def _at(h, g, x, z):
    return ndimage.map_coordinates(h, [np.asarray(z) - g[1], np.asarray(x) - g[0]], order=1, mode="nearest")


# ---- levels: where one roadway of a deck passes under another, or runs beside it at a step ----------------------------------------------
# The plan's outline of a deck is the union of all its roadways, and the round's survey sees the top one only. Where two roadways of one
# deck cross at two levels (deck 18 at the 101/80 junction), one surface over the outline would climb from the lower to the upper and make
# a wall; where two run side by side at different heights (the Bay Bridge's approach), the surface would slope from one to the other. In
# such a zone the deck is cut into a piece per sheet of the survey that goes on smoothly, each with its own heights, split where the survey
# changes from one to the other (made smooth); where two roadways cross (OpenStreetMap's ways, the file the round read, and the survey's
# heights along them), the lower sheet runs on under the upper within the lower roadway's strip, filled in smoothly where the survey could
# not see it. Each piece's heights are the survey's of its own sheet, so that it meets the rest of the deck round the zone as before.

OSM = Path(os.environ.get("SF_OSM", R7 / "work/ground_osm.pkl"))
ROADS = ("motorway", "motorway_link", "trunk", "trunk_link")
GAP = 3.0                     # m: two roadways of one deck crossing this far apart in height are two levels
REACH = 20.0                  # m: the region of a crossing reaches this far round where the two roadways overlap
LANE = 3.7                    # m: a lane, for a first guess at a roadway's width


def _roads(poly):
    """OpenStreetMap's freeway ways on bridges over the deck: [(line (world xz), lanes)], cut to 60 m round the deck."""
    import pickle
    global _osm
    if _osm is None:
        ways, _ = pickle.loads(OSM.read_bytes())
        _osm = [(g, int(str(t.get("lanes", "2")).split(";")[0]) if str(t.get("lanes", "2")).split(";")[0].isdigit() else 2)
                for g, t in ways if t.get("highway") in ROADS and t.get("bridge", "no") != "no" and g.geom_type == "LineString"]
    B = poly.buffer(60.0)
    out = []
    for g, n in _osm:
        if g.intersects(poly):
            for q in shapely.get_parts(g.intersection(B)):
                if q.geom_type == "LineString" and q.length > 1.0:
                    out.append((q, n))
    return out


_osm = None


def _profile(C, Y, tree, line, s0, lo=10.0, hi=70.0):
    """The height of the round's deck along `line` at arc length s0, from its triangles (centroids C (n, 2), heights Y) within 1.5 m of the
    line lo..hi either side: a quadratic through most of them (where the line passes under another roadway the survey has that one)."""
    s = np.r_[np.arange(s0 - hi, s0 - lo, 2.0), np.arange(s0 + lo, s0 + hi, 2.0)]
    s = s[(s >= 0) & (s <= line.length)]
    if len(s) < 6:
        return None
    pi, ti = tree.query(shapely.line_interpolate_point(line, s), predicate="dwithin", distance=1.5)
    if len(pi) < 6:
        return None
    u = np.unique(pi)
    S = s[u] - s0
    H = np.array([np.median(Y[ti[pi == q]]) for q in u])
    if len(S) < 6:
        return None
    rng = np.random.default_rng(7)
    best = None
    for _ in range(120):
        q = rng.choice(len(S), 3, replace=False)
        if len(np.unique(S[q])) < 3:
            continue
        c = np.polyfit(S[q], H[q], 2)
        inl = np.abs(np.polyval(c, S) - H) < 0.6
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 5:
        return None
    return float(np.polyval(np.polyfit(S[best], H[best], 2), 0.0))


def _crossings(poly, roads, C, Y, tree):
    """[(point, a, b, ya, yb)]: roadways a, b (indices into roads) crossing inside the deck's outline more than GAP apart in height."""
    out = []
    lines = [r[0] for r in roads]
    for a in range(len(lines)):
        for b in range(a + 1, len(lines)):
            x = lines[a].intersection(lines[b])
            for p in shapely.get_parts(x):
                if p.geom_type != "Point" or not poly.contains(p):
                    continue
                ends = [shapely.Point(q) for g in (lines[a], lines[b]) for q in (g.coords[0], g.coords[-1])]
                if min(p.distance(e) for e in ends) < 0.5:          # one way going on as the other, or two meeting
                    continue
                ya, yb = _profile(C, Y, tree, lines[a], lines[a].project(p)), _profile(C, Y, tree, lines[b], lines[b].project(p))
                if ya is not None and yb is not None and abs(ya - yb) > GAP:
                    out.append((p, a, b, ya, yb))
    return out


def _strip(line, hl, hr):
    """The plan of a roadway: hl to its left, hr to its right of its line."""
    return shapely.union(shapely.buffer(line, hl, cap_style="flat", single_sided=True), shapely.buffer(line, -hr, cap_style="flat", single_sided=True))


def _widths(line, n, poly, others, zone):
    """How far the deck reaches left and right of a roadway's line (median over 2 m steps in `zone`, away from the others' strips; half the way
    to another roadway's line where that comes first), clamped round the lanes' guess."""
    w0 = LANE * n / 2 + 1.5
    s = np.arange(1.0, line.length - 1.0, 2.0)
    if not len(s):
        return w0, w0
    p = np.asarray([q.coords[0] for q in shapely.line_interpolate_point(line, s)])
    t = np.asarray([q.coords[0] for q in shapely.line_interpolate_point(line, np.minimum(s + 0.5, line.length))]) \
        - np.asarray([q.coords[0] for q in shapely.line_interpolate_point(line, np.maximum(s - 0.5, 0.0))])
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    nl = np.column_stack([-t[:, 1], t[:, 0]])
    ok = shapely.contains_xy(zone, *p.T) & shapely.contains_xy(poly, *p.T)
    if others is not None:
        ok &= ~shapely.contains_xy(others, *p.T)
    rim = poly.boundary
    res = []
    for side in (1.0, -1.0):
        d = []
        for q, v in zip(p[ok], nl[ok]):
            ray = shapely.LineString([q, q + side * v * 16.0])
            hit = [shapely.Point(q).distance(g) for g in shapely.get_parts(ray.intersection(rim)) if not g.is_empty]
            d.append(min(hit) if hit else np.nan)
        d = np.asarray(d, float)
        res.append(float(np.clip(np.nanmedian(d), 0.6 * w0, 1.8 * w0)) if np.isfinite(d).sum() >= 3 else w0)
    return res[0], res[1]


def _inpaint(h, known, where):
    """h with the cells of `where` that are not `known` filled smoothly (each the mean of its four neighbours) from the known ones."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    U = where & ~known
    if not U.any() or not known.any():
        return h
    _, idx = ndimage.distance_transform_edt(~known, return_indices=True)
    near = h[tuple(idx)]
    n = int(U.sum())
    num = -np.ones(h.shape, np.int64)
    num[U] = np.arange(n)
    uy, ux = np.nonzero(U)
    rows, cols, vals = [], [], []
    deg = np.full(n, 1e-4)
    b = 1e-4 * near[uy, ux]                                  # (a whisper of the nearest known: no island left without an answer)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        vy, vx = uy + dy, ux + dx
        ok = (vy >= 0) & (vy < h.shape[0]) & (vx >= 0) & (vx < h.shape[1])
        i, vy, vx = np.flatnonzero(ok), vy[ok], vx[ok]
        ku, kk = U[vy, vx], known[vy, vx]
        deg[i[ku | kk]] += 1
        rows.append(i[ku]); cols.append(num[vy[ku], vx[ku]]); vals.append(-np.ones(int(ku.sum())))
        np.add.at(b, i[kk], h[vy[kk], vx[kk]])
    A = sparse.csr_matrix((np.concatenate([deg] + vals), (np.concatenate([np.arange(n)] + rows), np.concatenate([np.arange(n)] + cols))), shape=(n, n))
    out = h.copy()
    out[U] = spsolve(A, b)
    return out


def _levels(poly, T, h, g):
    """Where roadways of one deck cross at two levels, or run side by side at a step: (regions (polygon), [(piece polygon, heights, grid)]),
    or None. T: the deck's own triangles of the round (m, 3, 3); h, g: its heights over the whole deck as build_tops rasters them."""
    if not len(T):
        return None
    c = T.mean(1)
    C, Y = c[:, [0, 2]], c[:, 1]
    roads = _roads(poly)
    X = _crossings(poly, roads, C, Y, shapely.STRtree(shapely.points(C))) if len(roads) >= 2 else []
    first = {r: _strip(roads[r][0], LANE * roads[r][1] / 2 + 1.5, LANE * roads[r][1] / 2 + 1.5) for _, a, b, _, _ in X for r in (a, b)}
    R = shapely.union_all([shapely.intersection(first[a], first[b]).buffer(REACH) for _, a, b, _, _ in X]) if X else shapely.Polygon()
    Z = shapely.union(R, _step_zones(poly, h, g))
    pieces, regions = [], []
    todo = [(q, False) for q in shapely.get_parts(Z) if q.geom_type == "Polygon" and q.area > 1.0]
    tight = None
    while todo:
        z, close = todo.pop(0)
        under = []
        for p, a, b, ya, yb in X:
            if not z.contains(p):
                continue
            lo, hi = (a, b) if ya < yb else (b, a)
            ln = max((q for q in shapely.get_parts(roads[lo][0].intersection(z.buffer(40.0))) if q.geom_type == "LineString"), key=lambda q: q.length)
            S = _strip(ln, *_widths(ln, roads[lo][1], poly, first[hi].buffer(2.0), z.buffer(30.0)))
            under.append((S, ln, first[hi], roads[hi][0], lo, hi))
        ps = _sheets(poly, z, T, C, under, (h, g))
        if ps:
            pieces += ps
            regions.append(z)
        elif not under and not close:
            # one sheet: a ramp leaving the freeway joins it smoothly at its gore within the zone. Closer round the step, where it is high
            if tight is None:
                tight = _step_zones(poly, h, g, STEP_TIGHT, REACH_TIGHT)
            for q in shapely.get_parts(shapely.intersection(z, tight)):
                if q.geom_type == "Polygon" and q.area > 1.0:
                    todo.append((q, True))
    return (shapely.union_all(regions), pieces) if pieces else None


STEP = 0.4                    # m: neighbouring 1 m nodes of one deck further apart in height are two roadways side by side, one above the other
STEP_REACH = 15.0             # m: the zone of such a step reaches this far round it
STEP_TIGHT, REACH_TIGHT = 1.0, 10.0     # m: the same, closer round it, where a ramp joins the freeway smoothly within the wider zone
STEEP = 0.25                  # a slope no deck has (8 % grade and 6 % banking at most): the survey's between two levels
SMOOTH = 0.3                  # m: neighbouring nodes of the survey's deck this close in height go on as one sheet (the steepest freeway: 8 %; the survey bends more)
SAME = 0.3                    # m: two sheets this close in height along most (80 %) of where they meet are one
OVER = 0.35                   # m: a piece reaches this far over its neighbour at a step (the higher's slab over the lower's edge)
BLUR = 4.0                    # m: how far the survey's staircase between two sheets is smoothed


def _step_zones(poly, h, g, step=None, reach=None):
    """Where the deck's heights jump by more than `step` (STEP) inside its outline (not by its edge), `reach` (STEP_REACH) round: polygons
    (world xz)."""
    step, reach = step or STEP, reach or STEP_REACH
    ny, nx = h.shape
    zz, xx = np.mgrid[g[1]:g[1] + ny, g[0]:g[0] + nx]
    ins = shapely.contains_xy(poly.buffer(-0.8), xx.ravel(), zz.ravel()).reshape(h.shape)
    hh = np.nan_to_num(h)
    J = np.zeros(h.shape, bool)
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        d = (np.abs(hh[a] - hh[b]) > step) & ins[a] & ins[b]
        J[a] |= d
        J[b] |= d
    if step <= STEP:                                    # and where the survey runs steeper than any deck does: its slope between two levels
        gz, gx = np.gradient(hh)
        J |= ins & (np.hypot(gx, gz) > STEEP)
    lab, n = ndimage.label(J, np.ones((3, 3)))
    if not n:
        return shapely.Polygon()
    k = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel())[1:] >= 4) + 1)
    if not k.any():
        return shapely.Polygon()
    Z = shapely.union_all(shapely.buffer(shapely.points(xx[k], zz[k]), reach, quad_segs=4))
    return shapely.intersection(Z, poly.buffer(PAD))


def _below(field, g):
    """Where a smooth field over the nodes of grid g is below 0: a polygon (world xz) whose outline runs between the nodes where the field
    crosses 0 (marching squares), so that two fields of opposite sign give the same line."""
    from skimage import measure
    F = np.pad(np.asarray(field, np.float64), 1, constant_values=1.0)
    F = np.where(np.isfinite(F), F, 1.0)
    out = shapely.Polygon()
    for c in measure.find_contours(F, 0.0):
        if len(c) < 4:
            continue
        p = shapely.Polygon(np.column_stack([c[:, 1] - 1 + g[0], c[:, 0] - 1 + g[1]]))
        p = shapely.make_valid(p) if not p.is_valid else p
        out = shapely.symmetric_difference(out, p)
    return shapely.make_valid(out)


def _sheets(poly, Z, T, C, under=(), main=None):
    """A zone of a deck where its roadways cross or run side by side at a step: a piece per sheet of the survey's deck that goes on smoothly
    (cut off from the others by the step), split where the survey changes from one to the other and made smooth, each piece OVER over the next
    where they differ in height; its heights its sheet's, filled in where the survey saw another. under: [(strip, line) of a roadway passing
    under another, (strip, line) of that one, their roads' numbers]: the lower sheet goes on under the upper's within its strip. Where the
    zone holds one sheet only (a ramp leaving the freeway, the survey's slope between them unbroken), split between OpenStreetMap's ways,
    if those pieces meet main (the deck's heights and their grid) round the zone. [(piece, heights, grid)], or [] (also if a crossing's two
    roadways lie on one sheet: the survey does not tell them apart)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    g = _grid(Z.buffer(10.0))
    gx0, gz0, nx, nz = g
    near = shapely.contains_xy(Z.buffer(12.0), C[:, 0], C[:, 1])
    h, cov = _raster_cov(T[near], g)
    if h is None:
        return []
    zz, xx = np.mgrid[gz0:gz0 + nz, gx0:gx0 + nx]
    zone = shapely.contains_xy(Z.buffer(6.0), xx.ravel(), zz.ravel()).reshape(h.shape)
    ok = cov & zone
    num = -np.ones(h.shape, np.int64)
    num[ok] = np.arange(int(ok.sum()))
    rows, cols = [], []
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        e = ok[a] & ok[b] & (np.abs(h[a] - h[b]) < SMOOTH)
        rows.append(num[a][e]); cols.append(num[b][e])
    n = int(ok.sum())
    _, comp = connected_components(sparse.coo_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)), directed=False)
    size = np.bincount(comp)
    lab = -np.ones(h.shape, np.int64)
    lab[ok] = np.where(size[comp] >= 60, comp, -1)
    ids = list(np.unique(lab[lab >= 0]))
    if not ids or (len(ids) < 2 and under):
        return []
    # every node the nearest sheet's; sheets that meet at the same height (where the survey had a hole between them, or a slope too steep
    # for SMOOTH) are one
    _, idx = ndimage.distance_transform_edt(lab < 0, return_indices=True)
    full = lab[tuple(idx)]
    surf = {q: _inpaint(h, lab == q, zone) for q in ids}
    parent = {q: q for q in ids}

    def root(q):
        while parent[q] != q:
            q = parent[q]
        return q

    for a in ids:
        for b in ids:
            if a < b:
                edge = (full == a) & ndimage.binary_dilation(full == b) & zone
                if edge.sum() >= 3 and np.percentile(np.abs(surf[a][edge] - surf[b][edge]), 80) < SAME:
                    parent[root(a)] = root(b)
    # a roadway passing under another is seen on both sides of it, as two sheets: one, as are those of the one above it
    def through(line, avoid):
        p = np.asarray([v.coords[0] for v in shapely.line_interpolate_point(line, np.arange(0.0, line.length, 2.0))])
        p = p[~shapely.contains_xy(avoid, *p.T)]
        i, j = np.rint(p[:, 1] - gz0).astype(int), np.rint(p[:, 0] - gx0).astype(int)
        m = (i >= 0) & (i < nz) & (j >= 0) & (j < nx)
        i, j = i[m], j[m]
        i, j = i[zone[i, j]], j[zone[i, j]]
        r = [root(q) for q in full[i, j] if q >= 0]
        u, c = np.unique(r, return_counts=True) if r else (np.zeros(0, int), np.zeros(0, int))
        return [int(q) for q, k in zip(u, c) if k >= 3 and k >= 0.15 * len(r)]

    # (each line looked at away from all roadways crossing it: those above a lower one, those below an upper one)
    away = [(shapely.union_all([u[2] for u in under if u[5] != e[4]]), shapely.union_all([u[0] for u in under if u[4] != e[5]])) for e in under]
    for (S_lo, l_lo, S_hi, l_hi, _, _), (a_lo, a_hi) in zip(under, away):
        lo, hi = through(l_lo, a_lo), through(l_hi, a_hi)
        lo = [q for q in lo if q not in hi]                 # (where the lower runs close by the upper's edge)
        if not lo or not hi:
            return []
        for qs in (lo, hi):
            for q in qs[1:]:
                parent[root(q)] = root(qs[0])
    groups = {}
    for q in ids:
        groups.setdefault(root(q), []).append(q)
    if len(groups) >= 2:
        G = list(groups.values())
        by_ways = False
        own = [np.isin(lab, qs) for qs in G]
        # where one sheet gives way to the next: the survey's line between them (a staircase of its 1 m cells) made smooth, each node to the
        # sheet whose distance, blurred over BLUR, is least. (OpenStreetMap's ways would give straighter lines, but they end and start where
        # the decks do not, and a ramp's way takes a wedge of the freeway beside it.)
        far = np.stack([ndimage.gaussian_filter(ndimage.distance_transform_edt(~o), BLUR, mode="nearest") for o in own])
    elif under:
        return []
    else:
        by_ways = True
        # one sheet: a ramp leaving the freeway, the survey's slope between them unbroken. Between OpenStreetMap's ways, each node to the way
        # nearest for its width; each way's heights from the nodes well inside it (1 m from where it gives way); ways at one height are one
        ways = [(q, LANE * n / 2 + 1.0) for ln, n in _roads(poly) for q in shapely.get_parts(ln.intersection(Z.buffer(20.0)))
                if q.geom_type == "LineString" and q.length > 5.0]
        if len(ways) < 2:
            return []
        pts = shapely.points(xx.ravel(), zz.ravel())
        D = np.stack([shapely.distance(q, pts).reshape(h.shape) / w for q, w in ways])
        side = D.argmin(0)
        inner = [(side == r) & cov & zone & (D[r] < (w - 1.0) / w) for r, (_, w) in enumerate(ways)]
        keep = [r for r in range(len(ways)) if inner[r].sum() >= 30]
        if len(keep) < 2:
            return []
        D, inner = D[keep], [inner[r] for r in keep]
        side = D.argmin(0)
        Sw = [_inpaint(h, o, zone) for o in inner]
        par = list(range(len(keep)))

        def top(q):
            while par[q] != q:
                q = par[q]
            return q

        for a in range(len(keep)):
            for b in range(a + 1, len(keep)):
                edge = (side == a) & ndimage.binary_dilation(side == b) & zone
                if edge.sum() < 3 or np.percentile(np.abs(Sw[a][edge] - Sw[b][edge]), 80) < SAME:
                    par[top(a)] = top(b)
        gs = {}
        for q in range(len(keep)):
            gs.setdefault(top(q), []).append(q)
        if len(gs) < 2:
            return []
        G = list(gs.values())
        own = [np.any([inner[q] for q in qs], 0) for qs in G]
        far = np.stack([D[qs].min(0) for qs in G])
    side = far.argmin(0)
    S = [_inpaint(h, o, zone) for o in own]
    reg = [_below(np.where(zone, far[r] - np.min(np.delete(far, r, 0), 0), 1.0), g) for r in range(len(G))]

    def on(line, avoid, not_=-1):
        """The sheet most of a line's 2 m steps in the zone lie on, away from `avoid` (and other than `not_`)."""
        p = np.asarray([v.coords[0] for v in shapely.line_interpolate_point(line, np.arange(0.0, line.length, 2.0))])
        k = ~shapely.contains_xy(avoid, *p.T)
        i, j = np.rint(p[k, 1] - gz0).astype(int), np.rint(p[k, 0] - gx0).astype(int)
        m = (i >= 0) & (i < nz) & (j >= 0) & (j < nx)
        i, j = i[m], j[m]
        m = zone[i, j]
        if m.sum() < 3:
            return -1
        c = np.bincount(side[i[m], j[m]], minlength=len(G))
        if not_ >= 0:
            c[not_] = 0
        return int(c.argmax()) if c.max() > 0 else -1

    P = shapely.make_valid(poly.intersection(Z))
    more = {}
    for (S_lo, l_lo, S_hi, l_hi, _, _), (a_lo, a_hi) in zip(under, away):
        r_hi = on(l_hi, a_hi)
        r_lo = on(l_lo, a_lo, r_hi)
        if r_lo < 0 or r_hi < 0 or r_lo == r_hi:
            return []
        more.setdefault(r_lo, []).append(shapely.intersection(S_lo, reg[r_hi]))
    out = []
    for r in range(len(G)):
        mine = (side == r) & zone
        # over a neighbour only where the two differ in height (not where a ramp leaves the freeway at its gore: there they meet at the line)
        p = shapely.union_all([reg[r]] + [shapely.intersection(shapely.intersection(reg[r].buffer(OVER, join_style="mitre"), reg[q]),
                                                               _below(np.where(zone, 0.2 - np.abs(S[r] - S[q]), 1.0), g))
                                          for q in range(len(G)) if q != r])
        if r in more:
            p = shapely.union_all([p] + more[r])
        p = shapely.make_valid(p.intersection(P))
        p = shapely.union_all([q for q in shapely.get_parts(p) if q.geom_type == "Polygon" and q.area > 1e-3])
        if p.is_empty:
            continue
        area = shapely.contains_xy(p.buffer(PAD + 1.0), xx.ravel(), zz.ravel()).reshape(h.shape)
        hq = _inpaint(h, own[r], area | mine)
        far = ~shapely.contains_xy(p.buffer(PAD), xx.ravel(), zz.ravel()).reshape(h.shape)
        out.append((p, np.where(far, np.nan, hq).astype(np.float32), g))
    if by_ways and main is not None:                    # their heights guessed: only if they meet the rest of the deck round the zone
        rim = shapely.intersection(Z.boundary, poly.buffer(-0.5)).buffer(1e-3)
        for p, hq, _ in out:
            e = shapely.intersection(shapely.segmentize(p.boundary, 1.0), rim)
            q = [np.asarray(v.coords) for v in shapely.get_parts(e) if not v.is_empty and v.geom_type in ("LineString", "Point")]
            q = np.concatenate(q) if q else np.zeros((0, 2))
            if len(q) and np.percentile(np.abs(_at(np.nan_to_num(hq, nan=0.0), g, q[:, 0], q[:, 1])
                                               - _at(np.nan_to_num(main[0], nan=0.0), main[1], q[:, 0], q[:, 1])), 95) > 0.15:
                return []
    return out


def _raster_cov(T, g):
    """Heights of triangles T at the 1 m nodes of grid g and where any lies: (h, cov), (None, None) without T."""
    import map as gm
    gx0, gz0, nx, nz = g
    if not len(T):
        return None, None
    n = max(nx, nz)
    img = np.zeros((n, n, 1), np.float32)
    cov = np.zeros((n, n), np.bool_)
    gm._raster(np.ascontiguousarray(T[:, :, [0, 2]], np.float64), np.ascontiguousarray(T[:, :, 1:2], np.float64), img, cov, n, gx0 - 0.5, gz0 - 0.5, 1.0, 1)
    h, c = img[:nz, :nx, 0].astype(np.float64), cov[:nz, :nx]
    return (h, c) if c.any() else (None, None)


def build_tops(out=CACHE):
    """All decks' tops from the round's deck meshes into `out` (written whole, then moved into place)."""
    t0 = time.time()
    D = plan()
    tiles = set()
    for d in D:
        x0, z0, x1, z1 = d["poly"].bounds
        tiles |= {(a, b) for a in range(int(x0 // TILE), int(x1 // TILE) + 1) for b in range(int(z0 // TILE), int(z1 // TILE) + 1)}
    T = _round_tops(tiles)
    c = T.mean(1)
    near = [shapely.make_valid(d["poly"].buffer(0.6)) for d in D]
    inside = np.stack([shapely.contains_xy(p, c[:, 0], c[:, 2]) for p in near], 1)
    count = inside.sum(1)
    # each deck from the triangles only it holds; the shared ones go to the deck whose height they continue
    grids = [_grid(d["poly"]) for d in D]
    own = [_raster(T[inside[:, k] & (count == 1)], grids[k]) for k in range(len(D))]
    owner = np.where(count == 1, inside.argmax(1), -1)
    for t in np.nonzero(count > 1)[0]:
        ks = [k for k in np.nonzero(inside[t])[0] if own[k] is not None]
        if ks:
            owner[t] = min(ks, key=lambda k: abs(_at(own[k], grids[k], [c[t, 0]], [c[t, 2]])[0] - c[t, 1]))
    res, rep = {"n": np.array(len(D)), "v": np.array(VERSION)}, []
    for k in range(len(D)):
        h = _raster(T[owner == k], grids[k])
        g = grids[k]
        if h is None:                                   # nothing of the round's: level at y0
            h = np.full((g[3], g[2]), D[k]["y0"], np.float32)
        zz, xx = np.mgrid[g[1]:g[1] + g[3], g[0]:g[0] + g[2]]
        far = ~shapely.contains_xy(shapely.make_valid(D[k]["poly"].buffer(PAD)), xx.ravel(), zz.ravel()).reshape(h.shape)
        res[f"h{k}"] = np.where(far, np.nan, h).astype(np.float32)
        res[f"o{k}"] = np.array([g[0] - ORIGIN[0], g[1] - ORIGIN[2]], np.float64)
        lv = _levels(D[k]["poly"], T[owner == k], h, g)
        if lv is not None:                              # roadways crossing at two levels: a piece each there, the rest of the deck round them
            R, ps = lv
            rest = shapely.make_valid(D[k]["poly"].difference(shapely.union_all([p for p, _, _ in ps])))
            rest = shapely.union_all([p for p in shapely.get_parts(rest) if p.geom_type == "Polygon" and p.area > 1e-3])
            res[f"m{k}"] = np.frombuffer(shapely.to_wkb(rest), np.uint8)
            res[f"r{k}"] = np.frombuffer(shapely.to_wkb(R), np.uint8)
            res[f"n{k}"] = np.array(len(ps))
            for q, (p, hq, gq) in enumerate(ps):
                res[f"g{k}_{q}"] = np.frombuffer(shapely.to_wkb(p), np.uint8)
                res[f"h{k}_{q}"] = hq
                res[f"o{k}_{q}"] = np.array([gq[0] - ORIGIN[0], gq[1] - ORIGIN[2]], np.float64)
            print(f"deck {k}: {len(ps)} pieces where its roadways cross at two levels, {R.area:.0f} m2", flush=True)
        rep.append((k, int((owner == k).sum()), int(((owner == k) & (count > 1)).sum())))
    tmp = out.with_name(out.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **res)
    tmp.replace(out)
    print(f"deck tops: {len(D)} decks from {len(T)} of the round's triangles ({int((count > 1).sum())} shared, {int((count == 0).sum())} "
          f"outside every outline) into {out}, {out.stat().st_size / 1e6:.1f} MB; {time.time() - t0:.1f} s", flush=True)
    return rep


_tops = None
_pieces = None


def tops():
    """The cache, made when missing or of an older kind: {key: (heights, scene origin)}, key k for deck k, (k, q) for its piece q."""
    global _tops, _pieces
    if _tops is None:
        if not CACHE.exists() or int(np.load(CACHE).get("v", 1)) != VERSION:
            build_tops()
        z = np.load(CACHE)
        _tops, _pieces = {}, []
        for d in plan():
            k = d["k"]
            _tops[k] = (z[f"h{k}"], z[f"o{k}"])
            if f"n{k}" not in z:
                _pieces.append(dict(key=k, k=k, poly=d["poly"], freeway=d["freeway"], seam=None))
                continue
            seam = shapely.from_wkb(z[f"r{k}"].tobytes()).boundary
            _pieces.append(dict(key=k, k=k, poly=shapely.from_wkb(z[f"m{k}"].tobytes()), freeway=d["freeway"], seam=seam))
            for q in range(int(z[f"n{k}"])):
                _tops[(k, q)] = (z[f"h{k}_{q}"], z[f"o{k}_{q}"])
                _pieces.append(dict(key=(k, q), k=k, poly=shapely.from_wkb(z[f"g{k}_{q}"].tobytes()), freeway=d["freeway"], seam=seam))
    return _tops


def pieces():
    """[dict(key, k, poly (world xz), freeway, seam)]: each deck whole, or where its roadways cross at two levels, the rest of it and a piece per
    roadway there (seam: the line round those, where the pieces meet the rest at the same height and no edge is drawn)."""
    tops()
    return _pieces


def height(k, x, z):
    """Top of deck (or piece) k at world (x, z)."""
    h, o = tops()[k]
    return ndimage.map_coordinates(np.nan_to_num(h, nan=float(np.nanmean(h))), [np.asarray(z) - o[1] - ORIGIN[2], np.asarray(x) - o[0] - ORIGIN[0]],
                                   order=1, mode="nearest")


def _triangulate(p):
    """A polygon's plan triangles: (V (n, 2), F (m, 3)) with no point added on its outline beyond SEG's, F wound as the ground's are
    from above (the cross product of the edges points down)."""
    import triangle as trilib
    p = shapely.orient_polygons(p) if hasattr(shapely, "orient_polygons") else shapely.geometry.polygon.orient(p)
    V, S, holes, b = [], [], [], 0
    for r in [p.exterior] + list(p.interiors):
        c = np.asarray(shapely.segmentize(r, SEG).coords)[:-1]          # (ring by ring: segmentize of some polygon gives a multipolygon)
        V.append(c)
        S.append(np.column_stack([np.arange(len(c)), np.roll(np.arange(len(c)), -1)]) + b)
        b += len(c)
    for r in p.interiors:
        holes.append(np.asarray(shapely.Polygon(r).representative_point().coords)[0])
    A = dict(vertices=np.concatenate(V), segments=np.concatenate(S))
    if holes:
        A["holes"] = np.array(holes)
    o = A["vertices"].mean(0)
    A["vertices"] = A["vertices"] - o                   # the sums in metres round the middle
    r = trilib.triangulate(A, f"pYq25a{SEG * SEG:.0f}")
    W, F = r["vertices"] + o, r["triangles"].astype(np.int64)
    a, b, c = W[F[:, 0]], W[F[:, 1]], W[F[:, 2]]
    # plan cross (x, z): with y up the 3-d cross's y is -(that); the ground's tops have it pointing down, so the plan cross is positive
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    F = np.where((cr < 0)[:, None], F[:, [0, 2, 1]], F)
    return W, F


def slabs(box, paint=True):
    """The decks' slabs in the box (x0, z0, x1, z1, world): [mesh dict] in world coordinates (float64), and [(k, top triangles (m, 3, 3),
    freeway)] for the heights (a deck may come in pieces, pieces(): k is the deck's). The top and underside are cut at the box; edges only where
    the outline runs, not along the box nor where a deck's pieces meet the rest of it. paint: the freeways' lane lines on their tops too
    (decklines.py), as `deck lines` of paint_white and paint_yellow with colours."""
    B = shapely.box(*box)
    meshes, tops_, lines = {}, [], []
    kin = {}
    for d in pieces():
        kin.setdefault(d["k"], []).append(d)
    marks = {}
    if paint and any(d["freeway"] and d["poly"].intersects(B) for d in pieces()):
        import decklines
        marks = decklines.lines(box)
    for d in pieces():
        if d["poly"].is_empty or not d["poly"].intersects(B):
            continue
        q = d["poly"].intersection(B)
        for p in [g for g in shapely.get_parts(q) if g.geom_type == "Polygon" and g.area > 1e-4]:
            W, F = _triangulate(p)
            y = height(d["key"], W[:, 0], W[:, 1])
            top = np.column_stack([W[:, 0], y, W[:, 1]])
            T = top[F]
            n = -np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            N = np.zeros_like(top)
            for c in range(3):
                np.add.at(N, F[:, c], n)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            name, mat = ("deck road", "asphalt") if d["freeway"] else ("deck top", "structure")
            meshes.setdefault((name, mat), []).append((top, N, F))
            meshes.setdefault(("deck under", "structure"), []).append((top - [0, THICK, 0], np.tile([0.0, -1.0, 0.0], (len(top), 1)), F[:, [0, 2, 1]]))
            tops_.append((d["k"], T, d["freeway"]))
            own = [q for q in marks.get(d["key"], []) if q[0].intersects(p)]
            if own:
                lines += decklines.meshes(top, F, own)
            # the edge: every piece of the outline that is not the box's border, a quad from the top down THICK, looking out
            for r in [p.exterior] + list(p.interiors):
                c = np.asarray(shapely.segmentize(r, SEG).coords)
                a, b = c[:-1], c[1:]
                on = np.zeros(len(a), bool)
                for ax, v in ((0, box[0]), (0, box[2]), (1, box[1]), (1, box[3])):
                    on |= (np.abs(a[:, ax] - v) < 1e-7) & (np.abs(b[:, ax] - v) < 1e-7)
                a, b = a[~on], b[~on]
                if not len(a):
                    continue
                e = b - a
                ln = np.hypot(*e.T)
                k = ln > 1e-4
                a, b, e, ln = a[k], b[k], e[k], ln[k]
                mid = (a + b) / 2
                o = np.column_stack([e[:, 1], -e[:, 0]]) / ln[:, None]
                o = np.where(shapely.contains_xy(p, *(mid + o * 0.01).T)[:, None], -o, o)          # out of the deck
                # not where another piece of the deck goes on at the same height (only at a step, a crossing or the outline)
                if len(kin[d["k"]]) > 1:
                    q = mid + o * 0.05
                    own = height(d["key"], mid[:, 0], mid[:, 1])
                    on = np.zeros(len(a), bool)
                    for e2 in kin[d["k"]]:
                        if e2 is d:
                            continue
                        c2 = shapely.contains_xy(e2["poly"], *q.T)
                        if c2.any():
                            on[c2] |= np.abs(height(e2["key"], mid[c2, 0], mid[c2, 1]) - own[c2]) < 0.05
                    a, b, e, ln, mid, o = a[~on], b[~on], e[~on], ln[~on], mid[~on], o[~on]
                    if not len(a):
                        continue
                ya, yb = height(d["key"], a[:, 0], a[:, 1]), height(d["key"], b[:, 0], b[:, 1])
                m = len(a)
                P = np.concatenate([np.column_stack([a[:, 0], ya, a[:, 1]]), np.column_stack([b[:, 0], yb, b[:, 1]]),
                                    np.column_stack([a[:, 0], ya - THICK, a[:, 1]]), np.column_stack([b[:, 0], yb - THICK, b[:, 1]])])
                N3 = np.tile(np.column_stack([o[:, 0], np.zeros(m), o[:, 1]]), (4, 1))
                K = np.arange(m)
                Fq = np.concatenate([np.column_stack([K, K + m, K + 2 * m]), np.column_stack([K + m, K + 3 * m, K + 2 * m])])
                t = P[Fq]
                flip = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * N3[Fq[:, 0]]).sum(1) > 0
                Fq[flip] = Fq[flip][:, [0, 2, 1]]
                meshes.setdefault(("deck edge", "structure"), []).append((P, N3, Fq))
    out = []
    for (name, mat), parts in sorted(meshes.items()):
        base, Fs = 0, []
        for P, N, F in parts:
            Fs.append(F + base); base += len(P)
        out.append(dict(name=name, material=mat, position=np.concatenate([q[0] for q in parts]), normal=np.concatenate([q[1] for q in parts]),
                        index=np.concatenate(Fs)))
    for name, mat in sorted({(m["name"], m["material"]) for m in lines}):          # the lines and chevrons; the markers (decklines.py)
        ms, base, Fs = [m for m in lines if m["material"] == mat and m["name"] == name], 0, []
        for m in ms:
            Fs.append(m["index"] + base); base += len(m["position"])
        d = dict(name=name, material=mat, position=np.concatenate([m["position"] for m in ms]), normal=np.concatenate([m["normal"] for m in ms]),
                 index=np.concatenate(Fs))
        if all("color" in m for m in ms):
            d["color"] = np.concatenate([m["color"] for m in ms])
        out.append(d)
    return out, tops_


if __name__ == "__main__":
    for k, n, shared in build_tops(Path(sys.argv[1]) if len(sys.argv) > 1 else CACHE):
        print(f"  deck {k}: {n} triangles of the round's, {shared} of them shared")
