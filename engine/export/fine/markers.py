"""Raised pavement markers: yellow ones between the lines of a double yellow centre line, a blue one in the street opposite every hydrant (so
that fire crews find it at night), white ones in the gaps of the freeways' broken lane lines (fine/decklines.py puts those on the decks).

A marker is a little plastic housing 4 in square and 18 mm high, its two faces towards the traffic sloped (the reflectors), its top flat; it
sits on the road's own triangles, a millimetre into them. The double yellow lines are found in the paint itself, whichever finish laid it:
where two yellow lines run 5 to 35 cm apart, the strip between them (the paint closed over 25 cm, less the paint) is where the markers go,
every 40 ft along it. A hydrant is OpenStreetMap's or the rule's as STREETS placed it (round7 data/props), its marker 6 in off the middle of
the nearest street, on the hydrant's side.

  street(meshes, origin) -> [mesh dict]          meshes: a tile's ground (positions + origin = world); the markers on its streets (same frame)
  solids(points, angles, ys) -> (V, N, F)        markers at plan points (world), the way cars go, the height of the road under each
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import json
import pickle

import numpy as np
import shapely

from tiles import R7

SIZE, TOP, HIGH = 0.1016, 0.05, 0.018      # m: the base (4 in square), the top's length along the way, the height
SINK = 0.001                               # m into the road
STEP = 12.19                               # m: 40 ft between yellow markers
GAP = (0.05, 0.35)                         # m: how far apart a double yellow line's two lines may be
SHORTEST = 6.0                             # m: a gap shorter than this gets no markers
REACH = 15.0                               # m: a hydrant this near a street's middle has its marker there
OFF = 0.15                                 # m off the middle, on the hydrant's side
YELLOW_NEAR = 10.0                         # m: a yellow marker this near the street's middle line means a double yellow line there
BESIDE = 0.26                              # m from the double yellow's middle: just outside its line (gap 12 cm, lines 10 cm)
LAYERS = {"STREETS", "PRIVATE", "PARKS", "UPROW", "STREETS_PEDESTRI"}


def solids(P, th, y):
    """Markers at plan points P (n, 2), way th (n,) (radians in the plan's x, z), base height y (n,): (V, N, F) with flat faces."""
    n = len(P)
    if not n:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    a, b, t = SIZE / 2, TOP / 2, HIGH
    # in the marker's frame: x along the way, z across, y up; the faces: top, front and back (sloped), the two sides
    base = np.array([[-a, 0, -a], [a, 0, -a], [a, 0, a], [-a, 0, a]])
    top = np.array([[-b, t, -a], [b, t, -a], [b, t, a], [-b, t, a]])
    quads = [top[[0, 3, 2, 1]], np.r_[base[[1, 2]], top[[2, 1]]], np.r_[base[[3, 0]], top[[0, 3]]],
             np.r_[base[[0, 1]], top[[1, 0]]], np.r_[base[[2, 3]], top[[3, 2]]]]
    Q = np.stack(quads)                                                             # (5, 4, 3)
    nq = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    nq /= np.linalg.norm(nq, axis=1, keepdims=True)
    nq *= np.sign(np.einsum("ij,ij->i", nq, Q.mean(1) - np.array([0, t / 3, 0])))[:, None]   # outward
    c, s = np.cos(th), np.sin(th)
    # plan: x along (c, s), z across (-s, c)
    L = Q.reshape(-1, 3)
    V = np.empty((n, len(L), 3))
    V[:, :, 0] = P[:, None, 0] + L[None, :, 0] * c[:, None] - L[None, :, 2] * s[:, None]
    V[:, :, 2] = P[:, None, 1] + L[None, :, 0] * s[:, None] + L[None, :, 2] * c[:, None]
    V[:, :, 1] = y[:, None] - SINK + L[None, :, 1]
    NL = np.repeat(nq, 4, axis=0)
    N = np.empty((n, len(L), 3))
    N[:, :, 0] = NL[None, :, 0] * c[:, None] - NL[None, :, 2] * s[:, None]
    N[:, :, 2] = NL[None, :, 0] * s[:, None] + NL[None, :, 2] * c[:, None]
    N[:, :, 1] = NL[None, :, 1]
    f = np.concatenate([[[4 * q, 4 * q + 1, 4 * q + 2], [4 * q, 4 * q + 2, 4 * q + 3]] for q in range(5)])
    # wound as the ground is (clockwise from above, decks.py): flip the ones that face the other way
    e = np.cross(L[f[:, 1]] - L[f[:, 0]], L[f[:, 2]] - L[f[:, 0]])
    flip = np.einsum("ij,ij->i", e, NL[f[:, 0]]) > 0
    f[flip] = f[flip][:, ::-1]
    F = (f[None] + (np.arange(n) * len(L))[:, None, None]).reshape(-1, 3)
    return V.reshape(-1, 3), N.reshape(-1, 3), F


def _up(m, origin):
    P = np.asarray(m["position"], float) + origin
    F = np.asarray(m["index"], np.int64).reshape(-1, 3)
    T = P[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    k = np.abs(n[:, 1]) > 0.7 * np.linalg.norm(n, axis=1) + 1e-12
    return T[k]


def yellow(T):
    """(points (n, 2), ways (n,)) between the two lines of double yellow centre lines, from the yellow paint's upward triangles T (m, 3, 3)."""
    T2 = T[:, :, [0, 2]]
    d1, d2 = T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]
    T2 = T2[np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) > 1e-8]
    if not len(T2):
        return np.zeros((0, 2)), np.zeros(0)
    G = shapely.union_all(shapely.polygons(T2), grid_size=1e-4)
    gap = shapely.difference(G.buffer(GAP[1] / 2, join_style="mitre").buffer(-GAP[1] / 2, join_style="mitre"), G)
    pts, ths = [], []
    for p in shapely.get_parts(gap):
        if p.geom_type != "Polygon" or p.area < 1e-3:
            continue
        half = p.exterior.length / 2
        w = p.area / max(half, 1e-9)
        if half < SHORTEST or not (GAP[0] <= w <= GAP[1]):
            continue
        # its two ends: the farthest corner from any, and the farthest from that; one side runs between them
        r = np.asarray(p.exterior.coords)[:-1]
        i1 = int(np.argmax(np.hypot(*(r - r[0]).T)))
        i2 = int(np.argmax(np.hypot(*(r - r[i1]).T)))
        a, b = sorted((i1, i2))
        side, other = r[a:b + 1], np.r_[r[b:], r[:a + 1]]
        if len(side) < 2 or len(other) < 2:
            continue
        A, B = shapely.LineString(side), shapely.LineString(other)
        n = int(A.length // STEP)
        if n < 1 and A.length < SHORTEST:
            continue
        s = (A.length - (max(n, 1) - 1) * STEP) / 2 + np.arange(max(n, 1)) * STEP
        pa = shapely.get_coordinates(shapely.line_interpolate_point(A, s))
        pb = shapely.get_coordinates(shapely.line_interpolate_point(B, shapely.line_locate_point(B, shapely.points(pa))))
        q0 = shapely.get_coordinates(shapely.line_interpolate_point(A, np.maximum(s - 0.5, 0)))
        q1 = shapely.get_coordinates(shapely.line_interpolate_point(A, np.minimum(s + 0.5, A.length)))
        pts.append((pa + pb) / 2)
        ths.append(np.arctan2(q1[:, 1] - q0[:, 1], q1[:, 0] - q0[:, 0]))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(pts), np.concatenate(ths)


_hyd = _mid = None


def hydrants():
    """(n, 2) world plan points of every hydrant STREETS placed."""
    global _hyd
    if _hyd is None:
        out = []
        for f in sorted((R7 / "data/props").glob("*_*.json")):
            i, j = map(int, f.stem.split("_"))
            d = json.loads(f.read_text())
            for n in d.get("hydrant", []) + d.get("hydrant_awss", []):
                out.append((n[0] + 256.0 * i, n[2] + 256.0 * j))
        _hyd = np.array(out).reshape(-1, 2)
    return _hyd


def middles():
    """The streets' middle lines (world): (STRtree, [LineString])."""
    global _mid
    if _mid is None:
        rows = pickle.load(open(R7 / "work/streets/layer_centerlines.pkl", "rb"))
        L = [r["g"] for r in rows if r.get("layer") in LAYERS and r.get("g") is not None and r["g"].geom_type == "LineString" and r["g"].length > 1]
        _mid = (shapely.STRtree(L), L)
    return _mid


def blue(box, road, yp=None):
    """(points, ways) of the blue markers for the hydrants in box (x0, z0, x1, z1 world), on the road (paint.Road). yp: the yellow markers'
    points: where the street has a double yellow line near its middle, the blue one goes just beside that line instead."""
    H = hydrants()
    H = H[(H[:, 0] >= box[0]) & (H[:, 0] < box[2]) & (H[:, 1] >= box[1]) & (H[:, 1] < box[3])]
    if not len(H):
        return np.zeros((0, 2)), np.zeros(0)
    tree, L = middles()
    (ih, il), d = tree.query_nearest(shapely.points(H), max_distance=REACH, return_distance=True, all_matches=False)
    pts, ths = [], []
    for h, l in zip(ih, il):
        g = L[l]
        s = g.project(shapely.Point(H[h]))
        m = np.asarray(g.interpolate(s).coords[0])
        q0, q1 = np.asarray(g.interpolate(max(s - 0.5, 0)).coords[0]), np.asarray(g.interpolate(min(s + 0.5, g.length)).coords[0])
        t = q1 - q0
        t /= max(np.hypot(*t), 1e-9)
        nrm = np.array([-t[1], t[0]])
        side = np.sign(np.dot(H[h] - m, nrm) or 1.0)
        p = m + nrm * OFF * side
        if yp is not None and len(yp):
            dq = np.hypot(*(yp - m).T)
            q = int(np.argmin(dq))
            if dq[q] < YELLOW_NEAR:
                # the double yellow's middle here, through the nearest yellow marker along the street; beside its line on the hydrant's side
                mm = yp[q] + t * np.dot(m - yp[q], t)
                p = mm + nrm * BESIDE * np.sign(np.dot(H[h] - mm, nrm) or side)
        if len(road.tree.query(shapely.Point(p), predicate="intersects")):
            pts.append(p); ths.append(np.arctan2(t[1], t[0]))
    return np.array(pts).reshape(-1, 2), np.array(ths)


def heights(road, P):
    """The road's height under plan points P (n, 2), nan off it."""
    y = np.full(len(P), np.nan)
    if not len(P):
        return y
    pi, ti = road.tree.query(shapely.points(P), predicate="intersects")
    for i, t in zip(pi, ti):
        v = road.y(t, P[i:i + 1])[0]
        y[i] = v if np.isnan(y[i]) else max(y[i], v)
    return y


def street(ms, origin=(0.0, 0.0, 0.0), box=None):
    """The markers on a tile's streets: [mesh dict] in the meshes' frame (positions + origin = world). box: where hydrants count (world;
    default: the road's extent)."""
    from types import SimpleNamespace
    import paint
    origin = np.asarray(origin, float)
    roads = [m for m in ms if m["material"] == "asphalt" and m["name"] in ("road", "patch", "patch new", "tar", "seam")]
    if not roads:
        return []
    road = paint.Road([SimpleNamespace(V=np.asarray(m["position"], float) + origin, F=np.asarray(m["index"], np.int64).reshape(-1, 3)) for m in roads])
    if box is None:
        lo, hi = road.T[:, :, [0, 2]].reshape(-1, 2).min(0), road.T[:, :, [0, 2]].reshape(-1, 2).max(0)
        box = (lo[0], lo[1], hi[0], hi[1])
    out = []
    Ty = [_up(m, origin) for m in ms if m["material"] == "paint_yellow" and m["name"] != "deck lines"]
    Y = yellow(np.concatenate(Ty)) if Ty else (np.zeros((0, 2)), np.zeros(0))
    for mat, (P, th) in (("marker_yellow", Y), ("marker_blue", blue(box, road, Y[0]))):
        y = heights(road, P)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        V, N, F = solids(P[ok], th[ok], y[ok])
        out.append(dict(name="markers", material=mat, position=V - origin, normal=N, index=F))
    return out
