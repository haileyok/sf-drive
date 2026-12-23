"""Plan geometry for the fine ground: footprints of meshes, triangulation of polygons, straight runs of a kerb."""
from __future__ import annotations

import numpy as np
import shapely


def footprint(meshes, up=0.2):
    """The plan of the upward-facing triangles of some meshes, as one (Multi)Polygon."""
    P = []
    for m in meshes:
        A, B, C = m.V[m.F[:, 0]], m.V[m.F[:, 1]], m.V[m.F[:, 2]]
        n = np.cross(B - A, C - A)
        k = np.abs(n[:, 1]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12) > up
        P.append(shapely.polygons(m.V[m.F[k]][:, :, [0, 2]]))
    if not P:
        return shapely.Polygon()
    # closed by 0.2 mm: the union leaves now and then a crack between two triangles that touch, and not the same crack whatever else it
    # holds; a kerb line breaks at one, so every build would draw that kerb differently
    g = shapely.union_all(np.concatenate(P), grid_size=1e-6)
    for q in (g, shapely.make_valid(shapely.set_precision(g, 1e-6))):
        try:
            c = q.buffer(2e-4, join_style="mitre").buffer(-2e-4, join_style="mitre")
            return c if c.is_valid else shapely.make_valid(c)
        except shapely.errors.GEOSException:                # (a sliver GEOS can't offset: try it snapped, else as it is)
            continue
    return g


def polys(g, least=1e-5):
    """The polygons of any geometry, without slivers."""
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > least]


def triangulate(p):
    """A polygon with holes -> (V (n, 2), F (m, 3)); every vertex of its rings is kept and none added (GEOS' constrained Delaunay)."""
    p = shapely.remove_repeated_points(p, 1e-7)
    ext = np.asarray(p.exterior.coords)[:-1]
    if not len(p.interiors) and len(ext) == 4 and p.convex_hull.area - p.area < 1e-9 and shapely.is_valid(p):
        return ext, np.array([[0, 1, 2], [0, 2, 3]])
    if not len(p.interiors) and len(ext) == 3:
        return ext, np.array([[0, 1, 2]])
    try:
        T = [t for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)) if t.area > 1e-12]
    except shapely.errors.GEOSException:                   # slivers GEOS can't walk round: ear cutting copes
        import mapbox_earcut as earcut
        rings = [np.asarray(r.coords)[:-1] for r in (p.exterior, *p.interiors)]
        V = np.concatenate(rings)
        F = earcut.triangulate_float64(V, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3)
        return V, F.astype(np.int64)
    if not T:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    C = np.array([np.asarray(t.exterior.coords)[:3] for t in T])
    V, inv = np.unique(C.reshape(-1, 2), axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3)


def rng_at(seed, *p):
    """A generator of a thing's own, from where it lies (world x, z in cm) and what it is for (seed): the same numbers for it in every build
    that holds it, whatever else the build holds or in which order it comes (engine/CONTRACT.md: looks by a hash of world coordinates)."""
    q = np.floor(np.asarray(p, float).ravel() * 100 + 0.5).astype(np.int64)
    return np.random.default_rng([int(seed)] + [int(v) % (1 << 32) for v in q])


def corners(c, closed, turn=np.radians(20), win=2.0):
    """Indices of a line's corners (c (n, 2)): where it turns by more than `turn` between win m before and win m after a vertex, the vertex
    that turns most of each such stretch. Only the line within win m decides, so a corner is the same whatever else the line holds."""
    c = np.asarray(c, float)
    if closed:
        c = c[:-1]
    n = len(c)
    if n < 3:
        return np.zeros(0, int)
    if closed:
        q = np.concatenate([c, c, c])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        mid = s[n:2 * n]
    else:
        q, s = c, np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        mid = s
    at = lambda v: np.column_stack([np.interp(v, s, q[:, 0]), np.interp(v, s, q[:, 1])])      # noqa: E731
    p = q[n:2 * n] if closed else q
    a, b = p - at(mid - win), at(mid + win) - p
    la, lb = np.hypot(*a.T), np.hypot(*b.T)
    ang = np.arccos(np.clip((a * b).sum(1) / np.maximum(la * lb, 1e-12), -1, 1))
    ang[(la < 0.5 * win) | (lb < 0.5 * win)] = 0                      # an open line's ends
    hot = ang > turn
    out = []
    lab = np.cumsum(np.r_[hot[0], np.diff(hot.astype(int)) == 1]) * hot
    if closed and hot[0] and hot[-1] and lab.max() > 1:
        lab[lab == lab.max()] = 1                                     # a stretch across the ring's start
    for k in range(1, lab.max() + 1):
        i = np.flatnonzero(lab == k)
        out.append(i[np.argmax(ang[i])])
    return np.array(sorted(out), int)


def runs(ring, tol=0.12, least=0.8):
    """Straight runs of a closed or open line: [(a, b)] after simplifying by tol, short ones dropped. The line is cut at its corners first
    and each piece simplified by itself, and a closed ring starts at its corner furthest south-west (least x, then z): the runs of a stretch
    are the same in every build that holds the stretch, whatever else the build holds."""
    ring = np.asarray(ring, float)
    closed = len(ring) > 3 and np.array_equal(ring[0], ring[-1])
    if closed:
        c = ring[:-1]
        k = np.lexsort((c[:, 1], c[:, 0]))[0]
        ring = np.concatenate([c[k:], c[:k], c[k:k + 1]])
    cut = sorted(set(corners(ring, closed).tolist()) | {0, len(ring) - 1})
    c = np.concatenate([np.asarray(shapely.simplify(shapely.LineString(ring[i:j + 1]), tol).coords)[:-1] for i, j in zip(cut[:-1], cut[1:]) if j > i]
                       + [ring[-1:]])
    out = []
    for a, b in zip(c[:-1], c[1:]):
        if np.hypot(*(b - a)) >= least:
            out.append((a, b))
    return out
