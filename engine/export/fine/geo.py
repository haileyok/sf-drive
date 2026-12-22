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
    return shapely.union_all(np.concatenate(P), grid_size=1e-6)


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


def runs(ring, tol=0.12, least=0.8):
    """Straight runs of a closed or open line: [(a, b)] after simplifying by tol, short ones dropped."""
    c = np.asarray(shapely.simplify(shapely.LineString(ring), tol).coords)
    out = []
    for a, b in zip(c[:-1], c[1:]):
        if np.hypot(*(b - a)) >= least:
            out.append((a, b))
    return out
