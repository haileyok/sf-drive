"""The ground that is neither street nor walk, by what it is made of: squares (granite slabs in panels, brick, setts, a reservoir's lid), the
paths of parks and courts (concrete in fields, exposed aggregate, asphalt, decomposed granite, earth, pavers, brick), what lies under play
equipment, the front yards' beds (bark mulch, ivy, gravel, soil with weeds), and the lots of concrete inside a park or square that belong to
its paving; and an edge where a lawn meets paving: a concrete mow strip, a granite kerb or a steel edge.

The round's meshes say what is what in their uv: a path's uv.x the kind (pipeline/ground_plazas.py: 6 slabs in panels, 7 brick, 8 setts,
9 a reservoir's lid, 10 rubber, 11 sand; ground_mesh.py's front yards 2 bark mulch, 3 ivy, 4 gravel, 5 soil with weeds; 0 and 1 plain
paths; 1 with uv.y of 4 and more a car park or a yard that is mostly one: `lot asphalt`), its uv.y a direction and variant. A plain
path takes what OpenStreetMap says of the way it lies on (surface=*), else what paths are made of where it lies: asphalt in the large
parks, concrete elsewhere, a third of that exposed aggregate (by the way's number).

Each kind becomes a mesh of its own name (`plaza granite`, `path dg`, `yard ivy`, `edge steel` ...; ground.mjs gives each its material),
uv: the kind's pattern for the ground program's units (ground.wgsl ground_units: x the pattern, y direction + 4 * variant) or its fields
(ground_fields: x 0, y direction + 4 * size).

  dress(meshes, origin) -> meshes      meshes: the round's (positions + origin = world); the same, the kinds apart, the edges added
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import pickle
import zlib
from types import SimpleNamespace

import numpy as np
import shapely

from tiles import R7

OSM = R7 / "work/ground_osm.pkl"
NEAR = 6.0              # m: how far a path's triangle looks for the way it belongs to
PARKS = {"park", "garden", "playground", "dog_park", "recreation_ground", "common", "nature_reserve"}
LARGE = 40000.0         # m2: a park this large has paths of asphalt where nobody says otherwise (Golden Gate Park, the Presidio, McLaren)
APRON = 6.0             # m: a lot that lies mostly within this of a park or square (inside it, or between it and the walk) is part of its paving

# OpenStreetMap's surface -> our kind of path
SURFACE = {"concrete": "concrete", "concrete:plates": "concrete", "concrete:lanes": "concrete", "cement": "concrete", "asphalt": "asphalt",
           "paving_stones": "pavers", "paving_stones:30": "pavers", "sett": "setts", "cobblestone": "setts", "unhewn_cobblestone": "setts",
           "brick": "brick", "bricks": "brick", "granite": "granite", "stone": "granite", "compacted": "dg", "fine_gravel": "dg", "gravel": "dg",
           "pebblestone": "dg", "unpaved": "dg", "dirt": "earth", "ground": "earth", "earth": "earth", "mud": "earth", "sand": "earth",
           "grass": "earth", "woodchips": "mulch", "wood": "concrete", "metal": "concrete", "rubber": "rubber", "tartan": "rubber"}
PLAZA = {6: "granite", 7: "brick", 8: "setts", 9: "lid"}
YARD = {2: "mulch", 3: "ivy", 4: "gravel", 5: "weeds"}
PLAY = {10: "rubber", 11: "sand"}
# patterns of the ground program's units (ground.wgsl ground_units), for paths that are laid in units
UNITS = {"granite": 13, "pavers": 12, "brick": 14, "setts": 8}
# the edge where a lawn meets this paving: (mesh, width m, how far it stands above the paving m); none for asphalt, play and the beds
EDGE = {"granite": ("edge stone", 0.15, 0.06), "brick": ("edge stone", 0.15, 0.06), "setts": ("edge stone", 0.15, 0.06),
        "pavers": ("edge concrete", 0.15, 0.03), "concrete": ("edge concrete", 0.15, 0.02), "aggregate": ("edge concrete", 0.15, 0.02),
        "lot": ("edge concrete", 0.15, 0.03), "dg": ("edge steel", 0.006, 0.015), "earth": ("edge steel", 0.006, 0.012)}
SKIRTED = {"lot asphalt", "forecourt"} | {f"plaza {k}" for k in PLAZA.values()} | {f"path {k}" for k in set(SURFACE.values()) | {"aggregate"}} | \
          {f"yard {k}" for k in YARD.values()} | {f"play {k}" for k in PLAY.values()}

_osm = None


def osm():
    """(paths' STRtree, their (surface, number, line)), (parks' and squares' STRtree, their (polygon, area, kind))"""
    global _osm
    if _osm is None:
        ways, areas = pickle.load(open(OSM, "rb"))
        P = [(g, t) for g, t in ways if t.get("highway") in ("footway", "path", "pedestrian", "cycleway", "steps", "track", "bridleway", "service")
             and t.get("footway") not in ("sidewalk", "crossing") and g.length > 0.5]
        A = [(g, t) for g, t in areas if t.get("leisure") in PARKS or t.get("place") == "square" or (t.get("highway") == "pedestrian")]
        A = [(shapely.make_valid(g), t) for g, t in A if g.area > 50]
        _osm = (shapely.STRtree([g for g, _ in P]), [(t.get("surface"), int(t.get("osm", 0)), g, t.get("highway")) for g, t in P],
                shapely.STRtree([g for g, _ in A]), [(g, g.area, "square" if t.get("place") == "square" or t.get("highway") == "pedestrian" else "park") for g, t in A])
    return _osm


def _angle(line, pts):
    """The way's direction (0 .. pi) at the points nearest to pts."""
    s = shapely.line_locate_point(line, shapely.points(pts))
    a = np.asarray(shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - 0.5, 0))))
    b = np.asarray(shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + 0.5, line.length))))
    return np.mod(np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]), np.pi)


def path_kinds(c):
    """Kind and direction of plain paths' triangles by their middles c (n, 2) world."""
    tree, info, ptree, parks = osm()
    kind = np.full(len(c), "", object)
    ang = np.zeros(len(c))
    if len(info):
        (ip, iw), dist = tree.query_nearest(shapely.points(c), max_distance=NEAR, return_distance=True, all_matches=False)
        for w in np.unique(iw):
            k = ip[iw == w]
            surf, num, line, hw = info[w]
            kd = SURFACE.get(surf or "", "")
            if kd == "concrete" and zlib.crc32(str(num).encode()) % 3 == 0:
                kd = "aggregate"
            kind[k] = kd
            ang[k] = _angle(line, c[k])
    # no word of OSM's: by where it lies
    left = np.flatnonzero(kind == "")
    if len(left):
        big = np.zeros(len(left), bool)
        pi, ai = ptree.query(shapely.points(c[left]), predicate="within")
        for q, a in zip(pi, ai):
            big[q] |= parks[a][1] > LARGE and parks[a][2] == "park"
        kind[left] = np.where(big, "asphalt", "concrete")
        h = (np.floor(c[left, 0] / 40) * 7919 + np.floor(c[left, 1] / 40) * 104729).astype(np.int64) % 3
        kind[left[(kind[left] == "concrete") & (h == 0)]] = "aggregate"
    return kind, ang


def _tris(m, origin):
    P = np.asarray(m["position"], float) + origin
    F = np.asarray(m["index"], np.int64).reshape(-1, 3)
    return P, F


def _pieces(P, F):
    """Which piece each triangle belongs to: triangles that share a corner (welded at 1 cm in plan) hang together."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, v = np.unique(np.round(P[:, [0, 2]] * 100).astype(np.int64), axis=0, return_inverse=True)
    v = v.reshape(-1)[F]
    n = len(F) + v.max() + 1
    t = np.repeat(np.arange(len(F)), 3)
    _, lab = connected_components(coo_matrix((np.ones(len(t)), (t, len(F) + v.reshape(-1))), shape=(n, n)), directed=False)
    return lab[:len(F)]


def _material(name, old):
    if name == "lot asphalt":
        return "asphalt"
    return name.split(" ")[0] if name.startswith(("path ", "plaza ", "yard ", "play ")) else old


def _sub(m, k, uv=None, name=None):
    """The triangles k of mesh m as a mesh of their own (corners copied), uv replaced where given (per triangle (len(k), 2))."""
    F = np.asarray(m["index"], np.int64).reshape(-1, 3)[k]
    used, inv = np.unique(F, return_inverse=True)
    d = dict(name=name or m["name"], material=_material(name or m["name"], m["material"]), position=np.asarray(m["position"])[used], index=inv.reshape(-1, 3))
    for key in ("normal", "uv", "color"):
        if key in m:
            d[key] = np.asarray(m[key])[used]
    if uv is not None:
        # per-triangle uv: every corner its triangle's own (corners shared by two kinds' triangles are copied above, so split them)
        Fk = np.arange(len(k) * 3).reshape(-1, 3)
        d["position"] = np.asarray(m["position"])[F.reshape(-1)]
        for key in ("normal", "color"):
            if key in m:
                d[key] = np.asarray(m[key])[F.reshape(-1)]
        d["uv"] = np.repeat(np.asarray(uv, np.float32), 3, axis=0)
        d["index"] = Fk
    return d


def dress(ms, origin=(0.0, 0.0, 0.0)):
    origin = np.asarray(origin, float)
    # the squares' paving first: a lot inside a square takes the paving of the square beside it
    sq_c, sq_uv, sq_kd = [], [], []
    for m in ms:
        if m["name"] == "path" and "uv" in m:
            P, F = _tris(m, origin)
            uv = np.asarray(m["uv"], float)[F[:, 0]]
            code = np.round(uv[:, 0]).astype(np.int64)
            k = np.isin(code, list(PLAZA))
            sq_c.append(P[F[k]].mean(1)[:, [0, 2]]); sq_uv.append(uv[k]); sq_kd += [PLAZA[c] for c in code[k]]
    sq_c = np.concatenate(sq_c) if sq_c else np.zeros((0, 2))
    sq_uv = np.concatenate(sq_uv) if sq_uv else np.zeros((0, 2))
    sq_tree = shapely.STRtree(shapely.points(sq_c)) if len(sq_c) else None

    out, paved, grass = [], {}, []
    for m in ms:
        nm, mat = m["name"], m["material"]
        if nm not in ("path", "yard", "lot") or "uv" not in m:
            out.append(m)
            if nm == "grass" and mat == "grass":
                grass.append(m)
            continue
        P, F = _tris(m, origin)
        uv = np.asarray(m["uv"], float)[F[:, 0]]
        code = np.round(uv[:, 0]).astype(np.int64)
        c = P[F].mean(1)[:, [0, 2]]
        name = np.full(len(F), nm, object)            # each triangle's mesh
        tuv = uv.copy()                               # and its uv
        new = np.zeros(len(F), bool)                  # whose uv is new
        if mat == "lot":
            _, _, ptree, parks = osm()
            near = np.zeros(len(F), bool)
            if len(parks):
                pi, _ = ptree.query(shapely.points(c), predicate="dwithin", distance=APRON)
                near[pi] = True
            # by pieces of lot that hang together: all of a piece or none, so that no seam runs through a lot
            lab = _pieces(P, F)
            e1 = P[F[:, 1]] - P[F[:, 0]]; e2 = P[F[:, 2]] - P[F[:, 0]]
            area = 0.5 * np.abs(e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0])
            share = np.bincount(lab, area * near) / np.maximum(np.bincount(lab, area), 1e-9)
            k = np.flatnonzero(share[lab] >= 0.5)
            if len(k) and sq_tree is not None:
                (iq, js), _ = sq_tree.query_nearest(shapely.points(c[k]), max_distance=12.0, return_distance=True, all_matches=False)
                q = k[iq]
                name[q] = [f"plaza {sq_kd[j]}" for j in js]; tuv[q] = sq_uv[js]; new[q] = True
                k = np.setdiff1d(k, q)
            if len(k):
                kind, ang = path_kinds(c[k])
                name[k] = [f"path {x}" for x in kind]
                size = np.floor(uv[k, 1] / 4.0 + 0.01)
                tuv[k] = np.column_stack([np.where(np.isin(kind, list(UNITS)), [UNITS.get(x, 0) for x in kind], 0),
                                          np.where(np.isin(kind, ["concrete", "aggregate"]) & (size >= 1), uv[k, 1],
                                                   np.where(np.isin(kind, ["concrete", "aggregate"]), np.mod(ang, np.pi / 2) + 4.0, ang))])
                new[k] = True
        else:
            for cd, kd in PLAZA.items():
                name[code == cd] = f"plaza {kd}" if nm == "path" else nm
            for cd, kd in YARD.items():
                name[code == cd] = f"yard {kd}"
            for cd, kd in PLAY.items():
                name[code == cd] = f"play {kd}"
            # the car parks and the yards that are mostly car park (ground_mesh.py: uv (1, direction + 4)): asphalt, whatever lies near
            lot = (code == 1) & (uv[:, 1] >= 3.9) if nm == "path" else np.zeros(len(F), bool)
            name[lot] = "lot asphalt"
            k = np.flatnonzero((code <= 1) & ~lot) if nm == "path" else np.array([], np.int64)
            if len(k) and sq_tree is not None:
                # a plain path in a square is laid as the square is: within 3 m of its paving, or 12 m inside the square or park
                (iq, js), dist = sq_tree.query_nearest(shapely.points(c[k]), max_distance=12.0, return_distance=True, all_matches=False)
                _, _, ptree, parks = osm()
                inpark = np.zeros(len(iq), bool)
                if len(iq) and len(parks):
                    pi, _ = ptree.query(shapely.points(c[k[iq]]), predicate="dwithin", distance=APRON)
                    inpark[pi] = True
                ok = (dist <= 3.0) | inpark
                iq, js = iq[ok], js[ok]
                q = k[iq]
                name[q] = [f"plaza {sq_kd[j]}" for j in js]; tuv[q] = sq_uv[js]; new[q] = True
                k = np.setdiff1d(k, q)
            if len(k):
                kind, ang = path_kinds(c[k])
                name[k] = [f"path {x}" for x in kind]
                size = np.floor(uv[k, 1] / 4.0 + 0.01)
                fields = np.isin(kind, ["concrete", "aggregate"])
                tuv[k] = np.column_stack([[UNITS.get(x, 0) for x in kind],
                                          np.where(fields & (size >= 1), uv[k, 1], np.where(fields, np.mod(ang, np.pi / 2) + 4.0, ang))])
                new[k] = True
        for n in sorted(set(name)):
            k = np.flatnonzero(name == n)
            d = _sub(m, k, uv=tuv[k] if new[k].any() else None, name=n)
            out.append(d)
            kd = n.split(" ", 1)[1] if n.startswith(("path ", "plaza ")) else ("lot" if mat == "lot" and n in ("lot", "yard") else "")
            if kd in EDGE:
                paved.setdefault(kd, []).append(d)
    out += edges(grass, paved, origin)
    return out


def _strip(line, side, width, thick, road, step=0.8):
    """A kerb of `width` laid along `line` on its `side` (+1 left, -1 right), `thick` above the paving under it: (V, N, F) world."""
    c = np.asarray(shapely.segmentize(line, step).coords)
    if len(c) < 2:
        return None
    d = np.gradient(c, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]]) * side
    a, b = c, c + n * width
    def h(p):
        k = road.tree.query(shapely.points(p), predicate="intersects")
        y = np.full(len(p), np.nan)
        for i, t in zip(*k):
            y[i] = road.y(t, p[i:i + 1])[0] if np.isnan(y[i]) else max(y[i], road.y(t, p[i:i + 1])[0])
        return y
    ya, yb = h(a), h(b)
    ok = ~np.isnan(ya) | ~np.isnan(yb)
    if ok.sum() < 2:
        return None
    ya = np.where(np.isnan(ya), yb, ya); yb = np.where(np.isnan(yb), ya, yb)
    # fill what lies off the paving from the neighbours along the line
    idx = np.arange(len(c))
    for y in (ya, yb):
        bad = np.isnan(y)
        if bad.any():
            y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
    top = np.maximum(ya, yb) + thick
    m = len(c)
    V = np.concatenate([np.column_stack([a[:, 0], top, a[:, 1]]), np.column_stack([b[:, 0], top, b[:, 1]]),          # top: inner, outer
                        np.column_stack([b[:, 0], top, b[:, 1]]), np.column_stack([b[:, 0], yb - 0.01, b[:, 1]]),       # outer face
                        np.column_stack([a[:, 0], top, a[:, 1]]), np.column_stack([a[:, 0], ya - 0.08, a[:, 1]])])      # face to the lawn
    up = np.tile([0.0, 1.0, 0.0], (m, 1))
    out = np.column_stack([n[:, 0], np.zeros(m), n[:, 1]])
    N = np.concatenate([up, up, out, out, -out, -out])
    i = np.arange(m - 1)
    def quad(p, q, flip):
        f = np.concatenate([np.column_stack([p + i, q + i, q + i + 1]), np.column_stack([p + i, q + i + 1, p + i + 1])])
        return f[:, ::-1] if flip else f
    # wound so that each face is seen from its own side (the ground's triangles are wound clockwise from above: decks.py)
    F = np.concatenate([quad(0, m, side > 0), quad(2 * m, 3 * m, side > 0), quad(4 * m, 5 * m, side < 0)])
    # where the line turns back on itself within a step (np.gradient at a sharp corner) or the outer edge folds over at an inner corner, a
    # triangle comes out the other way round: each is turned by what it faces (its cross product points away from its normal)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    F = np.where(((cr * N[F[:, 0]]).sum(1) > 0)[:, None], F[:, ::-1], F)
    return V, N, F


def edges(grass, paved, origin):
    """Edges where lawns meet paving: a kerb along the lawn's outline on the paving's side, standing a little above it (EDGE)."""
    import paint
    from geo import footprint
    if not grass or not paved:
        return []
    G = footprint([SimpleNamespace(V=_tris(m, origin)[0], F=_tris(m, origin)[1]) for m in grass])
    if G.is_empty:
        return []
    outline = shapely.simplify(G.boundary, 0.02)
    acc = {}
    for kd, ms in paved.items():
        name, width, thick = EDGE[kd]
        meshes = [SimpleNamespace(V=_tris(m, origin)[0], F=_tris(m, origin)[1]) for m in ms]
        Pv = footprint(meshes)
        shared = shapely.line_merge(shapely.intersection(outline, Pv.buffer(0.05)))
        if shared.is_empty:
            continue
        road = paint.Road(meshes)
        for ln in shapely.get_parts(shared):
            if ln.geom_type != "LineString" or ln.length < 0.3:
                continue
            # which side the paving is on: a little to the left of the line's middle
            mid = ln.interpolate(0.5, normalized=True); q = ln.interpolate(min(ln.length, ln.project(mid) + 0.05))
            dx, dz = q.x - mid.x, q.y - mid.y; l = max(np.hypot(dx, dz), 1e-9)
            left = shapely.Point(mid.x - dz / l * width * 0.5, mid.y + dx / l * width * 0.5)
            side = 1 if (Pv.contains(left) and not G.contains(left)) else -1
            r = _strip(ln, side, width, thick, road)
            if r is None:
                continue
            V, N, F = r
            L = acc.setdefault(name, [[], [], [], 0])
            L[0].append(V); L[1].append(N); L[2].append(F + L[3]); L[3] += len(V)
    return [dict(name=n, material="edge", position=np.concatenate(L[0]) - origin, normal=np.concatenate(L[1]), index=np.concatenate(L[2]))
            for n, L in sorted(acc.items())]
