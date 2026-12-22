"""The ground over the east end of the Broadway tunnel, for the engine: round7's far tile 1_8 closes the tunnel (far tiles close what nobody sees
from afar), but from the block one looks up Broadway into the portal. The lidar's bare earth over the bores is what lies between the houses,
46.3 m on Mason Street, while LANDMARKS' vaults reach 49.7 to 51 m: the ground ran through both bores, a ramp from the portal up to Mason.
Here the bores are cut out of the tile wherever the ground stays below their crown, from the portal (x 407.5) west, each bore 0.3 m wider
than its walls, with a skirt 3 m down along the long edges so that no slot opens between the cut and the vault. The walls come from
LANDMARKS' tile lining (four straight lines), the crown from their vault. Between x 302 and 382 the bores run under a flat cut-and-cover
roof that lies only 0.2 to 0.5 m under the ground west of x 366, so the cut stops at x 367 at the latest (WEST), and where it stops below
the ground a short wall closes its end, from the ground down into the roof's 0.3 m (not into the bore).

  python tunnel.py <pipeline dir> <round7 dir> <landmarks part dir> <out dir>      writes <out>/1_8_far.sfm; ground.mjs takes it instead
  python tunnel.py <pipeline dir> <.sfm> <landmarks part dir> <out .sfm> <frame x,z>
the same for another file with the tunnel's east end in it, its positions less (x, 0, z): the city's cell -2, 0 of a region that reaches
the portal (fine/split.py's <region dir>/rest/-2_0.sfm, frame 830,2135, the scene's). That one is cut from round7's near tile, which has
no ground over most of the bores (houses stand there) but runs road, yards and a median on into them, and fine/build.py lays walks and
kerbs up to x 399 in them; all of that goes from the portal (EAST) on. The near tile also closes the mouth with a wall 8 m high at x 406
to 410, east of LANDMARKS' portal face: walls (retaining) go from EAST_NEAR, across both bores and the pier between them. Corners of the file that the cut leaves are kept bit for bit, so its
borders still meet the neighbours'.
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely

TILE = (1, 8)
OFF = np.array([256.0, 0.0, 2048.0])
ORIGIN = np.array([830.0, 0.0, 2135.0])
AXIS = (np.array([406.0, 2109.0]), np.array([280.0, 2087.0]))     # the tunnel's way in OSM (8921175), east portal to west
EAST = 407.5                                                       # the portal's face is at 403..407, the tunnel road ends at 407.5
EAST_NEAR = 410.5                                                  # the near tile's wall across the mouth reaches x 409.9
WALLS = ("retaining",)
WEST = 367.0                                                       # the cut-and-cover roof is under the ground west of this (LANDMARKS)
WIDER, SKIRT, ABOVE = 0.3, 3.0, 0.2
INTO = 0.1                                                         # how far the wall across the cut's west end reaches into the roof


def landmarks(part):
    j = json.loads((Path(part) / "part.json").read_text())
    m = next(m for m in j["meshes"] if m["name"] == "broadway_tunnel")
    raw = (Path(part) / "part.bin").read_bytes()
    P = np.frombuffer(raw, np.float32, m["verts"] * 3, m["pos"]).reshape(-1, 3) + ORIGIN
    I = np.frombuffer(raw, np.uint32, m["tris"] * 3, m["idx"]).reshape(-1, 3)
    mats = np.frombuffer(raw, np.uint16, m["tris"], m["mats"])
    names = np.array([j["materials"][k]["name"] for k in mats])
    return P, I, names


def frame():
    p0, p1 = AXIS
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    return p0, d, np.array([-d[1], d[0]])


def bores(P, I, names):
    """[(a, b, c, d)] per bore: its two walls as offsets o = a + b s and c + d s from the axis, s along it (m west of the portal)."""
    p0, d, n = frame()
    V = P[np.unique(I[names == "lme_tunnel_tiles"])]
    V = V[(V[:, 0] > 280) & (V[:, 0] < EAST + 1)]         # the east end, where the walls run straight
    q = V[:, [0, 2]] - p0
    s, o = q @ d, q @ n
    k = np.sort(o)
    cuts = np.flatnonzero(np.diff(k) > 1.0)
    edges = np.concatenate([[k[0] - 1], (k[cuts] + k[cuts + 1]) / 2, [k[-1] + 1]])
    assert len(edges) == 5, f"expected four walls in the tile lining, found {len(edges) - 1}"
    walls = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (o > a) & (o < b)
        slope, at = np.polyfit(s[m], o[m], 1)
        walls.append((at, slope))
    return [(walls[0], walls[1]), (walls[2], walls[3])]


def crown(P, I, names, s, walls):
    """Height of the vaults' top at s: the highest point of the lining between the outer walls, from the vault's rings and the lamps under it,
    in between the rings straight from one to the next (the tunnel climbs evenly)."""
    p0, d, n = frame()
    V = P[np.unique(I[np.isin(names, ("lm_smooth", "lme_tunnel_lamp"))])]
    q = V[:, [0, 2]] - p0
    sv, ov = q @ d, q @ n
    inner = np.zeros(len(V), bool)
    for (a1, b1), (a2, b2) in walls:
        o1, o2 = a1 + b1 * sv, a2 + b2 * sv
        inner |= (ov >= np.minimum(o1, o2) - 0.5) & (ov <= np.maximum(o1, o2) + 0.5)
    m = inner & (sv > -3) & (sv < 220)
    key = np.round(sv[m] * 2) / 2
    ks = np.unique(key)
    top = np.array([V[m][key == k, 1].max() for k in ks])
    return np.interp(s, ks, top)


def ground_at(M, x, z):
    """The tile's highest surface over (x, z) in world coordinates (vertical faces left out)."""
    out = np.full(len(x), -np.inf)
    pts = np.c_[x, z]
    for m in M:
        T = (m["position"] + OFF)[m["index"].reshape(-1, 3)]
        lo, hi = T.min(1), T.max(1)                          # only the triangles over the points' box (a near tile has many)
        T = T[(hi[:, 0] >= pts[:, 0].min()) & (lo[:, 0] <= pts[:, 0].max()) & (hi[:, 2] >= pts[:, 1].min()) & (lo[:, 2] <= pts[:, 1].max())]
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])
        ok = np.abs(det) > 1e-9
        a, b, c, det = a[ok], b[ok], c[ok], det[ok]
        for k, (px, pz) in enumerate(pts):
            u = ((b[:, 0] - px) * (c[:, 2] - pz) - (c[:, 0] - px) * (b[:, 2] - pz)) / det
            v = ((c[:, 0] - px) * (a[:, 2] - pz) - (a[:, 0] - px) * (c[:, 2] - pz)) / det
            w = 1 - u - v
            hit = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
            if hit.any():
                out[k] = max(out[k], (u * a[:, 1] + v * b[:, 1] + w * c[:, 1])[hit].max())
    return out


def hole(M, P, I, names, east=EAST):
    """The cut: per bore a band 0.3 m wider than its walls, from the portal west to where the ground stands ABOVE m over the crown."""
    p0, d, n = frame()
    s = np.arange((east - 406.0) / d[0], 200.0, 1.0)            # s of x = east (d points west, so d[0] < 0 and s is negative there)
    walls = bores(P, I, names)
    top = crown(P, I, names, s, walls)
    polys, ends = [], []
    for (a1, b1), (a2, b2) in walls:
        mid = (a1 + a2) / 2 + (b1 + b2) / 2 * s
        c = p0 + np.outer(s, d) + np.outer(mid, n)
        g = ground_at(M, c[:, 0], c[:, 1])
        over = np.flatnonzero((g >= top + ABOVE) | (c[:, 0] < WEST))
        s1 = s[over[0]] if len(over) else s[-1]
        print(f"bore at offset {a1:.1f}..{a2:.1f} m: ground below its crown from the portal to {s1:.0f} m west of it "
              f"(ground/crown there {g[over[0]] if len(over) else float('nan'):.1f}/{top[over[0]] if len(over) else float('nan'):.1f}; "
              f"at the portal {g[0]:.1f}/{top[0]:.1f})")
        s0 = s[0]
        lo = lambda t: min(a1 + b1 * t, a2 + b2 * t) - WIDER
        hi = lambda t: max(a1 + b1 * t, a2 + b2 * t) + WIDER
        ring = [p0 + t * d + o * n for t, o in ((s0, lo(s0)), (s1, lo(s1)), (s1, hi(s1)), (s0, hi(s0)))]
        polys.append(shapely.Polygon(ring))
        ends.append((s0, s1, float(top[over[0]]) if len(over) else np.nan))
    return shapely.unary_union(polys), ends


def cut(M, H):
    """The tile's meshes less H, the clipped triangles laid anew (heights, normals, uv from the plane of the triangle they come from)."""
    Hl = shapely.affinity.translate(H, -OFF[0], -OFF[2])
    shapely.prepare(Hl)
    out = []
    for m in M:
        P, T = m["position"], m["index"].reshape(-1, 3)
        tri = shapely.polygons(P[T][:, :, [0, 2]])
        hit = shapely.intersects(Hl, tri)
        keep = [T[~hit]]
        extra = {k: [] for k in m if k not in ("name", "material", "index")}
        nv = len(P)
        for t in np.flatnonzero(hit):
            rest = tri[t].difference(Hl)
            if rest.is_empty:
                continue
            a, b, c = P[T[t]][:, [0, 2]]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9:
                continue
            for g in getattr(rest, "geoms", [rest]):
                if g.geom_type != "Polygon" or g.area < 1e-6:
                    continue
                for piece in shapely.constrained_delaunay_triangles(g).geoms:
                    q = np.array(piece.exterior.coords)[:3]
                    if abs(shapely.area(piece)) < 1e-6:
                        continue
                    u = ((b[0] - q[:, 0]) * (c[1] - q[:, 1]) - (c[0] - q[:, 0]) * (b[1] - q[:, 1])) / det
                    v = ((c[0] - q[:, 0]) * (a[1] - q[:, 1]) - (a[0] - q[:, 0]) * (c[1] - q[:, 1])) / det
                    w = np.stack([u, v, 1 - u - v], 1)                 # weights of the triangle's corners a, b, c
                    for i in range(3):                                  # a corner of the triangle itself: exactly that corner
                        same = np.flatnonzero((np.array([a, b, c]) == q[i]).all(1))
                        if len(same):
                            w[i] = np.eye(3)[same[0]]
                    # keep the triangle's own winding
                    o0 = np.sign(det)
                    o1 = np.sign((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
                    order = [0, 1, 2] if o0 == o1 else [0, 2, 1]
                    for k in extra:
                        A = m[k][T[t]].astype(np.float64)
                        V = w[order] @ A
                        if k == "position":
                            V[:, 0], V[:, 2] = q[order, 0], q[order, 1]
                        extra[k].append(np.round(V).astype(m[k].dtype) if m[k].dtype.kind == "i" else V.astype(m[k].dtype))
                    keep.append(np.array([[nv, nv + 1, nv + 2]]))
                    nv += 3
        r = dict(m)
        for k in extra:
            if extra[k]:
                r[k] = np.concatenate([m[k], *extra[k]])
        r["index"] = np.concatenate(keep).astype(np.uint32)
        out.append(r)
    return out


def skirts(M, H, ends):
    """Walls SKIRT m down from the cut's long edges, and across a bore's west end where the ground still stands over the roof a wall
    down into the roof (INTO m), not across the portal; in the tile's frame."""
    p0, d, _ = frame()
    pos, idx = [], []
    for g in getattr(H, "geoms", [H]):
        ring = np.array(g.exterior.coords)
        for a, b in zip(ring[:-1], ring[1:]):
            sa, sb = (a - p0) @ d, (b - p0) @ d
            down = SKIRT
            if abs(sa - sb) < 0.5:                                  # across a bore: the portal or where the cut ends in the west
                end = [e for e in ends if abs(e[1] - (sa + sb) / 2) < 0.5 and np.isfinite(e[2])]
                if not end:                                         # the portal (or the ground rose over the crown: nothing to close)
                    continue
                down = None                                         # down to the roof's top less INTO, below
            k = max(2, int(np.ceil(np.linalg.norm(b - a) / 2.0)) + 1)
            pts = a + np.linspace(0, 1, k)[:, None] * (b - a)
            y = ground_at(M, pts[:, 0], pts[:, 1])
            ok = np.isfinite(y)                                     # no ground (a house's footprint in the near tile): no wall
            if not ok.any():
                continue
            y = np.interp(np.arange(k), np.flatnonzero(ok), y[ok])
            if down is None:
                roof = end[0][2]
                if np.all(y <= roof + 0.01):
                    continue
                down = np.maximum(y - roof + INTO, 0.05)[:, None] * [0, 1, 0]
            n0 = sum(len(p) for p in pos)
            top = np.c_[pts[:, 0], y, pts[:, 1]] - OFF
            bot = top - ([0, down, 0] if np.isscalar(down) else down)
            pos.append(np.concatenate([top, bot]))
            for i in range(k - 1):
                if ok[i] and ok[i + 1]:
                    idx += [[n0 + i, n0 + k + i, n0 + i + 1], [n0 + i + 1, n0 + k + i, n0 + k + i + 1]]
    if not idx:
        return None
    P = np.concatenate(pos).astype(np.float32)
    nrm = np.zeros((len(P), 4), np.int8)
    nrm[:, 1] = 127
    return dict(name="retaining", material="structure", position=P, normal=nrm, index=np.array(idx, np.uint32))


def main(pipeline, src, part, out, frame_xz=None):
    global OFF
    sys.path.insert(0, pipeline)
    import sfm
    one = Path(src).is_file()
    if frame_xz:
        x, z = map(float, frame_xz.split(","))
        OFF = np.array([x, 0.0, z])
    M = sfm.read(Path(src) if one else Path(src) / f"data/ground/{TILE[0]}_{TILE[1]}_far.sfm")
    P, I, names = landmarks(part)
    H, ends = hole(M, P, I, names, EAST)
    N = cut(M, H)
    if one:
        Hw = hole(M, P, I, names, EAST_NEAR)[0].convex_hull         # the wall goes across both bores and the pier between them
        N = [cut([m], Hw)[0] if m["name"] in WALLS else m for m in N]
    W = skirts(M, H, ends)
    if W is not None:
        N.append(W)
    f = Path(out) if one else Path(out) / f"{TILE[0]}_{TILE[1]}_far.sfm"
    # sfm.write takes normals as -1..1 and makes bytes of them: bytes read from a file go back as they were (k / 127 * 127 rounds to k)
    sfm.write(f, [m | {"normal": m["normal"][:, :3] / 127.0} if m["normal"].dtype.kind == "i" else m for m in N])
    t0 = sum(len(m["index"].reshape(-1)) for m in M) // 3
    t1 = sum(len(m["index"].reshape(-1)) for m in N) // 3
    print(f"{f}: {t0} -> {t1} triangles, cut {H.area:.0f} m2")


if __name__ == "__main__":
    import shapely.affinity  # noqa: F401
    main(*sys.argv[1:6])
