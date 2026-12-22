"""The yellow warning plates at the foot of every kerb ramp, rebuilt: each plate (2 by 4 ft) its own mesh with uv in metres from its middle
(x along its long side) and its number in col.r, so that the program can fade it, dirty its edges and corners and now and then crack it; and
its truncated domes as geometry: 36 mm across at the foot, 23 mm across the flat top, 5 mm high, on a square grid of 60 mm laid along the
plate's own edges (10 by 20 of them). Each dome stands on the plate's own triangle, upright to it, its foot half a millimetre into the plate so
that no crack shows. One plate in some sixteen has gone: its bed lies 6 mm down, with its walls, and has no domes.

  domes(meshes, box) -> ({name: dict(material, position, normal, index, uv, color)}, plan of the plates rebuilt) or None
  colours: r the plate's number, a 255 on the plate and at a dome's foot .. 0 on its top (the program wears the tops, dirties the feet)
"""
from __future__ import annotations

import numpy as np
import shapely

from geo import footprint, polys, triangulate
import paint as pt

PITCH = 0.0597
SEG = 10             # sides of a dome: its foot strays at most 0.9 mm from the circle
# the profile: (radius, height, radial share of the normal); the side's slope is 5 mm over 6.5 mm, the shoulder rounded by its normals
RINGS = [(0.0178, -0.0005, 0.65), (0.0124, 0.0045, 0.38), (0.0106, 0.0051, 0.12)]


def one():
    """One dome at the origin, y up: (V, N, F, a)."""
    t = np.arange(SEG) * 2 * np.pi / SEG
    cs = np.column_stack([np.cos(t), np.sin(t)])
    V, N, A = [], [], []
    for (r, h, k), a in zip(RINGS, (255, 120, 20)):
        V.append(np.column_stack([cs[:, 0] * r, np.full(SEG, h), cs[:, 1] * r]))
        n = np.column_stack([cs[:, 0] * k, np.full(SEG, np.sqrt(1 - k * k)), cs[:, 1] * k])
        N.append(n); A.append(np.full(SEG, a))
    V.append([[0, RINGS[-1][1], 0]]); N.append([[0, 1.0, 0]]); A.append([0])
    V, N, A = np.concatenate(V), np.concatenate(N), np.concatenate(A)
    F = []
    i = np.arange(SEG); j = (i + 1) % SEG
    for b in range(len(RINGS) - 1):
        lo, hi = b * SEG, (b + 1) * SEG
        F += [np.column_stack([lo + i, hi + i, hi + j]), np.column_stack([lo + i, hi + j, lo + j])]
    c = len(V) - 1
    top = (len(RINGS) - 1) * SEG
    F.append(np.column_stack([top + i, np.full(SEG, c), top + j]))
    F = np.concatenate(F)
    # wind each triangle so that its normal agrees with the vertex normals (outwards and up)
    T = V[F]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = (fn * N[F].mean(1)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return V, N, F, A


def domes(meshes, box=None):
    plates = [m for m in meshes if m.name == "tactile"]
    if not plates:
        return None
    road = pt.Road(plates)                                   # the plates' own triangles and planes, as paint uses the road's
    dV, dN, dF, dA = one()
    out = {k: ([], [], [], [], []) for k in ("domes", "plate", "plate bed", "plate bed side")}
    count, gone, plan = 0, 0, []

    def add(k, V, N, F, uv=None, C=None):
        Vs, Ns, Fs, Us, Cs = out[k]
        n = sum(len(v) for v in Vs)
        Vs.append(V); Ns.append(N); Fs.append(F + n)
        if uv is not None:
            Us.append(uv); Cs.append(C)

    for p in polys(footprint(plates, up=0.0), 0.01):
        if box is not None and not shapely.box(*box).contains(p.centroid):
            continue
        r = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        e = np.diff(np.vstack([r, r[:1]]), axis=0)
        k = int(np.argmax(np.hypot(*e.T)))
        u = e[k] / np.hypot(*e[k]); v = np.array([-u[1], u[0]])
        L, W = np.hypot(*e[k]), np.hypot(*e[(k + 1) % 4])
        # the middle of the whole plate, not of what is left of it where the kerb's curve cut it: the side that was cut is the one the
        # rectangle's edge doesn't touch
        c = r.mean(0)
        rng = np.random.default_rng(int(abs(c[0] * 7919 + c[1] * 104729)) % 2 ** 31)
        num = int(rng.integers(256))
        plan.append(p)
        V2, F2 = triangulate(shapely.orient_polygons(p))
        if not len(F2):
            continue
        loc = np.column_stack([(V2 - c) @ u, (V2 - c) @ v])
        if rng.random() < 1 / 16:                            # gone: the bed 6 mm down, the walls round it, no domes
            gone += 1
            d = pt.drape_tris(road, V2[F2], loc[F2], -0.006)
            if d is not None:
                add("plate bed", d[0], d[1], d[2])
            ring = np.asarray(shapely.orient_polygons(p).exterior.coords)[:-1]
            a, b = ring, np.roll(ring, -1, 0)
            mid = (a + b) / 2
            dd = b - a
            nrm = np.column_stack([-dd[:, 1], dd[:, 0]]) / np.maximum(np.hypot(*dd.T), 1e-12)[:, None]
            inward = shapely.contains_xy(p, *(mid + nrm * 0.005).T)
            nrm[~inward] *= -1
            tri = road.tree.query(shapely.points(mid), predicate="intersects")
            own = np.zeros(len(mid), int)
            own[tri[0]] = tri[1]
            ya = np.array([road.y(t, q[None])[0] for t, q in zip(own, a)])
            yb = np.array([road.y(t, q[None])[0] for t, q in zip(own, b)])
            m = len(a); i = np.arange(m)
            Q = np.concatenate([np.column_stack([a[:, 0], ya, a[:, 1]]), np.column_stack([b[:, 0], yb, b[:, 1]]),
                                np.column_stack([b[:, 0], yb - 0.006, b[:, 1]]), np.column_stack([a[:, 0], ya - 0.006, a[:, 1]])])
            F = np.concatenate([np.column_stack([i, i + m, i + 2 * m]), np.column_stack([i, i + 2 * m, i + 3 * m])])
            N3 = np.tile(np.column_stack([nrm[:, 0], np.zeros(m), nrm[:, 1]]), (4, 1))
            T = Q[F]
            fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            flip = (fn * N3[F].mean(1)).sum(1) < 0
            F[flip] = F[flip][:, ::-1]
            add("plate bed side", Q, N3, F)
            continue
        d = pt.drape_tris(road, V2[F2], loc[F2], 0.0)
        if d is not None:
            add("plate", d[0], d[1], d[2], d[3], np.tile([num, 255, 255, 255], (len(d[0]), 1)))
        nu, nv = int(L / PITCH), int(W / PITCH)
        gu = (np.arange(nu) - (nu - 1) / 2) * PITCH
        gv = (np.arange(nv) - (nv - 1) / 2) * PITCH
        G = (c + gu[:, None, None] * u + gv[None, :, None] * v).reshape(-1, 2)
        inner = p.buffer(-(RINGS[0][0] + 0.01))
        G = G[shapely.contains_xy(inner, G[:, 0], G[:, 1])]
        if not len(G):
            continue
        tri = road.tree.query(shapely.points(G), predicate="intersects")
        own = np.full(len(G), -1)
        own[tri[0]] = tri[1]
        G = G[own >= 0]; own = own[own >= 0]
        for g, t in zip(G, own):
            up = road.n[t]
            a = np.array([u[0], 0.0, u[1]]); a -= up * (a @ up); a /= np.linalg.norm(a)
            b = np.cross(a, up)
            R = np.column_stack([a, up, b])                  # local x, y, z -> world
            o = np.array([g[0], road.y(t, g[None])[0], g[1]])
            V = dV @ R.T + o
            add("domes", V, dN @ R.T, dF, np.column_stack([(V[:, [0, 2]] - c) @ u, (V[:, [0, 2]] - c) @ v]),
                np.column_stack([np.full((len(dA), 3), [num, 255, 255]), dA]))
            count += 1
    res = {}
    for k, (Vs, Ns, Fs, Us, Cs) in out.items():
        if not Vs:
            continue
        d = dict(material="joint" if k.startswith("plate bed") else "tactile", position=np.concatenate(Vs),
                 normal=np.concatenate(Ns).astype(np.float32), index=np.concatenate(Fs))
        if Us:
            d["uv"] = np.concatenate(Us).astype(np.float32)
            d["color"] = np.concatenate(Cs).astype(np.uint8)
        res[k] = d
    print(f"tactile: {len(plan)} plates, {gone} gone, {count} domes, " + ", ".join(f"{k} {len(d['index'])} t" for k, d in res.items()), flush=True)
    return res, shapely.union_all(plan) if plan else shapely.Polygon()
