"""The truncated domes of the yellow warning plates at the foot of every kerb ramp, as geometry: 36 mm across at the foot, 23 mm across the
flat top, 5 mm high, on a square grid of 60 mm laid along the plate's own edges (the usual 2 by 4 ft plate has 10 by 20 of them).
Each dome stands on the plate's own triangle, upright to it, its foot half a millimetre into the plate so that no crack shows.

  domes(meshes) -> (V, N, F, C) in world metres; C: rgb 255, a 255 at the foot .. 0 on the top (the program wears the tops, dirties the feet)
"""
from __future__ import annotations

import numpy as np
import shapely

from geo import footprint, polys
import paint as pt

PITCH = 0.0597
SEG = 12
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
    Vs, Ns, Fs, Cs, n, count = [], [], [], [], 0, 0
    for p in polys(footprint(plates, up=0.0), 0.01):
        if box is not None and not shapely.box(*box).contains(p.centroid):
            continue
        r = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        e = np.diff(np.vstack([r, r[:1]]), axis=0)
        k = int(np.argmax(np.hypot(*e.T)))
        u = e[k] / np.hypot(*e[k]); v = np.array([-u[1], u[0]])
        c = r.mean(0)
        L, W = np.hypot(*e[k]), np.hypot(*e[(k + 1) % 4])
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
            Vs.append(dV @ R.T + o); Ns.append(dN @ R.T); Fs.append(dF + n); Cs.append(dA); n += len(dV); count += 1
    if not Vs:
        return None
    A = np.concatenate(Cs)
    C = np.column_stack([np.full((len(A), 3), 255), A]).astype(np.uint8)
    print(f"tactile: {count} domes, {sum(len(f) for f in Fs)} t", flush=True)
    return np.concatenate(Vs), np.concatenate(Ns).astype(np.float32), np.concatenate(Fs), C
