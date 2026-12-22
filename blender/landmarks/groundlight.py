"""The light a landmark's own lamps throw on the ground around it: the pool under a canopy, porch lamps, what comes out of its shops, the spill of floodlights near the ground.

`<script>.py -- --ground` writes work/landmarks/ground/<name>.npz: cell (n, 2) floor(x), floor(z) in world metres; lux (n, 3) linear RGB on the ground there. All of them go
into one file for pipeline/nightlight.py, which adds them to the map of the street lamps. The lamps are those of `night()` that light the walls too; the building throws the shadows,
glass lets through. Direct light only.
"""
import math
import re

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

LEAST = .3              # lux


def beams(spec):
    """points of light: at, axis, candela in the middle, cosine of half the cone (-1 all round), cosine lobe or not, blend, colour"""
    from kit import srgb
    out = []
    for q in spec:
        at, to = Vector(q["at"]), Vector(q["to"])
        ax = (to - at).normalized()
        c = np.array(srgb(q["color"])[:3] if "color" in q else (1, 1, 1), float)
        if "area" in q:
            w, h = q["area"]
            r = ax.to_track_quat("-Z", "Y").to_matrix()
            n, m = max(1, min(12, round(w / .8))), max(1, min(6, round(h / .8)))
            for i in range(n):
                for j in range(m):
                    p = at + r @ Vector(((i + .5) / n * w - w / 2, (j + .5) / m * h - h / 2, 0))
                    out.append((p, ax, q["lm"] / math.pi / n / m, math.cos(math.radians(q.get("cone", 180) / 2)), True, .2, c))
        else:
            cone = q.get("cone", 90)
            out.append((at, ax, q["cd"] if "cd" in q else q["lm"] / 4 / math.pi, -1.0 if cone >= 180 else math.cos(math.radians(cone / 2)), False, q.get("blend", .7), c))
    return out


def ground(name, scratch):
    """the game's ground round the building, in its frame"""
    z = np.load(scratch / f"work/landmarks/ctx/{name}.npz")
    T = np.concatenate([z[k].reshape(-1, 3, 3) for k in z.files if k not in ("deck", "parapet", "girder", "column", "retaining", "kerb", "curb")])
    return BVHTree.FromPolygons(T.reshape(-1, 3).tolist(), np.arange(len(T) * 3).reshape(-1, 3).tolist(), all_triangles=True)


def ground_light(ob, spec, site, scratch, log, sub=2):
    me = ob.data
    clear = {i for i, m in enumerate(me.materials) if m and re.search(r"windows|glow|glass", m.name)}
    house = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons if p.material_index not in clear])
    G, B = ground(site.name, scratch), beams(spec)
    A = np.array([b[0][:] for b in B])
    reach = 16
    X = np.array([site.to_world(x, y) for x in (A[:, 0].min() - reach, A[:, 0].max() + reach) for y in (A[:, 1].min() - reach, A[:, 1].max() + reach)])
    (i0, k0), (i1, k1) = np.floor(X.min(0)).astype(int), np.ceil(X.max(0)).astype(int)
    cell = np.stack(np.meshgrid(np.arange(i0, i1), np.arange(k0, k1), indexing="ij"), -1).reshape(-1, 2)
    P, own = [], []
    for n, (i, k) in enumerate(cell):
        x, y = site.world(i + .5, k + .5)
        if np.hypot(A[:, 0] - x, A[:, 1] - y).min() > reach:
            continue
        for a in range(sub):
            for b in range(sub):
                x, y = site.world(i + (a + .5) / sub, k + (b + .5) / sub)
                h = G.ray_cast(Vector((x, y, 400)), Vector((0, 0, -1)))[0]
                if h is not None:
                    P.append((x, y, h.z + .03))
                    own.append(n)
    P, own = np.array(P), np.array(own)
    E = np.zeros((len(cell), 3))
    for at, ax, cd, c0, lobe, blend, c in B:
        d = P - np.array(at[:])
        r = np.linalg.norm(d, axis=1)
        ca = d @ np.array(ax[:]) / r
        f = np.ones(len(P)) if c0 <= -1 else np.clip((ca - c0) / max((1 - c0) * blend, 1e-6), 0, 1)
        f = f * f * (3 - 2 * f) * (np.clip(ca, 0, 1) if lobe else 1)
        e = cd * f * np.clip(-d[:, 2] / r, 0, 1) / r ** 2
        for q in np.nonzero(e > LEAST / 8)[0]:
            v = Vector((-d[q]).tolist())
            if house.ray_cast(Vector(P[q].tolist()), v.normalized(), r[q] - .12)[0] is None:
                E[own[q]] += e[q] * c / sub ** 2
    k = E.max(1) > LEAST
    out = scratch / "work/landmarks/ground"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{site.name}.npz", cell=cell[k].astype(np.int32), lux=E[k].astype(np.float32))
    v = np.sort(E[k].max(1))[::-1]
    log(f"ground of {site.name}: {k.sum()} cells of {len(cell)}, brightest {v[:1]}, over 100 lux {(v > 100).sum()}, over 32 {(v > 32).sum()}, over 5 {(v > 5).sum()}")
