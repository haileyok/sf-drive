"""Potholes in ring A's road, as geometry: where the asphalt is oldest and in the wheel paths, about one to 1400 m2 of road.

An open one is the overlay broken out down to what lies under it (in this city often the old concrete base, else an older dark asphalt):
2 to 5.5 cm deep, 16 to 90 cm across, its outline lobed and ragged, the rim crumbled into a bevel of 1 to 3 cm before the broken wall
goes down, the floor lumpy and a little bowled, with loose bits of asphalt in it and scattered round it. Four in ten have been filled with
cold mix instead: a dark, lumpy mound a few mm proud of the road, its edge ragged, a few crumbs round it.

  holes = place(road_plan, avoid, wear, rng, box); meshes, plan, stats = build(holes, heights)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import ConvexHull

from geo import rng_at

PER_M2 = 1 / 1400
NA = 64                 # points round an outline


@dataclass
class Hole:
    c: np.ndarray       # middle in plan
    ang: float          # the long axis, along the way cars go
    r: float            # half its width across
    aspect: float       # length over width
    depth: float
    filled: bool
    base: str           # what an open one shows: 'concrete' or 'asphalt'
    seed: int


class Lanes:
    """Off roadwear's wear strips at plan points: the offset from the lane's middle (metres, + 16 in parking lanes), the asphalt's age (0..1)
    and the way cars go (angle)."""

    def __init__(self, wear):
        T, A, C, G = [], [], [], []
        for m in wear:
            if m.name != "wear" or m.uv is None:
                continue
            t = m.V[m.F][:, :, [0, 2]]
            uv = np.asarray(m.uv, float)[m.F]
            T.append(t); A.append(uv)
            col = getattr(m, "color", None)
            C.append(np.asarray(col, float)[m.F] / 255 if col is not None else np.full((len(m.F), 3, 4), 0.5))
        if not T:
            self.tree = None
            return
        self.T, self.A, self.C = np.concatenate(T), np.concatenate(A), np.concatenate(C)
        e1, e2 = self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0]
        d1, d2 = self.A[:, 1, 1] - self.A[:, 0, 1], self.A[:, 2, 1] - self.A[:, 0, 1]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        self.G = np.column_stack([(d1 * e2[:, 1] - d2 * e1[:, 1]), (d2 * e1[:, 0] - d1 * e2[:, 0])]) / det[:, None]
        self.tree = shapely.STRtree(shapely.polygons(self.T))

    def at(self, P):
        """(offset, age, angle) at points P; nan off the strips."""
        n = len(P)
        off, age, ang = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        if self.tree is None or not n:
            return off, age, ang
        ip, it = self.tree.query(shapely.points(P), predicate="intersects")
        first = np.r_[True, np.diff(ip) != 0]
        ip, it = ip[first], it[first]
        t = self.T[it]
        M = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], -1)
        w = np.linalg.solve(M, (P[ip] - t[:, 0])[..., None])[..., 0]
        b = np.column_stack([1 - w.sum(1), w])
        off[ip] = (b * self.A[it][:, :, 0]).sum(1)
        age[ip] = (b * self.C[it][:, :, 0]).sum(1)
        ang[ip] = np.arctan2(self.G[it][:, 1], self.G[it][:, 0])
        return off, age, ang


CELL, PER_CELL = 4.0, 6        # candidates: so many in every square of the world's 4 m grid, each square drawing its own
W_MEAN = 0.06                  # weight of a candidate that makes PER_M2 holes on average (the mean was 0.093 and 0.120 over tiles -8, -9 and -9, -9)


def place(road_plan, avoid, wear, rng, box):
    """Holes in the road within box, off everything in `avoid` (a geometry), most in old asphalt in the wheel paths, about PER_M2 of them.
    Every candidate comes from its square of the world's grid and keeps a hole with a chance of its own, the lower draw winning where two
    are within 3 m: a hole is where it is whatever box is built (rng is not used)."""
    area = shapely.intersection(road_plan, shapely.box(*box))
    ok = shapely.difference(area.buffer(-0.9), avoid)
    shapely.prepare(ok)
    if area.is_empty:                # no road in this box
        return []
    x0, z0, x1, z1 = area.bounds
    P, U, K = [], [], []
    for gx in range(int(np.floor(x0 / CELL)), int(np.ceil(x1 / CELL))):
        for gz in range(int(np.floor(z0 / CELL)), int(np.ceil(z1 / CELL))):
            rr = rng_at(21, gx * CELL, gz * CELL)
            P.append(rr.uniform(0, CELL, (PER_CELL, 2)) + [gx * CELL, gz * CELL])
            U.append(rr.random(PER_CELL))
            K.append(rr.random(PER_CELL))
    if not P:
        return []
    P, U, K = np.concatenate(P), np.concatenate(U), np.concatenate(K)
    inside = shapely.contains_xy(ok, P[:, 0], P[:, 1])
    P, U, K = P[inside], U[inside], K[inside]
    off, age, ang = Lanes(wear).at(P)
    good = np.isfinite(off)
    P, U, K, off, age, ang = P[good], U[good], K[good], off[good], age[good], ang[good]
    drive = off < 12
    lat = np.abs(np.where(drive, off, off - 16))
    w = (0.15 + age) ** 2 * np.where(drive, 0.25 + np.exp(-((lat - 0.78) / 0.25) ** 2), 0.3)
    keep = U < PER_M2 * CELL * CELL / PER_CELL * w / W_MEAN
    holes, taken = [], []
    for k in np.flatnonzero(keep)[np.argsort(K[keep], kind="stable")]:
        c = P[k]
        if any(np.hypot(*(c - q)) < 3.0 for q in taken):
            continue
        rr = rng_at(22, c)
        r = 0.08 + 0.3 * rr.random() ** 1.6
        aspect = rr.uniform(1.0, 1.7)
        if not ok.contains(shapely.Point(c).buffer(r * aspect + 0.08)):
            continue
        filled = rr.random() < 0.4
        holes.append(Hole(c, float(ang[k] + rr.uniform(-0.4, 0.4)), r, aspect, rr.uniform(0.02, 0.055), filled,
                          "concrete" if rr.random() < 0.6 else "asphalt", int(rr.integers(1 << 30))))
        taken.append(c)
    return holes


def smooth_ring(rr, n, amp, kmax):
    """A smooth closed curve of n values round 0: sum of a few waves."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = np.zeros(n)
    for k in range(2, kmax + 1):
        out += amp / k ** 0.8 * rr.normal() * np.cos(k * th + rr.uniform(0, 2 * np.pi))
    return out


def noise2(P, scale, seed):
    """Smooth value noise 0..1 over the plan at points P (n, 2), cells `scale` wide: lumps that no mesh's own pattern shows."""
    q = np.asarray(P, float) / scale
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)

    def h(ix, iz):
        k = (ix * 73856093) ^ (iz * 19349663) ^ (seed * 83492791)
        return (k % 1000003) / 1000003.0

    a, b = h(i[:, 0], i[:, 1]), h(i[:, 0] + 1, i[:, 1])
    c, d = h(i[:, 0], i[:, 1] + 1), h(i[:, 0] + 1, i[:, 1] + 1)
    return (a * (1 - f[:, 0]) + b * f[:, 0]) * (1 - f[:, 1]) + (c * (1 - f[:, 0]) + d * f[:, 0]) * f[:, 1]


def rings_mesh(R, closed_center=None):
    """Quads between consecutive closed rings R (k, n, 3), and a fan to `closed_center` (3,) if given: (V, F)."""
    k, n = R.shape[:2]
    V = R.reshape(-1, 3)
    F = []
    j = np.arange(n); j1 = (j + 1) % n
    for a in range(k - 1):
        p, q = a * n, (a + 1) * n
        F += [np.column_stack([p + j, q + j, q + j1]), np.column_stack([p + j, q + j1, p + j1])]
    if closed_center is not None:
        c = len(V)
        V = np.vstack([V, closed_center])
        p = (k - 1) * n
        F.append(np.column_stack([p + j, np.full(n, c), p + j1]))
    return V, np.concatenate(F)


def normals(V, F):
    """Vertex normals, area weighted, turned up."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn *= np.sign(fn[:, 1:2] + 1e-15)
    vn = np.zeros_like(V)
    for c in range(3):
        np.add.at(vn, F[:, c], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def up_faces(V, F):
    """F wound so that its faces look up (the engine draws both sides; the winding only keeps normals and faces in agreement)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    F = F.copy()
    F[fn[:, 1] < 0] = F[fn[:, 1] < 0][:, ::-1]
    return F


def stone(rr, size):
    """A broken bit of asphalt: a flat-ish convex chunk, flat-shaded: (V, N, F) round its own middle, its foot at y = 0."""
    a = size * np.array([1.0, rr.uniform(0.35, 0.6), rr.uniform(0.6, 1.0)])
    d = rr.normal(size=(9, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d * a * rr.uniform(0.75, 1.0, (9, 1))
    t = rr.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    p = p @ R.T
    h = ConvexHull(p)
    F = h.simplices.copy()
    c = p.mean(0)
    fn = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    out = ((p[F].mean(1) - c) * fn).sum(1) < 0
    F[out] = F[out][:, ::-1]
    fn = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    V = p[F].reshape(-1, 3)
    V[:, 1] -= p[:, 1].min()
    return V, np.repeat(fn, 3, axis=0), np.arange(len(V)).reshape(-1, 3)


def build(holes, heights):
    """-> ({'pothole': floors, 'pothole wall': broken asphalt, 'pothole fill': cold mix, 'pothole stones': loose bits}, plan polygons the
    road loses (the open ones' rims), stats). heights(x, z) -> the road's y."""
    out = {k: [] for k in ("pothole", "pothole wall", "pothole fill", "pothole stones")}
    plan, st = [], dict(open=0, filled=0, stones=0)
    th = np.linspace(0, 2 * np.pi, NA, endpoint=False)
    for h in holes:
        rr = np.random.default_rng(h.seed)
        ca, sa = np.cos(h.ang), np.sin(h.ang)
        rad_s = 1 + smooth_ring(rr, NA, 0.16, 6)
        rad = np.maximum(rad_s + 0.035 / max(h.r, 0.05) * (rr.random(NA) - 0.5) * 0.6, 0.55)
        rad_s = np.maximum(rad_s, 0.55)
        ex, ez = np.cos(th) * h.aspect, np.sin(th)

        def ring(scale_m, extra=0.0):
            """Plan points of the outline grown by extra metres (per point) and scaled by scale_m (share of the radius)."""
            w = np.clip((scale_m - 0.75) / 0.25, 0, 1)           # the crumbs of the edge fade out inwards
            q = (rad_s + (rad - rad_s) * w) * h.r * scale_m + extra
            lx, lz = ex * q, ez * q
            return np.column_stack([h.c[0] + lx * ca - lz * sa, h.c[1] + lx * sa + lz * ca])

        def y_of(P2):
            y = heights(P2[:, 0], P2[:, 1])
            ok = np.isfinite(y)
            return np.where(ok, y, np.nanmedian(y) if ok.any() else 0.0)

        stones = []
        if not h.filled:
            st["open"] += 1
            bev = 0.012 + 0.018 * (0.5 + 0.5 * smooth_ring(rr, NA, 0.6, 5)).clip(0, 1)
            inset = 0.005 + 0.01 * rr.random(NA)
            dep = h.depth * (0.8 + 0.4 * (0.5 + smooth_ring(rr, NA, 0.5, 4)).clip(0, 1))
            P0, P1, P2 = ring(1.0, bev), ring(1.0), ring(1.0, -inset)
            y0 = y_of(P0) + 0.0003
            y1 = y_of(P1) - rr.uniform(0.004, 0.01) - 0.004 * rr.random(NA)
            y2 = y_of(P2) - dep
            R = np.stack([np.column_stack([P0[:, 0], y0, P0[:, 1]]), np.column_stack([P1[:, 0], y1, P1[:, 1]]),
                          np.column_stack([P2[:, 0], y2, P2[:, 1]])])
            V, F = rings_mesh(R)
            F = up_faces(V, F)
            # the wall's normals: smooth round, flat-ish down it, facing into the hole and up
            out["pothole wall"].append((V, normals(V, F), F, None))
            # the floor: rings in to a middle, a little bowled and lumpy
            fr = [1.0, 0.88, 0.75, 0.62, 0.5, 0.38, 0.26, 0.14]
            Rf = []
            sd = int(rr.integers(1 << 20))

            def lumps(P, f):
                return (0.006 * (noise2(P, 0.09, sd) - 0.5) + 0.003 * (noise2(P, 0.03, sd + 1) - 0.5)) * np.clip((1 - f) / 0.2, 0, 1)

            for f in fr:
                P = ring(f, -inset * f)
                d = dep * f + dep.mean() * (1 - f)
                Rf.append(np.column_stack([P[:, 0], y_of(P) - d * (1 + 0.15 * (1 - f)) + lumps(P, f), P[:, 1]]))
            Rf = np.stack(Rf)
            cy = heights(np.array([h.c[0]]), np.array([h.c[1]]))[0]
            cy = (cy if np.isfinite(cy) else Rf[-1, :, 1].mean() + h.depth) - dep.mean() * 1.15 + lumps(h.c[None], 0.0)[0]
            V, F = rings_mesh(Rf, np.array([h.c[0], cy, h.c[1]]))
            F = up_faces(V, F)
            tone = (0.95 if h.base == "concrete" else 0.42) * rr.uniform(0.85, 1.05)
            col = np.tile(np.array([tone, tone * 0.98, tone * (0.95 if h.base == "concrete" else 1.0), 1.0]) * 255, (len(V), 1))
            out["pothole"].append((V, normals(V, F), F, col))
            plan.append(shapely.Polygon(P0))
            # loose bits on the floor and scattered round
            for _ in range(int(rr.integers(10, 30))):
                u = rr.random() * 0.75
                stones.append((ring(u)[int(rr.integers(NA))], rr.uniform(0.006, 0.02), True))
            for _ in range(int(rr.integers(5, 20))):
                stones.append((ring(1.0, bev + rr.uniform(0.02, 0.3))[int(rr.integers(NA))], rr.uniform(0.005, 0.016), False))
        else:
            st["filled"] += 1
            # cold mix: a mound a few mm proud, lumpy, feathered to the road at its ragged edge, a short wall down into it
            hump = rr.uniform(0.002, 0.008)
            fr = [1.0, 0.9, 0.78, 0.64, 0.5, 0.36, 0.22, 0.1]
            Rf = []
            sd = int(rr.integers(1 << 20))

            def lumps(P, f):
                return (0.003 * (noise2(P, 0.07, sd) - 0.5) + 0.0015 * (noise2(P, 0.025, sd + 1) - 0.5)) * np.clip((1 - f) / 0.15, 0, 1)

            for f in fr:
                P = ring(1.08 * f)
                Rf.append(np.column_stack([P[:, 0], y_of(P) + 0.0015 + hump * (1 - f * f) + lumps(P, f), P[:, 1]]))
            Rf = np.stack(Rf)
            cy = y_of(h.c[None])[0] + 0.0015 + hump + lumps(h.c[None], 0.0)[0]
            V, F = rings_mesh(Rf, np.array([h.c[0], cy, h.c[1]]))
            F = up_faces(V, F)
            g = rr.uniform(0.5, 0.68)
            out["pothole fill"].append((V, normals(V, F), F, np.tile(np.array([g, g * 0.985, g * 0.95, 1.0]) * 255, (len(V), 1))))
            # its edge: down to just under the road
            E = Rf[0]
            W = np.stack([E, E - [0, 0.0035, 0]])
            Vw, Fw = rings_mesh(W)
            fn = np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]])
            outw = ((Vw[Fw].mean(1)[:, [0, 2]] - h.c) * fn[:, [0, 2]]).sum(1) < 0
            Fw[outw] = Fw[outw][:, ::-1]
            fn = np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]])
            vn = np.zeros_like(Vw)
            for c in range(3):
                np.add.at(vn, Fw[:, c], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
            out["pothole fill"].append((Vw, vn, Fw, np.tile(np.array([g, g * 0.985, g * 0.95, 1.0]) * 255, (len(Vw), 1))))
            for _ in range(int(rr.integers(3, 10))):
                stones.append((ring(1.08, rr.uniform(0.01, 0.25))[int(rr.integers(NA))], rr.uniform(0.004, 0.012), False))
        for p, size, inside in stones:
            Vs, Ns, Fs = stone(rr, size)
            if inside:
                # on the floor: the floor's height under it, from the floor's own mesh
                fv, _, ff, _ = out["pothole"][-1]
                d2 = np.hypot(fv[:, 0] - p[0], fv[:, 2] - p[1])
                y = fv[np.argsort(d2)[:3], 1].mean()
            else:
                y = heights(np.array([p[0]]), np.array([p[1]]))[0]
                if not np.isfinite(y):
                    continue
            Vs = Vs + [p[0], y - 0.3 * Vs[:, 1].max(), p[1]]
            out["pothole stones"].append((Vs, Ns, Fs, None))
            st["stones"] += 1
    res = {}
    for nm, items in out.items():
        if not items:
            continue
        base, Vs, Ns, Fs, Cs = 0, [], [], [], []
        for V, N, F, C in items:
            Vs.append(V); Ns.append(N); Fs.append(F + base); base += len(V)
            if C is not None:
                Cs.append(C)
        d = dict(position=np.concatenate(Vs), normal=np.concatenate(Ns).astype(np.float32), index=np.concatenate(Fs))
        if Cs and len(Cs) == len(items):
            d["color"] = np.rint(np.concatenate(Cs)).clip(0, 255).astype(np.uint8)
        res[nm] = d
    return res, plan, st
