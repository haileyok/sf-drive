"""A closed body behind the fronts of a landmark made by hand, added to its dump (landmarks_dump.py), so that from 400 m on, when the engine's far
shapes (tools/lumps.ts) have dropped the small panes, the tower stays whole instead of falling into floating slats with sky between.

  python landmarks_core.py <dump folder> [name ...]        (no names: all of CORES)

How: the model is cut every half metre; each cut's walls, drawn on a grid of 25 cm, are closed over gaps of up to 1.5 m and filled, then shrunk by
`inset` (deeper than the glass by 30 cm); only where a roof lies at least 40 cm higher (the highest face that looks up), so that the body never
shows on a roof or in a court. Cuts that agree become one prism, closed on top and below. The blocks' towers (blocks.py) get theirs while built.
Running it again replaces the body it added before. The body is one material, lm_core, in the colour of glass in shade or of the wall."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

SHADE = [0.10, 0.13, 0.16]
STONE = [0.42, 0.39, 0.34]
# dump name: inset behind the outermost face (m), tint, lowest cut (m above the model's zero), down: the lowest band on down to the model's foot,
# rect: a box of its own instead (x0, y0, x1, y1)
CORES = {
    "embarcadero_one": dict(inset=.6), "embarcadero_two": dict(inset=.6), "embarcadero_three": dict(inset=.6), "embarcadero_four": dict(inset=.6),
    "millennium_tower": dict(inset=.55), "hyatt_regency": dict(inset=.6), "salesforce_tower": dict(inset=.6),
    "city_hall": dict(inset=.8, tint=[0.47, 0.45, 0.40], low=2.0), "fairmont": dict(inset=.7, tint=[0.50, 0.46, 0.40], down=True),
    "st_francis": dict(inset=.7, tint=[0.48, 0.44, 0.38]), "flood_building": dict(inset=.7, tint=[0.46, 0.42, 0.36]),
    "palace_hotel": dict(inset=.7, tint=[0.44, 0.37, 0.30]), "sfmoma": dict(inset=.6, tint=[0.38, 0.22, 0.15]),
    "ferry_building": dict(inset=.7, tint=[0.58, 0.55, 0.49], low=5.0),
    "russian_hill": dict(inset=4.6, down=True),          # behind the back walls of its flats (hero_russian_hill.py: 4.2 m in)
    "555_california": dict(inset=4.6),         # its offices (hero_555.py) stay open 4 m deep behind the glass
}
RES, STEP = .25, .5


def pad(n):
    return n + (16 - n % 16) % 16


def load(d, name):
    j = json.loads((d / f"{name}.json").read_text())
    b = (d / f"{name}.bin").read_bytes()
    n, t = j["corners"], j["tris"]
    o, out = 0, []
    for dt, k, cnt in ((np.float32, 3, n), (np.float32, 2, n), (np.float32, 3, n), (np.uint16, 1, t), (np.uint32, 1, t), (np.float32, 3, t)):
        a = np.frombuffer(b, dt, cnt * k, o).reshape(cnt, k) if k > 1 else np.frombuffer(b, dt, cnt, o)
        out.append(a.copy())
        o += pad(a.nbytes)
    return j, out


def save(d, name, j, arrs):
    with open(d / f"{name}.bin", "wb") as fh:
        for x in arrs:
            fh.write(x.tobytes())
            fh.write(b"\0" * ((16 - x.nbytes % 16) % 16))
    (d / f"{name}.json").write_text(json.dumps(j))


def masks(P, M, mats, inset, low):
    """the body's footprint at each cut: [(z, bool grid)], and the grid's corner and size"""
    tri = P.reshape(-1, 3, 3).astype(np.float64)
    glow = np.array([("_glow" in m["name"]) or m["name"] == "lm_core" for m in mats])
    keep = ~glow[M]
    tri = tri[keep]
    lo, hi = tri.reshape(-1, 3).min(0) - 3, tri.reshape(-1, 3).max(0) + 3
    W, H = int(np.ceil((hi[0] - lo[0]) / RES)), int(np.ceil((hi[1] - lo[1]) / RES))
    # the roof over each cell: the highest face that looks up
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    nz = np.cross(e1, e2)
    up = nz[:, 2] / (np.linalg.norm(nz, axis=1) + 1e-12) > .8
    from rasterio import features
    from rasterio.transform import Affine
    A = Affine(RES, 0, lo[0], 0, RES, lo[1])
    U = tri[up]
    order = np.argsort(U[:, :, 2].max(1))
    shapes = (({"type": "Polygon", "coordinates": [[tuple(p[:2]) for p in q] + [tuple(q[0][:2])]]}, float(q[:, 2].max())) for q in U[order])
    roof = features.rasterize(shapes, out_shape=(H, W), transform=A, fill=-1e9, dtype="float64", all_touched=False)
    zmin, zmax = tri[:, :, 2].min(axis=1), tri[:, :, 2].max(axis=1)
    disk = lambda r: (np.add.outer(np.arange(-r, r + 1) ** 2, np.arange(-r, r + 1) ** 2) <= r * r)
    out = []
    z = max(low, tri[:, :, 2].min()) + STEP / 2
    top = tri[:, :, 2].max()
    while z < top:
        c = (zmin < z) & (zmax > z)
        g = np.zeros((H, W), bool)
        if c.any():
            T = tri[c]
            s = T[:, :, 2] - z
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                x = (s[:, a] * s[:, b]) < 0
                t = s[:, a] / (s[:, a] - s[:, b] + 1e-30)
                p = T[:, a, :2] + (T[:, b, :2] - T[:, a, :2]) * t[:, None]
                pts.append(np.where(x[:, None], p, np.nan))
            pts = np.stack(pts, 1)                         # (k, 3, 2), two of the three are numbers
            ok = ~np.isnan(pts[:, :, 0])
            two = ok.sum(1) == 2
            pts, ok = pts[two], ok[two]
            r = np.arange(len(pts))
            A0, B0 = pts[r, np.argmax(ok, 1)], pts[r, 2 - np.argmax(ok[:, ::-1], 1)]
            if len(A0):
                L = np.linalg.norm(B0 - A0, axis=1)
                n = np.maximum(1, np.ceil(L / (RES * .5)).astype(int)) + 1
                idx = np.repeat(np.arange(len(A0)), n)
                f = np.concatenate([np.linspace(0, 1, k) for k in n])
                q = A0[idx] + (B0[idx] - A0[idx]) * f[:, None]
                i = ((q[:, 1] - lo[1]) / RES).astype(int)
                k = ((q[:, 0] - lo[0]) / RES).astype(int)
                g[np.clip(i, 0, H - 1), np.clip(k, 0, W - 1)] = True
        g = ndimage.binary_closing(g, disk(3), border_value=0)
        g = ndimage.binary_fill_holes(g)
        g &= ndimage.distance_transform_edt(g) > inset / RES + .5
        g &= roof >= z + STEP / 2 + .4
        lab, nl = ndimage.label(g)
        if nl:
            size = ndimage.sum(g, lab, range(1, nl + 1))
            g = np.isin(lab, 1 + np.flatnonzero(size >= 16 / RES ** 2))
        out.append((z, g))
        z += STEP
    return out, lo, (W, H)


def bands(cuts, thin=0.0):
    """runs of cuts that agree: [(z0, z1, grid)]. A cut much smaller than both its neighbours (one through a floor's edge) takes what they share;
    a band thinner than `thin` goes into the one below where they are much alike, for far off a thin one is lost first"""
    cuts = list(cuts)
    for i in range(1, len(cuts) - 1):
        a, b, c = (cuts[i + k][1].sum() for k in (-1, 0, 1))
        if b < .5 * min(a, c):
            cuts[i] = (cuts[i][0], cuts[i - 1][1] & cuts[i + 1][1])
    out, cur = [], None
    for z, g in cuts:
        if not g.any():
            if cur:
                out.append(cur)
            cur = None
            continue
        if cur:
            a = cur[2] & g
            iou = a.sum() / max(1, (cur[2] | g).sum())
            if iou >= .96:
                cur = (cur[0], z + STEP / 2, a)
                continue
            out.append(cur)
        cur = (z - STEP / 2, z + STEP / 2, g)
    if cur:
        out.append(cur)
    merged = []
    for b in out:
        if merged and (b[1] - b[0] < thin or merged[-1][1] - merged[-1][0] < thin) and abs(merged[-1][1] - b[0]) < 1e-6:
            a = merged[-1][2] & b[2]
            if a.sum() > .8 * min(b[2].sum(), merged[-1][2].sum()):
                merged[-1] = (merged[-1][0], b[1], a)
                continue
        merged.append(b)
    return merged


def prisms(bs, lo):
    """the bands' outlines as polygons, then walls, and lids only where nothing stands on a band or under it, made from the same outlines so that
    the body is one piece (far off a piece by itself, smaller than the shape may be off, is dropped): triangles (k, 3, 3), uvs"""
    import mapbox_earcut as earcut
    from rasterio import features
    from rasterio.transform import Affine
    from shapely.geometry import shape, Polygon, MultiPolygon
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union
    A = Affine(RES, 0, lo[0], 0, RES, lo[1])
    T, UV = [], []

    def outline(g):
        ps = []
        for geo, v in features.shapes(g.astype(np.uint8), mask=g, transform=A):
            p = shape(geo).simplify(RES * 1.2).buffer(0)
            ps += [q for q in getattr(p, "geoms", [p]) if not q.is_empty and q.area >= 16]
        return unary_union(ps) if ps else Polygon()

    def parts(g, least):
        return [orient(q, 1) for q in getattr(g, "geoms", [g]) if isinstance(q, Polygon) and not q.is_empty and q.area >= least]

    def rings(q):
        return [np.asarray(q.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in q.interiors]

    def lid(g, zz, upw):
        for q in parts(g, .5):
            rr = rings(q)
            flat = np.concatenate(rr)
            ends = np.cumsum([len(r) for r in rr]).astype(np.uint32)
            t = np.asarray(earcut.triangulate_float64(flat.astype(np.float64), ends)).reshape(-1, 3)
            for i, j, k in t:
                a, b, c = flat[i], flat[j], flat[k]
                cz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if abs(cz) < 1e-9:
                    continue
                if (cz > 0) != upw:
                    b, c = c, b
                T.append(((a[0], a[1], zz), (b[0], b[1], zz), (c[0], c[1], zz)))
                UV.append((tuple(a), tuple(b), tuple(c)))
    polys = [outline(g) for _, _, g in bs]
    for n, (z0, z1, g) in enumerate(bs):
        P = polys[n]
        for q in parts(P, 16):
            for r in rings(q):
                for a, b in zip(r, np.roll(r, -1, 0)):
                    L = float(np.hypot(*(b - a)))
                    if L < .02:
                        continue
                    a0, b0, b1, a1 = (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)
                    T += [(a0, b0, b1), (a0, b1, a1)]
                    UV += [((0, z0), (L, z0), (L, z1)), ((0, z0), (L, z1), (0, z1))]
        up = polys[n + 1] if n + 1 < len(bs) and abs(bs[n + 1][0] - z1) < 1e-6 else None
        down = polys[n - 1] if n and abs(bs[n - 1][1] - z0) < 1e-6 else None
        lid(P if up is None else P.difference(up), z1, True)
        lid(P if down is None else P.difference(down), z0, False)
    return np.asarray(T, np.float32).reshape(-1, 3, 3), np.asarray(UV, np.float32).reshape(-1, 3, 2)


def run(d, name):
    j, (P, UV, C, M, X, F) = load(d, name)
    had = j.get("core", {}).get("tris", 0)
    if had:                                                # what an earlier run added
        P, UV, C, M, X, F = P[:-3 * had], UV[:-3 * had], C[:-3 * had], M[:-had], X[:-had], F[:-had]
    o = CORES[name]
    mats = j["mats"]
    if "rect" in o:
        x0, y0, x1, y1 = o["rect"]
        z0, z1 = float(P[:, 2].min()) - .25, float(o.get("top", 0)) or None
        tri = P.reshape(-1, 3, 3)
        cx = (tri[:, :, 0].mean(1) > x0) & (tri[:, :, 0].mean(1) < x1) & (tri[:, :, 1].mean(1) > y0) & (tri[:, :, 1].mean(1) < y1)
        z1 = z1 or float(tri[cx][:, :, 2].max()) - .2
        from shapely.geometry import box as sbox
        q = sbox(x0, y0, x1, y1)
        r = np.asarray(q.exterior.coords)[:-1]
        e, f = r[1] - r[0], r[2] - r[1]
        if e[0] * f[1] - e[1] * f[0] < 0:
            r = r[::-1]
        Tl, Ul = [], []
        for a, b in zip(r, np.roll(r, -1, 0)):
            L = float(np.hypot(*(b - a)))
            a0, b0, b1, a1 = (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)
            Tl += [(a0, b0, b1), (a0, b1, a1)]
            Ul += [((0, z0), (L, z0), (L, z1)), ((0, z0), (L, z1), (0, z1))]
        Tl += [((r[0][0], r[0][1], z1), (r[1][0], r[1][1], z1), (r[2][0], r[2][1], z1)), ((r[0][0], r[0][1], z1), (r[2][0], r[2][1], z1), (r[3][0], r[3][1], z1))]
        Ul += [(tuple(r[0]), tuple(r[1]), tuple(r[2])), (tuple(r[0]), tuple(r[2]), tuple(r[3]))]
        T, U = np.asarray(Tl, np.float32), np.asarray(Ul, np.float32)
        nb = 1
    else:
        cuts, lo, _ = masks(P, M, mats, o.get("inset", .6), o.get("low", 0.0))
        bs = bands(cuts)
        if bs and o.get("down"):                           # on a slope: the lowest band goes on down into the hill, where the cuts can't close
            bs[0] = (float(P[:, 2].min()) - .25, bs[0][1], bs[0][2])
        T, U = prisms(bs, lo)
        nb = len(bs)
    names = [m["name"] for m in mats]
    if "lm_core" not in names:
        mats.append(dict(name="lm_core", color=[1.0, 1.0, 1.0], rough=.85, metal=0.0, emit=None, double=False, tile=1.0, engine=None, sheet=None))
        names.append("lm_core")
    mi = names.index("lm_core")
    k = len(T)
    tint = np.asarray(o.get("tint", SHADE), np.float32)
    P = np.concatenate([P, T.reshape(-1, 3)])
    UV = np.concatenate([UV, U.reshape(-1, 2)])
    C = np.concatenate([C, np.tile(tint, (3 * k, 1))])
    M = np.concatenate([M, np.full(k, mi, np.uint16)])
    X = np.concatenate([X, np.zeros(k, np.uint32)])
    F = np.concatenate([F, np.zeros((k, 3), np.float32)])
    j.update(corners=len(P), tris=len(M), mats=mats, core=dict(tris=k, bands=nb))
    save(d, name, j, (P, UV, C, M, X, F))
    print(f"> {name}: a body of {nb} prisms, {k} triangles")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    for name in (sys.argv[2:] or list(CORES)):
        if (d / f"{name}.json").exists():
            run(d, name)
        else:
            print(f"> {name}: no dump")
