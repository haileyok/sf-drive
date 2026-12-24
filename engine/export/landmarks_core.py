"""A closed body behind the fronts of a landmark made by hand, added to its dump (landmarks_dump.py), so that from 400 m on, when the engine's far
shapes (tools/lumps.ts) have dropped the small panes, the tower stays whole instead of falling into floating slats with sky between.

  python landmarks_core.py <dump folder> [name ...]        (no names: all of CORES)

How: the model is cut every half metre; each cut's walls, drawn on a grid of 25 cm, are closed over gaps of up to 1.5 m and filled, then shrunk by
`inset` (deeper than the glass by 30 cm); only where a roof lies at least 40 cm higher (the highest face that looks up), so that the body never
shows on a roof or in a court. Cuts that agree become one prism, closed on top and below. The blocks' towers (blocks.py) get theirs while built.
Running it again replaces the body it added before. The body is one material, lm_core, in the colour of glass in shade or of the wall.
It also gives every landmark with a ground round it (work/landmarks/ctx) the dirt at the foot of its walls (foot()), which the game baked into its
weather sheets and the dumps leave out; and the towers with painted windows (blocks.py's office windows, the sheet of tower windows) their lit
floors (lit()): each window on the hours of its floor and side as BUILDINGS has an office's (lm_hours.office) or of its flat, and for the floors
that burn late one strip per run of windows just behind them, which stays when the engine's far shapes have dropped the windows."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

import lm_hours

SHADE = [0.10, 0.13, 0.16]
STONE = [0.42, 0.39, 0.34]
# dump name: inset behind the outermost face (m), tint, lowest cut (m above the model's zero), down: the lowest band on down to the model's foot,
# rect: a box of its own instead (x0, y0, x1, y1)
CORES = {
    # Embarcadero Center: right behind the skin (0.7 m in) from its fifth floor over the promenade up (hero_embarcadero.py), none lower, where
    # its offices stand open behind the glass
    "embarcadero_one": dict(inset=1.0, low=22.0), "embarcadero_two": dict(inset=1.0, low=22.0), "embarcadero_three": dict(inset=1.0, low=22.0),
    "embarcadero_four": dict(inset=1.0, low=22.0),
    "millennium_tower": dict(inset=.55), "hyatt_regency": dict(inset=.6), "salesforce_tower": dict(inset=.6),
    "city_hall": dict(inset=.8, tint=[0.47, 0.45, 0.40], low=2.0), "fairmont": dict(inset=.7, tint=[0.50, 0.46, 0.40], down=True),
    "st_francis": dict(inset=.7, tint=[0.48, 0.44, 0.38]), "flood_building": dict(inset=.7, tint=[0.46, 0.42, 0.36]),
    "palace_hotel": dict(inset=.7, tint=[0.44, 0.37, 0.30]), "sfmoma": dict(inset=.6, tint=[0.38, 0.22, 0.15]),
    "ferry_building": dict(inset=.7, tint=[0.58, 0.55, 0.49], low=5.0),
    "russian_hill": dict(inset=4.6, down=True),          # behind the back walls of its flats (hero_russian_hill.py: 4.2 m in)
    "555_california": dict(inset=1.0, low=23.0),   # behind the skin (0.66 m in) from the second row up; the offices of the lowest row stay open
}
RES, STEP = .25, .5
# lit floors (lit()): the windows that are lit, the towers where people live (or sleep: hotels), how bright a lit window and its strip are
WINDOWS = {"blocks_office_windows", "lm_tower_windows"}
HOMES = {"millennium_tower", "one_rincon_hill", "the_avery", "1550_mission", "parc_55", "hilton_tower_2", "marriott_marquis"}
CD = {"office": 60, "home": 24}
LIT = re.compile(r"^(.*)_lit_(office|home)_\d+(_dim)?$")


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


FOOT_SKIP = re.compile(r"glass$|window|_glow|lm_core|lamp|neon|flag|banner|leaf|leaves|foliage|water")
NO_FOOT = re.compile(r"^decks_|^golden_gate$|^sutro_tower$|^treasure_island$|^alcatraz$")


def body(P, M, mats, o):
    """the closed body: triangles (k, 3, 3), uvs (k, 3, 2), prisms"""
    if "rect" in o:
        x0, y0, x1, y1 = o["rect"]
        z0 = float(P[:, 2].min()) - .25
        tri = P.reshape(-1, 3, 3)
        cx = (tri[:, :, 0].mean(1) > x0) & (tri[:, :, 0].mean(1) < x1) & (tri[:, :, 1].mean(1) > y0) & (tri[:, :, 1].mean(1) < y1)
        z1 = float(o.get("top", 0)) or float(tri[cx][:, :, 2].max()) - .2
        r = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
        Tl, Ul = [], []
        for a, b in zip(r, np.roll(r, -1, 0)):
            L = float(np.hypot(*(b - a)))
            a0, b0, b1, a1 = (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)
            Tl += [(a0, b0, b1), (a0, b1, a1)]
            Ul += [((0, z0), (L, z0), (L, z1)), ((0, z0), (L, z1), (0, z1))]
        Tl += [tuple((q[0], q[1], z1) for q in r[[0, 1, 2]]), tuple((q[0], q[1], z1) for q in r[[0, 2, 3]])]
        Ul += [tuple(map(tuple, r[[0, 1, 2]])), tuple(map(tuple, r[[0, 2, 3]]))]
        return np.asarray(Tl, np.float32), np.asarray(Ul, np.float32), 1
    cuts, lo, _ = masks(P, M, mats, o.get("inset", .6), o.get("low", 0.0))
    bs = bands(cuts)
    if bs and o.get("down"):                           # on a slope: the lowest band goes on down into the hill, where the cuts can't close
        bs[0] = (float(P[:, 2].min()) - .25, bs[0][1], bs[0][2])
    T, U = prisms(bs, lo)
    return T, U, len(bs)


def foot(P, UV, C, M, mats, ctx, h=.7):
    """what the street does to the foot of a wall: splashed and kicked dirt, darkest at the pavement and gone by `h` over it. Each face that stands
    on the ground (the game's ground round the landmark, work/landmarks/ctx) gets its lowest `h` again, 3 mm before it, in its own material and
    uv, the tint darker and browner the lower it is; the top row keeps the wall's own tint, so there is no edge. Glass, windows and lights are left."""
    from rasterio import features
    from rasterio.transform import Affine
    z = np.load(ctx)
    G = [z[k].reshape(-1, 3, 3) for k in z.files if z[k].size]
    if not G:
        return None
    G = np.concatenate(G).astype(np.float64)
    lo, hi = G.reshape(-1, 3)[:, :2].min(0) - 1, G.reshape(-1, 3)[:, :2].max(0) + 1
    R = .25
    W, H = int(np.ceil((hi[0] - lo[0]) / R)), int(np.ceil((hi[1] - lo[1]) / R))
    G = G[np.argsort(G[:, :, 2].mean(1))]
    hm = features.rasterize((({"type": "Polygon", "coordinates": [[tuple(p[:2]) for p in t] + [tuple(t[0][:2])]]}, float(t[:, 2].mean())) for t in G),
                            out_shape=(H, W), transform=Affine(R, 0, lo[0], 0, R, lo[1]), fill=-1e9, dtype="float64", all_touched=True)

    def ground(x, y):
        i, k = ((y - lo[1]) / R).astype(int), ((x - lo[0]) / R).astype(int)
        ok = (i >= 0) & (i < H) & (k >= 0) & (k < W)
        out = np.full(len(x), -1e9)
        out[ok] = hm[i[ok], k[ok]]
        return out
    skip = np.array([bool(FOOT_SKIP.search(m["name"])) or bool(m.get("double")) for m in mats])
    tri = P.reshape(-1, 3, 3).astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    nn = n / (2 * area[:, None] + 1e-12)
    zb, zt = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    c = tri.mean(1)
    # the landmark's own paving, steps and terraces, near the ground, are ground too
    edge = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    up = np.flatnonzero((nn[:, 2] > .9) & (area > .5) & (2 * area / (edge + 1e-9) > .6) & (c[:, 2] < ground(c[:, 0], c[:, 1]) + 3) & ~skip[M])     # not the tops of plinths and sills
    if len(up):
        U = tri[up][np.argsort(c[up, 2])]
        own = features.rasterize((({"type": "Polygon", "coordinates": [[tuple(p[:2]) for p in t] + [tuple(t[0][:2])]]}, float(t[:, 2].mean())) for t in U),
                                 out_shape=(H, W), transform=Affine(R, 0, lo[0], 0, R, lo[1]), fill=-1e9, dtype="float64", all_touched=False)
        hm[:] = np.where(own > -1e8, own, hm)             # where the landmark paves the ground itself, its paving is what the wall stands on
    out = np.hypot(nn[:, 0], nn[:, 1]) + 1e-9
    g = np.maximum(ground(c[:, 0] + nn[:, 0] / out * .2, c[:, 1] + nn[:, 1] / out * .2), ground(c[:, 0] + nn[:, 0] / out * .45, c[:, 1] + nn[:, 1] / out * .45))
    pick = np.flatnonzero((np.abs(nn[:, 2]) < .3) & (area > .03) & ~skip[M] & (g > -1e8) & (zb < g + .3) & (zt > g + .03))
    rows = (-.08, .12, .32, h)
    Tn, Un, Cn, Mn, Xi = [], [], [], [], []
    for t in pick:
        q = tri[t]
        gt = g[t]
        amp = .75 + .4 * ((np.sin(c[t, 0] * 12.9898 + c[t, 1] * 78.233) * 43758.5453) % 1.0)
        for a, b in zip(rows, rows[1:]):
            poly = [(np.eye(3)[i], q[i]) for i in range(3)]
            for lim, keep in ((gt + a, lambda zz, l: zz >= l), (gt + b, lambda zz, l: zz <= l)):
                res = []
                for i in range(len(poly)):
                    (wa, pa), (wb, pb) = poly[i], poly[(i + 1) % len(poly)]
                    ia, ib = keep(pa[2], lim), keep(pb[2], lim)
                    if ia:
                        res.append((wa, pa))
                    if ia != ib:
                        f = (lim - pa[2]) / (pb[2] - pa[2])
                        res.append((wa + (wb - wa) * f, pa + (pb - pa) * f))
                poly = res
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                continue
            for i in range(1, len(poly) - 1):
                v = [poly[0], poly[i], poly[i + 1]]
                Tn.append([p + nn[t] * .003 for _, p in v])
                Un.append([w @ UV[3 * t:3 * t + 3] for w, _ in v])
                cc = []
                for w, p in v:
                    tt = max(0.0, p[2] - gt)
                    f = 1 - amp * (.48 * np.exp(-tt / .12) + .2 * np.exp(-tt / .4))
                    f = 1.0 if p[2] >= gt + h - 1e-4 else max(.25, f)
                    cc.append((w @ C[3 * t:3 * t + 3]) * np.array([f ** .9, f, f ** 1.15]))
                Cn.append(cc)
                Mn.append(M[t])
                Xi.append(t)
    if not Tn:
        return None
    return (np.asarray(Tn, np.float32), np.asarray(Un, np.float32), np.asarray(Cn, np.float32), np.asarray(Mn, np.uint16), np.asarray(Xi))


def lit(P, M, X, mats, name, behind=.03, gap=1.2):
    """the lit floors of a tower with painted windows: the windows (their triangles, material WINDOWS) of the floors and sides that burn late (an
    office's, lm_hours.office: 15 to 35 % at nine) or of the flats lit late (11 m of a side each, lm_hours.home and late_home) get the lit twin
    of their material and those hours in their words; behind each run of them on a side and floor a strip `behind` the glass, one quad: far
    off, where the engine's shapes have dropped the windows, the run stays lit (tools/lumps.ts keeps what shines, apart, so it must be few
    triangles). Changes M and X in place; returns the strips (triangles, materials, words), the number of lit windows, the share of the
    windows burning at nine"""
    names = [m["name"] for m in mats]
    base = {i for i, nm in enumerate(names) if nm in WINDOWS}
    sel = np.flatnonzero(np.isin(M, list(base)))
    if len(sel) < 200:
        return None
    kind = "home" if name in HOMES else "office"
    T = P.reshape(-1, 3, 3)[sel].astype(np.float64)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    ok = (np.abs(n[:, 2]) < .3) & (np.hypot(n[:, 0], n[:, 1]) > .5)
    sel, T, n = sel[ok], T[ok], n[ok]
    h = np.hypot(n[:, 0], n[:, 1])
    nx, ny = n[:, 0] / h, n[:, 1] / h
    ang = np.degrees(np.arctan2(ny, nx))
    side = np.round(ang / 90).astype(int) % 4
    dd = (T[:, 0, 0] * nx + T[:, 0, 1] * ny)
    zlo, zhi = T[:, :, 2].min(1), T[:, :, 2].max(1)
    # the plane of each window: its facing to the degree, its distance to 20 cm
    key = np.round(ang).astype(int) * 100000 + np.round(dd / .2).astype(int)
    # floors: the storey from the steps between the sills of a plane's rows, the floor's number from the height (floors are level all round)
    gaps = []
    for kk in np.unique(key):
        zz = np.unique(np.round(zlo[key == kk], 1))
        dz = np.diff(zz)
        gaps += list(dz[(dz > 2.2) & (dz < 5.5)])
    storey = float(np.median(gaps)) if gaps else 3.6
    x = (zlo - zlo.min()) / storey
    phase = float(np.median(x % 1))
    fl = np.floor(x - phase + .5).astype(int)
    u = -ny[:, None] * T[:, :, 0] + nx[:, None] * T[:, :, 1]
    u0, u1 = u.min(1), u.max(1)
    word = np.zeros(len(sel), np.uint32)
    mat = M[sel].copy()
    late = np.zeros(len(sel), bool)
    want = {}

    def twin(i, k, kel, dim):
        nm = f"{names[i]}_lit_{k}_{kel}{'_dim' if dim else ''}"
        if nm not in names:
            m = dict(mats[i])
            m.update(name=nm, engine=dict(flags=["timed"], emit=lm_hours.emit(CD[k] * (.3 if dim else 1), kel)))
            mats.append(m)
            names.append(nm)
        return names.index(nm)
    groups = {}
    for t in range(len(sel)):
        groups.setdefault((key[t], fl[t]), []).append(t)
    strips = []
    for (kk, f), ts in groups.items():
        ts = np.array(ts)
        lo = u0[ts].min()
        for t in ts:
            if kind == "office":
                kel, hh, dim, lt = lm_hours.office(name, int(f), int(side[t]))
            else:
                hh = lm_hours.home(name, int(f), (int(kk), int((u0[t] + u1[t]) / 2 - lo) // 11))
                kel, dim, lt = 2700, False, lm_hours.late_home(hh)
            if not lt:                                     # only what burns late shines: the engine keeps what shines apart, few triangles
                continue
            mat[t] = twin(int(M[sel[t]]), kind, kel, dim)
            word[t] = lm_hours.word(hh)
            late[t] = lt
        # runs of late windows of this side and floor with the same hours and light: one strip each
        o = ts[np.argsort(u0[ts])]
        run = []
        for t in list(o) + [None]:
            if run and (t is None or not late[t] or word[t] != word[run[0]] or mat[t] != mat[run[0]] or u0[t] > max(u1[r] for r in run) + gap):
                strips.append(run)
                run = []
            if t is not None and late[t]:
                run.append(t)
    M[sel], X[sel] = mat, word
    tris, sm, sx = [], [], []
    for run in strips:
        r = np.array(run)
        t0 = r[0]
        a, b = u0[r].min(), u1[r].max()
        z0, z1 = zlo[r].min(), zhi[r].max()
        N = np.array([nx[t0], ny[t0], 0.0])
        D = np.median(dd[r]) - behind
        tv = np.array([-ny[t0], nx[t0], 0.0])
        q = [N * D + tv * uu + np.array([0, 0, zz]) for uu, zz in ((a, z0), (b, z0), (b, z1), (a, z1))]
        tris += [q[0], q[1], q[2], q[0], q[2], q[3]]
        g = LIT.match(names[mat[t0]])
        nm = f"lme_strip_{g.group(2)}_{names[mat[t0]].rsplit('_lit_', 1)[1].split('_', 1)[1]}"
        if nm not in names:
            mats.append(dict(name=nm, color=[1.0, 1.0, 1.0], rough=.3, metal=0.0, emit=None, double=False, tile=1.0, sheet=None,
                             engine=dict(flags=["timed"], emit=mats[mat[t0]]["engine"]["emit"], base=[.10, .12, .14])))
            names.append(nm)
        sm += [names.index(nm)] * 2
        sx += [word[t0]] * 2
    on, off = (word & 0xffff) / 100, (word >> 16) / 100
    burn = (word != 0) & np.where(on <= off, (on <= 21) & (21 < off), (21 >= on) | (21 < off))
    share = f"{100 * burn.mean():.0f} % of the windows burn at nine"
    return np.array(tris, np.float32).reshape(-1, 3, 3), np.array(sm, np.uint16), np.array(sx, np.uint32), int((word != 0).sum()), share


def run(d, name, ctx=None):
    """the closed body (CORES) and the dirt at the foot of the walls, in place of what an earlier run added"""
    if name not in CORES and NO_FOOT.search(name):
        return
    j0 = json.loads((d / f"{name}.json").read_text())
    if not (j0.get("words") and j0.get("fixed")):          # an older dump without the words and kept normals: leave it
        print(f"> {name}: an older dump, left as it is")
        return
    j, (P, UV, C, M, X, F) = load(d, name)
    had = j.get("core", {}).get("tris", 0)
    if had:
        P, UV, C, M, X, F = P[:-3 * had], UV[:-3 * had], C[:-3 * had], M[:-had], X[:-had], F[:-had]
    mats = j["mats"]
    names = [m["name"] for m in mats]
    for i, nm in enumerate(names):                       # windows an earlier run lit: as they were
        g = LIT.match(nm)
        if g and g.group(1) in names:
            on = M == i
            M[on], X[on] = names.index(g.group(1)), 0
    add, nb, kb, kf, kl = [], 0, 0, 0, 0
    if name in CORES:
        o = CORES[name]
        T, U, nb = body(P, M, mats, o)
        names = [m["name"] for m in mats]
        if "lm_core" not in names:
            mats.append(dict(name="lm_core", color=[1.0, 1.0, 1.0], rough=.85, metal=0.0, emit=None, double=False, tile=1.0, engine=None, sheet=None))
            names.append("lm_core")
        kb = len(T)
        tint = np.asarray(o.get("tint", SHADE), np.float32)
        add.append((T.reshape(-1, 3), U.reshape(-1, 2), np.tile(tint, (3 * kb, 1)), np.full(kb, names.index("lm_core"), np.uint16),
                    np.zeros(kb, np.uint32), np.zeros((kb, 3), np.float32)))
    ctx = ctx or d.parent.parent / "ctx" / f"{name}.npz"
    if ctx.exists() and not NO_FOOT.search(name):
        r = foot(P, UV, C, M, mats, ctx)
        if r:
            T, U, Cc, Mm, src = r
            kf = len(T)
            add.append((T.reshape(-1, 3), U.reshape(-1, 2), Cc.reshape(-1, 3), Mm, X[src], F[src]))
    r = lit(P, M, X, mats, name)
    if r:
        T, Mm, Xx, nw, share = r
        kl = len(Mm)
        add.append((T.reshape(-1, 3), np.zeros((3 * kl, 2), np.float32), np.ones((3 * kl, 3), np.float32), Mm, Xx, np.zeros((kl, 3), np.float32)))
    for a in add:
        P, UV, C, M, X, F = (np.concatenate([x, y.astype(x.dtype)]) for x, y in zip((P, UV, C, M, X, F), a))
    j.update(corners=len(P), tris=len(M), mats=mats, core=dict(tris=kb + kf + kl, bands=nb, body=kb, foot=kf, strips=kl))
    save(d, name, j, (P, UV, C, M, X, F))
    print(f"> {name}: a body of {nb} prisms, {kb} triangles; dirt at the foot of the walls, {kf} triangles"
          + (f"; {nw} lit windows, strips {kl} triangles, {share}" if r else ""))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    for name in (sys.argv[2:] or list(CORES)):
        if (d / f"{name}.json").exists():
            run(d, name)
        else:
            print(f"> {name}: no dump")
