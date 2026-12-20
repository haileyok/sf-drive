"""Street lamps: where the poles are, of which kind, and the light they throw on the ground.

Real positions come from OSM's street_lamp nodes and from the sign inventory, which says which signs hang on light poles and trolley
poles. Blocks without any get the city's usual rhythm. Outputs lamps.bin and lampmap.png.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely

from common import CORE, OUT, WORK
from heightfield import H
from streets_base import (Props, base, ground, in_core, layer, log, masks, off_ramps, on_sidewalk, real_poles, rnd, to_road, tree_of)
from streets_data import Line, norm_name, osm, right_of

# kind: [(x, y, z) of each lens in the model's frame], light colour class, lumens in thousands, how it spreads
LENS = {
    "lamp_cobra": ([(0, 8.6, 2.5)], 0, 7.0), "lamp_cobra_tall": ([(0, 10.4, 3.1)], 1, 13.0),
    "lamp_cobra_double": ([(0, 10.4, 2.6), (0, 10.4, -2.6)], 1, 11.0), "lamp_wood_arm": ([(0, 7.6, 2.0)], 2, 5.5),
    "lamp_path_of_gold": ([(0, 9.6, 0), (0.75, 8.9, 0), (-0.75, 8.9, 0)], 3, 5.0),
    "lamp_golden_triangle": ([(0.55, 4.9, 0), (-0.55, 4.9, 0)], 4, 3.2), "lamp_dragon": ([(0, 4.9, 0)], 5, 4.2),
    "lamp_acorn": ([(0, 3.8, 0)], 4, 3.4), "signal_mast_lamp": ([(2.5, 9.0, 0)], 1, 9.0),
}
# linear RGB: LED 3000 K, LED 4000 K, high-pressure sodium, Path of Gold amber, warm white globe, dragon lantern
COLOR = np.array([(1.0, 0.76, 0.49), (1.0, 0.87, 0.72), (1.0, 0.55, 0.16), (1.0, 0.66, 0.28), (1.0, 0.74, 0.46), (1.0, 0.62, 0.30)])

GOLD = {"MARKET"}
TRIANGLE = {"POST", "SUTTER", "GEARY", "POWELL", "STOCKTON", "GRANT", "OFARRELL", "ELLIS", "MAIDEN", "KEARNY", "MASON"}
ACORN = {"OCTAVIA": (-760, -720, -600, -100), "HAYES": (-900, -200, -500, 60), "CASTRO": (-1900, -2310, -1700, -1880), "VALENCIA": (-560, -2310, -300, -500),
         "FILLMORE": (-1500, 500, -1250, 1650), "BELDEN": (1000, 1000, 1400, 1700), "MINT": (500, 200, 900, 700), "UNION": (-2300, 1900, -900, 2300),
         "COLUMBUS": (700, 1700, 1300, 2560), "EMBARCADERO": (1300, -100, 2304, 2560), "18TH": (-2000, -2050, -1650, -1900)}


def style(name, x, z, rank, width) -> tuple[str, int]:
    """The lamp a street has here: (kind, variant)."""
    if name in GOLD and x > -1980:
        return "lamp_path_of_gold", 0
    if name == "GRANT" and 1230 < z < 2230:
        return "lamp_dragon", 0
    if name in TRIANGLE and 560 < x < 1160 and 780 < z < 1290:
        return "lamp_golden_triangle", 0
    if name in ACORN:
        a = ACORN[name]
        if a[0] < x < a[2] and a[1] < z < a[3]:
            return "lamp_acorn", {"OCTAVIA": 2, "EMBARCADERO": 1}.get(name, 0)
    if width > 21 or rank <= 1:
        return "lamp_cobra_tall", 0
    return "lamp_cobra", (0 if rnd("pole", name) < 0.55 else 1)


def _blocks():
    """Chains of edges between junctions: [(edges with direction, name)], so that lamps keep their rhythm along a block."""
    g, _ = base()
    skip = {"motorway", "motorway_link", "busway"}
    es = [e for e in g.edges if e.level == 0 and e.onroad and e.cls not in skip and e.line.len > 12 and not getattr(e, "internal", False)]
    return es


def run(carry: dict, solid: list) -> Props:
    """carry: poles that hold signs, by type. solid: positions (x, z, r) that lamps must keep clear of."""
    P, stat = Props(), defaultdict(int)
    m = masks()
    block = tree_of([s[:2] for s in solid])
    solid_near = lambda p: [solid[i] for i in block.query_ball_point(p, 3.0)]

    real = []                                    # (x, z, source, forced)
    for k, tag in (("LIGHT POLE", "light"), ("MUNI POLE", "muni"), ("UTILITY POLE", "wood")):
        for q in real_poles()[k]:
            real.append((*q, tag))
    held = {(round(float(q[0]), 2), round(float(q[1]), 2)): k for k, v in carry.items() for q in v}
    fixed = np.array(list(held)).reshape(-1, 2)  # these must stand exactly where their sign hangs
    osml = [n for n in osm()["node"] if n["t"].get("highway") == "street_lamp" and n["t"].get("support") not in
            ("wall_mounted", "wall", "ground", "roof", "ceiling", "building", "suspended")]
    q = np.array([[n["x"], n["z"]] for n in osml])
    sd = m.curb(q[:, 0], q[:, 1])
    for n, p, s in zip(osml, q, sd):
        if m.in_building(*p):
            continue
        if s > -0.35:
            w, ok = on_sidewalk([p], 0.6, 5)
            if not ok[0]:
                continue
            p = w[0]
        p = off_ramps([p], solid_near(p))[0]
        real.append((*p, "osm:" + str(n["t"].get("lamp_mount"))))
    # utility poles
    wood = [n for n in osm()["node"] if n["t"].get("power") == "pole"]
    wq = np.array([[n["x"], n["z"]] for n in wood])
    sd = m.curb(wq[:, 0], wq[:, 1])
    near = sd > -3.2
    ws, ok = on_sidewalk(wq[near], 0.5, 4.5)
    wq = np.vstack([ws[ok], wq[sd <= -3.2]])
    wq = off_ramps(wq[~m.in_building(wq[:, 0], wq[:, 1]) & in_core(wq, 20)])

    # merge: sign-bearing poles first, then OSM, then the rest
    pts, tag = [], []
    for p in fixed:
        pts.append(p)
        tag.append(held[(round(float(p[0]), 2), round(float(p[1]), 2))])
    from scipy.spatial import cKDTree
    order = sorted(real, key=lambda r: not r[2].startswith("osm"))
    for x, z, t in order:
        if pts and cKDTree(np.array(pts)).query((x, z))[0] < (4.0 if not t.startswith("osm") else 6.0):
            continue
        if block.query((x, z))[0] < 1.0:
            continue
        pts.append(np.array([x, z]))
        tag.append(t)
    pts = np.array(pts)
    log("real poles for lamps", len(pts), {t: tag.count(t) for t in set(tag)})

    # give each pole a street and a style; then fill the gaps of every block
    from streets_signs import edge_index
    tr, own = edge_index()
    lamps, per_edge = [], defaultdict(list)     # lamp: [x, z, heading, kind, variant, source]
    wood_t = tree_of(wq)
    d, k = tr.query(pts)
    for p, t, dd, kk in zip(pts, tag, d, k):
        if t == "wood":
            e = own[kk][0]
            lamps.append([*p, float(to_road([p])[0]), "utility_pole", 0, "real"])
            continue
        if dd > 30:                             # park paths and plazas
            lamps.append([*p, rnd(p[0]) * 6.28, "lamp_acorn", 1 if "straight" in t else 0, "real"])
            continue
        e = own[kk][0]
        kind, v = style(norm_name(e.name), *p, e.rank, e.width)
        if t == "osm:straight_mast" and kind.startswith("lamp_cobra"):
            kind, v = "lamp_acorn", 0
        if t == "muni" and kind.startswith("lamp_cobra"):
            # every second trolley pole carries a lamp
            kind, v = ("lamp_cobra", 2) if rnd("muni", round(p[0]), round(p[1])) < 0.55 else ("muni_pole", 0)
        lamps.append([*p, float(to_road([p])[0]), kind, v, "real"])
        s, off, _ = e.line.project(p)
        per_edge[e.id].append((float(s[0]), 1 if off[0] > e.shift else -1, kind))

    es = _blocks()
    keep = [np.array(l[:2]) for l in lamps]
    for e in sorted(es, key=lambda e: (e.rank, e.id)):
        nm, L = norm_name(e.name), e.line.len
        mid = e.line.at(L / 2)
        if not in_core([mid], 30)[0]:
            continue
        kind, v = style(nm, *mid, e.rank, e.width)
        small = e.width < 6.5 or e.cls == "service"
        both = kind in ("lamp_path_of_gold", "lamp_golden_triangle", "lamp_dragon", "lamp_acorn") or e.width > 19
        gap = {"lamp_path_of_gold": 33, "lamp_golden_triangle": 27, "lamp_dragon": 30, "lamp_acorn": 24}.get(kind, 38 if not both else 44)
        if small:
            gap = 45
        # lamps of the neighbouring carriageway count for a shared street, so only curb sides get lamps
        sides = [k for k in (1, -1) if not e.shared[1 if k == 1 else 0]]
        if not sides:
            continue
        start = (int(rnd("side", e.way) * 2) * 2 - 1)
        a, b = min(e.trim[0] + 1.0, L * 0.4), max(L - e.trim[1] - 1.0, L * 0.6)
        n = max(1, int(round((b - a) / gap)))
        for i in range(n + 1):
            s = a + (b - a) * i / n if n > 0 else L / 2
            if n == 1 and L < 40 and i == 1:
                continue
            for side in (sides if both else [start * (1 if i % 2 else -1)] if len(sides) == 2 else sides if i % 2 == 0 or gap > 40 else []):
                have = [t for t, k, _ in per_edge[e.id] if abs(t - s) < gap * 0.55 and (k == side or not both)]
                if have:
                    continue
                best = None
                for ds in (0, 1.5, -1.5, 3, -3, 5, -5, 7, -7):
                    t = s + ds
                    if not 1 < t < L - 1:
                        continue
                    w0 = e.at(np.array([t]), np.array([e.shift + side * (e.width / 2 + 0.5)]))
                    w, ok = on_sidewalk(w0, 0.6, 3.5)
                    if ok[0]:
                        w = off_ramps(w)
                    if not ok[0] or block.query(w[0])[0] < 1.6 or m.bdist(*w[0]) < 0.5:
                        continue
                    best = w[0]
                    break
                if best is None:
                    stat["gaps left"] += 1
                    continue
                if min((np.hypot(*(best - k)) for k in _near(keep, best, 14)), default=99) < 12:
                    continue
                kk, vv = kind, v
                hd = float(to_road([best])[0])
                if kind == "lamp_cobra":
                    dw, iw = wood_t.query(best)
                    if dw < 14:                 # streets with wires use the wooden pole
                        best, kk, vv = wq[iw], "lamp_wood_arm", 0
                        hd = float(to_road([best])[0])
                    elif e.t.get("trolley_wire") == "yes":
                        vv = 2
                lamps.append([*best, hd, kk, vv, "filled"])
                keep.append(np.array(best))
                per_edge[e.id].append((s, side, kk))
    # poles and their models
    for x, z, h, kind, v, src in lamps:
        if not in_core([[x, z]])[0]:
            continue
        P.add(kind, x, float(ground([[x, z]])[0]), z, h, 1, v)
        stat[f"{kind} ({src})"] += 1
    done = tree_of([[r[0], r[2]] for r in P.rows["utility_pole"]] or [[1e9, 1e9]])
    lines = [Line(w["p"]) for w in osm()["power"]]
    lp = np.concatenate([ln.at(np.arange(0, max(ln.len, 0.1), 3.0)) for ln in lines])
    lt = np.concatenate([ln.tan(np.arange(0, max(ln.len, 0.1), 3.0)) for ln in lines])
    ltr = tree_of(lp)
    for p in wq:
        if done.query(p)[0] < 1.0 or not in_core([p])[0]:
            continue
        dd, k = ltr.query(p)
        # the crossarm stands across the wires
        h = float(np.arctan2(*lt[k])) if dd < 6 else float(to_road([p])[0]) + np.pi / 2
        P.add("utility_pole", p[0], float(ground([p])[0]), p[1], h, 1, int(rnd(p[0], "tr") < 0.12))
        stat["utility_pole (real)"] += 1
    log("lamps", dict(stat))
    return P


def _near(pts, p, r):
    a = np.array(pts)
    k = np.where((np.abs(a[:, 0] - p[0]) < r) & (np.abs(a[:, 1] - p[1]) < r))[0]
    return [pts[i] for i in k]


def lens_rows(P: Props) -> np.ndarray:
    """x, y, z, colour class, kilolumens, heading, spread of every lamp head."""
    out = []
    for k, (lens, col, lm) in LENS.items():
        for r in P.rows.get(k, []):
            x, y, z, h = r[:4]
            c = col
            if k in ("lamp_cobra", "lamp_cobra_tall"):
                u = rnd("led", round(x), round(z))
                c = 0 if u < 0.62 else 1 if u < 0.93 else 2       # the city changed to LED; a few sodium lamps are left
            for a, b, d in lens:
                out.append((x + np.cos(h) * a + np.sin(h) * d, y + b, z - np.sin(h) * a + np.cos(h) * d, c, lm, h, b))
    return np.array(out)


def bake(L: np.ndarray):
    """Illuminance on the ground at 1 m per pixel, with buildings and hills in the way."""
    import numba as nb
    W, HH = int(CORE[2] - CORE[0]), int(CORE[3] - CORE[1])
    m = masks()
    bl = m.bld
    gx, gz = np.meshgrid(np.arange(W) + CORE[0] + 0.5, np.arange(HH) + CORE[1] + 0.5)
    y = H.sample(gx, gz).astype(np.float32)
    # building mask on the 1 m grid of the map
    j, i = m.ij(gx, gz)
    b = (bl[j, i] > 0).astype(np.uint8)
    out = np.zeros((HH, W, 3), np.float32)
    globe = np.array([1 if h < 7 else 0 for h in L[:, 6]], np.int64)
    globe[L[:, 3] == 3] = 1

    @nb.njit(cache=False)
    def go(L, col, globe, y, b, out, x0, z0):
        hh, w = y.shape
        for n in range(len(L)):
            x, yy, z, c, lm, hd = L[n, 0] - x0, L[n, 1], L[n, 2] - z0, int(L[n, 3]), L[n, 4], L[n, 5]
            R = 26 if globe[n] else 34
            i0, j0 = int(x), int(z)
            ax, az = np.cos(hd), -np.sin(hd)            # along the street
            fx, fz = np.sin(hd), np.cos(hd)              # across it, from the pole
            for j in range(max(0, j0 - R), min(hh, j0 + R + 1)):
                for i in range(max(0, i0 - R), min(w, i0 + R + 1)):
                    if b[j, i]:
                        continue
                    dx, dz = i + 0.5 - x, j + 0.5 - z
                    d2 = dx * dx + dz * dz
                    if d2 > R * R:
                        continue
                    h = yy - y[j, i]
                    if h < 1.0:
                        continue
                    r2 = d2 + h * h
                    r = np.sqrt(r2)
                    cos = h / r
                    if globe[n]:
                        inten = lm * 1000 / (4 * np.pi) * 1.25       # candela, nearly even
                    else:
                        # type II or III road optics: wide along the street, short across, cut off above 75 degrees
                        u, v = abs(dx * ax + dz * az) / h, (dx * fx + dz * fz) / h
                        t = np.sqrt((u / 2.3) ** 2 + ((v - 0.35) / (1.25 if v > 0.35 else 0.9)) ** 2)
                        inten = lm * 1000 / np.pi * 0.62 * np.exp(-(t ** 2.4) * 0.75) * (1 + 0.9 * min(u, 1.8))
                    e = inten * cos / r2                                # lux
                    if e < 0.03:
                        continue
                    # walls in the way: march in the map from the lamp
                    steps = int(np.sqrt(d2)) + 1
                    vis = 1.0
                    for s in range(1, steps):
                        f = s / steps
                        ii, jj = int(x + dx * f), int(z + dz * f)
                        if 0 <= ii < w and 0 <= jj < hh and b[jj, ii]:
                            vis = 0.0
                            break
                    if vis == 0.0:
                        continue
                    edge = 1 - (d2 / (R * R)) ** 2
                    for k in range(3):
                        out[j, i, k] += e * edge * col[c, k]
    go(L, COLOR, globe, y, b, out, CORE[0], CORE[1])
    return out


FULL = 32.0      # lux that map to 1.0; the PNG stores the square root


def write(P: Props):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    L = lens_rows(P)
    L = L[in_core(L[:, [0, 2]], 40)]
    OUT.mkdir(parents=True, exist_ok=True)
    k = in_core(L[:, [0, 2]])
    L[k][:, :4].astype("<f4").tofile(OUT / "lamps.bin")
    E = bake(L)
    lum = E @ np.array([0.2126, 0.7152, 0.0722])
    road = masks().road[masks().ij(*np.meshgrid(np.arange(lum.shape[1]) + CORE[0] + 0.5, np.arange(lum.shape[0]) + CORE[1] + 0.5))] > 0
    log("lamp heads", int(k.sum()), "lux on roads, percentiles 5 25 50 75 95 99:", np.percentile(lum[road], [5, 25, 50, 75, 95, 99]).round(1))
    # bleed a little light into the building cells, so that the bilinear lookup at walls is not black
    b = masks().bld[masks().ij(*np.meshgrid(np.arange(lum.shape[1]) + CORE[0] + 0.5, np.arange(lum.shape[0]) + CORE[1] + 0.5))] > 0
    wt = gaussian_filter((~b).astype(np.float32), 1.0)
    for c in range(3):
        f = gaussian_filter(np.where(b, 0, E[..., c]), 1.0) / np.maximum(wt, 1e-3)
        E[..., c] = np.where(b, np.where(wt > 0.05, f, 0), E[..., c])
    px = np.sqrt(np.clip(E / FULL, 0, 1)) * 255
    Image.fromarray(np.rint(px[::-1]).astype(np.uint8)).save(OUT / "lampmap.png", optimize=True)
    np.save(WORK / "streets/lux.npy", lum.astype(np.float16))
    log("lampmap.png", (OUT / "lampmap.png").stat().st_size // 1024, "KB")
