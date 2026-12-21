"""Landmarks that a hand-made model replaces: place, heading and true size, measured from the lidar.

Writes public/data/landmarks.json: [{name, title, x, z, base, heading, width, depth, height, front, sections, outline, parts, replaces}]
  base      ground elevation at the lowest point of the walls;  ground_front  at the middle of the front
  heading   direction of the front (the model's +z), 0 = north, clockwise = Babylon rotation.y
  width     along the model's x, depth along its z;  outline and parts in model axes [x, z] with heights above base
  shift     how far this block was moved from the lidar frame onto the lots: add it to a position measured in the lidar
  sections  [height above base, width, depth, area, centre x, centre z] of what still stands at that height
"""
from __future__ import annotations

import json
import re

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from buildings_align import H5, W5
from buildings_outline import axis_of
from common import CORE, OUT, WORK, ll_to_xz
from heightfield import H, X0, Z0

# name, title, OSM name pattern, a point (lon, lat) near it, rough heading of the front in degrees, what the front is
TABLE = [
    ("transamerica_pyramid", "Transamerica Pyramid", r"Transamerica Pyramid", (-122.40275, 37.79520), 260, "Montgomery Street"),
    ("salesforce_tower", "Salesforce Tower", r"^Salesforce Tower", (-122.39690, 37.78980), 315, "Mission Street"),
    ("555_california", "555 California Street", r"^555 California", (-122.40370, 37.79210), 350, "California Street"),
    ("ferry_building", "Ferry Building", r"Ferry Building$", (-122.39340, 37.79550), 235, "The Embarcadero"),
    ("city_hall", "City Hall", r"San Francisco City Hall", (-122.41920, 37.77925), 80, "Polk Street"),
    ("101_california", "101 California", r"^101 California", (-122.39800, 37.79290), 350, "California Street"),
    ("millennium_tower", "Millennium Tower", r"^Millennium Tower", (-122.39610, 37.79040), 315, "Mission Street"),
    ("181_fremont", "181 Fremont", r"^181 Fremont", (-122.39530, 37.78975), 225, "Fremont Street"),
    ("grace_cathedral", "Grace Cathedral", r"^Grace Cathedral", (-122.41330, 37.79190), 80, "Taylor Street"),
    ("st_marys_cathedral", "Cathedral of Saint Mary of the Assumption", r"Saint Mary of the Assumption", (-122.42535, 37.78430), 350, "Geary Boulevard"),
    ("sfmoma", "SFMOMA", r"Museum of Modern Art", (-122.40100, 37.78575), 225, "Third Street"),
    ("war_memorial_opera_house", "War Memorial Opera House", r"War Memorial Opera", (-122.42085, 37.77865), 80, "Van Ness Avenue"),
    ("davies_symphony_hall", "Louise M. Davies Symphony Hall", r"Davies Symphony", (-122.42055, 37.77765), 80, "Van Ness Avenue"),
    ("castro_theatre", "Castro Theatre", r"^Castro Theatre", (-122.43480, 37.76205), 265, "Castro Street"),
    ("old_mint", "Old Mint", r"Old San Francisco Mint", (-122.40715, 37.78280), 45, "Fifth Street"),
    ("palace_hotel", "Palace Hotel", r"^Palace Hotel", (-122.40190, 37.78800), 315, "Market Street"),
    ("hallidie_building", "Hallidie Building", r"^Hallidie Building", (-122.40295, 37.79015), 170, "Sutter Street"),
    ("flood_building", "Flood Building", r"^Flood Building", (-122.40755, 37.78480), 135, "Market Street"),
]

# what the map draws by itself and the model has too: the roof along the bay side of the Ferry Building
TOO = {"ferry_building": ["ow1189071405"]}


def local_axes(heading):
    s, c = np.sin(heading), np.cos(heading)
    return np.array([[c, -s], [s, c]])  # rows: the model's x and z in world (x, z)


def top_cells(poly, shift):
    """World x, z and elevation of the lidar cells inside a polygon."""
    hi = np.load(WORK / "dsm05.npy", mmap_mode="r")
    b = poly.bounds
    i0, i1 = int((b[0] - shift[0] - X0) * 2) - 1, int((b[2] - shift[0] - X0) * 2) + 2
    k0, k1 = int((b[1] - shift[1] - Z0) * 2) - 1, int((b[3] - shift[1] - Z0) * 2) + 2
    i0, k0, i1, k1 = max(i0, 0), max(k0, 0), min(i1, W5), min(k1, H5)
    h = np.asarray(hi[k0:k1, i0:i1])
    x, z = np.meshgrid(X0 + np.arange(i0, i1) / 2 + shift[0], Z0 + np.arange(k0, k1) / 2 + shift[1])
    m = shapely.contains_xy(poly, x, z) & np.isfinite(h)
    return x[m], z[m], h[m]


def sections(x, z, h, base, A, c, n=16):
    top = np.partition(h, -3)[-3] - base
    out = []
    for y in np.unique(np.round(np.concatenate([np.linspace(3, top - 1, n), [top * 0.985]]), 1)):
        m = h - base >= y
        if m.sum() < 3:
            continue
        q = (np.column_stack([x[m], z[m]]) - c) @ A.T
        lo, hi = np.percentile(q, 1, 0), np.percentile(q, 99, 0)
        out.append([float(y), *[round(float(v) + 0.5, 1) for v in hi - lo], round(float(m.sum()) / 4), *[round(float(v), 1) for v in (lo + hi) / 2]])
    return out


def measure(name, title, recs, ids, rough, front, extra=None):
    g = shapely.union_all([recs[k]["poly"].buffer(0.05, join_style="mitre") for k in ids])
    if g.geom_type != "Polygon":
        g = shapely.convex_hull(g)
    # the front is the longest wall that faces roughly the right way
    ring = np.asarray(orient(shapely.simplify(g, 0.5), 1).exterior.coords)
    d = np.diff(ring, axis=0)
    ln = np.hypot(*d.T)
    face = np.arctan2(d[:, 1], -d[:, 0])  # heading of the outward normal (dz, -dx)
    want = np.radians(rough)
    dev = np.abs((face - want + np.pi) % (2 * np.pi) - np.pi)
    ok = (dev < 0.45) & (ln > 4)
    if ok.any():
        head = face[ok][np.argmax(ln[ok])] % (2 * np.pi)
    else:
        th = axis_of(ring[:-1])
        cand = [(np.pi / 2 - (th + k * np.pi / 2)) % (2 * np.pi) for k in range(4)]
        head = min(cand, key=lambda a: abs((a - want + np.pi) % (2 * np.pi) - np.pi))
    A = local_axes(head)
    pts = np.asarray(g.exterior.coords)
    q = pts @ A.T
    lo, hi = q.min(0), q.max(0)
    c = (lo + hi) / 2 @ A
    gr = H.sample(*shapely.get_coordinates(shapely.segmentize(g.exterior, 3)).T)
    base = float(gr.min())
    shift = recs[ids[0]]["shift"]
    x, z, h = top_cells(g, shift)
    f = c + A[1] * ((hi - lo)[1] / 2 + 1)

    def loc(ring):
        return [[round(float(v), 2) for v in p] for p in (np.asarray(ring.coords)[:-1] - c) @ A.T]

    r = {"name": name, "title": title, "x": round(float(c[0]), 2), "z": round(float(c[1]), 2), "base": round(base, 2),
         "ground_front": round(float(H.sample(*f)), 2), "heading": round(float(head), 4), "shift": [round(v, 2) for v in shift], "width": round(float((hi - lo)[0]), 1),
         "depth": round(float((hi - lo)[1]), 1), "height": round(float(np.partition(h, -3)[-3]) - base, 1), "front": front,
         "sections": sections(x, z, h, base, A, c), "outline": loc(shapely.simplify(g, 0.1).exterior),
         "parts": [{"ring": loc(p["poly"].exterior), "top": round(float(p["ridge"] or p["y1"]) - base, 1), "eave": round(float(p["y1"]) - base, 1),
                    "roof": p["kind"]} for k in ids for p in recs[k]["parts"]],
         "replaces": [recs[k]["id"] for k in ids]}
    return r | (extra or {})


def dome(recs):
    """The Emporium dome on the shopping centre between Market and Mission: the round top found in the lidar."""
    x0, z0 = ll_to_xz(-122.40655, 37.78420)
    P = np.array([r["poly"] for r in recs])
    k = min((k for k in range(len(P)) if P[k].distance(shapely.Point(x0, z0)) < 60 and P[k].area > 2500),
            key=lambda k: P[k].distance(shapely.Point(x0, z0)), default=None)
    if k is None:
        return None
    x, z, h = top_cells(shapely.Point(x0, z0).buffer(80), recs[k]["shift"])
    # best sphere cap of about 31 m across: highest mean of the disc against the ring around it
    best = (-1e9, None)
    for cx in np.arange(x0 - 60, x0 + 60, 2.0):
        for cz in np.arange(z0 - 60, z0 + 60, 2.0):
            d = np.hypot(x - cx, z - cz)
            a, b, e = h[d < 4], h[(d > 10) & (d < 14)], h[(d > 18) & (d < 21)]
            if len(a) < 20 or len(b) < 50 or len(e) < 50:
                continue
            s = min(np.median(a) - np.median(b), 8) + min(np.median(b) - np.median(e), 6) - 1.5 * a.std() - 1.0 * b.std() - 0.5 * e.std()
            if s > best[0]:
                best = (s, (cx, cz, float(np.median(a)), float(np.median(e)), float(h[d < 5].max())))
    return k, best


def coit_sutro():
    """Towers that are no buildings; heights from the lidar where it reaches, else from public record."""
    out = []
    for name, title, ll, rough, w, d, height, front in [
        ("coit_tower", "Coit Tower", (-122.405833, 37.802430), 180, 17.0, 17.0, 64.0, "south steps"),
        ("sutro_tower", "Sutro Tower", (-122.452870, 37.755240), 0, 45.7, 45.7, 297.8, "none")]:
        x, z = (float(v) for v in ll_to_xz(*ll))
        r = {"name": name, "title": title, "x": round(x, 2), "z": round(z, 2), "heading": round(np.radians(rough), 4), "width": w, "depth": d,
             "height": height, "front": front, "outside_core": not (CORE[0] < x < CORE[2] and CORE[1] < z < CORE[3]), "replaces": []}
        import lidar_dsm as LD
        import lidar_fetch as LF
        from pyproj import Transformer

        from common import E0, N0
        mx, my = Transformer.from_crs(26910, 3857, always_xy=True).transform(x + E0, z + N0)
        pts = []
        for lv in range(0, 9):
            s = 21110 / 2**lv
            i, j = int((mx + 13638427) // s), int((my - 4536043) // s)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    for zz in range(int((10345 - 20) // s), int((10345 + 620) // s) + 1):
                        key = f"{lv}-{i + a}-{j + b}-{zz}"
                        try:
                            LF.get(f"ept-data/{key}.laz")
                        except RuntimeError:
                            continue
                        X, Z, Y, C, _, _ = LD.read_points(key)
                        m = np.hypot(X - x, Z - z) < 60
                        pts.append(np.column_stack([X[m], Z[m], Y[m], C[m]]))
        p = np.concatenate(pts)
        dist = np.hypot(p[:, 0] - x, p[:, 1] - z)
        gnd = p[(p[:, 3] == 2) & (dist < 40)]
        near = p[dist < (14 if name == "coit_tower" else 40)]
        if name == "coit_tower":
            t = near[near[:, 2] > near[:, 2].max() - 6]
            r["x"], r["z"] = (round(float(v), 2) for v in (t[:, :2].min(0) + t[:, :2].max(0)) / 2)
        r["base"] = round(float(np.percentile(gnd[np.hypot(gnd[:, 0] - r["x"], gnd[:, 1] - r["z"]) < 25, 2], 20)), 2)
        r["lidar_top"] = round(float(np.sort(near[:, 2])[-3]) - r["base"], 1)
        if name == "coit_tower":
            r["height"] = r["lidar_top"]
        # legs of Sutro, width of Coit
        hs = []
        for y in (15, 30, 45, 55, 100, 150, 200, 250):
            m = near[np.abs(near[:, 2] - r["base"] - y) < 4]
            if len(m) > 8:
                lo, hi = np.percentile(m[:, :2], 2, 0), np.percentile(m[:, :2], 98, 0)
                hs.append([y, *[round(float(v), 1) for v in hi - lo], len(m), *[round(float(v), 1) for v in (lo + hi) / 2 - [r["x"], r["z"]]]])
        r["sections"] = hs
        out.append(r)
    return out


def build(recs):
    out = []
    P = np.array([r["poly"] for r in recs])
    tree = shapely.STRtree(P)
    marks = {}
    for name, title, pat, ll, rough, front in TABLE:
        x, z = ll_to_xz(*ll)
        near = tree.query(shapely.Point(x, z).buffer(120), predicate="intersects")
        ids = [int(k) for k in near if re.search(pat, recs[k]["tags"].get("name", ""))]
        ids = [k for k in ids if P[k].area > 0.12 * max(P[q].area for q in ids)]
        if name == "st_marys_cathedral":
            ids = [max(ids, key=lambda k: P[k].area)]
        if not ids:
            print("landmark not found:", name)
            continue
        out.append(measure(name, title, recs, ids, rough, front))
        too = [k for k, r in enumerate(recs) if r["id"] in TOO.get(name, ())]
        out[-1]["replaces"] += [recs[k]["id"] for k in too]
        for k in ids + too:
            marks[k] = name
    d = dome(recs)
    if d:
        k, (s, best) = d
        if best:
            cx, cz, top, rim, peak = best
            head = next(r["heading"] for r in out if r["name"] == "old_mint")
            out.append({"name": "emporium_dome", "title": "Emporium dome (shopping centre roof)", "x": round(cx, 1), "z": round(cz, 1), "base": round(rim, 2),
                        "heading": round((head + 1.5 * np.pi) % (2 * np.pi), 4), "width": 31.0, "depth": 31.0, "height": round(peak - rim, 1),
                        "front": "Market Street", "on_roof": True, "ground_front": round(float(H.sample(cx, cz)), 2), "replaces": []})
    for r in coit_sutro():
        k = next((int(k) for k in tree.query(shapely.Point(r["x"], r["z"]).buffer(30), predicate="intersects")
                  if recs[k]["tags"].get("name", "") == r["title"]), None)
        if k is not None:
            marks[k] = r["name"]
            r["replaces"] = [recs[k]["id"]]
        out.append(r)
    tmp = OUT / "landmarks.json.tmp"
    tmp.write_text(json.dumps({"landmarks": out}, separators=(",", ":"), allow_nan=False))
    tmp.rename(OUT / "landmarks.json")
    return marks, out


if __name__ == "__main__":
    import pickle

    m, out = build(pickle.loads((WORK / "bld_shapes.pkl").read_bytes()))
    for r in out:
        print(f"{r['name']:26s} x {r['x']:8.1f} z {r['z']:8.1f} base {r['base']:6.1f} head {np.degrees(r['heading']):5.1f} "
              f"w {r['width']:6.1f} d {r['depth']:6.1f} h {r['height']:6.1f} {r.get('lidar_top', '')} {r['replaces']}")
        if r["name"] in ("coit_tower", "sutro_tower", "transamerica_pyramid", "salesforce_tower"):
            print("   ", r["sections"])
