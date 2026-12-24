"""Ground plan of the Pyramid's lot and of Transamerica Redwood Park -> transamerica_site.json, in transamerica.py's frame (x right seen from
Montgomery Street, y back = east, metres; heights over base_y 5.45).   ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/transamerica_site.py [--look]

Sources: the lot's outline (work/landmarks/pyr/outline.json: GROUND's walk back edge, closed along the neighbours' faces), OpenStreetMap
(work_west/ground_osm.pkl: footways, fountain 1316030016, seating 1316030022, stage 1316030008, fences, the two round planters, the annex
left out of the park's polygon), the grove's trunks (ITEMS: work/items/trees/grove_trunks.json), heights from the 2023 lidar ground
(work_west/ground_h_final.npy) and, along the edge, from GROUND's walk (engine/parts/ground@1_-1/ground.bin) so that the seam has no step."""
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import shapely.ops
import shapely.prepared
from scipy import ndimage as nd
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

SCR = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive"))
WORK = SCR / "work_west"
OUT = Path(__file__).with_name("transamerica_site.json")
SX, SZ, H, BASE = 1156.45, 1880.43, math.radians(-99.5), 5.45
c, s = math.cos(H), math.sin(H)
to_m = lambda x, z: (-((x - SX) * c - (z - SZ) * s), -((x - SX) * s + (z - SZ) * c))
to_w = lambda X, Y: (SX - X * c - Y * s, SZ + X * s - Y * c)
TOWER = 27.2            # outer face of the arcade's piers
ANNEX = (-10.7, 27.6, 11.3, 37.8)        # OSM leaves it out of the park from y 26.4; it starts behind the arcade's piers
LOBBY = 17.0
PLAZA_SLAB, PARK_SLAB = .88, .6           # dark granite round the tower (ten to a frame of 8.8 m), rose granite in the park
WIDTH = {251791097: 3.2, 1316030017: 2.6, 1316030021: 2.6, 1316030006: 2.6, 1316030014: 2.6, 1316030018: 2.2, 1410112472: 2.4,
         1316030019: 2.0, 1316030007: 2.0, 1316030012: 1.6, 1316030013: 1.6, 1316030010: 1.6}


def osm():
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    box = shapely.box(1100, 1825, 1245, 1945)
    paths, fences, steps = [], [], []
    area = {}
    for g, t in ways:
        if not g.intersects(box):
            continue
        q = [to_m(*p) for p in g.coords]
        o = t.get("osm")
        if t.get("barrier") == "fence":
            fences.append(q)
        elif t.get("highway") == "steps":
            steps.append(q)
        elif t.get("highway") in ("footway", "pedestrian") and t.get("footway") not in ("sidewalk", "crossing") and o != 1316030011:
            paths.append(dict(osm=o, line=q, w=WIDTH.get(o, 3.6 if t.get("highway") == "pedestrian" else 2.4)))
    for g, t in areas:
        o = t.get("osm")
        if o in (1316030016, 1316030022, 1316030008, 1316030011, 1443168340, 1443168341, 261988292):
            gg = max(g.geoms, key=lambda p: p.area) if hasattr(g, "geoms") else g
            area[o] = [to_m(*p) for p in gg.exterior.coords]
    return paths, fences, steps, area


def heights(lot):
    """floor height over BASE on a 0.5 m grid of the model frame: the lidar ground smoothed, flat under the arcade, and pulled to
    GROUND's walk along the edge (their walk is the higher of the two by a few cm in places, so their kerb line stays dry)"""
    g = np.load(WORK / "ground_h_final.npy", mmap_mode="r")
    X0, Z0 = -3884, -3628
    x0, x1, y0, y1 = -41.0, 45.0, -35.0, 76.0
    st = .5
    xs, ys = np.arange(x0, x1 + 1e-6, st), np.arange(y0, y1 + 1e-6, st)
    XX, YY = np.meshgrid(xs, ys)
    wx, wz = to_w(XX, YY)
    fx, fz = wx - X0 - .5, wz - Z0 - .5                  # cell centres
    r0, c0 = int(wz.min()) - Z0 - 3, int(wx.min()) - X0 - 3
    win = np.array(g[r0:int(wz.max()) - Z0 + 4, c0:int(wx.max()) - X0 + 4], np.float32)
    G = nd.map_coordinates(win, [fz - r0, fx - c0], order=1, mode="nearest")
    G = nd.gaussian_filter(G - BASE, 4.0)
    za = 0.0            # under the arcade: level with the lobby (base_y is its floor); the plaza falls from there to the walks
    r = np.maximum(np.abs(XX), np.abs(YY))
    t = np.clip((r - TOWER) / 4.0, 0, 1)
    F = za + (G - za) * t * t * (3 - 2 * t)
    # GROUND's walk heights just outside the edge
    P = SCR / "engine/parts/ground@1_-1"
    j = json.loads((P / "part.json").read_text())["ground"]
    n = j["n"]
    raw = (P / j["file"]).read_bytes()
    GH = np.frombuffer(raw[:n * n * 4], np.float32).reshape(n, n)
    GK = np.frombuffer(raw[n * n * 4:n * n * 5], np.uint8).reshape(n, n)
    edge = LineString(lot.exterior.coords)
    pts, val = [], []
    for k in range(int(edge.length / .5)):
        p = edge.interpolate(k * .5)
        q = edge.interpolate(k * .5 + .05)
        tx, ty = q.x - p.x, q.y - p.y
        L = math.hypot(tx, ty) or 1
        ox, oy = ty / L, -tx / L                                     # outward if the ring runs counter-clockwise
        if lot.contains(Point(p.x + ox * .3, p.y + oy * .3)):
            ox, oy = -ox, -oy
        hs = []
        for dd in (.3, .6):
            wx_, wz_ = to_w(p.x + ox * dd, p.y + oy * dd)
            cc, rr = int((wx_ - j["x0"]) / j["step"]), int((wz_ - j["z0"]) / j["step"])
            if 0 <= cc < n and 0 <= rr < n and GK[rr, cc] in (0, 3) and GH[rr, cc] == GH[rr, cc]:
                hs.append(float(GH[rr, cc]) - BASE)
        if hs:
            pts.append((p.x, p.y))
            val.append(max(hs))
    for q in wells():                                               # and the tops of the tree wells' walls, which reach into the ring
        R = LineString(list(q["ring"]) + [q["ring"][0]])
        for k in range(int(R.length / .25) + 1):
            p = R.interpolate(k * .25)
            if lot.buffer(.05).contains(p):
                pts.append((p.x, p.y))
                val.append(q["y_walk"] - BASE)
    pts, val = np.array(pts), np.array(val)
    # the difference at the edge, carried inwards over about 4 m: weighted by inverse distance among the nearest edge points, so that it is met
    # at the points themselves and not averaged away where the walk's cross fall changes
    from scipy.spatial import cKDTree
    Fp = nd.map_coordinates(F, [(pts[:, 1] - y0) / st, (pts[:, 0] - x0) / st], order=1, mode="nearest")
    res = val - Fp
    tree = cKDTree(pts)
    dd, ii = tree.query(np.c_[XX.ravel(), YY.ravel()], k=8)
    w = 1.0 / (dd ** 2 + .03 ** 2)
    corr = (w * res[ii]).sum(1) / w.sum(1)
    t = np.clip(1 - dd[:, 0] / 4.0, 0, 1)
    corr = (corr * t * t * (3 - 2 * t)).reshape(F.shape)
    F = F + corr
    return dict(x0=x0, y0=y0, step=st, nx=len(xs), ny=len(ys), arcade=za, z=np.round(F, 3).tolist()), (pts, val)


def grid_slabs(region, size, origin=(0.0, 0.0), angle=0.0):
    """the region cut into a square grid: full cells as (i, j), cut ones as polygons (model frame)"""
    from shapely import affinity
    R = affinity.rotate(affinity.translate(region, -origin[0], -origin[1]), -angle, origin=(0, 0))
    x0, y0, x1, y1 = R.bounds
    full, cut = [], []
    prep = shapely.prepared.prep(R)
    for i in range(math.floor(x0 / size), math.ceil(x1 / size)):
        for j in range(math.floor(y0 / size), math.ceil(y1 / size)):
            c = shapely.box(i * size, j * size, (i + 1) * size, (j + 1) * size)
            if prep.contains(c):
                full.append([i, j])
            elif prep.intersects(c):
                g = R.intersection(c)
                for q in (g.geoms if hasattr(g, "geoms") else [g]):
                    if q.geom_type == "Polygon" and q.area > .004:
                        q = affinity.translate(affinity.rotate(q, angle, origin=(0, 0)), origin[0], origin[1])
                        cut.append([round(v, 3) for p in list(q.exterior.coords)[:-1] for v in p])
    return dict(size=size, origin=list(origin), angle=angle, full=full, cut=cut)


def bed_mesh(g, step=.5, edge=.3):
    """a bed as triangles over a grid inside it and points along its edge: [x, y, distance to the edge] and index triples"""
    pts = []
    for ring in [g.exterior, *g.interiors]:
        L = ring.length
        for k in range(max(3, int(L / edge))):
            p = ring.interpolate(k * L / max(3, int(L / edge)))
            pts.append((p.x, p.y))
    x0, y0, x1, y1 = g.bounds
    inner = g.buffer(-edge * .7)
    pin = shapely.prepared.prep(inner)
    for x in np.arange(math.floor(x0 / step) * step, x1, step):
        for y in np.arange(math.floor(y0 / step) * step, y1, step):
            if pin.contains(Point(x, y)):
                pts.append((x, y))
    if len(pts) < 3:
        return None
    T = shapely.delaunay_triangles(shapely.MultiPoint(pts))
    pg = shapely.prepared.prep(g.buffer(.01))
    idx = {p: k for k, p in enumerate(pts)}
    tris = []
    for t in T.geoms:
        c = list(t.exterior.coords)[:3]
        if pg.contains(t.centroid) and t.area > 1e-4:
            tris.append([idx[(q[0], q[1])] for q in c])
    b = g.boundary
    V = [[round(x, 3), round(y, 3), round(b.distance(Point(x, y)), 3)] for x, y in pts]
    return dict(v=V, t=tris)


def wells():
    """GROUND's tree wells that reach into the ring (frozen in engine/export/fine/tree_wells.json): model frame, 1 cm round each, which stays theirs"""
    w = json.loads((SCR / "scratch/ground/pyramid_wells.json").read_text())["wells"]
    return [dict(ring=[to_m(x, z) for x, z in q["ring"]], y_walk=q["y_walk"], y_soil=q["y_soil"]) for q in w]


def zones(lot, paths, area):
    """plaza, the park's paving and its beds, round GROUND's tree wells"""
    holes = unary_union([Polygon(q["ring"]).buffer(0).buffer(.01, join_style="mitre") for q in wells()])
    park = Polygon(area[261988292]).buffer(0)
    zone = lot.intersection(unary_union([park, shapely.box(33.0, 23.4, 60, 90), shapely.box(-40, 68.0, 60, 90)]))
    annex, lobby = shapely.box(*ANNEX), shapely.box(-LOBBY, -LOBBY, LOBBY, LOBBY)
    basin, stage = Polygon(area[1316030016]), Polygon(area[1316030008])
    plaza = lot.difference(zone).difference(lobby).difference(annex).difference(holes)
    ways = []
    for p in paths:
        q = p["line"]
        (ax, ay), (bx, by) = q[0], q[1]
        L = math.hypot(bx - ax, by - ay) or 1
        q = [(ax - (bx - ax) / L * .8, ay - (by - ay) / L * .8)] + q[1:]
        (ax, ay), (bx, by) = q[-1], q[-2]
        L = math.hypot(bx - ax, by - ay) or 1
        q = q[:-1] + [(ax - (bx - ax) / L * .8, ay - (by - ay) / L * .8)]
        ways.append(LineString(q).buffer(p["w"] / 2, cap_style="flat", join_style="mitre"))
    paved = unary_union(ways + [Polygon(area[1316030011]), Polygon(area[1316030022]), shapely.box(-5.4, 63.0, 4.8, 69.5)])
    paved = paved.intersection(zone).difference(annex).difference(basin).difference(stage).difference(holes)
    beds = zone.difference(paved).difference(annex).difference(basin).difference(stage).difference(holes)
    keep = []
    for g in (beds.geoms if hasattr(beds, "geoms") else [beds]):
        if g.area < 1.5:
            paved = paved.union(g)
        else:
            keep.append(g.buffer(0))
    curbs = []
    from shapely.geometry.polygon import orient
    for g in keep:
        c = g.difference(g.buffer(-.15, join_style="mitre"))
        for q in (c.geoms if hasattr(c, "geoms") else [c]):
            if q.geom_type == "Polygon" and q.area > .01:
                q = orient(q.simplify(.01), 1.0)
                curbs.append([[[round(v, 3) for v in p] for p in list(r.coords)[:-1]] for r in [q.exterior, *q.interiors]])
    ring = Polygon(area[1316030011]).intersection(paved)
    rest = paved.difference(Polygon(area[1316030011]))
    fc = basin.centroid
    benches, lamps = furniture(unary_union(keep), paved)
    return dict(plaza=grid_slabs(plaza, PLAZA_SLAB), park=grid_slabs(rest, PARK_SLAB),
                ring=grid_slabs(ring, PARK_SLAB, (fc.x, fc.y), 45.0), beds=[bed_mesh(g) for g in keep], curbs=curbs,
                benches=benches, lamps=lamps,
                areas=dict(plaza=round(plaza.area), paved=round(paved.area), beds=round(sum(g.area for g in keep))))


SEATS = [(-30.9 + k * 5.0 + (1.2 if row else 0), yy, None) for row, yy in enumerate((59.0, 63.6)) for k in range(5)] + \
        [(-24.0, 43.9, 0), (-14.0, 43.9, 0), (-24.0, 39.9, 0), (6.0, 39.9, 0), (21.3, 51.0, 0), (25.2, 38.6, 0)]   # None: stays as drawn
LANTERNS = [(-33.0, 40.0), (-20.0, 40.1), (-6.0, 40.1), (12.8, 44.4), (29.8, 44.4), (24.3, 62.8), (4.6, 64.9), (-3.6, 50.0), (-30.4, 33.6),
            (-12.5, 31.0), (13.0, 31.2)]


def furniture(beds, paved):
    """benches on the paving with their backs to a bed (0.45 m off its edge, along it), lanterns in the bed 0.35 m behind the path's edge"""
    edge = beds.boundary.intersection(paved.buffer(.05))
    benches = []
    for x, y, a in SEATS:
        if a is None:
            benches.append([x, y, 0.0])
            continue
        p = Point(x, y)
        q = shapely.ops.nearest_points(edge, p)[0]
        d = edge.project(q) if edge.geom_type == "LineString" else None
        seg = min((LineString(g.coords[i:i + 2]) for g in getattr(edge, "geoms", [edge]) if g.geom_type == "LineString"
                   for i in range(len(g.coords) - 1)), key=lambda l: l.distance(q))
        (ax, ay), (bx, by) = seg.coords
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L
        for sg in (1, -1):                                 # the side of the edge that is paving
            cx, cy = q.x - uy * .45 * sg, q.y + ux * .45 * sg
            if paved.contains(Point(cx, cy)):
                break
        fp = shapely.affinity.rotate(shapely.box(cx - .92, cy - .3, cx + .92, cy + .3), math.degrees(math.atan2(uy, ux)), origin=(cx, cy))
        if fp.intersection(beds).area < .01:
            benches.append([round(cx, 3), round(cy, 3), round(math.atan2(uy, ux), 4)])
        else:
            print("bench left out, no room by", (x, y))
    lamps = []
    for x, y in LANTERNS:
        p = Point(x, y)
        if not beds.buffer(-.2).contains(p) and paved.contains(p):
            lamps.append([x, y])
            continue
        q = shapely.ops.nearest_points(paved.boundary.intersection(beds.buffer(.05)), p)[0]
        v = np.array([x - q.x, y - q.y])
        n = np.linalg.norm(v)
        v = v / n if n > 1e-6 else np.array([0.0, 1.0])
        c_ = (q.x + v[0] * .35, q.y + v[1] * .35)
        if not beds.contains(Point(c_)):
            c_ = (q.x - v[0] * .35, q.y - v[1] * .35)
        lamps.append([round(c_[0], 3), round(c_[1], 3)])
    return benches, lamps


def main():
    o = json.loads((SCR / "work/landmarks/pyr/outline.json").read_text())
    lot = Polygon(o["model"])
    paths, fences, steps, area = osm()
    tr = json.loads((SCR / "work/items/trees/grove_trunks.json").read_text())["trunks"]
    trunks = [[*map(lambda v: round(v, 3), to_m(t["x"], t["z"])), t["d"]] for t in tr]
    hz, (ep, ev) = heights(lot)
    zs = zones(lot, paths, area)
    out = dict(what=__doc__.split("\n")[0], lot=o["model"], zones=zs, wells=wells(), paths=paths, fences=fences, steps=steps,
               fountain=area[1316030016], fountain_ring=area[1316030011], seating=area[1316030022], stage=area[1316030008],
               planters=[area[1443168340], area[1443168341]], park=area[261988292], annex=ANNEX, trunks=trunks, heights=hz)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{OUT.name}: {OUT.stat().st_size / 1e3:.0f} kB; {len(paths)} paths, {len(fences)} fences, {len(steps)} steps, {len(trunks)} trunks; "
          f"arcade floor {hz['arcade']:+.2f}; edge heights {ev.min():+.2f}..{ev.max():+.2f} at {len(ev)} points; areas {zs['areas']}; "
          f"slabs {len(zs['plaza']['full'])}+{len(zs['plaza']['cut'])} / {len(zs['park']['full'])}+{len(zs['park']['cut'])} / {len(zs['ring']['full'])}+{len(zs['ring']['cut'])}, "
          f"{len(zs['beds'])} beds, {sum(len(b['t']) for b in zs['beds'] if b)} bed triangles")
    if "--look" in sys.argv:
        look(out)


def look(d):
    from PIL import Image, ImageDraw
    S = 8
    x0, y0 = -42, -36
    img = Image.new("RGB", (int(88 * S), int(112 * S)), "white")
    dr = ImageDraw.Draw(img)
    P = lambda X, Y: ((X - x0) * S, (76 - Y) * S)
    hz = d["heights"]
    Z = np.array(hz["z"])
    lo, hi = Z.min(), Z.max()
    im = ((Z - lo) / (hi - lo) * 200 + 40).astype(np.uint8)[::-1]
    hm = Image.fromarray(im).resize((int(hz["nx"] * hz["step"] * S), int(hz["ny"] * hz["step"] * S)))
    img.paste(Image.merge("RGB", (hm, hm, hm)), (int((hz["x0"] - x0) * S), int((76 - (hz["y0"] + hz["ny"] * hz["step"])) * S)))
    dr.line([P(*p) for p in d["lot"]], fill=(0, 200, 255), width=3)
    for p in d["paths"]:
        g = LineString(p["line"]).buffer(p["w"] / 2, cap_style="flat")
        for q in (g.geoms if hasattr(g, "geoms") else [g]):
            dr.polygon([P(*v) for v in q.exterior.coords], outline=(180, 120, 60))
    for k in ("fountain", "fountain_ring", "seating", "stage"):
        dr.polygon([P(*v) for v in d[k]], outline=(0, 0, 255))
    for q in d["planters"]:
        dr.polygon([P(*v) for v in q], outline=(0, 140, 0))
    for f in d["fences"]:
        dr.line([P(*v) for v in f], fill=(0, 0, 0), width=2)
    for st in d["steps"]:
        dr.line([P(*v) for v in st], fill=(255, 0, 255), width=3)
    a = d["annex"]
    dr.rectangle([P(a[0], a[3]), P(a[2], a[1])], outline=(255, 0, 0), width=2)
    dr.rectangle([P(-TOWER, TOWER), P(TOWER, -TOWER)], outline=(255, 0, 0), width=2)
    for X, Y, dd in d["trunks"]:
        r = dd / 2 * S
        dr.ellipse([P(X, Y)[0] - r, P(X, Y)[1] - r, P(X, Y)[0] + r, P(X, Y)[1] + r], fill=(120, 50, 20))
    f = SCR / "work/landmarks/pyr/site.png"
    img.save(f)
    print(f, f"heights {lo:+.2f}..{hi:+.2f}")


if __name__ == "__main__":
    main()
