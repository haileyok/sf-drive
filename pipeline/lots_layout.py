"""Where the bays of the parking lots are: WORK/lots.json, for whoever paints the lines, parks the cars or sets the wheel stops (docs/ITEMS.md).

  python lots_layout.py [--png picture.png]

A list of lots: {osm, access, bays: [[x, z, heading, width, length, row, taken], ...], gate: [x, z, dx, dz] or null}. x, z: middle of a bay, heading: where the nose of a car that
drove in forwards points (radians, 0 = +z), towards the wheel stop; row: bays with the same number lie side by side; taken: 0..1, a car stands there if this is below the share of
the lot that is full (`full`). gate: where cars come in from the road and the direction they drive.
The bays lie along the aisles that OpenStreetMap knows; a lot without any gets rows along its longest side with aisles between them.
"""
import json
import pickle
import sys

import numpy as np
import shapely

import items_ground
from common import OUT, WORK
from streets_base import masks, rnd

WIDE, LONG, AISLE = 2.6, 5.0, 6.2


def bay(p, h, w=WIDE, l=LONG):
    f, r = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
    return shapely.Polygon([p + r * a * w / 2 + f * b * l / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def along_aisles(lines, free, way):
    """Bays on both sides of the aisles."""
    out, row = [], 0
    for line in lines:
        q = np.array(line.simplify(.5).coords)
        for a, b in zip(q, q[1:]):
            L = np.hypot(*(b - a))
            if L < WIDE * 2:
                continue
            u = (b - a) / L
            for side in (1, -1):
                r = np.array([u[1], -u[0]]) * side
                row += 1
                n = int(L / WIDE)
                for i in range(n):
                    p = a + u * ((L - n * WIDE) / 2 + (i + .5) * WIDE) + r * (AISLE / 2 + LONG / 2)
                    out.append((p, float(np.arctan2(*r)), row))
    return out


def in_rows(g):
    """Bays in rows along the longest side: nose to the edge, then an aisle, then two rows nose to nose, and so on."""
    e = np.array(g.simplify(1.0).exterior.coords)
    d = np.diff(e, axis=0)
    u = d[np.argmax(np.hypot(*d.T))]
    u = u / np.hypot(*u)
    v = np.array([-u[1], u[0]])
    a, b = e @ u, e @ v
    A, D = a.max() - a.min(), b.max() - b.min()
    k = int((D + .3) // (2 * LONG + AISLE))
    rows, rest = [], D - k * (2 * LONG + AISLE)
    single = rest >= LONG + AISLE - .7
    gap = AISLE + (rest / k if k and not single else 0)
    at = b.min()
    for _ in range(k):
        rows += [(at + LONG / 2, -1), (at + LONG + gap + LONG / 2, 1)]
        at += 2 * LONG + gap
    if single or not k and D >= LONG + 4.2:
        rows.append((at + LONG / 2, -1))
    out, n = [], int(A / WIDE)
    for m, (y, s) in enumerate(rows):
        outer = y - b.min() < LONG or b.max() - y < LONG
        for i in range(n):
            x = (A - n * WIDE) / 2 + (i + .5) * WIDE
            if not outer and (x < 5.5 or x > A - 5.5):                                # room to drive round the middle rows
                continue
            out.append((u * (a.min() + x) + v * y, float(np.arctan2(*(v * s))), m))
    return out


def run():
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    drive = [(g, t) for g, t in ways if t.get("highway") == "service" and not t.get("tunnel") and not t.get("bridge")]
    dt = shapely.STRtree([g for g, _ in drive])
    houses = []
    for f in (OUT / "buildings").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for b in json.loads(f.read_text())["buildings"]:
            for p in b["parts"]:
                houses += [q for q in shapely.get_parts(shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + [i * 256, j * 256]).buffer(0)) if q.geom_type == "Polygon"]
    ht = shapely.STRtree(houses)
    green = shapely.STRtree([f[2] for f in pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"] if f[3] in ("grass", "meadow", "ivy", "weeds", "median", "water", "dirt", "rock")])
    stands = []                                                                    # trees and posts
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            if k != "parked_car" and k != "scooter":
                stands += [(r[0] + i * 256, r[2] + j * 256) for r in rows]
    st = shapely.STRtree(shapely.points(stands))
    walls = [shapely.LineString([w["a"], w["b"]]).buffer(.25) for w in pickle.loads((WORK / "ground_drops.pkl").read_bytes())["walls"]]
    wt = shapely.STRtree(walls)                                                    # a car park on two levels has a wall between them
    m, lots, taken = masks(), [], []
    for g, t in areas:
        if t.get("amenity") != "parking" or t.get("parking") in ("underground", "multi-storey", "street_side", "lane", "rooftop") or t.get("building") or t.get("covered") == "yes":
            continue
        for part, g1 in enumerate(shapely.get_parts(g.buffer(0))):
            if g1.area < 120 or g1.geom_type != "Polygon":
                continue
            block = [houses[i].buffer(.5) for i in ht.query(g1, predicate="intersects")] + [green.geometries[i] for i in green.query(g1, predicate="intersects")] + [walls[i] for i in wt.query(g1, predicate="intersects")]
            free = g1.buffer(-.15).difference(shapely.union_all(block)) if block else g1.buffer(-.15)
            if free.area < 100:
                continue
            here = [i for i in dt.query(g1, predicate="intersects")]
            aisles = [q for i in here if drive[i][1].get("service") == "parking_aisle" for q in shapely.get_parts(drive[i][0].intersection(g1)) if q.geom_type == "LineString" and q.length > 6]
            lanes = shapely.union_all([drive[i][0].buffer(2.75, cap_style="flat") for i in here]) if here else shapely.Point(1e9, 1e9).buffer(1)
            parts = [q for q in shapely.get_parts(free) if q.geom_type == "Polygon" and q.area > 90]
            cand = along_aisles(aisles, free, lanes) if aisles else [(p, h, r + 100 * i) for i, q in enumerate(parts) for p, h, r in in_rows(q)]
            shapely.prepare(free)
            shapely.prepare(lanes)
            # cars come in where a drive crosses the edge, or else where the road is nearest
            gate, ring = None, g1.exterior
            cross = [q for i in here for q in shapely.get_parts(drive[i][0].intersection(ring)) if q.geom_type == "Point"]
            pts = [np.array(q.coords[0]) for q in cross] or [np.array(ring.interpolate(s).coords[0]) for s in np.arange(0, ring.length, 2.0)]
            c = m.curb(np.array(pts)[:, 0], np.array(pts)[:, 1])
            if c.max() > -9:
                p = pts[int(np.argmax(c))]
                s = ring.project(shapely.Point(p))
                a, b = np.array(ring.interpolate(max(0, s - .5)).coords[0]), np.array(ring.interpolate(min(ring.length, s + .5)).coords[0])
                inn = np.array([-(b - a)[1], (b - a)[0]]) * (1 if ring.is_ccw else -1) / max(1e-6, np.hypot(*(b - a)))
                gate = (p, inn)
                if not cross:                                                       # nobody parks in the way in
                    lanes = lanes.union(shapely.LineString([p - inn, p + inn * (LONG + 1.5)]).buffer(3.0, cap_style="flat"))
            if cand:                                                                 # not where the ground is something else: a house, water, a lawn
                q = np.array([c[0] for c in cand])
                ok = np.isin(np.array(items_ground.NAMES)[items_ground.code(q)], ["asphalt", "paved", "path"])
                cand = [c for c, o in zip(cand, ok) if o]
            keep, tree = [], []
            for p, h, r in cand:
                q = bay(p, h)
                if not free.covers(q) or lanes.intersects(q.buffer(-.15)) or any(q.intersection(o).area > .4 for o in tree[-60:] + taken_near(taken, q)) or len(st.query(q.buffer(.25), predicate="intersects")):
                    continue
                tree.append(q)
                keep.append((p, h, r))
            taken += tree
            if len(keep) < 3:
                continue
            market = t.get("parking", "surface") == "surface" and 1300 < g.area < 9000 and rnd("mk", t["osm"]) < .035                      # items_sites.markets: tents today, no cars
            full = 0 if market else .30 + .62 * rnd("full", t["osm"], part)
            lots.append(dict(osm=t["osm"], part=part, access=t.get("access", ""), full=round(full, 2), bays=[[round(float(p[0]), 2), round(float(p[1]), 2), round(h, 3), WIDE, LONG, r, round(rnd("car", t["osm"], part, i), 3)] for i, (p, h, r) in enumerate(keep)],
                             gate=[round(float(v), 2) for v in (*gate[0], *gate[1])] if gate else None))
    f = WORK / "lots.json"
    f.with_suffix(".new").write_text(json.dumps(lots, separators=(",", ":")))
    f.with_suffix(".new").replace(f)
    n = sum(len(l["bays"]) for l in lots)
    print(len(lots), "lots", n, "bays,", sum(b[6] < l["full"] for l in lots for b in l["bays"]), "cars; with a gate", sum(l["gate"] is not None for l in lots))
    return lots


GRID = {}


def taken_near(taken, q):
    """Bays of the lots before this one that touch q."""
    while GRID.setdefault("n", 0) < len(taken):
        o = taken[GRID["n"]]
        c = o.centroid
        GRID.setdefault((int(c.x // 8), int(c.y // 8)), []).append(o)
        GRID["n"] += 1
    c = q.centroid
    return [o for i in (-1, 0, 1) for j in (-1, 0, 1) for o in GRID.get((int(c.x // 8) + i, int(c.y // 8) + j), ())]


def picture(lots, name):
    """The twelve largest and some small ones from above."""
    from PIL import Image, ImageDraw

    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    by = {t["osm"]: g for g, t in areas if t.get("amenity") == "parking"}
    L = sorted(lots, key=lambda l: -len(l["bays"]))
    L = L[:6] + L[len(L) // 4:len(L) // 4 + 6] + L[len(L) // 2:len(L) // 2 + 6] + L[-6:]
    S = Image.new("RGB", (6 * 420, 4 * 420), "#777")
    for i, l in enumerate(L):
        g = by[l["osm"]]
        x0, z0, x1, z1 = g.bounds
        k = 400 / max(x1 - x0, z1 - z0)
        f = lambda p: (10 + (p[0] - x0) * k, 410 - (p[1] - z0) * k)  # noqa: E731, B023
        im = Image.new("RGB", (420, 420), "#444")
        d = ImageDraw.Draw(im)
        for q in shapely.get_parts(g):
            d.polygon([f(p) for p in q.exterior.coords], fill="#666")
        for w, t in ways:
            if t.get("highway") == "service" and w.intersects(g):
                d.line([f(p) for p in w.coords], fill="#a83", width=2)
        for b in l["bays"]:
            d.polygon([f(p) for p in bay(np.array(b[:2]), b[2]).exterior.coords], outline="#fff", fill="#36c" if b[6] < l["full"] else None)
        if l["gate"]:
            a = np.array(l["gate"])
            d.line([f(a[:2]), f(a[:2] + a[2:] * 6)], fill="#f33", width=4)
        S.paste(im, ((i % 6) * 420, (i // 6) * 420))
    S.save(name)


if __name__ == "__main__":
    got = run()
    if "--png" in sys.argv:
        picture(got, sys.argv[sys.argv.index("--png") + 1])
