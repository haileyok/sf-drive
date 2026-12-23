"""Alcatraz, for the far land: the island at its true shape (island_terrain.py, the USGS 1 m model) with its scrub, cliffs and paths, the
cellhouse on the top with its roof lights, the lighthouse beside it, the water tower, the barracks on the dock (Building 64), the industries' long
houses on the north-west shore, the powerhouse and its stack, the ruins of the warden's house and the officers' club, the ferry pier.

  island_terrain.py alcatraz -950 5150 -350 5650 first, then  tools/b4.sh alcatraz.py [--look 0,2] [--fast] [--count]
Outlines and names from OpenStreetMap (far/far_osm.json); heights from OSM where it has them (the lighthouse 26 m, the New Industries 9 m),
else from photographs: the cellhouse 14 m with a lantern roof, the administration block 11 m, Building 64 four storeys (15 m), the water
tower 28 m, the stack 24 m. Pale buff paint, weathered; the ruins roofless. Lamps on the dock and the paths, the lighthouse's light."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP, LineString as SL, Point as SPt
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

FAR = SCRATCH / "work/landmarks/far"
OSM = [q for q in json.loads((FAR / "far_osm.json").read_text())["alcatraz"]]
T = np.load(FAR / "alcatraz_terrain.npz")
HG, TX0, TZ0, TS = T["h"], float(T["x0"]), float(T["z0"]), float(T["step"])
COAST = max((SP(q["pts"]) for q in OSM if q["tags"].get("natural") == "coastline" and len(q["pts"]) > 3), key=lambda p: p.area)
CX, CZ = COAST.centroid.x, COAST.centroid.y
S = Site("alcatraz", CX, CZ, 0.0, 0.0, "OpenStreetMap, USGS 1 m elevation (island_terrain.py), photographs")
BUFF, TAN, GREY, RUIN = col("#d5cdb9"), col("#c9bc9c"), col("#b4ad9f"), col("#a88f78")
GROUND = lambda: plain("alcatraz_ground", "#ffffff", .92, 0)
LENS = lambda: plain("alcatraz_lens_glow", "#fff6e0", .1, 0, "#fff3d0", 20.0)
LAMPH = lambda: plain("alcatraz_lamp_glow", "#ffe7c0", .3, 0, "#ffd9a0", 6.0)
HALL = Lobby("alcatraz_rooms_windows", (8.0, 5.0, 6.0), ("white", "granite"), .9, .5)
H = {"Main Prison": 14.0, "Administration Block": 11.0, "Dining Hall": 9.5, "Building 64": 15.0, "New Industries Building": 9.0, "Model Industries Building": 8.0,
     "Powerhouse": 8.0, "Quartermaster": 9.0, "Post Exchange & Officers' Club": 6.5, "Warden's House": 8.5, "Sally Port": 7.0, "Electric Shop": 5.0,
     "Former Military Chapel": 8.0, "Morgue": 3.2, "Restrooms": 3.2, "Guard Gallery": 12.0, "Cistern": 2.4}


def M2(p):
    return (-(p[0] - CX), -(p[1] - CZ))


def hw(x, z):
    """the island's height at world x, z (bilinear on the grid; the nearest land where it is sea)"""
    fx, fz = (x - TX0) / TS, (z - TZ0) / TS
    i, k = int(np.clip(np.floor(fx), 0, HG.shape[1] - 2)), int(np.clip(np.floor(fz), 0, HG.shape[0] - 2))
    q = HG[k:k + 2, i:i + 2]
    if not np.isfinite(q).all():
        v = q[np.isfinite(q)]
        return float(v.mean()) if len(v) else 0.0
    a, b = fx - i, fz - k
    return float(q[0, 0] * (1 - a) * (1 - b) + q[0, 1] * a * (1 - b) + q[1, 0] * (1 - a) * b + q[1, 1] * a * b)


def terrain(B, paved):
    """the grid as quads, tinted by what lies there: paving, cliffs (steep), scrub; a skirt into the sea round its edge"""
    nz, nx = HG.shape
    ok = np.isfinite(HG)
    gz, gx = np.gradient(np.where(ok, HG, 0.0), TS)
    slope = np.hypot(gx, gz)
    rng = random.Random(5)
    P = lambda i, k: (*M2((TX0 + i * TS, TZ0 + k * TS)), float(HG[k, i]))
    for k in range(nz - 1):
        for i in range(nx - 1):
            if not ok[k:k + 2, i:i + 2].all():
                continue
            x, z = TX0 + (i + .5) * TS, TZ0 + (k + .5) * TS
            s = slope[k:k + 2, i:i + 2].mean()
            if paved.contains(SPt(x, z)):
                t = raw("#77736a")
            elif s > .9:
                t = raw(rng.choice(("#6e665a", "#7a7062", "#5f594f")))
            else:
                t = raw(rng.choice(("#5b5f3c", "#666141", "#545a38", "#6f6748", "#5e5a40")))
            with B.paint(t, .04):
                B.raw([P(i, k), P(i + 1, k), P(i + 1, k + 1), P(i, k + 1)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GROUND())
    q = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]          # cells that have their quad
    has = lambda i, k: 0 <= k < nz - 1 and 0 <= i < nx - 1 and q[k, i]
    with B.paint(raw("#5f594f"), .05):                              # the rocks into the water: a skirt under each edge of the ground that has no quad beyond
        for k in range(nz - 1):
            for i in range(nx - 1):
                if not q[k, i]:
                    continue
                c = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                for e, (di, dk) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
                    if has(i + di, k + dk):
                        continue
                    a_, b_ = P(*c[e]), P(*c[(e + 1) % 4])
                    o = (-di * TS * .6, -dk * TS * .6)                  # outwards, in the model (x and z both turn round)
                    B.raw([b_, a_, (a_[0] + o[0], a_[1] + o[1], -2.0), (b_[0] + o[0], b_[1] + o[1], -2.0)], [[0, 1, 2, 3]],
                          [[(0, 0), (1, 0), (1, 1), (0, 1)]], GROUND())


def walls(B, ring, z0, z1, front):
    r = list(orient(SP(ring), 1).exterior.coords)[:-1]
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        if math.hypot(b[0] - a[0], b[1] - a[1]) > .3:
            front(Wall(B, a, b), z0, z1)
    return r


def house(B, q):
    t = q["tags"]
    nm = t.get("name", "")
    ring = [M2(p) for p in q["pts"][:-1]] if q["pts"][0] == q["pts"][-1] else [M2(p) for p in q["pts"]]
    if len(ring) < 3 or SP(ring).area < 4:
        return
    hs = [hw(*p) for p in q["pts"]]
    lo = min(hs) - 1.5
    # on the top the cellhouse stands on the highest ground under it (the model has the ground under it filled in lower); down the slopes a
    # house's storeys count from its foot
    mid = max(hs) if nm in ("Main Prison", "Administration Block", "Dining Hall") else min(hs) if nm in ("Building 64", "New Industries Building",
                                                                                                        "Model Industries Building", "Powerhouse") else float(np.median(hs))
    ruin = t.get("building") == "ruins"
    kind = t.get("man_made", "")
    if kind in ("lighthouse", "water_tower", "chimney", "tower") or nm == "Guard Tower":
        return
    h = H.get(nm) or float(str(t.get("height", "0")).split()[0] or 0) or (2.4 if kind == "reservoir_covered" else 4.2)
    top = mid + h
    tint = {"Building 64": TAN, "New Industries Building": GREY, "Model Industries Building": GREY, "Powerhouse": GREY}.get(nm, RUIN if ruin else BUFF)
    big = SP(ring).area > 300

    def front(w, z0, z1):
        if w.L > 3 and z1 - z0 > 4.5 and kind != "reservoir_covered" and SP(ring).area > 120:
            storey = 3.6 if nm in ("Building 64", "Quartermaster") else 4.6 if nm != "Main Prison" else 4.4
            win = (1.2, 2.0) if nm != "Main Prison" else (1.5, 3.4)
            stone(B, w, 0, w.L, z0, z1, bay=3.2 if big else 2.8, storey=storey, win=win, tint=tint, base=.6, cornice=not ruin, deep=.25, hall=HALL)
        else:
            with B.paint(tint, .03):
                w.rect(0, w.L, z0, z1, M.smooth, 0.0)
        if ruin:                                                    # the shell's inside, and the top of its walls
            with B.paint(tuple(c * .8 for c in tint), .05):
                Wall(B, w.b, w.a).rect(0, w.L, z0, z1, M.smooth, .3)
                w.slab(0, w.L, z1 - .02, z1, -.3, 0.0, M.smooth, "T")
    r = walls(B, ring, lo, top, front)
    if ruin:
        return
    if t.get("roof:shape") == "gabled":
        P = SP(r).minimum_rotated_rectangle
        c = list(orient(P, 1).exterior.coords)[:4]
        e1, e2 = (c[1][0] - c[0][0], c[1][1] - c[0][1]), (c[2][0] - c[1][0], c[2][1] - c[1][1])
        if math.hypot(*e1) < math.hypot(*e2):
            c = c[1:] + c[:1]
        m0, m1 = ((c[0][0] + c[3][0]) / 2, (c[0][1] + c[3][1]) / 2), ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2)
        rz = top + 3.0
        with B.paint(raw("#5b5650"), .03):
            B.raw([(*c[0], top), (*c[1], top), (*m1, rz), (*m0, rz)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.roof)
            B.raw([(*c[2], top), (*c[3], top), (*m0, rz), (*m1, rz)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.roof)
        with B.paint(tint, .03):
            B.raw([(*c[3], top), (*c[0], top), (*m0, rz)], [[0, 1, 2]], [[(0, 0), (1, 0), (.5, 1)]], M.smooth)
            B.raw([(*c[1], top), (*c[2], top), (*m1, rz)], [[0, 1, 2]], [[(0, 0), (1, 0), (.5, 1)]], M.smooth)
        return
    roof(B, r, top, parapet=.8 if big else .4, tint=tint, plant=False)
    if nm == "Main Prison":                                         # the lantern roofs over the cell blocks: glazed ridges
        P = SP(r).minimum_rotated_rectangle
        c = list(P.exterior.coords)[:4]
        e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
        e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
        u, v = (e1, e2) if math.hypot(*e1) > math.hypot(*e2) else (e2, e1)
        L, W = math.hypot(*u), math.hypot(*v)
        ang = math.degrees(math.atan2(u[1], u[0]))
        ctr = SP(r).centroid
        with B.put(ctr.x, ctr.y, ang):
            for y in (-W * .22, W * .22):
                with B.paint(BUFF, .02):
                    B.box((0, y, top + 1.0), (L * .78, 4.2, 2.0), M.smooth, faces="xXyYZ")
                with B.paint((1, 1, 1), 0):
                    for s in (-1, 1):
                        w = Wall(B, (L * .37, y + s * 2.12), (-L * .37, y + s * 2.12)) if s > 0 else Wall(B, (-L * .37, y + s * 2.12), (L * .37, y + s * 2.12))
                        HALL.pane(B, w, .2, L * .74 - .2, top + .6, top + 1.7, .0, (int(top), 3), L * .37, top + .6)


def lighthouse(B, q):
    c = SP(q["pts"]).centroid
    x, y = M2((c.x, c.y))
    z = hw(c.x, c.y) - 1.0
    with B.paint(col("#e6e2d8"), .02):
        B.lathe([(2.6, z), (2.5, z + 1.5), (1.75, z + 20.5)], M.smooth, 8, (x, y, 0), cap1=False, phase=22.5)
        B.lathe([(1.7, z + 20.5), (2.5, z + 20.6), (2.5, z + 21.0), (1.4, z + 21.0)], M.smooth, 8, (x, y, 0), phase=22.5)
    with B.paint(raw("#1c1d1e"), 0):
        B.lathe([(1.3, z + 21.0), (1.3, z + 21.4)], M.metal, 10, (x, y, 0))
        B.lathe([(1.35, z + 24.0), (1.45, z + 24.1), (.9, z + 25.0), (.15, z + 25.6), (.01, z + 26.0)], M.metal, 10, (x, y, 0))
    with B.paint((1, 1, 1), 0):
        B.lathe([(1.25, z + 21.4), (1.25, z + 24.0)], LENS(), 10, (x, y, 0))


def water_tower(B, q):
    c = SP(q["pts"]).centroid
    x, y = M2((c.x, c.y))
    z = hw(c.x, c.y) - .5
    R = 6.0
    with B.paint(col("#c7c0b2"), .05):
        for k in range(8):
            a = 2 * math.pi * k / 8
            B.tube([(x + 5.2 * math.cos(a), y + 5.2 * math.sin(a), z), (x + 4.8 * math.cos(a), y + 4.8 * math.sin(a), z + 17.2)], .28, M.metal, seg=6)
        for zz in (z + 6.0, z + 11.5):
            pts = [(x + 5.05 * math.cos(2 * math.pi * k / 8), y + 5.05 * math.sin(2 * math.pi * k / 8), zz) for k in range(9)]
            B.tube(pts, .1, M.metal, seg=4)
        B.lathe([(.01, z + 17.0), (R - 1.2, z + 17.0), (R, z + 18.2), (R, z + 25.0), (R - .3, z + 25.2), (1.0, z + 27.4), (.01, z + 27.6)], M.metal, 20, (x, y, 0))


def stack(B, q):
    c = SP(q["pts"]).centroid
    x, y = M2((c.x, c.y))
    z = hw(c.x, c.y) - 1.0
    with B.paint(col("#a99f8f"), .04):
        B.lathe([(1.7, z), (1.45, z + 24.0), (1.6, z + 24.3), (1.6, z + 25.0), (1.2, z + 25.0)], M.smooth, 10, (x, y, 0))


def guard_tower(B, q):
    c = SP(q["pts"]).centroid
    x, y = M2((c.x, c.y))
    z = hw(c.x, c.y)
    with B.paint(col("#b9b1a1"), .04):
        for dx, dy in ((-1.6, -1.6), (1.6, -1.6), (1.6, 1.6), (-1.6, 1.6)):
            B.box((x + dx, y + dy, z + 4.5), (.35, .35, 9.0), M.smooth, faces="xXyY")
        B.box((x, y, z + 10.3), (4.0, 4.0, 2.6), M.smooth, faces="xXyYzZ")
        B.box((x, y, z + 11.85), (4.6, 4.6, .3), M.smooth, faces="xXyYzZ")


def pier(B, q):
    t = q["tags"]
    if q["pts"][0] != q["pts"][-1] or len(q["pts"]) < 4:
        return
    ring = [M2(p) for p in q["pts"][:-1]]
    with B.paint(col("#a9a399"), .03):
        r = walls(B, ring, -2.0, 2.6, lambda w, z0, z1: w.rect(0, w.L, z0, z1, M.smooth, 0.0))
        B.flat([r], 2.6, M.smooth)


def lamps(B, paths):
    """lamp posts every 30 m along the roads, on the pier"""
    for ln in paths:
        L = ln.length
        for s in np.arange(10.0, L, 30.0):
            p = ln.interpolate(s)
            x, y = M2((p.x, p.y))
            z = hw(p.x, p.y)
            with B.paint(raw("#3a3a38"), 0):
                B.box((x, y, z + 2.0), (.14, .14, 4.0), M.metal, faces="xXyY")
            with B.paint((1, 1, 1), 0):
                B.box((x, y, z + 4.1), (.35, .35, .25), LAMPH(), faces="xXyYz")


def build(B):
    roads = [SL(q["pts"]) for q in OSM if q["tags"].get("highway") in ("service", "pedestrian", "footway", "steps", "track") and len(q["pts"]) > 1
             and q["pts"][0] != q["pts"][-1]]
    blds = [SP(q["pts"]) for q in OSM if ("building" in q["tags"] or "man_made" in q["tags"]) and q["pts"][0] == q["pts"][-1] and len(q["pts"]) > 3]
    paved = unary_union([r.buffer(2.0) for r in roads] + [b.buffer(2.5) for b in blds]
                        + [SP(q["pts"]) for q in OSM if q["tags"].get("name") == "Parade Ground" and len(q["pts"]) > 3])
    terrain(B, paved)
    for q in OSM:
        t = q["tags"]
        mm, nm = t.get("man_made", ""), t.get("name", "")
        if mm == "lighthouse":
            lighthouse(B, q)
        elif mm == "water_tower":
            water_tower(B, q)
        elif mm == "chimney":
            stack(B, q)
        elif nm == "Guard Tower":
            guard_tower(B, q)
        elif mm == "pier":
            pier(B, q)
        elif "building" in t or "building:part" in t or mm == "reservoir_covered":
            house(B, q)
    lamps(B, [r for r in roads if r.length > 25 and r.length < 400][:12])


def far(B):
    build(B)


def eye(x, z, h, tx, tz, th, fov, night=0):
    return ((-(x - CX), -(z - CZ), h), (-(tx - CX), -(tz - CZ), th), fov, night)


# from the city's shore at Aquatic Park, two kilometres off; from the ferry coming in; from the west; at night from the shore
EYES = [eye(CX + 350, CZ - 1900, 4.0, CX, CZ, 20.0, 12), eye(CX + 260, CZ - 300, 2.0, CX - 40, CZ + 40, 25.0, 50), eye(CX - 600, CZ - 150, 3.0, CX, CZ, 22.0, 30),
        eye(CX + 350, CZ - 1900, 4.0, CX, CZ, 20.0, 12, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=False, fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, [(-40, 15, 900, (0, 0, 20), 45)], footprint=None, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=600)
