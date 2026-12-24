"""Moscone Center North and South: the halls lie under Yerba Buena Gardens; above the ground stand the glass lobby of the north hall on Howard, the
long glass building of the south hall over the street from it, the ballroom behind that one with its round end, and the bridge across Howard.

  tools/b4.sh moscone_north_south.py [--look 0,3] [--fast] [--count]
Outlines and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the north lobby at 18.3 m with its stair houses at 23.8 m; the south
building at 39.3 m, its lower strip towards the gardens at 30.8 m; the ballroom at 24.0, 28.0 and 31.0 m; Howard's pavement at 9.1 to 10.1 m, the
gardens behind at about 14.5 m. Two storeys of lobby glass on Howard, fritted white glass above it under a deep white canopy; white precast panels
with a ribbon of windows on the ballroom, glass round its round end; the bridge glazed between white fins. No name on them."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import LineString, Point, Polygon as SP
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

N, SO, BR = block("moscone_north"), block("moscone_south"), block("moscone_ballroom")
_w = [(N, 1211.0), (SO, 8051.0), (BR, 6739.0)]
CX = sum(b.cx * a for b, a in _w) / sum(a for _, a in _w)
CZ = sum(b.cz * a for b, a in _w) / sum(a for _, a in _w)
BASE = min(b.base for b, _ in _w)
S = Site("moscone_north_south", CX, CZ, 0.0, BASE, "OpenStreetMap outlines, lidar 2023 (blocks_survey.py)")
PN = layered(N, names=["lobby", "stair"])
PS = layered(SO, names=["low", "main"])
PB = layered(BR, names=["hall", "upper", "top"])
HALL = Lobby("moscone_ns_rooms_windows", (12.0, 7.0, 15.0), ("white", "foyer"), .9, .5)
WHITE = col("#e2e1dc")
PANEL = col("#d3cec3")
FRIT = raw("#b9bec0")
HOWARD_N = (math.sqrt(.5), -math.sqrt(.5))       # the north lobby looks south-east onto Howard, the south building north-west
HOWARD_S = (-math.sqrt(.5), math.sqrt(.5))


def off(b):
    return (-(b.cx - CX), -(b.cz - CZ), b.base - BASE)


def faces(w, d):
    fx, fz = facing(w)
    return fx * d[0] + fz * d[1] > .6


def pave(D, w):
    m = w.a + w.t * (w.L / 2)
    return D.ground((m.x, m.y))


def lobby_glass(B, w, z0, top, g, n_every=1.8):
    L = w.L
    n = max(1, round(L / n_every))
    glass_wall(B, w, HALL, 0, L, z0, top, n, M.alu, WHITE, doors={j for j in range(2, n - 2) if j % 7 == 3} if L > 12 else set(),
               rails=(g + 3.0, g + 6.2), key=int(L * 7), bar=.08, deep=.22, L=L, fine=B.fine)


def canopy(B, w, z, out=3.0, t=.7):
    with B.paint(WHITE, .01):
        w.slab(-.4, w.L + .4, z, z + t, 0.0, out, M.smooth, "FTBLR")


def front_n(B, kind, w, z0, z1, street):
    L = w.L
    if L < .5:
        return
    g = pave(N, w)
    if faces(w, HOWARD_N) or (kind == "stair" and faces(w, (0.0, -1.0))):
        lobby_glass(B, w, z0, z1 - 1.0, g) if kind == "lobby" else curtain(B, w, 0, L, z0, z1 - 1.0, mull=1.8, storey=max(3.0, (z1 - 1.0 - z0) / 2), hall=HALL,
                                                                        span=.4, deep=.25, sub=2, tint=WHITE, glass_tint=FRIT)
        canopy(B, w, z1 - 1.0, 3.0 if kind == "lobby" else .8)
    else:
        if street and L > 6 and kind == "lobby":
            lobby_glass(B, w, z0, g + 4.6, g)
            z0 = g + 4.6
        panels(B, w, 0, L, z0, z1 - .6, du=2.4, dz=1.5, tint=WHITE)
        with B.paint(WHITE, .02):
            w.slab(-.02, L + .02, z1 - .6, z1, 0.0, .3, M.alu, "FTBLR")


def front_s(B, kind, w, z0, z1, street):
    L = w.L
    if L < .5:
        return
    g = pave(SO, w)
    top = z1 - 1.2
    if street and faces(w, HOWARD_S):
        lobby_glass(B, w, z0, g + 9.0, g)
        with B.paint(WHITE, .01):
            w.slab(-.2, L + .2, g + 9.0, g + 9.9, 0.0, .9, M.smooth, "FTBLR")
        curtain(B, w, 0, L, g + 9.9, top, mull=1.5, storey=(top - g - 9.9) / max(1, round((top - g - 9.9) / 5.0)), hall=HALL, span=.5, deep=.3, sub=3,
                tint=WHITE, glass_tint=FRIT)
        canopy(B, w, top, 4.5, 1.2)
    elif kind == "low" or (street and abs(facing(w)[0] * HOWARD_S[1] - facing(w)[1] * HOWARD_S[0]) > .6):
        if street and g - z0 < 2.0:
            lobby_glass(B, w, z0, g + 6.0, g)
            z0 = g + 6.0
        curtain(B, w, 0, L, z0, top, mull=1.5, storey=max(3.0, (top - z0) / max(1, round((top - z0) / 5.0))), hall=HALL, span=.5, deep=.28, sub=2,
                tint=WHITE, glass_tint=raw("#59626a"))
        canopy(B, w, top, 1.6, 1.2)
    else:
        rib = ((top - 6.0, top - 3.2),) if top - z0 > 8 else ()
        panels(B, w, 0, L, z0, top, ribbons=rib, du=3.0, dz=1.5, tint=PANEL)
        canopy(B, w, top, .6, 1.2)


def front_b(B, kind, w, z0, z1, street):
    L = w.L
    if L < .3:
        return
    g = pave(BR, w)
    top = z1 - .8
    if L < 5.0 and kind == "hall":                      # the round end: glass all the way up
        curtain(B, w, 0, L, z0, top, mull=L, storey=max(3.0, (top - z0) / max(1, round((top - z0) / 4.5))), hall=HALL, span=.5, deep=.25, sub=2,
                tint=WHITE, glass_tint=raw("#59626a"))
    elif street and L > 14 and g - z0 < 1.5 and faces(w, (math.sqrt(.5), -math.sqrt(.5))):
        docks(B, w, 0, L, z0, min(top, g + 6.0), tint=PANEL)
        if top > g + 6.5:
            panels(B, w, 0, L, g + 6.0, top, du=3.0, dz=1.5, tint=PANEL)
    else:
        rib = ((top - 4.6, top - 2.0),) if top - z0 > 7 else ()
        panels(B, w, 0, L, z0, top, ribbons=rib, du=3.0, dz=1.5, tint=PANEL if kind == "hall" else WHITE)
    with B.paint(WHITE, .02):
        w.slab(-.02, L + .02, top, z1, 0.0, .35, M.alu, "FTBLR")


def top_n(B, kind, ring, z):
    roof(B, ring, z, parapet=1.0, plant=False, seed=5, tint=WHITE)


def top_s(B, kind, ring, z):
    roof(B, ring, z, parapet=.01, plant=kind == "main", seed=7, tint=WHITE)


def top_b(B, kind, ring, z):
    roof(B, ring, z, parapet=.01, plant=kind != "hall", seed=9, tint=WHITE)


def bridge_ends():
    """the bridge across Howard in the model: from the south building's face to the north lobby's, at the middle of where they face each other"""
    n = SP([(x, z) for x, z in N.d["ring"]])
    s = SP([(x, z) for x, z in SO.d["ring"]])
    e = (math.sqrt(.5), math.sqrt(.5))
    vn = [x * e[0] + z * e[1] for x, z in n.exterior.coords]
    vs = [x * e[0] + z * e[1] for x, z in s.exterior.coords]
    v = (max(min(vn), min(vs)) + min(max(vn), max(vs))) / 2
    c = n.centroid
    u = c.x * e[1] - c.y * e[0]
    p0 = (e[0] * v + e[1] * u, e[1] * v - e[0] * u)
    line = LineString([(p0[0] - 200 * e[1], p0[1] + 200 * e[0]), (p0[0] + 200 * e[1], p0[1] - 200 * e[0])])
    gap = line.difference(unary_union([n, s]))
    pieces = [g for g in getattr(gap, "geoms", [gap]) if g.distance(n) < .5 and g.distance(s) < .5]
    a, b = list(pieces[0].coords)[0], list(pieces[0].coords)[-1]
    M2 = lambda q: (-(q[0] - CX), -(q[1] - CZ))
    return M2(a), M2(b), N.ground(N.model([a])[0]) + N.base - BASE


def bridge(B):
    a, b, g = bridge_ends()
    L = math.hypot(b[0] - a[0], b[1] - a[1]) + 1.0
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    W, zf, h = 9.0, g + 6.0, 4.6
    with B.put((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, ang):
        with B.paint(WHITE, .01):
            B.box((0, 0, zf - .6), (L, W, 1.2), M.smooth, faces="yYzZ")
            B.box((0, 0, zf + h + .25), (L, W + .8, .5), M.smooth, faces="yYzZ")
        for w in (Wall(B, (-L / 2, -W / 2), (L / 2, -W / 2)), Wall(B, (L / 2, W / 2), (-L / 2, W / 2))):
            curtain(B, w, 0, L, zf, zf + h, mull=1.8, storey=h, hall=HALL, span=.35, deep=.12, sub=2, tint=WHITE, glass_tint=raw("#59626a"))
            with B.paint(WHITE, .01):
                k = max(2, round(L / 3.6))
                for j in range(k + 1):
                    u = L * j / k
                    w.slab(max(0, u - .12), min(L, u + .12), zf - 1.2, zf + h + .5, 0.0, .45, M.smooth, "FLRT")
            with B.paint((1, 1, 1), 0):
                for j in range(k):
                    u = L * (j + .5) / k
                    w.slab(u - .25, u + .25, zf - 1.25, zf - 1.2, .05, .35, LAMP(), "B")


def build(B):
    for D, P, f, t in ((N, PN, front_n, top_n), (SO, PS, front_s, top_s), (BR, PB, front_b, top_b)):
        x, y, z = off(D)
        with B.put(x, y, 0.0, z):
            D.masses(B, P, lambda *a, f=f: f(B, *a), lambda *a, t=t: t(B, *a))
    bridge(B)


def far(B):
    F = far_mat()
    for D, parts in ((N, PN), (SO, PS), (BR, PB)):
        x, y, z0 = off(D)
        with B.put(x, y, 0.0, z0):
            for P, z, _ in parts:
                r = list(orient(P, 1).exterior.coords)[:-1]
                for i in range(len(r)):
                    a, b = r[i], r[(i + 1) % len(r)]
                    if math.hypot(b[0] - a[0], b[1] - a[1]) > .05:
                        w = Wall(B, a, b)
                        w.rect(0, w.L, -.5, z, F)
                B.flat([r], z, F)


def eye(x, z, h, tx, tz, th, fov, night=0):
    """eyes in world x, z"""
    return ((-(x - CX), -(z - CZ), h), (-(tx - CX), -(tz - CZ), th - BASE), fov, night)


# Howard from Fourth looking north-east between the two; the bridge from under it; the ballroom's round end from the garage's side; above
EYES = [eye(1205.0, 590.0, 1.7, 1330.0, 680.0, 20.0, 65), eye(1300.0, 700.0, 1.7, 1345.0, 645.0, 22.0, 70), eye(1500.0, 690.0, 6.0, 1420.0, 625.0, 22.0, 60),
        eye(1180.0, 470.0, 120.0, 1340.0, 640.0, 15.0, 45), eye(1205.0, 590.0, 1.7, 1330.0, 680.0, 20.0, 65, 1)]
V = [(-40, 25, 300, (0, 0, 12), 50), (140, 25, 300, (0, 0, 12), 50)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), round(z, 1), k) for parts in (PN, PS, PB) for P, z, k in parts])
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    foot = [(-(x - CX), -(z - CZ)) for x, z in SO.d["ring"]]
    publish(S, build, far, V, footprint=foot, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=300)
