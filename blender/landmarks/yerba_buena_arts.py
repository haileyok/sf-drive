"""Yerba Buena Center for the Arts: the theatre at Howard and Third, a stack of pale aluminium boxes round its fly tower with glass where its
lobby looks onto the gardens; the galleries along Mission, long and low under ribbed metal, glazed towards the gardens.

  tools/b4.sh yerba_buena_arts.py [--look 0,2] [--fast] [--count]
Outlines and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the theatre's steps at 6.0, 12.5 and 17.5 m above the pavement, its fly
tower at 26.5 m; the galleries at 7.3 and 11.8 m with a lantern at 19.3 m. No names on them."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry.polygon import orient

TH, GA = block("yerba_buena_arts"), block("yerba_buena_galleries")
_w = [(TH, 2679.0), (GA, 4034.0)]
CX = sum(b.cx * a for b, a in _w) / sum(a for _, a in _w)
CZ = sum(b.cz * a for b, a in _w) / sum(a for _, a in _w)
BASE = min(b.base for b, _ in _w)
S = Site("yerba_buena_arts", CX, CZ, 0.0, BASE, "OpenStreetMap outlines, lidar 2023 (blocks_survey.py)")
PT = layered(TH, names=["base", "hall", "stage", "fly"])
PG = layered(GA, names=["galleries", "upper", "lantern"])
HALL = Lobby("ybca_rooms_windows", (12.0, 6.0, 12.0), ("white", "foyer"), .9, .5)
ALU, DARK_ALU, RIB = col("#cdd0d1"), col("#9ea3a6"), col("#b8bcbd")
GARDENS_T = (-math.sqrt(.5), math.sqrt(.5))     # the theatre looks north-west onto the gardens
GARDENS_G = (math.sqrt(.5), -math.sqrt(.5))     # the galleries south-east


def off(b):
    return (-(b.cx - CX), -(b.cz - CZ), b.base - BASE)


def faces(w, d):
    fx, fz = facing(w)
    return fx * d[0] + fz * d[1] > .6


def coping(B, w, z1, tint):
    with B.paint(tint, .02):
        w.slab(-.02, w.L + .02, z1 - .5, z1 + .3, 0.0, .25, M.alu, "FTBLR")


def front_t(B, kind, w, z0, z1, street):
    L = w.L
    if L < .4:
        return
    g = TH.ground((w.a + w.t * (L / 2)).to_tuple()) if hasattr(w.a, "to_tuple") else 0.0
    if street and faces(w, GARDENS_T) and L > 3:
        n = max(1, round(L / 1.8))
        glass_wall(B, w, HALL, 0, L, z0, min(z1 - .6, g + 11.0), n, M.alu, ALU, doors={j for j in range(1, n - 1) if j % 6 == 3}, rails=(g + 3.4, g + 7.2),
                   key=int(L * 3), bar=.07, deep=.2, L=L, fine=B.fine)
        if z1 - .6 > g + 11.0:
            panels(B, w, 0, L, g + 11.0, z1 - .6, du=1.5, dz=1.5, tint=ALU)
    elif street and L > 8:
        store(B, w, 0, L, z0, g + 5.0, bay=6.0, tint=DARK_ALU, canopy=False)
        panels(B, w, 0, L, g + 5.0, z1 - .6, du=1.5, dz=1.5, tint=ALU)
    else:
        rib = ((z1 - 4.2, z1 - 2.6),) if kind == "hall" and L > 10 else ()
        panels(B, w, 0, L, z0, z1 - .6, ribbons=rib, du=1.5, dz=1.5, tint=DARK_ALU if kind == "fly" else ALU)
    coping(B, w, z1, ALU)


def front_g(B, kind, w, z0, z1, street):
    L = w.L
    if L < .4:
        return
    g = 0.0
    if street and faces(w, GARDENS_G) and kind != "lantern":
        n = max(1, round(L / 2.4))
        top = min(z1 - .8, z0 + 8.0)
        glass_wall(B, w, HALL, 0, L, z0, top, n, M.alu, ALU, doors={j for j in range(1, n - 1) if j % 8 == 4}, rails=(z0 + 3.6,), key=int(L * 5), bar=.07,
                   deep=.2, L=L, fine=B.fine)
        if z1 - .8 > top:
            with B.paint(RIB, .02):
                slabs(B, w, 0, L, top, z1 - .8, .5, z1 - .8 - top, M.alu)
        with B.paint(ALU, .01):
            w.slab(-.3, L + .3, z0 + 4.0, z0 + 4.4, 0.0, 3.2, M.alu, "FTBLR")
    elif street and kind != "lantern" and L > 8:
        store(B, w, 0, L, z0, z0 + 4.6, bay=7.0, tint=DARK_ALU, canopy=True)
        with B.paint(RIB, .02):
            slabs(B, w, 0, L, z0 + 4.6, z1 - .8, .5, z1 - .8 - z0 - 4.6, M.alu)
    else:
        with B.paint(RIB, .02):
            slabs(B, w, 0, L, z0, z1 - .8, .5, max(1.0, z1 - .8 - z0), M.alu)
    coping(B, w, z1, ALU)


def top_t(B, kind, ring, z):
    roof(B, ring, z + .3, parapet=.01, plant=kind == "stage", seed=4, tint=ALU)


def top_g(B, kind, ring, z):
    roof(B, ring, z + .3, parapet=.01, plant=kind == "upper", seed=6, tint=ALU)


def build(B):
    for D, P, f, t in ((TH, PT, front_t, top_t), (GA, PG, front_g, top_g)):
        x, y, z = off(D)
        with B.put(x, y, 0.0, z):
            D.masses(B, P, lambda *a, f=f: f(B, *a), lambda *a, t=t: t(B, *a))


def far(B):
    F = far_mat()
    for D, parts in ((TH, PT), (GA, PG)):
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
    return ((-(x - CX), -(z - CZ), h), (-(tx - CX), -(tz - CZ), th - BASE), fov, night)


# the theatre from Howard and Third; the gardens' side of both; the galleries from Mission
EYES = [eye(1340.0, 700.0, 1.7, 1290.0, 763.0, 22.0, 62), eye(1240.0, 740.0, 1.7, 1270.0, 790.0, 18.0, 70), eye(1190.0, 880.0, 1.7, 1224.0, 820.0, 16.0, 62)]
V = [(-40, 25, 220, (0, 0, 12), 50), (140, 25, 220, (0, 0, 12), 50)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), round(z, 1), k) for parts in (PT, PG) for P, z, k in parts])
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-(x - CX), -(z - CZ)) for x, z in TH.d["ring"]], extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=220)
