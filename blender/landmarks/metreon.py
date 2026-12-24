"""The Metreon: the four-storey hall of cinemas and shops at Fourth and Mission, its glass side open to Yerba Buena Gardens.

  tools/b4.sh metreon.py [--look 0,3] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the hall at 31.4 m, the block of the big cinemas over its middle at 38.9 m,
the glass corner over Fourth and Mission at 46.4 m; the pavement from 9.6 m (Fourth) to 12.3 m. On Mission and Fourth shop glass under grey
panels with a ribbon of windows, on the garden sides (north-east and south-east) storeys of glass with deep sills; no name on it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry.polygon import orient

D = block("metreon")
S = D.site
PARTS = layered(D, names=["hall", "cinemas", "corner"])
HALL = Lobby("metreon_rooms_windows", (12.0, 6.0, 15.0), ("white", "foyer"), .9, .5)
PANEL = col("#9fa3a5")
DARKP = col("#6f7477")
GARDEN = (math.sqrt(.5), math.sqrt(.5)), (math.sqrt(.5), -math.sqrt(.5))      # north-east and south-east: the gardens


def garden(w):
    fx, fz = facing(w)
    return any(fx * a + fz * b > .55 for a, b in GARDEN)


def front(B, kind, w, z0, z1, street):
    L = w.L
    if kind == "corner":
        curtain(B, w, 0, L, z0, z1 - .6, mull=1.5, storey=z1 - .6 - z0, hall=HALL, span=.6, deep=.25, sub=4, tint=PANEL, glass_tint=raw("#3e4549"))
    elif kind == "hall" and garden(w):
        if street:
            g = z0 + .25
            n = max(1, round(L / 1.6))
            glass_wall(B, w, HALL, 0, L, z0, g + 5.5, n, M.alu, PANEL, doors={j for j in range(1, n - 1) if j % 9 == 4} if L > 9 else set(), rails=(g + 3.0,), key=int(L * 5),
                       bar=.07, deep=.2, L=L, fine=B.fine)
            z0 = g + 5.5
        st = max(4.5, (z1 - .9 - z0) / max(1, round((z1 - .9 - z0) / 5.6)))
        curtain(B, w, 0, L, z0, z1 - .9, mull=1.6, storey=st, hall=HALL, span=1.0, deep=.28, sub=2, tint=PANEL, glass_tint=raw("#474d50"))
    elif street:
        g = z0 + .25
        store(B, w, 0, L, z0, g + 6.0, bay=7.0, tint=col("#7c7874"))
        rib = ((g + 11.5, g + 14.0),) if z1 - g > 16 else ()
        panels(B, w, 0, L, g + 6.0, z1 - .9, ribbons=rib, du=2.4, dz=1.2, tint=PANEL)
    else:
        panels(B, w, 0, L, z0, z1 - .9, du=2.4, dz=1.2, tint=DARKP if kind == "cinemas" else PANEL)
    with B.paint(PANEL, .02):
        w.slab(-.02, L + .02, z1 - .9, z1 + .7, 0.0, .3, M.alu, "FTBLR")


def top(B, kind, ring, z):
    roof(B, ring, z + .7, parapet=.01, plant=kind != "corner", seed=11, tint=PANEL)


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))


def far(B):
    F = far_mat()
    for P, z, _ in PARTS:
        r = list(orient(P, 1).exterior.coords)[:-1]
        for i in range(len(r)):
            a, b = r[i], r[(i + 1) % len(r)]
            if math.hypot(b[0] - a[0], b[1] - a[1]) > .05:
                Wall(B, a, b).rect(0, Wall(B, a, b).L, -.5, z, F)
        B.flat([r], z, F)


V = [(-40, 25, 260, (0, 0, 12), 50), (140, 25, 260, (0, 0, 12), 50)]
# eyes (model X = -(x - cx), Y = -(z - cz)): Fourth and Mission's corner from the street; the garden side; above from the south-west
EYES = [((98.2, -33.1, 1.7), (72.6, -29.0, 12), 70, 0), ((-110.0, 95.0, 9.0), (-51.8, 26.9, 12), 60, 0), ((108.0, 107.0, 110.0), (0.0, 0.0, 15.0), 45, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), round(z, 1), k) for P, z, k in PARTS])
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=list(D.ring), extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=260)
