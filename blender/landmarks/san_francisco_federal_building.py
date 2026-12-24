"""The federal building at Seventh and Mission (2007): a thin slab of eighteen floors, its south-east side behind a screen of folded perforated steel
that rises past the roof and leans out over it, its north-west side glass behind tilted fins of frosted glass, the ends in bare concrete; across
the plaza the low annex in glass and steel.

  tools/b4.sh san_francisco_federal_building.py [--look 0,2] [--fast] [--count]
Outlines and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the slab's roof 84 m over its lowest pavement (6.9 m above the sea; the
street rises 7 m along it), the screen to 88.6 m; the annex 23.5 m with roof lights to 27 m. Steel, glass and concrete from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry.polygon import orient

T, A = block("sf_federal_building"), block("sf_federal_annex")
_w = [(T, 3050.0), (A, 2622.0)]
CX = sum(b.cx * a for b, a in _w) / sum(a for _, a in _w)
CZ = sum(b.cz * a for b, a in _w) / sum(a for _, a in _w)
BASE = min(b.base for b, _ in _w)
S = Site("san_francisco_federal_building", CX, CZ, 0.0, BASE, "OpenStreetMap outlines, lidar 2023 (blocks_survey.py)")
PT = layered(T, least=100.0, names=["slab", "slab"])
PA = layered(A, least=100.0, names=["annex", "light"])
CONC, STEELC, FINS = col("#b7b4ad"), raw("#c4c7c6"), raw("#dfe3e2")
SCRIM = lambda: plain("sffed_scrim", "#ffffff", .55, .2)
FROST = lambda: plain("sffed_frost", "#ffffff", .35, 0)
STOREY = 4.1
R2 = math.sqrt(.5)


def off(b):
    return (-(b.cx - CX), -(b.cz - CZ), b.base - BASE)


def side(w):
    fx, fz = facing(w)
    return "se" if fx * R2 - fz * R2 > .8 else "nw" if fx * R2 - fz * R2 < -.8 else "end"


def scrim(B, w, z0, z1, gap=None):
    """the screen: blades of perforated steel tilted out at the top, a metre before the glass, on posts every 3 m"""
    L = w.L
    nb = int((z1 - z0) / .62)
    for k in range(nb):
        z = z0 + .3 + k * .62
        if gap and gap[0] < z < gap[1]:
            continue
        with B.paint(STEELC, .05):
            for a, b in ((0, L / 2), (L / 2, L)):
                q = [w.P(a, z, .95), w.P(b, z, .95), w.P(b, z + .5, 1.25), w.P(a, z + .5, 1.25)]
                B.raw(q, [[0, 1, 2, 3]], [[(a, 0), (b, 0), (b, .5), (a, .5)]], SCRIM())
                B.raw(q[::-1], [[0, 1, 2, 3]], [[(b, .5), (a, .5), (a, 0), (b, 0)]], SCRIM())
    with B.paint(col("#5a5d5f"), 0):
        n = max(1, round(L / 3.0))
        for j in range(n + 1):
            u = min(L - .06, max(.06, L * j / n))
            w.slab(u - .06, u + .06, z0, z1, .0, 1.25, M.metal, "FLR")
        for z in floors(z0, z1, STOREY):
            w.slab(0, L, z - .08, z + .08, .0, 1.0, M.metal, "FTB")


def glass(B, w, z0, z1, fins=False):
    curtain(B, w, 0, w.L, z0, z1, mull=1.5, storey=STOREY, tint=col("#8e9294"), span=.8, deep=.12)
    if not fins:
        return
    with B.paint(FINS, .03):                       # the frosted fins, each turned a little off the wall
        n = max(1, round(w.L / 1.5))
        for j in range(n):
            u = w.L * (j + .5) / n
            for a, b in zip(floors(z0, z1, STOREY), floors(z0, z1, STOREY)[1:]):
                q = [w.P(u - .12, a + .35, .15), w.P(u + .12, a + .35, .85), w.P(u + .12, b - .25, .85), w.P(u - .12, b - .25, .15)]
                B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], FROST())
                B.raw(q[::-1], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], FROST())


def bare(B, w, z0, z1):
    L = w.L
    with B.paint(CONC, .04):
        w.rect(0, L, z0, z1, M.rain, 0.0)
        for z in floors(z0, z1, STOREY * 2)[1:-1]:          # the form ties and pour lines, every second floor
            w.slab(0, L, z - .02, z + .02, 0.0, .01, M.rain, "FTB")
        if L > 12:
            w.slab(L / 2 - .9, L / 2 + .9, z0, z1, -.6, 0.0, M.rain, "LR")
    if L > 12:
        with B.paint((1, 1, 1), 0):
            OFFICE.pane(B, w, L / 2 - .9, L / 2 + .9, z0 + 6, z1 - 2, -.6, (0, 0), L / 2, z0 + 6)


def lobby(B, w, z0, z1):
    L = w.L
    if L < 4:
        with B.paint(CONC, .03):
            w.rect(0, L, z0, z1, M.rain, 0.0)
        return
    glass_wall(B, w, GLASS_HALL, 0.6, L - .6, z0, z1, max(1, round(L / 1.8)), M.alu, col("#7d8183"), rails=(3.2,), key=1)
    with B.paint(CONC, .03):
        w.slab(0, .6, z0, z1, 0, .2, M.rain, "FLR")
        w.slab(L - .6, L, z0, z1, 0, .2, M.rain, "FLR")


def front_t(B, kind, w, z0, z1, street):
    s = side(w)
    lo = z0
    if street and z0 < 1:
        lo = max(z0, 0) + 8.0
        lobby(B, w, z0, lo)
    if s == "se":
        glass(B, w, lo, z1)
        scrim(B, w, lo, z1 + 2.5, gap=(44.0, 56.0))
    elif s == "nw":
        glass(B, w, lo, z1, fins=True)
    else:
        bare(B, w, lo, z1)


def top_t(B, kind, ring, z):
    roof(B, ring, z, parapet=.6, plant=False, tint=CONC)


def front_a(B, kind, w, z0, z1, street):
    L = w.L
    if kind == "light":
        with B.paint((1, 1, 1), 0):
            w.slab(0, L, z0, z1, -.05, 0.0, GLASS(), "F")
        return
    lo = z0
    if street and z0 < 1:
        lo = max(z0, 0) + 6.0
        lobby(B, w, z0, lo)
    panels(B, w, 0, L, lo, z1, ribbons=[(lo + 1.2 + k * 4.4, lo + 3.4 + k * 4.4) for k in range(int((z1 - lo - 3.4) / 4.4) + 1) if lo + 3.4 + k * 4.4 < z1 - 1],
           du=1.5, dz=1.1, tint=STEELC, mat=SCRIM())


def top_a(B, kind, ring, z):
    roof(B, ring, z, parapet=.3, plant=kind == "annex", tint=CONC, seed=9)


def build(B):
    for D, P, f, t in ((T, PT, front_t, top_t), (A, PA, front_a, top_a)):
        x, y, z = off(D)
        with B.put(x, y, 0.0, z):
            D.masses(B, P, lambda *a, f=f: f(B, *a), lambda *a, t=t: t(B, *a))


def far(B):
    F = far_mat()
    for D, parts in ((T, PT), (A, PA)):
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


_tc = (T.cx, T.cz)
EYES = [eye(_tc[0] + 70, _tc[1] - 70, 1.7, _tc[0], _tc[1], 35.0, 62), eye(_tc[0] - 60, _tc[1] + 60, 1.7, _tc[0], _tc[1], 35.0, 62),
        eye(_tc[0] + 180, _tc[1] - 60, 140.0, CX, CZ, 30.0, 45)]
V = [(-40, 25, 260, (0, 0, 12), 50), (140, 25, 260, (0, 0, 12), 50)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), round(z, 1), k) for parts in (PT, PA) for P, z, k in parts])
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    foot = [(-(x - CX), -(z - CZ)) for x, z in T.d["ring"]]
    publish(S, build, far, V, footprint=foot, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=260)
