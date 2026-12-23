"""Moscone West: the convention centre's newest hall at Fourth and Howard, a silver box of exhibition floors behind a glass lobby that wraps the corner.

  tools/b4.sh moscone_west.py [--look 0,3] [--fast] [--count]
Outline and roofs from blocks_data.json (OpenStreetMap, lidar 2023): the box of the halls at 45.6 m, a crown over part of it at 49.6 m, the lobby
along Howard (its glass in angled facets) and Fourth at 36.1 m, the pavement from 8.1 m to 10.2 m. Three levels of lobby, about 9 m each, show
through the glass; the box is clad in aluminium panels with a ribbon of meeting rooms under its top; service doors on the two back sides."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP, Point
from shapely.ops import unary_union
from shapely.geometry.polygon import orient

D = block("moscone_west")
S = D.site
OUT = SP(D.ring)
Z = {k: z for k, (z, _) in zip(("lobby", "box", "crown"), D.levels)}
LOBBY = Lobby("moscone_rooms_windows", (12.0, 9.3, 16.0), ("white", "granite"), .9, .55)
SILVER = col("#b9bcbc")
CROWN = col("#b7babb")
F0 = 8.9                                # the foot of the second level's spandrel; the third's is halfway up to the lobby's roof
LETTERS = lambda: plain("moscone_letters_glow", "#f2f0ea", .4, 0, "#ffffff", 3.0)


def wall(B, r, i):
    a, b = r[i], r[(i + 1) % len(r)]
    return Wall(B, a, b) if math.hypot(b[0] - a[0], b[1] - a[1]) > .05 else None


def polys(g, least=1.0):
    """the polygons in a shapely result, whatever it is"""
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g] if g.area > least else []
    return [p for q in getattr(g, "geoms", []) for p in polys(q, least)]


def pieces(rings, tol=1.4):
    return polys(unary_union([SP(r).buffer(0) for r in rings]).simplify(tol).buffer(0))


def layout():
    box = max(pieces(D.levels[1][1]), key=lambda g: g.area)
    box = box.buffer(2.5, join_style=2).intersection(OUT).simplify(1.0).buffer(0)       # where it is within 2.5 m of the outline it goes to it
    lob = [p.intersection(OUT) for g in polys(OUT.difference(box)) for p in polys(g.buffer(-1.5, join_style=2).buffer(1.5, join_style=2), 60)]
    lob = [p for g in lob for p in polys(g.simplify(.3).buffer(0), 60)]
    lob = [p for p in lob if (p.centroid.x - p.centroid.y) * .7071 < 25]      # the lobby is on Fourth and Howard; the notches of the back (north-west) side stay box
    box = max(polys(OUT.difference(unary_union(lob)).buffer(-.1, join_style=2).buffer(.1, join_style=2)), key=lambda g: g.area)   # without slivers
    crown = [p for g in pieces(D.levels[2][1], 1.0) for p in polys(g.intersection(box.buffer(-1.0, join_style=2)), 40)]
    parts = [(g, Z["lobby"], "lobby") for g in lob] + [(box, Z["box"], "box")]
    parts += [(g, Z["crown"], "crown" if g.area > 300 else "plant") for g in crown]
    return parts


def front(B, kind, w, z0, z1, street):
    L = w.L
    if kind == "lobby" and street:
        g = z0 + .25
        n = max(1, round(L / 1.55))
        doors = {j for j in range(1, n - 1) if j % 8 == 4} if L > 9 else set()
        glass_wall(B, w, LOBBY, 0, L, z0, F0, n, M.alu, SILVER, doors=doors, rails=(g + 3.0, g + 6.0), key=int(L * 7), bar=.07, deep=.2, L=L, fine=B.fine)
        curtain(B, w, 0, L, F0, z1 - .9, mull=L / n, storey=(z1 - .9 - F0) / 2, hall=LOBBY, span=1.1, deep=.25, sub=3, tint=SILVER, glass_tint=raw("#4b5356"))
        with B.paint(SILVER, .02):
            w.slab(-.02, L + .02, z1 - .9, z1 + .6, 0.0, .35, M.alu, "FTB")
    elif kind == "lobby":
        panels(B, w, 0, L, z0, z1, tint=SILVER)
    elif kind == "box":
        top = (z1 - 6.2, z1 - 3.2) if z0 < z1 - 6.6 else ()
        if street and L > 12:
            docks(B, w, 0, L, z0, z0 + 7.0)
            panels(B, w, 0, L, z0 + 7.0, z1, ribbons=(top,) if top else (), tint=SILVER)
        else:
            panels(B, w, 0, L, z0, z1, ribbons=(top,) if top else (), tint=SILVER)
        with B.paint(SILVER, .02):
            w.slab(-.02, L + .02, z1 - .2, z1 + 1.0, 0.0, .3, M.alu, "FTBLR")
    elif kind == "crown":
        panels(B, w, 0, L, z0, z1, du=1.5, dz=4.0, tint=CROWN)
        with B.paint(CROWN, 0):
            w.slab(-.02, L + .02, z1, z1 + .5, 0.0, .25, M.alu, "FT")
    else:
        louvres(B, w, z0, z1)


def louvres(B, w, z0, z1):
    with B.paint(col("#8f9294"), .03):
        w.rect(0, w.L, z0, z1, M.metal, -.3)
        k = max(1, round((z1 - z0) / .25))
        for i in range(k):
            z = z0 + (z1 - z0) * (i + .3) / k
            w.slab(0, w.L, z, z + .05, -.3, 0.0, M.metal, "FB")
        w.slab(0, w.L, z1, z1 + .2, -.3, .05, M.metal, "FT")


def top(B, kind, ring, z):
    if kind == "lobby":
        roof(B, ring, z + .6, parapet=.01, plant=False, tint=SILVER)
    elif kind == "box":
        roof(B, ring, z + 1.0, parapet=.01, plant=True, seed=7)
    else:
        with B.paint(col("#8a8a86"), 0):
            B.flat([ring], z + (.5 if kind == "crown" else .2), M.roof)


def corner_glass(B, parts):
    """the floors of the lobby seen through its glass: slab edges 1.2 m in, escalators climbing between them"""
    lob = [P for P, _, k in parts if k == "lobby"]
    for P in lob:
        g0 = 0.0
        inner = P.buffer(-1.2, join_style=2)
        if inner.is_empty or inner.geom_type != "Polygon":
            continue
        r = list(orient(inner, 1).exterior.coords)[:-1]
        for zf in (F0 + .7, F0 + .7 + (Z["lobby"] - .9 - F0) / 2):
            with B.paint(col("#d7d5cf"), 0):
                for i in range(len(r)):
                    w = wall(B, r, i)
                    if w and w.L > .5:
                        w.slab(0, w.L, zf - .7, zf, -.01, 0.0, M.smooth, "F")
                B.flat([r], zf - .7, M.smooth, up=False)
            with B.paint(col("#6f7273"), 0):
                for i in range(len(r)):
                    w = wall(B, r, i)
                    if w and w.L > .5:
                        w.slab(0, w.L, zf, zf + 1.05, -.15, -.1, M.metal, "FLRT")
            with B.paint(col("#e1dfd8"), 0):
                B.flat([r], zf, M.smooth)


def sign(B, parts):
    """the hall's name in white letters on the box over the lobby, facing Fourth Street"""
    box = next(P for P, _, k in parts if k == "box")
    r = list(orient(box, 1).exterior.coords)[:-1]
    best = None
    for i in range(len(r)):
        w = wall(B, r, i)
        if w is None:
            continue
        m = w.P(w.L / 2, 0, 3.0)
        if w.L > 40 and OUT.contains(Point(m[0], m[1])):
            best = w if best is None or w.L > best.L else best
    if best is None:
        return
    z = Z["lobby"] + 2.6
    with B.paint((1, 1, 1), 0):
        letters(B, best, "MOSCONE CENTER WEST", best.L / 2 - 17, z, 2.4, .02, .18, LETTERS(), LETTERS(), width=34, back=False)


def build(B):
    parts = layout()
    D.masses(B, parts, lambda *a: front(B, *a), lambda *a: top(B, *a))
    corner_glass(B, parts)
    sign(B, parts)


def far(B):
    F = far_mat()
    for P, z, _ in layout():
        r = list(orient(P, 1).exterior.coords)[:-1]
        for i in range(len(r)):
            w = wall(B, r, i)
            if w:
                w.rect(0, w.L, -.5, z, F)
        B.flat([r], z, F)


def night():
    return dict(lamps=[])


V = [(-40, 25, 320, (0, 0, 15), 50), (140, 25, 320, (0, 0, 15), 50)]
EYES = [((-125.9, 6.7, 1.7), (-90.9, -28.3, 14), 70, 0), ((-150, -160, 32), (-40, -40, 15), 55, 0), ((13.1, 101.7, 1.7), (-90.9, -28.3, 12), 60, 0),
        ((151, 188, 150), (0, 0, 20), 45, 0), ((-125.9, 6.7, 1.7), (-90.9, -28.3, 14), 70, 1), ((-45, -125, 34), (-3, -76, 32), 50, 0), ((-120, 60, 45), (-60, 20, 34), 50, 0), ((-80.9, 25.7, 40), (-63.3, 7.7, 32), 40, 0)]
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
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=list(D.ring), extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=320)
