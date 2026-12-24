"""The Contemporary Jewish Museum on Jessie Square: the brick power substation of 1907, its tall front hall facing the square with the great arched
window, and at its south-west end the new wing in dark blue steel with its slanted wall and the tilted cube.

  tools/b4.sh contemporary_jewish_museum.py [--look 0,2] [--fast] [--count]
Outline from blocks_data.json (OpenStreetMap); heights from the lidar (2023) on a 1 m grid: the substation 13 m above the square, its front hall
19.5 m, the steel wing 13.5 m with a wall rising to 21.9 m along the lane, the low lobby 8 m, the cube's top corner 30.4 m. Brick, terracotta
and steel from photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP, Point as SPt, box as SB

D = block("contemporary_jewish_museum")
S = D.site
BRICK, STONE, BLUE = col("#8a4c3a"), col("#d2c3a6"), raw("#2c4c86")
STEEL = lambda: plain("cjm_steel", "#ffffff", .3, .8)
GLASS = lambda: plain("cjm_rooms_windows", "#2b3034", .1, 0)
HALL_H, FRONT_H, WING_H, LOBBY_H, BLADE_H = 13.0, 19.5, 13.5, 8.0, 21.9
YUD = D.model([(1077.0, 851.0)])[0]                # the cube's middle in the model
R2 = math.sqrt(.5)


def _band(u0, u1, v0, v1):
    """world ground between u0..u1 along the building (north-east) and v0..v1 across it (south-east), u = (x+z)/sqrt2, v = (x-z)/sqrt2"""
    return SP([((u + v) * R2, (u - v) * R2) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])


def _parts():
    W = SP(D.d["ring"])
    hall = W.intersection(_band(1370, 1500, 100, 200))
    front = W.intersection(_band(1372, 1406, 151, 200))
    wing = W.difference(hall)
    lobby = wing.intersection(_band(1300, 1370, 165.4, 200))
    blade = wing.intersection(_band(1300, 1370.5, 100, 143.8))
    rest = wing.difference(lobby).difference(blade)
    out = []
    for g, z, k in ((hall.difference(front), HALL_H, "hall"), (front, FRONT_H, "front"), (rest, WING_H, "wing"), (lobby, LOBBY_H, "lobby"),
                    (blade, BLADE_H, "blade")):
        for p in polys(g.buffer(0), 4.0):
            out.append((SP(D.model(list(p.exterior.coords)[:-1])), z, k))
    return out


PARTS = _parts()


def round_arch(u0, u1, z0, z1, n=10):
    r = (u1 - u0) / 2
    zs = z1 - r
    P = [(u0, z0), (u1, z0)]
    for k in range(n + 1):
        a = math.pi * k / n
        P.append((u0 + r + r * math.cos(a), zs + r * math.sin(a)))
    return SP(P)


def arched(B, w, u, wd, z0, z1, frame=.28, deep=.16, mullions=True):
    a = round_arch(u - wd / 2, u + wd / 2, z0, z1)
    with B.paint((1, 1, 1), 0):
        solid(B, w, a, .01, .02, GLASS(), GLASS())
    with B.paint(STONE, .025):
        solid(B, w, a.buffer(frame, join_style=2).difference(a), 0.0, deep, M.smooth, M.smooth)
        w.slab(u - wd / 2 - frame - .1, u + wd / 2 + frame + .1, z0 - .3, z0, 0.0, deep + .08, M.smooth, "FTLR")
    if mullions and wd > 1.4:                      # the iron sash: posts and transoms, dark
        n = 3 if wd < 3.5 else 5
        with B.paint(col("#2a2b2c"), 0):
            for k in range(1, n):
                uu = u - wd / 2 + wd * k / n
                w.slab(uu - .04, uu + .04, z0, z1 - wd / 2 + math.sqrt(max(0, (wd / 2) ** 2 - (uu - u) ** 2)) - .05, .02, .06, M.metal, "FLR")
            for zz in [z0 + (z1 - wd / 2 - z0) * f for f in (.35, .7)] + [z1 - wd / 2]:
                w.slab(u - wd / 2, u + wd / 2, zz - .04, zz + .04, .02, .06, M.metal, "FTB")


def weather(B, w, z0, z1):
    """rain streaks under the cornice, dark at the foot"""
    L = w.L
    n = max(1, int(L / 3.1))
    with B.paint(col("#4b3a33"), .06):
        for k in range(n):
            u = (k + .37 * (k % 3)) * L / n
            w.rect(max(0, u - .18), min(L, u + .18), max(z0, z1 - 3.4 - (k % 4) * .6), z1 - 1.0, M.stucco_rain, .005)
        if z0 < .5:
            w.rect(0, L, z0, max(z0, 0) + .55, M.stucco_rain, .004)


def brick_wall(B, w, z0, z1, street, kind):
    L = w.L
    with B.paint(BRICK, .04):
        w.rect(0, L, z0, z1, M.brick, 0.0)
    with B.paint(STONE, .02):
        w.slab(-.05, L + .05, z1 - .9, z1 - .5, 0.0, .4, M.smooth, "FTB")
        w.slab(-.05, L + .05, z1 - .5, z1, 0.0, .22, M.smooth, "FTB")
        if street:
            w.slab(-.05, L + .05, z0, 1.1, 0.0, .14, M.smooth, "FT")
    weather(B, w, z0, z1)
    if L < 4.5:
        return
    lo = 1.1 if street else z0 + .6
    n = max(1, round(L / 6.0))
    p = L / n
    for j in range(n + 1):                         # brick piers standing out between the bays
        u = min(L - .45, max(.45, p * j))
        with B.paint(BRICK, .03):
            w.slab(u - .45, u + .45, lo, z1 - .9, 0.0, .18, M.brick, "FLR")
    top = z1 - 2.4
    for j in range(n):
        u = p * (j + .5)
        wd = min(2.6, p - 1.8)
        if top - lo > 6:
            arched(B, w, u, wd, max(lo + 2.5, top - 8.5), top)
        elif top - lo > 2.5:
            arched(B, w, u, wd, lo + .8, top, mullions=False)


def facade(B, w, z0, z1):
    """the substation's front on the square: stone base, pilasters, the great arched window in the middle under its keystone, a tall arched
    window either side with a round one over it, the cornice on brackets and a raised parapet over the middle"""
    L = w.L
    m = L / 2
    with B.paint(BRICK, .04):
        w.rect(0, L, z0, z1, M.brick, 0.0)
    with B.paint(STONE, .02):                      # base: stone courses with deep joints
        zz = z0
        while zz < 3.2:
            w.slab(-.05, L + .05, zz, min(3.2, zz + .8) - .02, 0.0, .1, M.ashlar, "FTB")
            zz += .8
        w.slab(-.08, L + .08, 3.2, 3.55, 0.0, .3, M.smooth, "FTB")
    wa = min(11.0, L * .34)                        # the great arch
    for u, stone_ in ((m - wa / 2 - 1.4, True), (m + wa / 2 + 1.4, True), (1.0, False), (L - 1.0, False)):
        with B.paint(STONE if stone_ else BRICK, .03):
            w.slab(u - 1.0, u + 1.0, 3.55, z1 - 2.2, 0.0, .35, M.smooth if stone_ else M.brick, "FLR")
        with B.paint(STONE, .02):
            w.slab(u - 1.15, u + 1.15, z1 - 2.6, z1 - 2.2, 0.0, .45, M.smooth, "FTBLR")
    arched(B, w, m, wa, 3.55, z1 - 2.8, frame=.7, deep=.3)
    with B.paint(STONE, .02):                      # the keystone and the cartouche over it
        w.slab(m - .5, m + .5, z1 - 3.4, z1 - 2.2, 0.0, .5, M.smooth, "FTBLR")
    for s in (-1, 1):                              # the side bays
        u = m + s * (wa / 2 + 1.4 + (L / 2 - wa / 2 - 1.4) / 2)
        wd = min(3.4, (L / 2 - wa / 2 - 2.4) * .55)
        arched(B, w, u, wd, 5.0, z1 - 4.4, frame=.35, deep=.2)
        ring = SPt(u, z1 - 3.25).buffer(.6, 10)
        with B.paint((1, 1, 1), 0):
            solid(B, w, ring, .01, .02, GLASS(), GLASS())
        with B.paint(STONE, .02):
            solid(B, w, ring.buffer(.25).difference(ring), 0.0, .18, M.smooth, M.smooth)
    with B.paint(STONE, .02):                      # the cornice on brackets, the parapet raised over the middle
        w.slab(-.2, L + .2, z1 - 2.2, z1 - 1.8, 0.0, .3, M.smooth, "FTB")
        nb = int(L / 1.2)
        for k in range(nb + 1):
            u = .3 + k * (L - .6) / nb
            w.slab(u - .12, u + .12, z1 - 1.8, z1 - 1.1, 0.0, .55, M.smooth, "FBLR")
        w.slab(-.3, L + .3, z1 - 1.1, z1 - .7, 0.0, .75, M.smooth, "FTBLR")
        w.slab(0, L, z1 - .7, z1 + .4, 0.0, .3, M.smooth, "FTLR")
        w.slab(m - wa / 2 - 2.4, m + wa / 2 + 2.4, z1 + .4, z1 + 1.8, 0.0, .3, M.smooth, "FTLR")
        w.slab(m - wa / 2 - 2.6, m + wa / 2 + 2.6, z1 + 1.8, z1 + 2.1, 0.0, .4, M.smooth, "FTBLR")
        solid(B, w, SPt(m, z1 + .7).buffer(.9, 10), .3, .5, M.smooth, M.smooth)
    weather(B, w, z0, z1)


def glass_front(B, w, z0, z1):
    L = w.L
    u0, u1 = min(1.5, L * .2), max(L - 1.5, L * .8)
    with B.paint((1, 1, 1), 0):
        w.slab(u0, u1, max(z0, 0), z1, .03, .05, GLASS(), "F")
    with B.paint(col("#22262c"), 0):
        n = max(1, round((u1 - u0) / 1.6))
        for k in range(n + 1):
            u = u0 + (u1 - u0) * k / n
            w.slab(u - .04, u + .04, max(z0, 0), z1, .0, .09, M.metal, "FLR")
        w.slab(u0, u1, z1, z1 + .12, 0.0, .09, M.metal, "FTB")
        w.slab(u0, u1, 2.5, 2.56, 0.0, .09, M.metal, "FTB")


def steel_wall(B, w, z0, z1, street, kind):
    """the steel: blue panels with open joints, slots of glass cut slanting across"""
    L = w.L
    if L < .6:
        return
    panels(B, w, 0, L, z0, z1, (), du=2.4, dz=1.2, tint=BLUE, mat=STEEL())
    with B.paint(BLUE, .02):
        w.slab(-.02, L + .02, z1 - .25, z1, 0.0, .08, STEEL(), "FTLR")
    if street and z0 < 1 and L > 4:
        glass_front(B, w, z0, min(z1 - .8, 4.2))
    if L < 6 or z1 - z0 < 7:
        return
    rnd = int(abs(w.a.x * 7 + w.a.y * 13)) % 5
    n = 1 + int(L / 14)
    for k in range(n):
        u = L * (k + .5) / n
        sl = .25 + .08 * ((rnd + k) % 3)
        a = max(z0 + 1.5, 5.0)
        b = min(z1 - 1.5, a + 9.0)
        p = SP([(u - .45 - (b - a) * sl / 2, a), (u + .45 - (b - a) * sl / 2, a), (u + .45 + (b - a) * sl / 2, b), (u - .45 + (b - a) * sl / 2, b)])
        p = p.intersection(SB(.4, z0, L - .4, z1))
        if p.is_empty:
            continue
        with B.paint((1, 1, 1), 0):
            solid(B, w, p, .05, .06, GLASS(), GLASS())
        with B.paint(col("#1d2330"), 0):
            solid(B, w, p.buffer(.09, join_style=2).difference(p), 0.0, .08, M.metal, M.metal)


def front(B, kind, w, z0, z1, street):
    fx, fz = facing(w)
    if kind == "front" and street and fx * R2 - fz * R2 > .8:
        facade(B, w, z0, z1)
    elif kind in ("hall", "front"):
        brick_wall(B, w, z0, z1, street, kind)
    else:
        steel_wall(B, w, z0, z1, street, kind)


def top(B, kind, ring, z):
    if kind in ("hall", "front"):
        with B.paint(raw("#6f6d68"), .03):
            B.flat([ring], z - .5, M.roof)
    else:
        with B.paint(BLUE, .03):
            B.flat([ring], z, STEEL())


def yud(B):
    """the cube, 13 m a side, square to the building and tipped over by 35 degrees, its lowest edge sunk in the wing's roof"""
    a = 13.0
    t, h = math.radians(35), math.radians(45)
    V = []
    for x in (-a / 2, a / 2):
        for y in (-a / 2, a / 2):
            for z in (-a / 2, a / 2):
                x1, z1 = x * math.cos(t) + z * math.sin(t), -x * math.sin(t) + z * math.cos(t)
                x2, y2 = x1 * math.cos(h) - y * math.sin(h), x1 * math.sin(h) + y * math.cos(h)
                V.append((x2, y2, z1))
    zmin = min(v[2] for v in V)
    V = [(YUD[0] + x, YUD[1] + y, z - zmin + WING_H - 1.6) for x, y, z in V]
    F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    lerp = lambda p, r, k: tuple(p[i] + (r[i] - p[i]) * k for i in range(3))
    c0 = tuple(sum(v[i] for v in V) / 8 for i in range(3))
    n, g = 12, .003
    with B.paint(BLUE, .05):                       # each face a grid of panels a hair apart
        for f in F:
            q = [V[i] for i in f]
            at = lambda s, r: lerp(lerp(q[0], q[1], s), lerp(q[3], q[2], s), r)
            for i in range(n):
                for j in range(n):
                    s0, s1, r0, r1 = i / n + g, (i + 1) / n - g, j / n + g, (j + 1) / n - g
                    B.raw([at(s0, r0), at(s1, r0), at(s1, r1), at(s0, r1)], [[0, 1, 2, 3]], [[(0, 0), (a / n, 0), (a / n, a / n), (0, a / n)]], STEEL())
    with B.paint(col("#15181d"), 0):                # the skin behind the joints
        for f in F:
            q = [tuple(c0[i] + (v[i] - c0[i]) * .997 for i in range(3)) for v in (V[k] for k in f)]
            B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.metal)
    with B.paint((1, 1, 1), 0):                    # its windows: long slots across three faces
        for f, (s0, s1), (r0, r1) in ((F[2], (.22, .29), (.1, .9)), (F[3], (.58, .64), (.2, .95)), (F[5], (.38, .44), (.05, .7))):
            q = [V[i] for i in f]
            out = lambda p: tuple(p[i] + (p[i] - c0[i]) * .004 for i in range(3))
            at = lambda s, r: out(lerp(lerp(q[0], q[3], s), lerp(q[1], q[2], s), r))
            B.raw([at(s0, r0), at(s0, r1), at(s1, r1), at(s1, r0)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GLASS())


def build(B):
    D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: top(B, *a))
    yud(B)


def far(B):
    build(B)


V = [(-40, 15, 140, (0, 0, 12), 50), (140, 15, 140, (0, 0, 12), 50)]
_w = lambda x, z: D.model([(x, z)])[0]
_e1, _t1, _e2, _e3 = _w(1124.0, 840.5), _w(1099.2, 865.2), _w(1112.0, 836.0), _w(1150.0, 800.0)
EYES = [((_e1[0], _e1[1], 2.2), (_t1[0], _t1[1], 9.0), 62, 0), ((_e2[0], _e2[1], 2.2), (YUD[0], YUD[1], 17.0), 62, 0),
        ((_e3[0], _e3[1], 55.0), (0.0, 0.0, 8.0), 45, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), z, k) for P, z, k in PARTS])
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=list(D.ring), extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=160)
