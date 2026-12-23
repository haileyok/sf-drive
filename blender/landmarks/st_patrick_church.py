"""Saint Patrick's on Mission Street, facing Yerba Buena Gardens: red brick Gothic of 1872, rebuilt after 1906; the nave under a steep slate
roof, buttresses and tall pointed windows down its sides, the square tower in the middle of the front with its pointed portal, belfry
windows, battlements and four pinnacles.

  tools/b4.sh st_patrick_church.py [--look 0,2] [--fast] [--count]
Outline and heights from blocks_data.json (OpenStreetMap, lidar 2023): eaves at 16.6 m above the pavement, the ridge at 25.1 m, the tower's
top at 38 m; the pavement 8.0 to 11.0 m above the sea. Brick red, the dressings in pale stone, the glass dark and coloured."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP, Point as SPt
from shapely.geometry.polygon import orient

D = block("st_patrick_church")
S = D.site
EAVE, RIDGE, TOWER = 16.6, 25.1, 34.6
BRICK, STONE, SLATE = col("#8d4b3b"), col("#cdc3ae"), raw("#45464b")
GLASS = lambda: plain("st_patrick_stained", "#3a3442", .15, 0)
_tw = [SP(r) for z, rs in D.levels if z > 30 for r in rs]
TC = max(_tw, key=lambda p: p.area).centroid if _tw else SP(D.ring).centroid       # the tower's middle in the model
BODY = SP(D.ring)
RECT = orient(BODY.minimum_rotated_rectangle, 1)
_c = list(RECT.exterior.coords)[:4]
_e = [(math.hypot(_c[(i + 1) % 4][0] - _c[i][0], _c[(i + 1) % 4][1] - _c[i][1]), i) for i in range(4)]
LONG = max(_e)[1]                                  # the edge index of a long side


def arch(u0, u1, z0, z1, n=6):
    """a pointed (equilateral) arch as a polygon in the wall's u, z"""
    w = u1 - u0
    zs = z1 - w * .866
    P = [(u0, z0), (u1, z0), (u1, zs)]
    for k in range(1, n + 1):                     # the right arc, centred on the left spring
        a = math.radians(60 * k / n)
        P.append((u0 + w * math.cos(a), zs + w * math.sin(a)))
    for k in range(n - 1, -1, -1):                # the left arc, centred on the right spring
        a = math.radians(60 * k / n)
        P.append((u1 - w * math.cos(a), zs + w * math.sin(a)))
    return SP(P[:2] + P[2:])


def window(B, w, u, z0, z1, wd):
    """a lancet: dark glass a little back, a stone frame round it standing out"""
    a = arch(u - wd / 2, u + wd / 2, z0, z1)
    with B.paint((1, 1, 1), 0):
        solid(B, w, a, .01, .02, GLASS(), GLASS())
    with B.paint(STONE, .03):
        solid(B, w, a.buffer(.22, join_style=2).difference(a), 0.0, .12, M.smooth, M.smooth)
        w.slab(u - wd / 2 - .3, u + wd / 2 + .3, z0 - .25, z0, 0.0, .2, M.smooth, "FTLR")


def side_wall(B, w, z0, front):
    L = w.L
    with B.paint(BRICK, .04):
        w.rect(0, L, z0, EAVE, M.brick, 0.0)
    with B.paint(STONE, .02):
        w.slab(-.05, L + .05, EAVE - .6, EAVE, 0.0, .3, M.smooth, "FTB")
        w.slab(-.05, L + .05, z0, D.g[0] + 1.0 if D.g else 1.0, 0.0, .12, M.smooth, "FT")
    if L < 4 or front:
        return
    n = max(1, round(L / 5.2))
    p = L / n
    for j in range(n + 1):                         # buttresses, stepping back once
        u = min(L - .35, max(.35, p * j))
        with B.paint(BRICK, .03):
            w.slab(u - .35, u + .35, z0, 9.0, 0.0, .7, M.brick, "FLRT")
            w.slab(u - .35, u + .35, 9.0, EAVE - .6, 0.0, .4, M.brick, "FLRT")
        with B.paint(STONE, .02):
            w.slab(u - .4, u + .4, 8.8, 9.0, 0.0, .75, M.smooth, "FLRT")
    for j in range(n):
        window(B, w, p * (j + .5), 4.2, 13.4, min(2.2, p - 1.6))


def gable(B, a, b, z0, front):
    """the end walls: brick up into the gable's triangle, a big window, the stone coping"""
    w = Wall(B, a, b)
    L = w.L
    with B.paint(BRICK, .04):
        w.rect(0, L, z0, EAVE, M.brick, 0.0)
        B.raw([w.P(0, EAVE), w.P(L, EAVE), w.P(L / 2, RIDGE)], [[0, 1, 2]], [[(0, EAVE), (L, EAVE), (L / 2, RIDGE)]], M.brick)
    with B.paint(STONE, .02):
        for (u0, z_0), (u1, z_1) in (((0, EAVE), (L / 2, RIDGE)), ((L / 2, RIDGE), (L, EAVE))):
            q = [w.P(u0, z_0 + .45, .15), w.P(u1, z_1 + .45, .15), w.P(u1, z_1 + .45, -.3), w.P(u0, z_0 + .45, -.3)]
            B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.smooth)
            q = [w.P(u0, z_0, .15), w.P(u1, z_1, .15), w.P(u1, z_1 + .45, .15), w.P(u0, z_0 + .45, .15)]
            B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.smooth)
    if not front:
        window(B, w, L / 2, 5.0, 15.5, 4.2)
        return w
    for s in (.2, .8):                             # the side doors of the front, a lancet over each
        u = L * s
        a_ = arch(u - 1.2, u + 1.2, z0, 4.6)
        with B.paint(raw("#3b2a1e"), 0):
            solid(B, w, a_, .01, .02, M.smooth, M.smooth)
        with B.paint(STONE, .02):
            solid(B, w, a_.buffer(.35, join_style=2).difference(a_), 0.0, .2, M.smooth, M.smooth)
        window(B, w, u, 6.5, 14.2, 1.8)
    return w


def tower(B, front_w):
    """the square tower before the front's middle: portal, belfry, battlements, pinnacles"""
    ux = front_w.t
    nx = front_w.n
    c = Vector((TC.x, TC.y))
    u_mid = (c - front_w.a).dot(ux)
    S2 = 4.4                                       # half its width
    base = front_w.a + ux * u_mid + nx * 1.2 - nx * S2       # its middle, standing out 1.2 m from the front
    cs = [base + ux * sx * S2 + nx * sy * S2 for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    z0 = -.3
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]
        w = Wall(B, (a.x, a.y), (b.x, b.y))
        if (w.n.x * nx.x + w.n.y * nx.y) < -.5:     # the face against the church: none
            continue
        out = (w.n.x * nx.x + w.n.y * nx.y) > .5
        with B.paint(BRICK, .04):
            w.rect(0, w.L, z0, TOWER, M.brick, 0.0)
        with B.paint(STONE, .02):
            for z in (EAVE - .6, 26.4, TOWER - .5):
                w.slab(-.05, w.L + .05, z, z + .35, 0.0, .25, M.smooth, "FTB")
        if out:                                    # the portal and the window over it
            a_ = arch(w.L / 2 - 1.9, w.L / 2 + 1.9, z0, 7.2)
            with B.paint(raw("#3b2a1e"), 0):
                solid(B, w, a_, .01, .02, M.smooth, M.smooth)
            with B.paint(STONE, .02):
                for k, g in enumerate((.25, .5, .75)):
                    ring = a_.buffer(g, join_style=2).difference(a_.buffer(g - .25, join_style=2))
                    solid(B, w, ring, 0.0, .5 - k * .15, M.smooth, M.smooth)
            window(B, w, w.L / 2, 9.0, 15.4, 2.4)
        if w.L > 3:                                # the belfry: a pair of louvred lancets
            for s in (-1, 1):
                a_ = arch(w.L / 2 + s * 1.3 - .75, w.L / 2 + s * 1.3 + .75, 27.4, 33.4)
                with B.paint(raw("#2c2722"), 0):
                    solid(B, w, a_, .01, .02, M.smooth, M.smooth)
                with B.paint(STONE, .02):
                    solid(B, w, a_.buffer(.18, join_style=2).difference(a_), 0.0, .14, M.smooth, M.smooth)
        with B.paint(STONE, .02):                  # battlements
            n = 5
            for k in range(n):
                u0, u1 = w.L * k / n + .25, w.L * (k + .5) / n + .25
                w.slab(u0, min(w.L, u1), TOWER, TOWER + .9, -.3, .1, M.smooth, "FTLR")
            w.slab(0, w.L, TOWER - .1, TOWER + .05, -.35, .15, M.smooth, "FT")
    with B.paint(SLATE, 0):
        B.flat([[(p.x, p.y) for p in cs]], TOWER - .1, M.roof)
    for p in cs:                                   # buttresses at the corners, and their pinnacles
        with B.paint(BRICK, .03):
            B.box((p.x, p.y, (z0 + TOWER) / 2), (1.1, 1.1, TOWER - z0), M.brick, faces="xXyY")
        with B.paint(STONE, .02):
            for z in (EAVE - .6, 26.4):
                B.box((p.x, p.y, z + .2), (1.25, 1.25, .4), M.smooth, faces="xXyYZz")
            B.lathe([(.62, TOWER), (.62, TOWER + 1.2), (.7, TOWER + 1.35), (.42, TOWER + 1.5), (.05, TOWER + 4.3)], M.smooth, 8, (p.x, p.y, 0), phase=22.5)


def build(B):
    c = _c
    i = LONG
    z0 = -.3
    with B.paint(SLATE, .02):                       # the nave's roof: two slopes from the long sides to the ridge
        a, b, cc, d = c[i], c[(i + 1) % 4], c[(i + 2) % 4], c[(i + 3) % 4]
        m0 = ((a[0] + d[0]) / 2, (a[1] + d[1]) / 2)
        m1 = ((b[0] + cc[0]) / 2, (b[1] + cc[1]) / 2)
        o = .5                                      # the eaves overhang
        def push(p, q, k):
            v = (p[0] - q[0], p[1] - q[1])
            L = math.hypot(*v)
            return (p[0] + v[0] / L * k, p[1] + v[1] / L * k)
        B.raw([(*push(a, d, o), EAVE - .3), (*push(b, cc, o), EAVE - .3), (*m1, RIDGE), (*m0, RIDGE)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.roof)
        B.raw([(*push(cc, b, o), EAVE - .3), (*push(d, a, o), EAVE - .3), (*m0, RIDGE), (*m1, RIDGE)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], M.roof)
    # the walls: along the long sides the outline's own edges; the two ends as gables on the rectangle
    tv = Vector((TC.x, TC.y)) - Vector(SP(c).centroid.coords[0])
    ends = [(c[(i + 1) % 4], c[(i + 2) % 4]), (c[(i + 3) % 4], c[i])]
    front_end = max(ends, key=lambda e: tv.dot(Vector(((e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2)) - Vector(SP(c).centroid.coords[0])))
    for a, b in ((c[i], c[(i + 1) % 4]), (c[(i + 2) % 4], c[(i + 3) % 4])):
        side_wall(B, Wall(B, a, b), z0, False)
    fw = None
    for a, b in ends:
        w = gable(B, a, b, z0, (a, b) == front_end)
        if (a, b) == front_end:
            fw = w
    tower(B, fw)


def far(B):
    build(B)


V = [(-40, 15, 120, (0, 0, 15), 50), (140, 15, 120, (0, 0, 15), 50)]
# eyes in the model: from across Mission at the gardens' edge; along Mission from the west; above
_f = Vector((TC.x, TC.y))
EYES = [((_f.x * 3.2, _f.y * 3.2, 1.7), (_f.x * .6, _f.y * .6, 17.0), 62, 0),
        ((_f.x * 2.4 + _f.y * 1.6, _f.y * 2.4 - _f.x * 1.6, 1.7), (0.0, 0.0, 15.0), 62, 0), ((_f.x * 3 + 40, _f.y * 3 + 40, 60.0), (0.0, 0.0, 15.0), 45, 0)]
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
        ob = built(S, build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=list(D.ring), extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=200)
