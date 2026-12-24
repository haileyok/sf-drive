"""Embarcadero Center (John Portman, 1971 to 1982): four towers of thin slabs side by side, each slab with its own length and height, on
two storeys of shops with a promenade, planters and open roofs above them. The four scripts embarcadero_{one,two,three,four}.py hold the measures.

From the lidar: the slabs are 5.2 to 6.7 m deep; floors of 3.66 m from the promenade at 7.7 m up; roofs of the shops at 11.6 m whose edges are
beams with open slots; bridges over the streets between the blocks. Frame of a block: X right and Y back seen from Clay Street.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import lkit
from lkit import *  # noqa
from shapely.geometry import Polygon, box as sbox          # kit.py has put it on the path
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from mathutils.geometry import tessellate_polygon
from classic import CM, Hall, Lobby, Rooms, Store, built, counted, glass_wall, look, raw

FL, Z0 = 3.66, 7.7              # height of a floor, the promenade
ZR, ZL = 11.6, 4.15             # roof of the shops, the first floor
CON = lambda: M.smooth
PRE = lambda: sheet_mat("lm_precast", 3.0, base="smooth")      # the towers: no dirt sheet of their own (weather.py leaves it out)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
LAMP = lambda: plain("lm_can_glow", "#e8e0cc", .3, 0, "#ffd9a0", 6.0)
GREENS = lambda: plain("lm_leafage", "#ffffff", .62, 0)
K1, K2, K3, KP = col("#a0988a"), col("#aaa294"), col("#8c8476"), col("#978f82")
BRONZE = raw("#2b2723")
SHOPS = Rooms(71, .9, -1)
LOBBY = Lobby("ec_rooms_windows", (11.0, 6.6, 12), ("granite", "white"), 1.5, .5)
NAMES = ["HALYARD & CO", "TERRACE GRILL", "PALOMA SHOES", "BAY PAPER", "OPTICIAN", "LUGGAGE", "FLORIST", "JUNIPER TEA", "CLAY STREET BOOKS", "TIDELINE", "MERIDIAN TAILORS", "WATCHES", "THE SALAD COUNTER", "NOB & VINE", "COPPER SPOON", "STATIONERS"]


# ------------------------------------------------------------------ the towers

def section(rows, k, gap=.34, deep=1.1):
    """outline of the slabs that are higher than floor k, counter-clockwise; (points, kind of each side): 'w' windows, 's' the slot between two slabs"""
    A = [r for r in rows if r[4] > k]
    if not A:
        return []
    P = []
    n = len(A)
    for i, (y0, y1, x0, x1, _) in enumerate(A):         # up the right side
        P.append((x1, y0 + (gap if i else 0)))
        P.append((x1, y1 - (gap if i < n - 1 else 0)))
        if i < n - 1:
            q = min(x1, A[i + 1][3]) - deep
            P += [(q, y1 - gap), (q, y1 + gap)]
    for i in range(n - 1, -1, -1):                      # down the left side
        y0, y1, x0, x1, _ = A[i]
        P.append((x0, y1 - (gap if i < n - 1 else 0)))
        P.append((x0, y0 + (gap if i else 0)))
        if i:
            q = max(x0, A[i - 1][2]) + deep
            P += [(q, y0 + gap), (q, y0 - gap)]
    return P


def tower(B, rows, seed=1, lit=.42, z0=Z0):
    """rows: (y0, y1, x0, x1, floors) of each slab"""
    cells = Cells(seed, lit)
    tops = sorted({r[4] for r in rows})
    lo = 0
    c = PRE()
    fl = {k: cells.floor() for k in range(max(tops))}
    f = B.fine
    for hi in tops:
        P = section(rows, lo)
        za, zb = z0 + FL * lo, z0 + FL * hi
        for i, a in enumerate(P):
            b = P[(i + 1) % len(P)]
            if math.dist(a, b) < .02:
                continue
            w = Wall(B, a, b)
            top = [r for r in rows if r[4] == hi and (abs(a[1] - b[1]) > .1 and abs((a[1] + b[1]) / 2 - (r[0] + r[1]) / 2) < 1 or abs(a[1] - b[1]) < .1 and min(abs(a[1] - r[0]), abs(a[1] - r[1])) < .5)]
            face(B, w, za, zb, lo, hi, fl, cells, bool(top), i)
        for r in rows:                                  # its roof
            if r[4] == hi:
                y0, y1, x0, x1, _ = r
                R = [(x0 + .3, y0 + .3), (x1 - .3, y0 + .3), (x1 - .3, y1 - .3), (x0 + .3, y1 - .3)]
                with B.paint(col("#8a857b"), 0):
                    B.flat([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], zb, M.roof)
                with B.paint(K1, .02):
                    B.band(R[::-1], [(0, zb), (0, zb + 1.25)], c)
                    B.band(R, [(0, zb + 1.25), (.62, zb + 1.25)], c)
        lo = hi


def face(B, w, za, zb, lo, hi, fl, cells, top, key):
    """one side of a slab over the floors lo to hi"""
    c, f = PRE(), B.fine
    if w.L < 2.3:
        with B.paint(K3, .02):
            w.rect(0, w.L, za, zb + (1.25 if top else 0), c)
        return
    m = .42 if w.L < 9 else .55                          # the plain pier at the corner
    n = round((w.L - 2 * m) / 1.25)
    p = (w.L - 2 * m) / n
    e = -.40                                             # plane of the glass
    for k in range(lo, hi):
        z = Z0 + FL * k if za == Z0 + FL * lo else za + FL * (k - lo)
        row, c0 = fl[k]
        with B.paint((.80, .84, .88), .04):
            q = max(1, round((w.L - 2 * m) / 3.75))
            for j in range(q):
                a, b = m + (w.L - 2 * m) * j / q, m + (w.L - 2 * m) * (j + 1) / q
                w.rect(a, b, z + .82, z + FL - .50, M.tower_windows, e, cells.office(row, (c0 + key * 3 + j * 2) % 14, max(.5, (b - a) / 1.75)))
        with B.paint(K2, .03):                           # the band between two rows of windows
            w.rect(0, w.L, z + FL - .50, z + FL + (.82 if k < hi - 1 else 1.25 if top else 0), c, -.10)
            if k == lo:
                w.rect(0, w.L, z, z + .82, c, -.10)
        with B.paint(K3, .02):
            w.slab(m, w.L - m, z + .80, z + .82, e, -.10, c, "T")
            w.slab(m, w.L - m, z + FL - .50, z + FL - .48, e, -.10, c, "B")
    zt = zb + (1.42 if top else 0)
    with B.paint(K1, .025):
        for u0, u1 in ((0, m), (w.L - m, w.L)):          # corners
            w.slab(u0, u1, za, zt, e, 0, c, "FLR" + ("T" if top else ""))
        r = .235
        S = [(-r, e), (-r, -.05), (-r + .05, 0), (-.075, 0), (-.045, -.10), (.045, -.10), (.075, 0), (r - .05, 0), (r, -.05), (r, e)] if f else [(-r, e), (-r + .03, 0), (r - .03, 0), (r, e)]
        for j in range(1, n):                            # piers with a groove, all the way up
            u = m + p * j
            for (a, d), (b, g) in zip(S, S[1:]):
                B.raw([w.P(u + a, za, d), w.P(u + b, za, g), w.P(u + b, zt, g), w.P(u + a, zt, d)], [[0, 1, 2, 3]], [[(u + a, za), (u + b, za), (u + b, zt), (u + a, zt)]], c)
            if top:
                B.raw([w.P(u + a, zt, d) for a, d in S], [list(range(len(S)))[::-1]] if False else [list(range(len(S)))], [[(u + a, d) for a, d in S]], c)


# ------------------------------------------------------------------ green

TONES = ("#3f5a2a", "#4d6b33", "#35502a", "#5c7a3c", "#6a7f42")


def bush(B, c, r, seed, flat=.8, n=None, size=.16):
    R = random.Random(seed)
    m = GREENS()
    x, y, z = c
    if not B.fine:
        with B.paint(raw(TONES[seed % 5], .8), .1):
            B.sphere((x, y, z + r * flat * .8), r * .95, m, 6, 4, sz=flat)
        return
    with B.paint(raw(TONES[0], .55), .1):
        B.sphere((x, y, z + r * flat * .8), r * .70, m, 7, 5, sz=flat)
    for i in range(n or int(46 * r * r + 26)):
        a, h = R.uniform(0, 2 * math.pi), R.uniform(-.55, 1)
        q = math.sqrt(max(0, 1 - h * h))
        d = Vector((q * math.cos(a), q * math.sin(a), h * flat))
        leaf(B, Vector((x, y, z + r * flat * .8)) + d * r * R.uniform(.70, 1.08), d, size * R.uniform(.8, 1.7), R)


def leaf(B, p, d, L, R, tones=TONES):
    t = (d + Vector((R.uniform(-.7, .7), R.uniform(-.7, .7), R.uniform(-.2, .8)))).normalized()
    s = t.cross(Vector((R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-1, 1)))).normalized()
    v = [p - t * L * .5, p + s * L * .36, p + t * L * .7, p - s * L * .36]
    with B.paint(raw(R.choice(tones), R.uniform(.7, 1.2)), 0):
        B.raw(v, [[0, 1, 2, 3], [3, 2, 1, 0]], [[(0, 0)] * 4] * 2, GREENS())


def vines(B, w, u0, u1, z, d, seed, drop=1.5):
    """ivy that hangs out of a planter over its front: strands of leaves that cover each other, and shrubs behind them"""
    R = random.Random(seed)
    if not B.fine:
        with B.paint(raw(TONES[seed % 5], .75), .1):
            w.slab(u0 + .2, u1 - .2, z - drop * .55, z + .16, d + .01, d + .10, GREENS(), "FBLR")
        return
    u, m, reach = u0, GREENS(), drop * .5
    while u < u1:
        reach = min(drop, max(.15, reach + R.uniform(-.38, .38)))       # neighbours hang about as far down
        n = int(reach / .115) + 2
        for k in range(n):
            t = k / n
            p = Vector(w.P(u + R.uniform(-.09, .09), z + .12 - (reach + .12) * t, d + .07 + .10 * (1 - t) * R.random()))
            L = R.uniform(.15, .27) * (1 - .35 * t)
            a, b = R.uniform(-.8, .8), R.uniform(-.9, .1)
            e = Vector((w.t.x, w.t.y, 0)) * math.cos(a) + Vector((w.n.x, w.n.y, 0)) * math.sin(a)
            q = Vector((w.n.x, w.n.y, 0)) * math.sin(b) * -1 + Vector((0, 0, -1)) * math.cos(b)
            v = [p - e * L * .5, p + q * L * .62, p + e * L * .5, p - q * L * .45]
            if (v[1] - v[0]).cross(v[2] - v[1]).dot(Vector((w.n.x, w.n.y, 0))) < 0:
                v = v[::-1]
            with B.paint(raw(R.choice(TONES), R.uniform(.55, 1.15) * (1 - .25 * t)), 0):
                B.raw(v, [[0, 1, 2, 3]], [[(0, 0)] * 4], m)
        u += R.uniform(.10, .20)
    u = u0 + .2
    while u < u1:
        r = R.uniform(.24, .46)
        bush(B, w.P(u, z - .08, d - .42), r, R.randrange(9999), .8, 14, .16)
        u += R.uniform(.55, 1.2)


# ------------------------------------------------------------------ the shops

G = [.30]           # the floor of the shops, set by block()


def apron(B, ring, name, out=8.0, step=4.0, whole=None, own=None):
    """paving from the glass out to the sidewalk: the ground under a replaced building is open, also in front of the new walls. It has the height of the game's ground at its edge and lies a little below.
    `own`: where the house lays a paving of its own; this one stops there without a border"""
    from classic import ground_gaps, ground_tree
    t = ground_tree(name)
    P = orient(ring)
    W = whole.union(P) if whole else P
    A = ground_gaps(name, W.buffer(out, join_style=2).difference(P.buffer(-3.2, join_style=2)))
    if own is not None:
        A = A.difference(own)
    S = []
    for e in [r for g in getattr(A, "geoms", [A]) for r in (g.exterior, *g.interiors)]:
        for i in range(int(e.length / .7)):
            q = e.interpolate(i * .7)
            h = t.ray_cast(Vector((q.x, q.y, 3.0)), Vector((0, 0, -1)))[0]
            if h and h.z < 1.6:
                S.append((q.x, q.y, h.z))
    S = np.array(S)

    def z(x, y):
        w = 1 / ((S[:, 0] - x) ** 2 + (S[:, 1] - y) ** 2 + .05) ** 1.5
        return float((w * S[:, 2]).sum() / w.sum()) - .02
    # paving of the city's sidewalk colour inside a border of dark granite, so the seam with the city's ground reads as meant: 30 cm of it
    # lie under the edge of the ground (ground_gaps reaches that far under it), 30 cm are seen
    edge = A.difference(A.buffer(-.60, join_style=2))
    if own is not None:                                   # no border against the house's own paving: the two meet
        edge = edge.difference(own.buffer(.65, join_style=2))
    for part, tint, mat in ((A.buffer(-.60, join_style=2), col("#959189"), M.stone), (edge, col("#57544f"), M.granite)):
        x0, y0, x1, y1 = part.bounds
        with B.paint(tint, .02):
            for i in range(int((x1 - x0) / step) + 1):
                for j in range(int((y1 - y0) / step) + 1):
                    q = part.intersection(sbox(x0 + i * step, y0 + j * step, x0 + (i + 1) * step, y0 + (j + 1) * step))
                    for g in getattr(q, "geoms", [q]):
                        if g.geom_type != "Polygon" or g.area < .005:
                            continue
                        for t in tessellate_polygon([[Vector((x, y, 0)) for x, y in r] for r in [list(orient(g).exterior.coords)[:-1]] + [list(h.coords)[:-1] for h in orient(g).interiors]]):
                            rr = [c for r in [list(orient(g).exterior.coords)[:-1]] + [list(h.coords)[:-1] for h in orient(g).interiors] for c in r]
                            v = [rr[k] for k in t]
                            if (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[2][0] - v[0][0]) * (v[1][1] - v[0][1]) < 0:
                                v = v[::-1]
                            B.raw([(x, y, z(x, y)) for x, y in v], [[0, 1, 2]], [[(x, y) for x, y in v]], mat)


def bays_(L, step=6.3):
    n = max(1, round(L / step))
    return n, L / n


def shopfront(B, w, u0, u1, d, key, name):
    """glass from pier to pier under the first floor, set back"""
    z0, z1 = G[0], 3.45
    s = Store((key, "ec"), (u0 + u1) / 2, z0, name)
    R = random.Random(repr((key, "f")))
    dr = 1.9
    side = R.random() < .5
    a, b = (u0 + dr, u1) if side else (u0, u1 - dr)
    q = (u0, u0 + dr) if side else (u1 - dr, u1)
    with B.paint(K3, .02):
        w.rect(u0, u1, z1, 3.98, CON(), d)
        w.rect(u0, u1, -.9, z0, CON(), d)
        w.slab(a, b, z0, z0 + .38, d, d + .10, CON(), "FTLR")
    B.window(w, a, b, z0 + .38, z1, d, s, TIN(), BRONZE, tuple((i + 1) / 3 for i in range(2)), (.80,), .06, .10, None, .05)
    B.window(w, *q, z0, z1, d - .02, s, TIN(), BRONZE, (.5,), (.80,), .08, .10, None, .10)
    if B.fine:
        with B.paint(raw("#8c8f92"), 0):
            for g in (-.12, .12):
                m = (q[0] + q[1]) / 2 + g
                B.cyl(w.P(m, z0 + .8, d + .14), w.P(m, z0 + 1.7, d + .14), .016, .016, TIN(), 6, True, True)
        if name:
            h = .26
            with B.paint(raw("#e9e4d6"), 0):
                letters(B, w, name, (a + b) / 2 - len(name) * h * .36, z1 + .12, h, d + .01, d + .05, TIN(), TIN(), back=False)


def street(B, w, key, names, lobby=False, plant=True, one=False):
    """a side of the block at the street: piers, shops behind them, the first floor of concrete with deep windows, planters on its edge"""
    c, f = CON(), B.fine
    if w.L < 1.2:
        with B.paint(K1, .02):
            w.rect(0, w.L, -1, Z0 + 1.1, c)
        return
    n, p = bays_(w.L)
    back = -2.1
    for i in range(n):
        a, b = p * i, p * (i + 1)
        r = random.Random(repr((key, i)))
        # ground: sides of the piers, the shop, the soffit
        if lobby:
            glass_wall(B, w, LOBBY, a + .45, b - .45, G[0], 3.98, 4, TIN(), BRONZE, doors=(1, 2) if i % 2 == 0 else (), rails=(2.75,), key=key, d=back, bar=.06, deep=.12, L=w.L, off=a, dh=2.6)
            with B.paint(K3, 0):
                w.rect(a, b, -.9, G[0], c, back)
        elif p > 3.2:
            shopfront(B, w, a + .45, b - .45, back, (key, i), names.pop() if names and r.random() < .6 else None)
        else:
            with B.paint(K3, .02):
                w.rect(a, b, -.9, 3.98, c, back)
        with B.paint(col("#8f887b"), .02):
            w.slab(a, b, 3.98, 4.0, back, 0, c, "B")
        if f:
            for u in (a + p * .3, a + p * .7):
                with B.paint((1, 1, 1), 0):
                    q = [w.P(u + .09 * math.cos(k * math.pi / 4), 3.972, back / 2 + .09 * math.sin(k * math.pi / 4)) for k in range(8)]
                    B.raw(q if (Vector(q[1]) - Vector(q[0])).cross(Vector(q[2]) - Vector(q[1])).z < 0 else q[::-1], [list(range(8))], [[(0, 0)] * 8], LAMP())
        if one:
            continue
        # the first floor
        ho = []
        if p > 3.2:
            m = p / 2
            ho = [(a + .55, a + m - .22, 4.95, 6.85), (a + m + .22, b - .55, 4.95, 6.85)]
        with B.paint(K1 if r.random() < .5 else K2, .02):
            B.opening(w, (a, b), (4.42, Z0 - .32), ho, c, 0, .55)
        if f and i:
            with B.paint(K3, 0):
                w.rect(a - .008, a + .008, 4.42, Z0 - .32, DARK(), .003)
        for h in ho:
            B.window(w, *h, -.55, SHOPS(lit=.75), TIN(), BRONZE, (.5,), (), .06, .07, None, .05)
            if f:
                with B.paint(K2, 0):
                    w.slab(h[0] - .04, h[1] + .04, h[2] - .10, h[2], -.05, .07, c, "FTBLR")
    with B.paint(K2, .02):
        w.slab(0, w.L, 3.98, 4.42, -.02, .14, c, "FTB")   # edge of the floor
        for i in range(n + 1):                             # piers
            u = p * i
            a, b = max(0, u - .45), min(w.L, u + .45)
            w.slab(a, b, -.9, 3.98, back, .06, c, "FLR")
            if f:
                w.slab(a - (.03 if a > 0 else 0), b + (.03 if b < w.L else 0), -.9, G[0] + .10, back, .09, c, "FTLR")
        # planters on the edge
        e = .62 if plant else .10
        zt = ZL + .30 if one else Z0
        w.slab(0, w.L, zt - .32, zt + 1.02, -.02, e, c, "FBT")
        w.slab(0, w.L, zt, zt + 1.02, -.75, -.74, c, "")
        for u, k in ((0, 0), (w.L, 1)):
            q = [w.P(u, zt - .32, -.02), w.P(u, zt - .32, e), w.P(u, zt + 1.02, e), w.P(u, zt + 1.02, -.02)]
            B.raw(q if k == 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (e, 0), (e, 1.3), (0, 1.3)]], c)
        if f:
            with B.paint(K3, 0):
                for i in range(n * 2 + 1):
                    u = w.L * i / (n * 2)
                    w.rect(max(0, u - .008), min(w.L, u + .008), zt - .32, zt + 1.02, DARK(), e + .002)
    if plant:
        R = random.Random(repr((key, "v")))
        u = .5
        while u < w.L - 1.5:
            q = min(w.L - .3, u + R.uniform(2.5, 9))
            if R.random() < .62:
                vines(B, w, u, q, zt + 1.02, e, R.randrange(9999), R.uniform(.5, 2.0))
            u = q + R.uniform(.6, 3)


def rooflet(B, ring, z=ZR, h=1.0, hole=None):
    """a flat roof on its own over the promenade"""
    g = orient(Polygon(ring, [hole] if hole else []))
    R = [list(g.exterior.coords)[:-1]] + [list(q.coords)[:-1] for q in g.interiors]
    with B.paint(col("#7f7a70"), 0):
        B.flat(R, z, M.roof)
    with B.paint(K3, .02):
        B.flat(R, z - h, CON(), up=False)
    with B.paint(K2, .02):
        for q in R:
            B.band(q, [(0, z - h), (0, z + .12), (-.3, z + .12), (-.3, z)], CON())


def terrace(B, ring, names):
    """a terrace on the first floor with shops below it, open to the plaza; the last side stands against the house"""
    P = ring
    for i in range(len(P) - 1):
        street(B, Wall(B, P[i], P[i + 1]), ("t", i), names, one=True)
    deck(B, [P], ZL + .3, "#867c70")
    R = random.Random(4)
    g = Polygon(P).buffer(-2.0)
    x0, y0, x1, y1 = g.bounds
    from shapely.geometry import Point
    for i in range(400):
        x, y = R.uniform(x0, x1), R.uniform(y0, y1)
        if g.contains(Point(x, y)):
            pot(B, x, y, ZL + .3, R.uniform(.7, 1.1), i)
            g = g.difference(Point(x, y).buffer(4.5))
            if g.is_empty:
                break


def lotus(B, x, y, n=8):
    """the flower on its column, as the lidar has it: two ribs to a petal that cross those of its neighbours"""
    Q = [(1.1, 0, 12.6), (2.0, 0, 15.6), (3.0, 3, 16.9), (4.0, 8, 17.5), (5.0, 14.5, 18.2), (6.0, 23, 19.1), (6.6, 30, 19.8), (7.15, 38, 20.4), (7.65, 45, 20.8)]
    with B.paint(col("#c9c4b8"), .02):
        round_(B, x, y, 0, [(.62, 0), (.62, 11.4), (1.25, 12.4), (1.35, 13.0), (0, 13.1)], 16 if B.fine else 8)
        for i in range(n):
            for s in (-1, 1):
                P = [Vector((x + r * math.cos(math.radians(360 / n * i + s * a)), y + r * math.sin(math.radians(360 / n * i + s * a)), z)) for r, a, z in Q]
                for p, q in zip(P, P[1:]):
                    beam(B, p, q, .30, .42, CON(), chamfer=0, ext=.05)


def deck(B, rings, z=Z0, tint="#8e8478"):
    with B.paint(col(tint), .02):
        B.flat(rings, z, M.stone)


def slab_(B, r, z0, z1, mat=None, tint=K1, faces="xXyYzZ"):
    x0, y0, x1, y1 = r
    with B.paint(tint, .02):
        B.box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0), mat or CON(), faces=faces)


def ring_(r, k=0.0):
    x0, y0, x1, y1 = r
    return [(x0 + k, y0 + k), (x1 - k, y0 + k), (x1 - k, y1 - k), (x0 + k, y1 - k)]


def hall_box(B, r, sides="SENW", hi=None, pent=None, key=0, inset=3.0):
    """shops on the promenade: glass set back under a roof whose edge is an open grille of beams. sides: which have the grille (S = -Y, E = +X, N = +Y, W = -X)"""
    c, f = CON(), B.fine
    O = ring_(r)
    k = lambda q: inset if q in sides else 0.0
    I = [(r[0] + k("W"), r[1] + k("S")), (r[2] - k("E"), r[1] + k("S")), (r[2] - k("E"), r[3] - k("N")), (r[0] + k("W"), r[3] - k("N"))]
    zb = ZR - 1.0
    for i, s in enumerate("SENW"):
        a, b = O[i], O[(i + 1) % 4]
        w = Wall(B, a, b)
        g = Wall(B, I[i], I[(i + 1) % 4])
        n, p = bays_(g.L, 5.2)
        for j in range(n):                              # glass and piers of the promenade
            u0, u1 = p * j + .3, p * (j + 1) - .3
            st = Store((key, i, j), (u0 + u1) / 2, Z0)
            B.window(g, u0, u1, Z0 + .1, zb - .1, -.12, st, TIN(), BRONZE, (.333, .667), (), .07, .09, None, .05)
        with B.paint(K1, .02):
            for j in range(n + 1):
                u = p * j
                g.slab(max(0, u - .3), min(g.L, u + .3), Z0, zb, -.14, .06, c, "FLR")
            g.slab(0, g.L, Z0, Z0 + .1, -.14, .02, c, "FT")
            g.slab(0, g.L, zb - .1, ZR, -.14, 0, c, "FB")
        if s not in sides:
            continue
        with B.paint(K2, .02):
            w.slab(0, w.L, zb, ZR, -.55, 0, c, "FTB")    # the edge beam
            q = Wall(B, w.P(w.L - .55, 0, -.55)[:2], w.P(.55, 0, -.55)[:2])
            q.rect(0, q.L, zb, ZR, c)
            m = round(g.L / 1.5)
            o = inset if "WSEN"[i] in sides else 0.0     # where the glass begins along this side
            for j in range(m + 1):                       # ribs, open between them
                u = o + g.L * j / m
                w.slab(max(o, u - .22), min(o + g.L, u + .22), zb + .15, ZR - .02, -inset, -.55, c, "LRTB")
    with B.paint(col("#7f7a70"), 0):
        B.flat([I], ZR, M.roof)
        B.flat([I], zb, DARK(), up=False)
    with B.paint(K1, .02):
        B.band(I, [(0, ZR), (0, ZR + .28), (-.3, ZR + .28), (-.3, ZR)], c)
    if hi:
        x0, y0, x1, y1, z1 = hi
        H = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for i in range(4):
            w = Wall(B, H[i], H[(i + 1) % 4])
            n, p = bays_(w.L, 3.4)
            ho = [(p * j + .4, p * (j + 1) - .4, ZR + 1.1, ZR + 3.2) for j in range(n)]
            with B.paint(K1, .02):
                B.opening(w, (0, w.L), (ZR, z1), ho, c, 0, .5)
            for h in ho:
                B.window(w, *h, -.5, SHOPS(lit=.55), TIN(), BRONZE, (.5,), (), .06, .07, None, .05)
            with B.paint(K2, .02):
                w.slab(0, w.L, z1 - .7, z1 + .5, 0, .22, c, "FTB")
        with B.paint(col("#7f7a70"), 0):
            B.flat([H], z1, M.roof)
        with B.paint(K1, .02):
            B.band(H, [(.22, z1 + .5), (-.2, z1 + .5), (-.2, z1)], c)
    if pent:
        x0, y0, x1, y1, z0, z1 = pent
        slab_(B, (x0, y0, x1, y1), z0, z1, M.metal, col("#8d8c86"), "xXyYZ")
        if f:
            for i in range(int((y1 - y0) / 1.2)):
                for x, s in ((x0, -1), (x1, 1)):
                    slab_(B, (x - .03, y0 + .3 + i * 1.2, x + .03, y0 + .9 + i * 1.2), z0 + .5, z1 - .5, M.metal, col("#6d6c68"), "xX")
    r_ = random.Random(key * 7 + 3)
    if not hi:
        for i in range(5):                               # machines on the roof
            x, y = r_.uniform(I[0][0] + 3, I[1][0] - 3), r_.uniform(I[0][1] + 3, I[2][1] - 3)
            a, b, h = r_.uniform(.8, 2.4), r_.uniform(.8, 2.0), r_.uniform(.7, 1.6)
            slab_(B, (x - a, y - b, x + a, y + b), ZR, ZR + h, M.metal, col("#a5a49c"), "xXyYZ")


def pot(B, x, y, z, r, seed, h=.85, plant=1.0):
    """round planter of concrete"""
    with B.paint(K2, .03):
        B.lathe([(r * .82, 0), (r, h * .9), (r, h), (r - .10, h), (r - .12, h - .12)], CON(), 14 if B.fine else 8, x=x, y=y, z=z) if False else round_(B, x, y, z, [(r * .84, 0), (r, h * .85), (r, h), (r - .12, h), (r - .12, h - .15), (0, h - .15)], 14 if B.fine else 8)
    q = random.Random(seed)
    for i in range(3 if B.fine else 1):
        a, k = q.uniform(0, 6.28), 0 if i == 0 else r * .42
        bush(B, (x + k * math.cos(a), y + k * math.sin(a), z + h - .25 + (.35 * i * r if plant > 1 else 0)), r * (.80 if i else .95) * (plant if i == 0 else .9), seed + i, 1.05, int(52 * r) + 12, .26)


def round_(B, x, y, z, prof, seg=14, mat=None):
    """turned body"""
    m = mat or CON()
    for (r0, a), (r1, b) in zip(prof, prof[1:]):
        for i in range(seg):
            t0, t1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
            c0, s0, c1, s1 = math.cos(t0), math.sin(t0), math.cos(t1), math.sin(t1)
            q = [(x + r0 * c0, y + r0 * s0, z + a), (x + r0 * c1, y + r0 * s1, z + a), (x + r1 * c1, y + r1 * s1, z + b), (x + r1 * c0, y + r1 * s0, z + b)]
            uv = [(t0 * r0, a), (t1 * r0, a), (t1 * r1, b), (t0 * r1, b)] if abs(b - a) > .02 else [(p[0], p[1]) for p in q]
            if r0 < 1e-6:
                q, uv = q[1:], uv[1:]
            elif r1 < 1e-6:
                q, uv = q[:3], uv[:3]
            B.raw(q, [list(range(len(q)))], [uv], m)


def bridge(B, r, z, axis="x", plants=True, key=1, clear=4.9):
    """a way over the street: deep edges of concrete, planters along them"""
    x0, y0, x1, y1 = r
    c = CON()
    h = 1.05
    P = [((x0, y0), (x1, y0)), ((x1, y1), (x0, y1))] if axis == "x" else [((x1, y0), (x1, y1)), ((x0, y1), (x0, y0))]
    zb = max(clear, z - 1.5)
    for i, (a, b) in enumerate(P):
        w = Wall(B, a, b)
        with B.paint(K1, .02):
            w.slab(0, w.L, zb, z + h, -.5, 0, c, "FTB")
            q = Wall(B, w.P(w.L, 0, -.5)[:2], w.P(0, 0, -.5)[:2])
            q.rect(0, q.L, z, z + h, c)
        if B.fine:
            with B.paint(K3, 0):
                n = round(w.L / 3)
                for j in range(n + 1):
                    u = w.L * j / n
                    w.rect(max(0, u - .008), min(w.L, u + .008), zb, z + h, DARK(), .002)
            with B.paint(K2, .02):
                w.slab(0, w.L, zb + .35, zb + .45, 0, .04, c, "FTB")
        if plants:
            R = random.Random(key * 10 + i)
            vines(B, w, .8, w.L - .8, z + h, 0, R.randrange(999), .9)
    with B.paint(col("#8e8478"), .02):
        B.flat([ring_(r)], z, M.stone)
    with B.paint(K3, .02):
        B.flat([ring_(r)], zb + .25, c, up=False)
        n = round((x1 - x0 if axis == "x" else y1 - y0) / 2.4)
        for j in range(1, n):                            # ribs below
            t = j / n
            q = (x0 + (x1 - x0) * t - .15, y0 + .5, x0 + (x1 - x0) * t + .15, y1 - .5) if axis == "x" else (x0 + .5, y0 + (y1 - y0) * t - .15, x1 - .5, y0 + (y1 - y0) * t + .15)
            slab_(B, q, zb + .02, zb + .27, c, K3, "xXyYz")
    if plants:
        for k in range(int((x1 - x0) / 4.5)) if axis == "x" else ():
            for y in (y0 + 1.7, y1 - 1.7):
                pot(B, x0 + 2.2 + 4.5 * k, y, z, .95, key * 31 + k)


def canopy(B, r, z, name=None, side="N", posts=True):
    """roof of glass over the way in, on ribs of steel; the name of the house on its front beam"""
    x0, y0, x1, y1 = r
    f = B.fine
    m, g = TIN(), plain("lm_canopyglass", "#b9cdca", .08, 0)
    with B.paint(raw("#a9c4c0"), .03):
        n, k = 5, 4
        for i in range(n):
            for j in range(k):
                a, b, c, d = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n, y0 + (y1 - y0) * j / k, y0 + (y1 - y0) * (j + 1) / k
                q = [(a + .02, c + .02, z), (b - .02, c + .02, z), (b - .02, d - .02, z), (a + .02, d - .02, z)]
                B.raw(q, [[0, 1, 2, 3]], [[(0, 0)] * 4], g)
                B.raw([(x, y, z - .02) for x, y, _ in q][::-1], [[0, 1, 2, 3]], [[(0, 0)] * 4], g)
    with B.paint(raw("#3a3a3a"), 0):
        for i in range(6):
            x = x0 + (x1 - x0) * i / 5
            B.box((x, (y0 + y1) / 2, z - .16), (.10, y1 - y0, .24), m, faces="xXyYzZ")
        for y in (y0, y1):
            B.box(((x0 + x1) / 2, y, z - .20), (x1 - x0 + .2, .16, .40), m, faces="xXyYzZ")
        for j in range(1, 4):
            y = y0 + (y1 - y0) * j / 4
            B.box(((x0 + x1) / 2, y, z - .07), (x1 - x0, .06, .10), m, faces="yYz")
        ye = y1 if side == "N" else y0
        s = 1 if side == "N" else -1
        for x in (x0 + .4, x1 - .4) if posts else ():
            B.cyl((x, ye - s * .8, -.6), (x, ye - s * .8, z - .3), .11, .11, m, 10)
    if name and f:
        w = Wall(B, (x1, ye), (x0, ye)) if side == "N" else Wall(B, (x0, ye), (x1, ye))
        with B.paint(raw("#d6d2c6"), 0):
            h = .42
            wd = min(w.L - 1.2, len(name) * h * .74)
            letters(B, w, name, w.L / 2 - wd / 2, z + .04, h, .02, .08, TIN(), TIN(), width=wd)


def well(B, r, seed=1, sculpture=True):
    """the open court down to the street: galleries round it, trees, something of black steel that stands up through it"""
    x0, y0, x1, y1 = r
    c = CON()
    P = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]          # seen from inside
    for i in range(4):
        w = Wall(B, P[i], P[(i + 1) % 4])
        n, p = bays_(w.L, 4)
        with B.paint(K1, .02):
            w.slab(0, w.L, Z0 - .5, Z0 + .95, -.25, .0, c, "FT")
            w.slab(0, w.L, ZL - .5, ZL + .95, -.02, .0, c, "FTB")
            w.rect(0, w.L, Z0 + .0, Z0 + .95, c, 0)
            q = Wall(B, w.P(w.L, 0, -.25)[:2], w.P(0, 0, -.25)[:2])
            q.rect(0, q.L, Z0, Z0 + .95, c)
            for j in range(n + 1):
                u = p * j
                w.slab(max(0, u - .25), min(w.L, u + .25), 0, Z0 - .5, -1.6, -.03, c, "FLR")
        for j in range(n):
            for a, b in ((.1, ZL - .5), (ZL + .95, Z0 - .5)):
                w.rect(p * j + .25, p * (j + 1) - .25, a, b, SHOPS_M(), -1.6, SHOPS(lit=.8))
    with B.paint(col("#7d6a58"), .02):
        B.flat([ring_(r, -1.6)], .12, M.stone)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i, (x, y) in enumerate(((x0 + 2, y0 + 2.2), (x1 - 2, y1 - 2.2), (x0 + 2, y1 - 2.4), (x1 - 2, y0 + 2.4))):
        with B.paint(raw("#4a3c2e"), 0):
            B.cyl((x, y, 0), (x, y, 3.0 + i * .3), .09, .06, GREENS(), 6)
        bush(B, (x, y, 2.4 + i * .3), 1.25, seed * 9 + i, 1.0, 110, .20)
    if sculpture:
        R = random.Random(seed)
        with B.paint(raw("#141414"), 0):
            B.cyl((cx, cy, 0), (cx, cy, 13.5), .28, .20, IRON(), 8, False, True)
            for i in range(26):
                z = 3 + i * .42
                a = R.uniform(0, 6.283)
                L, h = R.uniform(.5, 1.25), R.uniform(.5, 1.4)
                d = Vector((math.cos(a), math.sin(a)))
                t = Vector((-d.y, d.x))
                q = [Vector((cx, cy)) + d * .1 - t * .035, Vector((cx, cy)) + d * L - t * .035, Vector((cx, cy)) + d * L + t * .035, Vector((cx, cy)) + d * .1 + t * .035]
                B.prism([tuple(p) for p in q], z, z + h, IRON(), smooth=False)


def SHOPS_M():
    from classic import rooms_mat
    return rooms_mat()


def spiral(B, x, y, r, z0, z1, a0=0, turns=1.0, wd=1.7):
    """ramp round an open middle, with a parapet"""
    n = 26 if B.fine else 12
    c = CON()
    P = lambda i, q: (x + q * math.cos(math.radians(a0) + 2 * math.pi * turns * i / n), y + q * math.sin(math.radians(a0) + 2 * math.pi * turns * i / n))
    for i in range(n):
        za, zb = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        a, b, e, g = P(i, r - wd), P(i, r), P(i + 1, r), P(i + 1, r - wd)
        with B.paint(col("#8e8478"), .02):
            B.quad((*a, za), (*b, za), (*e, zb), (*g, zb), M.stone)
        with B.paint(K2, .01):
            for (p, q), k in (((b, e), 1), ((g, a), 0)):
                zp, zq = (za, zb) if k else (zb, za)
                B.quad((*p, zp - .45), (*q, zq - .45), (*q, zq + 1.0), (*p, zp + 1.0), c)
                m = [Vector((p[0], p[1])), Vector((q[0], q[1]))]
                o = [Vector((x, y)) + (v - Vector((x, y))) * ((r - .16) / r if k else (r - wd + .16) / (r - wd)) for v in m]
                B.quad((*o[1], zq + 0), (*o[0], zp + 0), (*o[0], zp + 1.0), (*o[1], zq + 1.0), c)
                B.quad((*m[0], zp + 1.0), (*m[1], zq + 1.0), (*o[1], zq + 1.0), (*o[0], zp + 1.0), c)
            B.quad((*g, zb - .45), (*e, zb - .45), (*b, za - .45), (*a, za - .45), c)


def pergola(B, r, z, n, axis="x"):
    """beams from the tower out to the edge over the street, open to the sky"""
    x0, y0, x1, y1 = r
    for i in range(n + 1):
        t = i / n
        q = (x0 + (x1 - x0) * t - .25, y0, x0 + (x1 - x0) * t + .25, y1) if axis == "x" else (x0, y0 + (y1 - y0) * t - .25, x1, y0 + (y1 - y0) * t + .25)
        slab_(B, q, z - .9, z, None, K2)


# ------------------------------------------------------------------ one block

def block(B, D):
    """all of a block by its measures D"""
    names = NAMES[D["shift"]:] + NAMES[:D["shift"]]
    base = orient(Polygon(D["base"]))
    G[0] = D.get("g", .30)
    apron(B, base, D["name"], whole=Polygon(D["foot"]))
    P = list(base.exterior.coords)[:-1]
    lob = D.get("lobby", ())
    for i, a in enumerate(P):
        b = P[(i + 1) % len(P)]
        w = Wall(B, a, b)
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if any(x0 <= m[0] <= x1 and y0 <= m[1] <= y1 for x0, y0, x1, y1 in lob):
            tall(B, w, i, D.get("gates", ()))
        else:
            street(B, w, i, names)
    # the promenade, less all that is open or stands on it
    d = base
    for r in [*D["wells"], *D.get("low", ())]:
        d = d.difference(sbox(*r))
    T = Polygon(section(D["rows"], 0))
    d = d.difference(T.buffer(-.6)).simplify(.01)
    for g in getattr(d, "geoms", [d]):
        if g.area > .5:
            g = orient(g)
            deck(B, [list(g.exterior.coords)[:-1]] + [list(q.coords)[:-1] for q in g.interiors])
    for r in D.get("low", ()):                            # terraces of the first floor
        deck(B, [ring_(r)], ZL, "#867c70")
        q = ring_(r)
        for i in range(4):                                # walls up to the promenade
            w = Wall(B, q[(i + 1) % 4], q[i])
            with B.paint(K1, .02):
                w.slab(0, w.L, ZL, Z0 + 1.0, -.22, 0, CON(), "FT")
                Wall(B, q[i], q[(i + 1) % 4]).rect(0, w.L, Z0, Z0 + 1.0, CON(), .22)
    for i, r in enumerate(D["wells"]):
        well(B, r, D["shift"] + i, D.get("sculpture", True))
    tower(B, D["rows"], D["seed"], D.get("lit", .42))
    for i, h in enumerate(D["boxes"]):
        hall_box(B, h["r"], h.get("sides", "SENW"), h.get("hi"), h.get("pent"), D["shift"] * 3 + i)
    for i, (r, z, ax, pl) in enumerate(D.get("bridges", ())):
        bridge(B, r, z, ax, pl, D["shift"] + i)
    for a in D.get("canopies", ()):
        canopy(B, *a)
    for a in D.get("roofs", ()):
        rooflet(B, *a)
    for a in D.get("terraces", ()):
        terrace(B, a, names)
    for a in D.get("spirals", ()):
        spiral(B, *a)
    for a in D.get("pergolas", ()):
        pergola(B, *a)
    for i, (x, y, r) in enumerate(D.get("pots", ())):
        pot(B, x, y, D.get("potz", Z0), r, D["shift"] * 50 + i, .85, 1.25)
    if D.get("extra"):
        D["extra"](B, D)


def tall(B, w, key, gates=()):
    """the way into the tower: glass two storeys high between piers"""
    c = CON()
    n, p = bays_(w.L, 5.6)
    if w.L < 2:
        with B.paint(K1, .02):
            w.rect(0, w.L, -1, Z0, c)
        return
    for i in range(n):
        a, b = p * i + .4, p * (i + 1) - .4
        glass_wall(B, w, LOBBY, a, b, G[0], 6.72, 4, TIN(), BRONZE, doors=(1, 2) if i % 2 == n // 2 % 2 else (), rails=(2.75, 4.7), key=key, d=-.6, bar=.06, deep=.14, L=w.L, off=a, dh=2.6)
        with B.paint(K3, 0):
            w.rect(a, b, -1, G[0], c, -.6)
    with B.paint(K2, .02):
        for i in range(n + 1):
            u = p * i
            w.slab(max(0, u - .4), min(w.L, u + .4), -1, 6.72, -.62, .1, c, "FLR")
        x = lambda p: (Vector(p) - Vector(w.P(0, 0, 0)[:2])).dot(Vector(w.P(1, 0, 0)[:2]) - Vector(w.P(0, 0, 0)[:2]))
        g = sorted(sorted((x(p), x(q))) for p, q in gates)
        g = [(a, b) for a, b in g if 0 < a and b < w.L and abs(w.P(a, 0, 0)[1] - gates[0][0][1]) < .1]
        u = 0
        for a, b in g:                      # a way out onto a footbridge: the parapet ends left and right of it
            w.slab(u, a, 6.72, Z0 + 1.0, -.62, .02, c, "FTBLR")
            w.slab(a, b, 6.72, Z0 + .008, -.62, .02, c, "FTB")
            u = b
        w.slab(u, w.L, 6.72, Z0 + 1.0, -.62, .02, c, "FTBLR" if g else "FTB")
    for a, b in g:                          # the joint between the house and the bridge under a plate of steel, worn bright
        with B.paint(col("#6d6b67"), .03):
            w.slab(a, b, Z0 + .008, Z0 + .02, -.16, .10, TIN(), "FTB")


def hull(B, D):
    C = far_mat()
    lo = 0
    rows = D["rows"]
    for hi in sorted({r[4] for r in rows}):
        A = [r for r in rows if r[4] > lo]
        u = Polygon()
        for y0, y1, x0, x1, _ in A:
            u = u.union(sbox(x0, y0 - .02, x1, y1 + .02))
        u = orient(u.simplify(.5))
        P = list(u.exterior.coords)[:-1]
        B.band(P, [(0, Z0 + FL * lo), (0, Z0 + FL * hi + (1.3 if hi == max(r[4] for r in rows) else 0))], C)
        for y0, y1, x0, x1, k in rows:
            if k == hi:
                B.flat([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], Z0 + FL * hi + 1.0, C)
                if k != max(r[4] for r in rows):
                    B.band([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [(0, Z0 + FL * hi), (0, Z0 + FL * hi + 1.0)], C)
        lo = hi
    base = orient(Polygon(D["base"]).buffer(.3, join_style=2).simplify(1.0))
    P = list(base.exterior.coords)[:-1]
    B.band(P, [(0, -1), (0, Z0 + 1)], C)
    T = Polygon(section(rows, 0)).buffer(-.5)
    d = base.difference(T).simplify(.1)
    for g in getattr(d, "geoms", [d]):
        g = orient(g)
        B.flat([list(g.exterior.coords)[:-1]] + [list(q.coords)[:-1] for q in g.interiors], Z0 + .3, C)
    for h in D["boxes"]:
        R = ring_(h["r"], .1)
        B.band(R, [(0, Z0 + .3), (0, ZR)], C)
        B.flat([R], ZR, C)
        if h.get("hi"):
            x0, y0, x1, y1, z1 = h["hi"]
            Q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            B.band(Q, [(0, ZR), (0, z1 + .3)], C)
            B.flat([Q], z1 + .3, C)
    for r, z, ax, _ in D.get("bridges", ()):
        slab = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, z - .1), (r[2] - r[0], r[3] - r[1], 2.2)
        B.box(*slab, C, faces="xXyYzZ")


def night(D):
    """lamps under the first floor, over the doors and canopies"""
    L = []
    base = orient(Polygon(D["base"]))
    P = list(base.exterior.coords)[:-1]
    lob = D.get("lobby", ())
    for i, a in enumerate(P):
        b = P[(i + 1) % len(P)]
        ln = math.dist(a, b)
        if ln < 3:
            continue
        w = Wall(None, a, b)
        n, p = bays_(ln)
        tl = any(x0 <= (a[0] + b[0]) / 2 <= x1 and y0 <= (a[1] + b[1]) / 2 <= y1 for x0, y0, x1, y1 in lob)
        for j in range(n):
            u = p * (j + .5)
            L.append(dict(at=w.P(u, 6.0 if tl else 3.8, .8 if tl else -1.0), to=w.P(u, 0, .4 if tl else -.8), area=(p * .7, .7), lm=1500 if tl else 900, color="#ffd9a4"))
            if not tl:
                L.append(dict(at=w.P(u, 1.9, -2.0), to=w.P(u, 1.5, 3), area=(p * .7, 2.4), lm=520, color="#ffcf94"))
    for r, z, *_ in D.get("canopies", ()):
        L.append(dict(at=((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, z - .4), to=((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, 0), area=(r[2] - r[0] - 2, r[3] - r[1] - 2), lm=3500, color="#ffe0b0"))
    for h in D["boxes"]:
        O = ring_(h["r"], 3.0)
        for i in range(4):
            w = Wall(None, O[i], O[(i + 1) % 4])
            L.append(dict(at=w.P(w.L / 2, 9.4, .15), to=w.P(w.L / 2, 9.0, 3), area=(w.L * .9, 2.4), lm=2200, color="#ffcf94"))
    return dict(lamps=L)


def run(S, D, eyes, views, footprint, to=800):
    import weather as WE
    from mathutils import Vector as _V

    def heed(p):
        return WE.street(p, 9, .45)
    wear = dict(N=1024, weight=heed, dirt=dict(strength=1.15, repairs=.4, blocks=(3.15, 3.66, .02), q=66), floods=dict(night(D), size=1024))
    build, far = lambda B: block(B, D), lambda B: hull(B, D)
    reset()
    lkit.LM = CM
    D["name"], D["foot"] = S.name, footprint
    if flag("count"):
        seen = counted(["tower", "street", "hall_box", "well", "bridge", "canopy", "pot", "vines", "bush", "spiral", "shopfront", "tall", "pergola", "letters", "apron"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, eyes, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)), sun=(152, 42))        # the sun stands over Sacramento Street
        sys.exit()
    publish(S, build, far, views, footprint=footprint, extrude=2.0, reach=5.0, far_size=2048, mid=60, to=to, wear=wear)
