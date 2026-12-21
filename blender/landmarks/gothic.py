"""Gothic parts on top of classic.py: pointed arches, tracery cut from plates, stepped buttresses, pinnacles, pierced parapets."""
from classic import *  # noqa
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import polylabel, unary_union


def pointed(c, zs, h, H, n=6):
    """from the right springing over the apex to the left one, 2n + 1 points; h = half width, H = rise"""
    R = (h * h + H * H) / (2 * h)
    x = R - h  # each side is struck from the other half
    a1 = math.asin(min(1, H / R))
    r = [(c - x + R * math.cos(a1 * i / n), zs + R * math.sin(a1 * i / n)) for i in range(n + 1)] if H >= h else [(c + h * math.cos(math.pi / 2 * i / n), zs + H * math.sin(math.pi / 2 * i / n)) for i in range(n + 1)]
    return r + [(2 * c - p[0], p[1]) for p in r[-2::-1]]


def gate(c, h, z0, zs, H, n=6):
    """the whole opening, counter-clockwise from the lower left corner"""
    return [(c - h, z0), (c + h, z0)] + pointed(c, zs, h, H, n)


def foil(c, z, r, k=4, n=5, turn=0.0):
    """k lobes in a circle of radius r"""
    q = r * (.50 if k > 3 else .47)
    return unary_union([Point(c + (r - q) * math.cos(2 * math.pi * i / k + turn), z + (r - q) * math.sin(2 * math.pi * i / k + turn)).buffer(q, n) for i in range(k)] + [Point(c, z).buffer(r * .35, 3)])


def rings_of(g):
    for p in getattr(g, "geoms", [g]):
        if p.geom_type == "Polygon" and p.area > 1e-4:
            yield [list(p.exterior.coords)[:-1]] + [list(q.coords)[:-1] for q in p.interiors]


def lace(B, w, plate, cells, d0, d1, mat, edge=False, k=0.0, step=None):
    """a plate with holes: front at d1, the sides of the holes back to d0 (edge: those of the plate too). k: holes simplified by that much"""
    g = Polygon(plate) if not hasattr(plate, "geom_type") else plate
    C = unary_union([Polygon(c) if not hasattr(c, "geom_type") else c for c in cells])
    if not B.fine:
        k = max(k, .03)
    if k:
        C = C.simplify(k)
    g = g.difference(C)
    for rings in rings_of(g):
        rings = [r if (sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1])) > 0) == (i == 0) else r[::-1] for i, r in enumerate(rings)]
        shape(B, w, rings, mat, d1, None, step)
        if d1 - d0 < 1e-4 or (not B.fine and d1 - d0 < .25):
            continue
        for i, r in enumerate(rings):
            if i == 0 and not edge:
                continue
            for (a, za), (b, zb) in zip(r, r[1:] + r[:1]):
                B.raw([w.P(a, za, d1), w.P(a, za, d0), w.P(b, zb, d0), w.P(b, zb, d1)], [[0, 1, 2, 3]], [[(0, a + za), (d1 - d0, a + za), (d1 - d0, b + zb), (0, b + zb)]], mat)


def lights(c, h, z0, zs, H, n, t=.13):
    """holes of a traceried window with n lights"""
    W = Polygon(gate(c, h, z0, zs, H, 8)).buffer(-t * .8, join_style=2)
    lw = (2 * h - t) / n
    out = []
    top = zs - (.10 * h if n > 1 else 0)
    for i in range(n):
        m = c - h + t / 2 + lw * (i + .5)
        out.append(Polygon(gate(m, lw / 2 - t / 2, z0 + t * .8, top - (.25 * lw if i in (0, n - 1) and n > 2 else 0), lw * .75, 4)).intersection(W))
    if n > 1:
        rest = W.difference(unary_union([o.buffer(t) for o in out])).intersection(Polygon([(c - 2 * h, top - .3 * lw), (c + 2 * h, top - .3 * lw), (c + 2 * h, zs + H), (c - 2 * h, zs + H)]))
        for _ in range(1 if n == 2 else 3):
            P = max(rings_of(rest), key=lambda r: Polygon(r[0]).area, default=None)
            if not P:
                break
            P = Polygon(P[0])
            q = polylabel(P, .02)
            r = P.exterior.distance(q)
            if r < .16:
                break
            out.append(foil(q.x, q.y, r - .01, 4 if r > .3 else 3, 4, math.pi / 4 if r > .3 else math.pi / 2))
            rest = rest.difference(q.buffer(r + t * .7))
        for r in rings_of(rest.buffer(-.03).buffer(.02)):
            if Polygon(r[0]).area > .02:
                out.append(Polygon(r[0]))
    return out


def tracery(B, w, c, h, z0, zs, H, n, mat, glass, d=0.0, depth=.6, t=.13, sill=True, thick=.16, hood=None):
    """pointed window with n lights: sides of the opening, stone bars, coloured glass, a sloping sill. The wall itself has to leave the opening free (gate)"""
    k = 7 if B.fine else 4
    top = pointed(c, zs, h, H, k)
    w.reveal(c - h, c + h, z0, zs, d, d - depth, mat, "LR")
    for (xa, ya), (xb, yb) in zip(top, top[1:]):
        B.raw([w.P(xb, yb, d), w.P(xb, yb, d - depth), w.P(xa, ya, d - depth), w.P(xa, ya, d)], [[0, 1, 2, 3]], [[(0, xb), (depth, xb), (depth, xa), (0, xa)]], mat)
    if sill:
        B.raw([w.P(c - h, z0 - .02, d + .04), w.P(c + h, z0 - .02, d + .04), w.P(c + h, z0 + .22, d - depth), w.P(c - h, z0 + .22, d - depth)], [[0, 1, 2, 3]], [[(0, 0), (2 * h, 0), (2 * h, .6), (0, .6)]], mat)
    g = gate(c, h, z0, zs, H, k)
    with B.paint((1, 1, 1), 0):
        shape(B, w, g, glass, d - depth + .01)
    lace(B, w, g, lights(c, h, z0 + .1, zs, H, n, t), d - depth, d - depth + thick, mat, k=.012)
    if hood:
        rim(B, w, top, [(-.02, d), (-.02, d + .10), (-.12, d + .14), (-.18, d)], mat)


def stepped(B, w, u0, u1, prof, mat, d=0.0, gablet=None, base=-.05):
    """buttress on the wall w: prof = [(out, z)] from the ground up; gablet = height of a little gable on its front at the top"""
    P = w.P
    for (a, z0), (b, z1) in zip(prof, prof[1:]):
        L = math.hypot(b - a, z1 - z0)
        if L < 1e-5:
            continue
        B.raw([P(u0, z0, d + a), P(u1, z0, d + a), P(u1, z1, d + b), P(u0, z1, d + b)], [[0, 1, 2, 3]], [[(u0, z0), (u1, z0), (u1, z0 + L), (u0, z0 + L)]], mat)
        if z1 - z0 > 1e-4:
            for u, k in ((u0, 0), (u1, 1)):
                q = [P(u, z0, d + base), P(u, z0, d + a), P(u, z1, d + b), P(u, z1, d + base)]
                uv = [(0, z0), (a, z0), (b, z1), (0, z1)]
                B.raw(q if not k else q[::-1], [[0, 1, 2, 3]], [uv if not k else uv[::-1]], mat)
    if gablet:
        z, a = prof[-1][1], prof[-1][0]
        gable(B, w, u0, u1, z, gablet, d + a, d + base, mat)


def gable(B, w, u0, u1, z, h, d1, d0, mat, over=.05):
    """small saddle roof that runs back into the wall, its triangle in front"""
    P, m = w.P, (u0 + u1) / 2
    B.raw([P(u0 - over, z, d1 + over), P(u1 + over, z, d1 + over), P(m, z + h, d1 + over)], [[0, 1, 2]], [[(u0, z), (u1, z), (m, z + h)]], mat)
    for a, b in (((u1 + over, z), (m, z + h)), ((m, z + h), (u0 - over, z))):
        B.raw([P(a[0], a[1], d1 + over), P(a[0], a[1], d0), P(b[0], b[1], d0), P(b[0], b[1], d1 + over)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], mat)
    B.raw([P(u0 - over, z, d0), P(u1 + over, z, d0), P(u1 + over, z, d1 + over), P(u0 - over, z, d1 + over)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], mat)


def pinnacle(B, x, y, z0, s, body, h, mat, rows=4, turn=0.0, crockets=True):
    """square shaft s wide and `body` high with a gable on each side, a spire h high with crockets, a finial"""
    with B.put(x, y, turn):
        if body:
            B.box((0, 0, z0 + body / 2), (s, s, body), mat, faces="xXyY")
            if B.fine:
                for k in range(4):
                    with B.put(angle=90 * k):
                        gable(B, Wall(B, (-s / 2, -s / 2), (s / 2, -s / 2)), 0, s, z0 + body, s * .8, 0, -s * .45, mat, .03)
        z, r = z0 + body, s * .5
        V = [(-r, -r, z), (r, -r, z), (r, r, z), (-r, r, z), (0, 0, z + h)]
        B.raw(V, [[i, (i + 1) % 4, 4] for i in range(4)], [[(0, z), (s, z), (s / 2, z + h)]] * 4, mat)
        if B.fine and crockets:
            for i in range(1, rows + 1):
                t = i / (rows + 1.0)
                q = r * (1 - t) + .02
                e = s * .13
                for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    B.box((a * q, b * q, z + h * t), (e, e, e * 1.1), mat, faces="xXyYZ")
            B.box((0, 0, z + h * .97), (s * .30, s * .30, s * .16), mat, faces="xXyYzZ")
            B.box((0, 0, z + h + s * .10), (s * .13, s * .13, s * .3), mat, faces="xXyYZ")


def parapet(B, w, u0, u1, z0, z1, n, mat, d=0.0, t=.22, kind="slot", back=True):
    """pierced parapet with n openings: slots with pointed heads, or quatrefoils"""
    p = (u1 - u0) / n
    a, b = z0 + .22, z1 - .20
    cells = []
    for i in range(n):
        m = u0 + p * (i + .5)
        if kind == "slot":
            h = p * .5 - .07
            cells.append(gate(m, h, a, b - h * 1.1, h * 1.1, 3))
        else:
            cells.append(foil(m, (a + b) / 2, min(p * .5 - .05, (b - a) / 2), 4, 3, math.pi / 4))
    R = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    lace(B, w, R, cells, d - t / 2, d + t / 2, mat, k=.01)
    if back:
        r = Wall(B, w.P(u1, 0, d - t / 2)[:2], w.P(u0, 0, d - t / 2)[:2])
        L = u1 - u0
        q = [Polygon([(L - (x - u0), z) for x, z in (c.exterior.coords if hasattr(c, "exterior") else c)]) for c in cells]
        lace(B, r, [(0, z0), (L, z0), (L, z1), (0, z1)], q, 0, 0, mat, k=.03)
    w.slab(u0, u1, z1 - .02, z1 + .12, d - t / 2 - .05, d + t / 2 + .06, mat, "FBTLR")
    w.slab(u0, u1, z0 - .02, z0 + .10, d - t / 2 - .03, d + t / 2 + .05, mat, "FTLR")
