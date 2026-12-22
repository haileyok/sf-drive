"""The hotel at the foot of California Street, 1973, John Portman: seventeen storeys round a court, the side to the plaza a slope of
terraces, blades of plain concrete where the terraces end, a round restaurant in two square frames on the roof. (No name on it: it is a chain's.)

From the lidar: storeys of 3.07 m; the terrace of storey k at 14.3 + 3.07 k begins at y = -30 + 3.07 k, east of x = 7 it runs on along the direction of
Market Street, 35.4 degrees; roof at 60.35, frames at 66 to 75 m, the drum on the roof at 80.5.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from embarcadero import *  # noqa
from embarcadero import G as FLOOR
import embarcadero as EC
from classic import rooms_mat

K1, K2, K3 = col("#9d9587"), col("#a89f90"), col("#897f72")      # darker than the towers of the Center, never cleaned

S = Site("hyatt_regency", 1769.58, 1794.82, 350.55, 3.3, "lidar 2023; front = the plaza side", lots=[477])
H0, FH, NF = 14.3, 3.07, 15
TOP = H0 + FH * NF
A = math.radians(35.4)
DD = Vector((math.cos(A), math.sin(A)))
NN = Vector((-DD.y, DD.x))                      # to Market Street
XC, XW, XE, YN, YS = 7.0, 32.6, 44.3, -29.5, 50.8
ROOM = Rooms(477, .34, .62)
BP = 4.35
MAR = [(-64.8, -18.9), (-70.2, -11.3), (-65.3, -7.8), (-59.9, -15.4)]        # the shaft at the end of the Market Street wing, clockwise
M0, M1 = (5.6, 42.6), (-65.3, -7.8)             # the wall on Market Street, seen from outside from left to right
HOTEL = Lobby("hy_rooms_windows", (11.0, 5.0, 12), ("hotel", "white"), 1.5, .5)


def yk(k):
    return -30.0 + FH * k


def end(k):
    """where the terrace of storey k meets the side to the plaza"""
    return Vector((XC - (yk(k) - YN) / math.tan(A), YN)) if k else Vector((XC, YN))


def room(B, w, u0, u1, z, h, d, seed):
    """glass doors of a room, with its curtains"""
    B.window(w, u0, u1, z, z + h, d, ROOM(), TIN(), BRONZE, (.5,), (), .06, .06, rooms_mat(), .05)


def balusters(B, w, u0, u1, z, h, d, mat, step=.34, wd=.17):
    n = max(1, int((u1 - u0) / step))
    if not B.fine:
        w.rect(u0, u1, z, z + h, DARK(), d - .02)
        n = 0
    for i in range(n):
        u = u0 + (u1 - u0) * (i + .5) / n
        w.slab(u - wd / 2, u + wd / 2, z, z + h, d - .12, d, mat, "FLR")


def grid(B, w, u0=0.0, u1=None, z0=H0, nf=NF, key=1):
    """a side with a room behind every opening: balconies in the depth of the wall, rails of concrete posts"""
    c, f = EC.PRE(), B.fine
    u1 = w.L if u1 is None else u1
    n = round((u1 - u0) / BP)
    p = (u1 - u0) / n
    for i in range(n):
        a, b = u0 + p * i + .30, u0 + p * (i + 1) - .30
        for k in range(nf):
            z = z0 + FH * k
            with B.paint(K3, .02):
                w.reveal(a, b, z + .02, z + 2.62, 0, -1.25, c)
            room(B, w, a, b, z + .02, 2.60, -1.25, (key, i, k))
            with B.paint(K2, .03):
                w.slab(a, b, z + .02, z + .26, -.16, -.02, c, "FT")
                w.slab(a, b, z + .86, z + 1.06, -.18, .02, c, "FTB")
                balusters(B, w, a + .05, b - .05, z + .26, .60, -.03, c, .46, .22)
    with B.paint(K1, .025):
        for k in range(nf):                     # edges of the floors
            z = z0 + FH * k
            w.rect(u0, u1, z + 2.62, z + FH + .02, c)
        for i in range(n + 1):                  # piers; every other one stands out as a fin
            u = u0 + p * i
            o = .34 if i % 2 == 0 else .05
            w.slab(max(u0, u - .30), min(u1, u + .30), z0, z0 + FH * nf + (.4 if o > .1 else 0), 0, o, c, "FLRT")


def blind(B, w, z0, z1, mat, tint=None, joints=True):
    """plain concrete with the marks of its formwork: a joint at each storey"""
    with B.paint(tint or K1, .025):
        w.rect(0, w.L, z0, z1, mat)
    if B.fine and joints:
        with B.paint(K3, 0):
            z = H0
            while z < z1 - .5:
                if z > z0 + .3:
                    w.rect(0, w.L, z - .012, z + .012, DARK(), .004)
                z += FH


def ends(B, w, z0=H0):
    """the narrow ends of the Drumm Street wing: balconies one above the other between a blind strip and the corner"""
    c = EC.PRE()
    a, b = 1.5, w.L - .5
    with B.paint(K1, .02):
        w.rect(0, a, z0, TOP + 1, c)
        w.rect(b, w.L, z0, TOP + 1, c)
        w.rect(a, b, TOP - .4, TOP + 1, c)
    for k in range(NF):
        z = z0 + FH * k
        room(B, w, a, a + (b - a) / 2, z + .05, 2.5, -1.6, k)
        room(B, w, a + (b - a) / 2, b, z + .05, 2.5, -1.6, k + 50)
        with B.paint(K3, .02):
            w.reveal(a, b, z, z + 2.62, 0, -1.6, c, "LRTB")
            if k < NF - 1:
                w.rect(a, b, z + 2.62, z + FH, c, -.02)
        with B.paint(K2, .03):
            w.slab(a - .1, b, z - .12, z + 1.02, -.02, 1.0, c, "FLRTB")


def terraces(B):
    """storey by storey: the terrace, its parapet, the glass behind it, walls between two rooms"""
    c, f = EC.PRE(), B.fine
    for k in range(NF):
        z = H0 + FH * k
        y0, y1 = yk(k), yk(k + 1)
        E0, E1 = end(k), end(k + 1)
        C0, C1 = Vector((XC, y0)), Vector((XC, y1))
        back = E0 + NN * ((y1 - y0) * math.cos(A)) if k else Vector((XC - (y1 - YN) / math.tan(A) + 1e-3, YN))
        # paving
        with B.paint(col("#8e8478"), .02):
            B.flat([[(XC, y0), (XW, y0), (XW, y1), (XC, y1)]], z, M.stone)
            if k:
                B.flat([[tuple(E0), tuple(C0), tuple(C1), tuple(back)]], z, M.stone)
            else:
                B.flat([[(XC, y0), tuple(C1), (XC - (y1 - YN) / math.tan(A), YN), (XC - .8, YN)]], z, M.stone)
        for part, (a, b, g0, g1) in enumerate((((C0, Vector((XW, y0)), C1, Vector((XW, y1)))), (E0, C0, back, C1))):
            if (b - a).length < 1.5:
                if (g1 - g0).length > 1.5:
                    w = Wall(B, g0, g1)
                    with B.paint(K1, .02):
                        w.rect(0, w.L, z, z + FH, c)
                continue
            w, g = Wall(B, a, b), Wall(B, g0, g1)
            # the edge: slab, posts, a panel that leans out
            with B.paint(K2, .03):
                w.slab(0, w.L, z - .45, z + .06, -.2, .10, c, "FTB")
                P, L = w.P, w.L
                for q, uv in (([P(0, z + .36, .02), P(L, z + .36, .02), P(L, z + 1.06, .20), P(0, z + 1.06, .20)], 1), ([P(0, z + 1.06, .20), P(L, z + 1.06, .20), P(L, z + 1.06, -.02), P(0, z + 1.06, -.02)], 0),
                              ([P(L, z + .36, -.12), P(0, z + .36, -.12), P(0, z + 1.06, -.02), P(L, z + 1.06, -.02)], 1), ([P(0, z + .36, -.12), P(L, z + .36, -.12), P(L, z + .36, .02), P(0, z + .36, .02)], 0)):
                    B.raw(q, [[0, 1, 2, 3]], [[(0, z), (L, z), (L, z + .7), (0, z + .7)]], c)
                balusters(B, w, 0, w.L, z + .06, .30, -.01, c, .42, .16)
            # rooms: counted from the bend, so that their walls stand above each other
            n = max(1, round(g.L / BP)) if part else 6
            p = g.L / n if part == 0 else BP
            u = g.L
            i = 0
            us = [g.L * j / n for j in range(n + 1)] if part == 0 else [q for q in [g.L - BP * j for j in range(int(g.L / BP) + 1)]][::-1]
            if part and us[0] > .05:
                with B.paint(K1, .02):
                    g.rect(0, us[0], z, z + FH, c)
            for a_, b_ in zip(us, us[1:]):
                with B.paint(K3, .02):
                    g.reveal(a_ + .2, b_ - .2, z + .03, z + 2.5, 0, -.3, c)
                room(B, g, a_ + .2, b_ - .2, z + .03, 2.47, -.3, (k, a_))
                with B.paint(K1, .02):
                    g.rect(a_, a_ + .2, z, z + 2.5, c)
                    g.rect(b_ - .2, b_, z, z + 2.5, c)
            with B.paint(K1, .02):
                g.rect(us[0], g.L, z + 2.5, z + FH - .40, c)
            dy = 2.5 if part else 3.07
            with B.paint(K2, .02):
                e, t = .13, 1.50                # the walls between two terraces run down the whole slope as straight ribs, a hand higher than the parapets
                for q in us:
                    m0, m1, m2 = (0, z + FH + t), (dy, z + t), (dy + .42, z + t - .42 * FH / dy)
                    for s in (-1, 1):
                        v = [g.P(q + s * e, z, 0), g.P(q + s * e, z, dy - .2), g.P(q + s * e, z - .5, dy - .2), g.P(q + s * e, z - .5, dy + .42), g.P(q + s * e, m2[1], dy + .42), g.P(q + s * e, m0[1], 0)]
                        B.raw(v if s > 0 else v[::-1], [[0, 1, 2, 3, 4, 5]], [[(0, 0), (dy, 0), (dy, -.5), (dy + .42, -.5), (dy + .42, 1.2), (0, 3)][::1 if s > 0 else -1]], c)
                    v = [g.P(q - e, m2[1], dy + .42), g.P(q + e, m2[1], dy + .42), g.P(q + e, m0[1], 0), g.P(q - e, m0[1], 0)]
                    B.raw(v, [[0, 1, 2, 3]], [[(0, 0), (.26, 0), (.26, 3), (0, 3)]], c)
                    v = [g.P(q - e, z - .5, dy + .42), g.P(q + e, z - .5, dy + .42), g.P(q + e, m2[1], dy + .42), g.P(q - e, m2[1], dy + .42)]
                    B.raw(v, [[0, 1, 2, 3]], [[(0, 0), (.26, 0), (.26, 1.5), (0, 1.5)]], c)
        # the blades to the plaza
        if k:
            w = Wall(B, back, E0)
            blind(B, w, H0 - 3.3, z + 1.05, CON())
            for j in range(-1, k):              # one narrow opening for each storey, in the side that is turned away from the city
                y = H0 + FH * j
                B.window(w, w.L * .30, w.L * .74, y + .75, y + 2.45, .012, ROOM(), TIN(), BRONZE, (), (), .06, .03, rooms_mat(), .04)
            q = Wall(B, E0 - NN * .0 + DD * .0, E0 + DD * .01)
            with B.paint(K1, .02):
                B.flat([[tuple(back), tuple(E0), tuple(E0 + DD * .35), tuple(back + DD * .35)]], z + 1.05, CON())
                Wall(B, E0 + DD * .35, back + DD * .35).rect(0, w.L, z, z + 1.05, CON())
        w = Wall(B, E1, back) if k else Wall(B, E1, Vector((XC - .8, YN)))
        blind(B, w, H0 - 3.3 if k else H0, H0 + FH * (k + 1), CON(), K3)
        # the side of the Drumm Street wing that rises over the slope
        s = Wall(B, (XW, y1), (XW, y0))
        blind(B, s, z, TOP + 1, c)


def roof(B):
    c, f = EC.PRE(), B.fine
    E = end(NF)
    R = [tuple(E), (XC, yk(NF)), (XW, yk(NF)), (XW, YN), (XE, YN), (XE, YS), (XW, YS), (XW, 42.6), M0, M1, MAR[3], (-57.4, -19.4)]
    with B.paint(col("#7f7a70"), 0):
        B.flat([R], TOP, M.roof)
    with B.paint(K1, .02):
        B.band(R, [(0, TOP - .5), (0, TOP + 1.0), (-.35, TOP + 1.0), (-.35, TOP)], c)
    # behind the terraces' last glass there is roof; towers of the lifts and stairs
    for P, z in ((MAR[::-1], 66.6), ([(XE, -19.4), (47.6, -19.4), (47.6, -13.7), (XE, -13.7)], 64.3)):
        with B.paint(K1, .02):
            for i, a in enumerate(P):
                w = Wall(B, a, P[(i + 1) % len(P)])
                blind(B, w, -1, z, CON())
        with B.paint(K2, 0):
            B.flat([P], z, M.roof)
    # the core under the restaurant
    P = [(32.0, 42.6), (30.3, 45.7), (26.4, 48.7), (26.4, 50.7), (14.7, 50.7), (14.7, 48.9), (10.6, 46.0), (8.3, 42.6)]
    for a, b in zip(P, P[1:]):
        blind(B, Wall(B, a, b), -1, 66.0, CON())
    x, y = 20.3, 34.5
    n = 48 if f else 24
    with B.paint(K2, .02):
        round_(B, x, y, 0, [(8.0, TOP), (8.6, 63.2), (13.4, 66.4), (13.7, 66.6), (13.7, 68.0), (13.0, 68.0)], n, c)
        round_(B, x, y, 0, [(12.9, 71.4), (13.9, 71.4), (13.9, 74.6), (13.5, 74.9), (0, 74.95)], n, c)
    P = ngon(24, 12.9, x, y)
    for i in range(24):                          # the restaurant that turns
        w = Wall(B, P[i], P[(i + 1) % 24])
        glass_wall(B, w, HOTEL, 0, w.L, 68.0, 71.45, 2, TIN(), BRONZE, rails=(), L=w.L * 24, off=w.L * i, bar=.07, deep=.10)
    # two square frames round it
    X0, X1, Y0, Y1 = 5.7, 34.6, 18.6, 50.6
    for za, zb in ((66.0, 68.4), (72.5, 75.0)):
        with B.paint(K1, .02):
            O, I = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], [(X0 + 1, Y0 + 1), (X1 - 1, Y0 + 1), (X1 - 1, Y1 - 1), (X0 + 1, Y1 - 1)]
            B.band(O, [(0, za), (0, zb)], c)
            B.band(I[::-1], [(0, za), (0, zb)], c)
            B.flat([O, I], zb, c)
            B.flat([O, I], za, c, up=False)
            for q in ((X0, x - 13.2), (x + 13.2, X1)):
                for yy in (y - 5.5, y + 5.5):
                    slab_(B, (min(q), yy - .45, max(q), yy + .45), za + .3, zb - .3, c, K2)
            for q in ((Y0, y - 13.2), (y + 13.2, Y1)):
                for xx in (x - 5.0, x + 5.0):
                    slab_(B, (xx - .45, min(q), xx + .45, max(q)), za + .3, zb - .3, c, K2)
    for q in ((X0 + .5, Y0 + .5), (X1 - .5, Y0 + .5)):
        slab_(B, (q[0] - .5, q[1] - .5, q[0] + .5, q[1] + .5), TOP, 72.5, c, K1, "xXyY")
    slab_(B, (13.0, 27.0, 26.5, 42.0), 74.9, 77.8, M.metal, col("#a3a29a"), "xXyYZ")
    with B.paint(col("#a9a79e"), .02):
        round_(B, 14.8, 40.2, 0, [(4.5, 74.9), (4.5, 80.3), (4.2, 80.5), (0, 80.5)], 24 if f else 12, M.metal)
    r = random.Random(9)
    for i in range(7):
        t = r.uniform(.1, .85)
        q = Vector(M1).lerp(Vector(M0), t) - NN * r.uniform(5, 9)
        slab_(B, (q.x - 1.2, q.y - 1.0, q.x + 1.2, q.y + 1.0), TOP, TOP + r.uniform(.9, 2.0), M.metal, col("#a3a29a"), "xXyYZ")
    red_light(B, 14.8, 40.2, 80.5, .15, 1.6)


def cast(B, w, lifts, bays, d=0.0, g=.015, deep=.02):
    """plain concrete cast in lifts and bays: each pour a panel standing out of its joints, 30 mm wide and 20 mm deep, and a little
    different in tone from the next (on the Market Street side the lines of the lifts show from across the street)"""
    c = CON()
    if not B.fine:
        with B.paint(K1, .02):
            w.rect(bays[0], bays[-1], lifts[0], lifts[-1], c, d)
        return
    with B.paint(K3, 0):
        w.rect(bays[0], bays[-1], lifts[0], lifts[-1], c, d - deep)      # the back of the joints
    for i, (z0, z1) in enumerate(zip(lifts, lifts[1:])):
        for j, (u0, u1) in enumerate(zip(bays, bays[1:])):
            with B.paint(K1, .045):
                w.slab(u0 + (g if j else 0), u1 - (g if j < len(bays) - 2 else 0), z0 + (g if i else 0), z1 - (g if i < len(lifts) - 2 else 0), d - deep, d, c,
                       "F" + ("L" if j else "") + ("R" if j < len(bays) - 2 else "") + ("B" if i else "") + ("T" if i < len(lifts) - 2 else ""))


def street_(B, w, key, u0=0.0, lobby=True, dark=()):
    """the foot of the house: deep bays of glass between piers, blind concrete over them"""
    c, f = CON(), B.fine
    n, p = bays_(w.L, 8.7)
    zt = 5.2
    for i in range(n):
        a, b = p * i + .7, p * (i + 1) - .7
        glass_wall(B, w, HOTEL, a, b, FLOOR[0], zt, 4, TIN(), BRONZE, doors=(1, 2) if i % 3 == 1 else (), rails=(2.8,), key=key, d=-2.6, L=w.L, off=a, bar=.06, deep=.12, dh=2.6)
        with B.paint(K3, 0):
            w.rect(p * i, p * (i + 1), -1, FLOOR[0], c, -2.6)
            w.slab(p * i, p * (i + 1), zt, zt + .02, -2.6, 0, c, "B")
        if f:
            for u in (a + (b - a) * .25, a + (b - a) * .75):
                q = [w.P(u + .12 * math.cos(j * math.pi / 4), zt - .02, -1.3 + .12 * math.sin(j * math.pi / 4)) for j in range(8)]
                with B.paint((1, 1, 1), 0):
                    B.raw(q if (Vector(q[1]) - Vector(q[0])).cross(Vector(q[2]) - Vector(q[1])).z < 0 else q[::-1], [list(range(8))], [[(0, 0)] * 8], LAMP())
    with B.paint(K2, .02):
        for i in range(n + 1):
            u = p * i
            w.slab(max(0, u - .7), min(w.L, u + .7), -1, zt, -2.62, .02, c, "FLR")
    with B.paint(K1, .02):
        w.rect(0, w.L, zt, zt + .9, c)
        w.rect(0, w.L, H0 - .5, H0, c)
        w.slab(0, w.L, zt, zt + .9, 0, .22, c, "FTB")
        w.slab(0, w.L, H0 - .5, H0, 0, .30, c, "FTB")
    cast(B, w, (zt + .9, 8.9, 11.5, H0 - .5), [p * i for i in range(n + 1)])
    for i in range(n):                          # a slit of windows for the halls of the first floor
        a, b = p * i + 1.3, p * (i + 1) - 1.3
        if (i + key) % 2 == 0:
            with B.paint(K3, 0):
                w.slab(a - .12, b + .12, 7.3, 8.75, 0, .10, c, "FLRTB")
            B.window(w, a, b, 7.42, 8.63, .11, SHOPS(lit=.8), TIN(), BRONZE, (.25, .5, .75), (), .06, .03, None, .05)


ARC = (-57.4, XW, -27.48, -36.75)               # the floor of the arcade: from the glass in the bays to a little past the columns


def arcade_floor(B):
    """one paving from the glass to past the columns, its bands parallel to the front: a plane, as low as it can lie and still be a hand over
    every bit of the city's ground under it, so that none of that shows through; at the outer edge and the ends a band slopes down to the
    ground (or the apron) so that there is no lip"""
    from classic import ground_tree
    t = ground_tree("hyatt_regency")
    x0, x1, y0, y1 = ARC
    E = .30                                     # the bands: along the glass, along the outer edge and at both ends

    def g(x, y):
        h = t.ray_cast(Vector((x, y, 3.0)), Vector((0, 0, -1)))[0]
        return h.z if h and h.z < 1.6 else np.nan
    xs = np.concatenate([[x0 - E], np.linspace(x0, x1, int((x1 - x0) / .5) + 1), [x1 + E]])
    ys = np.concatenate([[y0, y0 - E], np.linspace(y0 - E, y1 + E, int((y0 - y1 - 2 * E) / .5) + 1)[1:-1], [y1 + E, y1]])
    fx, fy = np.arange(x0 - 3.0, x1 + 3.25, .25), np.arange(y1 - 3.0, y0 + 3.25, .25)
    FX, FY = np.meshgrid(fx, fy)
    G = np.array([[g(x, y) for x in fx] for y in fy])
    inside = (FX >= x0) & (FX <= x1) & (FY >= y1 + E) & (FY <= y0) & np.isfinite(G)
    gx, gy, gz = FX[inside], FY[inside], G[inside] + .012
    # every 6 m along the front a line across it that falls at most 2.5 in a hundred, the lowest by the glass that lies over the ground within 4 m;
    # between them the floor goes straight from one to the next, so that it follows the city where that falls to Market Street
    K = np.linspace(x0, x1, max(2, round((x1 - x0) / 6.0)) + 1)
    L = []
    for xk in K:
        w = np.abs(gx - xk) <= 4.0
        cands = [((float((gz[w] - b * gy[w]).max()) if w.any() else np.nan), b) for b in np.linspace(-.025, .025, 21)]
        L.append(min(cands, key=lambda c: c[0] + c[1] * (.8 * y0 + .2 * y1)) if w.any() else (np.nan, 0.0))      # lowest at the glass, whose foot is low
    L = np.array(L)
    ok = np.isfinite(L[:, 0])
    L[:, 0] = np.interp(K, K[ok], L[ok, 0]) if ok.any() else FLOOR[0] + .05
    L[~ok, 1] = 0.0
    for _ in range(2):                          # no corner sharper than the ground asks for: each line at least as high as the mean of its neighbours less 3 cm
        m = np.convolve(np.pad(L[:, 0], 1, mode="edge"), [.5, 0, .5], "valid") - .03
        L[:, 0] = np.maximum(L[:, 0], m)
    plane = lambda x, y: float(np.interp(x, K, L[:, 0]) + np.interp(x, K, L[:, 1]) * y)
    a, bx, by = plane(x0, 0), 0.0, float(L[:, 1].mean())
    known = np.isfinite(G)

    def rim(x, y):                              # the ground nearest to a point of the edge, a little under it
        d = np.where(known, (FX - x) ** 2 + (FY - y) ** 2, np.inf)
        k = np.unravel_index(np.argmin(d), d.shape)
        return G[k] - .02 if d[k] < 9 else plane(x, y) - .05
    Z = np.empty((len(ys), len(xs)))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            Z[j, i] = rim(x, y) if i in (0, len(xs) - 1) or j == len(ys) - 1 else plane(x, y)
    # light slabs between dark bands, all of a level
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            band = j == 0 or j == len(ys) - 2 or i == 0 or i == len(xs) - 2
            q = [(xs[i], ys[j + 1]), (xs[i + 1], ys[j + 1]), (xs[i + 1], ys[j]), (xs[i], ys[j])]
            zz = [Z[j + 1, i], Z[j + 1, i + 1], Z[j, i + 1], Z[j, i]]
            with B.paint(col("#5b5852") if band else col("#959189"), .02):
                B.raw([(x, y, z) for (x, y), z in zip(q, zz)], [[0, 1, 2, 3]], [q], M.stone)
    print(f"> arcade floor: {len(xs) - 1} x {len(ys) - 1} cells, floor {Z[1:-1, 1:-1].min():.2f} to {Z[1:-1, 1:-1].max():.2f} m, "
          f"ground under it {gz.min() - .012:.2f} to {gz.max() - .012:.2f}, rim {Z[-1].min():.2f} to {Z[-1].max():.2f}")


def plaza(B):
    """the lower floors towards the shops of the Center: columns, dark glass, a roof of beams"""
    c, f = CON(), B.fine
    arcade_floor(B)
    w = Wall(B, (-57.4, -28.4), (XW, -28.4))
    n, p = bays_(w.L, 6.4)
    for i in range(n):
        a, b = p * i + .45, p * (i + 1) - .45
        for z0, z1 in ((FLOOR[0], 5.0), (5.8, 10.4)):
            glass_wall(B, w, HOTEL, a, b, z0, z1, 3, TIN(), BRONZE, doors=(1,) if i % 3 == 0 and z0 < 1 else (), rails=(z0 + 2.7,), key=3, d=-.9, L=w.L, off=a, bar=.06, deep=.12, dh=2.6)
        with B.paint(K3, 0):
            w.rect(p * i, p * (i + 1), -1, FLOOR[0], c, -.9)
            w.slab(p * i, p * (i + 1), 5.0, 5.8, -.9, -.1, c, "FTB")
    with B.paint(K2, .02):
        for i in range(n + 1):
            u = p * i
            w.slab(max(0, u - .45), min(w.L, u + .45), -1, 10.4, -.92, .35, c, "FLR")
        w.slab(0, w.L, 10.4, H0, -.92, 1.1, c, "FTB")
    slab_(B, (-41.5, -36.6, 6.0, -29.6), 6.2, 6.9)
    for x0, x1, m in ((-53.0, -41.5, 8), (6.0, 33.0, 18)):    # beams, open to the sky
        for y in (-36.4, -30.0):
            slab_(B, (x0, y - .2, x1, y + .2), 6.2, 6.9, None, K2)
        for i in range(m):
            x = x0 + (x1 - x0) * (i + .5) / m
            slab_(B, (x - .16, -36.2, x + .16, -30.2), 6.25, 6.85, None, K2)
    for i in range(10):
        x = -52 + 9.3 * i
        with B.paint(K2, .02):
            B.cyl((x, -36.0, -1), (x, -36.0, 6.2), .38, .38, c, 14 if f else 8)
    # small end wall of the Market Street wing
    e = end(NF)
    for a, b in (((-57.4, -19.4), (e.x, YN)), (MAR[3], (-57.4, -19.4))):
        w = Wall(B, a, b)
        blind(B, w, -1, TOP + 1, CON())
        if b[1] == YN:                          # a stack of small balconies
            for k in range(NF):
                z = H0 + FH * k
                with B.paint(K3, .02):
                    w.slab(w.L - 2.6, w.L - .7, z + .1, z + 2.4, .005, .02, DARK(), "F")
                with B.paint(K2, .02):
                    w.slab(w.L - 2.75, w.L - .55, z, z + 1.0, 0, .5, EC.PRE(), "FLRTB")


def hotel(B):
    FLOOR[0] = .32
    apron(B, Polygon([(-57.3, -30.5), (XW, -30.5), (XE, -30.5), (XE, -19.4), (47.6, -19.4), (47.6, -13.7), (XE, -13.7), (XE, YS), (XW, YS), (32.0, 48), (14.7, 50.7), (5.6, 49.4), M0, M1, MAR[1], MAR[0]]).buffer(0), "hyatt_regency", own=sbox(ARC[0] - .3, ARC[3], ARC[1] + .3, ARC[2]))
    terraces(B)
    w = Wall(B, (XE, YN), (XE, YS))             # Drumm Street
    grid(B, w, 1.0, 9.6)
    grid(B, w, 16.4, w.L - 1.0, key=2)
    with B.paint(K1, .02):
        for a, b in ((0, 1.0), (9.6, 16.4), (w.L - 1.0, w.L)):
            w.rect(a, b, H0, TOP + 1, EC.PRE(), .0)
    street_(B, w, 0)
    w = Wall(B, (XE, YS), (XW, YS))             # California Street
    ends(B, w)
    street_(B, w, 1)
    w = Wall(B, (XW, YN), (XE, YN))             # the plain corner by the arcade: cast in lifts and bays like the foot of the street walls
    ends(B, w)
    cast(B, w, (-1, 2.6, 5.2, 6.1, 8.9, 11.5, 13.8, H0), [w.L * i / 3 for i in range(4)])
    blind(B, Wall(B, (XW, YS), (XW, 42.6)), -1, TOP + 1, CON())
    w = Wall(B, (XW, 42.6), M0)                 # beside the core
    blind(B, w, -1, TOP + 1, EC.PRE())
    w = Wall(B, M0, M1)                         # Market Street
    grid(B, w, 1.2, w.L - 1.0, key=3)
    with B.paint(K1, .02):
        w.rect(0, 1.2, H0, TOP + 1, EC.PRE())
        w.rect(w.L - 1.0, w.L, H0, TOP + 1, EC.PRE())
    street_(B, w, 2)
    plaza(B)
    roof(B)


def hull_(B):
    C = far_mat()
    E = end(NF)
    R = [tuple(E), (XC, yk(NF)), (XW, yk(NF)), (XW, YN), (XE, YN), (XE, YS), (XW, YS), (XW, 42.6), (26.4, 50.7), (14.7, 50.7), M0, M1, MAR[3], (-57.4, -19.4)]
    B.flat([R], TOP + .8, C)
    ok = [i for i in range(len(R)) if i not in (0, 1, 2)]
    for i in ok:
        a, b = R[i], R[(i + 1) % len(R)]
        Wall(B, a, b).rect(0, math.dist(a, b), -1, TOP + .8, C)
    # the slope as two planes, the blades as one
    k0, k1 = Vector((XC, yk(0))), Vector((XC, yk(NF)))
    B.quad((*k0, H0 + .5), (XW, yk(0), H0 + .5), (XW, yk(NF), TOP + .8), (*k1, TOP + .8), C)
    B.poly([(*k0, H0 + .5), (*k1, TOP + .8), (*E, TOP + .8)], C)
    B.poly([(*E, -1), (XC, YN, -1), (*k0, H0 + .5), (*E, TOP + .8)], C)
    B.quad((XC, YN, -1), (XW, YN, -1), (XW, yk(0), H0 + .5), (*k0, H0 + .5), C)
    for P, z in ((MAR[::-1], 66.6), ([(XE, -19.4), (47.6, -19.4), (47.6, -13.7), (XE, -13.7)], 64.3)):
        B.band(P, [(0, -1), (0, z)], C)
        B.flat([P], z, C)
    P = ngon(12, 13.6, 20.3, 34.5)
    B.band(P, [(-4, TOP), (0, 66.4), (0, 74.9)], C)
    B.flat([P], 74.9, C)
    X0, X1, Y0, Y1 = 5.7, 34.6, 18.6, 50.6
    for za, zb in ((66.0, 68.4), (72.5, 75.0)):
        O, I = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], [(X0 + 1, Y0 + 1), (X1 - 1, Y0 + 1), (X1 - 1, Y1 - 1), (X0 + 1, Y1 - 1)]
        B.band(O, [(0, za), (0, zb)], C)
        B.band(I[::-1], [(0, za), (0, zb)], C)
        B.flat([O, I], zb, C)
        B.flat([O, I], za, C, up=False)
    B.box((19.7, 34.5, 76.3), (13.5, 15, 3), C, faces="xXyYZ")
    B.box((-18, -33, 6.4), (47, 7, 1.0), C, faces="xXyYzZ")


def night_():
    L = []
    for a, b, d in (((XE, YN), (XE, YS), 0), ((XE, YS), (XW, YS), 0), (M0, M1, 0)):
        w = Wall(None, a, b)
        n, p = bays_(w.L, 8.7)
        for i in range(n):
            u = p * (i + .5)
            L.append(dict(at=w.P(u, 5.0, -1.3), to=w.P(u, 0, -1.2), area=(p * .7, .8), lm=1400, color="#ffd9a4"))
            L.append(dict(at=w.P(u, 2.6, -2.4), to=w.P(u, 2.0, 3), area=(p * .7, 3.6), lm=600, color="#ffcf94"))
    w = Wall(None, (-57.4, -28.4), (XW, -28.4))
    n, p = bays_(w.L, 6.4)
    for i in range(n):
        u = p * (i + .5)
        L.append(dict(at=w.P(u, 5.6, .3), to=w.P(u, 3, 4), area=(p * .7, 8), lm=1500, color="#ffcf94"))
    for i in range(1, NF + 1, 2):               # lamps at the foot of the blades
        e = end(i)
        L.append(dict(at=(e.x + 2.4, YN - 2.2, 7.4), to=(e.x - .8, YN + 1.0, 30), cd=5200, cone=52, blend=1.0, size=.2, color="#ffdcae"))
    for i in range(12):
        a = 2 * math.pi * i / 12
        L.append(dict(at=(20.3 + 15.5 * math.cos(a), 34.5 + 15.5 * math.sin(a), 68.6), to=(20.3 + 13 * math.cos(a), 34.5 + 13 * math.sin(a), 74), cd=500, cone=120, blend=1.0, size=.2, color="#ffdcae"))
    return dict(lamps=L)


EYES = [((-75, -95, 1.7), (0, -10, 28), 66, 0), ((72, 66, 1.7), (30, 40, 34), 84, 0), ((-20, 52, 1.7), (-18, 20, 14), 84, 0), ((-30, -48, 1.7), (-20, -30, 14), 84, 0), ((56, 40, 1.7), (44, 26, 5), 84, 0), ((-90, -110, 90), (0, 5, 30), 46, 0),
        ((-75, -95, 1.7), (0, -10, 28), 66, 1), ((-20, 52, 1.7), (-18, 20, 14), 84, 1), ((20, -100, 6), (-22, -20, 34), 50, 0)]
V = [(-40, 25, 170, (0, 0, 30), 45)]
if __name__ == "__main__":
    import weather as WE

    def heed(p):
        return WE.street(p, 12, .5)
    reset()
    lkit.LM = CM
    wear = dict(N=1024, weight=heed, dirt=dict(strength=1.25, repairs=.4, blocks=(4.3, 3.07, .02), q=66), floods=dict(night_(), size=1024))
    if flag("count"):
        seen = counted(["terraces", "grid", "ends", "street_", "plaza", "roof", "blind", "balusters", "room", "glass_wall"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        hotel(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, hull_ if flag("far") else hotel, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)), sun=(150, 42))
        sys.exit()
    publish(S, hotel, hull_, V, footprint=[(-57.3, YN), (XE, YN), (XE, YS), (14.7, 50.7), M0, M1, MAR[1], MAR[0]], extrude=2.4, reach=5.5, far_size=1024, mid=70, to=450, wear=wear)
