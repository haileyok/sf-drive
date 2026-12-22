"""Blender, CPU: the Sentinel Building for the engine. The script's own building (blender/landmarks/sentinel_building.py) with real glass; behind it the bays
open to the rooms, six storeys of offices and the café on the ground floor: floors, ceilings, walls, partitions with doors, furniture, and lamps that are
light sources burning by the hours of each room. The floodlights of its night() become spots.

Storeys: floor 0.8 m under each row of sills, ceiling 2.3 m over it (3.4 m from floor to floor, as the sills are). Brick 0.45 m thick, copper bays 0.13 m,
the round tower 0.30 m. The plan of the rooms is invented: three offices on Kearny Street, four on Columbus Avenue, a wall down the middle, the tower open
to the rooms at the tip."""
import math
import random
import zlib

from mathutils import Vector

import landmarks_engine as LE
import sentinel_building as SB
from classic import Round
from lkit import Wall, plain

TB, TBAY, TT = .45, .13, .30
RIN = SB.RT - TT
FLOOR = lambda i: SB.Z[i] - .8
CEIL = lambda i: SB.Z[i] + 2.3
CAFE = (.8, 4.45)
BAYS = {"k": [("rect", .2, 3.4, 1.0), ("round", 6.15, 1.8, 1.1), ("rect", 8.45, 11.65, 1.0)],
        "l": [("round", 5.42, 1.9, .95), ("round", 10.67, 1.9, 1.1), ("rect", 12.87, 16.07, 1.0)]}
PARTS = {"k": (4.35, 8.2), "l": (3.45, 8.05, 12.72)}
PAINTS = ((.72, .68, .58), (.78, .77, .73), (.56, .62, .53), (.55, .60, .64), (.74, .66, .55), (.80, .79, .76))
V2 = lambda p: Vector((p[0], p[1]))
H = lambda *x: zlib.crc32(repr(x).encode())


def close(p, q):
    return (V2(p) - V2(q)).length < 1e-3


def side(w):
    if close(w.a, SB.R0) and close(w.b, SB.R1):
        return "k"
    if close(w.a, SB.L1) and close(w.b, SB.L0):
        return "l"
    return None


def bay_span(b, k=.10):
    return (b[1] + k, b[2] - k) if b[0] == "rect" else (b[1] - b[2] + k, b[1] + b[2] - k)


def bay_holes(w, u0, u1):
    return [(*bay_span(b), 5.0, FLOOR(5)) for b in BAYS.get(side(w), ()) if bay_span(b)[0] >= u0 - 1e-6 and bay_span(b)[1] <= u1 + 1e-6]


def patch():
    """the brick behind the bays opens: one tall hole from the copper's foot to the top storey's floor"""
    brick, lunette = SB.brick, SB.lunette

    def brick_(B, w, u0, u1, z0, z1, holes=()):
        brick(B, w, u0, u1, z0, z1, list(holes) + bay_holes(w, u0, u1))

    def lunette_(B, w, c, u0, u1, z0, z1):
        rect, busy = w.rect, []

        def r(a, b, za, zb, mat, d=0.0, uv=None):
            if not busy and abs(za - z0) < 1e-6 and abs(zb - 23.12) < 1e-6 and d == 0.0 and uv is None:
                busy.append(1)
                B.opening(w, (a, b), (za, zb), bay_holes(w, a, b), mat, 0, .2)
                busy.pop()
                return
            return rect(a, b, za, zb, mat, d, uv)
        w.rect = r
        try:
            lunette(B, w, c, u0, u1, z0, z1)
        finally:
            del w.rect
    SB.brick, SB.lunette = brick_, lunette_


# ------------------------------------------------------------------ plan

class Plan:
    def __init__(self):
        self.k, self.l, self.r = Wall(None, SB.R0, SB.R1), Wall(None, SB.L1, SB.L0), Wall(None, SB.R1, SB.L1)
        inset = lambda w: (V2(w.a) - V2(w.n) * TB, V2(w.n))
        K, L, R = inset(self.k), inset(self.l), inset(self.r)
        self.KR, self.RL = V2(SB.meet(*K, *R)), V2(SB.meet(*R, *L))
        C = V2(SB.C)
        self.C = C
        self.KT = self.circle(self.k, max)
        self.LT = self.circle(self.l, min)
        a = lambda p: math.atan2(p.y - C.y, p.x - C.x)
        self.aL, self.aK = a(self.LT), a(self.KT)
        mid = math.radians(-60)
        while self.aL > mid:
            self.aL -= 2 * math.pi
        while self.aK < mid:
            self.aK += 2 * math.pi
        n = max(4, int((self.aK - self.aL) / math.radians(9)))
        self.arc = [C + RIN * Vector((math.cos(t), math.sin(t))) for t in (self.aL + (self.aK - self.aL) * i / n for i in range(1, n))]
        self.ring = [self.KT, self.KR, self.RL, self.LT] + self.arc
        self.S1 = (self.KR + self.RL) / 2                               # the wall down the middle, from the tower to the back
        self.S0 = C + (self.S1 - C).normalized() * RIN

    def circle(self, w, pick):
        """u along w where its inside face meets the tower's"""
        o = V2(w.a) - V2(w.n) * TB - self.C if hasattr(self, "C") else None
        t = V2(w.t)
        b = o.dot(t)
        c = o.dot(o) - RIN * RIN
        s = math.sqrt(b * b - c)
        u = pick(-b - s, -b + s)
        return V2(w.a) - V2(w.n) * TB + t * u

    def u_of(self, w, p):
        return (V2(p) - V2(w.a)).dot(V2(w.t))

    def tower_u(self, p):
        a = math.atan2(p[1] - self.C.y, p[0] - self.C.x)
        while a < self.aL - 1e-6:
            a += 2 * math.pi
        while a > self.aL + 2 * math.pi:
            a -= 2 * math.pi
        return (a - self.aL) * RIN

    def tower_P(self, u, z):
        t = self.aL + u / RIN
        return (self.C.x + RIN * math.cos(t), self.C.y + RIN * math.sin(t), z)

    def spine_hit(self, p, d):
        """distance from p along d to the middle wall"""
        s0, s1 = self.S0, self.S1
        e = s1 - s0
        den = d.x * e.y - d.y * e.x
        q = s0 - p
        return (q.x * e.y - q.y * e.x) / den


def on_line(W, win):
    w, u0, u1 = win[:3]
    if isinstance(w, Round):
        return None
    ps = [w.P(u, 0, 0) for u in (u0, u1)]
    if all(abs((V2(p) - V2(W.a)).dot(V2(W.n))) < .06 for p in ps) and abs(V2(w.t).dot(V2(W.t))) > .99:
        return sorted((V2(p) - V2(W.a)).dot(V2(W.t)) for p in ps)
    return None


def in_tower(win):
    w = win[0]
    p = [w.P(u, 0, 0) for u in win[1:3]]
    return all(abs((V2(q) - V2(SB.C)).length - SB.RT) < .12 for q in p)


def build(B):
    LE.engine_mode()
    patch()
    SB.build(B)
    P = Plan()
    M = LE.room_mats()
    wins = list(LE.WINDOWS)
    sill = plain("lme_sill", "#ffffff", .45, 0)
    r = random.Random(1907)
    bands = [("cafe", *CAFE)] + [(i, FLOOR(i), CEIL(i)) for i in range(6)]
    for key, f0, c0 in bands:
        cafe = key == "cafe"
        here = [w for w in wins if f0 - (.9 if cafe else .2) <= w[3] < c0 and w[4] > f0]
        with B.paint((.42, .28, .16) if not cafe else (.30, .19, .11), .03):
            B.flat([P.ring], f0, M["floor"])
        with B.paint((.80, .79, .76) if not cafe else (.70, .64, .50), 0):
            B.flat([P.ring], c0, M["ceil"], up=False)
        bays = key != "cafe" and key < 5
        rooms(B, P, M, key, f0, c0, here, bays, r, sill)
        if bays:
            for s, W in (("k", P.k), ("l", P.l)):
                for b in BAYS[s]:
                    bay(B, W, b, f0, c0, here, M, r)
    attic(B, M)
    brackets(B)
    LE.night_lamps(SB.night()["lamps"], "floodlight of the Sentinel Building")


def rooms(B, P, M, key, f0, c0, wins, bays, r, sill):
    """linings of the three walls and the tower, the middle wall, partitions, furniture and lamps of one storey"""
    cafe = key == "cafe"
    for s, W, a, b in (("k", P.k, P.u_of(P.k, P.KT), P.u_of(P.k, P.KR)), ("l", P.l, P.u_of(P.l, P.RL), P.u_of(P.l, P.LT)), ("r", P.r, P.u_of(P.r, P.KR), P.u_of(P.r, P.RL))):
        holes = []
        for win in wins:
            u = on_line(W, win)
            if u:
                holes.append((u[0], u[1], win[3], win[4]))
                if win[3] > f0 + .05:
                    LE.jambs(B, win[0], win[1], win[2], win[3], win[4], win[5], -TB, M["wall"] if not cafe else M["oak"], sill if not cafe else None)
        if bays:
            holes += [(*bay_span(q, TBAY), f0, c0) for q in BAYS.get(s, ())]
        cuts = [a] + [u for u in (() if cafe else PARTS.get(s, ())) if a < u < b] + [b]
        for i, (u0, u1) in enumerate(zip(cuts, cuts[1:])):
            tint = PAINTS[H(key, s, i) % len(PAINTS)] if not cafe else (.62, .55, .42)
            P_ = lambda u, z, W=W: W.P(u, z, -TB)
            if cafe:
                with B.paint((.22, .13, .07), .02):
                    LE.lining(B, P_, (u0, u1), (f0, 1.9), holes, M["oak"])
                with B.paint(tint, 0):
                    LE.lining(B, P_, (u0, u1), (1.9, c0), holes, M["wall"])
            else:
                with B.paint(tint, 0):
                    LE.lining(B, P_, (u0, u1), (f0, c0), holes, M["wall"])
                if bays:            # the brick's thickness at the sides of each bow
                    for q in (q for q in BAYS.get(s, ()) if q[0] == "round"):
                        x0, x1 = bay_span(q, TBAY)
                        if u0 <= x0 < u1:
                            LE.quad(B, [W.P(x0, f0, 0), W.P(x0, f0, -TB), W.P(x0, c0, -TB), W.P(x0, c0, 0)], M["wall"])
                        if u0 < x1 <= u1:
                            LE.quad(B, [W.P(x1, f0, -TB), W.P(x1, f0, 0), W.P(x1, c0, 0), W.P(x1, c0, -TB)], M["wall"])
    # the tower's inside
    holes = []
    for win in wins:
        if in_tower(win):
            u = sorted(P.tower_u(win[0].P(q, 0, 0)) for q in win[1:3])
            holes.append((u[0], u[1], win[3], win[4]))
            if win[3] > f0 + .05:
                LE.jambs(B, win[0], win[1], win[2], win[3], win[4], win[5], -TT, M["wall"] if not cafe else M["oak"], sill if not cafe else None, step=.3)
    L = (P.aK - P.aL) * RIN
    with B.paint(PAINTS[H(key, "t") % len(PAINTS)] if not cafe else (.62, .55, .42), 0):
        LE.lining(B, P.tower_P, (0, L), (f0, c0), holes, M["wall"], step=.3)
    if cafe:
        cafe_inside(B, P, M, f0, c0, r)
        return
    # the middle wall, partitions with doors, and what stands in the rooms
    dK = -V2(P.k.n)
    dL = -V2(P.l.n)
    ends = {}
    for s, W, d in (("k", P.k, dK), ("l", P.l, dL)):
        for u in PARTS[s]:
            p = V2(W.P(u, 0, -TB))
            t = P.spine_hit(p, d)
            q = p + d * t
            ends[(s, u)] = q
            j = PARTS[s].index(u)
            wall(B, p, q, f0, c0, M, [(t - 1.35, t - .45, 2.1)], PAINTS[H(key, s, j + 1) % len(PAINTS)], PAINTS[H(key, s, j) % len(PAINTS)])
    sp = Wall(None, P.S0, P.S1)
    doors = []                              # one door from each office on Kearny Street through the middle wall
    q = [0] + [(ends[("k", u)] - P.S0).dot(V2(sp.t)) for u in PARTS["k"]] + [sp.L]
    for a, b in zip(q, q[1:]):
        if b - a > 1.6:
            m = (a + b) / 2
            doors.append((m - .45, m + .45, 2.1))
    wall(B, P.S0, P.S1, f0, c0, M, doors, PAINTS[H(key, "s0") % len(PAINTS)], PAINTS[H(key, "s1") % len(PAINTS)])
    for s, W, d in (("k", P.k, dK), ("l", P.l, dL)):
        us = [P.u_of(W, P.KT if s == "k" else P.RL)] + list(PARTS[s]) + [P.u_of(W, P.KR if s == "k" else P.LT)]
        for i, (u0, u1) in enumerate(zip(us, us[1:])):
            furnish(B, P, M, W, d, u0 + .15, u1 - .15, f0, c0, random.Random(H(key, s, i)), key)


def wall(B, a, b, z0, z1, M, doors, ta, tb):
    """a partition 0.1 m thick from a to b; doors (u0, u1, height) along it; ta: the paint on its right hand (seen from a), tb on its left"""
    if (V2(b) - V2(a)).length < .2:
        return
    w = Wall(B, tuple(a), tuple(b))
    holes = [(max(.05, u0), min(w.L - .05, u1), z0, z0 + h) for u0, u1, h in doors if u1 > .1 and u0 < w.L - .1]
    with B.paint(ta, 0):
        B.opening(w, (0, w.L), (z0, z1), holes, M["wall"], .05, .1)
    with B.paint(tb, 0):
        LE.lining(B, lambda u, z: w.P(u, z, -.05), (0, w.L), (z0, z1), holes, M["wall"])
    with B.paint((.25, .15, .08), .03):
        for u0, u1, z_, h in holes:
            for u in (u0, u1 - .06):
                w.slab(u, u + .06, z0, h, -.07, .07, M["oak"], "FLR")
            w.slab(u0, u1, h - .06, h, -.07, .07, M["oak"], "FB")


def furnish(B, P, M, W, d, u0, u1, f0, c0, r, key):
    """a room along wall W between u0 and u1 (inside the partitions): what stands in it, and its lamps"""
    o = V2(W.P(u0, 0, -TB))
    R = LE.Frame(o, W.t, d)
    L = u1 - u0
    depth = lambda u: P.spine_hit(V2(W.P(u0 + u, 0, -TB)), d) - .1
    D = min(depth(.0), depth(L))
    if L < 1.5 or D < 1.6:
        return
    h = LE.hours(r)
    if D > 2.6:
        LE.desk(B, R, .3 + r.random() * max(0, L - 2.2), .7 + r.random() * .4, f0, r, M)
    if D > 3.4 and L > 2.2:
        LE.desk(B, R, max(.2, L - 1.8 - r.random() * .4), 1.0 + r.random() * .5, f0, r, M)
    x = .1
    while x < L - 1.0:
        k = r.random()
        dd = depth(x + .5)
        if dd > 2.2:
            if k < .45:
                LE.shelf(B, R, x, dd - .34, f0, r, M)
                x += .95
            elif k < .7:
                LE.cabinet(B, R, x, dd - .64, f0, r, M)
                x += .52
            else:
                x += .6 + r.random() * .8
        else:
            x += .5
    if r.random() < .6:
        LE.plant(B, R, L - .5, .3, f0, r, M)
    n = 1 if L < 4.6 else 2
    for i in range(n):
        u = L * (i + .5) / n
        p = R.P(u, min(D, depth(u)) / 2, 0)
        LE.pendant(B, (p[0], p[1]), c0, .75, r, M, h)


def bay(B, W, b, f0, c0, wins, M, r):
    """the inside of one bay in one storey: floor, ceiling, its copper walls from inside"""
    t = TBAY
    if b[0] == "rect":
        _, s0, s1, pr = b
        ring = [W.P(s0, 0, 0), W.P(s0, 0, pr), W.P(s1, 0, pr), W.P(s1, 0, 0)]
        a, g, e = (Wall(None, p, q) for p, q in zip(ring, ring[1:]))
        plan = [W.P(s0 + t, 0, -TB), W.P(s1 - t, 0, -TB), W.P(s1 - t, 0, pr - t), W.P(s0 + t, 0, pr - t)]
        sides = [(a, -TB, pr - t), (g, t, g.L - t), (e, t, pr + TB)]
        step = None
    else:
        _, c, half, sag = b
        rr = (half * half + sag * sag) / (2 * sag)
        o = Vector(W.P(c, 0, sag - rr)[:2])
        al = math.degrees(math.asin(half / rr))
        n = math.degrees(math.atan2(W.n.y, W.n.x))
        g = Round(None, o.x, o.y, rr, n - al, n + al, step=.5)
        arc = [g.P(g.L * i / 12, 0, -t) for i in range(13)]
        plan = [W.P(c - half + t, 0, -TB)] + arc + [W.P(c + half - t, 0, -TB)]
        sides = [(g, 0, g.L)]
        step = .3
    pl = [(p[0], p[1]) for p in plan]
    with B.paint((.42, .28, .16), .03):
        B.flat([pl], f0, M["floor"])
    with B.paint((.80, .79, .76), 0):
        B.flat([pl], c0, M["ceil"], up=False)
    tint = PAINTS[H(round(W.P(b[1], 0, 0)[0], 1), round(f0, 2)) % len(PAINTS)]
    for w, u0, u1 in sides:
        holes = []
        for win in wins:
            if win[0] is w or (type(win[0]) is type(w) and close(win[0].P(0, 0, 0), w.P(0, 0, 0)) and close(win[0].P(1, 0, 0), w.P(1, 0, 0))):
                holes.append((win[1], win[2], win[3], win[4]))
        with B.paint(tint, 0):
            LE.lining(B, lambda u, z, w=w: w.P(u, z, -t), (u0, u1), (f0, c0), holes, M["wall"], step)


# the outline of one scroll bracket: s out from the wall, t up, both 0..1; the top (t = 1) follows the soffit
SCROLL = [(0, .03), (.10, 0), (.19, .04), (.24, .13), (.22, .24), (.17, .30), (.20, .42), (.32, .58), (.50, .70), (.70, .77), (.86, .82), (.96, .87), (1, .93), (1, 1), (0, 1)]


def console(B, P, u, w, d0, d1, z0, top, mat):
    """a scroll bracket under a cornice: P(u, z, d) the wall's points, d0 its face, d1 how far out, top(d) the soffit"""
    from mathutils.geometry import tessellate_polygon
    pts = [(d0 + (d1 - d0) * a, top(d0 + (d1 - d0) * a) if b == 1 else z0 + (top(d0 + (d1 - d0) * a) - z0) * b * .97) for a, b in SCROLL]
    T = tessellate_polygon([[Vector((d, z, 0)) for d, z in pts]])
    cd, cz = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    for side, sg in ((u - w / 2, -1), (u + w / 2, 1)):
        for tri in T:
            q = [P(side, pts[i][1], pts[i][0]) for i in tri]
            n = (Vector(q[1]) - Vector(q[0])).cross(Vector(q[2]) - Vector(q[0]))
            ax = Vector(P(side + sg, pts[tri[0]][1], pts[tri[0]][0])) - Vector(q[0])
            B.raw(q if n.dot(ax) > 0 else q[::-1], [[0, 1, 2]], [[(pts[i][0], pts[i][1]) for i in tri]], mat)
    for i in range(len(pts) - 1):
        (da, za), (db, zb) = pts[i], pts[i + 1]
        if da < d0 + 1e-6 and db < d0 + 1e-6:
            continue
        q = [P(u - w / 2, za, da), P(u + w / 2, za, da), P(u + w / 2, zb, db), P(u - w / 2, zb, db)]
        n = (Vector(q[1]) - Vector(q[0])).cross(Vector(q[3]) - Vector(q[0]))
        out = Vector(P(u, (za + zb) / 2, (da + db) / 2)) - Vector(P(u, cz, cd))
        B.raw(q if n.dot(out) > 0 else q[::-1], [[0, 1, 2, 3]], [[(-w / 2, za), (w / 2, za), (w / 2, zb), (-w / 2, zb)]], mat)


def brackets(B):
    """scroll brackets under the main cornice, on both streets and round the tower"""
    ZC = SB.ZC
    soffit = lambda d: ZC + .68 + (d - .34) * .12 / .58
    with B.paint(SB.C1, .04):
        for a, b in ((SB.R0, SB.R1), (SB.L1, SB.L0)):
            w = Wall(B, a, b)
            n = round((w.L - 1.0) / .82)
            for i in range(n + 1):
                console(B, w.P, .5 + (w.L - 1.0) * i / n, .15, .05, .90, ZC + .02, soffit, SB.CU())
        t = Round(B, *SB.C, SB.RT + .14, SB.A0, SB.A1, step=.5)
        top = lambda d: 26.60 + (d - .46) * .18 / .35 if d > .46 else 26.60
        n = round((t.L - .4) / .62)
        for i in range(n + 1):
            console(B, t.P, .2 + (t.L - .4) * i / n, .12, 0, .80, 26.15, top, SB.CU())


def attic(B, M):
    """the drum under the cupola: dark boards behind its eight little windows"""
    D = 1.93 - .25
    r = Round(None, *SB.C, 1.93, -180, 180, step=.4)
    holes = [(w[1], w[2], w[3], w[4]) for w in LE.WINDOWS if isinstance(w[0], Round) and abs(w[0].r - 1.93) < .01]
    rin = Round(None, *SB.C, D, -180, 180, step=.4)
    k = D / 1.93
    with B.paint((.18, .14, .1), .05):
        LE.lining(B, lambda u, z: rin.P(u * k, z), (0, r.L), (27.7, 28.9), holes, M["oak"], .3)
        ring = [rin.P(rin.L * i / 24, 0)[:2] for i in range(24)]
        B.flat([ring], 27.7, M["oak"])
        B.flat([ring], 28.9, M["oak"], up=False)


def cafe_inside(B, P, M, f0, c0, r):
    """the café: a bar along the back wall with shelves and a mirror over it, small round tables with chairs, lamps over them"""
    R = LE.Frame(P.RL, -V2(P.r.t), V2(P.r.n) * -1)
    L = (P.KR - P.RL).length
    h = LE.hours(r, "shop")
    oak = M["oak"]
    mirror = LE.emat("lme_mirror", "#ffffff", .04, 1.0, base=[.85, .85, .83])
    a, b = 1.2, L - 1.6
    with B.paint((.20, .11, .06), .03):
        R.box(B, a, .9, f0, b - a, .62, 1.02, oak)
        R.box(B, a - .05, .85, f0 + 1.02, b - a + .1, .72, .05, oak)
        R.box(B, a, .05, f0, b - a, .45, .9, oak, "xXYZ")
    with B.paint((.75, .75, .72), 0):
        R.box(B, a + .2, .01, f0 + 1.35, b - a - .4, .02, 1.1, mirror, "Y")
    with B.paint((.20, .11, .06), .03):
        for z in (f0 + 1.3, f0 + 2.5):
            R.box(B, a, .02, z, b - a, .28, .035, oak, "YzZ")
    x = a + .1
    while x < b - .15:                       # bottles on the shelves
        for z in (f0 + 1.335, f0 + 2.535):
            if r.random() < .7:
                with B.paint(r.choice(((.12, .2, .06), (.35, .18, .04), (.6, .58, .5), (.05, .06, .05))), .1):
                    R.box(B, x, .08, z, .07, .07, .22 + r.random() * .1, M["paper"], "xXyYZ")
        x += .09 + r.random() * .05
    for i in range(4):
        p = R.P(a + (b - a) * (i + .5) / 4, 1.2, 0)
        LE.pendant(B, (p[0], p[1]), c0, 1.2, r, M, h)
    # tables on a grid, where the floor is wide enough
    ring = P.ring
    def inside(p):
        c = False
        for q0, q1 in zip(ring, ring[1:] + ring[:1]):
            if (q0.y > p.y) != (q1.y > p.y) and p.x < q0.x + (p.y - q0.y) * (q1.x - q0.x) / (q1.y - q0.y):
                c = not c
        return c
    tables = []
    for gx in range(-12, 14):
        for gy in range(-12, 12):
            p = Vector((gx * 1.55, gy * 1.55)) + Vector((.4, .3))
            if inside(p) and all(inside(p + Vector(q)) for q in ((1.1, 0), (-1.1, 0), (0, 1.1), (0, -1.1))) and R_dist(R, p) > 2.4:
                tables.append(p)
    for p in tables:
        table(B, p, f0, r, M)
    for p in tables[::3]:
        LE.pendant(B, (p.x, p.y), c0, 1.4, r, M, h)


def R_dist(R, p):
    return (p - R.o).dot(R.ev)


def table(B, p, f0, r, M):
    with B.paint((.08, .08, .08), 0):
        B.cyl((p.x, p.y, f0), (p.x, p.y, f0 + .02), .22, .22, M["dark"], 10, False, True)
        B.cyl((p.x, p.y, f0 + .02), (p.x, p.y, f0 + .72), .025, .025, M["dark"], 6)
    with B.paint(r.choice(((.62, .6, .55), (.25, .15, .08))), .03):
        B.cyl((p.x, p.y, f0 + .72), (p.x, p.y, f0 + .75), .32, .32, M["oak"], 16, True, True)
    for k in range(r.choice((2, 2, 3))):
        a = r.random() * 6.28
        c = p + Vector((math.cos(a), math.sin(a))) * .55
        F = LE.Frame(c, (math.cos(a + 1.57), math.sin(a + 1.57)), (math.cos(a), math.sin(a)))
        with B.paint((.1, .08, .06), .05):
            F.box(B, -.2, -.2, f0 + .44, .4, .4, .04, M["oak"])
            for u, v in ((-.18, -.18), (.15, -.18), (-.18, .15), (.15, .15)):
                F.box(B, u, v, f0, .03, .03, .44, M["oak"], "xXyY")
            F.box(B, -.2, .17, f0 + .48, .4, .03, .42, M["oak"])
