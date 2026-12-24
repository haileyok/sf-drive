"""Transamerica Pyramid, 1972, 48 floors, 260 m.   blender -b -P blender/landmarks/transamerica.py -- [--sheet]

Measured from the 2023 lidar: half width of the shaft 24.54 - 0.0894 z, floors 4.13 m apart with sills at 2.11 + 4.13 k, windows
1.475 m apart (the number per floor falls with the width), wings 7.4 m wide from 122 m to 203 m, 20 four-legged frames on an 8.8 m grid.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import lkit
from mathutils.geometry import tessellate_polygon

S = Site("transamerica_pyramid", 1156.45, 1880.43, -99.5, 5.45, "lidar 2023, axis and centre fitted to slices at 20..250 m; front = Montgomery Street")
hw = lambda z: 24.54 - .0894 * z
hs = lambda z: 5.55 - .0885 * (z - 200.5)  # spire
FL, S0, BAY = 4.13, 2.11, 1.475
CONC, CONC2, DARK = col("#bfb8a9"), col("#b3ac9d"), col("#6f6a60")
Z_TOP, Z_SPIRE, Z_TIP = 198.6, 202.2, 258.6
DIR = [((1, 0), (0, -1)), ((0, 1), (1, 0)), ((-1, 0), (0, 1)), ((0, -1), (-1, 0))]  # u and outward direction: front, right hand, back, left hand
WING = {0: 13.55, 2: 13.9}  # front (west, stairs) and back (east, lifts): distance of the outer face
WW = 3.72
GRID = 8.8
SITE = json.loads(Path(__file__).with_name("transamerica_site.json").read_text())
HALL = Lobby("transamerica_rooms_windows", (8.6, 4.2, 9), ("club",), .62, .7, (0,))


def pt(k, u, z, d=0.0, h=hw):
    (ux, uy), (nx, ny) = DIR[k]
    r = h(z) + d
    return (ux * u + nx * r, uy * u + ny * r, z)


def q(B, k, pts, mat, h=hw, uv=None):
    P = [pt(k, *p, h=h) for p in pts]
    B.raw(P, [list(range(len(P)))], [uv or [(p[0] + 40 * k, p[1] + (p[2] if len(p) > 2 else 0) * .7) for p in pts]], mat)


def tetrapods():
    """centres of the 20 frames of the base and their four feet"""
    out = []
    for i in range(6):
        for j in range(6):
            if i in (0, 5) or j in (0, 5):
                x, y = (i - 2.5) * GRID, (j - 2.5) * GRID
                out.append((x, y))
    return out


ZB, HB = 5.35, 1.35          # top of the arcade's piers (the node), height of the ring beams round it
JG, JD = .016, .010          # joints of the precast: 16 mm wide, 10 mm deep
QZ = lambda: sheet_mat("lm_quartz", 2.0, base="quartz")      # white quartz aggregate, blasted (pyramid_sheets.py)
PB = lambda: sheet_mat("lm_pebble", 1.2, base="pebble")      # the exposed aggregate of the ring beams' lower band
GLASS = lambda: plain("transamerica_door_glass", "#20262a", .04, 0)   # the engine's module makes it real glass
BRONZE = lambda: plain("lm_bronze", "#ffffff", .45, .6)


def chamfered(w, h, c):
    return [(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)]


def _in(sec, i, d):
    """vertex i of the counter-clockwise section moved inward so that both its edges move by d"""
    n = len(sec)
    p0, p1, p2 = sec[i - 1], sec[i], sec[(i + 1) % n]
    def nrm(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        return -dy / L, dx / L
    n1, n2 = nrm(p0, p1), nrm(p1, p2)
    k = d / max(.25, 1 + n1[0] * n2[0] + n1[1] * n2[1])
    return p1[0] + (n1[0] + n2[0]) * k, p1[1] + (n1[1] + n2[1]) * k


def member(B, a, b, sec, mats, side=None, joints=(), chips=(), scale=None, caps=(False, False), levels=(), soil=None):
    """a precast piece from a to b. sec: counter-clockwise section (x across along `side`, y the other way), mats[i] the material of the face
    from corner i to i+1. joints: distances from a of the 16 mm joints between pieces (grooves 10 mm deep, their walls real faces).
    chips: (corner, s, length, depth): an arris knocked in. scale(s): the section's size along the piece (taper). levels: more rings (for soil).
    soil(p, n) -> factor on the tint at a corner (world position, face normal): dirt as colour, where the rings put corners."""
    a, b = Vector(a), Vector(b)
    L = (b - a).length
    t = (b - a) / L
    s = Vector(side) if side is not None else t.cross(Vector((0, 0, 1)))
    if s.length < .05:
        s = Vector((1, 0, 0))
    s.normalize()
    n = s.cross(t)
    rings = [(0.0, 0.0), (L, 0.0)] + [(v, 0.0) for v in levels if 0 < v < L]
    for j in joints:
        if JG < j < L - JG:
            rings += [(j - JG / 2, 0.0), (j - JG / 2, JD), (j + JG / 2, JD), (j + JG / 2, 0.0)]
    for k, sc, l, d in chips:
        rings += [(sc - l / 2, 0.0), (sc, 0.0), (sc + l / 2, 0.0)]
    rings.sort(key=lambda r: r[0])
    m = len(sec)
    V = []
    for sv, inset in rings:
        k_ = scale(sv) if scale else 1.0
        S = [(x * k_, y * k_) for x, y in sec]
        S2 = [_in(S, i, inset) if inset else S[i] for i in range(m)]
        for ci, sc, l, d in chips:
            w = 1 - abs(sv - sc) / (l / 2)
            if w > 0 and not inset:
                S2[ci] = _in(S, ci, d * w)
        V += [tuple(a + t * sv + s * x + n * y) for x, y in S2]
    per = [0.0]
    for i in range(m):
        per.append(per[-1] + math.dist(sec[i], sec[(i + 1) % m]))
    by = {}
    for r in range(len(rings) - 1):
        s0, s1 = rings[r][0], rings[r + 1][0]
        for i in range(m):
            j = (i + 1) % m
            F = [r * m + i, (r + 1) * m + i, (r + 1) * m + j, r * m + j]
            by.setdefault(id(mats[i]), (mats[i], [], []))
            by[id(mats[i])][1].append(F)
            by[id(mats[i])][2].append([(s0, per[i]), (s1, per[i]), (s1, per[i + 1]), (s0, per[i + 1])])
    for e, cap in enumerate(caps):
        if cap:
            r = 0 if e == 0 else len(rings) - 1
            F = [r * m + i for i in range(m)]
            F = F[::-1] if e == 0 else F
            by.setdefault(id(mats[0]), (mats[0], [], []))
            by[id(mats[0])][1].append(F)
            by[id(mats[0])][2].append([sec[i] for i in range(m)][::-1] if e == 0 else [sec[i] for i in range(m)])
    tone = 1 + B.rng.uniform(-B.vary, B.vary) if B.vary else 1.0           # one tone for the whole piece
    for mat, F, U in by.values():
        n0 = len(B.f)
        B.raw(V, F, U, mat)
        for fi in range(n0, len(B.f)):
            P = [Vector(B.v[i]) for i in B.f[fi]]
            if soil:
                nn = (P[1] - P[0]).cross(P[2] - P[0])
                nn = nn.normalized() if nn.length > 1e-12 else Vector((0, 0, 1))
            B.cols[fi] = [tuple(c * tone * (soil(p, nn) if soil else 1.0) for c in B.tint) for p in P]


def ccw(ring):
    a = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1] for i in range(len(ring)))
    return ring if a > 0 else ring[::-1]


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def splash(z0):
    """the foot of a piece standing on the paving: rain throws grit up to about 0.4 m, feet and cleaning carts mark the lowest centimetres"""
    def f(p, n):
        h = p[2] - z0
        k = 1 - .17 * (1 - smoothstep(.04, .42, h)) - .06 * (1 - smoothstep(0, 1.3, h))
        if n.z < -.4:
            k *= .9                                          # soffits: dust and the dark of the arcade
        elif n.z > .5:
            k *= .93
        return k
    return f


def weathered(p, n):
    """members in the open: grey dust on what faces up, a cleaner face where the rain washes it, darker under the soffits"""
    if n.z > .5:
        return .9
    if n.z < -.4:
        return .88
    return 1.0 - .04 * smoothstep(0, -.4, n.z)


def chips_for(r, h0, h1, m, count, avoid=()):
    out = []
    while len(out) < count:
        sc = h0 + (h1 - h0) * r.random() ** 1.6
        if any(abs(sc - j) < .07 for j in avoid):
            continue
        out.append((r.randrange(m), sc, r.uniform(.025, .09), r.uniform(.005, .017)))
    return out


def floor_at(x, y):
    """the floor's height over base_y at (x, y) of the model (transamerica_site.json)"""
    h = SITE["heights"]
    fx, fy = (x - h["x0"]) / h["step"], (y - h["y0"]) / h["step"]
    i, j = min(max(int(fx), 0), h["nx"] - 2), min(max(int(fy), 0), h["ny"] - 2)
    u, v = min(max(fx - i, 0), 1), min(max(fy - j, 0), 1)
    Z = h["z"]
    return (Z[j][i] * (1 - u) + Z[j][i + 1] * u) * (1 - v) + (Z[j + 1][i] * (1 - u) + Z[j + 1][i + 1] * u) * v


def base(B, far=False):
    if far:
        return base_far(B)
    r = random.Random(1972)
    C, P = QZ(), PB()
    nodes = set()
    B.vary = .04
    B.tint = CONC
    k = 22.35 / 22
    for x, y in tetrapods():
        top = (x * k, y * k, 17.9)
        for sx in (-1, 1):
            for sy in (-1, 1):
                f = (x + sx * GRID / 2, y + sy * GRID / 2)
                nodes.add((round(f[0], 2), round(f[1], 2)))
                a = Vector((f[0], f[1], ZB + .2))
                L = (Vector(top) - a).length
                member(B, a, top, chamfered(1.0, 1.15, .2), [C] * 8, joints=[1.5 + 2.1 * i for i in range(int((L - 2.2) / 2.1) + 1)], soil=weathered)
        for s in (-1, 1):  # crossed beams over the arcade, with a cluster of lamps in the middle
            a, b = (x - GRID / 2, y - s * GRID / 2, ZB), (x + GRID / 2, y + s * GRID / 2, ZB)
            L = GRID * math.sqrt(2)
            member(B, a, b, chamfered(.62, 1.0, .08), [C] * 8, joints=(L / 4, L / 2 - .42, L / 2 + .42, 3 * L / 4), soil=weathered)
        lamps(B, x, y)
    for x, y in sorted(nodes):
        outer = max(abs(x), abs(y)) > 25
        w = .82 if outer else .74
        z0 = floor_at(x, y)
        j = (.6 + 1.8, .6 + 3.6)                                 # along the pier from 0.6 m under the floor
        member(B, (x, y, z0 - .6), (x, y, ZB), chamfered(2 * w, 2 * w, .25), [C] * 8, side=(1, 0, 0), joints=j,
               chips=chips_for(r, .6 + .08, .6 + 2.3, 8, r.randint(4, 9), j), scale=lambda v, L=ZB - z0 + .6: 1.06 - .06 * min(v / .6, 1) - .2 * max(0, v - .6) / (L - .6),
               levels=(.6, .6 + .1, .6 + .3, .6 + .55, .6 + 1.2), soil=splash(z0))
    # ring beams through the outer and the inner nodes: butt-jointed at the corners, a joint every 2.2 m
    for rr, hh, outer in ((3 * GRID, .62, True), (2 * GRID, .5, False)):
        H = HB if outer else 1.0
        sec = [(-hh, -H / 2), (hh, -H / 2), (hh, -H / 2 + .8), (hh, H / 2 - .15), (hh - .15, H / 2), (-hh, H / 2)] if outer else chamfered(2 * hh, H, .08)
        mats = [C, P, C, C, C, C] if outer else [C] * 8
        sides = [((-rr - hh, -rr), (rr + hh, -rr), True), ((rr, -rr + hh), (rr, rr - hh), False), ((rr + hh, rr), (-rr - hh, rr), True), ((-rr, rr - hh), (-rr, -rr + hh), False)]
        for a, b, full in sides:
            L = math.dist(a, b)
            start = rr + (hh if full else -hh)                   # a joint every 2.2 m from the middle of the side
            js = [start + i * 2.2 for i in range(-14, 15) if JG < start + i * 2.2 < L - JG]
            member(B, (*a, ZB), (*b, ZB), sec, mats, joints=js, caps=(full, full), soil=weathered)
    belts(B, C)
    lobby_front(B, C)


def lamps(B, x, y):
    """four lamps in the corners where the crossed beams meet: bronze tubes on the beams' sides, a lens at the bottom"""
    with B.paint(col("#2b2723"), 0):
        for dx, dy in ((.6, 0), (-.6, 0), (0, .6), (0, -.6)):
            p = (x + dx, y + dy)
            B.cyl((*p, ZB - .86), (*p, ZB - .1), .13, mat=BRONZE(), seg=12, cap1=False)
            B.cyl((*p, ZB - .86), (*p, ZB - .84), .11, mat=BRONZE(), seg=12, cap1=False)
    with B.paint((1, 1, 1), 0):
        for dx, dy in ((.6, 0), (-.6, 0), (0, .6), (0, -.6)):
            B.poly([(x + dx + .1 * math.cos(-t * math.pi / 6), y + dy + .1 * math.sin(-t * math.pi / 6), ZB - .84) for t in range(12)],
                   plain("transamerica_lamp_glow", "#fff2dc", .4, 0, "#ffe2b8", 4.0))


def belts(B, C):
    """the two belts above the frames, with a dark strip between them, and posts over the frames' tips"""
    a, b, c0, d0 = 17.35, 18.75, 20.35, S0 + 5 * FL
    for k in range(4):
        q(B, k, [(-hw(a), a), (hw(a), a), (hw(b), b), (-hw(b), b)], C)
        q(B, k, [(-hw(c0), c0), (hw(c0), c0), (hw(d0), d0), (-hw(d0), d0)], C)
        q(B, k, [(-hw(b), b), (hw(b), b), (hw(b), b, -1.2), (-hw(b), b, -1.2)], C)
        q(B, k, [(-hw(c0), c0, -1.2), (hw(c0), c0, -1.2), (hw(c0), c0), (-hw(c0), c0)], C)
        q(B, k, [(-hw(b), b, -1.1), (hw(b), b, -1.1), (hw(c0), c0, -1.1), (-hw(c0), c0, -1.1)], M.tower_windows, uv=Cells.uv(0, 15, 13, 14, 16, 16))
        for i in range(6):  # posts above the tips of the frames
            u = (i - 2.5) * GRID
            w0, w1 = 1.15, .7
            q(B, k, [(u - w0, b), (u + w0, b), (u + w1, c0), (u - w1, c0)], C)
            for s in (-1, 1):
                e = [(u + s * w0, b), (u + s * w0, b, -1.1), (u + s * w1, c0, -1.1), (u + s * w1, c0)]
                q(B, k, e if s > 0 else e[::-1], C)


DRUM = 1.45     # radius of the revolving doors


def lobby_front(B, C):
    """soffit between lobby and belt, the lobby's glass in bronze, a revolving door in the middle of the three street sides"""
    a = 17.35
    B.vary = 0
    R = 17.0
    B.tint = CONC2
    B.flat([rect_ring(-hw(a), -hw(a), hw(a), hw(a)), rect_ring(-R, -R, R, R)], a, C, up=False)
    B.tint = (1, 1, 1)
    r = random.Random(4)
    Pq = rect_ring(-R, -R, R, R)
    br = BRONZE()
    for i in range(4):
        w = Wall(B, Pq[i], Pq[(i + 1) % 4])
        n = 16
        for j in range(n):
            u0, u1 = w.L * j / n, w.L * (j + 1) / n
            c = Cells(j + i * 40)
            for z0, z1, t in ((4.4, 8.4, 0), (8.9, 12.9, .1), (13.3, a, .0)):
                w.rect(u0, u1, z0, z1, M.tower_windows, 0, c.office(r.choice((0, 1, 3, 4)), j, 1))
        B.tint = col("#3a352f")
        door = i != 2
        if door:
            m = w.L / 2
            us = [0.0] + [(m - DRUM - .1) * (k_ + 1) / 7 for k_ in range(7)] + [m + DRUM + .1 + (m - DRUM - .1) * k_ / 7 for k_ in range(8)]
            glass_wall(B, w, HALL, 0, m - DRUM - .1, -.05, 3.4, 7, br, B.tint, key=i, bar=.1, deep=.16)
            glass_wall(B, w, HALL, m + DRUM + .1, w.L, -.05, 3.4, 7, br, B.tint, key=i + 10, bar=.1, deep=.16)
            glass_wall(B, w, HALL, m - DRUM - .1, m + DRUM + .1, 2.78, 3.4, 1, br, B.tint, key=i + 20, bar=.1, deep=.16)
            revolving(B, w, m, br)
        else:
            us = [w.L * j / n for j in range(n + 1)]
            glass_wall(B, w, HALL, 0, w.L, -.05, 3.4, n, br, B.tint, key=i, bar=.1, deep=.16, dh=2.6)
        for z0, z1 in ((3.4, 4.4), (8.4, 8.9), (12.9, 13.3)):
            w.slab(0, w.L, z0, z1, 0, .12, br, "FTB")
        for u in us:
            w.slab(u - .05, u + .05, -.05, a, 0, .16, br, "FLR")
        w.rect(0, w.L, -.6, -.05, C)
        B.tint = (1, 1, 1)


def revolving(B, w, u, br):
    """a revolving door of four wings in a glass drum, half of it out in the arcade: bronze canopy and floor ring"""
    R, Z = DRUM, 2.75
    G = GLASS()
    ang = lambda th, rad, z: w.P(u + rad * math.sin(th), z, rad * math.cos(th))
    with B.paint(col("#3a352f"), 0):
        for z0, z1, rad in ((Z - .02, Z + .3, R + .06), (-.02, .012, R + .02)):
            ring = ccw([ang(k_ * math.pi / 24, rad, z1)[:2] for k_ in range(48)])
            B.flat([ring], z1, br)
            if z0 > 1:
                B.flat([ring], z0, br, up=False)
            B.walls(ring, z0, z1, br)
        B.cyl(ang(0, 0, 0), ang(0, 0, Z), .07, mat=br, seg=10)
        for th0, th1 in ((math.radians(52), math.radians(128)), (math.radians(232), math.radians(308))):
            for th in (th0, th1):
                B.cyl(ang(th, R, 0), ang(th, R, Z), .045, mat=br, seg=8)
    with B.paint((1, 1, 1), 0):
        for th0, th1 in ((math.radians(52), math.radians(128)), (math.radians(232), math.radians(308))):
            m = 8
            for k_ in range(m):
                a0, a1 = th0 + (th1 - th0) * k_ / m, th0 + (th1 - th0) * (k_ + 1) / m
                for d in (1, -1):
                    p = [ang(a0, R, .012), ang(a1, R, .012), ang(a1, R, Z - .02), ang(a0, R, Z - .02)]
                    B.quad(*(p if d > 0 else p[::-1]), G)
        for k_ in range(4):
            th = math.pi / 4 + k_ * math.pi / 2
            p = [ang(th, .08, .06), ang(th, R - .04, .06), ang(th, R - .04, Z - .06), ang(th, .08, Z - .06)]
            B.quad(*p, G)
            B.quad(*p[::-1], G)
    with B.paint(col("#3a352f"), 0):
        for k_ in range(4):
            th = math.pi / 4 + k_ * math.pi / 2
            for z in (.06, Z - .06):
                B.cyl(ang(th, .08, z), ang(th, R - .04, z), .03, mat=br, seg=6)
            B.cyl(ang(th, R - .04, .06), ang(th, R - .04, Z - .06), .025, mat=br, seg=6)
            B.cyl(ang(th, .7, 1.0), ang(th, R - .12, 1.0), .018, mat=br, seg=6)       # push bar


def base_far(B):
    C = far_mat()
    ZB_, H = 5.35, 1.35
    nodes = set()
    k = 22.35 / 22
    for x, y in tetrapods():
        top = (x * k, y * k, 17.9)
        for sx in (-1, 1):
            for sy in (-1, 1):
                f = (x + sx * GRID / 2, y + sy * GRID / 2)
                nodes.add((round(f[0], 2), round(f[1], 2)))
                beam(B, (f[0], f[1], ZB_ + .2), top, 1.0, 1.15, C, chamfer=0)
    for x, y in sorted(nodes):
        w = .82 if max(abs(x), abs(y)) > 25 else .74
        B.prism([(x - w, y - w), (x + w, y - w), (x + w, y + w), (x - w, y + w)], -3, ZB_, C, caps=(False, False))
    r = 3 * GRID
    B.band(rect_ring(-r, -r, r, r), [(-.62, ZB_ - H / 2), (.62, ZB_ - H / 2), (.62, ZB_ + H / 2 - .15), (.47, ZB_ + H / 2), (-.62, ZB_ + H / 2), (-.62, ZB_ - H / 2)], C)
    a, b, c0, d0 = 17.35, 18.75, 20.35, S0 + 5 * FL
    for kk in range(4):
        q(B, kk, [(-hw(a), a), (hw(a), a), (hw(b), b), (-hw(b), b)], C)
        q(B, kk, [(-hw(c0), c0), (hw(c0), c0), (hw(d0), d0), (-hw(d0), d0)], C)
    R = 17.0
    B.flat([rect_ring(-hw(a), -hw(a), hw(a), hw(a)), rect_ring(-R, -R, R, R)], a, C, up=False)
    B.walls(rect_ring(-R, -R, R, R), -1, a, C)


# ------------------------------------------------------------------ the lot round the tower and Transamerica Redwood Park (transamerica_site.py)

GRANITE = lambda: sheet_mat("lm_granite", 2.0, base="granite")
DUFF = lambda: sheet_mat("lm_duff", 1.0, base="duff")
WOOD = lambda: sheet_mat("lm_board", 2.0, base="board")
IRON = lambda: plain("lm_iron", "#1c1d1e", .5, .0)
WATER = lambda: plain("lm_water", "#0a0f10", .03, 0)
PARK_LAMPS = []          # (x, y, z) of the lanterns, for the engine's lights


def slab(B, pts, r, mat, lip=.004, deep=.008):
    """one paving slab on the floor: its top a hair off level, the edges chamfered down to the joint, which closes 8 mm under the floor"""
    n = len(pts)
    if n < 3:
        return
    pts = ccw(pts)
    dz, tx, ty = r.uniform(-.0015, .0015), r.uniform(-.002, .002), r.uniform(-.002, .002)
    cx, cy = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    top = [_in(pts, i, lip) for i in range(n)]
    T = [(x, y, floor_at(x, y) + dz + tx * (x - cx) + ty * (y - cy)) for x, y in top]
    Bt = [(x, y, floor_at(x, y) - deep) for x, y in pts]
    tone = 1 + r.uniform(-B.vary, B.vary)
    n0 = len(B.f)
    B.raw(T, [list(range(n))], [[(x, y) for x, y, _ in T]], mat)
    for i in range(n):
        j = (i + 1) % n
        e = math.dist(pts[i], pts[j])
        B.raw([Bt[i], Bt[j], T[j], T[i]], [[0, 1, 2, 3]], [[(0, 0), (e, 0), (e, .01), (0, .01)]], mat)
    for fi in range(n0, len(B.f)):
        B.cols[fi] = [tuple(c * tone for c in B.tint)] * len(B.f[fi])


def paving(B, g, mat, tint, vary, seed):
    s, (ox, oy), an = g["size"], g["origin"], math.radians(g["angle"])
    c, sn = math.cos(an), math.sin(an)
    rot = lambda x, y: (ox + x * c - y * sn, oy + x * sn + y * c)
    r = random.Random(seed)
    B.tint, B.vary = tint, vary
    for i, j in g["full"]:
        slab(B, [rot(i * s, j * s), rot((i + 1) * s, j * s), rot((i + 1) * s, (j + 1) * s), rot(i * s, (j + 1) * s)], r, mat)
    for f in g["cut"]:
        slab(B, list(zip(f[0::2], f[1::2])), r, mat)
    B.vary = 0


_r = random.Random(74)
_NS = [(_r.uniform(0, 6.28), _r.uniform(.3, .9), _r.uniform(0, 6.28), _r.uniform(.3, .9)) for _ in range(3)]


def rise(x, y, d):
    """height of the litter over the floor, d metres inside the bed's edge"""
    h = .07 + .11 * smoothstep(.1, 1.6, d)
    h += sum(.012 * math.sin(a + x * f) * math.sin(b + y * g) for a, f, b, g in _NS)
    for X, Y, dd in SITE["trunks"]:
        q = math.hypot(x - X, y - Y) - dd / 2
        if q < 1.6:
            h += .05 * (1 - q / 1.6) ** 2                     # needles and old bark heaped round the trunk
    return h


def beds(B, z):
    """the beds: redwood litter heaped a little towards the middle and round the trunks, a granite curb round each"""
    D = DUFF()
    tr = SITE["trunks"]
    for b in z["beds"]:
        if not b:
            continue
        V = [(x, y, floor_at(x, y) + rise(x, y, d)) for x, y, d in b["v"]]
        F = [t if ((V[t[1]][0] - V[t[0]][0]) * (V[t[2]][1] - V[t[0]][1]) - (V[t[1]][1] - V[t[0]][1]) * (V[t[2]][0] - V[t[0]][0])) > 0 else t[::-1] for t in b["t"]]
        n0 = len(B.f)
        with B.paint((1, 1, 1), 0):
            B.raw(V, F, [[(V[k][0], V[k][1]) for k in t] for t in F], D)
        for fi in range(n0, len(B.f)):                             # fresher, redder litter under the crowns, greyer in the open
            cs = []
            for k in B.f[fi]:
                x, y, _ = B.v[k]
                near = min((math.hypot(x - X, y - Y) for X, Y, _ in tr), default=9)
                w = 1 - smoothstep(1.0, 5.0, near)
                cs.append((.92 + .16 * w, .9 + .04 * w, .9 - .06 * w))
            B.cols[fi] = cs
    G = GRANITE()
    with B.paint(col("#4a4846"), .05):
        for rings in z["curbs"]:
            P2 = [[Vector((x, y, 0)) for x, y in ring] for ring in rings]
            pts = [p for ring in P2 for p in ring]
            T = tessellate_polygon(P2)
            top = [(p.x, p.y, floor_at(p.x, p.y) + .14) for p in pts]
            F = []
            for t in T:
                a_, b_, c_ = (pts[i] for i in t)
                F.append(list(t) if (b_ - a_).cross(c_ - a_).z > 0 else list(t)[::-1])
            B.raw(top, F, [[(top[i][0], top[i][1]) for i in f] for f in F], G)
            for ring in rings:
                for i in range(len(ring)):
                    (x0, y0), (x1, y1) = ring[i], ring[(i + 1) % len(ring)]
                    e = math.hypot(x1 - x0, y1 - y0)
                    if e < 1e-4:
                        continue
                    z0, z1 = floor_at(x0, y0), floor_at(x1, y1)
                    B.raw([(x0, y0, z0 - .03), (x1, y1, z1 - .03), (x1, y1, z1 + .14), (x0, y0, z0 + .14)], [[0, 1, 2, 3]], [[(0, 0), (e, 0), (e, .17), (0, .17)]], G)


def planters(B):
    """the two round planters on the Clay Street side: dark granite, a tree in each (ITEMS), litter inside"""
    G = GRANITE()
    for ring in SITE["planters"]:
        cx, cy = sum(p[0] for p in ring[:-1]) / (len(ring) - 1), sum(p[1] for p in ring[:-1]) / (len(ring) - 1)
        R0 = 2.3
        z = floor_at(cx, cy)
        circ = lambda rad: [(cx + rad * math.cos(t * math.pi / 24), cy + rad * math.sin(t * math.pi / 24)) for t in range(48)]
        with B.paint(col("#3b3a39"), .04):
            B.walls(circ(R0), z - .05, z + .48, G)
            B.walls(circ(R0 - .3)[::-1], z + .3, z + .48, G)
            B.flat([circ(R0), circ(R0 - .3)], z + .48, G)
        with B.paint((1, 1, 1), 0):
            B.flat([circ(R0 - .29)], z + .36, DUFF())
        r = random.Random(int(cx * 100))
        for k in range(28):                                       # bedding round the tree: impatiens in four colours, two rings
            a = (k % 14) * 2 * math.pi / 14 + (.22 if k >= 14 else 0) + r.uniform(-.1, .1)
            rr = (1.05 if k >= 14 else 1.6) + r.uniform(-.08, .08)
            shrub(B, cx + rr * math.cos(a), cy + rr * math.sin(a), z + .34, r.uniform(.24, .32), r.uniform(.26, .34), r,
                  flowers=("#e0588a", "#c8283a", "#efedf0", "#f07060"))


def fountain(B):
    """the pool: blocks of the park's rose granite stepped round its edge, some out into the water and under it; clear water over river pebbles;
    six jets of white water, the middle one 2.3 m"""
    Q = ccw(SITE["fountain"][:-1])
    cx, cy = sum(p[0] for p in Q) / len(Q), sum(p[1] for p in Q) / len(Q)
    z = floor_at(cx, cy)
    G = GRANITE()
    r = random.Random(16)
    inner = [_in(Q, i, .25) for i in range(len(Q))]
    with B.paint(col("#4a4a3c"), .12):
        B.flat([inner], z - .5, PB())                             # the floor under 0.37 m of water
    with B.paint((1, 1, 1), 0):
        B.flat([inner], z - .13, WATER())
    for i in range(len(Q)):
        (x0, y0), (x1, y1) = Q[i], Q[(i + 1) % len(Q)]
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        nx, ny = -uy, ux                                          # inwards
        u = 0.0
        while u < L - .05:
            l = min(r.uniform(.5, 1.1), L - u)
            out = r.choice((.45, .45, .6, .8, 1.0))
            h = r.choice((0.0, 0.0, 0.0, -.06, .07, .14)) if out < .7 else r.choice((-.06, -.09, -.2, 0.0))
            a0 = (x0 + ux * u, y0 + uy * u)
            pts = [a0, (a0[0] + ux * l, a0[1] + uy * l), (a0[0] + ux * l + nx * out, a0[1] + uy * l + ny * out), (a0[0] + nx * out, a0[1] + ny * out)]
            tone = r.uniform(.9, 1.1)
            wet = h < -.02
            with B.paint(tuple(c * tone for c in col("#4c3c35" if wet else "#76605a")), 0):
                B.prism(ccw(pts), z - .5, z + h, G)
            u += l
    jet(B, cx, cy, z - .13, 1.9, .17, r)
    for k in range(5):
        a = k * 2 * math.pi / 5 + .4
        jet(B, cx + .95 * math.cos(a), cy + .95 * math.sin(a), z - .13, r.uniform(.7, 1.2), .11, r)


JET = lambda: plain("transamerica_fountain_jet", "#f4f7f7", .45, 0, double=True)
FOAM = lambda: plain("transamerica_fountain_foam", "#e6ecec", .55, 0)


def jet(B, x, y, zw, h, r0, r):
    """an aerated jet: a white flame of foaming water, ragged at its edge, a few drops flying off, a boil of foam where it lands"""
    V, F = [], []
    seg, nz = 12, 14
    for i in range(nz + 1):
        t = i / nz
        rad = r0 * max(0.0, 1 - t ** 2.2) ** .5 * (1 - .35 * t)
        V += [(x + rad * (1 + r.uniform(-.14, .14)) * math.cos(2 * math.pi * j / seg + .13 * i),
               y + rad * (1 + r.uniform(-.14, .14)) * math.sin(2 * math.pi * j / seg + .13 * i), zw + h * t + r.uniform(-.02, .02) * t)
              for j in range(seg)]
    F += [[k * seg + j, k * seg + (j + 1) % seg, (k + 1) * seg + (j + 1) % seg, (k + 1) * seg + j] for k in range(nz) for j in range(seg)]
    for _ in range(int(25 + 30 * h)):                             # drops: little tetrahedra about the upper half, falling outwards
        t = r.uniform(.3, 1.0)
        a, rr, e = r.uniform(0, 2 * math.pi), r0 * (1 - t) ** .55 + r.uniform(.02, .25) * t, r.uniform(.004, .012)
        cx, cy, cz = x + rr * math.cos(a), y + rr * math.sin(a), zw + h * t * r.uniform(.8, 1.05)
        k0 = len(V)
        V += [(cx + e, cy, cz - e), (cx - e, cy + e, cz - e), (cx - e, cy - e, cz - e), (cx, cy, cz + 1.6 * e)]
        F += [[k0, k0 + 1, k0 + 3], [k0 + 1, k0 + 2, k0 + 3], [k0 + 2, k0, k0 + 3], [k0, k0 + 2, k0 + 1]]
    with B.paint((1, 1, 1), 0):
        B.raw(V, F, [[(0, 0)] * len(f) for f in F], JET())
    R, fs = r0 * 1.7, 16                                          # the boil: a low ragged churn of foam on the water
    V = [(x, y, zw + .05)] + [(x + rr * r.uniform(.7, 1.3) * math.cos(2 * math.pi * j / fs), y + rr * r.uniform(.7, 1.3) * math.sin(2 * math.pi * j / fs),
                               zw + hh * r.uniform(.3, 1.8)) for rr, hh in ((R * .6, .06), (R * 1.0, .035), (R * 1.35, .003)) for j in range(fs)]
    F = [[0, 1 + j, 1 + (j + 1) % fs] for j in range(fs)]
    F += [[1 + k * fs + j, 1 + (k + 1) * fs + j, 1 + (k + 1) * fs + (j + 1) % fs, 1 + k * fs + (j + 1) % fs] for k in range(2) for j in range(fs)]
    with B.paint((1, 1, 1), 0):
        B.raw(V, F, [[(0, 0)] * len(f) for f in F], FOAM())


# ------------------------------------------------------------------ the grove's floor: sword ferns, redwood sorrel, rhododendrons by the fences

FERN = lambda: plain("transamerica_fern_frond", "#ffffff", .5, 0, double=True)
SORREL = lambda: plain("transamerica_sorrel_leaf", "#ffffff", .6, 0, double=True)
SHRUB = lambda: plain("transamerica_shrub_leaf", "#ffffff", .38, 0, double=True)
TWIG = lambda: plain("transamerica_shrub_twig", "#5a4a3c", .85, 0)


class Beds:
    """the beds as triangles of (x, y, d = metres inside the edge), to draw points from"""

    def __init__(self):
        self.T, self.cum, acc = [], [], 0.0
        for b in SITE["zones"]["beds"]:
            if b:
                v = b["v"]
                self.T += [(v[i], v[j], v[k]) for i, j, k in b["t"]]
        for a, b_, c in self.T:
            acc += abs((b_[0] - a[0]) * (c[1] - a[1]) - (b_[1] - a[1]) * (c[0] - a[0])) / 2
            self.cum.append(acc)
        self.area = acc

    def draw(self, r):
        import bisect
        a, b, c = self.T[min(bisect.bisect(self.cum, r.uniform(0, self.area)), len(self.T) - 1)]
        u, v = r.random(), r.random()
        if u + v > 1:
            u, v = 1 - u, 1 - v
        return tuple(a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]) for k in range(3))


class Darts:
    """points that keep their distance: each has a radius, two may come no nearer than the sum"""

    def __init__(self, cell=1.0):
        self.c, self.g = cell, {}

    def free(self, x, y, rad):
        i, j = int(x // self.c), int(y // self.c)
        for di in (-2, -1, 0, 1, 2):
            for dj in (-2, -1, 0, 1, 2):
                for X, Y, R in self.g.get((i + di, j + dj), ()):
                    if (x - X) ** 2 + (y - Y) ** 2 < (rad + R) ** 2:
                        return False
        return True

    def add(self, x, y, rad):
        self.g.setdefault((int(x // self.c), int(y // self.c)), []).append((x, y, rad))


def waves(r, n=4, f=(.12, .35)):
    return [(r.uniform(0, 6.28), r.uniform(0, 6.28), r.uniform(*f)) for _ in range(n)]


def field(x, y, w):
    return sum(math.sin(p + (x * math.cos(t) + y * math.sin(t)) * f) for p, t, f in w) / len(w) * 1.6


def trunk_gap(x, y):
    return min((math.hypot(x - X, y - Y) - d / 2 for X, Y, d in SITE["trunks"]), default=99.0)


def lot_gap(x, y):
    """metres to the lot's edge or to the annex (where shrubs stand against a wall or fence)"""
    P = SITE["lot"]
    best = 99.0
    for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1]):
        L2 = (bx - ax) ** 2 + (by - ay) ** 2 or 1e-9
        t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
        best = min(best, math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)))
    x0, y0, x1, y1 = SITE["annex"]
    best = min(best, math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)))
    return best


def mix(a, b, t):
    return tuple(p + (q - p) * t for p, q in zip(a, b))


def understory(B):
    """sword ferns in drifts, redwood sorrel in the deep shade between them, rhododendrons against the fences and the annex"""
    bd, r, f0 = Beds(), random.Random(311), len(B.f)
    wf, ws, wh = waves(r, f=(.25, .6)), waves(r, f=(.3, .7)), waves(r)
    D = Darts(1.0)
    shrubs = []
    for _ in range(4000):
        x, y, d = bd.draw(r)
        if len(shrubs) >= 34 or d < .7 or field(x, y, wh) < -.1 or lot_gap(x, y) > 3.2:
            continue
        R = r.uniform(.6, 1.05)
        if trunk_gap(x, y) < R * .8 or not D.free(x, y, R + .2):
            continue
        D.add(x, y, R + .2)
        shrubs.append((x, y, R))
    ferns = []
    for _ in range(30000):
        x, y, d = bd.draw(r)
        if len(ferns) >= 2000 or d < .28 or trunk_gap(x, y) < .3:
            continue
        if r.random() > smoothstep(-.6, .2, field(x, y, wf)):
            continue
        s = r.uniform(.6, 1.1)
        if not D.free(x, y, .34 * s):
            continue
        D.add(x, y, .34 * s)
        ferns.append((x, y, s))
    for x, y, R in shrubs:
        shrub(B, x, y, floor_at(x, y) + rise(x, y, 1.0) - .02, R, R * r.uniform(1.1, 1.6), r)
    for x, y, s in ferns:
        fern(B, x, y, floor_at(x, y) + rise(x, y, 1.0), s, r)
    nc = 0
    for _ in range(90000):
        x, y, d = bd.draw(r)
        if nc >= 4500 or d < .15 or field(x, y, ws) < .55 or trunk_gap(x, y) > 5.0 or not D.free(x, y, .05):
            continue
        sorrel(B, x, y, floor_at(x, y) + rise(x, y, d), r)
        nc += 1
    log("understory", f" {len(ferns)} ferns, {nc} clumps of sorrel, {len(shrubs)} rhododendrons, {len(B.f) - f0} faces")


def leafy(B, V, F, C, mat):
    """one call for a plant: V corners, F triangles, C a tint per corner (sRGB-ish as col() gives)"""
    n0 = len(B.f)
    with B.paint((1, 1, 1), 0):
        B.raw(V, F, [[(0, 0)] * len(f) for f in F], mat)
    for fi, f in zip(range(n0, len(B.f)), F):
        B.cols[fi] = [C[k] for k in f]


FERN_C = (col("#2f4a24"), col("#3f6230"), col("#5a7a3c"))           # rachis, blade, young tips
DEAD_C = (col("#5a4632"), col("#7a6040"), col("#8a7050"))


def fern(B, x, y, z, size, r):
    """Polystichum munitum: 14..22 fronds from one crown, arching out, the oldest lying brown on the litter"""
    up = Vector((0, 0, 1))
    V, F, C = [], [], []
    n = r.randint(12, 18)
    tone = r.uniform(.85, 1.12)
    for k in range(n):
        az = 2 * math.pi * k / n + r.uniform(-.3, .3)
        dead = r.random() < .1
        L = size * r.uniform(.6, 1.0)
        e0, droop = (r.uniform(0, .2), r.uniform(.05, .25)) if dead else (r.uniform(.8, 1.3), r.uniform(1.0, 1.7))
        sway = r.uniform(-.2, .2)
        cs = DEAD_C if dead else FERN_C
        cs = [tuple(c * tone * r.uniform(.92, 1.08) for c in cc) for cc in cs]
        N, i0 = 16, 4
        P = Vector((x + .04 * math.cos(az), y + .04 * math.sin(az), z - .02))
        pts = []
        for i in range(N + 1):
            t = i / N
            e, a = e0 - droop * t ** 1.5, az + sway * t
            Dv = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
            pts.append((P.copy(), Dv))
            P = P + Dv * (L / N)
            P.z = max(P.z, z + .015)
        b0 = len(V)
        S0 = pts[0][1].cross(up).normalized()
        V += [tuple(pts[0][0] - S0 * .005), tuple(pts[0][0] + S0 * .005)]
        C += [cs[0], cs[0]]
        rach, mid = {}, {}
        for i in range(i0, N + 1):
            rach[i] = len(V)
            V.append(tuple(pts[i][0]))
            C.append(mix(cs[0], cs[1], i / N))
            if i < N:
                mid[i] = len(V)
                V.append(tuple(pts[i][0].lerp(pts[i + 1][0], .5)))
                C.append(mix(cs[0], cs[1], (i + .5) / N))
        F.append([b0, b0 + 1, rach[i0]])
        for i in range(i0, N):                                    # pinnae alternate, one on each side per step, a gap between
            t = (i + .5) / N
            l = .11 * size * max(0.0, math.sin(math.pi * (t - .12) / .88)) ** .7
            Dv = pts[i][1]
            S = Dv.cross(up).normalized()
            Nb = S.cross(Dv).normalized()
            for sg, i_0, i_1 in ((1, rach[i], mid[i]), (-1, mid[i], rach[i + 1])):
                dp = (S * sg * math.cos(.22) + Nb * math.sin(.22) + Dv * .5).normalized()
                tip = Vector(V[i_0]).lerp(Vector(V[i_1]), .7) + dp * l - up * .15 * l
                V.append(tuple(tip))
                C.append(mix(cs[1], cs[2], t))
                F.append([i_1, i_0, len(V) - 1] if sg == 1 else [i_0, i_1, len(V) - 1])
    leafy(B, V, F, C, FERN())


SORREL_C = (col("#3d6a2c"), col("#4f8034"))


def sorrel(B, x, y, z, r):
    """Oxalis oregana: a clump of 4..8 leaves on thin stalks, three heart-shaped leaflets each, a hand above the litter"""
    V, F, C = [], [], []
    tone = r.uniform(.85, 1.15)
    for _ in range(r.randint(3, 6)):
        a, rr = r.uniform(0, 6.28), r.uniform(0, .09)
        px, py = x + rr * math.cos(a), y + rr * math.sin(a)
        h, s, rot = r.uniform(.05, .15), r.uniform(.025, .04), r.uniform(0, 6.28)
        c0, c1 = (tuple(c * tone * r.uniform(.9, 1.1) for c in cc) for cc in SORREL_C)
        top = len(V)
        V += [(px, py, z + h), (px - .002, py, z - .01), (px + .002, py, z - .01)]
        C += [c0, c0, c0]
        F.append([top + 1, top + 2, top])
        for j in range(3):
            th = rot + j * 2 * math.pi / 3
            ux, uy, wx, wy = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)
            k = len(V)
            V += [(px + ux * s + wx * s * .55, py + uy * s + wy * s * .55, z + h - .25 * s),
                  (px + ux * s * .72, py + uy * s * .72, z + h - .12 * s),
                  (px + ux * s - wx * s * .55, py + uy * s - wy * s * .55, z + h - .25 * s)]
            C += [c1, c1, c1]
            F += [[top, k, k + 1], [top, k + 1, k + 2]]
    leafy(B, V, F, C, SORREL())


SHRUB_C = (col("#2a4020"), col("#3a5a2a"))


def shrub(B, x, y, z, R, H, r, flowers=None):
    """a rhododendron: stems from the ground to the rim of a dome, whorls of long leaves at the stems' ends
    (flowers: colours, then a low bedding plant with five-petalled flowers among its leaves)"""
    ls = min(1.0, .35 + R * .7)
    V, F, C = [], [], []
    T = TWIG()
    tone = r.uniform(.85, 1.1)
    for k in range(int((170 if flowers else 80) * R * H + 30)):
        th, ct, kin = r.uniform(0, 6.28), r.uniform(-.1, 1.0), r.uniform(.78, 1.0)
        st = math.sqrt(max(0.0, 1 - ct * ct))
        p = Vector((x + R * kin * st * math.cos(th), y + R * kin * st * math.sin(th), z + .12 + (H - .12) * kin * max(ct, 0.0)))
        nrm = Vector(((p.x - x) / R ** 2, (p.y - y) / R ** 2, (p.z - z) / H ** 2)).normalized()
        if k % 4 == 0 and not flowers:
            with B.paint((1, 1, 1), 0):
                B.cyl((x + r.uniform(-.15, .15), y + r.uniform(-.15, .15), z - .03), tuple(p - nrm * .05), .012, mat=T, seg=4, cap1=False)
        side0 = nrm.cross(Vector((0, 0, 1)))
        side0 = side0.normalized() if side0.length > 1e-3 else Vector((1, 0, 0))
        side1 = nrm.cross(side0)
        m = r.randint(8, 12)
        c = tuple(cc * tone * r.uniform(.88, 1.12) for cc in SHRUB_C[r.random() < .4])
        bloom = flowers and r.random() < .35
        if bloom:
            m, c = 5, col(r.choice(flowers))
        hub = len(V)
        V.append(tuple(p))
        C.append(c)
        for j in range(m):
            a = 2 * math.pi * j / m + r.uniform(-.2, .2)
            dv = (side0 * math.cos(a) + side1 * math.sin(a) + nrm * .55 + Vector((0, 0, -.35))).normalized()
            sd = dv.cross(nrm)
            sd = sd.normalized() if sd.length > 1e-3 else side0
            l = r.uniform(.1, .17) * ls * (.42 if bloom else 1)
            w = l * (.9 if bloom else .5 if flowers else .32)
            k0 = len(V)
            V += [tuple(p + dv * l * .45 + sd * w / 2), tuple(p + dv * l - Vector((0, 0, .02))), tuple(p + dv * l * .45 - sd * w / 2)]
            C += [c, c, c]
            F += [[hub, k0, k0 + 1], [hub, k0 + 1, k0 + 2]]
    leafy(B, V, F, C, SHRUB())


def stage(B):
    """the little stage: a deck of boards 0.45 m up with a fascia round it, steps where OSM has them"""
    P = ccw(SITE["stage"][:-1])
    z = max(floor_at(x, y) for x, y in P) + .45
    W = WOOD()
    with B.paint(col("#7a5236"), .08):
        xs = [min(p[0] for p in P), max(p[0] for p in P)]
        k = 0
        x = xs[0]
        while x < xs[1] - .01:                                       # boards along y, 140 mm with 6 mm gaps, each cut to the outline
            a, b = x, min(x + .14, xs[1])
            ys = []
            xx = (a + b) / 2
            for i in range(len(P)):
                (x0, y0), (x1, y1) = P[i], P[(i + 1) % len(P)]
                if (x0 - xx) * (x1 - xx) <= 0 and x0 != x1:
                    ys.append(y0 + (y1 - y0) * (xx - x0) / (x1 - x0))
            if len(ys) >= 2:
                y0, y1 = min(ys), max(ys)
                zz = z + random.Random(k).uniform(-.003, .003)
                B.prism([(a, y0), (b - .006, y0), (b - .006, y1), (a, y1)], z - .04, zz, W)
            x += .14
            k += 1
        B.flat([P], z - .04, W)
        B.walls(P, min(floor_at(x, y) for x, y in P) - .05, z - .04, W)
    for line in SITE["steps"]:
        (x0, y0), (x1, y1) = line[0], line[-1]
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        nx, ny = -uy, ux
        zb = floor_at(x0, y0)
        n = 3
        with B.paint(col("#7a5236"), .08):
            for k in range(n):
                zz = zb + (z - zb) * (k + 1) / (n + 1)
                a = (x0 + ux * L * k / n, y0 + uy * L * k / n)
                pts = [(a[0] - nx * .9, a[1] - ny * .9), (a[0] + nx * .9, a[1] + ny * .9), (a[0] + nx * .9 + ux * L * (n - k) / n, a[1] + ny * .9 + uy * L * (n - k) / n),
                       (a[0] - nx * .9 + ux * L * (n - k) / n, a[1] - ny * .9 + uy * L * (n - k) / n)]
                B.prism(ccw(pts), zb - .05, zz, W)


def bench(B, x, y, ang):
    """backless bench of the park: a block of exposed aggregate, a top of five slats"""
    c, s = math.cos(ang), math.sin(ang)
    at = lambda u, v: (x + u * c - v * s, y + u * s + v * c)
    z = floor_at(x, y)
    with B.paint(col("#b9ab95"), .05):
        B.prism(ccw([at(-.8, -.22), at(.8, -.22), at(.8, .22), at(-.8, .22)]), z - .04, z + .38, PB())
    with B.paint(col("#8a6243"), .1):
        for k in range(5):
            v0 = -.275 + k * .112
            B.prism(ccw([at(-.9, v0), at(.9, v0), at(.9, v0 + .104), at(-.9, v0 + .104)]), z + .38, z + .45, WOOD())


def lamp(B, x, y):
    """park lantern: a black post 3.4 m, a glass lantern under a cap"""
    z = floor_at(x, y)
    I = IRON()
    with B.paint((1, 1, 1), 0):
        B.cyl((x, y, z - .05), (x, y, z + .5), .09, mat=I, seg=10)
        B.cyl((x, y, z + .5), (x, y, z + 3.4), .055, mat=I, seg=10)
        B.cyl((x, y, z + 3.4), (x, y, z + 3.48), .14, mat=I, seg=10)
        B.cyl((x, y, z + 3.48), (x, y, z + 3.95), .16, mat=plain("transamerica_parklamp_glow", "#fff4e0", .3, 0, "#ffd9a8", 3.0), seg=12)
        B.cyl((x, y, z + 3.95), (x, y, z + 4.05), .22, mat=I, seg=12)
    PARK_LAMPS.append((x, y, z + 3.7))


def fence(B, line, gaps):
    """black steel pickets 1.1 m high, posts every 2.4 m, open where a path comes through (gaps: distances along the line)"""
    I = IRON()
    s0 = 0.0
    sq = lambda p, h: [(p[0] - h, p[1] - h), (p[0] + h, p[1] - h), (p[0] + h, p[1] + h), (p[0] - h, p[1] + h)]
    with B.paint((1, 1, 1), 0):
        for (x0, y0), (x1, y1) in zip(line, line[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / L, (y1 - y0) / L
            at = lambda u: (x0 + ux * u, y0 + uy * u)
            free = lambda u: not any(a <= s0 + u <= b for a, b in gaps)
            k = 0
            while k * .125 <= L:
                u = k * .125
                if free(u):
                    p = at(u)
                    zb = floor_at(*p)
                    if k % 19 == 0:
                        B.prism(sq(p, .03), zb - .05, zb + 1.22, I)
                    else:
                        B.prism(sq(p, .01), zb + .1, zb + 1.1, I)
                k += 1
            u = 0.0
            while u < L:                                             # rails, broken at the gaps
                if not free(u):
                    u += .125
                    continue
                e = u
                while e < L and free(e):
                    e += .125
                e = min(e, L)
                if e - u > .2:
                    a, b = at(u), at(e)
                    nx, ny = -uy * .012, ux * .012
                    for h, th in ((.14, .025), (1.0, .03)):
                        za, zb_ = floor_at(*a) + h, floor_at(*b) + h
                        Q = [(a[0] - nx, a[1] - ny), (b[0] - nx, b[1] - ny), (b[0] + nx, b[1] + ny), (a[0] + nx, a[1] + ny)]
                        Z = [za, zb_, zb_, za]
                        V = [(q[0], q[1], zz) for q, zz in zip(Q, Z)] + [(q[0], q[1], zz + th) for q, zz in zip(Q, Z)]
                        F = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]
                        B.raw(V, F, [[(0, 0), (1, 0), (1, .03), (0, .03)]] * 6, I)
                u = e + .125
            s0 += L


def annex(B):
    """the low pavilion behind the tower (OSM leaves it out of the park): a band of the tower's precast over glass in bronze, flat roof"""
    x0, y0, x1, y1 = SITE["annex"]
    z = max(floor_at(x, y) for x in (x0, x1) for y in (y0, y1))
    C = QZ()
    br = BRONZE()
    P = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        w = Wall(B, P[i], P[(i + 1) % 4])
        B.tint = CONC
        n = max(2, int(w.L / 2.2))
        js = [w.L * k_ / n for k_ in range(1, n)]
        for u0, u1 in zip([0.0] + [u + .008 for u in js], [u - .008 for u in js] + [w.L]):
            w.slab(u0, u1, 3.6, 6.5, 0, .35, C, "FTB")
        if i != 0:
            B.tint = col("#3a352f")
            glass_wall(B, w, HALL, 0, w.L, z - .05, 3.6, n, br, B.tint, doors=(n // 2,) if i == 2 else (), key=100 + i, bar=.08, deep=.12, dh=2.5)
            for k_ in range(n + 1):
                w.slab(w.L * k_ / n - .04, w.L * k_ / n + .04, z - .05, 3.6, 0, .12, br, "FLR")
        else:
            w.rect(0, w.L, z - .05, 3.6, C)
    B.tint = CONC2
    B.flat([[(x0 - .35, y0 - .35), (x1 + .35, y0 - .35), (x1 + .35, y1 + .35), (x0 - .35, y1 + .35)]], 6.5, C)
    B.flat([[(x0 - .35, y0 - .35), (x1 + .35, y0 - .35), (x1 + .35, y1 + .35), (x0 - .35, y1 + .35)]], 3.6, C, up=False)
    B.tint = (1, 1, 1)


def grounds(B):
    z = SITE["zones"]
    PARK_LAMPS.clear()
    paving(B, z["plaza"], GRANITE(), col("#555457"), .07, 1)
    paving(B, z["park"], GRANITE(), col("#8d7468"), .08, 2)
    paving(B, z["ring"], GRANITE(), col("#7f665c"), .08, 3)
    beds(B, z)
    planters(B)
    fountain(B)
    stage(B)
    annex(B)
    for x, y, a in z["benches"]:                                  # two rows in the seating area, the rest along the paths (transamerica_site.py)
        bench(B, x, y, a)
    for x, y in z["lamps"]:
        lamp(B, x, y)
    understory(B)
    fence(B, [(-36.95, 30.7), (-36.95, 72.5)], [(.3, 2.9), (9.6, 12.8)])
    fence(B, SITE["fences"][1], [(18.5, 21.0)])


def build(B):
    C, G = M.smooth, M.tower_windows
    base(B)
    grounds(B)
    cells = Cells(1972, .5)
    F = int((Z_TOP - S0) // FL) - 1
    for f in range(5, 48):
        zs, zh, zn = S0 + f * FL, S0 + f * FL + 2.35, S0 + (f + 1) * FL
        row, c0 = cells.floor()
        for k in range(4):
            w = hw(zs)
            n = int((2 * w - 1.7) / BAY)
            e = n * BAY / 2
            wing = k in WING and hw(zs) < WING[k] + .3
            # glass: one strip per floor and side
            B.tint = (.75, .8, .82)
            u0 = -e
            q(B, k, [(-e, zs, -.55), (e, zs, -.55), (e, zh, -.55), (-e, zh, -.55)], G, uv=Cells.uv(c0 + k * 5, c0 + k * 5 + n, row, row + 1, 16, 16))
            B.tint = CONC2
            q(B, k, [(-e, zs, .04), (e, zs, .04), (e, zs, -.55), (-e, zs, -.55)], C)
            q(B, k, [(-e, zh, -.55), (e, zh, -.55), (e, zh, .04), (-e, zh, .04)], C)
            for i in range(n + 1):
                u = -e + i * BAY
                if wing and abs(u) < WW - .3:
                    continue
                B.tint = CONC
                B.vary = .06
                a, b = .13, .24
                q(B, k, [(u - a, zs), (u + a, zs), (u + a, zh), (u - a, zh)], C)
                q(B, k, [(u - b, zs, -.55), (u - a, zs), (u - a, zh), (u - b, zh, -.55)], C)
                q(B, k, [(u + a, zs), (u + b, zs, -.55), (u + b, zh, -.55), (u + a, zh)], C)
                if i < n:  # spandrel: the lower corners are cut off and fold back to the piers
                    m0, m1 = u + .015, u + BAY - .015
                    ca, cz = .44, .72
                    zt = zn if f < 47 else Z_SPIRE
                    q(B, k, [(m0 + ca, zh, .04), (m1 - ca, zh, .04), (m1, zh + cz, .04), (m1, zt, .04), (m0, zt, .04), (m0, zh + cz, .04)], C)
                    B.tint = CONC2
                    q(B, k, [(m0 - .02, zh, -.16), (m0 + ca, zh, .04), (m0, zh + cz, .04)], C)
                    q(B, k, [(m1 - ca, zh, .04), (m1 + .02, zh, -.16), (m1, zh + cz, .04)], C)
            # corner piece, and a dark backing for the joints between the panels
            zt = zn if f < 47 else Z_SPIRE
            B.tint = DARK
            q(B, k, [(-e - .13, zh, -.17), (e + .13, zh, -.17), (e + .13, zt, -.03), (-e - .13, zt, -.03)], C)
            B.tint = CONC
            for s in (-1, 1):
                p = [(s * (e + .13), zs, .04), (s * (hw(zs) + .04), zs, .04), (s * (hw(zt) + .04), zt, .04), (s * (e + .13), zt, .04)]
                q(B, k, p if s > 0 else p[::-1], C)
                p = [(s * (e + .13), zs, -.2), (s * (e + .13), zs, .04), (s * (e + .13), zt, .04), (s * (e + .13), zt, -.2)]
                q(B, k, p if s > 0 else p[::-1], C)
            B.vary = 0
    # cornice under the spire
    B.tint = CONC2
    r = hw(Z_SPIRE) + .04
    B.flat([rect_ring(-r, -r, r, r), rect_ring(-hs(Z_SPIRE) + .1, -hs(Z_SPIRE) + .1, hs(Z_SPIRE) - .1, hs(Z_SPIRE) - .1)], Z_SPIRE, C)
    wings(B)
    spire(B)


def wings(B, far=False):
    C = M.smooth if not far else far_mat()
    for k, D in WING.items():
        fl = lambda z: D
        z0 = (24.54 - D) / .0894
        zt, zr = 202.6, 205.6  # eaves, ridge against the spire
        levels = [z0 - 1.5]
        z = S0 + math.ceil((z0 - S0) / FL) * FL + .8
        while z < zt - 1:
            levels.append(z)
            z += FL
        levels.append(zt)
        if far:
            levels = [z0 - 1.5, zt]
        for a, b in zip(levels, levels[1:]):
            j = .07 if not far and b < zt else 0
            for z1, z2, t in ((a, b - j * 3, CONC), (b - j * 3, b - j * 2, DARK), (b - j * 2, b - j, CONC), (b - j, b, DARK)) if j else ((a, b, CONC),):
                B.vary = .03 if t == CONC else 0
                B.tint = t
                c = .35 if not far else 0  # chamfered corners
                q(B, k, [(-WW + c, z1), (WW - c, z1), (WW - c, z2), (-WW + c, z2)], C, fl)
                for s in (-1, 1):
                    if c:
                        p = [(s * (WW - c), z1), (s * WW, z1, -c), (s * WW, z2, -c), (s * (WW - c), z2)]
                        q(B, k, p if s > 0 else p[::-1], C, fl)
                    i1, i2 = min(-c, hw(z1) - D - .6), min(-c, hw(z2) - D - .6)
                    P = [pt(k, s * WW, z1, -c, fl), pt(k, s * WW, z1, i1, fl), pt(k, s * WW, z2, i2, fl), pt(k, s * WW, z2, -c, fl)]
                    U = [(-c, z1), (i1, z1), (i2, z2), (-c, z2)]
                    B.raw(P if s > 0 else P[::-1], [[0, 1, 2, 3]], [U if s > 0 else U[::-1]], C)
        B.tint = CONC2
        B.vary = 0
        ri = hs(zr) - .3
        a = [pt(k, -WW, zt, 0, fl), pt(k, WW, zt, 0, fl), pt(k, WW, zr, ri - D, fl), pt(k, -WW, zr, ri - D, fl)]
        B.quad(*a, C if far else M.alu)
        for s in (-1, 1):
            p = [pt(k, s * WW, zt, 0, fl), pt(k, s * WW, zt, ri - D, fl), pt(k, s * WW, zr, ri - D, fl)]
            B.poly(p if s > 0 else p[::-1], C)


def spire(B, far=False):
    C = M.smooth if not far else far_mat()
    P = plain("transamerica_spire_glow", "#aab4b8", .32, .75, "#ffe9c8", .22) if not far else C
    n = 22
    zs = [Z_SPIRE + (Z_TIP - Z_SPIRE) * i / n for i in range(n + 1)]
    for k in range(4):
        rib = lambda z: min(.62, hs(z) * .55)
        for a, b in zip(zs, zs[1:]) if not far else [(zs[0], zs[-1])]:
            B.tint = (.9, .93, .95) if not far else col("#b9c1c4")
            B.vary = .06
            wa, wb = hs(a) - rib(a), hs(b) - rib(b)
            if far:
                q(B, k, [(-hs(a), a), (hs(a), a), (hs(b), b), (-hs(b), b)], C, hs)
                continue
            q(B, k, [(-wa, a, -.18), (wa, a, -.18), (wb, b, -.18), (-wb, b, -.18)], P, hs)
            B.vary = 0
            B.tint = col("#a9b1b4")
            q(B, k, [(-wb, b - .16, -.02), (wb, b - .16, -.02), (wb, b, -.02), (-wb, b, -.02)], M.alu, hs)
            q(B, k, [(-wb, b, -.02), (wb, b, -.02), (wb, b, -.18), (-wb, b, -.18)], M.alu, hs)
            q(B, k, [(-wb, b - .16, -.18), (wb, b - .16, -.18), (wb, b - .16, -.02), (-wb, b - .16, -.02)], M.alu, hs)
            m = max(1, int(2 * wa / .55))
            for i in range(1, m):  # upright slats
                u = -wa + 2 * wa * i / m
                v = u * wb / wa
                q(B, k, [(u - .05, a, -.06), (u + .05, a, -.06), (v + .05, b - .1, -.06), (v - .05, b - .1, -.06)], M.alu, hs)
                q(B, k, [(u - .05, a, -.18), (u - .05, a, -.06), (v - .05, b - .1, -.06), (v - .05, b - .1, -.18)], M.alu, hs)
                q(B, k, [(u + .05, a, -.06), (u + .05, a, -.18), (v + .05, b - .1, -.18), (v + .05, b - .1, -.06)], M.alu, hs)
        if not far:  # corner ribs
            B.tint = col("#d6d3c8")
            a, b = zs[0], zs[-1]
            for s in (-1, 1):
                p = [(s * (hs(a) - rib(a)), a), (s * hs(a), a), (s * hs(b), b), (s * (hs(b) - rib(b)), b)]
                q(B, k, p if s > 0 else p[::-1], C, hs)
                p = [(s * (hs(a) - rib(a)), a, -.18), (s * (hs(a) - rib(a)), a), (s * (hs(b) - rib(b)), b), (s * (hs(b) - rib(b)), b, -.18)]
                q(B, k, p if s > 0 else p[::-1], C, hs)
    # lantern at the tip
    r = hs(Z_TIP)
    if far:
        B.flat([rect_ring(-r, -r, r, r)], Z_TIP + .8, C)
        B.walls(rect_ring(-r, -r, r, r), Z_TIP, Z_TIP + .8, C)
    else:
        B.tint = (1, 1, 1)
        g = plain("transamerica_beacon_glow", "#e8f0f4", .15, 0, "#ffffff", 14.0)
        B.walls(rect_ring(-r + .1, -r + .1, r - .1, r - .1), Z_TIP, Z_TIP + .75, g)
        B.tint = col("#c9c9c4")
        B.band(rect_ring(-r, -r, r, r), [(-.1, Z_TIP), (.0, Z_TIP), (.0, Z_TIP + .12), (-.1, Z_TIP + .12)], M.alu)
        B.band(rect_ring(-r, -r, r, r), [(-.1, Z_TIP + .72), (.05, Z_TIP + .72), (.05, Z_TIP + .85)], M.alu)
        B.flat([rect_ring(-r - .05, -r - .05, r + .05, r + .05)], Z_TIP + .85, M.alu)
        red = plain("aviation_glow", "#a01010", .3, 0, "#ff1808", 6.0)
        for x, y in ((r, r), (-r, -r)):
            B.sphere((x, y, Z_TIP + 1.05), .14, red, 8, 5)


def far(B):
    F = far_mat()
    base(B, True)
    a, b = S0 + 5 * FL, Z_SPIRE
    n = 6
    for k in range(4):
        q(B, k, [(-hw(a), a), (hw(a), a), (hw(b), b), (-hw(b), b)], F)
    r = hw(b)
    B.flat([rect_ring(-r, -r, r, r)], b, F)
    wings(B, True)
    spire(B, True)


V = [(28, 6, 420, (0, 0, 125), 40), (0, 2, 60, (0, 0, 13), 60), (-50, 25, 330, (0, 0, 130), 45),
     (20, -4, 46, (4, -10, 16), 70), (35, 12, 60, (0, 0, 200), 60), (28, 6, 420, (0, 0, 125), 40), (15, 5, 40, (0, 0, 40), 50), (60, 20, 900, (0, 0, 120), 20), (10, -2, 34, (0, -14, 5), 75)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-52, -47, 1.7), (-18, -18, 9), 62, 0), ((4, -39, 1.7), (0, -20, 7), 72, 0), ((-22, -14, 1.7), (-21, 14, 3.2), 72, 0),
        ((-30.5, -9.5, 1.7), (-26.4, -4.4, 3.2), 62, 0), ((-36, 41.9, 1.7), (0, 48, 2), 72, 0), ((-52, -47, 1.7), (-18, -18, 9), 62, 1), ((-33, -33, 1.7), (0, 0, 110), 72, 0),
        ((13.5, 40.1, 1.7), (21.3, 42.2, .5), 60, 0), ((-46, -38, 1.7), (-25, -24, 1.5), 70, 0), ((-22, 50, 1.7), (3, 60, 1), 70, 0), ((36, 0, 1.7), (31, 8, 1.5), 70, 0),
        ((-18, 42.2, 1.6), (-15, 47.5, .1), 62, 0), ((-30, 41.9, 1.7), (0, 46, 2.5), 72, 1)]


def trunks_for_look(B):
    """only for looking at the park here (--trunks): the grove's trunks, which ITEMS draws in the engine, as plain posts"""
    with B.paint(col("#9a7a68"), .05):
        for X, Y, d in SITE["trunks"]:
            z = floor_at(X, Y)
            B.cyl((X, Y, z - .1), (X, Y, z + 24), d / 2, mat=sheet_mat("lm_redbark", 1.6, base="redbark"), seg=14)


if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("look"):
        ob = built(S, far if flag("far") else (lambda B: (build(B), flag("trunks") and trunks_for_look(B))), ao=not flag("fast"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    R = hw(0) + 2.4
    publish(S, build, far, V, night=(5,), footprint=rect_ring(-27.2, -27.2, 27.2, 27.2), extrude=3.0, reach=7.0, to=800, far_size=2048)
