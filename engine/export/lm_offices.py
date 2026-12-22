"""Blender, CPU: open office floors behind real glass, for the towers of the landmarks (heroes of landmarks_dump.py).

A plate of any outline (counter-clockwise, already moved in behind the glass) round a core: carpet, a ceiling of tiles with troffers on a 2.4 m
grid that are lit surfaces on the hours of their zone of the floor (8 or 4 bands along the core's sides, a third of them dark at any hour;
one rect light per zone stands for its troffers, `inside`), a desk lamp now and then where the ceiling is dark, the core's walls with
doors, low partitions and desks near the windows, where they are seen from outside. Blinds behind some panes: `blinds(glass)` while the script
draws its windows. Lobbies: polished floor, a high ceiling with downlights that burn always.
"""
import math
import random
import zlib
from contextlib import contextmanager

from mathutils import Vector

import landmarks_engine as LE
import lkit
from lkit import plain

H = lambda *x: zlib.crc32(repr(x).encode())
GRID = 2.4


def mats():
    M = LE.room_mats()
    M.update(carpet=LE.emat("lme_carpet", "#ffffff", .95, 0), tiles=LE.emat("lme_ceiling_tiles", "#ffffff", .9, 0),
             troffer=LE.lamp_mat("lme_troffer", 1500, (1, .93, .82)), panel=LE.emat("lme_panel", "#ffffff", .9, 0),
             granite=plain("lme_lobby_floor", "#ffffff", .15, 0), down=LE.lamp_mat("lme_downlight", 6000, (1, .85, .65)),
             lamp=LE.lamp_mat("lme_desk_lamp", 4000))
    return M


def glass(name, base, rough=.02):
    """tinted glass of a tower: `base` the colour light keeps going through it"""
    return LE.emat(name, "#ffffff", rough, 0, flags=["glass"], base=list(base))


class Proxy:
    """a script's material table, with the sheet of painted windows `names` turned into `mat`"""

    def __init__(self, M, names, mat):
        self.M, self.names, self.mat = M, names, mat

    def __getattr__(self, k):
        return self.mat if k in self.names else getattr(self.M, k)


@contextmanager
def blinds(glass_mat, share=.38, seed=0):
    """while drawing: every pane of `glass_mat` (Wall.rect) gets a roller blind behind it now and then, pulled down as far as someone left it"""
    rect = lkit.Wall.rect

    def with_blind(self, u0, u1, z0, z1, mat, d=0.0, uv=None):
        rect(self, u0, u1, z0, z1, mat, d, uv)
        if mat is not glass_mat or u1 - u0 < .4 or z1 - z0 < .8:
            return
        p = self.P(u0, z0)
        r = random.Random(H(seed, round(p[0], 1), round(p[1], 1), round(z0, 1)))
        if r.random() > share:
            return
        zb = z1 - (z1 - z0) * r.choice((.1, .2, .3, .5, .7, .9))
        with self.B.paint(r.choice(((.62, .6, .55), (.7, .68, .63), (.5, .48, .44))), 0):
            rect(self, u0 + .03, u1 - .03, zb, z1 - .02, LE.blind(), d - .10)
    lkit.Wall.rect = with_blind
    try:
        yield
    finally:
        lkit.Wall.rect = rect


# ------------------------------------------------------------------ outlines

def clean(poly, eps=1e-3):
    """no repeated points, no points on a straight line"""
    P = [Vector(p[:2]) for p in poly]
    P = [p for i, p in enumerate(P) if (p - P[i - 1]).length > eps]
    out = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        if abs((b - a).normalized().cross((c - b).normalized())) > 1e-4 or (b - a).dot(c - b) < 0:
            out.append(b)
    return out


def area(poly):
    return sum(poly[i - 1][0] * poly[i][1] - poly[i][0] * poly[i - 1][1] for i in range(len(poly))) / 2


def inset(poly, d):
    """a counter-clockwise outline moved inwards by d, mitred"""
    P = clean(poly)
    if area(P) < 0:
        P = P[::-1]
    n, out = len(P), []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        e1, e2 = (b - a).normalized(), (c - b).normalized()
        n1, n2 = Vector((-e1.y, e1.x)), Vector((-e2.y, e2.x))
        m = n1 + n2
        m = n1 if m.length < 1e-6 else m.normalized()
        out.append(tuple(b + m * (d / max(.25, m.dot(n1)))))
    return out


def inside(poly, x, y):
    c = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i - 1][:2], poly[i][:2]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c


def edge_dist(poly, x, y):
    best = 1e9
    p = Vector((x, y))
    for i in range(len(poly)):
        a, b = Vector(poly[i - 1][:2]), Vector(poly[i][:2])
        e = b - a
        t = max(0.0, min(1.0, (p - a).dot(e) / max(e.length_squared, 1e-12)))
        best = min(best, (a + e * t - p).length)
    return best


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# ------------------------------------------------------------------ one floor

def down(B, x, y, z, hx, hy, mat):
    """a lit panel in the ceiling, facing down"""
    LE.quad(B, [(x - hx, y - hy, z), (x - hx, y + hy, z), (x + hx, y + hy, z), (x + hx, y - hy, z)], mat)


def plate(B, M, ring, core, zf, zc, r, key, deep=4.6, zones=8):
    """one open floor: `ring` the outline behind the glass (counter-clockwise), `core` (x0, y0, x1, y1) or None; desks only within `deep` of
    the glass"""
    if core is None:
        core = (1e9, 1e9, 1e9 + 1, 1e9 + 1)
    cp = rect(*core)
    holes = [cp] if core[0] < 1e8 else []
    with B.paint(r.choice(((.12, .13, .16), (.16, .13, .1), (.13, .15, .14), (.2, .19, .17))), .02):
        B.flat([ring] + holes, zf, M["carpet"])
    with B.paint((.78, .78, .76), 0):
        B.flat([ring] + holes, zc, M["tiles"], up=False)
    with B.paint((.62, .6, .56), 0):
        for i in range(4 if holes else 0):
            a, b = cp[i], cp[(i + 1) % 4]
            lkit.Wall(B, a, b).rect(0, (Vector(b) - Vector(a)).length, zf, zc, M["wall"])
    with B.paint((.2, .17, .14), 0):                 # doors in the core
        for i in range(4 if holes else 0):
            w = lkit.Wall(B, cp[i], cp[(i + 1) % 4])
            for u in (w.L * .3, w.L * .7):
                w.rect(u - .45, u + .45, zf, zf + 2.1, M["wall"], .012)
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    cx, cy = ((core[0] + core[2]) / 2, (core[1] + core[3]) / 2) if holes else ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    x0, y0 = cx + GRID / 2 - GRID * math.ceil((cx - min(xs)) / GRID), cy + GRID / 2 - GRID * math.ceil((cy - min(ys)) / GRID)
    cells = []
    y = y0
    while y < max(ys):
        x = x0
        while x < max(xs):
            if inside(ring, x, y) and not (core[0] - .9 < x < core[2] + .9 and core[1] - .9 < y < core[3] + .9):
                e = edge_dist(ring, x, y)
                if e > .9:
                    cells.append((x, y, e))
            x += GRID
        y += GRID
    # zones: the band of the floor along each side of the core, cut in two along it when zones == 8; each on hours of its own, a third of
    # them dark at any hour (nobody there, or no lease)
    hx, hy = ((core[2] - core[0]) / 2, (core[3] - core[1]) / 2) if holes else ((max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2)

    def zone(x, y):
        dx, dy = (x - cx) / max(hx, .1), (y - cy) / max(hy, .1)
        side = (0 if dy < 0 else 2) if abs(dy) >= abs(dx) else (1 if dx > 0 else 3)
        if zones == 4:
            return side
        along = dx if side in (0, 2) else dy
        return side * 2 + (along > 0)
    hours = [None if r.random() < 1 / 3 else LE.hours(r) for _ in range(zones)]
    for q in range(zones):
        mine = [c for c in cells if zone(c[0], c[1]) == q]
        if not mine:
            continue
        h = hours[q]
        B.word = LE.word(h)
        with B.paint((1, 1, 1), 0):
            for x, y, _ in mine:
                down(B, x, y, zc - .01, .6, .3, M["troffer"])
        B.word = 0
        mx, my = [c[0] for c in mine], [c[1] for c in mine]
        LE.light("rect", ((min(mx) + max(mx)) / 2, (min(my) + max(my)) / 2, zc - .02), len(mine) * 3500, h, f"troffers of a zone of an office floor {key}",
                 kelvin=3500, inside=True, dir=[0, 0, -1], size=[round(max(mx) - min(mx) + 1.2, 2), round(max(my) - min(my) + .6, 2)], right=[1, 0, 0])
    desks = furnish(B, M, [c for c in cells if c[2] < deep], zf, r)
    # now and then someone works on by a desk lamp where the ceiling is dark
    for x, y, F, u, v in desks:
        if hours[zone(x, y)] is not None or r.random() > .05:
            continue
        h = r.choice(((8, 21), (9, 23.5), (17.5, 23), (19, 1.5), (7.5, 19)))
        a, b = u + r.uniform(-.5, .4), v + r.choice((-.45, .3))
        B.word = LE.word(h)
        with B.paint((1, 1, 1), 0):
            F.box(B, a - .09, b - .09, zf + .97, .18, .18, .04, M["lamp"], "xXyYz")
        B.word = 0
        with B.paint((.08, .08, .08), 0):
            F.box(B, a - .01, b - .01, zf + .74, .02, .02, .23, M["dark"], "xXyY")
            F.box(B, a - .1, b - .1, zf + 1.01, .2, .2, .03, M["dark"], "xXyYZ")
        LE.light("point", F.P(a, b, zf + .93), 450, h, f"desk lamp {key}", kelvin=2900, inside=True, radius=.06)


def furnish(B, M, cells, zf, r):
    """what one sees of the desks through the glass from the street: under some troffers a pair of desks (one block), the low partition
    between them, a chair; returns where the desks are"""
    out = []
    for x, y, _ in cells:
        if r.random() > .6:
            continue
        F = LE.Frame((0, 0), (1, 0), (0, 1)) if r.random() < .5 else LE.Frame((0, 0), (0, 1), (-1, 0))
        u, v = (x, y) if F.eu.x > .5 else (y, -x)
        with B.paint(r.choice(((.55, .5, .42), (.62, .6, .55), (.8, .79, .76))), .03):
            F.box(B, u - .75, v - .72, zf, 1.5, 1.44, .74, M["oak"], "xXyYZ")
        with B.paint(r.choice(((.42, .4, .36), (.3, .33, .36), (.45, .38, .3))), .03):
            F.box(B, u - .8, v - .03, zf + .74, 1.6, .06, .46, M["panel"], "yYZ")
        if r.random() < .6:
            with B.paint((.05, .05, .05), .1):
                s = r.choice((-1, 1))
                F.box(B, u + r.uniform(-.5, .1), v + s * 1.05 - .25, zf, .45, .5, .9, M["dark"], "xXyYZ")
        out.append((x, y, F, u, v))
    return out


def lobby(B, M, ring, core, zf, zc, r, key):
    """the hall behind the glass of the ground floor: polished floor, a dark core, downlights in the ceiling that burn always"""
    cp = rect(*core)
    with B.paint((.24, .22, .2), .03):
        B.flat([ring, cp], zf, M["granite"])
    with B.paint((.74, .73, .7), 0):
        B.flat([ring, cp], zc, M["tiles"], up=False)
    with B.paint((.16, .14, .12), 0):
        for i in range(4):
            a, b = cp[i], cp[(i + 1) % 4]
            lkit.Wall(B, a, b).rect(0, (Vector(b) - Vector(a)).length, zf, zc, M["wall"])
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    pts = []
    y = min(ys) + 1.5
    while y < max(ys) - 1.0:
        x = min(xs) + 1.5
        while x < max(xs) - 1.0:
            if inside(ring, x, y) and edge_dist(ring, x, y) > 1.2 and not (core[0] - 1 < x < core[2] + 1 and core[1] - 1 < y < core[3] + 1):
                pts.append((x, y))
            x += 3.0
        y += 3.0
    B.word = LE.word((0, 24))
    with B.paint((1, 1, 1), 0):
        for x, y in pts:
            down(B, x, y, zc - .01, .09, .09, M["down"])
    B.word = 0
    for x, y in pts[::2]:
        LE.light("spot", (x, y, zc - .03), 1600, (0, 24), f"downlights of the lobby {key}", kelvin=3000, inside=True, dir=[0, 0, -1], angle=[25, 40])
