"""War Memorial Opera House, 1932, Van Ness Avenue: granite and terra cotta, seven arches under paired Doric columns, metal roofs, the fly tower behind.

  tools/b.sh opera_house.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, levels of cornice, attic, roofs and fly tower from the lidar of 2023; bays, arches and courses measured on two straight-on photographs (19.7 and 43 px to the metre)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("war_memorial_opera_house", -428.44, 28.85, math.degrees(1.4089), 19.25, "lidar 2023; front = Van Ness Avenue")
A = lambda: M.ashlar
ST, ST2, ST3 = col("#9a9688"), col("#a39f92"), col("#8b877a")
BLUE = raw("#2f3a3e")                   # steel of doors and windows
VERD = raw("#2f3d37")                   # bronze lamps gone green
BRONZE = raw("#5a4c3a")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
LAMP = lambda: plain("opera_lamp_glow", "#e4ddc8", .3, 0, "#ffe0b0", 9.0)
RM = Rooms(41, .35, .5)
HALL = Lobby("opera_rooms_windows", (9.6, 7.4, 11.5), ("foyer",), .75, .5)       # the vestibule behind the arches of the ground floor
LOGE = Lobby("opera_loge_rooms_windows", (12, 9.4, 13), ("foyer",), .75, .27)    # the grand foyer behind the tall windows of the loggia
P = 6.2                                 # from bay to bay
ZF, ZP, ZB, ZC, ZE, ZK = 1.55, 2.62, 8.95, 10.25, 18.1, 20.35     # floor, plinth, string course, foot of the columns, entablature, cornice
UP = [(0, -50.4), (22.85, -50.4), (22.85, -48.8), (24.4, -48.8), (24.4, -46.95), (27.3, -46.95), (27.3, -45.2), (29.6, -43.15), (33.5, -43.15), (34.75, -41.8), (34.75, -30.4), (33.4, -29.1),
      (29.5, -29.1), (27.3, -26.9), (26.3, -26.9), (26.3, 33.0), (22.3, 33.0), (22.3, 50.3), (0, 50.3)]


def grow(Q, k):
    """an open line of walls moved out by k, mitred"""
    V = [Vector(p) for p in Q]
    nr = [Vector(((b - a).normalized().y, -(b - a).normalized().x)) for a, b in zip(V, V[1:])]
    o = []
    for i, p in enumerate(V):
        if i in (0, len(V) - 1):
            n = nr[0 if i == 0 else -1]
        else:
            a, b = nr[i - 1], nr[i]
            n = (a + b) / max(.25, 1 + a.dot(b))
        o.append((p.x + n.x * k, p.y + n.y * k))
    return o


# ------------------------------------------------------------------ parts

def blocks(B, w, u0, u1, z0, z1, n, arches=(), holes=(), d=0.0, out=.06, gap=.055, vert=1.75, t=.95):
    """rustic courses that stand out of a wall and step round arches (middle, half width, springing) and rectangular holes"""
    h = (z1 - z0) / n
    if not B.fine:
        n, h, gap, vert = max(1, n // 2), (z1 - z0) / max(1, n // 2), .09, 0
    tone = B.tint
    for i in range(n):
        a, b = z0 + h * i + gap / 2, z0 + h * (i + 1) - gap / 2
        cut = [(q[0], q[1]) for q in holes if q[2] < b - .05 and q[3] > a + .05]
        for c, r, zs in arches:
            m = (a + b) / 2 - zs
            if m <= 0:
                cut.append((c - r, c + r))
            elif m < r + t:
                e = math.sqrt((r + t) ** 2 - m * m) - .03
                cut.append((c - e, c + e))
        x, runs = u0, []
        for p, q in sorted(cut):
            if p > x + .03:
                runs.append((x, p))
            x = max(x, q)
        if u1 > x + .03:
            runs.append((x, u1))
        for p, q in runs:
            e = [p, q]
            if vert and q - p > vert * 1.25:
                k = max(1, round((q - p) / vert))
                s = (q - p) / k
                e = [p] + [p + s * (j + (.5 if i % 2 else 0)) for j in range(0 if i % 2 else 1, k)] + [q]
            for j, (s, v) in enumerate(zip(e, e[1:])):
                B.tint = tuple(c * (1 + B.rng.uniform(-.07, .05)) for c in tone)
                w.slab(s + (gap / 2 if j else 0), v - (gap / 2 if j < len(e) - 2 else 0), a, b, d, d + out, A(), "FTBLR" if B.fine else "F")
    B.tint = tone


def lion(B, w, c, z, d):
    with B.paint(ST2, .03):
        w.slab(c - .26, c + .26, z, z + 1.0, d, d + .20, A(), "FLRTB" if B.fine else "FLR")
        if B.fine:
            B.carve(w, "mask_m", c, z + .02, .78, d + .17, 1.3)


def wall_lamp(B, w, u, z, d=0.0):
    """six-sided bronze lantern on a scrolled arm"""
    f = B.fine
    x, y, _ = w.P(u, 0, d + .72)
    m = IRON()
    with B.paint(VERD, .04):
        if f:
            pts = [w.P(u, z - 1.25, d + .05), w.P(u, z - 1.0, d + .30), w.P(u, z - .62, d + .22), w.P(u, z - .45, d + .42), w.P(u, z - .52, d + .66), w.P(u, z - .22, d + .74), w.P(u, z - .02, d + .72)]
            B.tube(pts, .05, m, 6)
            for s in (-1, 1):
                B.tube([w.P(u, z - 1.0, d + .1), w.P(u + s * .16, z - 1.12, d + .12), w.P(u + s * .24, z - .96, d + .12), w.P(u + s * .15, z - .86, d + .12)], .032, m, 5)
            B.cyl(w.P(u, z - 1.25, d), w.P(u, z - 1.25, d + .09), .13, .10, m, 8)
            B.lathe([(.06, -.10), (.20, -.04), (.27, .05), (.25, .10)], m, 6, (x, y, z), smooth=False) if False else B.lathe([(.06, -.10), (.20, -.04), (.27, .05), (.25, .10)], m, 6, (x, y, z))
            B.lathe([(.40, .98), (.44, 1.02), (.44, 1.07), (.30, 1.20), (.16, 1.34), (.10, 1.40), (.13, 1.46), (.05, 1.56), (.0, 1.66)], m, 6, (x, y, z))
            for a in range(6):
                q = math.radians(60 * a)
                B.tube([(x + math.cos(q) * .25, y + math.sin(q) * .25, z + .09), (x + math.cos(q) * .40, y + math.sin(q) * .40, z + 1.0)], .018, m, 4)
                B.sphere((x + math.cos(q) * .43, y + math.sin(q) * .43, z + 1.12), .05, m, 5, 3)
        else:
            B.lathe([(.06, -.10), (.27, .08)], m, 6, (x, y, z))
            B.lathe([(.44, 1.02), (.12, 1.40), (.0, 1.66)], m, 6, (x, y, z))
            beam(B, w.P(u, z - 1.1, d), w.P(u, z - .1, d + .72), .06, .08, m, chamfer=0)
    with B.paint((1, 1, 1), 0):
        B.lathe([(.235, .10), (.385, .98)], LAMP(), 6, (x, y, z))


def tall(B, w, c, ul, ur, z0, zs, h, zt, d=0.0, lit=None, hall=None):
    """arched window of the upper storey: wall round it, archivolt, bars"""
    f = B.fine
    with B.paint(ST, .03):
        w.arch(c - h, c + h, z0, zs, A(), .55, hall or (rooms_mat(), RM(lit, w=1)), ul, ur, zt, d=d, n=12 if f else 6)
    with B.paint(BLUE, 0):
        t, e = TIN(), d - .55
        for u in (-.33, .33):
            top = zs + math.sqrt(max(0, h * h - (u * h) ** 2)) - .02
            w.slab(c + u * h - .035, c + u * h + .035, z0, top, e, e + .08, t, "FLR" if f else "F")
        for z in np.linspace(z0, zs, 4 if f else 3):
            w.slab(c - h, c + h, z, z + .07, e, e + .08, t, "FTB" if f else "F")
        if f:
            rim(B, w, [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 12)[1:-1] + [(c + h, zs), (c + h, z0)], [(0, e + .1), (-.09, e + .09), (-.09, e)], t)
    with B.paint(ST2, .03):
        path = [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 12 if f else 6)[1:-1] + [(c + h, zs), (c + h, z0)]
        rim(B, w, path, [(0, d), (0, d + .06), (.16, d + .07), (.18, d + .12), (.32, d + .13), (.32, d)], A())
        w.slab(c - h - .45, c + h + .45, z0 - .24, z0, d, d + .20, A(), "FLRTB" if f else "F")
        w.slab(c - .20, c + .20, zs + h - .05, zs + h + .62, d, d + .26, A(), "FLRTB" if f else "F")


def entrance(B, w, c, ul, ur, d, kind):
    """arch of the ground floor. kind 0: bronze and glass doors; 1: the walled end arch with a small door; 2: a window over the plinth"""
    f = B.fine
    h, zs = 1.37, 5.72
    m = A()
    dd = d - 1.05
    with B.paint(ST, .03):
        w.arch(c - h, c + h, ZF - .3, zs, m, 1.05, None, ul, ur, ZB, d=d, n=14 if f else 7, sill=False)
        B.wedges(w, c, h, zs, .95, 13, m, d, .06, .10, 1.10, .02)
    lion(B, w, c, zs + h + .02, d + .04)
    t = TIN()
    if kind == 1:
        with B.paint(ST, .03):
            w.rect(c - h, c + h, ZF - .3, zs + h, m, d - .55)
        with B.paint(ST2, .03):
            w.slab(c - .82, c + .82, ZF, ZF + 2.75, d - .55, d - .42, m, "FLR")
            w.slab(c - 1.0, c + 1.0, ZF + 2.75, ZF + 3.0, d - .55, d - .22, m, "FLRTB")
        B.window(w, c - .58, c + .58, ZF + .03, ZF + 2.5, d - .418, HALL.front((c - .58, c + .58), (ZF + .03, ZF + 2.5), "front", ZF), t, BRONZE, (.5,), (.35,), .08, .05, HALL.mat(), .06)
        B.window(w, c - .55, c + .55, ZF + 3.35, ZF + 4.35, d - .53, RM(w=.8), t, BLUE, (.5,), (.5,), .06, .05, None, .05)
        return
    # glass wall: two pairs of doors, a bar, the arch in three lights
    zt = ZF + 2.55
    g = HALL.front((c - h, c + h), (ZF, zs + h), "front", ZF)
    G = lambda x, y: (g[0][0] + (g[1][0] - g[0][0]) * (x - c + h) / (2 * h), g[0][1] + (g[2][1] - g[0][1]) * (y - ZF) / (zs + h - ZF))
    w.rect(c - h, c + h, ZF, zs, HALL.mat(), dd, [G(c - h, ZF), G(c + h, ZF), G(c + h, zs), G(c - h, zs)])
    pts = arc(c, zs, h, 0, 180, 14 if f else 7)
    B.raw([w.P(x, y, dd) for x, y in pts], [list(range(len(pts)))], [[G(x, y) for x, y in pts]], HALL.mat())
    q = "FLR" if f else "F"
    with B.paint(BLUE, 0):
        for u in (-1, -.52, .52, 1):
            s = .07
            a, b = max(c - h, c + u * h - s), min(c + h, c + u * h + s)
            w.slab(a, b, ZF, zs + math.sqrt(max(0, h * h - (u * h) ** 2)) - (.02 if abs(u) < 1 else 0), dd, dd + .12, t, q)
        for z in (zt, zs - .04):
            w.slab(c - h, c + h, z, z + .11, dd, dd + .13, t, "FTB" if f else "F")
        if f:
            rim(B, w, arc(c, zs, h, 180, 0, 14), [(0, dd + .12), (-.10, dd + .11), (-.10, dd)], t)
    if kind == 2:
        with B.paint(ST2, .03):
            w.slab(c - h, c + h, ZF - .3, ZP + .1, dd, dd + .5, m, "FT")
        return
    with B.paint(BRONZE, 0):
        for a, b in ((c - .5 * h, c), (c, c + .5 * h)):
            w.slab(a + .01, a + .10, ZF + .02, zt, dd, dd + .09, t, q)
            w.slab(b - .10, b - .01, ZF + .02, zt, dd, dd + .09, t, q)
            w.slab(a + .1, b - .1, ZF + .02, ZF + .28, dd, dd + .085, t, "FT" if f else "F")
            w.slab(a + .1, b - .1, zt - .12, zt, dd, dd + .085, t, "FB" if f else "F")
        if f:
            for s in (-1, 1):
                w.slab(c + s * .17 - .015, c + s * .17 + .015, ZF + .8, ZF + 1.5, dd + .13, dd + .16, t, "FLRTB")


def banner(B, w, c, tint, txt, d):
    """long cloth between two columns, a word on it from top to bottom"""
    x0, x1, z0, z1 = c - 1.45, c + 1.45, 11.6, 17.6
    f = B.fine
    n, m = (6, 8) if f else (1, 1)
    X = lambda i: x0 + (x1 - x0) * i / n
    Z_ = lambda j: z0 + (z1 - z0) * j / m
    D = lambda i, j: d + (.05 * math.sin(i * 1.3 + c) * math.sin(j * .9 + c * .7) + .10 * math.sin(math.pi * j / m) if f else .04)
    with B.paint(tint, 0):
        B.raw([w.P(X(i), Z_(j), D(i, j)) for j in range(m + 1) for i in range(n + 1)], [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i] for j in range(m) for i in range(n)],
              [[(i / 4, j / 4), ((i + 1) / 4, j / 4), ((i + 1) / 4, (j + 1) / 4), (i / 4, (j + 1) / 4)] for j in range(m) for i in range(n)], CLOTH())
    with B.paint(raw("#3a3f40"), 0):
        for z in (z0 - .03, z1 - .03):
            B.cyl(w.P(x0 - .25, z, d), w.P(x1 + .25, z, d), .035, .035, IRON(), 6 if f else 3)
    if f and txt:
        with B.paint(raw("#d9d2bf"), 0):
            n = len(txt)
            s = 5.2 / n
            for i, ch in enumerate(txt):
                ht = min(.78, s * .82)
                letters(B, w, ch, c - ht * .36, z1 - .42 - s * (i + .5) - ht / 2, ht, d + .17, d + .172, CLOTH(), CLOTH(), width=ht * .72, back=False, serif=True)


# ------------------------------------------------------------------ the front on Van Ness Avenue, right half (mirrored: k = -1)

NAMES = {0: ("#6e1f28", "OPERA"), 1: ("#1d2f4d", "BALLET"), 2: ("#8a5a1e", "SEASON"), 3: ("#24463c", "MUSIC")}


def front(B, own=True):
    """`own`: with the names, banners and steps of the Opera House; without, it is the front of its twin, the Veterans Building"""
    f = B.fine
    m = A()
    # ground floor: one wall over the whole width, so that nothing has to be mirrored
    L = 2 * 22.85 + .5
    w = Wall(B, (-L / 2, -50.65), (L / 2, -50.65))
    cs = [L / 2 + P * i for i in range(-3, 4)]
    e = [0] + [L / 2 + P * (i - 3) + P / 2 for i in range(6)] + [L]
    for i, (c, a, b) in enumerate(zip(cs, e, e[1:])):
        entrance(B, w, c, a, b, 0, (1 if own else 2) if i in (0, 6) else 0)
    with B.paint(ST, .03):
        blocks(B, w, 0, L, ZP, ZB - .12, 11, [(c, 1.37, 5.72) for c in cs])
        x = 0
        for c in cs + [L + 1.37]:  # plinth
            w.slab(x, c - 1.37, ZF - .5, ZP, 0, .16, m, "FTLR")
            x = c + 1.37
    for i in range(8):
        u = L / 2 + P * (i - 3.5) if 0 < i < 7 else (.95 if i == 0 else L - .95)
        wall_lamp(B, w, u, 4.75, .06)
    if f and own:
        dk = plain("lm_letters", "#ffffff", .4, .2)
        with B.paint(raw("#4a4840"), 0):
            for u in (1.62, L - 1.62):
                letters(B, w, "WAR MEMORIAL OPERA HOUSE", u - 1.45, 2.02, .15, .162, .168, dk, dk, width=2.9, back=False, serif=True)
    # string course and balcony
    y0 = -50.4
    v = Wall(B, (-22.85, y0), (22.85, y0))
    H = v.L / 2
    with B.paint(ST2, .03):
        for i in range(-3, 4):  # balconies of the middle and the ends stand out on brackets
            c = H + P * i
            if i in (-3, 0, 3):
                for s in (-1, 1):
                    bracket(B, w, c + s * 2.35, 6.95, ZB - .02, .62, m, 1.0)
                    if f:
                        w.slab(c + s * 2.35 - .36, c + s * 2.35 + .36, 6.70, 6.95, 0, .22, m, "FLRTB")
                w.slab(c - 2.9, c + 2.9, ZB, ZB + .32, 0, 1.15, m, "FLRTB")
                w.slab(c - 3.0, c + 3.0, ZB + .32, ZB + .42, 0, 1.24, m, "FLRTB")
                B.balustrade(w, c - 2.9, c + 2.9, ZB + .42, 1.0, m, n=13 if f else 6, r=.11, d=.92, posts=(.6, .6), seg=6)
                for s in (-1, 1):
                    w.slab(c + s * 2.6 - .29, c + s * 2.6 + .29, ZB + .42, ZB + 1.42, 0, .8, m, "LR")
            else:
                B.balustrade(v, c - 1.75, c + 1.75, ZB + .30, ZC - ZB - .05, m, n=11 if f else 5, r=.11, d=.05, posts=(.1, .1), seg=6)
        for i in range(8):  # pedestals of the columns
            c = H + P * (i - 3.5)
            v.slab(c - 1.42, c + 1.42, ZB, ZC, -.95, .22, m, "FLRT")
            if f:
                v.slab(c - 1.48, c + 1.48, ZC - .18, ZC, -1.0, .30, m, "FLRTB")
                v.slab(c - 1.48, c + 1.48, ZB + .1, ZB + .38, -1.0, .30, m, "FLRTB")
    # columns
    with B.paint(ST2, .03):
        for i in range(8):
            for s in (-1, 1):
                B.doric(P * (i - 3.5) + s * .87, y0 + .55, ZC, ZE - ZC, .50, m, fl=20, seg=16, k=.86)
    # the loggia: floor, back wall with arched doors, ceiling
    yb = -46.7
    q = Wall(B, (-22.85, yb), (22.85, yb))
    for i in range(-3, 4):
        c = H + P * i
        tall(B, q, c, c - P / 2 - (1.15 if i == -3 else 0), c + P / 2 + (1.15 if i == 3 else 0), ZB + .5, 15.0, 1.5, ZE + .05, 0, 1.0,
             (LOGE.mat(), LOGE.front((c - 1.5 + 1.2, c + 1.5 + 1.2), (ZB + .5, 16.5), "loge", ZB + .2)))
        t = NAMES[abs(i)]
        if own:
            banner(B, v, c, raw(t[0]), t[1], -.45)
    with B.paint(ST, .03):
        q.rect(0, q.L, ZB, ZB + .52, m)      # under the windows
    with B.paint(ST2, .03):
        for i in range(8):
            c = H + P * (i - 3.5)
            q.slab(c - .95, c + .95, ZB, ZE, 0, .16, m, "FLR")
        B.flat([[(-22.85, y0), (22.85, y0), (22.85, yb), (-22.85, yb)]], ZB + .3, m)
        B.flat([[(-22.85, y0), (22.85, y0), (22.85, yb), (-22.85, yb)]], ZE + .02, m, up=False)
        for s in (-1, 1):
            r = Wall(B, (s * 22.85, y0 + 1.1), (s * 22.85, yb)) if s < 0 else Wall(B, (s * 22.85, yb), (s * 22.85, y0 + 1.1))
            r.rect(0, r.L, ZB, ZE, m)
    if not own:
        return
    # steps with a walk before the doors
    with B.paint(ST3, .04):
        B.flat([[(-23.6, -52.6), (23.6, -52.6), (23.6, -49.4), (-23.6, -49.4)]], ZF + .03, M.granite)
        r = Wall(B, (-23.6, -52.6), (23.6, -52.6))
        n = 9 if f else 5  # down to y = -58: they cover the narrow flight that the map has here
        B.steps(r, 0, r.L, ZF + .03 - 1.395, ZF + .03, 0, 5.4 / n, n, M.granite)
        for s in (-1, 1):  # cheeks
            x = s * 24.4
            B.prism([(x - .8, -58.2), (x + .8, -58.2), (x + .8, -49.0), (x - .8, -49.0)], -.8, ZF + .18, M.granite, smooth=False)
    if f:
        with B.paint(raw("#4b4f50"), 0):
            for x in (-15.5, -5.2, 5.2, 15.5):
                a, b = (x, -52.9, ZF + .95), (x, -57.7, .35 + .9)
                B.tube([(x, -52.9, ZF), a, b, (x, -57.7, .25)], .024, IRON(), 6)
                B.cyl((x, -55.3, .8), (x, -55.3, 1.78), .02, .02, IRON(), 5)


# ------------------------------------------------------------------ the sides and the back, right half

def side(B):
    f = B.fine
    m = A()
    G = grow(UP, .22)
    for i, ((a, b), (p, q)) in enumerate(zip(zip(UP, UP[1:]), zip(G, G[1:]))):
        if i == 0:
            continue
        w, g = Wall(B, a, b, uo=i * 1.3), Wall(B, p, q, uo=i * 1.3)
        L, K = w.L, g.L
        holes, arches, low_ = [], [], []
        if i == 9:       # side of the pavilion: one great window between pairs of flat columns
            arches = [(L / 2, 1.75, 14.6)]
            low_ = [(K / 2 - 1.1, K / 2 + 1.1, ZF, 5.2)]
        elif i == 14:    # the long side
            n = 9
            arches = [(L * (k + .5) / n, 1.45, 14.6) for k in range(n)]
            low_ = [(K * (k + .5) / n - .85, K * (k + .5) / n + .85, 3.7, 6.5) for k in range(n)]
        elif i in (7, 11):
            holes = [(L / 2 - .55, L / 2 + .55, 11.4, 13.0), (L / 2 - .55, L / 2 + .55, 15.2, 16.8)]
            low_ = [(K / 2 - .6, K / 2 + .6, 4.0, 5.9)]
        elif i == 16:
            holes = [(u - .7, u + .7, z, z + 2.1) for u in (4.3, 8.6, 12.9) for z in (10.8, 14.6)]
            low_ = [(u - .8, u + .8, 3.7, 6.3) for u in (4.3, 8.6, 12.9)]
        elif i == 17:
            holes = [(u - .7, u + .7, z, z + 2.1) for u in (3.4, 8.2, 13.0, 17.8) for z in (10.8, 14.6)]
            low_ = [(u - .8, u + .8, 3.7, 6.3) for u in (3.4, 8.2)] + [(14.5, 18.5, .6, 5.4)]
        # ground floor
        with B.paint(ST, .03):
            B.opening(g, (0, K), (-1.5, ZB + .05), low_, m, 0, .5)
            blocks(B, g, 0, K, ZP, ZB - .12, 11, (), low_, vert=0 if K < 3 else 1.75)
            x = 0
            for h in sorted([(h[0], h[1]) for h in low_ if h[2] < ZP]) + [(K, K)]:
                g.slab(x, h[0], -1.5, ZP, 0, .14, m, "FT" if K > 3 else "FTLR")
                x = h[1]
        for h in low_:
            if h[2] < ZP:
                B.window(g, h[0], h[1], h[2], h[3], -.48, HALL.front(h[:2], h[2:4], str(w.a), h[2]), TIN(), BRONZE, (.5,), (.7,), .10, .08, HALL.mat(), .08)
            else:
                B.window(g, h[0], h[1], h[2], h[3], -.48, RM(), TIN(), BLUE, (.5,), (.62,), .08, .07, None, .05)
                with B.paint(ST2, .03):
                    g.slab(h[0] - .15, h[1] + .15, h[2] - .2, h[2], 0, .2, m, "FLRTB" if f else "F")
                    g.slab(h[0] - .1, h[1] + .1, h[3], h[3] + .55, .06, .12, m, "FLRTB" if f else "F")
        # upper wall
        if arches:
            e = [0] + [(a_[0] + b_[0]) / 2 for a_, b_ in zip(arches, arches[1:])] + [L]
            for (c, h, zs), p_, q_ in zip(arches, e, e[1:]):
                tall(B, w, c, p_, q_, 10.45, zs, h, ZE + .05)
                with B.paint(ST, .03):
                    w.rect(p_, q_, ZB, 10.45, m)
                if i == 14 and p_ > 0:
                    with B.paint(ST2, .03):
                        w.slab(p_ - .42, p_ + .42, ZB, ZE, 0, .14, m, "FLR")
            if i == 9:
                with B.paint(ST2, .03):
                    for s in (-1, 1):
                        for u in (3.0, 4.75):
                            w.slab(L / 2 + s * u - .46, L / 2 + s * u + .46, ZC, ZE - .55, 0, .20, m, "FLR")
                            w.slab(L / 2 + s * u - .54, L / 2 + s * u + .54, ZC - .35, ZC, 0, .30, m, "FLRT")
                            w.slab(L / 2 + s * u - .54, L / 2 + s * u + .54, ZE - .55, ZE - .25, 0, .28, m, "FLRTB" if f else "FLR")
                    w.slab(L / 2 - 2.4, L / 2 + 2.4, ZB, ZB + .35, 0, .95, m, "FLRTB")
                    B.balustrade(w, L / 2 - 2.4, L / 2 + 2.4, ZB + .35, .95, m, n=12 if f else 6, r=.10, d=.75, posts=(.3, .3), seg=5)
                    for s in (-1, 1):
                        bracket(B, w, L / 2 + s * 2.0, 7.2, ZB, .5, m, .95)
        elif i > 1:          # beside the outermost column the loggia is open
            with B.paint(ST, .03):
                B.opening(w, (0, L), (ZB, ZE + .05), holes, m, 0, .4)
            for h in holes:
                B.window(w, h[0], h[1], h[2], h[3], -.38, RM(w=.9), TIN(), BLUE, (.5,), (.5,), .07, .07, None, .05)
                with B.paint(ST2, .03):
                    B.surround(w, *h, m, .2, .07, .14, two=False)
        if i == 9:
            for s in (-1, 1):
                wall_lamp(B, g, K / 2 + s * 2.2, 4.6, .06)
        if i == 14:
            for k in range(1, 9, 2):
                wall_lamp(B, g, K * k / 9, 4.6, .06)


# ------------------------------------------------------------------ cornices, attic, roofs

def bands(B):
    f = B.fine
    m = A()
    G = grow(UP, .22)
    string = [(.0, ZB - .12), (.08, ZB - .08), (.12, ZB + .02), (.20, ZB + .06), (.20, ZB + .24), (.14, ZB + .32), (-.25, ZB + .36)]
    ent = [(-1.2, ZE), (.02, ZE), (.02, ZE + .42), (.07, ZE + .46), (.07, ZE + .72), (.14, ZE + .78), (.14, ZE + .86), (.04, ZE + .9), (.04, ZE + 1.42), (.14, ZE + 1.48), (.20, ZE + 1.62), (.68, ZE + 1.74), (.68, ZE + 2.0), (.80, ZE + 2.14), (.80, ZE + 2.25), (-.2, ZE + 2.36)]
    block = [(-.12, ZK), (-.12, 21.35), (-.05, 21.40), (-.05, 21.55), (-1.3, 21.62)]
    att = [(0, 21.5), (.0, 21.75), (-.05, 21.8), (-.05, 22.42), (.05, 22.48), (.05, 22.6), (0, 22.64), (0, 23.5), (.08, 23.56), (.20, 23.76), (.32, 23.86), (.32, 24.05), (.38, 24.12), (.38, 24.2), (-.6, 24.3)]
    with B.paint(ST2, .03):
        B.band(G, string, m, closed=False)
        B.band(UP, ent, m, closed=False)
    with B.paint(ST, .03):
        B.band(UP, block, m, closed=False)
        B.band(grow(UP, -1.25), att, m, closed=False)
    with B.paint(ST2, .04):
        for i, (a, b) in enumerate(zip(UP, UP[1:])):
            w = Wall(B, a, b)
            if w.L < 1.4:
                continue
            n = max(1, round(w.L / (.62 if f else 1.24)))
            w.repeat(0, w.L, n, .30 if f else .6, ZE + 1.60, ZE + 1.76, .18, .62, m, "FLRB" if f else "FB")
            if f and i in (0, 7, 8, 9, 10, 14):
                k = max(1, round(w.L / 3.1))
                for j in range(k * 2):  # triglyphs
                    u = w.L * (j + .5) / (2 * k)
                    for s in (-.17, 0, .17):
                        w.slab(u + s - .06, u + s + .06, ZE + .92, ZE + 1.40, .04, .09, m, "FLR")
                    w.slab(u - .26, u + .26, ZE + .74, ZE + .80, .1, .18, m, "FB")
    if f:
        g = grow(UP, -1.25)
        with B.paint(ST2, .03):
            for i in (0, 9):  # running scroll on the attic
                w = Wall(B, g[i], g[i + 1])
                n = round(w.L / 1.25)
                for j in range(n):
                    B.carve(w, "wave", w.L * (j + .5) / n, 22.68, w.L / n, 0, .9, height=.76)


def balusters_(B):
    """openings in the blocking course over the front, once for both halves"""
    f = B.fine
    w = Wall(B, (-22.85, -50.28), (22.85, -50.28))
    with B.paint(raw("#3d3b35"), 0):
        for i in range(-3, 4):
            c = w.L / 2 + P * i
            w.rect(c - 1.6, c + 1.6, ZK + .16, 21.32, A(), .012)
    with B.paint(ST2, .03):
        for i in range(-3, 4):
            c = w.L / 2 + P * i
            if f:
                for j in range(12):
                    q = w.P(c - 1.6 + 3.2 * (j + .5) / 12, 0, .06)
                    B.baluster(q[0], q[1], ZK + .16, 21.32 - ZK - .16, .10, A(), 5)


def slope(B, a, b, za, zb, m):
    """a strip of roof between two lines of equal length"""
    for (p, q), (r, s) in zip(zip(a, a[1:]), zip(b, b[1:])):
        d = math.dist(p, q)
        h = math.hypot(math.dist(p, r), zb - za)
        if d < .01:
            continue
        o = max(0, (d - math.dist(r, s)) / 2)
        B.raw([(*p, za), (*q, za), (*s, zb), (*r, zb)] if math.dist(r, s) > .01 else [(*p, za), (*q, za), (*s, zb)], [[0, 1, 2, 3]] if math.dist(r, s) > .01 else [[0, 1, 2]],
              [[(0, 0), (d, 0), (d - o, h), (o, h)]] if math.dist(r, s) > .01 else [[(0, 0), (d, 0), (d / 2, h)]], m)


def roofs(B, F=None):
    """right half"""
    m = F or M.metal
    g = F or A()
    t = raw("#747b76")
    z0, z1 = 24.05, 29.75
    with B.paint(t, .02):
        # front slope and the long side; the pavilion's roof runs into them
        slope(B, [(0, -48.3), (22.9, -48.3), (24.6, -46.6), (24.6, 33)], [(0, -42.6), (19.6, -42.6), (19.6, -42.0), (19.6, 33)], z0, z1, m)
        B.raw([(0, -42.6, z1), (19.6, -42.6, z1), (19.6, 33, z1), (0, 33, z1), (0, 5, 30.7), (0, -40.2, 30.7)], [[0, 1, 2, 3, 4, 5]], [[(0, 0), (19.6, 0), (19.6, 75), (0, 75), (0, 47), (0, 2)]], M.roof if not F else F)
        E = [(24.6, -42.0), (32.6, -42.0), (33.5, -41.2), (33.5, -31.0), (32.6, -30.3), (24.6, -30.3)]
        T = [(19.6, -37.0), (28.4, -37.0), (28.6, -36.8), (28.6, -34.6), (28.4, -34.4), (19.6, -34.4)]
        slope(B, E, T, z0, 29.6, m)
        B.flat([T], 29.6, m)
        # behind the fly tower
        slope(B, [(21.0, 33), (21.0, 49.0), (0, 49.0)], [(16.8, 33), (16.8, 45.2), (0, 45.2)], z0, 29.6, m)
        B.flat([[(0, 33), (16.8, 33), (16.8, 45.2), (0, 45.2)]], 29.6, M.roof if not F else F)
        Wall(B, (21.0, 33.05), (0, 33.05)).rect(0, 21, 29.0, z1 + .02, g)
    with B.paint(ST3, .02):
        B.flat([[(0, -50.0), (22.4, -50.0), (22.4, -48.4), (0, -48.4)]], 21.60, g)
        # wall closing the long side at its end
        B.raw([(24.6, 33, 24.0), (16.8, 33, 24.0), (16.8, 33, z1), (19.6, 33, z1)], [[0, 1, 2, 3]], [[(0, 0), (8, 0), (8, 5.7), (5, 5.7)]], g)
    # fly tower
    X, Y0, Y1, zt = 21.4, 6.8, 30.9, 41.4
    prof = [(0, 28.8), (0, 39.4), (.08, 39.45), (.08, 39.7), (.02, 39.75), (.02, 40.5), (.12, 40.56), (.40, 40.8), (.45, 41.1), (.52, 41.2), (.52, 41.4), (-1.0, 41.5)] if not F else [(0, 28.8), (0, 40.5), (.5, 41.1), (.5, 41.4), (-1, 41.5)]
    line = [(0, Y0), (X, Y0), (X, Y1), (0, Y1)]
    with B.paint(ST, .03):
        B.band(line, prof, g, closed=False)
    if not F:
        with B.paint(ST2, .03):
            for a, b in zip(line, line[1:]):
                w = Wall(B, a, b)
                n = round(w.L / 3.5)
                for i in range(n + 1):
                    u = w.L * i / n
                    if 0 < i < n or w.L > 22:
                        w.slab(max(0, u - .45), min(w.L, u + .45), 29.6, 39.42, 0, .20, g, "FLR")
                if B.fine:
                    for i in range(n):
                        u = w.L * (i + .5) / n
                        rim(B, w, [(u - 1.0, 32.0), (u + 1.0, 32.0), (u + 1.0, 38.4), (u - 1.0, 38.4)], [(0, .0), (.02, .05), (.14, .05), (.16, 0)], g, True)
                    w.repeat(0, w.L, round(w.L / .7), .32, 40.58, 40.78, .1, .36, g, "FLRB")
    with B.paint(t, .02):
        slope(B, [(0, Y0 + .6), (X - .6, Y0 + .6), (X - .6, Y1 - .6), (0, Y1 - .6)], [(0, 12.0), (17.0, 12.0), (17.0, 25.8), (0, 25.8)], 41.45, 46.3, m)
        q = [(9.4, 12.0), (17.0, 12.0), (17.0, 25.8), (9.4, 25.8)]
        B.flat([q], 44.3, m)
        B.flat([[(0, 12), (2.4, 12), (2.4, 25.8), (0, 25.8)]], 44.3, m)
        B.quad((9.4, 12, 44.3), (9.4, 25.8, 44.3), (6.0, 25.8, 48.0), (6.0, 12, 48.0), m)
        B.quad((2.4, 25.8, 44.3), (2.4, 12, 44.3), (6.0, 12, 48.0), (6.0, 25.8, 48.0), m)
        for y, s in ((12, 1), (25.8, 0)):
            v = [(2.4, y, 44.3), (9.4, y, 44.3), (6, y, 48.0)]
            B.poly(v if s else v[::-1], m)
        for y, s in ((12.0, 1), (25.8, 0)):  # inner sides of the hollow roof
            v = [(0, y, 46.3), (17, y, 46.3), (17, y, 44.3), (0, y, 44.3)]
            B.poly(v if s else v[::-1], m)
        v = [(17, 12, 46.3), (17, 25.8, 46.3), (17, 25.8, 44.3), (17, 12, 44.3)]
        B.poly(v, m)


def once(B, F=None):
    """what stands only on one side or in the middle"""
    g = F or A()
    with B.paint(ST3, .03):  # low annex on the south side
        B.box((-29.6, 2.4, 2.3), (6.6, 57.0, 7.4), g, faces="xyYZ")
    if not F:
        with B.paint(ST2, .03):
            B.band([(-26.4, 30.9), (-32.9, 30.9), (-32.9, -26.1), (-26.4, -26.1)], [(0, 5.5), (.10, 5.55), (.16, 5.7), (.16, 5.85), (.0, 5.9), (.0, 6.3), (-.3, 6.35), (-.3, 6.0)], g, closed=False)
        w = Wall(B, (-32.9, 30.9), (-32.9, -26.1))
        for i in range(9):
            u = w.L * (i + .5) / 9
            if i % 4 == 2:
                B.window(w, u - 1.4, u + 1.4, .3, 3.4, .02, HALL.front((u - 1.4, u + 1.4), (.3, 3.4), i, .3), TIN(), BRONZE, (.5,), (.75,), .1, .07, HALL.mat(), .07)
            else:
                B.window(w, u - .8, u + .8, 2.0, 4.0, .02, RM(), TIN(), BLUE, (.5,), (.6,), .08, .06, None, .05)
            if B.fine:
                with B.paint(ST2, .03):
                    w.slab(u - 1.5, u + 1.5, 4.3, 4.45, 0, .12, g, "FLRTB")
    with B.paint(raw("#8b857a"), .02):  # houses on the roof
        for x0, x1, y0, y1, z in ((-3.6, 3.4, -15.9, -3.9, 33.2), (-3.6, 3.4, 1.1, 5.1, 33.2)):
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, (30 + z) / 2), (x1 - x0, y1 - y0, z - 30), F or M.stucco, faces="xXyYZ")
    with B.paint(raw("#d8d4c8"), 0):
        B.cyl((0, -48.9, 21), (0, -48.9, 34.5), .11, .05, F or plain("lm_enamel", "#ffffff", .16, 0), 8 if B.fine and not F else 4)
    if B.fine and not F:
        from flood_building import flag_
        flag_(B, (0, -48.9), 31.4, 34.0)
        with B.paint(raw("#d8d4c8"), 0):
            B.sphere((0, -48.9, 34.6), .15, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)


def both(B, fn, *a):
    for s in (False, True):
        with B.put(flip=s):
            fn(B, *a)


def build(B):
    front(B)
    note("front")
    both(B, side)
    note("sides")
    both(B, bands)
    balusters_(B)
    note("bands")
    both(B, roofs)
    once(B)
    note("roofs")


def far(B):
    F = far_mat()

    def half(B):
        B.band(UP, [(.25, -1.5), (.25, 8.8), (.4, 9.2), (0, 9.4), (0, 19.7), (.8, 20.0), (.8, 20.4), (-.12, 20.5), (-.05, 21.5), (-1.25, 21.6), (-1.25, 23.7), (-.9, 24.2), (-1.9, 24.3)], F, closed=False)
        roofs(B, F)
    both(B, half)
    once(B, F)
    w = Wall(B, (-22.85, -50.4), (22.85, -50.4))        # the amber wall of the loggia shows past the banners, seen from anywhere but straight in front
    g = lkit.plain("opera_loggia_glow", "#8f8879", .8, 0, emit="#ff9a4a", strength=.22)
    for i in range(-3, 4):
        c = 22.85 + P * i
        for a, b, z0, z1 in ((-2.05, -1.45, 11.2, 18.0), (1.45, 2.05, 11.2, 18.0), (-1.45, 1.45, 17.6, 18.0), (-1.45, 1.45, 10.7, 11.6)):
            w.rect(c + a, c + b, z0, z1, g, .08)


def note(s):
    log(s)


def night():
    """amber light in the loggia, white lamps beside the arches"""
    L = []
    for i in range(-3, 4):
        L.append(dict(at=(P * i, -49.2, ZB + .5), to=(P * i, -48.4, 18), area=(4.4, .3), lm=5200, color="#ffb868"))
        L.append(dict(at=(P * i, -50.9, 8.4), to=(P * i, -51.4, 1), area=(2.2, .4), lm=700, color="#ffe0b0"))
    for i in range(8):
        x = P * (i - 3.5) if 0 < i < 7 else (-22.1 if i == 0 else 22.1)
        L.append(dict(at=(x, -51.55, 5.3), to=(x, -50, 5.0), cd=260, cone=176, blend=.6, size=.3, color="#ffe6c0"))
    for s in (-1, 1):
        for y in (-38.4, -33.8):
            L.append(dict(at=(s * 35.9, y, 5.2), to=(s * 34, y, 4.9), cd=260, cone=176, blend=.6, size=.3, color="#ffe6c0"))
        for k in range(1, 9, 2):
            y = -26.9 + 59.9 * k / 9
            L.append(dict(at=(s * 27.7, y, 5.2), to=(s * 26, y, 4.9), cd=260, cone=176, blend=.6, size=.3, color="#ffe6c0"))
        for k in range(9):
            y = -26.9 + 59.9 * (k + .5) / 9
            L.append(dict(at=(s * 27.2, y, 9.6), to=(s * 26.2, y, 17), cd=900, cone=100, blend=1.0, size=.1, color="#fff0dc"))
        L.append(dict(at=(s * 35.4, -36.1, 9.6), to=(s * 34.6, -36.1, 18), cd=1800, cone=110, blend=1.0, size=.1, color="#fff0dc"))
        for x in (6, 16):  # from the roof up the fly tower
            L.append(dict(at=(s * x, 2.5, 31.0), to=(s * x, 6.8, 37), cd=2600, cone=100, blend=1.0, size=.2, color="#fff0dc"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .45) * (1.0 if p["n"][1] < -.7 else .7)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.9, repairs=.7, blocks=(1.7, .74, .04), q=62))
V = [(-70, 20, 110, (0, 0, 20), 50), (-22, 5, 90, (0, -46, 9), 60), (90, 60, 120, (0, 0, 20), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((14, -92, 1.7), (0, -48, 13), 62, 0), ((4.4, -57, 3.1), (-.6, -50, 5.4), 82, 0), ((20, -60, 1.7), (8, -50, 8), 84, 0), ((62, -84, 1.7), (22, -30, 14), 62, 0), ((56, -10, 1.7), (24, -4, 14), 80, 0),
        ((14, -92, 1.7), (0, -48, 13), 62, 1), ((4.4, -57, 3.1), (-.6, -50, 5.4), 82, 1), ((95, -90, 90), (0, 0, 20), 46, 0), ((-90, 80, 70), (0, 0, 20), 50, 0), ((-13, -58, 14), (-9, -49, 14), 80, 0), ((6, -65, 3), (0, -54, .5), 60, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["blocks", "lion", "wall_lamp", "tall", "entrance", "banner", "front", "side", "bands", "balusters_", "roofs", "once", "letters", "bracket"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(x, y) for x, y in UP] + [(-x, y) for x, y in UP[::-1]], extrude=2.2, reach=6.3, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
