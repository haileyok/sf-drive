"""Asian Art Museum, the Main Library of 1917, Larkin and Fulton Street: grey granite, a loggia of ten Ionic columns, thirteen arches along Fulton Street, a cresting of palmettes.

  tools/b.sh asian_art_museum.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, eaves, roofs, terrace and the low wing of 2020 from the lidar of 2023; bays and heights of the front measured on a straight-on photograph (49 px to the metre), the side bays counted
on two others. The banners and the bronze vessels are invented, the wing's cladding is simplified."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from opera_house import slope
from st_francis import volute

S = Site("asian_art_museum", -1.18, 220.56, 260.72, 19.7, "lidar 2023; front = Larkin Street", lots=[255])
_npz = SCRATCH / "work/landmarks/reliefs_museum.npz"
A = lambda: M.ashlar
MR = lambda: sheet_mat("lm_mrelief", 1.0, base="mrelief")
ST, ST2, ST3 = col("#a5a29a"), col("#aca99f"), col("#94918a")
WHITE = raw("#c9c8c0")                  # painted lattice of the great windows
BRONZE = raw("#4a3c2c")
DKBR = raw("#2c2620")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
VESSEL = lambda: plain("lm_bronze", "#ffffff", .45, .6)
LAMP = lambda: plain("aam_lamp_glow", "#e4ddc8", .3, 0, "#ffd9a0", 9.0)
RM = Rooms(53, .10, .75)
HALL = Lobby("aam_rooms_windows", (9.0, 5.7, 11.5), ("foyer",), .8, .4)
P = 6.33                                # bays of the front
XB = 15.9                               # where the middle of the front steps back
#   door floor 0; plinth, string course, foot of the order, its head, second cornice, main cornice, foot of the cresting
ZP, ZS, ZO, ZH, ZA, ZC, ZK = 1.07, 5.72, 7.0, 16.0, 17.18, 19.05, 20.30
LOW_ = -4.4
#   street faces, counter-clockwise; every corner of the pavilions is notched
OUT = [(-28.3, -32.7), (-28.3, -33.25), (-28.65, -33.25), (-28.65, -46.5), (-28.3, -46.5), (-28.3, -47.05), (-27.75, -47.05), (-27.75, -47.4), (-XB, -47.4), (-XB, -47.1), (XB, -47.1), (XB, -47.4),
       (27.75, -47.4), (27.75, -47.05), (28.3, -47.05), (28.3, -46.5), (28.65, -46.5), (28.65, -34.4), (28.3, -34.4), (28.3, 34.4), (28.65, 34.4), (28.65, 46.0), (28.3, 46.0), (28.3, 46.55),
       (27.75, 46.55), (27.75, 46.9), (13.5, 46.9), (13.5, 46.55), (12.9, 46.55)]
KIND = {2: "pav", 7: "pav", 9: "loggia", 11: "pav", 16: "pav", 18: "mid", 20: "pav", 25: "pav"}
XN = -27.3                              # wall of the north side


def note(s):
    log(s)


def relief(B, w, cell, u, z, width=None, d=0.0, height=None, depth=1.0):
    if not any(k.startswith("aa_crest") for k in classic._rel):
        classic.rel("mask_m")
        q = np.load(_npz)
        for k in q.files:
            classic._rel[k] = q[k]
    B.carve(w, cell, u, z, width, d, depth, height, mat=MR())


def strip(B, w, cell, u0, u1, z, h, d, every=None):
    """a running ornament as flat plates with their relief in the normal map; far from the eye"""
    if any(k.startswith("aa_crest") for k in classic._rel) is False:
        relief(B, w, "aa_egg", (u0 + u1) / 2, z, .01, d - .05)
    s = classic.rel(cell)[3]
    k = h / s[1]
    n = max(1, round((u1 - u0) / (s[0] * k)))
    p = (u1 - u0) / n
    for i in range(n):
        v, f, t, _ = classic.rel(cell)
        ux = (t[:, 0].max() - t[:, 0].min()) / (v[:, 0].max() - v[:, 0].min())
        uy = (t[:, 1].max() - t[:, 1].min()) / (v[:, 1].max() - v[:, 1].min())
        U0, V0 = t[:, 0].min() - v[:, 0].min() * ux, t[:, 1].min() - v[:, 1].min() * uy
        e = .002
        w.rect(u0 + p * i, u0 + p * (i + 1), z, z + h, MR(), d, [(U0 + e, V0 + e), (U0 + s[0] * ux - e, V0 + e), (U0 + s[0] * ux - e, V0 + s[1] * uy - e), (U0 + e, V0 + s[1] * uy - e)])


# ------------------------------------------------------------------ parts of the order

def pilaster(B, w, u0, u1, d0=-.24):
    f, m = B.fine, A()
    w.slab(u0, u1, ZO, ZH, d0, 0, m, "FLR")
    if not f:
        w.slab(u0 - .06, u1 + .06, ZO, ZO + .5, d0, .07, m, "FLRT")
        w.slab(u0 - .05, u1 + .05, ZH - .26, ZH, d0, .07, m, "FLRB")
        return
    for a, b, o in ((0, .26, .10), (.26, .40, .07), (.40, .52, .03)):
        w.slab(u0 - o, u1 + o, ZO + a, ZO + b, d0, o, m, "FLRT")
    w.slab(u0 - .02, u1 + .02, ZH - .34, ZH - .29, d0, .025, m, "FLRTB")
    w.slab(u0 - .05, u1 + .05, ZH - .22, ZH - .08, d0, .05, m, "FLRB")
    strip(B, w, "aa_egg", u0 - .05, u1 + .05, ZH - .22, .14, .053)
    w.slab(u0 - .09, u1 + .09, ZH - .08, ZH, d0, .09, m, "FLRB")


def lattice(B, w, c, h, z0, zs, d):
    """white bars in squares, each with a cross and its diagonals"""
    f, t = B.fine, TIN()
    n = 3
    s = 2 * h / n
    top = lambda u: zs + math.sqrt(max(0, h * h - (u - c) ** 2))
    side = lambda z: h if z <= zs else math.sqrt(max(0, h * h - (z - zs) ** 2))
    q = "FLR" if f else "F"
    with B.paint(WHITE, 0):
        for i in range(n * 2 + 1):
            u = c - h + s * i / 2
            b = .045 if i % 2 == 0 else .022
            if i % 2 and not f:
                continue
            w.slab(max(c - h, u - b), min(c + h, u + b), z0, top(u) if 0 < i < 2 * n else zs, d, d + (.07 if i % 2 == 0 else .045), t, q)
        rows = int((zs + h - z0) / (s / 2)) + 1
        for j in range(rows + 1):
            z = z0 + s * j / 2
            b = .045 if j % 2 == 0 else .022
            if z > zs + h - .15 or (j % 2 and not f):
                continue
            e = side(z)
            w.slab(c - e, c + e, z - (b if j else 0), z + b, d, d + (.066 if j % 2 == 0 else .04), t, "FTB" if f else "F")
        for i in range(n):
            for j in range(rows // 2 + 1):
                x, z = c - h + s * i, z0 + s * j
                for a, b in (((x, z), (x + s, z + s)), ((x + s, z), (x, z + s))):
                    # cut where the arch ends
                    p = [(a[0] + (b[0] - a[0]) * k / 12, a[1] + (b[1] - a[1]) * k / 12) for k in range(13)]
                    p = [q_ for q_ in p if q_[1] <= zs + 1e-6 or (q_[0] - c) ** 2 + (q_[1] - zs) ** 2 <= h * h]
                    if len(p) < 3:
                        continue
                    a_, b_ = Vector(p[0]), Vector(p[-1])
                    nn = Vector((-(b_ - a_).y, (b_ - a_).x)).normalized() * (.017 if f else .024)
                    B.raw([w.P(v.x, v.y, d + .035) for v in (a_ - nn, b_ - nn, b_ + nn, a_ + nn)], [[0, 1, 2, 3] if (b_ - a_).cross(nn) > 0 else [3, 2, 1, 0]], [[(0, 0), (1, 0), (1, .1), (0, .1)]], t)


def great_window(B, w, c, ua, ub, d=-.24, disc=True):
    """field between two pilasters: arch on small piers, deep coffered reveal, the lattice at its end"""
    f, m = B.fine, A()
    r, zs, zw = 1.62, 13.42, 8.72
    n = 14 if f else 7
    back = d - 1.05
    with B.paint(ST, .03):
        w.arch(c - r, c + r, ZO, zs, m, 1.05, None, ua, ub, ZH, d=d, n=n, sill=False)
        # wall at the back of the reveal, with the window in it
        h = 1.30
        w.arch(c - h, c + h, zw, zs, m, .10, (rooms_mat(), RM(w=1)), c - r, c + r, zs + r, d=back, n=n, sill=False)
        w.rect(c - r, c + r, ZO, zw, m, back + .55)
        B.raw([w.P(c - r, zw, back + .55), w.P(c + r, zw, back + .55), w.P(c + r, zw, back), w.P(c - r, zw, back)], [[0, 1, 2, 3]], [[(0, 0), (2 * r, 0), (2 * r, .5), (0, .5)]], m)
    lattice(B, w, c, h, zw, zs, back - .02)
    with B.paint(ST2, .03):
        w.slab(c - r, c + r, zw - .16, zw + .04, back + .55, back + .66, m, "FTB")
        if f:
            w.slab(c - .24, c + .24, ZO, zw - .16, back + .55, back + .68, m, "FLR")
            for s in (-1, 1):
                rim(B, w, [(c + s * .93 - .55, ZO + .35), (c + s * .93 + .55, ZO + .35), (c + s * .93 + .55, zw - .35), (c + s * .93 - .55, zw - .35)], [(0, back + .55), (.02, back + .58), (.05, back + .58), (.07, back + .55)], m, True)
        a = arc(c, zs, r, 180, 0, n)
        rim(B, w, a, [(0, d), (0, d + .05), (.12, d + .06), (.14, d + .10), (.27, d + .11), (.29, d + .16), (.40, d + .19), (.44, d + .19), (.44, d)] if f else [(0, d + .06), (.27, d + .11), (.44, d + .19), (.44, d)], m)
        for s in (-1, 1):
            u = c + s * (r + .22)
            w.slab(u - .20, u + .20, ZO, zs - .46, d, d + .07, m, "FLR")
            if f:
                w.slab(u - .23, u + .23, ZO, ZO + .45, d, d + .11, m, "FLRT")
                relief(B, w, "aa_impost", u, zs - .46, .52, d + .07)
                w.slab(u - .24, u + .24, zs - .07, zs, d, d + .18, m, "FLRTB")
            else:
                w.slab(u - .25, u + .25, zs - .40, zs, d, d + .16, m, "FLRB")
        if f:       # coffers in the reveal, on the half that one sees from the street
            for i in range(7):
                t = math.radians(180 * (i + .5) / 7)
                e, g = (math.cos(t), math.sin(t)), (-math.sin(t), math.cos(t))
                q = .235
                for dd in (.30, .80):
                    V = [((r - .012) * e[0] + g[0] * x, (r - .012) * e[1] + g[1] * x, d - dd + y) for x, y in ((q, -q), (-q, -q), (-q, q), (q, q))]
                    s = classic.rel("aa_coffer")
                    v, u_ = s[0], s[2]
                    ux = (u_[:, 0].max() - u_[:, 0].min()) / (v[:, 0].max() - v[:, 0].min())
                    uy = (u_[:, 1].max() - u_[:, 1].min()) / (v[:, 1].max() - v[:, 1].min())
                    U0, V0 = u_[:, 0].min() - v[:, 0].min() * ux + .001, u_[:, 1].min() - v[:, 1].min() * uy + .001
                    U1, V1 = U0 + s[3][0] * ux - .002, V0 + s[3][1] * uy - .002
                    B.raw([w.P(c + x, zs + z, y) for x, z, y in V], [[0, 1, 2, 3]], [[(U0, V0), (U1, V0), (U1, V1), (U0, V1)]], MR())
            if disc:
                for s in (-1, 1):
                    relief(B, w, "aa_disc", c + s * 1.79, 14.92, .50, d)
    if f:
        with B.paint(ST2, .02):
            strip(B, w, "aa_meander", ua + .02, ub - .02, ZH - .44, .40, d + .004)


def attic_windows(B, w, us, d=0.0):
    for u in us:
        h = (u - .42, u + .42, ZA + .14, ZA + 1.50)
        B.window(w, *h, d - .30, RM(lit=.12, w=.8), TIN(), BRONZE, (), (), .06, .05, None, .05)
        if B.fine:
            with B.paint(ST2, .02):
                for a in ((h[0] - .11, h[0], h[2], h[3] + .11), (h[1], h[1] + .11, h[2], h[3] + .11), (h[0], h[1], h[3], h[3] + .11)):
                    w.slab(*a, d, d + .035, A(), "FLRT")


def panel(B, w, u, d=0.0):
    with B.paint(ST2, .02):
        if B.fine:
            relief(B, w, "aa_panel", u, ZA + .10, .74, d)
            w.slab(u - .44, u + .44, ZA + 1.72, ZA + 1.80, d, d + .06, A(), "FLRTB")
        else:
            B.plate(w, "aa_panel", u, ZA + .10, .74, d + .03, mat=MR())


def frieze_wall(B, w, wins, d=0.0):
    """the storey over the order"""
    hs = [(u - .42, u + .42, ZA + .14, ZA + 1.50) for u in wins]
    with B.paint(ST, .03):
        B.opening(w, (0, w.L), (ZA - .1, ZC + .05), hs, A(), d, .30)
    attic_windows(B, w, wins, d)


def low_window(B, w, c, z0=1.74, z1=4.23, h=.80, d=0.0, door=False):
    """window of the ground floor in its moulded frame: the pane 40 cm back"""
    f, m = B.fine, A()
    if door:
        B.window(w, c - h, c + h, z0, z1, d - .40, HALL.front((c - h, c + h), (z0, z1), str(w.a), z0), TIN(), DKBR, (.5,), (.66,), .09, .07, HALL.mat(), .07)
    else:
        B.window(w, c - h, c + h, z0, z1, d - .40, RM(lit=.3), TIN(), WHITE, (.5,), (), .07, .07, None, .07)
    with B.paint(ST2, .03):
        if f:
            pr = [(0, d - .02), (0, d + .05), (.12, d + .06), (.14, d + .10), (.25, d + .11), (.27, d + .14), (.32, d + .14), (.32, d)]
            rim(B, w, [(c - h, z0), (c - h, z1), (c + h, z1), (c + h, z0)], pr, m)
        else:
            B.surround(w, c - h, c + h, z0, z1, m, .32, .12, 0, d)
        if not door:
            w.slab(c - h - .36, c + h + .36, z0 - .16, z0, d - .05, d + .20, m, "FLRTB")


def base_wall(B, w, holes=(), low=LOW_, d=0.0):
    """plinth of large blocks and ten courses of ashlar with sunk joints"""
    m = A()
    L = w.L
    f = B.fine
    with B.paint(ST3, .03):
        o = .10                         # it stands that far out: at a corner it goes on as far to meet its neighbour
        x = -o
        for h in sorted(h for h in holes if h[2] < ZP) + [(L + o, L + o, 0)]:
            a, b, z = h[:3]
            if a - x > .02:
                B.plinth(w, x, a, low, [-2.2, -1.1, -.2, .55, ZP] if f else [ZP], d + o, m, 1.9, .14, ("L" if x > 0 else "") + ("R" if a < L else ""))
            if z > .1:                  # on under a high threshold
                B.plinth(w, a, b, low, [q for q in (-2.2, -1.1, -.2) if f] + [z], d + o, m, 1.9, .54)
            x = b
    with B.paint(ST, .05):
        if L < 1:
            for i in range(10 if f else 0):
                z = 1.42 + .43 * i
                w.slab(0, L, z + .02, z + .41, d - .04, d, m, "FTB")
            w.rect(0, L, 1.4, ZS, m, d - .04 if f else d)
        elif f:
            B.rustic(w, 0, L, 1.42, ZS, m, holes, 10, .038, .035, d, vert=1.16, fill=True)
        else:
            B.opening(w, (0, L), (1.42, ZS), holes, m, d, .40)
        if f:
            for h in holes:
                w.reveal(*h, d, d - .40, m, "LRTB" if h[2] > ZP else "LRT")
        w.rect(0, L, ZS, ZO, m, d)
    if L > 1:
        with B.paint(ST2, .02):
            strip(B, w, "aa_lotus", 0, L, 5.80, .30, d + .012)


# ------------------------------------------------------------------ the street faces

DEEP = {16: .62, 20: .62, 25: .9}       # openings of the pavilions that cut the moulding of the plinth


def pavilion(B, w, i):
    L, c = w.L, w.L / 2
    f = B.fine
    hs = (DEEP.get(i, 1.74), 4.23)
    h = (c - .80, c + .80, *hs)
    base_wall(B, w, [h])
    low_window(B, w, c, *hs, door=i in (16, 20))
    p = [(0, 1.22), (c - 3.48, c - 2.26), (c + 2.26, c + 3.48), (L - 1.22, L)]
    with B.paint(ST2, .03):
        for a, b in p:
            pilaster(B, w, a, b)
    with B.paint(ST, .03):
        for a, b in ((1.22, c - 3.48), (c + 3.48, L - 1.22)):
            w.rect(a, b, ZO, ZH, A(), -.24)
            if f:
                strip(B, w, "aa_meander", a, b, ZH - .44, .40, -.236)
    great_window(B, w, c, c - 2.26, c + 2.26)
    frieze_wall(B, w, (c - .73, c + .73))
    for a, b in p:
        panel(B, w, (a + b) / 2)


def middle(B, w):
    """thirteen arches along Fulton Street"""
    n, L = 13, w.L
    s = L / n
    cs = [s * (k + .5) for k in range(n)]
    hs = [(c - .72, c + .72, 1.74, 4.23) for c in cs]
    base_wall(B, w, hs)
    for c in cs:
        low_window(B, w, c, h=.72)
        great_window(B, w, c, c - s / 2 + .55, c + s / 2 - .55)
    with B.paint(ST2, .03):
        for k in range(n + 1):
            pilaster(B, w, max(0, s * k - .55), min(L, s * k + .55))
    frieze_wall(B, w, [c + q for c in cs for q in (-.73, .73)])
    for k in range(1, n):
        panel(B, w, s * k)
    for u in (.40, L - .40):
        panel(B, w, u)


def doorway(B, w, c):
    f, m, t = B.fine, A(), TIN()
    h, z1 = 1.07, 4.40
    dd = -.62
    g = lambda a, b, z0, z: HALL.front((a, b), (z0, z), "door", 0)
    # frame of bronze: two leaves under a curved light
    w.rect(c - h, c + h, .02, z1, HALL.mat(), dd, g(c - h, c + h, .02, z1))
    with B.paint(DKBR, 0):
        zt = 2.55
        for a, b in ((c - h, c - h + .16), (c + h - .16, c + h)):
            w.slab(a, b, .02, z1, dd, dd + .14, t, "FLR")
        w.slab(c - h, c + h, z1 - .14, z1, dd, dd + .14, t, "FB")
        w.slab(c - h, c + h, zt, zt + .15, dd, dd + .13, t, "FTB")
        for a, b in ((c - h + .16, c - .01), (c + .01, c + h - .16)):
            for q in ((a, a + .09, .04, zt), (b - .09, b, .04, zt), (a + .09, b - .09, .04, .30), (a + .09, b - .09, zt - .12, zt)):
                w.slab(*q, dd, dd + .09, t, "FLRTB" if f else "F")
        if f:
            rim(B, w, [(c - .80, zt + .15), (c - .35, zt + .28), (c, zt + .52), (c + .35, zt + .28), (c + .80, zt + .15)], [(0, dd + .10), (.09, dd + .10), (.09, dd)], t)
            for s in (-1, 1):
                B.cyl(w.P(c + s * .13, .85, dd + .16), w.P(c + s * .13, 1.65, dd + .16), .018, .018, t, 8, True, True)
    with B.paint(ST2, .03):
        pr = [(0, dd), (0, .06), (.16, .07), (.19, .12), (.36, .13), (.39, .18), (.50, .20), (.56, .20), (.56, 0)] if f else [(0, dd), (0, .1), (.5, .2), (.56, .2), (.56, 0)]
        rim(B, w, [(c - h, 0), (c - h, z1), (c + h, z1), (c + h, 0)], pr, m)
        w.slab(c - 1.70, c + 1.70, z1 + .56, z1 + 1.00, 0, .16, m, "FLRTB")
        if f:
            strip(B, w, "aa_scroll", c - 1.68, c + 1.68, z1 + .58, .40, .165)
            B.ledge(w, c - 1.72, c + 1.72, z1 + 1.0, [(.0, 0), (.16, 0), (.20, .05), (.20, .15), (.30, .18), (.50, .20), (.50, .30), (.56, .36), (.56, .40), (0, .48)], m)
            w.repeat(c - 1.9, c + 1.9, 28, .075, z1 + 1.06, z1 + 1.15, .18, .27, m, "FLRB")
            with B.put():
                q = w.P(c, z1 + .28, .20)
                B.sphere(q, .20, m, 12, 8)
        else:
            w.slab(c - 2.1, c + 2.1, z1 + 1.15, z1 + 1.4, 0, .5, m, "FLRTB")


BANN = {0: ("#4a2350", "#c4551f"), 1: ("#0f3b46", "#2f8a86"), 2: ("#6b1420", "#c98a22")}


def banner(B, w, c, k, d):
    """long cloth, its colour running from one into another; a moon over waves on it"""
    f = B.fine
    x0, x1, z0, z1 = c - 1.56, c + 1.56, 8.45, 14.85
    a, b = (np.array(raw(q)) for q in BANN[k])
    n, m = (5, 12) if f else (1, 4)
    D = lambda s, t: d + (.05 * math.sin(s * 6 + c) * (1 - t) + .10 * math.sin(math.pi * t) if f else .05)
    X = lambda s: x0 + (x1 - x0) * s
    Z = lambda t: z0 + (z1 - z0) * t
    for j in range(m):
        t0, t1 = j / m, (j + 1) / m
        q = b + (a - b) * ((t0 + t1) / 2)
        with B.paint(tuple(q), 0):
            for i in range(n):
                s0, s1 = i / n, (i + 1) / n
                B.raw([w.P(X(s), Z(t), D(s, t)) for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))], [[0, 1, 2, 3]], [[(s0 * .8, t0 * 1.6), (s1 * .8, t0 * 1.6), (s1 * .8, t1 * 1.6), (s0 * .8, t1 * 1.6)]], CLOTH())
    o = d + .17
    if f:
        with B.paint(raw("#e2d3b0"), 0):
            p = arc(c + (.0, .35, -.35)[k], 12.7, .78, 0, 360, 26)[:-1]
            B.raw([w.P(x, z, o) for x, z in p], [list(range(len(p)))], [p], CLOTH())
        for row in range(5):
            y, sh = 9.9 - .34 * row, (row % 2) * .39
            for i in range(-2, 3):
                x = c + i * .78 + sh - (.39 if row % 2 else 0) * 0
                for r, tt in ((.38, "#d9c69c"), (.29, BANN[k][1]), (.20, "#d9c69c"), (.11, BANN[k][0])):
                    pts = [(max(x0 + .02, min(x1 - .02, px)), pz) for px, pz in arc(x, y, r, 0, 180, 8)]
                    if max(p[0] for p in pts) - min(p[0] for p in pts) < .05:
                        continue
                    with B.paint(raw(tt), 0):
                        B.raw([w.P(px, pz, o + .003 + .004 * row + (.38 - r) * .01) for px, pz in pts], [list(range(len(pts)))], [pts], CLOTH())
    with B.paint(raw("#3a3834"), 0):
        for z in (z0 - .03, z1 + .03):
            B.cyl(w.P(x0 - .3, z, d), w.P(x1 + .3, z, d), .035, .035, IRON(), 6 if f else 3)


def ionic(B, x, y, z0, h, r):
    """smooth shaft on an attic base; scrolls to the front and the back"""
    f, m = B.fine, A()
    s = 24 if f else 9
    rt = r * .86
    hc = r * 1.02
    B.box((x, y, z0 + r * .15), (r * 2.75, r * 2.75, r * .30), m, faces="xXyYZ")
    B.lathe([(r * 1.32, r * .30), (r * 1.36, r * .40), (r * 1.32, r * .50), (r * 1.16, r * .55), (r * 1.12, r * .64), (r * 1.20, r * .70), (r * 1.17, r * .78), (r * 1.03, r * .84), (r, r * .95), (r * .995, h * .33), (r * .94, h * .68), (rt, h - hc - .06), (rt * 1.07, h - hc - .03), (rt * 1.07, h - hc + .01), (rt, h - hc + .03)] if f else
            [(r * 1.34, r * .30), (r * 1.02, r * .84), (r * .99, h * .4), (rt, h - hc)], m, s, (x, y, z0))
    B.lathe([(rt, h - hc), (rt * 1.02, h - hc * .75), (rt * 1.28, h - hc * .52), (rt * 1.28, h - hc * .40), (rt * 1.1, h - hc * .30)], m, s, (x, y, z0))
    zt = z0 + h
    k = rt * 1.14
    if f:
        for q in (-1, 1):
            volute(B, (x + q * k, y, zt - hc * .52), (q, 0), r * .50, rt * 2.16, m)
        for q in (-1, 1):       # the band between the scrolls
            yy = y + q * rt * 1.08
            B.box((x, yy - q * .04, zt - hc * .17), (k * 2, .08, hc * .22), m, faces="yYzZ")
    else:
        B.box((x, y, zt - hc * .40), (k * 2 + r * .9, rt * 2.1, hc * .62), m, faces="xXyYz")
    B.box((x, y, zt - hc * .035), (rt * 2.75, rt * 2.62, hc * .07), m, faces="xXyYz")


def loggia(B, w):
    """the front between the pavilions: doors and windows below, columns and banners above"""
    f, m = B.fine, A()
    L, H = w.L, w.L / 2
    doors = [H + P * k for k in (-1, 0, 1)]
    wins = [H - 2 * P + .08, H + 2 * P - .08]
    holes = [(c - 1.07, c + 1.07, .0, 4.40) for c in doors] + [(c - .8, c + .8, 1.74, 4.23) for c in wins]
    base_wall(B, w, holes)
    for c in doors:
        doorway(B, w, c)
    for c in wins:
        low_window(B, w, c)
    y0, yb = -47.1, -43.5
    xe = 15.55
    with B.paint(ST2, .03):
        for x in (2.40, 4.06, 8.61, 10.27, 14.86):
            for s in (-1, 1):
                ionic(B, s * x, y0 + .72, ZO, ZH - ZO, .50)
        for k in range(-2, 3):      # balustrades between the pairs
            c = H + P * k * .993
            hw = 1.66 if abs(k) < 2 else 1.72
            for s in (-1, 1):
                a, b = (c - hw, c - .42) if s < 0 else (c + .42, c + hw)
                B.balustrade(w, a, b, ZO + .05, 1.10, m, n=5 if f else 3, r=.10, d=-.62, posts=(.08, .08), seg=6, t=.32)
            w.slab(c - .42, c + .42, ZO, ZO + 1.42, -.88, -.36, m, "FLR")
            w.slab(c - .47, c + .47, ZO + 1.42, ZO + 1.54, -.93, -.31, m, "FLRTB")
        for s in (-1, 1):           # piers at the ends of the loggia
            q = Wall(B, (s * xe, y0), (s * xe, yb)) if s < 0 else Wall(B, (s * xe, yb), (s * xe, y0))
            q.rect(0, q.L, ZO, ZH, m)
            u = H + s * (xe + H) / 2
            w.slab(min(H + s * xe, H + s * H), max(H + s * xe, H + s * H), ZO, ZH, -.3, 0, m, "FLR")
    v = Wall(B, (-xe, yb), (xe, yb))
    with B.paint(ST, .03):
        for k in range(-2, 3):
            c = v.L / 2 + P * k * .993
            a = 0 if k == -2 else c - P * .4965
            b = v.L if k == 2 else c + P * .4965
            v.arch(c - 1.45, c + 1.45, 8.3, 13.2, m, .45, (rooms_mat(), RM(lit=.7, w=1)), a, b, ZH, n=12 if f else 6)
            v.rect(a, b, ZO, 8.3, m)
        B.flat([[(-xe, y0), (xe, y0), (xe, yb), (-xe, yb)]], ZO + .02, m)
        B.flat([[(-xe, y0), (xe, y0), (xe, yb), (-xe, yb)]], ZH + .02, m, up=False)
    if f:
        for k in range(-2, 3):
            c = v.L / 2 + P * k * .993
            with B.paint(BRONZE, 0):
                for u in (-.5, .5):
                    v.slab(c + u - .03, c + u + .03, 8.3, 13.2 + 1.36, -.45, -.38, TIN(), "FLR")
                for z in (9.6, 10.9, 12.2, 13.2):
                    v.slab(c - 1.45, c + 1.45, z, z + .05, -.45, -.39, TIN(), "FTB")
    for k in range(-2, 3):
        banner(B, w, H + P * k * .993, abs(k), -1.28)
    # the inscription in its frame
    with B.paint(ST, .03):
        w.rect(0, L, ZA - .1, ZC + .05, m)
    if f:
        with B.paint(ST2, .02):
            rim(B, w, [(.55, ZA + .16), (L - .55, ZA + .16), (L - .55, ZC - .10), (.55, ZC - .10)], [(0, 0), (.02, .03), (.07, .03), (.10, 0)], m, True)
        g = sheet_mat("lm_engraved", .8, base="granite")
        with B.paint(raw("#6f6b62"), 0):
            letters(B, w, "ASIAN ART MUSEUM", H - 6.05, ZA + .60, .68, .004, .008, g, g, width=12.1, back=False, serif=True)


def faces(B):
    for i, (a, b) in enumerate(zip(OUT, OUT[1:])):
        w = Wall(B, a, b, uo=i * 1.7)
        k = KIND.get(i)
        if k == "pav":
            pavilion(B, w, i)
        elif k == "mid":
            middle(B, w)
        elif k == "loggia":
            loggia(B, w)
        else:
            base_wall(B, w)
            with B.paint(ST, .03):
                w.rect(0, w.L, ZO, ZC + .05, A())
        note(f"face {i} {k}")


def bands(B):
    f, m = B.fine, A()
    with B.paint(ST2, .03):
        doors = [P * k for k in (-1, 0, 1)]
        pl = [(.10, ZP), (.17, ZP + .03), (.21, ZP + .12), (.17, ZP + .22), (.06, ZP + .27), (.0, ZP + .35)]
        # the moulding of the plinth stops at the doors and at the deep windows
        stops = {OUT.index((-XB, -47.1)): [(XB + c, 1.63) for c in doors]}
        for i in DEEP:
            stops[i] = [(math.dist(OUT[i], OUT[i + 1]) / 2, .80 + .33)]
        parts = [[]]
        for i, (a, b) in enumerate(zip(OUT, OUT[1:])):
            parts[-1].append(a)
            w = Wall(B, a, b)
            for u, h in stops.get(i, ()):
                parts[-1].append(tuple(w.P(u - h, 0, 0))[:2])
                parts.append([tuple(w.P(u + h, 0, 0))[:2]])
                if i in DEEP:
                    for k in (-1, 1):
                        w.slab(u + k * h - .06, u + k * h + .06, ZP, ZP + .30, 0, .22, m, "FLRTB" if f else "F")
        parts[-1].append(OUT[-1])
        for q in parts:
            B.band(q, pl, m, closed=False)
        B.band(OUT, [(0, 5.62), (.05, 5.66), (.05, 5.78), (0, 5.80)], m, closed=False)
        B.band(OUT, [(0, 6.10), (.05, 6.13), (.05, 6.20), (.02, 6.22), (.02, 6.44), (.08, 6.50), (.16, 6.56), (.36, 6.62), (.36, 6.80), (.42, 6.88), (.42, 6.95), (-.3, ZO)], m, closed=False)
        B.band(OUT, [(-.30, ZH), (.02, ZH), (.02, ZH + .22), (.05, ZH + .25), (.05, ZH + .52), (.10, ZH + .57), (.12, ZH + .72), (.24, ZH + .80), (.32, ZH + .86), (.32, ZH + 1.03), (.36, ZH + 1.09), (.36, ZH + 1.13), (0, ZA)], m, closed=False)
        B.band(OUT, [(0, ZC), (.07, ZC + .06), (.07, ZC + .20), (.13, ZC + .22), (.13, ZC + .47), (.36, ZC + .50), (.38, ZC + .72), (.52, ZC + .76), (1.02, ZC + .79), (1.02, ZC + 1.06), (1.08, ZC + 1.12), (1.18, ZC + 1.20), (1.18, ZC + 1.27), (.98, ZK)], m, closed=False)
        B.band(OUT, [(.98, ZK), (.98, ZK + .50), (.72, ZK + .52), (.72, ZK), (-.6, ZK + .02)], m, closed=False)
        for a, b in zip(OUT, OUT[1:]):
            w = Wall(B, a, b)
            if w.L < 1:
                continue
            n = round(w.L / (.36 if f else 1.08))
            w.repeat(-.1, w.L + .1, n, .20 if f else .6, ZC + .24, ZC + .47, .12, .31, m, "FLRB" if f else "FB")
            if f:
                strip(B, w, "aa_egg", -.3, w.L + .3, ZC + .53, .17, .385)
        for i, (a, b) in enumerate(zip(OUT, OUT[1:])):      # cresting
            w = Wall(B, a, b)
            if w.L < 1:
                if f:
                    s = 1 if i in (4, 13, 22) else 0
                continue
            u0, u1 = -.9, w.L + .9
            n = round((u1 - u0) / 1.35)
            p = (u1 - u0) / n
            for k in range(n):
                relief(B, w, "aa_crest", u0 + p * (k + .5), ZK, p, .985, .95)
    # attic behind the cresting, rising in three steps to the middle
    with B.paint(ST, .03):
        for x0, x1, z in ((-27.3, -XB, 21.45), (-XB, -10.5, 21.95), (-10.5, 10.5, 22.35), (10.5, XB, 21.95), (XB, 27.3, 21.45)):
            w = Wall(B, (x0, -46.05), (x1, -46.05))
            w.rect(0, w.L, ZK, z, m)
            w.slab(-.06 if abs(x0) < 11 else 0, w.L + (.06 if abs(x1) < 11 else 0), z - .16, z, 0, .10, m, "FLRTB")
            B.raw([(x0, -46.05, z), (x1, -46.05, z), (x1, -45.2, z), (x0, -45.2, z)], [[0, 1, 2, 3]], [[(0, 0), (w.L, 0), (w.L, .8), (0, .8)]], m)
        for x, z0, z1 in ((-XB, 21.45, 21.95), (-10.5, 21.95, 22.35), (10.5, 21.95, 22.35), (XB, 21.45, 21.95)):
            s = -1 if x < 0 else 1
            q = Wall(B, (x, -45.2), (x, -46.05)) if s < 0 else Wall(B, (x, -46.05), (x, -45.2))
            q.rect(0, q.L, z0, z1, m)


# ------------------------------------------------------------------ north side, courts, the wing behind

def north(B):
    """McAllister Street: tall slots of the book stacks between narrow piers"""
    f, m = B.fine, A()
    w = Wall(B, (XN, 15.8), (XN, -32.7))
    L, n = w.L, 17
    s = L / n
    us = [s * (k + .5) for k in range(n)]
    low = [(u - .5, u + .5, 2.0, 4.1) for u in us]
    base_wall(B, w, low, low=-4.8)
    tall = [(u - .48, u + .48, 7.35, 15.55) for u in us]
    top = [(u - .48, u + .48, ZA + .14, ZA + 1.52) for u in us]
    for h in low:
        B.window(w, *h, -.40, RM(lit=.3), TIN(), BRONZE, (.5,), (), .07, .06, None, .05)
        with B.paint(ST2, .03):
            w.slab(h[0] - .15, h[1] + .15, h[2] - .16, h[2], 0, .14, m, "FLRTB")
    with B.paint(ST, .03):
        B.opening(w, (0, L), (ZO, ZH + .1), tall, m, 0, .60)
        B.opening(w, (0, L), (ZH, ZC + .2), top, m, 0, .35)
    for h in tall:
        with B.paint(DKBR, 0):
            for z in (9.35, 11.4, 13.45):
                w.slab(h[0], h[1], z - .16, z + .16, -.60, -.52, TIN(), "FTB")
        for a, b in zip((7.35, 9.35, 11.4, 13.45), (9.35, 11.4, 13.45, 15.55)):
            B.window(w, h[0], h[1], a, b, -.62, RM(lit=.10, w=.6), TIN(), DKBR, (.5,), (), .05, .05, None, .04)
    for h in top:
        B.window(w, *h, -.33, RM(lit=.12, w=.6), TIN(), BRONZE, (.5,), (), .06, .05, None, .05)
    path = [(-17.4, 15.8), (XN, 15.8), (XN, -32.7)]
    with B.paint(ST2, .03):
        B.band(path, [(.10, ZP), (.19, ZP + .08), (.17, ZP + .22), (.0, ZP + .35)], m, closed=False)
        B.band(path, [(0, 6.10), (.05, 6.2), (.08, 6.50), (.30, 6.62), (.30, 6.80), (.36, 6.95), (-.1, ZO)], m, closed=False)
        B.band(path, [(0, ZH + .30), (.05, ZH + .34), (.12, ZH + .72), (.30, ZH + .86), (.30, ZH + 1.03), (.34, ZH + 1.12), (0, ZA)], m, closed=False)
        B.band(path, [(0, ZC + .10), (.10, ZC + .22), (.14, ZC + .47), (.42, ZC + .60), (.80, ZC + .72), (.80, ZC + .98), (.90, ZC + 1.10), (.90, ZC + 1.2), (-.10, ZC + 1.32), (-.10, ZC + 2.2), (.02, ZC + 2.24), (.02, ZC + 2.38), (-.6, ZC + 2.42)], m, closed=False)
    # the wall of the area before the basement, with its row of bars
    r = Wall(B, (-28.55, 15.8), (-28.55, -32.7))
    with B.paint(ST3, .03):
        r.slab(0, r.L, -4.6, -.72, -.32, 0, m, "FLRT")
        r.slab(0, r.L, -.06, .10, -.36, .04, m, "FLRTB")
        k = 24 if f else 12
        for i in range(k + 1):
            u = r.L * i / k
            r.slab(max(0, u - .22), min(r.L, u + .22), -.72, -.06, -.30, -.02, m, "FLR")
        if f:
            for i in range(k):
                for j in range(1, 5):
                    u = r.L * (i + j / 5) / k
                    r.slab(u - .06, u + .06, -.72, -.06, -.23, -.09, m, "FLR")
        B.flat([[(-28.55, -32.7), (XN, -32.7), (XN, 15.8), (-28.55, 15.8)]], -4.3, m)


def courts(B, F=None):
    g = F or M.stucco
    with B.paint(raw("#a8a398"), .03):
        # walls to the inner side, and the end of the north wing
        for a, b, z0, z1 in (((12.9, 46.55), (12.9, 15.8), -4.4, 21.4), ((12.9, 15.8), (-17.4, 15.8), -4.4, 21.4), ((-17.4, 15.8), (XN, 15.8), -4.8, 21.4)):
            w = Wall(B, a, b)
            w.rect(0, w.L, z0, z1, g)
            if not F and w.L > 12:
                n = int(w.L / 5.2)
                for i in range(n):
                    for z in (9.0, 14.6, 18.0):
                        u = w.L * (i + .5) / n
                        B.window(w, u - .8, u + .8, z, z + 2.0, .015, RM(lit=.15), TIN(), BRONZE, (.5,), (), .07, .05, None, .05)
        # house of the lifts and stairs behind the north wing, lean-to along the south wing
        B.box((-20.2, 22.0, 4.0), (7.6, 12.4, 16.4), g, faces="xXyYZ")
        B.box((11.6, 31.2, 5.0), (3.2, 30.8, 18.6), g, faces="xyYZ")


def wing(B, F=None):
    """the low building of 2020 on Hyde Street: faceted tiles of fired clay, a terrace on it"""
    g = F or A()
    x0, x1, y0, y1, z0, z1 = -11.25, 15.95, 16.0, 58.5, -4.4, 6.7
    tone = col("#8d857a", .82)
    ring = [(-16.45, 15.9), (-16.45, 20.3), (x0, 20.3), (x0, y1), (x1, y1), (x1, 46.9)]
    with B.paint(tone, .05):
        B.flat([[(-16.45, 15.9), (15.95, 15.9), (15.95, y1), (x0, y1), (x0, 20.3), (-16.45, 20.3)]], z1 - .6, F or M.roof)
        for i, (a, b) in enumerate(zip(ring[::-1], ring[::-1][1:])):
            w = Wall(B, a, b)
            if F or not B.fine:
                w.rect(0, w.L, z0, z1 + .4, g)
                continue
            gl = i == 1
            if gl:      # a wide window on the street
                q = (w.L - 9.2, w.L - 2.2, -2.2, 3.9)
                HALL.pane(B, w, *q, -.35, "wing", (q[0] + q[1]) / 2, -2.6, look=0)
                with B.paint(DKBR, 0):
                    for u in np.linspace(q[0], q[1], 5):
                        w.slab(max(q[0], u - .04), min(q[1], u + .04), q[2], q[3], -.35, -.20, TIN(), "FLR")
                    w.slab(q[0], q[1], q[3] - .1, q[3], -.35, -.2, TIN(), "FB")
                    w.slab(q[0], q[1], .75, .85, -.35, -.2, TIN(), "FTB")
                w.reveal(*q, .05, -.35, g)
            nx, nz = max(1, round(w.L / 1.22)), 16
            sx, sz = w.L / nx, (z1 + .4 + 3.6) / nz
            w.rect(0, w.L, z0, -3.6, g)
            for j in range(nz):
                for k in range(nx):
                    a_, b_, c_, d_ = sx * k, sx * (k + 1), -3.6 + sz * j, -3.6 + sz * (j + 1)
                    if gl and b_ > q[0] - .01 and a_ < q[1] + .01 and d_ > q[2] - .01 and c_ < q[3] + .01:
                        a2, b2, c2, d2 = a_, b_, c_, d_
                        if a_ >= q[0] - .6 and b_ <= q[1] + .6 and c_ >= q[2] - .3 and d_ <= q[3] + .3:
                            continue
                    m_ = ((a_ + b_) / 2 + sx * .22 * (1 if (j + k) % 2 else -1), (c_ + d_) / 2 + sz * .18 * (1 if j % 3 else -1))
                    e = .012
                    B.tint = tuple(v * B.rng.uniform(.90, 1.08) for v in tone)
                    V = [w.P(a_ + e, c_ + e, .02), w.P(b_ - e, c_ + e, .02), w.P(b_ - e, d_ - e, .02), w.P(a_ + e, d_ - e, .02), w.P(*m_, .10)]
                    uv = [(a_, c_), (b_, c_), (b_, d_), (a_, d_), m_]
                    B.raw(V, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], [[uv[i_] for i_ in t] for t in ([0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4])], g)
            B.tint = col("#4a463f")
            if gl:
                for r in ((0, q[0], z0, z1 + .4), (q[1], w.L, z0, z1 + .4), (q[0], q[1], z0, q[2]), (q[0], q[1], q[3], z1 + .4)):
                    w.rect(*r, g, .0)
            else:
                w.rect(0, w.L, z0, z1 + .4, g, .0)
        B.tint = tone
        B.band(ring[::-1], [(.06, z1 + .3), (.10, z1 + .4), (.10, z1 + .5), (-.35, z1 + .5), (-.35, z1 - .6)], g, closed=False)
        B.box((-8.0, 38.0, 7.9), (5.6, 34.0, 3.6), F or M.metal, faces="xXyYZ")      # screen round the machines


def terrace(B):
    """the raised terrace along Fulton Street, with its wall to the pavement, a handrail and a poster"""
    f, m = B.fine, A()
    x0, x1, y0, y1, zt = 28.2, 32.9, 4.0, 53.2, .26
    ring = [(15.95, y1), (x1, y1), (x1, y0), (x0, y0)][::-1]
    with B.paint(col("#8f8c85"), .03):
        B.flat([[(x0, y0), (x1, y0), (x1, y1), (15.95, y1), (15.95, 46.5), (x0, 46.5)]], zt, M.granite)
        for a, b in zip(ring, ring[1:]):
            w = Wall(B, a, b)
            w.rect(0, w.L, -4.4, zt - .14, m)
            w.slab(0, w.L, zt - .14, zt + .10, -.40, .05, m, "FTB")
            if not f:
                continue
            n = max(1, round(w.L / 1.6))
            with B.paint(raw("#3f4344"), 0):
                for k in range(n + 1):
                    u = min(w.L - .06, max(.06, w.L * k / n))
                    w.slab(u - .02, u + .02, zt + .10, zt + 1.08, -.22, -.14, IRON(), "FLR")
                for z in (1.06, .86, .66, .46, .26):
                    w.slab(0, w.L, zt + z, zt + z + (.04 if z > 1 else .012), -.21 if z > 1 else -.185, -.15 if z > 1 else -.175, IRON(), "FTB")
    if f:       # poster on the wall by the corner of Hyde Street, an invented exhibition
        w = Wall(B, (x1, y0), (x1, y1))
        c, t = w.L - 5.2, plain("lm_letters", "#ffffff", .4, .2)
        for u0, u1, k in ((c - 3.4, c + 3.4, 0),):
            with B.paint(raw("#17212a"), 0):
                w.slab(u0, u1, -2.25, -.15, 0, .03, t, "FLRTB")
            with B.paint(raw("#d8c48f"), 0):
                p = arc(u0 + 1.25, -1.15, .72, 0, 360, 28)[:-1]
                B.raw([w.P(x, z, .036) for x, z in p], [list(range(len(p)))], [p], t)
                letters(B, w, "MOON OVER WATER", u0 + 2.45, -.98, .34, .034, .036, t, t, width=3.9, back=False, serif=True)
            with B.paint(raw("#8fa7a6"), 0):
                letters(B, w, "INK PAINTING FROM FOUR CENTURIES", u0 + 2.45, -1.42, .13, .034, .036, t, t, width=3.9, back=False)


def roofs(B, F=None):
    m = F or M.metal
    r = F or M.roof
    g = raw("#85888a")
    with B.paint(g, .02):
        # over the front: hipped, its top flat
        slope(B, [(-26.4, -45.2), (26.4, -45.2), (26.4, -29.8), (-26.4, -29.8), (-26.4, -45.2)], [(-20.2, -40.6), (20.2, -40.6), (20.2, -34.4), (-20.2, -34.4), (-20.2, -40.6)], 21.4, 26.5, m)
        B.flat([[(-20.2, -40.6), (20.2, -40.6), (20.2, -34.4), (-20.2, -34.4)]], 26.5, m)
        # south and north wing, the cross wing between the courts, the hall of the great stair
        for x0, x1, y0, y1, z0, z1, k in ((13.6, 26.4, -29.8, 45.2, 21.4, 23.9, 3.0), (-26.4, -17.6, -29.8, 15.0, 21.4, 23.7, 2.6), (-17.6, 13.6, -7.0, 15.0, 21.4, 24.5, 4.0)):
            q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            t = [(x0 + k, y0 + k), (x1 - k, y0 + k), (x1 - k, y1 - k), (x0 + k, y1 - k), (x0 + k, y0 + k)]
            slope(B, q, t, z0, z1, m)
            B.flat([t[:4]], z1, m)
        B.box((-1.2, -18.4, 17.0), (13.6, 22.9, 11.8), F or M.stucco, faces="xXyYZ")
    with B.paint(raw("#7b7a74"), .02):
        B.flat([[(-28.0, -46.6), (28.0, -46.6), (28.0, 46.3), (12.9, 46.3), (12.9, 15.8), (-27.2, 15.8), (-27.2, -32.0), (-28.0, -32.0)], [(-17.6, -29.8), (-17.6, -7.0), (13.6, -7.0), (13.6, -29.8)]], 21.3 - .9 if False else ZK + .02, r)
    with B.paint(raw("#8a939a"), .02):      # glass over the two courts
        for x0, x1 in ((-17.6, -8.0), (5.6, 13.6)):
            B.box(((x0 + x1) / 2, -18.4, 13.6), (x1 - x0, 22.9, 1.0), F or M.metal, faces="Z")
    if not F:
        with B.paint(raw("#a8a398"), .02):
            for a, b in (((13.6, -29.8), (13.6, -7.0)), ((-17.6, -7.0), (-17.6, -29.8)), ((-17.6, -29.8), (13.6, -29.8)), ((13.6, -7.0), (-17.6, -7.0))):
                Wall(B, b, a).rect(0, math.dist(a, b), 13.6, 21.5, M.stucco)
    with B.paint(raw("#d8d4c8"), 0):
        e = F or plain("lm_enamel", "#ffffff", .16, 0)
        for x, h in ((0, 33.6), (-XB, 32.6), (XB, 32.6)):
            B.cyl((x, -45.6, 21.4), (x, -45.6, h), .10, .045, e, 8 if B.fine and not F else 4)
            if B.fine and not F:
                B.sphere((x, -45.6, h + .10), .13, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)
    if B.fine and not F:
        from flood_building import flag_
        flag_(B, (0, -45.6), 30.8, 33.2)
    with B.paint(raw("#77736a"), .02):
        for x, y, a, b, h in ((22, -12, 2.2, 3.4, 1.5), (19, 8, 3.0, 2.2, 1.2), (21, 30, 2.2, 4.0, 1.6), (-22, -4, 2.0, 3.0, 1.4)):
            B.box((x, y, 23.8 + h / 2), (a, b, h), m, faces="xXyYZ")


# ------------------------------------------------------------------ before the doors

def lamp_post(B, x, y, z):
    f, m = B.fine, IRON()
    with B.paint(ST3, .03):
        B.box((x, y, z - .32), (1.0, 1.0, .84), M.granite, faces="xXyYZ")
    z += .10
    with B.paint(raw("#39433d"), .03):
        if f:
            B.lathe([(.36, 0), (.38, .05), (.36, .12), (.27, .17), (.24, .30), (.27, .36), (.17, .46), (.14, .60), (.19, .72), (.21, .80), (.15, .88), (.125, .98), (.12, 1.1), (.085, 2.75), (.10, 2.80), (.10, 2.86), (.08, 2.90), (.12, 3.00), (.30, 3.06), (.32, 3.11), (.14, 3.14), (.12, 3.20)], m, 18, (x, y, z))
            for k in range(4):
                t = math.radians(45 + 90 * k)
                B.tube([(x + math.cos(t) * .20, y + math.sin(t) * .20, z + .36), (x + math.cos(t) * .33, y + math.sin(t) * .33, z + .22), (x + math.cos(t) * .42, y + math.sin(t) * .42, z + .06), (x + math.cos(t) * .47, y + math.sin(t) * .47, z + .02)], .038, m, 6, True, True)
        else:
            B.lathe([(.38, 0), (.24, .3), (.13, .9), (.085, 2.8), (.32, 3.1), (.12, 3.2)], m, 8, (x, y, z))
    with B.paint((1, 1, 1), 0):
        B.lathe([(.11, 3.18), (.165, 3.28), (.185, 3.42), (.165, 3.58), (.10, 3.74), (.035, 3.86), (.0, 3.92)], LAMP(), 14 if f else 6, (x, y, z))


def vessel(B, x, y, z):
    """a bronze cauldron on three legs, after the ones cast three thousand years ago"""
    f, m = B.fine, VESSEL()
    s = 40 if f else 10
    with B.paint(raw("#5d6a58"), .04):
        B.lathe([(.0, .52), (.30, .55), (.56, .72), (.66, .95), (.68, 1.16), (.64, 1.34), (.74, 1.40), (.76, 1.46), (.62, 1.48), (.56, 1.40)] if f else [(0, .52), (.56, .72), (.68, 1.1), (.64, 1.34), (.76, 1.46), (.56, 1.4)], m, s, (x, y, z))
        for k in range(3):
            t = math.radians(90 + 120 * k)
            c, q = math.cos(t), math.sin(t)
            B.lathe([(.15, 0), (.16, .05), (.105, .16), (.10, .42), (.17, .70), (.14, .82)], m, 12 if f else 6, (x + c * .42, y + q * .42, z))
        arch = [(-.20, 1.42), (-.215, 1.60), (-.21, 1.73), (-.17, 1.83), (-.09, 1.885), (0, 1.90)]
        arch += [(-u, v) for u, v in arch[-2::-1]]
        for q in (-1, 1):
            B.tube([(x + q * (.70 + .07 * (v - 1.42) / .48), y + u, z + v) for u, v in (arch if f else arch[::3] + arch[-1:])], .062, m, 10 if f else 4)
        if f:       # raised band with knobs and ridges
            B.lathe([(.655, .92), (.70, .93), (.70, .96), (.665, .97)], m, s, (x, y, z))
            B.lathe([(.67, 1.22), (.70, 1.23), (.70, 1.26), (.655, 1.27)], m, s, (x, y, z))
            for k in range(18):
                t = 2 * math.pi * k / 18
                r = .682
                B.sphere((x + r * math.cos(t), y + r * math.sin(t), z + 1.095), .045 if k % 3 else .075, m, *((10, 6) if k % 3 else (14, 9)))


def forecourt(B):
    f = B.fine
    w = Wall(B, (-12.3, -47.1), (12.3, -47.1))
    with B.paint(ST3, .03):
        B.flat([[(-12.3, -49.6), (12.3, -49.6), (12.3, -46.4), (-12.3, -46.4)]], .02, M.granite)
        if f:
            B.steps(w, 0, w.L, -.60, .02, 2.45, .42, 4, M.granite)
        else:
            B.steps(w, 0, w.L, -.60, .02, 2.45, .84, 2, M.granite)
        for x in (-15.7, 15.7):
            for a, b, z0, z1 in ((3.3, 2.3, -1.5, -.42), (2.8, 1.8, -.42, 1.15), (3.0, 2.0, 1.15, 1.35)):
                B.box((x, -56.4, (z0 + z1) / 2), (a, b, z1 - z0), M.granite, faces="xXyYZz" if z1 > 1.2 else "xXyYZ")
    for x in (-10.0, -3.35, 3.35, 10.0):
        lamp_post(B, x, -50.7, .05)
    for x in (-15.7, 15.7):
        vessel(B, x, -56.4, 1.35)
    if f:
        with B.paint(raw("#3f4344"), 0):
            for x in (-6.6, 6.6):
                B.tube([(x, -49.4, .02), (x, -49.4, .95), (x, -51.3, .32), (x, -51.3, -.55)], .024, IRON(), 8)
                B.cyl((x, -50.35, -.3), (x, -50.35, .62), .02, .02, IRON(), 6)


def build(B):
    faces(B)
    bands(B)
    note("bands")
    north(B)
    courts(B)
    note("north, courts")
    wing(B)
    terrace(B)
    note("wing, terrace")
    roofs(B)
    forecourt(B)
    note("roofs, forecourt")


def far(B):
    F = far_mat()
    path = OUT + [(12.9, 15.8), (XN, 15.8), (XN, -32.7)]
    q = [(-XB, -47.1), (XB, -47.1)]
    simple = [(-28.65, -32.7), (-28.65, -47.4), (-XB, -47.4), *q, (XB, -47.4), (28.65, -47.4), (28.65, 46.9), (12.9, 46.9)]
    B.band(simple, [(.1, -4.4), (.1, 1.2), (0, 1.4), (0, 6.5), (.4, 6.8), (0, 7), (0, 16.2), (.35, 17), (0, 17.2), (0, 19.3), (1.05, 19.8), (1.05, 21.15), (.7, 21.2), (-.6, 20.4)], F, closed=False)
    B.band([(12.9, 46.9), (12.9, 15.8), (XN, 15.8), (XN, -32.7), (-28.65, -32.7)], [(0, -4.8), (0, 19.4), (.8, 19.8), (.8, 20.2), (0, 20.4), (0, 21.4), (-.6, 21.4)], F, closed=False)
    for x0, x1, z in ((-27.3, -10.5, 21.7), (-10.5, 10.5, 22.35), (10.5, 27.3, 21.7)):
        B.box(((x0 + x1) / 2, -45.6, (z + ZK) / 2), (x1 - x0, .9, z - ZK), F, faces="xXyYZ")
    courts(B, F)
    wing(B, F)
    w = [(28.2, 4.0), (32.9, 4.0), (32.9, 53.2), (15.95, 53.2)]
    B.band(w, [(0, -4.4), (0, .3), (-.4, .3)], F, closed=False)
    B.flat([[*w, (15.95, 46.5), (28.2, 46.5)]], .26, F)
    roofs(B, F)


def night():
    """amber light in the loggia and behind the cresting, white lamps under the string course, the four lamps before the doors"""
    L, AM, W_ = [], "#ffb765", "#ffe9cc"
    for k in range(-2, 3):
        x = P * k * .993
        L.append(dict(at=(x, -47.0, ZO + 1.2), to=(x, -44.6, 14), area=(2.6, .3), lm=3000, color=AM))
        L.append(dict(at=(x, -51.5, 8.2), to=(x, -47.0, 14.5), cd=2600, cone=95, blend=1.0, size=.3, color=AM))
    for i in range(12):
        x = -25.3 + 50.6 * i / 11
        L.append(dict(at=(x, -46.9, ZK + .55), to=(x, -46.0, ZK + 2.0), area=(3.6, .12), lm=750, color=AM))
    for x in (-10.0, -3.35, 3.35, 10.0):
        L.append(dict(at=(x, -50.7, 3.5), to=(x, -47, 3.5), cd=300, cone=180, size=.18, color="#ffd9a0"))
    down = [((s * x, -47.95, 6.35), (s * x, -47.42, 2.0)) for s in (-1, 1) for x in (18.6, 25.0)]
    down += [((29.2, y, 6.35), (28.66, y, 2.0)) for y in np.linspace(-43, 43, 14)]
    down += [((-29.2, y, 6.35), (-28.66, y, 2.0)) for y in (-43.5, -36.5)]
    down += [((x, 47.45, 6.35), (x, 46.92, 2.0)) for x in (16.4, 24.8)]
    for a, b in down:
        L.append(dict(at=a, to=b, cd=520, cone=150, blend=1.0, size=.12, color=W_))
    for x in (0, -6.33, 6.33):
        L.append(dict(at=(x, -47.9, 5.6), to=(x, -48.2, 0), area=(2.0, .3), lm=420, color="#ffd9a0"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 9, .42) * (1.0 if p["n"][1] < -.7 or p["n"][0] > .7 else .6)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.85, repairs=.6, blocks=(1.16, .43, .03, 1.42), q=62))
V = [(-65, 20, 110, (0, 0, 14), 50), (0, 2, 62, (0, -46, 10), 56), (70, 40, 130, (0, 0, 12), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-14, -98, 1.7), (0, -47, 10), 60, 0), ((3.2, -57, 1.7), (-1.5, -47, 3.6), 80, 0), ((19, -58, 1.7), (12, -47, 10), 82, 0), ((62, 62, 1.7), (24, 8, 10), 62, 0), ((41, 30, 1.7), (28, 8, 9), 78, 0),
        ((-14, -98, 1.7), (0, -47, 10), 60, 1), ((3.2, -57, 1.7), (-1.5, -47, 3.6), 80, 1), ((-52, -70, 1.7), (-26, -20, 11), 60, 0), ((-60, 90, 70), (0, 10, 8), 50, 0), ((13, -62, 2.6), (22, -47, 17), 50, 0), ((24, 66, 1.7), (2, 52, 3), 74, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        seen = counted(["pilaster", "lattice", "great_window", "attic_windows", "panel", "low_window", "base_wall", "doorway", "banner", "ionic", "loggia", "pavilion", "middle", "bands", "north", "courts", "wing", "terrace", "roofs", "forecourt",
                        "strip", "relief", "rustic", "rim", "letters"], globals())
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
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-28.65, -32.7), (-28.65, -47.4), (28.65, -47.4), (28.65, 4.0), (32.9, 4.0), (32.9, 53.2), (15.95, 53.2), (15.95, 58.5), (-11.25, 58.5), (-11.25, 28.2), (-24.0, 28.2), (-24.0, 15.8), (-28.6, 15.8)],
            extrude=2.0, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=wear)
