"""Hallidie Building, 1918, Sutter Street: a front all of glass in a blue steel grid, before it balconies, gilt iron fringes and a crest of little gables.

  tools/b.sh hallidie_building.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Height, depth, roofs and the flag pole from the lidar of 2023; every line of the front measured on one rectified photograph (45.4 px to the metre), which gives the
same height for the cornice and the pole as the lidar."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

S = Site("hallidie_building", 1139.59, 1328.16, math.degrees(2.9758), 11.09, "lidar 2023; front = Sutter Street")
AX = -.4
K = 45.4
ux = lambda px: (px - 885) / K          # photograph -> metres from the axis
zy = lambda py: 1.9 + (1990 - py) / K
G = -17.35                              # plane of the glass
HW = 16.0
BLUE = raw("#101f2e")
GOLD, GOLD2 = raw("#96772b"), raw("#836626")
STEEL = lambda: plain("lm_tin", "#ffffff", .42, 0)
GILT = lambda: plain("lm_gold_paint", "#ffffff", .38, .35)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
RM = Rooms(91, .42, -1)
OFFICE = Hall("hallidie_rooms_windows", (2 * HW / 6, 4.185, 7.0), (60, 64, 62, 66), 1.5, .45, 91, (0, 1, 2, 3))
SHOP = Hall("hallidie_shop_rooms_windows", (7.2, 3.45, 8.0), (92, 106, 98), 1.7, 1.0, 92, (1, 2))
PIER = [ux(p) for p in (160, 317, 780, 997, 1455, 1610)]
BAYS = [(180, 300, 2), (338, 760, 7), (800, 973, 3), (1016, 1436, 7), (1474, 1592, 2)]
#   per storey line: head of the cornice, its foot, foot of the fringe
ROWS = [(zy(492), zy(522), zy(582)), (zy(705), zy(727), zy(776)), (zy(1488), zy(1512), zy(1562)), (zy(1690), zy(1711), zy(1758))]
RAIL = [None, (zy(705), zy(665)), (zy(1488), zy(1451)), (zy(1690), zy(1647))]


# ------------------------------------------------------------------ gilt iron

def trefoil(x, y, r, a=0.0, n=3, q=.62):
    c = [Point(x + r * .52 * math.cos(math.radians(a + 360 * k / n)), y + r * .52 * math.sin(math.radians(a + 360 * k / n))).buffer(r * q, 2) for k in range(n)]
    return unary_union(c)


def fringe_shape(w, h, fine):
    """one scallop, its upper left corner at (0, 0); h = height at the drops"""
    lo = [(0, -h), (.05, -.86 * h), (.13, -.74 * h), (.21, -.72 * h), (.26, -.80 * h), (.31, -.70 * h), (.40, -.58 * h), (.5, -.50 * h)]
    e = [(x * w, y) for x, y in lo] + [((1 - x) * w, y) for x, y in lo[-2::-1]]
    g = Polygon([(0, 0)] + e + [(w, 0)])
    if not fine:
        return g
    H = []
    for s in (0, 1):
        f = lambda x: x if s == 0 else w - x
        t = 0 if s == 0 else 180
        H += [trefoil(f(.23 * w), -.42 * h, .150, 90), trefoil(f(.40 * w), -.27 * h, .095, 30 + t), trefoil(f(.085 * w), -.24 * h, .085, 90), trefoil(f(.075 * w), -.56 * h, .07, 270),
              trefoil(f(.25 * w), -.17 * h, .055, 90, 2), trefoil(f(.345 * w), -.53 * h, .052, 60 + t, 2)]
    H.append(trefoil(.5 * w, -.20 * h, .075, 90))
    return g.difference(unary_union(H)).simplify(.013)


_shapes = {}


def cached(k, f):
    if k not in _shapes:
        _shapes[k] = f()
    return _shapes[k]


def place(g, u, z):
    from shapely.affinity import translate
    return translate(g, u, z)


def drop(B, x, y, z, r, h, seg=6):
    """hanging boss, z = its head"""
    p = [(r * .9, 0), (r * .9, -.16 * h), (r * 1.15, -.24 * h), (r * 1.15, -.36 * h), (r * .7, -.46 * h), (r * .85, -.62 * h), (r * .42, -.80 * h), (r * .3, -.9 * h), (0, -h)]
    B.lathe(p[::-1] if 1 else p, GILT(), seg, (x, y, z))


def bracket_(B, x, y, z0, z1):
    """post of the fringe over a pier, with a boss below"""
    b = .30
    m = GILT()
    B.box((x, y + .02, (z0 + z1) / 2), (b * 2, .42, z1 - z0), m, faces="xXy")
    if B.fine:
        for s in (-1, 1):               # its little buttresses
            B.box((x + s * .20, y - .21, (z0 + z1) / 2), (.10, .06, (z1 - z0) * .94), m, faces="xXyzZ")
        B.box((x, y - .205, (z0 * .45 + z1 * .55)), (.16, .04, (z1 - z0) * .5), m, faces="xXyzZ")
    B.lathe([(0, -.52), (.05, -.50), (.06, -.43), (.13, -.36), (.10, -.30), (.24, -.17), (.30, -.10), (.30, -.04), (.37, 0), (.37, .06), (.30, .07)], m, 8, (x, y - .02, z0), phase=22.5)


def lattice(B, pts, z0, z1, m=None):
    """railing of crossed bars along a line; pts about .33 m apart"""
    m = GILT()
    t = .011
    h0, h1 = z0 + .05, z1 - .05

    def bar(a, b):
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        s = d.cross(Vector((0, 0, 1)) if abs(d.z) < .9 else Vector((1, 0, 0))).normalized()
        n = d.cross(s)
        if not B.fine:
            f = Vector((pts[-1][1] - pts[0][1], -(pts[-1][0] - pts[0][0]), 0)).normalized()
            s = d.cross(f).normalized() * .016
            B.raw([a - s, b - s, b + s, a + s], [[0, 1, 2, 3]], [[(0, 0)] * 4], m, normal=None)
            return
        c = [s * t, (-s * .5 + n * .87) * t, (-s * .5 - n * .87) * t]
        B.raw([a + v for v in c] + [b + v for v in c], [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], [[(0, 0)] * 4] * 3, m)
    st = 1 if B.fine else 2
    P = pts[::st] + ([pts[-1]] if (len(pts) - 1) % st else [])
    with B.paint(GOLD, .03):
        for p, q in zip(P, P[1:]):
            if B.fine:
                bar((*p, h0), (*p, h1))
            bar((*p, h0), (*q, h1))
            bar((*q, h0), (*p, h1))
        for z in (h0, h1):
            B.tube([(*p, z) for p in P], .02 if z == h0 else .028, m, 4)


def along(path, step=.33):
    """points on a line, evenly"""
    V = [Vector(p) for p in path]
    L = [0.0]
    for a, b in zip(V, V[1:]):
        L.append(L[-1] + (b - a).length)
    n = max(2, round(L[-1] / step))
    o = []
    for i in range(n + 1):
        s = L[-1] * i / n
        k = max(j for j in range(len(L)) if L[j] <= s + 1e-9)
        k = min(k, len(V) - 2)
        p = V[k].lerp(V[k + 1], (s - L[k]) / max(1e-9, L[k + 1] - L[k]))
        o.append((p.x, p.y))
    return o


def edge(bulge, k=0.0):
    """line of a balcony, left to right: the end bays swell out by `bulge`, the piers a little"""
    y = G - k
    P = [(-HW - .06, G + .3), (-HW - .06, y)]
    if bulge:
        for a, b in ((ux(172), ux(306)), (ux(1464), ux(1598))):
            q = [(a + (b - a) * t, y - bulge * math.sin(math.pi * min(1, max(0, t))) ** .55) for t in ([0, .06, .16, .30, .5, .70, .84, .94, 1] if bulge > 0 else [])]
            P += q
    P += [(HW + .06, y), (HW + .06, G + .3)]
    return P


def cornices(B):
    m = STEEL()
    for i, (z1, z0, zf) in enumerate(ROWS):
        h = z1 - z0
        prof = [(0, z0), (.50, z0), (.52, z0 + h * .16), (.58, z0 + h * .30), (.72, z0 + h * .50), (.75, z0 + h * .62), (.84, z0 + h * .70), (.86, z0 + h * .96), (.82, z1), (0, z1 + .01)]
        with B.paint(BLUE, .03):
            if i == 0:                  # the uppermost is broken by the gable in the middle
                a, b = ux(806), ux(966)
                e = edge(.0)
                B.band(e[:2] + [(a, G)], prof, m, closed=False)
                B.band([(b, G)] + e[-2:], prof, m, closed=False)
                w = Wall(B, (-HW, G), (HW, G))
                C = [(806, 0), (826, 1), (842, 7), (856, 20), (868, 36), (878, 49), (885, 54)]
                L = [(HW + ux(p), z0 + v / K) for p, v in C]
                L += [(2 * HW - u, z) for u, z in L[-2::-1]]
                rim(B, w, L, [(z - z0, d) for d, z in prof[1:-1]], m)
                bl = [(u, z) for u, z in L]
                shape(B, w, [bl[0], *bl[1:-1], bl[-1]], m, .50)
                q = [(-.0, 0)]
                B.raw([w.P(u, z + h, .82) for u, z in L] + [w.P(u, z + h, 0) for u, z in L], [[k, k + 1, len(L) + k + 1, len(L) + k] for k in range(len(L) - 1)], [[(0, 0)] * 4] * (len(L) - 1), m)
            else:
                B.band(edge(.55), prof, m, closed=False)
                if B.fine:              # small teeth below the edge
                    for x, y in along(edge(.55, .60)[1:-1], .21):
                        B.box((x, y, z0 + h * .43), (.09, .10, h * .18), m, faces="xXyz")


def fringes(B):
    w = Wall(B, (-HW, G), (HW, G))
    d = .56
    m = GILT()
    for i, (z1, z0, zf) in enumerate(ROWS):
        h = z0 - zf
        with B.paint(GOLD2, .03):
            for x in PIER:
                bracket_(B, x, G - d - .02, zf + .10, z0 + .02)
            for a, b, n in BAYS:
                u0, u1 = ux(a), ux(b)
                s = (u1 - u0) / n
                g = cached((round(s, 3), round(h, 3), B.fine), lambda: fringe_shape(s, h * .93, B.fine))
                for k in range(n):
                    u = u0 + s * k
                    q = place(g, HW + u, z0 - .02)
                    solid(B, w, q, d - .05, d, m, m) if B.fine else [shape(B, w, [list(p.exterior.coords)[:-1]], m, d) for p in [q]]
                    if B.fine:          # raised bead along the lower edge and an ogee over it
                        lo = [(0, -.95), (.13, -.71), (.21, -.69), (.26, -.76), (.31, -.67), (.5, -.47)]
                        lo = [(HW + u + x * s, z0 - .02 + y * h * .93) for x, y in lo]
                        lo += [(2 * (HW + u + s / 2) - x, y) for x, y in lo[-2::-1]]
                        rim(B, w, lo, [(-.02, d), (-.02, d + .035), (.025, d + .035), (.025, d)], m)
                    if k:
                        drop(B, u, G - d - .01, zf + .17, .085, .34, 6 if B.fine else 4)
                w.slab(HW + u0, HW + u1, z0 - .10, z0 + .02, d - .02, d + .05, m, "FTB")
                for u in (u0, u1):
                    w.slab(HW + u - .06, HW + u + .06, zf + .1, z0, d - .06, d + .02, m, "FLRB")
        # pendant of the gable
    with B.paint(GOLD, .02):
        z = ROWS[0][1]
        B.lathe([(0, -.75), (.05, -.7), (.10, -.55), (.22, -.42), (.12, -.30), (.16, -.05), (.24, .10), (.14, .30), (.20, .75), (.30, .95), (.26, 1.05)], m, 8, (0, G - .60, z))
        if B.fine:
            for s in (-1, 1):           # leaves on both sides
                for t, r in ((0.0, .24), (.35, .20), (-.35, .18)):
                    g = trefoil(HW + s * (.33 + .1 * abs(t)), z - .1 + t, r, 90 + s * 30, 3, .5)
                    solid(B, w, g, d - .02, d + .06, m, m)


def crest(B):
    """little gables and spikes over the cornice"""
    z = ROWS[0][0] - .02
    m = GILT()
    w = Wall(B, (-HW, G), (HW, G))
    d = .60

    def gable():
        s = [(.0, 0), (.0, .20), (.06, .26), (.06, .48), (.0, .56), (.10, .72), (.25, .84), (.36, .98), (.42, 1.10), (.475, 1.20)]
        g = Polygon(s + [(.95 - x, y) for x, y in s[::-1]])
        if not B.fine:
            return g
        a = Polygon([(.475 + .14 * math.cos(math.radians(t)), .16 + .2 * math.sin(math.radians(t))) for t in range(0, 181, 30)] + [(.335, 0.02), (.615, .02)][::1]).buffer(0)
        return g.difference(unary_union([trefoil(.475, .60, .15, 90), a]))
    g = gable()
    with B.paint(GOLD, .03):
        for a, b, n in BAYS:
            u0, u1 = ux(a), ux(b)
            s = (u1 - u0) / n
            for k in range(n):
                u = u0 + s * (k + .5)
                if abs(u) < .5:         # there the flag pole stands
                    continue
                q = place(g, HW + u - .475, z)
                if B.fine:
                    solid(B, w, q, d - .07, d, m, m, True)
                    rim(B, w, [(HW + u - .475 + x, z + y) for x, y in [(.0, .56), (.10, .72), (.25, .84), (.36, .98), (.475, 1.20)]] + [(HW + u + .475 - x, z + y) for x, y in [(.36, .98), (.25, .84), (.10, .72), (0, .56)]], [(-.05, d), (-.05, d + .04), (.02, d + .04), (.02, d)], m)
                    B.lathe([(.05, 0), (.07, .05), (.03, .10), (.05, .16), (0, .26)], m, 6, (u, G - d + .035, z + 1.17))
                else:
                    shape(B, w, [list(q.exterior.coords)[:-1]], m, d)
                    w2 = Tilt2(w)
                    shape(B, w2, [[(w.L - x, y) for x, y in list(q.exterior.coords)[:-1][::-1]]], m, -d + .06)
            for k in range(n + 1):
                x = u0 + s * k
                if abs(x) < .4:
                    continue
                B.box((x, G - d + .03, z + .34), (.12, .12, .68), m, faces="xXyY")
                B.lathe([(.12, .66), (.12, .72), (.075, .76), (0, 1.06)], m, 4, (x, G - d + .03, z), phase=45)
        w.slab(0, 2 * HW, z, z + .09, d - .12, d + .03, m, "FTB")
        for x in PIER:
            B.lathe([(.27, 0), (.27, .30), (.33, .34), (.33, .42), (.25, .46), (.25, .78), (.31, .82), (.31, .90), (.20, .96), (.17, 1.2), (.07, 1.9), (.09, 1.95), (0, 2.12)], m, 8 if B.fine else 5, (x, G - d + .05, z), phase=22.5)
    # pole
    zt = z + 54 / K
    with B.paint(GOLD, .02):
        B.lathe([(.42, -.1), (.42, .1), (.30, .16), (.34, .35), (.20, .5), (.26, .62), (.26, .74), (.15, .9), (.19, 1.2), (.12, 1.35), (.12, 1.7)], m, 10 if B.fine else 6, (0, G - .35, zt))
        if B.fine:
            for s in (-1, 1):
                for t, r in ((.12, .30), (.45, .20)):
                    solid(B, w, trefoil(HW + s * (.52 - t * .2), zt + .1 + t, r, 90 - s * 40, 3, .5), .32, .42, m, m, True)
        B.sphere((0, G - .35, 44.75), .17, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)
    with B.paint(raw("#d8d4c8"), 0):
        B.cyl((0, G - .35, zt + 1.6), (0, G - .35, 44.6), .085, .045, plain("lm_enamel", "#ffffff", .16, 0), 8 if B.fine else 4)


# ------------------------------------------------------------------ glass

def glass(B):
    w = Wall(B, (-HW, G), (HW, G))
    n = 24
    s = 2 * HW / n
    st = STEEL()
    #        foot, head, rows of panes
    F = [(zy(690), zy(560), [zy(660), zy(600)])]
    z = zy(1483)
    F += [(z + 4.185 * k, min(z + 4.185 * (k + 1), zy(765)), [z + 4.185 * k + 1.395 * j for j in (1, 2)]) for k in range(4)]
    F += [(zy(1680), zy(1550), [zy(1645), zy(1615)])]
    for z0, z1, rows in F:
        for k in range(0, n, 2):
            OFFICE.pane(B, w, s * k, s * (k + 2), z0, z1, -.06, (z0, k // 4), s * (k // 4 * 4 + 2), min(z0, z1 - 2.6))
        with B.paint(BLUE, 0):
            for z in rows + [z0]:
                if z < z1 - .1:
                    w.slab(0, 2 * HW, z - .035, z + .035, -.06, .04, st, "FTB" if B.fine else "F")
    lo, hi = zy(1690), zy(520)
    with B.paint(BLUE, 0):
        for z0, z1 in ((lo, zy(1512)), (zy(1488), zy(727)), (zy(705), hi)):
            for k in range(n + 1):
                u = min(2 * HW - .05, max(.05, s * k))
                w.slab(u - .035, u + .035, z0, z1, -.06, .075, st, "FLR")
        w.slab(0, 2 * HW, zy(1512) - .15, zy(1483), -.1, 0, st, "F")
        w.slab(0, 2 * HW, zy(735), zy(690), -.1, 0, st, "F")
        w.slab(0, 2 * HW, zy(560), zy(492), -.1, 0, st, "F")
        w.slab(0, 2 * HW, zy(1760), zy(1680), -.1, 0, st, "F")
        for x in PIER[1:5]:             # pipes behind the bosses of the piers
            w.slab(HW + x - .07, HW + x + .07, lo, hi, -.05, .11, st, "FLR")


def balconies(B):
    for i in (1, 2, 3):
        z0, z1 = RAIL[i]
        q = edge(.55, .70)
        lattice(B, along(q), z0, z1)
        with B.paint(GOLD, .02):
            for x in PIER:
                for s in (-.16, .16):
                    B.box((x + s, G - .74, (z0 + z1) / 2), (.05, .05, z1 - z0 + .06), GILT(), faces="xXyYZ")
    # fire escapes: three half round landings on each side, ladders from one to the next
    zs = [zy(1690), zy(1488), zy(1300), zy(1108), zy(908), zy(705)]
    for s in (-1, 1):
        a, b = sorted((s * ux(178), s * ux(303))) if s > 0 else (ux(178), ux(303))
        if s > 0:
            a, b = -ux(303), -ux(178)
        for z in zs[2:5]:
            c, h = (a + b) / 2, (b - a) / 2
            arc_ = [(c - h * math.cos(math.radians(t)), G - .08 - 1.15 * math.sin(math.radians(t)) ** .7) for t in range(0, 181, 15 if B.fine else 30)]
            with B.paint(BLUE, .02):
                B.band(arc_, [(-.02, z - .20), (.02, z - .20), (.05, z - .14), (.05, z + .02), (-.05, z + .02), (-.05, z - .2)], STEEL(), closed=False)
                if B.fine:              # open grating
                    y0 = G - 1.15
                    for k in range(9):
                        y = G - .12 - .12 * k
                        t = max(0, ((G - .08 - y) / 1.15)) ** (1 / .7)
                        e = h * math.sqrt(max(0, 1 - min(1, t) ** 2))
                        if e > .2:
                            B.box((c, y, z - .02), (2 * e, .035, .05), STEEL(), faces="yYzZ")
                    for x in (c - .8, c, c + .8):
                        B.box((x, G - .55, z - .09), (.05, 1.0, .09), STEEL(), faces="xXz")
                else:
                    B.flat([arc_], z, STEEL())
                    B.flat([arc_], z - .1, STEEL(), up=False)
            lattice(B, along([(x, y) for x, y in arc_], .3), z, z + .92)
        for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
            # a steep stair, leaning to the outside
            x0, x1 = (b - .35, a + .55) if s < 0 else (a + .35, b - .55)
            y = G - .52
            with B.paint(BLUE, .02):
                for dy in (-.24, .24):
                    B.tube([(x0, y + dy, z0 + .02), (x1, y + dy, z1 - .08)], .035, STEEL(), 4)
                    if B.fine and dy < 0:
                        B.tube([(x0, y + dy, z0 + .85), (x0 + (x1 - x0) * .12, y + dy, z0 + (z1 - z0) * .12 + .8), (x1, y + dy, z1 + .7)], .016, STEEL(), 4)
                n = 15 if B.fine else 6
                for j in range(1, n):
                    t = j / n
                    B.box((x0 + (x1 - x0) * t, y, z0 + (z1 - z0) * t), (.17, .46, .025), STEEL(), faces="xXzZy" if B.fine else "xyzZ"[1:])


def street(B):
    """ground floor: tall panes between steel posts, a blue band with names, two recesses with doors"""
    w = Wall(B, (-HW, G), (HW, G))
    U = lambda px: HW + ux(px)
    st = STEEL()
    zg, zb0, zb1, zt = 1.55, zy(1865), zy(1830), zy(1735)
    z_ = zy(1985) - .12
    with B.paint(BLUE, .02):
        w.slab(0, 2 * HW, zb0, zb1, -.1, .10, st, "FTB")
        w.slab(0, 2 * HW, zt, zy(1711) + .1, -.1, .02, st, "FB")
        w.slab(0, .22, zg - .5, zt, -.1, .12, st, "FLR")
        w.slab(U(1477), 2 * HW + .0, zg - .5, zt, -.1, .06, st, "FLR")
        # lights over the band
        P = [155, 303, 460, 602, 745, 903, 1052, 1205, 1362, 1477]
        for a in P[1:]:
            w.slab(U(a) - .05, U(a) + .05, zb1, zt, -.08, .08, st, "FLR")
    unit = lambda px: next((q for q in ((155, 470), (470, 740), (740, 1057), (1057, 1198), (1198, 1362)) if px < q[1] - 5), (1362, 1477))
    for a, b in zip(P, P[1:]):          # a gallery over the shops
        c = unit(a)
        SHOP.pane(B, w, U(a), U(b), zb1, zt, -.05, (c, 1), (U(c[0]) + U(c[1])) / 2, 5.05)
    # below the band
    solid_ = [(155, 303), (303, 470), (740, 903), (903, 1057), (1198, 1362)]
    for a, b in solid_:
        c = unit(a)
        B.window(w, U(a), U(b), z_ + .28, zb0, -.05, SHOP.uv(c, U(a), U(b), z_ + .28, zb0, (U(c[0]) + U(c[1])) / 2, 1.9), st, BLUE, (), (), .05, .10, SHOP.mat())
    with B.paint(BLUE, .02):
        for a, b in ((155, 470), (740, 1057), (1198, 1362)):
            w.slab(U(a), U(b), zg - .6, z_ + .28, -.1, .07, st, "FT")
        for a in (470, 740, 1057, 1198, 1362):
            w.slab(U(a) - .06, U(a) + .06, zg - .6, zb0, -.1, .09, st, "FLR")
    for k, (a, b, dp, t) in enumerate(((470, 740, 2.6, 2), (1057, 1198, 2.4, 1), (1362, 1477, 1.7, 1))):
        u0, u1 = U(a) + .05, U(b) - .05
        sp = .55 if k < 2 else 0          # the sides run together towards the doors
        g = Wall(B, w.P(u0 + sp, 0, -dp)[:2], w.P(u1 - sp, 0, -dp)[:2])
        for i, (p, q) in enumerate(((w.P(u0, 0, 0)[:2], g.a[:]), (g.b[:], w.P(u1, 0, 0)[:2]))):
            v = Wall(B, p, q)
            B.window(v, .05, v.L - .05, zg + .55, zb0, 0, SHOP.uv(unit(b if i else a - 20), .05, v.L - .05, zg + .55, zb0, v.L / 2, 1.9), st, BLUE, (.5,), (), .06, .08, SHOP.mat())
            with B.paint(BLUE, .02):
                v.slab(0, v.L, zg - .4, zg + .55, -.05, .05, st, "FT")
                v.slab(0, .05, zg, zb0, -.05, .09, st, "FLR")
                v.slab(v.L - .05, v.L, zg, zb0, -.05, .09, st, "FLR")
        n = 2 * t
        zd = zg + 2.45
        g.rect(0, g.L, zg - .1, zd, DARK(), -.03)   # the gaps between the leaves are dark
        for i in range(n):
            a_, b_ = g.L * i / n, g.L * (i + 1) / n
            B.window(g, a_ + .02, b_ - .02, zg + .02, zd, 0, SHOP.uv((a, "door"), a_ + .02, b_ - .02, zg + .02, zd, g.L / 2, 1.6), st, BLUE, (), (.30,), .10, .07, SHOP.mat())
            with B.paint(raw("#b9b6ae"), 0):
                u = b_ - .16 if i % 2 == 0 else a_ + .16
                B.tube([g.P(u, zg + .85, .12), g.P(u, zg + 1.45, .12)], .016, st, 6)
        B.window(g, 0, g.L, zd + .1, zb0, 0, SHOP.uv((a, "door"), 0, g.L, zd + .1, zb0, g.L / 2, 1.6), st, BLUE, (.5,), (), .05, .07, SHOP.mat())
        with B.paint(BLUE, .02):
            g.slab(0, g.L, zd, zd + .1, 0, .11, st, "FTB")
        with B.paint(raw("#c9c2b2"), 0):
            q = [w.P(u0, 0, 0)[:2], w.P(u1, 0, 0)[:2], g.b[:], g.a[:]]
            B.flat([q], zb0 - .01, M.stucco, up=False)
            c = (w.P((u0 + u1) / 2, 0, -dp / 2)[:2])
            B.flat([ngon(8, .14, *c)], zb0 - .03, plain("hallidie_lamp_glow", "#efe9dc", .3, 0, "#ffe9c4", 7.0), up=False)
        with B.paint(col("#8f7f74"), .03):
            B.flat([[w.P(u0 - .05, 0, .12)[:2], w.P(u1 + .05, 0, .12)[:2], g.b[:], g.a[:]]], 1.95, M.granite)
    # names
    e = plain("lm_signwhite", "#ffffff", .5, 0)
    with B.paint(raw("#e6dfcc"), 0):
        letters(B, w, "HALLIDIE BUILDING", U(1062), zb0 + .24, .30, .10, .115, e, e, width=5.4, back=False)
        letters(B, w, "GOLDEN GATE STATIONERS", U(180), zb0 + .24, .30, .10, .115, e, e, width=6.0, back=False)
    v = Wall(B, (ux(1477), G - .06), (HW, G - .06))
    with B.paint(raw("#e6dfcc"), 0):
        letters(B, v, "130", 1.0, 4.9, .36, 0, .015, e, e, back=False)


# ------------------------------------------------------------------ the rest

def body(B, F=None):
    """plain side walls, back and roof"""
    m = F or M.brick
    x0, x1, y1 = -HW, HW, 18.35
    with B.paint(raw("#a8a294") if F else col("#c6bfae"), .03):
        for p, q in (((x1, G), (x1, y1)), ((x0, y1), (x0, G))):
            Wall(B, p, q).rect(0, y1 - G, -1, 33.6, m)
        w = Wall(B, (x1, y1), (x0, y1))
        if F:
            w.rect(0, w.L, -1, 33.6, m)
        else:
            H = [(w.L * (i + .5) / 8 - 1.2, w.L * (i + .5) / 8 + 1.2, z, z + 2.3) for i in range(8) for z in (9.6, 14.0, 18.2, 22.4, 26.6, 30.4)]
            B.opening(w, (0, w.L), (-1, 33.6), H, m, 0, .25)
            for h in H:
                B.window(w, *h, -.22, RM(), STEEL(), raw("#2d3439"), (.333, .667), (.5,), .06, .05)
        B.band([(x1, G + .4), (x1, y1), (x0, y1), (x0, G + .4)], [(0, 33.55), (.06, 33.6), (.06, 33.72), (-.35, 33.74), (-.35, 32.4)], m, closed=False)
        Wall(B, (x1, G + .9), (x0, G + .9)).rect(0, 2 * HW, 32.4, ROWS[0][0] + (.0 if F else 0), m)
        B.flat([[(x0, G), (x1, G), (x1, G + .9), (x0, G + .9)]], ROWS[0][0], m)
    with B.paint(col("#8f8c86") if not F else raw("#7d7b76"), .02):
        B.flat([[(x0 + .3, G + .8), (x1 - .3, G + .8), (x1 - .3, y1 - .3), (x0 + .3, y1 - .3)]], 32.5, F or M.roof)
    with B.paint(raw("#a09b90"), .02):
        for a, b, c, d, z in ((9.0, 15.4, -11.4, -5.0, 36.5), (12.0, 15.4, -4.4, 2.2, 36.4), (-8.2, -2.0, 8.8, 12.0, 33.5), (3.6, 9.0, 9.0, 12.4, 33.4)):
            B.box(((a + b) / 2, (c + d) / 2, (32 + z) / 2), (b - a, d - c, z - 32), F or M.stucco, faces="xXyYZ")


def build(B):
    with B.put(AX, 0):
        glass(B)
        cornices(B)
        note("glass")
        fringes(B)
        crest(B)
        note("gilt iron")
        balconies(B)
        street(B)
        body(B)
        if B.fine:
            from flood_building import flag_
            flag_(B, (0, G - .35), 41.3, 44.4)
        note("rest")


def far(B):
    F = far_mat()
    with B.put(AX, 0):
        body(B, F)
        w = Wall(B, (-HW, G), (HW, G))
        w.rect(0, 2 * HW, -1, ROWS[0][0], F)
        for z1, z0, zf in ROWS:
            w.slab(0, 2 * HW, zf + .3, z1, 0, .75, F)
        w.slab(0, 2 * HW, ROWS[0][0], ROWS[0][0] + .8, .5, .6, F, "FLRT")
        for z0, z1 in RAIL[1:]:
            w.slab(0, 2 * HW, z0, z1, .7, .75, F, "FLRT")


def note(s):
    log(s)


def night():
    """warm light from the cornices down on the gilt iron and up behind the crest; the shops shine out"""
    L = []
    P = lambda x, y, z: (x + AX, y, z)
    for z1, z0, zf in ROWS[1:]:
        for x in (-13.5, -9, -4.5, 0, 4.5, 9, 13.5):
            L.append(dict(at=P(x, G - 1.5, z1 + .15), to=P(x, G - .7, z1 + 6), area=(3.6, .1), lm=420, color="#ffd08a"))
    for x in (-13.5, -9, -4.5, 0, 4.5, 9, 13.5):
        L.append(dict(at=P(x, G - 1.9, ROWS[0][0] - 3.2), to=P(x, G - .5, ROWS[0][0] + .5), area=(3.6, .1), lm=900, color="#ffd08a"))
        L.append(dict(at=P(x, G - .25, 6.8), to=P(x, G - 2.4, 2), area=(3.8, .3), lm=1500, color="#fff0d8"))
        L.append(dict(at=P(x, G - 1.6, 4.6), to=P(x, G - .6, 7.6), area=(3.6, .1), lm=500, color="#ffd08a"))
    for x in (ux(605), ux(1127), ux(1420)):
        L.append(dict(at=P(x, G + 1.2, zy(1868)), to=P(x, G + 1.2, 0), area=(1.4, .8), lm=1600, color="#ffe9c4"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .4) * (1.0 if p["n"][1] < -.7 else .4)


WEAR = dict(N=1024, weight=heed, dirt=dict(strength=.55, repairs=.2, q=58))
V = [(-50, 20, 70, (0, -10, 17), 50), (-20, 8, 45, (0, -17, 12), 60), (60, 50, 80, (0, 0, 17), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-9, -46, 1.7), (0, -17, 16.5), 74, 0), ((-4.5, -23.5, 1.7), (1.5, -17.6, 5.6), 88, 0), ((-13, -21.6, 1.7), (-11, -17.5, 7.2), 80, 0), ((-13, -31, 12), (-10.5, -17, 13), 60, 0), ((3, -28, 36), (-1, -17, 34), 56, 0),
        ((-9, -46, 1.7), (0, -17, 16.5), 74, 1), ((-4.5, -23.5, 1.7), (1.5, -17.6, 5.6), 88, 1), ((45, -60, 60), (0, 0, 20), 46, 0), ((40, 60, 50), (0, 0, 20), 46, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["glass", "cornices", "fringes", "crest", "balconies", "street", "body", "lattice", "bracket_", "drop", "letters", "solid"], globals())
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
    publish(S, build, far, V, footprint=[(-HW + AX, G - .8), (HW + AX, G - .8), (HW + AX, 18.4), (-HW + AX, 18.4)], extrude=1.4, reach=3.0, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
