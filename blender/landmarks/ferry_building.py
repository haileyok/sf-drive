"""Ferry Building, 1898, at the foot of Market Street: 203 m of arcade, the portico with its paired columns, the clock tower, the glazed quay side, the skylit roof.

  tools/b.sh ferry_building.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
All widths and heights of the long body and of its ends are from the lidar of 2023 (v = forward from the site, r = from the axis). The tower stood in scaffolding
that year, so its measures come from photographs: the dials are 6.7 m wide, the top of the pole is known (80 m above the base)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("ferry_building", 1976.22, 1923.85, math.degrees(4.0728), 2.8, "lidar 2023; front = The Embarcadero, end of Market Street")
AX = .15                         # axis of the front
VF, VP, VB = 18.65, 26.3, -29.0  # wall of the wings, wall of the portico, wall of the quay side
R1, RP = 101.1, 22.0             # half length, half width of the portico
P0, P1, NB = 22.215, 4.345, 18   # first pier of a wing, its bays
PAIR = (4.72, 13.92, 20.8)       # pairs of columns
BIG = (0, 9.32)                  # great arches
TV, TA = 13.93, 5.1              # tower: middle and half width
A = lambda: M.ashlar
ST, ST2, ST3 = col("#a9b4b4"), col("#9eaaab"), col("#929ea1")
FR, FR2 = raw("#59646b"), raw("#7f8a8c")
TINW = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
SKY = lambda: plain("ferry_skylight_windows", "#93a3a8", .16, 0, "#ffdca0", .5)
LAMP = lambda: plain("ferry_spot_glow", "#d9d4c4", .3, 0, "#ffe6bd", 9.0)
SIGN = lambda: plain("ferry_sign_glow", "#d8d6cf", .4, 0, "#ff2a18", 7.0)
DIAL = lambda: plain("ferry_dial_glow", "#c3cdc0", .22, 0, "#ffe2a0", 2.6)
FACE = lambda: plain("lm_enamel", "#ffffff", .16, 0)
BACK = lambda: plain("ferry_sign_back", "#2b2c29", .7, 0)                  # the letters' backs and the frame: dark painted sheet and steel
FRAME = lambda: plain("ferry_sign_frame", "#3b4038", .6, 0)
FLAG = lambda: plain("ferry_flag", "#ffffff", .85, 0, double=True)
STEEL = lambda: plain("ferry_steel", "#b9bcbd", .3, 1.0)
SHELTER_GLASS = lambda: plain("ferry_shelter_glass", "#dfe6e6", .05, 0, double=True)
G = .42

STRING = [(0, 4.70), (.05, 4.72), (.07, 4.93), (.16, 4.98), (.20, 5.11), (.40, 5.18), (.45, 5.23), (.45, 5.34), (.54, 5.40), (.55, 5.47), (0, 5.56)]
CORN = [(0, 13.00), (.06, 13.02), (.10, 13.14), (.10, 13.44), (.30, 13.50), (.80, 13.60), (.83, 13.64), (.83, 13.98), (.89, 14.04), (.96, 14.33), (1.0, 14.40), (1.0, 14.62), (-.15, 15.25), (-.45, 15.28), (-.92, 13.95)]


def lattice(B, w, c, R, z0, zs, d, s, th=.06, e=.07, top=None, x=True):
    """iron grille: squares of s with a cross and a star of diagonals, cut by the arch (or by a flat top)"""
    fr = TINW()
    ztop = zs + R if top is None else top
    inside = lambda u, z: abs(u - c) <= R + 1e-6 and z0 - 1e-6 <= z <= ztop + 1e-6 and (z <= zs or top is not None or math.hypot(u - c, z - zs) <= R + 1e-6)

    def bar(p, q, t, k, faces):
        m = 48
        ok = [i for i in range(m + 1) if inside(p[0] + (q[0] - p[0]) * i / m, p[1] + (q[1] - p[1]) * i / m)]
        if len(ok) < 2:
            return
        f = []
        for i, s_ in ((ok[0], -1), (ok[-1], 1)):
            a, b = i / m, min(1, max(0, (i + s_) / m))
            for _ in range(12):
                h = (a + b) / 2
                a, b = (h, b) if inside(p[0] + (q[0] - p[0]) * h, p[1] + (q[1] - p[1]) * h) else (a, h)
            f.append(a)
        a, b = [(p[0] + (q[0] - p[0]) * t_, p[1] + (q[1] - p[1]) * t_) for t_ in f]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L > .12:
            Tilt(w, a[0], a[1], math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))).slab(0, L, -t / 2, t / 2, d, d + k, fr, faces)
    n = max(1, round(2 * R / s))
    s = 2 * R / n
    F1, F2 = ("FTB", "FTB") if B.fine else ("F", "F")
    H = ztop - z0
    for i in range(1, 2 * n):
        u = c - R + s * i / 2
        main = i % 2 == 0
        if main or B.fine:
            bar((u, z0), (u, ztop), th if main else th * .5, e if main else e * .6, F1 if main else F2)
    k = 1
    while k * s / 2 < H - .05:
        main = k % 2 == 0
        if main or B.fine:
            bar((c - R, z0 + k * s / 2), (c + R, z0 + k * s / 2), th if main else th * .5, (e if main else e * .6) - .006, F1 if main else F2)
        k += 1
    if x:
        for i in range(-math.ceil(H / s), n + 1):
            a = c - R + i * s
            bar((a, z0), (a + H, z0 + H), th * .5, e * .5, F2)
            bar((a + H, z0), (a, z0 + H), th * .5, e * .5 - .006, F2)


def glass(B, w, c, R, z0, zs, d, uv, n=10):
    """pane with a round top"""
    pts = [(c - R, z0), (c + R, z0)] + arc(c, zs, R, 0, 180, n if B.fine else 6)
    H = zs + R - z0
    f = lambda u, z: (uv[0][0] + (uv[1][0] - uv[0][0]) * (u - c + R) / (2 * R), uv[0][1] + (uv[2][1] - uv[0][1]) * (z - z0) / H)
    with B.paint((1, 1, 1), 0):
        shape(B, w, pts, rooms_mat(), d, f)


def word(B, w, txt, c, z, h, d0, d1, width):
    """lettering that stays readable in the mirrored half: c = its middle on the wall w"""
    if B.at.determinant() < 0:
        a, b = w.P(w.L, 0)[:2], w.P(0, 0)[:2]
        with B.put(flip=True):  # back to the world's own hand
            letters(B, Wall(B, (-a[0], a[1]), (-b[0], b[1])), txt, w.L - c - width / 2, z, h, d0, d1, FACE(), FACE(), width=width, back=False, stroke=.15)
    else:
        letters(B, w, txt, c - width / 2, z, h, d0, d1, FACE(), FACE(), width=width, back=False, stroke=.15)


def shop(B, w, c, h, z0, z1, d, r, k, lit=.9, tint=None):
    """glass front within an opening: doors (k = 1), show windows (0)"""
    with B.paint((1, 1, 1), 0):
        pass
    n = max(1, round(2 * h / 1.45))
    u0, u1 = c - h, c + h
    for i in range(n):
        a, b = u0 + 2 * h * i / n, u0 + 2 * h * (i + 1) / n
        B.window(w, a, b, z0, z1, d, r if isinstance(r, Store) else r(lit, w=min(1, (b - a) / (z1 - z0) * 1.9), top=.03, bottom=.98), TINW(), tint or FR, (.5,) if k and i == n // 2 else (), (.72, .30) if k else (.74, .10), .06, .07, None, .05)
    if k and B.fine:
        with B.paint(raw("#a59a84"), 0):
            m = u0 + 2 * h * (n // 2 + .5) / n
            for q in (-.09, .09):
                w.slab(m + q - .012, m + q + .012, z0 + .75, z0 + 1.35, d + .07, d + .13, IRON(), "FLRTB")


# ------------------------------------------------------------------ wings

def upper(B, w, c, r, h=1.5, s=.71):
    """first floor window of a bay: three sashes, panels, a round light with a grille; the wall round it from 5.5 to 13"""
    H, zs, d = P1 / 2, 10.15, -.62
    # wall
    with B.paint(ST):
        for a, b in ((c - H, c - h), (c + h, c + H)):
            w.rect(a, b, 5.5, zs, A())
        top = arc(c, zs, h, 0, 180, 14 if B.fine else 8)
        shape(B, w, [(c + H, zs), (c + H, 12.98), (c - H, 12.98), (c - H, zs)] + top[::-1], A())
        for (xa, ya), (xb, yb) in zip(top, top[1:]):  # soffit
            B.raw([w.P(xb, yb, 0), w.P(xb, yb, d), w.P(xa, ya, d), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.6, xb), (.6, xa), (0, xa)]], A())
        w.reveal(c - h, c + h, 5.5, zs, 0, d, A(), "LR")
        B.raw([w.P(c - h, 5.52, .02), w.P(c + h, 5.52, .02), w.P(c + h, 6.14, d), w.P(c - h, 6.14, d)], [[0, 1, 2, 3]], [[(0, 0), (3, 0), (3, .8), (0, .8)]], A())
    with B.paint(ST2):
        if B.fine:
            rim(B, w, arc(c, zs, h, 0, 180, 18), [(-.02, 0), (-.02, .06), (-.10, .08), (-.13, .03), (-.34, .03), (-.38, .09), (-.50, .12), (-.56, .05), (-.56, 0)], A())
        else:
            rim(B, w, arc(c, zs, h, 0, 180, 8), [(0, .06), (-.55, .08), (-.56, 0)], A())
    # the sashes
    t = TINW()
    zb = 6.12
    for i in range(3):
        a, b = c - h + 2 * h * i / 3, c - h + 2 * h * (i + 1) / 3
        B.window(w, a, b, zb, 8.66, d, r(w=.62, top=.06, bottom=.96), t, FR2, (), (.55,), .07, .06, None, .05)
    with B.paint(ST3, 0):  # panels between sashes and lunette
        w.slab(c - h, c + h, 8.62, 8.74, d, d + .13, t, "FTB")
        w.rect(c - h, c + h, 8.74, 9.76, t, d + .04)
        for i in range(3 if B.fine else 0):
            a = c - h + 2 * h * i / 3
            w.slab(a + .14, a + 2 * h / 3 - .14, 8.88, 9.64, d + .04, d + .075, t)
        w.slab(c - h, c + h, 9.76, 9.90, d, d + .15, t, "FTB")
        for q in (-h / 3, h / 3):
            w.slab(c + q - .05, c + q + .05, 6.12, 9.76, d, d + .11, t, "FLR" if B.fine else "F")
    glass(B, w, c, h, 9.90, zs, d, r(w=.9, top=.05, bottom=.45))
    with B.paint(FR, 0):
        lattice(B, w, c, h, 9.90, zs, d, s, .055, .07)


def arcade(B, w, c, r, k, h=1.42, D=1.3):
    """round arch at the ground with a shop behind it"""
    H, zs = P1 / 2, 2.86
    with B.paint(ST):
        n = 14 if B.fine else 8
        top = arc(c, zs, h, 0, 180, n)
        shape(B, w, [(c + H, zs), (c + H, 4.72), (c - H, 4.72), (c - H, zs)] + top[::-1], A())
        for a, b in ((c - H, c - h), (c + h, c + H)):
            w.rect(a, b, .1, zs, A())
        w.reveal(c - h, c + h, .1, zs, 0, -D, A(), "LR")
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            B.raw([w.P(xb, yb, 0), w.P(xb, yb, -D), w.P(xa, ya, -D), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (D, xb), (D, xa), (0, xa)]], A())
    with B.paint(ST2):
        B.wedges(w, c, h, zs, .56, 11, A(), 0, .016, .07, 1.25)
    shop(B, w, c, h, .45, 4.3, -D, Store((w.a[0], w.a[1], c), c, .4), k)


def pier(B, w, u, h0=.75):
    """feet and imposts of the pier at u: below 1.5 wide, above 1.35"""
    with B.paint(ST2):
        w.slab(u - h0 - .10, u + h0 + .10, .1, .88, -.35, .10, A(), "FLRT")
        w.slab(u - h0 - .05, u + h0 + .05, .88, .98, -.35, .05, A(), "FLRT")
        for z, h, o in ((2.70, h0, 0), (9.92, .672, 0)):
            pr = [(.02, 0), (.06, .02), (.06, .07), (.13, .12), (.15, .16), (.15, .22), (0, .25)]
            a, b = u - h, u + h
            path = [w.P(a, 0, -.5)[:2], w.P(a, 0, 0)[:2], w.P(b, 0, 0)[:2], w.P(b, 0, -.5)[:2]]
            B.band(path, [(q, z + v) for q, v in pr], A(), closed=False)


def cornice(B, w, u0, u1):
    B.tint = ST
    w.slab(u0, u1, 12.36, 12.50, 0, .06, A(), "FTB")
    n = round((u1 - u0) / (.31 if B.fine else .62))
    w.repeat(u0, u1, n, .17 if B.fine else .34, 13.16, 13.42, .10, .27, A(), "FLRB" if B.fine else "F")


def wing(B, left):
    w = Wall(B, (0, -VF), (1, -VF))
    r = Rooms(18 + left, .45)
    for i in range(NB):
        c = P0 + P1 * (i + .5)
        upper(B, w, c, r)
        if not (left and i < 2):
            arcade(B, w, c, r, i % 3 == 1)
    with B.paint(ST):
        w.rect(RP - .1, P0, .1, 13.0, A())
    for i in range(1, NB + 1):
        u = P0 + P1 * i
        if i == NB:
            with B.paint(ST):
                w.rect(u, R1, .1, 13.0, A())
        if left and i == 1:
            continue
        pier(B, w, u, .75 if i < NB else .74)
    if left:  # the wide way through
        c, h, D = P0 + P1, 2.85, 6.5
        with B.paint(ST):
            a, b = P0, P0 + 2 * P1
            B.opening(w, (a, b), (.1, 4.72), [(c - h, c + h, .1, 4.15)], A(), 0, 1.0)
            w.slab(c - h - .2, c + h + .2, 4.15, 4.45, 0, .05, A())
        with B.paint(raw("#6f7476"), 0):
            t = TINW()
            w.reveal(c - h, c + h, .1, 4.15, -1.0, -D, t, "LRT")
            for k in range(3):
                w.slab(c - h, c + h, 3.85, 4.15, -2.2 - 1.6 * k, -1.95 - 1.6 * k, t, "FB")
        shop(B, w, c, h, .5, 4.1, -D, Store(("wing", left, c), c, .4), 1)
    with B.paint(ST):
        path = [w.P(u, 0, 0)[:2] for u in (P0 - .3, R1)] + [(R1, -VF + .9)]
        B.band(path, STRING, A(), closed=False)
        B.band(path, CORN, A(), closed=False)
        cornice(B, w, P0, R1)


# ------------------------------------------------------------------ portico

def column(B, x, y, z0, z1, r, half=True):
    """engaged: only what stands out of the wall"""
    a0, a1 = (155, 385) if half else (0, 360)
    cap = r * 2.55
    s = 20 if B.fine else 8
    with B.paint(ST):
        B.box((x, y - r * .22, z0 + r * .14), (r * 2.84, r * 2.4, r * .28), A(), faces="xXyZ")
        L = lambda p, k=s: B.lathe(p, A(), k, (x, y, z0), a0, a1)
        if B.fine:
            L([(r * 1.32, r * .28), (r * 1.40, r * .36), (r * 1.38, r * .47), (r * 1.28, r * .53), (r * 1.18, r * .56), (r * 1.15, r * .64), (r * 1.22, r * .69), (r * 1.21, r * .76), (r * 1.09, r * .80), (r * 1.06, r * .88), (r, r * 1.0)])
        h = z1 - z0 - cap
        L([(r * (1.0 if B.fine else 1.25), r * (1.0 if B.fine else .28)), (r * .998, h * .33), (r * .955, h * .62), (r * .86, h - .10), (r * .92, h - .08), (r * .92, h - .02), (r * .86, h)])
    with B.paint(ST2):
        B.corinthian(x, y, z1 - cap, cap, r * .86, A(), a0, a1)


def portico(B):
    """right half; the middle arch is drawn by `middle`"""
    w = Wall(B, (0, -VP), (1, -VP))
    r = Rooms(77, .5)
    for c in BIG[1:]:
        great(B, w, c, r, PAIR[0] + 1.0, PAIR[1] - 1.0)
    # narrow bay at the end
    c, h = 17.36, 1.95
    a, b = PAIR[1] + 1.0, PAIR[2] - 1.0
    with B.paint(ST):
        for p, q in ((a, c - h), (c + h, b)):
            w.rect(p, q, .1, 5.52, A())
        w.reveal(c - h, c + h, .1, 4.65, 0, -.9, A(), "LR")
        top = arc(c, 5.52, h, 0, 180, 18 if B.fine else 8)
        shape(B, w, [(b, 5.52), (b, 8.30), (a, 8.30), (a, 5.52)] + top[::-1], A())
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            B.raw([w.P(xb, yb, 0), w.P(xb, yb, -.5), w.P(xa, ya, -.5), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.5, xb), (.5, xa), (0, xa)]], A())
        W3 = [(c + q - .46, c + q + .46) for q in (-1.36, 0, 1.36)]
        B.opening(w, (a, b), (8.30, 12.3), [(p, q, 9.28, 11.38) for p, q in W3], A(), 0, .42)
        B.ledge(w, a, b, 8.26, [(0, 0), (.05, .02), (.07, .10), (.18, .16), (.20, .24), (.20, .30), (0, .36)], A())
        w.slab(c - 1.95, c + 1.95, 9.10, 9.28, 0, .12, A())
        for q in (-2.0, -.68, .68, 2.0):
            w.slab(c + q - .17, c + q + .17, 9.28, 11.36, 0, .07, A(), "FLR")
            w.slab(c + q - .21, c + q + .21, 11.22, 11.38, 0, .12, A())
        w.slab(c - 2.2, c + 2.2, 11.38, 11.56, 0, .10, A())
    with B.paint(ST2):
        B.wedges(w, c, h, 5.52, .52, 13, A(), 0, .02, .10, 1.3)
    girder(B, w, c, h, 4.65, 5.52)
    glass(B, w, c, h, 5.52, 5.52, -.42, r(1, w=.9, top=.1, bottom=.55))
    with B.paint(FR, 0):
        lattice(B, w, c, h, 5.52, 5.52, -.42, .975, .07, .08)
    for p, q in W3:
        with B.paint((1, 1, 1), 0):
            w.rect(p, q, 9.28, 11.38, rooms_mat(), -.42, r(w=.7))
        with B.paint(FR, 0):
            lattice(B, w, (p + q) / 2, .46, 9.28, 9.3, -.42, .92, .06, .06, top=11.38)
    entry(B, w, c, h, r, 4.65, 0)
    for u in PAIR:
        pair(B, w, u)
    # end of the portico
    v = Wall(B, (RP, -VP), (RP, -VF))
    with B.paint(ST):
        v.rect(0, 1.0, .1, 13.0, A())
        k = (v.L - 1.0 - P1) / 2
        v.rect(1.0, 1.0 + k, .1, 13.0, A())
        v.rect(1.0 + k + P1, v.L, .1, 13.0, A())
        v.rect(1.0 + k, 1.0 + k + P1, 4.72, 5.5, A())
        B.band([v.P(.6, 0, -.05)[:2], v.P(.6, 0)[:2], v.P(v.L, 0)[:2]], STRING, A(), closed=False)
    upper(B, v, 1.0 + k + P1 / 2, r)
    arcade(B, v, 1.0 + k + P1 / 2, r, 1)
    for u in (1.0 + k, 1.0 + k + P1):
        pier(B, v, u, .74)
    # entablature, parapet, following the pairs of columns
    e0, e1 = .55, .98
    path = [(0, e0)]
    for u in PAIR:
        path += [(u - 1.38, e0), (u - 1.38, e1), (u + 1.38, e1)] + ([(u + 1.38, e0)] if u < 20 else [])
    path = [w.P(u, 0, d)[:2] for u, d in path]
    x1 = path[-1][0]
    path = path[:-1] + [(x1, path[-1][1]), (x1, -VF)]
    ENT = [(-.6, 12.24), (0, 12.25), (0, 12.50), (.04, 12.52), (.04, 12.80), (.10, 12.86), (.12, 12.94), (0, 12.98), (0, 13.42), (.05, 13.46), (.08, 13.58), (.08, 13.80), (.28, 13.86), (.86, 13.94), (.90, 13.98), (.90, 14.24), (.96, 14.30), (1.03, 14.50), (1.05, 14.56), (1.05, 14.68), (-.1, 14.92)]
    with B.paint(ST):
        B.band(path, ENT, A(), closed=False)
        B.band([(p[0] if i < len(path) - 2 else p[0] - .10, p[1] + (.12 if i < len(path) - 1 else 0)) for i, p in enumerate(path)], [(0, 14.85), (.06, 14.86), (.06, 15.05), (0, 15.10), (0, 16.42), (.05, 16.46), (.12, 16.52), (.12, 16.68), (-.72, 16.70), (-.72, 14.0)], A(), closed=False)
        seg = list(zip(path, path[1:]))
        for p, q in seg:
            if math.dist(p, q) > 1:
                s = Wall(B, p, q)
                s.repeat(.05, s.L - .05, max(1, round(s.L / (.34 if B.fine else .7))), .18 if B.fine else .36, 13.58, 13.80, .08, .24, A(), "FLRB" if B.fine else "F")
    with B.paint(raw("#77756f"), 0):
        B.flat([[(0, -VP - .3), (x1, -VP - .3), (x1, -VF + 1), (0, -VF + 1)]], 14.2, M.roof)


def pair(B, w, u):
    """pedestal with two columns before a flat pier"""
    with B.paint(ST):
        w.rect(u - 1.0, u + 1.0, .1, 12.3, A(), 0)
        w.slab(u - 1.16, u + 1.16, 3.3, 12.3, 0, .10, A(), "FLR")
        w.slab(u - 1.32, u + 1.32, .95, 3.02, 0, 1.0, A(), "FLR")
        for z in (1.62, 2.30):  # joints
            w.slab(u - 1.325, u + 1.325, z - .012, z + .012, .9, 1.004, DARK(), "FLR") if False else None
    with B.paint(ST2):
        w.slab(u - 1.42, u + 1.42, .1, .82, 0, 1.10, A(), "FLR")
        B.ledge(w, u - 1.33, u + 1.33, .80, [(.10, 0), (.08, .06), (.02, .12), (0, .16)], A(), 1.0) if False else w.slab(u - 1.38, u + 1.38, .82, .95, 0, 1.05, A(), "FLRT")
        a, b = u - 1.32, u + 1.32
        path = [w.P(a, 0, 0)[:2], w.P(a, 0, 1.0)[:2], w.P(b, 0, 1.0)[:2], w.P(b, 0, 0)[:2]]
        B.band(path, [(0, 3.0), (.04, 3.02), (.05, 3.08), (.12, 3.13), (.14, 3.18), (.14, 3.27), (.06, 3.31), (-.9, 3.32)], A(), closed=False)
    for s in (-.70, .70):
        x, y, _ = w.P(u + s, 0, .44)
        column(B, x, y, 3.30, 12.26, .455)


def girder(B, w, c, h, z0, z1):
    """riveted beam over a gateway and the moulded sill above it"""
    t = TINW()
    with B.paint(ST3, 0):
        w.slab(c - h, c + h, z0, z0 + .50, -.92, -.10, t, "FB")
        w.slab(c - h, c + h, z0, z0 + .06, -.10, -.04, t, "FTB")
        w.slab(c - h, c + h, z0 + .44, z0 + .50, -.10, -.04, t, "FTB")
        if B.fine:
            n = round(2 * h / .19)
            for i in range(n):
                u = c - h + 2 * h * (i + .5) / n
                for z in (z0 + .11, z0 + .39):
                    p = [w.P(u + a, z + b, -.10) for a, b in ((-.018, -.018), (.018, -.018), (.018, .018), (-.018, .018))] + [w.P(u, z, -.082)]
                    B.raw(p, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], [[(0, 0), (.1, 0), (0, .1)]] * 4, t)
    with B.paint(ST):
        if z1 - z0 - .5 > .05:
            path = [w.P(c - h, 0, 0)[:2], w.P(c + h, 0, 0)[:2]]
            s = (z1 - z0 - .5)
            B.band(path, [(-.3, z0 + .5), (-.02, z0 + .5), (-.02, z0 + .5 + s * .45), (.05, z0 + .5 + s * .52), (.08, z0 + .5 + s * .66), (.20, z0 + .5 + s * .76), (.24, z0 + .5 + s * .84), (.24, z1 - .04), (-.6, z1)], A(), closed=False)


def great(B, w, c, r, a, b):
    """one of the three gateways with the arch above"""
    h, zs, z0 = 3.3, 8.5, 6.34
    with B.paint(ST):
        for p, q in ((a, c - h), (c + h, b)):
            w.rect(p, q, .1, zs, A())
        w.reveal(c - h, c + h, .1, 4.65, 0, -.9, A(), "LR")
        w.reveal(c - h, c + h, z0, zs, 0, -.6, A(), "LR")
        top = arc(c, zs, h, 0, 180, 24 if B.fine else 10)
        shape(B, w, [(b, zs), (b, 12.3), (a, 12.3), (a, zs)] + top[::-1], A())
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            B.raw([w.P(xb, yb, 0), w.P(xb, yb, -.6), w.P(xa, ya, -.6), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.6, xb), (.6, xa), (0, xa)]], A())
    with B.paint(ST2):
        B.wedges(w, c, h, zs, .55, 19, A(), 0, .02, .12, 1.28)
        for s in (-1, 1):  # imposts
            p, q = sorted((c + s * h, c + s * (h + .95)))
            B.ledge(w, p, q, zs - .34, [(0, 0), (.05, .02), (.07, .12), (.16, .18), (.18, .24), (.18, .32), (0, .36)], A())
    girder(B, w, c, h, 4.65, z0)
    glass(B, w, c, h, z0, zs, -.52, r(1, w=1, top=.02, bottom=.75), 20)
    with B.paint(FR, 0):
        t = TINW()
        n = 8
        for i in range(n + 1):
            u = c - h + 2 * h * i / n
            w.slab(max(c - h, u - .035), min(c + h, u + .035), z0, 8.16, -.52, -.44, t, "FLR" if B.fine else "F")
        w.slab(c - h, c + h, z0, z0 + .10, -.52, -.43, t, "FT")
        w.slab(c - h, c + h, 8.10, 8.26, -.52, -.40, t, "FTB")
        lattice(B, w, c, h, 8.26, zs, -.52, 1.1, .08, .09)
    entry(B, w, c, h, r, 4.65, 1)
    for s in (-1, 1):  # lamps that light the front
        x, y, _ = w.P(c + s * (h - .35), 0, .10)
        with B.paint(raw("#4a3b30"), 0):
            B.cyl((x, y, z0 + .06), (x, y, z0 + .34), .05, .05, IRON(), 5)
            B.box((x, y - .02, z0 + .44), (.20, .26, .26), IRON(), faces="xXyYZ")
        with B.paint((1, 1, 1), 0):
            B.box((x, y - .02, z0 + .575), (.15, .20, .01), LAMP(), faces="Z")


def entry(B, w, c, h, r, top, k):
    """the porch behind a gateway: ceiling with beams, a wall of doors"""
    D = 4.3
    t = TINW()
    with B.paint(raw("#8d9492"), 0):
        w.reveal(c - h, c + h, .1, top, -.9, -D, t, "LRT")
        for i in range(3):
            w.slab(c - h, c + h, top - .22, top, -1.9 - i * .95, -1.65 - i * .95, t, "FB")
    shop(B, w, c, h, .42, 3.55, -D, Store((w.a[0], w.a[1], c), c, .4), 1, 1)
    with B.paint(raw("#3e484d"), 0):
        w.slab(c - h, c + h, 3.55, top, -D, -D + .12, t, "FB")
    if k:
        with B.paint(raw("#d8d2bd"), 0):
            word(B, w, "MARKETPLACE" if c else "FERRY BUILDING", c, 3.88, .30, -D + .12, -D + .15, 2.7 if c else 3.5)
    with B.paint((1, 1, 1), 0):
        for q in ((-.55, .55) if h > 2.5 else (0,)):
            x, y, _ = w.P(c + q * h, 0, -2.4)
            B.box((x, y, top - .06), (.5, .16, .05), LAMP(), faces="z")


def middle(B):
    w = Wall(B, (0, -VP), (1, -VP))
    great(B, w, 0, Rooms(5, .5), -PAIR[0] + 1.0, PAIR[0] - 1.0)


# ------------------------------------------------------------------ ends of the building

def end(B):
    """three gables and the side of the front body; u runs from the street to the bay"""
    w = Wall(B, (R1, -VF), (R1, -VB))
    r = Rooms(9, .5)
    t = TINW()
    L = w.L
    d1, d2 = .35, .08
    # front body
    c, h = 4.65, 1.55
    ring = [(0, .1), (8.95, .1), (8.95, 15.5), (0, 15.5)]
    hole = lambda c, h, z0, zs, n=16: [(c - h, z0)] + arc(c, zs, h, 180, 0, n if B.fine else 8) + [(c + h, z0)]
    with B.paint(ST):
        shape(B, w, [ring, hole(c, h, 6.2, 10.15), hole(c, h, .11, 2.85)], A(), 0, None, 2.4)
        B.ledge(w, .0, 8.95, 15.38, [(0, 0), (.06, .02), (.10, .08), (.10, .14), (-.35, .16)], A())
    with B.paint(ST3, 0):
        w.rect(c - h, c + h, 8.9, 9.95, t, -.40)
        w.slab(c - h, c + h, 8.84, 8.94, -.45, -.30, t, "FTB")
        w.slab(c - h, c + h, 9.90, 10.0, -.45, -.30, t, "FTB")
    glass(B, w, c, h, 10.0, 10.15, -.45, r(w=.8, bottom=.5))
    for i in range(3):
        a = c - h + 2 * h * i / 3
        B.window(w, a, a + 2 * h / 3, 6.2, 8.9, -.45, r(w=.6), t, FR2, (), (.55,), .07, .06)
    with B.paint(FR, 0):
        lattice(B, w, c, h, 10.0, 10.15, -.45, .775, .055, .07)
    shop(B, w, c, h, .5, 4.4, -.8, Store((w.a[0], w.a[1], c), c, .4), 1)
    openings = [(c, h, 6.2, 10.15, .45, 0), (c, h, .1, 2.85, .8, 0)]
    # gables
    for u0, u1, d, eave, ap, ztop, c, h, z0, zs in ((8.95, 23.55, d1, 16.75, 16.25, 19.2, 16.3, 3.45, .11, 10.4), (23.55, 37.65, d2, 14.1, 30.65, 17.0, 30.75, 3.5, 6.4, 9.5), (37.65, L, d1, 14.2, 42.65, 15.85, 42.65, 2.6, 6.4, 9.5)):
        ring = [(u0, .1), (u1, .1), (u1, eave), (ap, ztop), (u0, eave)]
        H = [hole(c, h, z0, zs, 22)]
        if z0 > 1:
            H.append([(c - h, .11), (c - h, 4.2), (c + h, 4.2), (c + h, .11)])
        with B.paint(ST):
            shape(B, w, [ring] + H, A(), d, None, 2.4)
            rim(B, w, [(u1, eave), (ap, ztop), (u0, eave)][::-1], [(-.16, d), (-.16, d + .06), (-.04, d + .12), (.03, d + .12), (.03, d - .45)], A())
            for u, k in ((u0, 0), (u1, 1)):
                q = [w.P(u, .1, d), w.P(u, .1, -.3), w.P(u, eave, -.3), w.P(u, eave, d)]
                if d == d1:
                    B.raw(q if k else q[::-1], [[0, 1, 2, 3]], [[(0, .1), (.6, .1), (.6, eave), (0, eave)]], A())
        with B.paint(ST2):
            rim(B, w, arc(c, zs, h, 0, 180, 22 if B.fine else 8), [(-.02, d), (-.02, d + .05), (-.26, d + .06), (-.34, d + .10), (-.42, d + .03), (-.42, d)], A())
        openings.append((c, h, z0, zs, .5, d))
        g = d - .5
        zb = 6.35
        glass(B, w, c, h, zb, zs, g, r(w=1, top=.02, bottom=.9), 18)
        with B.paint(FR, 0):
            n = 6 if h > 3 else 4
            for i in range(1, n):
                u = c - h + 2 * h * i / n
                e = zs if h > 3 else zs + math.sqrt(max(0, h * h - (u - c) ** 2))
                w.slab(u - .05, u + .05, zb, e, g, g + .10, t, "FLR" if B.fine else "F")
            zz = (7.3, 8.4) if h < 3 or zs < 10 else (7.4, 8.4, 9.4)
            for z in zz + (zs,):
                k = .09 if z == zs else .035
                w.slab(c - h, c + h, z - k, z + k, g, g + (.13 if z == zs else .085), t, "FTB" if B.fine else "F")
            if h < 3:
                w.slab(c - 2.2, c + 2.2, zs + 1.2, zs + 1.27, g, g + .085, t, "FTB")
            else:  # a wheel of bars
                for q in (.42, .97):
                    rim(B, w, arc(c, zs, h * q, 0, 180, 16 if B.fine else 7), [(.05, g), (.05, g + .10), (-.05, g + .10), (-.05, g)], t)
                for i in range(1, 8):
                    a = math.pi * i / 8
                    Tilt(w, c + h * .42 * math.cos(a), zs + h * .42 * math.sin(a), math.degrees(a)).slab(0, h * .58, -.05, .05, g, g + .09, t, "FTB" if B.fine else "F")
        with B.paint(ST):
            w.slab(c - h, c + h, zb - .14, zb + .02, g, d + .10, A(), "FTB")
        if z0 < 1:  # the market's door
            with B.paint(raw("#6d6a60"), 0):
                w.slab(c - h, c + h, 4.6, zb - .14, g, d + .02, t, "FB")
                for i in range(1, 6 if B.fine else 0):
                    u = c - h + 2 * h * i / 6
                    w.slab(u - .02, u + .02, 4.6, zb - .14, d + .02, d + .04, t, "FLR")
            with B.paint(raw("#d8d2bd"), 0):
                word(B, w, "MARKETPLACE", c, 5.15, .46, d + .02, d + .06, 4.8)
            shop(B, w, c, h, .55, 4.6, g, Store((w.a[0], w.a[1], c), c, .5), 1, 1)
        else:
            openings.append((c, h, .1, 4.2, .5, d, 1))
            shop(B, w, c, h, .55, 4.2, g, Store((w.a[0], w.a[1], c), c, .5), 1, 1)
            awning(B, w, c - h - .35, c + h + .35, 6.0, 4.35, 1.35, raw("#4c3428"), d)
    for q in openings:  # sides and soffits
        c, h, z0, zs, D, d = q[:6]
        with B.paint(ST):
            w.reveal(c - h, c + h, z0, zs, d, d - D, A(), "LRT" if len(q) > 6 else "LRB" if z0 > 1 else "LR")
            if len(q) == 6:
                top = arc(c, zs, h, 0, 180, 18 if B.fine else 8)
                for (xa, ya), (xb, yb) in zip(top, top[1:]):
                    B.raw([w.P(xb, yb, d), w.P(xb, yb, d - D), w.P(xa, ya, d - D), w.P(xa, ya, d)], [[0, 1, 2, 3]], [[(0, xb), (D, xb), (D, xa), (0, xa)]], A())
    with B.paint(ST2):
        w.slab(23.55, 30.75 - 3.5, 9.36, 9.58, d2, d2 + .12, A(), "FTB")
        w.slab(30.75 + 3.5, 37.65, 9.36, 9.58, d2, d2 + .12, A(), "FTB")


def awning(B, w, a, b, z1, z0, out, tint, d=0.0):
    c = CLOTH()
    n = max(2, round((b - a) / 1.3)) if B.fine else 1
    with B.paint(tint, .05):
        pr = [(d + .02, z1), (d + out, z0 + .26), (d + out, z0)]
        for j in range(n):
            p, q = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            for (d0, y0), (d1, y1) in zip(pr, pr[1:]):
                B.raw([w.P(p, y1, d1), w.P(q, y1, d1), w.P(q, y0, d0), w.P(p, y0, d0)], [[0, 1, 2, 3]], [[(p, y1), (q, y1), (q, y0), (p, y0)]], c)
        for u, k in ((a, 0), (b, 1)):
            P = [w.P(u, z0 + .26, d + .02), w.P(u, z0 + .26, d + out), w.P(u, z1, d + .02)]
            B.raw(P if k else P[::-1], [[0, 1, 2]], [[(0, 0)] * 3], c)


# ------------------------------------------------------------------ the side towards the bay

def quay(B):
    """23 half round windows over a glazed gallery, shops under it"""
    n, p = 23, 2 * R1 / 23
    w = Wall(B, (R1, -VB), (-R1, -VB))
    r = Rooms(40, .5)
    t = TINW()
    MT, MT2 = raw("#878682"), raw("#6c6d6c")
    g = 3.0  # front of the gallery
    for i in range(n):
        c, a, b = p * (i + .5), p * i, p * (i + 1)
        h = 3.98
        with B.paint(ST):
            top = arc(c, 9.32, h, 0, 180, 18 if B.fine else 8)
            shape(B, w, [(b, 9.0), (b, 14.0), (a, 14.0), (a, 9.0), (c - h, 9.0)] + top[::-1] + [(c + h, 9.0)], A())
        if B.fine:
            with B.paint(ST2):
                rim(B, w, arc(c, 9.32, h, 0, 180, 18), [(0, -.22), (0, .05), (-.16, .05), (-.16, 0)], A())
        glass(B, w, c, h, 9.32, 9.34, -.22, r(w=1, top=.1, bottom=.6), 16)
        with B.paint(FR, 0):
            for k in range(1, 8):
                u = c - h + 2 * h * k / 8
                m = .07 if k in (2, 6) else .03
                w.slab(u - m, u + m, 9.32, 9.32 + math.sqrt(h * h - (u - c) ** 2), -.22, -.12, t, "FLR" if B.fine else "F")
            w.slab(c - 3.7, c + 3.7, 10.50, 10.58, -.22, -.13, t, "FTB" if B.fine else "F")
        # gallery
        m = 6 if B.fine else 3
        for k in range(m):
            u0, u1 = a + p * k / m, a + p * (k + 1) / m
            with B.paint((1, 1, 1), 0):
                w.rect(u0, u1, 5.95, 8.62, rooms_mat(), g - .10, r(w=.95 if B.fine else 1, top=.02, bottom=.92))
            with B.paint(MT2, 0):
                e = .07 if k % 2 == 0 else .03
                w.slab(u0 - e, u0 + e, 5.95, 8.62, g - .10, g + .02, t, "FLR" if B.fine else "F")
        with B.paint(MT2, 0):
            w.slab(a, b, 6.62, 6.69, g - .10, g, t, "FTB" if B.fine else "F")
        # shops
        d = g - 1.0
        with B.paint(ST):
            w.slab(a - .48 if i else a, a + .48, .1, 5.0, d - .2, d + .22, A(), "FLR")
        with B.paint((1, 1, 1), 0):
            for k in range(3):
                u0, u1 = a + .48 + (p - .96) * k / 3, a + .48 + (p - .96) * (k + 1) / 3
                B.window(w, u0, u1, .62, 4.95, d, r(.9, w=1, top=.02, bottom=.98), t, FR, (.33, .67), (.74,) if k != 1 else (.55, .74), .06, .08, None, .05)
        with B.paint(raw("#5c5f60"), 0):
            x, y, _ = w.P(a + .02, 0, g - .22)
            B.cyl((x, y, .4), (x, y, 5.0), .07, .07, IRON(), 8 if B.fine else 4)
    with B.paint(MT, 0):
        for z0, z1, e in ((8.62, 9.05, .06), (5.62, 5.95, .10), (4.98, 5.62, .04)):
            w.slab(0, w.L, z0, z1, g - .2, g + e, t, "FTBLR")
        for i in range(2 * n * 3 // 2 if B.fine else 0):  # joints of the panels
            u = p * i * 2 / 3 / 1
            if u < w.L:
                w.slab(u - .012, u + .012, 5.0, 5.6, g + .04, g + .045, DARK(), "F")
        w.rect(0, w.L, 4.98, 5.0, t, g)
        P = [w.P(0, 9.05, g + .06), w.P(w.L, 9.05, g + .06), w.P(w.L, 9.30, 0), w.P(0, 9.30, 0)]
        B.raw(P, [[0, 1, 2, 3]], [[(0, 0), (w.L, 0), (w.L, 3), (0, 3)]], M.roof)
        P = [w.P(0, 4.99, 1.9), w.P(w.L, 4.99, 1.9), w.P(w.L, 4.99, g), w.P(0, 4.99, g)]
        B.raw(P, [[0, 1, 2, 3]], [[(0, 0), (w.L, 0), (w.L, 1), (0, 1)]], t)
        for q in (Wall(B, w.P(0, 0)[:2], w.P(0, 0, g)[:2]), Wall(B, w.P(w.L, 0, g)[:2], w.P(w.L, 0)[:2])):  # ends of the gallery
            with B.paint((1, 1, 1), 0):
                q.rect(0, g, 5.9, 8.7, rooms_mat(), 0, r(w=.9, top=.02, bottom=.92))
            for z0, z1 in ((4.98, 5.95), (8.62, 9.2)):
                q.slab(0, g, z0, z1, -.05, .05, t, "FTB")
            q.slab(g / 2 - .05, g / 2 + .05, 5.95, 8.62, 0, .06, t, "FLR")
            with B.paint(ST):
                q.rect(0, g, .1, 5.0, A(), -.05)
    with B.paint(ST):
        B.ledge(w, 0, w.L, 13.92, [(0, 0), (.06, .03), (.10, .10), (.10, .26), (-.5, .30)], A())


# ------------------------------------------------------------------ roofs

HIGH = ((-75, -48), (-12, 14), (48, 75))         # nave skylights that stand higher
LOUV = ((-101, -74), (-47, -12), (15, 48), (75, 101))  # raised ridge of the second roof


def roofs(B, F=None):
    C = F or M.roof
    ST_ = F or A()
    X = R1 - .3
    y = lambda v: -v
    p = (lambda t: B.paint(t, 0)) if not F else (lambda t: B.paint((1, 1, 1), 0))

    def slope(v0, z0, v1, z1, x0=-X, x1=X, mat=C, tint=raw("#6f6660")):
        """strip between two lines that run the length of the house; seen from above"""
        with p(tint):
            n = 1 if F or mat is not SKY else 1
            q = [(x0, y(v0), z0), (x1, y(v0), z0), (x1, y(v1), z1), (x0, y(v1), z1)]
            B.raw(q, [[0, 1, 2, 3]], [[(x0, v0), (x1, v0), (x1, v1), (x0, v1)]], mat)
    slope(17.7, 13.95, 13.7, 15.5)
    slope(13.7, 15.5, 9.6, 13.9)
    for v, z0, z1, s in ((9.6, 13.9, 16.05, 1), (-4.8, 14.05, 16.05, -1)):
        q = [(-X, y(v), z0), (X, y(v), z0), (X, y(v), z1), (-X, y(v), z1)]
        with p(ST3):
            B.raw(q if s > 0 else q[::-1], [[0, 1, 2, 3]], [[(-X, z0), (X, z0), (X, z1), (-X, z1)][::s]], ST_)
    slope(9.85, 16.0, 4.75, 18.0)
    slope(.15, 18.0, -4.95, 16.0)
    cuts = [-X] + [e for a in HIGH for e in a] + [X]
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):  # the glass ridge
        hi = i % 2 == 1
        e, t = (19.25, 20.1) if hi else (18.25, 19.0)
        m = SKY() if not F else F
        g = .15 if F else 0
        with p((1, 1, 1)):
            for v0, v1, z0, z1 in ((4.95, 2.4, e, t), (2.4, -.15, t, e)):
                q = [(a, y(v0), z0), (b, y(v0), z0), (b, y(v1), z1), (a, y(v1), z1)]
                B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], m)
        with p(raw("#8c9496")):
            for v, s in ((4.72, 1), (.18, -1)):
                q = [(a, y(v), 17.9), (b, y(v), 17.9), (b, y(v), e), (a, y(v), e)]
                B.raw(q if s > 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], F or TINW())
            if hi:
                for x, s in ((a, -1), (b, 1)):
                    P = [(x, y(4.72), 18), (x, y(.18), 18), (x, y(.18), 19.25), (x, y(2.4), 20.1), (x, y(4.72), 19.25)]
                    B.raw(P if s > 0 else P[::-1], [[0, 1, 2, 3, 4]], [[(0, 0)] * 5], F or TINW())
            if not F:
                n = round((b - a) / (1.5 if B.fine else 6))
                for k in range(n + 1):  # bars on the glass
                    x = a + (b - a) * k / n
                    for v0, v1, z0, z1 in ((4.97, 2.4, e, t), (-.17, 2.4, e, t)):
                        w = Wall(B, (x, y(v0)), (x, y(v1)))
                        P = [(x - .035, y(v0), z0 + .05), (x + .035, y(v0), z0 + .05), (x + .035, y(v1), z1 + .05), (x - .035, y(v1), z1 + .05)]
                        B.raw(P if v0 > v1 else P[::-1], [[0, 1, 2, 3]], [[(0, 0)] * 4], TINW())
                if hi and B.fine:
                    for k in range(n):
                        x = a + (b - a) * (k + .5) / n
                        B.box((x, y(4.74), 18.62), (.62, .06, .9), DARK(), faces="y")
                        B.box((x, y(.16), 18.62), (.62, .06, .9), DARK(), faces="Y")
    # second and third roof
    slope(-4.7, 14.0, -9.9, 16.2)
    slope(-14.1, 16.2, -20.1, 13.7)
    slope(-20.1, 13.7, -24.0, 15.0)
    slope(-24.0, 15.0, -29.0, 13.9)
    slope(-9.9, 16.2, -12, 17.1)
    slope(-12, 17.1, -14.1, 16.2)
    for a, b in LOUV:
        a, b = max(a, -X), min(b, X)
        slope(-9.75, 17.25, -12, 18.1, a, b)
        slope(-12, 18.1, -14.25, 17.25, a, b)
        with p(raw("#77848c")):
            for v, s in ((-9.95, 1), (-14.05, -1)):
                q = [(a, y(v), 16.1), (b, y(v), 16.1), (b, y(v), 17.25), (a, y(v), 17.25)]
                B.raw(q if s > 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], F or TINW())
                if not F and B.fine:
                    n = round((b - a) / 1.6)
                    for k in range(n):  # louvres
                        x = a + (b - a) * (k + .5) / n
                        for z in (16.42, 16.66, 16.90):
                            B.box((x, y(v) - s * .05, z), (1.3, .10, .07), TINW(), faces="yZz" if s > 0 else "YZz")
            for x, s in ((a, -1), (b, 1)):
                P = [(x, y(-9.95), 16), (x, y(-14.05), 16), (x, y(-14.05), 17.25), (x, y(-12), 18.1), (x, y(-9.95), 17.25)]
                B.raw(P if s > 0 else P[::-1], [[0, 1, 2, 3, 4]], [[(0, 0)] * 5], F or TINW())


def sign(B):
    """PORT OF SAN FRANCISCO on a steel frame, read from the bay: neon on the faces only. From the Embarcadero one sees the frame and the
    letters' backs of dark painted sheet metal, the wrong way round (as the photos from the Hyatt and from the plaza show: the sign faces
    the bay alone)"""
    t = FRAME()
    for txt, a, b in (("PORT OF", 31.0, 13.9), ("SAN FRANCISCO", -13.6, -48.0)):
        w = Wall(B, (a - AX, 4.6), (b - AX, 4.6))
        with B.paint((1, 1, 1), 0):
            letters(B, w, txt, 0, 20.0, 2.25, -.10, .14, SIGN(), BACK(), width=w.L, stroke=.17)
        with B.paint((1, 1, 1), 0):
            n = round(w.L / (2.45 if B.fine else 4.9))
            for z in (19.9, 21.1, 22.2):
                P = [w.P(0, z, -.2), w.P(w.L, z, -.2)]
                beam(B, P[0], P[1], .09, .09, t, chamfer=0)
            for i in range(n + 1):
                x, y, _ = w.P(w.L * i / n, 0, -.2)
                beam(B, (x, y, 15.9), (x, y, 22.25), .10, .10, t, chamfer=0)
                beam(B, (x, y - 2.2, 16.6), (x, y, 21.1), .08, .08, t, chamfer=0)
                if B.fine and i < n:
                    x2 = w.P(w.L * (i + 1) / n, 0, -.2)[0]
                    beam(B, (x, y - .02, 17.0), (x2, y - .02, 19.9), .06, .06, t, chamfer=0)


# ------------------------------------------------------------------ tower

NUM = ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
CZ = 36.8


def clock(B, w, c, z):
    """dial 6.7 m wide on the wall w: teeth, a white ring with roman figures, inside it glass in an iron wheel"""
    n = 60 if B.fine else 24
    P = lambda a, r, d: w.P(c + r * math.sin(a), z + r * math.cos(a), d)

    def ring(prof, mat, m=n):
        for i in range(m):
            a, b = -2 * math.pi * i / m, -2 * math.pi * (i + 1) / m
            for (r0, d0), (r1, d1) in zip(prof, prof[1:]):
                B.quad(P(a, r0, d0), P(b, r0, d0), P(b, r1, d1), P(a, r1, d1), mat, [(r0 * a, r0), (r0 * b, r0), (r0 * b, r1 + d1), (r0 * a, r1 + d1)])
    iron, ink = IRON(), DARK()
    with B.paint(raw("#e4e3da"), 0):
        ring([(3.22, 0), (3.22, .30), (3.14, .34), (2.24, .34), (2.18, .26), (2.18, .12)], FACE())
    with B.paint(raw("#a9b3b2"), 0):
        ring([(2.18, .12), (1.86, .12), (1.86, .22), (1.78, .24), (1.70, .22), (1.70, .10)], iron, 40 if B.fine else 16)
    with B.paint((1, 1, 1), 0):
        m = 40 if B.fine else 16
        B.raw([P(-2 * math.pi * i / m, 1.72, .08) for i in range(m)], [list(range(m))], [[(0, 0)] * m], DIAL())
    with B.paint(raw("#3d4440"), 0):
        for i in range(12):  # wheel
            a = math.radians(30 * i + 15)
            Tilt(w, c + .1 * math.sin(a), z + .1 * math.cos(a), 90 - math.degrees(a)).slab(0, 1.62, -.025, .025, .08, .13, iron, "FTB" if B.fine else "F")
        for q in (.62, 1.18):
            ring([(q + .025, .08), (q + .025, .13), (q - .025, .13), (q - .025, .08)], iron, 24 if B.fine else 12)
    with B.paint(raw("#121414"), 0):
        for i in range(60):  # minutes, hours longer
            a = 2 * math.pi * i / 60
            hr = i % 5 == 0
            if B.fine or hr:
                Tilt(w, c + 3.06 * math.sin(a), z + 3.06 * math.cos(a), 90 - math.degrees(a)).slab(0, .30, -.06 if hr else -.045, .06 if hr else .045, .30, .37, ink, "FTBR" if B.fine else "F")
        for h, txt in enumerate(NUM):
            a = 2 * math.pi * h / 12
            wd = {"I": .13, "V": .30, "X": .30}
            x = -sum(wd[q] for q in txt) / 2
            # u along the circle, v outwards from the middle; the figures stand on the inner edge
            pt = lambda u, v: (c + v * math.sin(a) + u * math.cos(a), z + v * math.cos(a) - u * math.sin(a))
            for q in txt:
                m = x + wd[q] / 2
                bars = {"I": [((m, 2.38), (m, 2.94), .062)], "V": [((m - .10, 2.94), (m, 2.38), .062), ((m, 2.38), (m + .10, 2.94), .034)], "X": [((m - .10, 2.94), (m + .10, 2.38), .062), ((m - .10, 2.38), (m + .10, 2.94), .034)]}[q]
                for p0, p1, t in bars:
                    a0, a1 = pt(*p0), pt(*p1)
                    ln = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
                    Tilt(w, *a0, math.degrees(math.atan2(a1[1] - a0[1], a1[0] - a0[0]))).slab(0, ln, -t / 2, t / 2, .34, .37, ink, "FTB" if B.fine else "F")
                x += wd[q]


HANDS = lambda: plain("lm_hands", "#ffffff", .5, 0)
BOTH = ((1.75, .30, .36, .35), (2.85, .20, .52, .75))   # hour, minute: length, width, how far before the wall, tail


def hands(B, w, c, z, hour, minute):
    """black hands. In the files they point to twelve; src/world/landmarks.ts makes them once more from `clock` of the manifest and turns them"""
    with B.paint(raw("#121414"), 0):
        for a, q in zip((hour * 30, minute * 6), BOTH):
            hand(B, Tilt(w, c, z, 90 - a), *q)
        B.cyl(w.P(c, z, .1), w.P(c, z, .58), .14, .11, IRON(), 12 if B.fine else 6, cap1=True)


def hand(B, t, L, wd, d, tail):
    P = [(-tail, -wd * .42), (L * .30, -wd * .32), (L * .62, -wd * .30), (L * .74, -wd * .85), (L, 0), (L * .74, wd * .85), (L * .62, wd * .30), (L * .30, wd * .32), (-tail, wd * .42)]
    solid(B, t, Polygon(P), d - .06, d, HANDS(), HANDS())


def ball(B, x, y, z, r):
    with B.paint(raw("#6b5637"), 0):
        B.sphere((x, y, z + r), r, IRON(), 10 if B.fine else 6, 7 if B.fine else 4)
        B.lathe([(r * .55, 0), (r * .35, r * .2)], IRON(), 8 if B.fine else 5, (x, y, z - .02))


def ionic(B, x, y, z0, h, r, front):
    """slender column with scrolls towards the front (angle)"""
    B.lathe([(r * 1.4, 0), (r * 1.4, r * .3), (r * 1.15, r * .5), (r * 1.2, r * .7), (r, r * .9), (r * .98, h * .35), (r * .84, h - r * 1.0), (r * 1.15, h - r * .6)], A(), 10 if B.fine else 6, (x, y, z0))
    c, s = math.cos(math.radians(front)), math.sin(math.radians(front))
    with B.put(x, y, front + 90, z0 + h - r * .62):
        if B.fine:
            for q in (-1, 1):
                B.cyl((q * r * 1.05, -r * 1.0, 0), (q * r * 1.05, r * 1.0, 0), r * .42, None, A(), 9, True, True)
        B.box((0, 0, r * .36), (r * 2.9, r * 2.5, r * .5), A(), faces="xXyYzZ")


def tower(B):
    a = TA
    st = M.ashlar
    faces = [Wall(B, p, q) for p, q in zip(rect_ring(-a, -a, a, a), rect_ring(-a, -a, a, a)[1:] + rect_ring(-a, -a, a, a)[:1])]
    sq = lambda h: rect_ring(-h, -h, h, h)
    t = TINW()
    r = Rooms(3, .25)
    W_, W2_ = col("#b2bcbb"), col("#a5b0b0")
    for f, w in enumerate(faces):
        c = a
        # shaft: three sunk panels between ribs, a step at their heads, slits
        zt, z0 = 40.35, 16.4  # under that it stands in the roof, in the dark
        P = [(c - 3.8, c - 1.38), (c - 1.02, c + 1.02), (c + 1.38, c + 3.8)]
        with B.paint(W_):
            w.rect(0, 2 * a, 13.5, z0, st)
            slits = [(1, 29.8, 31.7), (0, 25.3, 27.3), (2, 25.3, 27.3), (1, 20.8, 22.8)]
            B.opening(w, (0, 2 * a), (z0, 42.4), [(p, q, z0, zt) for p, q in P], st, 0, .0)
            for i, (p, q) in enumerate(P):
                H = [((p + q) / 2 - .36, (p + q) / 2 + .36, lo, hi) for k, lo, hi in slits if k == i]
                B.opening(w, (p, q), (z0, zt), H, st, -.13, .30)
                w.reveal(p, q, z0, zt, 0, -.13, st, "LRT")
                for h in H:
                    B.window(w, *h, -.43, r(w=.4, top=.1, bottom=.9), t, FR, (), (.5,), .07, .06)
                    w.slab(h[0] - .10, h[1] + .10, h[2] - .14, h[2], -.13, -.01, st)
                if B.fine and i != 1:  # stepped heads beside the dial
                    w.slab(p, q, zt - .30, zt, -.13, -.04, st, "FB")
        clock(B, w, c, CZ)
        # frieze of small windows
        with B.paint(W_):
            xs = [c + 1.22 * k for k in range(-3, 4)]
            B.opening(w, (0, 2 * a), (42.4, 44.55), [(x - .46, x + .46, 43.12, 44.05) for x in xs], st, 0, .30)
            if B.fine:
                for x in xs[2:5]:
                    n = 14
                    o = arc(x, 43.585, .36, 0, 360, n)[:-1]
                    shape(B, w, [[(x - .46, 43.12), (x + .46, 43.12), (x + .46, 44.05), (x - .46, 44.05)], o[::-1]], st, -.10)
        with B.paint(raw("#30363a"), 0):
            for x in xs:
                w.rect(x - .46, x + .46, 43.12, 44.05, t, -.30)
        with B.paint(W_):
            w.repeat(-.1, 2 * a + .1, 30 if B.fine else 14, .19, 44.72, 44.94, .10, .30, st, "FLRB" if B.fine else "F")
        # belfry: four Ionic columns between corner piers, a wall with dark doors behind
        b0, z1, z2 = 3.72, 47.0, 50.75
        with B.paint(W_):
            for p, q in ((.05, c - b0), (c + b0, 2 * a - .05)):
                w.rect(p, q, 45.4, 50.74, st, -.05)
                w.slab(p + .22, q - .22, 47.4, 50.3, -.05, .02, st)
            w.rect(c - b0, c + b0, 45.4, z1, st, -.05)
            w.slab(c - b0 - .02, c + b0 + .02, z1 - .16, z1, -.6, .04, st, "FT")
            w.reveal(c - b0, c + b0, z1, z2, -.05, -1.7, st, "LRBT")
            B.opening(w, (c - b0, c + b0), (z1, z2), [(c + q - .42, c + q + .42, z1 + .5, z1 + 2.9) for q in (-1.55, 0, 1.55)], st, -1.7, .3)
            for q in (-2.28, -.76, .76, 2.28):
                x, y, _ = w.P(c + q, 0, -.40)
                ionic(B, x, y, z1, z2 - z1, .235, -90 + 90 * f)
        with B.paint(raw("#1f2426"), 0):
            for q in (-1.55, 0, 1.55):
                w.rect(c + q - .42, c + q + .42, z1 + .5, z1 + 2.9, DARK(), -2.0)
        with B.paint(W_):
            w.repeat(.1, 2 * a - .1, 34 if B.fine else 14, .16, 51.72, 51.90, .04, .20, st, "FLRB" if B.fine else "F")
    with B.paint(W2_):
        B.band(sq(a), [(0, 42.36), (.05, 42.38), (.07, 42.50), (.16, 42.56), (.20, 42.66), (.20, 42.76), (0, 42.84)], st)
        B.band(sq(a), [(0, 44.50), (.06, 44.53), (.10, 44.68), (.10, 44.96), (.32, 45.02), (.52, 45.06), (.54, 45.10), (.54, 45.28), (.60, 45.34), (.64, 45.48), (.64, 45.56), (-.08, 45.72)], st)
        B.band(sq(a), [(-.05, 50.74), (-.05, 51.02), (0, 51.04), (0, 51.28), (-.03, 51.32), (-.03, 51.62), (.02, 51.68), (.04, 51.92), (.20, 51.96), (.34, 52.02), (.36, 52.22), (.42, 52.34), (.42, 52.42), (-.12, 52.56)], st)
    # blocking course with corner blocks, two steps
    with B.paint(W_):
        B.band(sq(4.9), [(0, 52.5), (0, 53.5), (.04, 53.55), (.04, 53.66), (-1.2, 53.70)], st)
        B.band(sq(3.87), [(0, 53.6), (.05, 53.62), (.05, 53.8), (0, 53.84), (0, 54.95), (.07, 55.02), (.10, 55.2), (-.4, 55.25)], st)
        B.band(sq(3.52), [(0, 55.2), (0, 55.6), (.06, 55.64), (.06, 55.72), (0, 55.76), (0, 56.45), (.07, 56.5), (.07, 56.62), (-.9, 56.66)], st)
        B.box((0, 0, 53.68), (9.8, 9.8, .06), st, faces="Z")
        for x in (-1, 1):
            for y in (-1, 1):
                B.box((x * 4.55, y * 4.55, 53.35), (.95, .95, 1.7), st, .0, "xXyYZ")
                B.box((x * 3.35, y * 3.35, 55.95), (.62, .62, 1.7), st, .0, "xXyYZ")
    for x in (-1, 1):
        for y in (-1, 1):
            ball(B, x * 4.55, y * 4.55, 54.2, .36)
            ball(B, x * 3.35, y * 3.35, 56.8, .27)
    # square stage
    h = 2.87
    R = sq(h)
    for f, w in enumerate([Wall(B, R[i], R[(i + 1) % 4]) for i in range(4)]):
        o, z1, z2 = 1.46, 57.15, 60.35
        c = h
        with B.paint(W_):
            for p, q in ((0, c - o), (c + o, 2 * h)):
                w.rect(p, q, 56.6, 60.5, st)
                w.slab(p + .30, q - .30, 57.0, 60.1, 0, .05, st)
            w.rect(c - o, c + o, 56.6, z1, st)
            w.reveal(c - o, c + o, z1, z2, 0, -1.0, st, "LRTB")
            B.opening(w, (c - o, c + o), (z1, z2), [(c - .30, c + .30, 58.3, 59.7)], st, -1.0, .2)
            w.rect(c - o, c + o, z2, 60.5, st)
            for q in (-.50, .50):
                x, y, _ = w.P(c + q, 0, -.30)
                B.lathe([(.24, 0), (.24, .06), (.185, .14), (.18, 1.2), (.155, z2 - z1 - .28), (.16, z2 - z1 - .24), (.23, z2 - z1 - .12), (.23, z2 - z1)], st, 8 if B.fine else 5, (x, y, z1))
            w.repeat(.05, 2 * h - .05, 20 if B.fine else 9, .15, 61.0, 61.16, .05, .20, st, "FLRB" if B.fine else "F")
        with B.paint(raw("#1f2426"), 0):
            w.rect(c - .3, c + .3, 58.3, 59.7, DARK(), -1.2)
        if B.fine:
            for q in (-1.15, 0, 1.15):
                x, y, _ = w.P(c + q, 0, -.12)
                ball(B, x, y, z1, .10)
    with B.paint(W2_):
        B.band(R, [(0, 60.45), (.05, 60.48), (.05, 60.62), (0, 60.65), (0, 60.92), (.05, 60.96), (.05, 61.18), (.22, 61.22), (.32, 61.26), (.33, 61.40), (.38, 61.48), (.38, 61.55), (-.9, 61.70)], st)
        B.box((0, 0, 61.60), (5.8, 5.8, .1), st, faces="Z")
    for x in (-1, 1):  # bronze urns
        for y in (-1, 1):
            with B.paint(raw("#4d4333"), 0):
                B.lathe([(.22, 0), (.22, .10), (.08, .20), (.08, .30), (.26, .52), (.30, .72), (.20, .84), (.24, .92), (.10, 1.02), (.04, 1.16), (0, 1.2)], IRON(), 12 if B.fine else 6, (x * 2.72, y * 2.72, 61.6))
    # round temple, crown of palmettes, small temple, dome
    s = 40 if B.fine else 14
    L = lambda p, k=s, m=st: B.lathe(p, m, k, (0, 0, 0))
    with B.paint(W_):
        L([(2.25, 61.6), (2.25, 61.95), (2.18, 62.0), (2.18, 62.2), (2.12, 62.26), (1.42, 62.3), (1.42, 65.45), (2.02, 65.45), (2.02, 65.72), (2.06, 65.74), (2.06, 65.92), (2.24, 66.02), (2.34, 66.10), (2.36, 66.26), (2.30, 66.34), (1.35, 66.42)])
        n = 14
        for i in range(n):
            q = 2 * math.pi * (i + .5) / n
            B.lathe([(.225, 0), (.225, .06), (.165, .14), (.135, 2.90), (.21, 3.05), (.21, 3.18)], st, 7 if B.fine else 5, (1.86 * math.cos(q), 1.86 * math.sin(q), 62.28))
        if B.fine:
            for i in range(28):
                q = 360 * i / 28
                with B.put(2.24 * math.cos(math.radians(q)), 2.24 * math.sin(math.radians(q)), q + 90, 66.28):
                    w = Wall(B, (0, 0), (1, 0))
                    k = [(-.15, 0), (.15, 0), (.17, .16), (.11, .30), (.13, .44), (0, .58), (-.13, .44), (-.11, .30), (-.17, .16)]
                    solid(B, w, Polygon(k), -.05, .05, st, st)
                    with B.put(0, 0, 180):
                        shape(B, w, k, st, .05)
        else:
            L([(2.26, 66.3), (2.26, 66.72)], 14)
            L([(2.18, 66.72), (2.18, 66.3)], 14)
        L([(1.42, 66.4), (1.42, 66.72), (.52, 66.74), (.52, 69.0), (1.20, 69.0), (1.20, 69.24), (1.32, 69.34), (1.46, 69.44), (1.48, 69.58), (1.42, 69.66), (1.15, 69.72)], 32 if B.fine else 12)
        for i in range(10):
            q = 2 * math.pi * (i + .5) / 10
            B.lathe([(.15, 0), (.115, .10), (.095, 2.08), (.15, 2.18), (.15, 2.28)], st, 6 if B.fine else 4, (1.10 * math.cos(q), 1.10 * math.sin(q), 66.72))
    with B.paint(raw("#5e4c38"), 0):
        BR = plain("ferry_bronze", "#ffffff", .5, .35)
        L([(1.24, 69.70), (1.26, 69.86), (1.18, 69.92), (1.17, 70.1)] + [(1.17 * math.cos(q), 70.1 + 1.5 * math.sin(q)) for q in np.linspace(.12, 1.40, 7 if B.fine else 3)] + [(.20, 71.62), (.26, 71.72), (.24, 71.9), (.10, 72.0), (.06, 72.2)], 24 if B.fine else 10, BR)
        if B.fine:
            for i in range(8):
                q = 45 * i
                with B.put(1.10 * math.cos(math.radians(q)), 1.10 * math.sin(math.radians(q)), q + 90, 70.62):
                    w = Tilt(Wall(B, (0, 0), (1, 0)), 0, 0, 0)
                    rim(B, w, arc(0, 0, .27, 0, 360, 14)[:-1], [(.05, -.05), (.05, .10), (-.05, .10), (-.08, -.12)], BR, True)
                    with B.paint(raw("#15110d"), 0):
                        shape(B, w, arc(0, 0, .25, 0, 360, 12)[:-1], DARK(), .03)
    with B.paint(raw("#d9d9d5"), 0):
        B.cyl((0, 0, 72.1), (0, 0, 79.75), .085, .04, IRON(), 8 if B.fine else 4)
        B.sphere((0, 0, 79.85), .13, IRON(), 8 if B.fine else 5, 6 if B.fine else 3)
    banner(B, 0, 0, 79.55, 3.7, 2.2, "us", 99)                  # the flag on the clock tower
    with B.paint(raw("#87827a"), 0):  # where it comes out of the roof
        B.band(sq(a), [(.18, 13.5), (.18, 16.1), (.0, 16.2)], M.roof)


POLES = ((-96.6, 17.5, 14, 23.4), (-70, 17.5, 14, 23.4), (-48.6, 17.5, 14, 23.4), (-26.4, 17.5, 14, 23.4), (27, 17.5, 14, 23.4), (52.8, 17.5, 14, 23.4),
         (74.5, 17.5, 14, 23.4), (96.5, 17.5, 14, 23.4), (-17.5, 26.2, 14.2, 24.6), (17.3, 26.2, 14.2, 24.6))
RED, WHITE, BLUE, GOLD = raw("#a3202c"), raw("#e9e6dc"), raw("#1f2c5c"), raw("#c9a23a")


def banner(B, x, y, z, L, H, kind, seed):
    """a flag flying from the pole at (x, y) its top at z, out towards the bay (+Y) on the westerly, rippling; both faces drawn"""
    n, m = (10, 13) if kind == "us" else (8, 4)
    r = random.Random(seed)
    ph, amp = r.uniform(0, 6.3), .16 * L / 2.4
    ang = math.radians(r.uniform(70, 110))                   # where the wind blows it, round about +Y
    P = lambda i, j: (x + math.cos(ang) * L * i / n - math.sin(ang) * amp * math.sin(ph + 7.0 * i / n) * (i / n),
                      y + math.sin(ang) * L * i / n + math.cos(ang) * amp * math.sin(ph + 7.0 * i / n) * (i / n),
                      z - H * j / m - .25 * (i / n) ** 2)
    for i in range(n):
        for j in range(m):
            if kind == "us":
                c = BLUE if (i < n * .4 and j < 7) else (RED if j % 2 == 0 else WHITE)
            elif kind == "state":
                c = RED if j == m - 1 else (raw("#6b4a2b") if 2 <= i <= 4 and j in (1, 2) else WHITE)
            elif kind == "city":
                c = GOLD if j in (0, m - 1) else (RED if 3 <= i <= 4 and j in (1, 2) else WHITE)
            else:
                c = BLUE if j < 2 else WHITE
            q = [P(i, j + 1), P(i + 1, j + 1), P(i + 1, j), P(i, j)]
            with B.paint(c, .02):
                B.raw(q, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], FLAG())


def poles(B):
    with B.paint(raw("#d9d9d5"), 0):
        for u, v, z0, z1 in POLES:
            B.cyl((u - AX, -v, z0), (u - AX, -v, z1), .07, .04, IRON(), 7 if B.fine else 4)
            B.sphere((u - AX, -v, z1 + .06), .09, IRON(), 6, 4)
    kinds = ("city", "state", "port", "us", "us", "port", "state", "city", "us", "us")
    for k, (u, v, z0, z1) in enumerate(POLES):
        banner(B, u - AX, -v, z1 - .15, 2.4 if v > 20 else 1.9, 1.45 if v > 20 else 1.15, kinds[k], k)


CONC = lambda: plain("ferry_platform", "#b3b1aa", .85, 0)
TACT = lambda: plain("ferry_tactile", "#d6ae38", .7, 0)
ROOFM = lambda: plain("ferry_shelter_roof", "#8a9092", .35, .9)
WOOD = lambda: plain("ferry_bench_wood", "#7b5c3f", .72, 0)
BOLL = lambda: plain("ferry_bollard", "#26292a", .45, .6)
PYLON = lambda: plain("ferry_pylon_glow", "#cdd6dc", .3, 0, "#e4eef7", 2.2)
TUBE = lambda: plain("ferry_shelter_lamp_glow", "#e6e8ea", .3, 0, "#f3f5ff", 4.0)
# the two F line platforms in the middle of the Embarcadero, from the outlines in the map: x0, x1, y_back, y_track, ground (model z)
PLATFORMS = ((17.2, 41.1, -68.5, -65.8, .80), (-41.1, -18.0, -54.3, -57.2, .47))
SHELTERS = ((29.2, 9.0), (-29.6, 9.0))           # middle and length of each shelter
FRONT_G = .30                                     # the plaza along the front


def platform(B, x0, x1, yb, yt, g, sx, sl):
    """a raised concrete platform (35 cm) with a yellow tactile band on the track side, a ramp at the city end, a rail along the road side
    and a steel and glass shelter: posts at the back, a roof cantilevered over the waiting people, glass panes behind them, a bench, a map pylon"""
    top, q = g + .35, 1 if yt > yb else -1         # q: from the back towards the track
    lo, hi = min(yb, yt), max(yb, yt)
    with B.paint(raw("#a8a59e"), .05):
        B.box(((x0 + x1) / 2, (lo + hi) / 2, (top + g - .5) / 2), (x1 - x0, hi - lo, top - g + .5), CONC(), .02)
        rl = 6.0                                    # ramp down to the crossing at the west end (x1 is the far end on A, x0 on B)
        xe = x1 if sx > 0 else x0
        d = 1 if sx > 0 else -1
        B.raw([(xe, lo, top), (xe, hi, top), (xe + d * rl, hi, g - .02), (xe + d * rl, lo, g - .02)][::d], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], CONC())
        for y in (lo, hi):
            B.raw([(xe, y, top), (xe + d * rl, y, g - .02), (xe + d * rl, y, g - .5), (xe, y, g - .5)][::(d if y == hi else -d)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], CONC())
    with B.paint((1, 1, 1), .03):
        B.box(((x0 + x1) / 2, yt - q * .33, top + .004), (x1 - x0 - .1, .6, .012), TACT())
    with B.paint(raw("#c8ccce"), .02):
        B.box(((x0 + x1) / 2, yt - q * .03, top - .03), (x1 - x0, .06, .07), STEEL())          # steel nosing
    # rail along the road side
    seg = 6 if B.fine else 4
    with B.paint(raw("#9aa0a3"), .02):
        yr = yb + q * .12
        n = int((x1 - x0) / 2.0)
        for i in range(n + 1):
            x = x0 + .1 + (x1 - x0 - .2) * i / n
            B.cyl((x, yr, top), (x, yr, top + 1.07), .025, None, STEEL(), seg)
        for h in (1.07, .55):
            B.cyl((x0 + .1, yr, top + h), (x1 - .1, yr, top + h), .022 if h < 1 else .03, None, STEEL(), seg)
    # the shelter
    a, b = sx - sl / 2, sx + sl / 2
    yp = yb + q * .35
    n = 4
    with B.paint(raw("#6d7375"), .02):
        for i in range(n + 1):
            x = a + sl * i / n
            B.box((x, yp, top + 1.42), (.12, .12, 2.84), ROOFM(), .01)
            B.box((x, yp + q * .9, top + 2.86), (.08, 1.9, .14), ROOFM(), .01, taper=1.0)    # arm out to the track
    with B.paint(raw("#7d8486"), .02):
        y0, y1 = yp - q * .25, yp + q * 2.05
        B.box((sx, (y0 + y1) / 2, top + 2.98), (sl + .5, abs(y1 - y0), .1), ROOFM(), .015)
    with B.paint((1, 1, 1), 0):
        B.box((sx, yp + q * 1.0, top + 2.915), (sl * .8, .1, .03), TUBE(), 0, faces="z")         # the strip light under the roof
    with B.paint(raw("#cfd6d6"), 0):
        for i in range(n):
            x = a + sl * (i + .5) / n
            B.box((x, yp, top + 1.25), (sl / n - .16, .016, 2.1), SHELTER_GLASS(), 0, faces="yY")
    with B.paint(raw("#5e6365"), .02):
        for i in range(n):
            x = a + sl * (i + .5) / n
            B.box((x, yp, top + .22), (sl / n - .14, .04, .06), ROOFM())                      # bottom rail of the panes
    # bench along the glass, slats on two steel legs
    with B.paint((1, 1, 1), .12):
        for k in range(4):
            B.box((sx - .3, yp + q * (.32 + k * .1), top + .45), (sl * .55, .08, .04), WOOD(), .008)
    with B.paint(raw("#55595b"), .02):
        for x in (sx - .3 - sl * .25, sx - .3, sx - .3 + sl * .25):
            B.box((x, yp + q * .47, top + .22), (.06, .42, .44), ROOFM())
    # map and arrival pylon at the end of the shelter: a lit panel each side, no names on it
    xp = b + .8
    with B.paint(raw("#3d4245"), .02):
        B.box((xp, yp + q * .5, top + 1.3), (.24, .7, 2.6), ROOFM(), .02)
    with B.paint((1, 1, 1), 0):
        for e in (-1, 1):
            B.box((xp + e * .125, yp + q * .5, top + 1.45), (.01, .56, 1.4), PYLON(), 0, faces="xX")
    return top


def bollard(B, x, y, g):
    seg = 10 if B.fine else 6
    with B.paint(raw("#2a2d2e"), .04):
        B.cyl((x, y, g - .3), (x, y, g + .82), .11, .1, BOLL(), seg)
        B.cyl((x, y, g + .82), (x, y, g + .9), .1, .06, BOLL(), seg, cap1=True)
        B.cyl((x, y, g + .66), (x, y, g + .72), .118, None, BOLL(), seg)


def bench(B, x, y, g, ang):
    with B.put(x, y, ang, g):
        with B.paint(raw("#8f8c86"), .05):
            for e in (-.75, .75):
                B.box((e, 0, .2), (.16, .5, .4), M.granite, .02)
        with B.paint((1, 1, 1), .12):
            for k in range(5):
                B.box((0, -.2 + k * .1, .44), (1.9, .08, .045), WOOD(), .008)


def plaza(B):
    """the street side: the F line platforms with their shelters, a row of bollards along the kerb, benches before the arcade (the palms of the
    Embarcadero are drawn by the trees, the market tents by the items)"""
    for (x0, x1, yb, yt, g), (sx, sl) in zip(PLATFORMS, SHELTERS):
        platform(B, x0, x1, yb, yt, g, 1 if sx > 0 else -1, sl)
    for i in range(-46, 47):
        x = i * 1.52 + AX
        if abs(x - AX) < 8.0:                          # the crossing on the axis of Market Street
            continue
        bollard(B, x, -26.2, FRONT_G)
    for x in (-60, -45, -30, 30, 45, 60):
        bench(B, x + AX, -21.4, FRONT_G - .05, 0)


def build(B):
    n = len(B.f)

    def note(k):
        nonlocal n
        log(k, sum(len(f) - 2 for f in B.f[n:]))
        n = len(B.f)
    with B.put(AX, 0):
        for left in (0, 1):
            with B.put(flip=bool(left)):
                wing(B, left)
                note("wing")
                portico(B)
                note("portico")
                end(B)
                note("end")
        middle(B)
        quay(B)
        note("quay")
        roofs(B)
        sign(B)
        poles(B)
        note("roofs")
        with B.put(0, -TV):
            tower(B)
            R = rect_ring(-TA, -TA, TA, TA)
            for i in range(4):
                hands(B, Wall(B, R[i], R[(i + 1) % 4]), TA, CZ, *((10 + 9 / 60, 9) if B.still else (0, 0)))
            note("tower")
    plaza(B)
    note("plaza")


def far(B):
    F = far_mat()
    for txt, a, b in (("PORT OF", 31.0, 13.9), ("SAN FRANCISCO", -13.6, -48.0)):       # red at night from the bay and the bridge; from the city one sees their dark backs, too small to keep
        w = Wall(B, (a - AX, 4.6), (b - AX, 4.6))
        letters(B, w, txt, 0, 20.0, 2.25, -.002, .002, SIGN(), SIGN(), width=w.L, stroke=.17, back=False)
    with B.put(AX, 0):
        X = R1
        w = Wall(B, (-X, -VF), (X, -VF))
        B.band([(-X, -VF), (X, -VF)], [(0, -.3), (0, 4.9), (.4, 5.2), (.4, 5.4), (0, 5.6), (0, 13.1), (.9, 13.7), (1.0, 14.6), (-.4, 15.28), (-.9, 13.95)], F, closed=False)
        p = [(-RP - .15, -VF), (-RP - .15, -VP - .8), (RP + .15, -VP - .8), (RP + .15, -VF)]
        B.band(p, [(0, 12.2), (0, 13.5), (1.0, 14.0), (1.0, 14.68), (0, 14.9), (0, 16.7), (-.7, 16.7), (-.7, 14.2)], F, closed=False)
        q = [(-RP, -VF), (-RP, -VP), (RP, -VP), (RP, -VF)]
        B.band(q, [(0, -.3), (0, 12.25)], F, closed=False)
        B.flat([[(-RP, -VP - .8), (RP, -VP - .8), (RP, -VF), (-RP, -VF)]], 12.2, F, up=False)
        B.flat([[(-RP, -VP - .1), (RP, -VP - .1), (RP, -VF), (-RP, -VF)]], 14.2, F)
        for u in PAIR:
            for s in (-1, 1):
                B.box((s * u, -VP - .52, 6.2), (2.4, .92, 12.4), F, faces="xXy")
        for s, f in ((1, False), (-1, True)):
            with B.put(flip=f):
                e = Wall(B, (X, -VF), (X, -VB))
                for u0, u1, eave, ap, zt, d in ((0, 8.95, 15.5, 4.5, 15.5, 0), (8.95, 23.55, 16.75, 16.25, 19.2, .35), (23.55, 37.65, 14.1, 30.65, 17.0, .08), (37.65, e.L, 14.2, 42.65, 15.85, .35)):
                    shape(B, e, [(u0, -.3), (u1, -.3), (u1, eave), (ap, zt + .001), (u0, eave)], F, d)
        b = Wall(B, (X, -VB), (-X, -VB))
        b.rect(0, b.L, 9.2, 14.2, F)
        b.slab(0, b.L, 5.0, 9.1, 0, 3.05, F, "FLRTB")
        b.rect(0, b.L, -.3, 5.0, F, 2.0)
        roofs(B, F)
        with B.put(0, -TV):
            sq = lambda h: rect_ring(-h, -h, h, h)
            B.band(sq(TA), [(0, 13.5), (0, 44.5), (.6, 45.1), (.6, 45.5), (-.05, 45.7), (-.05, 51.8), (.4, 52.2), (.4, 52.4), (-.2, 52.6), (-.2, 53.7)], F)
            B.flat([sq(4.9)], 53.7, F)
            B.band(sq(3.8), [(0, 53.7), (0, 55.2), (-.3, 55.2), (-.3, 56.6)], F)
            B.flat([sq(3.5)], 56.6, F)
            B.band(sq(2.87), [(0, 56.6), (0, 61.0), (.36, 61.3), (.36, 61.6)], F)
            B.flat([sq(3.2)], 61.6, F)
            B.lathe([(2.2, 61.6), (1.95, 62.3), (1.95, 65.5), (2.35, 66.1), (2.3, 66.7), (1.3, 66.7), (1.05, 66.8), (1.05, 69.0), (1.45, 69.4), (1.45, 69.65), (1.2, 69.75), (1.05, 70.8), (.6, 71.5), (0, 72.0)], F, 9, (0, 0, 0))
            B.cyl((0, 0, 72), (0, 0, 79.9), .09, .06, F, 3)


def clock_faces():
    """middle of each dial and the direction to the right for who looks at it, in the frame of the game's model"""
    out = []
    for nx, ny in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        x, y, rx, ry = AX + nx * TA, -TV + ny * TA, -ny, nx
        out.append([round(v, 4) for v in (-x, CZ, -y, -rx, -ry)])
    return out


def night():
    """warm light: a lamp at the foot of every pier, wide ones before the long front, four sides of the tower lit from the roof, small ones on its steps"""
    L, W = [], "#ffd9a6"
    P = [AX + q * (P0 + P1 * i) for q in (-1, 1) for i in range(NB + 1)]
    for x in P:
        L.append(dict(at=(x, -VF - 1.75, .8), to=(x, -VF - .3, 13.4), cd=6500, cone=50, blend=1.0, size=.12, color=W))
    for q in (-1, 1):
        for b in PAIR:
            L.append(dict(at=(AX + q * b, -VP - 2.4, .8), to=(AX + q * b, -VP - .5, 14.5), cd=10500, cone=52, blend=1.0, size=.12, color=W))
    for x in (-88, -54, -20, 20, 54, 88):
        L.append(dict(at=(x, -46, 5), to=(x, -20, 9), cd=20000, cone=100, blend=1.0, size=.4, color="#ffe2ba"))
    for x in (-80, -40, 0, 40, 80):  # quay
        L.append(dict(at=(x, 50, 6), to=(x, 29, 9), cd=14000, cone=100, blend=1.0, size=.4, color="#ffe2ba"))
    for a in (0, 90, 180, 270):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        p = lambda x, y, z: (AX + x * c - y * s, -TV + x * s + y * c, z)
        far_ = 13 if a else 14
        for q in (-1, 1):
            L.append(dict(at=p(q * 6, -far_, 17.5), to=p(q * 1.5, -5, 32), cd=27000, cone=96, blend=1.0, size=.3, color=W))
            L.append(dict(at=p(q * 2.2, -5.05, 45.95), to=p(q * 2.0, -4.6, 53), cd=1000, cone=100, blend=1.0, size=.1, color=W))
            L.append(dict(at=p(q * 2.0, -4.55, 53.9), to=p(q * 1.6, -2.9, 60), cd=1700, cone=100, blend=1.0, size=.1, color=W))
        L.append(dict(at=p(0, -2.9, 61.9), to=p(0, -1.7, 66), cd=900, cone=110, blend=1.0, size=.1, color=W))
        L.append(dict(at=p(0, -2.05, 66.9), to=p(0, -1.0, 71), cd=620, cone=110, blend=1.0, size=.1, color=W))
    for (x0, x1, yb, yt, g), (sx, sl) in zip(PLATFORMS, SHELTERS):   # cool light under the shelters' roofs
        q = 1 if yt > yb else -1
        for x in (sx - sl / 4, sx + sl / 4):
            L.append(dict(at=(x, yb + q * 1.2, g + .35 + 2.88), to=(x, yb + q * 1.4, g), cd=700, cone=120, blend=1.0, size=.15, color="#f2f4ff"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 14, .55) * (1.0 if p["n"][1] < -.7 else .5 if p["n"][1] > .7 else .8)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=1.2, repairs=.8, blocks=(1.35, .62, .045), q=62))
V = [(0, 8, 230, (0, 0, 24), 46), (22, 5, 85, (0, -20, 28), 62), (170, 14, 230, (0, 0, 20), 46)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((14, -86, 1.7), (3, -24, 18), 74, 0), ((-6, -31.0, 1.7), (-10.5, -24, 5.4), 82, 0), ((52, -30, 1.7), (43, -18.6, 5.6), 80, 0), ((0, -74, 34), (0, -14, 45), 52, 0), ((130, 62, 9), (92, 8, 8), 60, 0),
        ((14, -86, 1.7), (3, -24, 18), 74, 1), ((40, 90, 30), (0, 0, 16), 74, 0), ((46.0, -21.8, 1.7), (44.1, -18.2, 1.9), 74, 0), ((0, -40, 60), (0, -14, 62), 34, 0), ((-34, -60, 1.7), (-12, -24, 9), 66, 0),
        ((30, 95, 4), (4, 0, 22), 60, 1), ((-2, -34, 1.7), (-4, -24, 7), 84, 1), ((52, -84, 2.4), (24, -62, 2.2), 70, 0), ((-6, -160, 1.7), (0, -14, 24), 44, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["lattice", "glass", "shop", "upper", "arcade", "pier", "great", "entry", "girder", "pair", "column", "clock", "ionic", "quay", "wedges", "corinthian", "rim", "band", "repeat", "lathe", "window", "cornice", "letters", "end", "roofs", "sign"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        CM.still = True
        ob = built(S, build, ao=not flag("fast"), fine=not flag("mid"), wear=dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, "ferry_building", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(AX - R1, -VF), (AX - RP, -VF), (AX - RP, -VP - 1), (AX + RP, -VP - 1), (AX + RP, -VF), (AX + R1, -VF), (AX + R1, 32), (AX - R1, 32)], extrude=2.0, reach=4.5, far_size=1024, size=(900, 700), mid=80, to=420, extra=dict(clock=dict(faces=clock_faces(), hands=BOTH)), wear=dict(**WEAR, floods=dict(night(), size=1024)))
