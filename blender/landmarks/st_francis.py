"""Hotel St. Francis on Union Square, 1904 to 1913: three wings of grey-brown sandstone before two courts, coursed from the pavement to the frieze, a green copper cornice with a crest.

  tools/b.sh st_francis.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Walls, courts and all levels from the lidar of 2023; window axes and ornament measured on a straight-on photograph (0.107 m to a pixel)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from ferry_building import shop
from flood_building import flag_

S = Site("st_francis", 629.39, 1056.25, 80.5, 21.0, "lidar 2023, photographs; front = Powell Street", lots=(538, 2872, 4395))
XL, XR, YF, YR = -41.5, 42.0, -33.4, -33.15
A = lambda: M.ashlar
PAL = [col(h, .58) for h in ("#857d6b", "#7d7666", "#8c826c", "#78715f", "#8f8875", "#837964")]        # Colusa sandstone, each block its own
ST, ST2, ST3 = col("#857c69", .58), col("#8e8672", .60), col("#756d5c", .56)
PLAIN_ = col("#7f7866", .62)
GRAN = raw("#8d8a83")
PINK = raw("#a3887a")
FRAME = raw("#2b2623")
RED, RED2 = raw("#661720"), raw("#521219")
CU, CU2, CU3 = raw("#51604b"), raw("#2f3a2f"), raw("#665c3a")       # copper: green, in shade, with rust running over it
CREAM = raw("#d6cba6")
GOLD = raw("#8a683c")
IRONB = raw("#26241f")
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
COPPER = lambda: plain("lm_patina", "#ffffff", .46, .15)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
BRASS = lambda: plain("grace_brass", "#ffffff", .35, .8)
GLOBE = lambda: plain("st_francis_lamp_glow", "#ece8dc", .3, 0, "#ffe0b0", 7.0)
COLUMN = lambda: polished("lm_polish_column", .16)
HALL = Lobby("st_francis_rooms_windows", (10.2, 6.6, 12), ("hotel",), .62, .7)
RM = Rooms(29, .36, .8)
SILLS = (16.3, 19.7, 23.65, 27.6, 31.6, 35.6, 39.6)
HW, HH = .71, 2.02
C = .444                                # a course
B0, B1, B2, B3, TOP = 11.95, 15.95, 43.75, 50.9, 53.4       # tops of the belts, foot of the cornice


LOW = 1.1            # everything that stands on the pavement goes so far below it


def pave(x, y):
    """pavement at the foot of the walls"""
    if y < -30:
        return float(np.interp(x, [-42, -34, -26, -18, -9, 0, 8, 16, 24, 32, 41], [.47, .71, 1.15, 1.67, 2.2, 2.7, 3.16, 3.6, 4.1, 4.6, 5.1]))
    return float(np.interp(y, [-34, 32], [.44, 2.26])) if x < 0 else float(np.interp(y, [-34, 35], [5.1, 6.3]))


def at(w, u):
    p = w.P(u, 0)
    return pave(p[0], p[1])


# ------------------------------------------------------------------ stone

def courses(B, w, u0, u1, z0, z1, holes=(), h=C, d=0.0, gap=.045, deep=.045, long=2.7, high=None, fill=False):
    """sunk joints between the courses; between two windows the stones of a course have one tone; high: joints of one face, for what nobody comes near"""
    n = max(1, round((z1 - z0) / h))
    full = B.fine and not (z0 > 9 if high is None else high)        # from below nobody sees the upper edge of a stone
    if not B.fine:
        n = max(1, round(n / 2))
    H, c, P, m = (z1 - z0) / n, gap / 2, w.P, A()
    t, v = B.tint, B.vary
    B.vary = 0
    for i in range(n):
        a, b = z0 + H * i, z0 + H * (i + 1)
        runs, x = [], u0
        for q in holes:                         # what is left of a course over and under a window
            if q[2] < b - .04 and q[3] > a + .04 and q[2] > z0:
                B.tint = PAL[i % len(PAL)]
                if q[2] > a + .15:
                    w.rect(q[0], q[1], a, q[2], m, d)
                if (fill or len(q) > 4) and q[3] < b - .01:
                    w.rect(q[0], q[1], q[3], b, m, d)
        for q in sorted((q[0], q[1]) for q in holes if q[2] < b - .04 and q[3] > a + .04):
            if q[0] > x + 1e-3:
                runs.append((x, q[0]))
            x = max(x, q[1])
        if u1 > x + 1e-3:
            runs.append((x, u1))
        for p, q in runs:
            k = max(1, round((q - p) / (long if full else long * 1.7))) if B.fine and z0 < 26 else 1
            o = .5 * (i % 2) if k > 1 else 0
            e = [p] + [p + (q - p) * (j - o) / k for j in range(1, k + (1 if o else 0))] + [q]
            for s, r in zip(e, e[1:]):
                f = B.rng.uniform(.93, 1.05)
                B.tint = tuple(z * f for z in B.rng.choice(PAL))
                hi = b - c if full else b
                w.rect(s, r, a + c, hi, m, d)
                uv = [(s, 0), (r, 0), (r, .05), (s, .05)]
                B.raw([P(s, a, d - deep), P(r, a, d - deep), P(r, a + c, d), P(s, a + c, d)], [[0, 1, 2, 3]], [uv], m)
                if full:
                    B.raw([P(s, hi, d), P(r, hi, d), P(r, b, d - deep), P(s, b, d - deep)], [[0, 1, 2, 3]], [uv], m)
    B.tint, B.vary = t, v


def quoins(B, w, u, s, z0, z1, d=0.0):
    """corner stones that stand out, long and short, from u to the right (s = 1) or to the left"""
    n = max(1, round((z1 - z0) / C))
    H = (z1 - z0) / n
    st = 1 if B.fine else 2
    for i in range(0, n, st):
        L = 1.55 if (i // st) % 2 else 1.18
        a, b = (u - .07, u + L) if s > 0 else (u - L, u + .07)
        z = z0 + H * i
        with B.paint(B.rng.choice(PAL), .05):
            w.slab(a, b, z + .05, z + H * st - .05, d - .04, d + .07, A(), "FB" + ("R" if s > 0 else "L") + ("T" if B.fine and z < 9 else ""))


def poly(B, w, q, d0, d1, mat=None, under=False):
    """a flat stone of the outline q, from d0 out to d1, with its sides"""
    m = mat or A()
    B.raw([w.P(x, z, d1) for x, z in q], [list(range(len(q)))], [q], m)
    for (x0, y0), (x1, y1) in zip(q, q[1:] + q[:1]):
        if not B.fine and under:
            continue
        if (B.fine and not under) or (y1 == y0 and x1 > x0):
            B.raw([w.P(x0, y0, d1), w.P(x0, y0, d0), w.P(x1, y1, d0), w.P(x1, y1, d1)], [[0, 1, 2, 3]], [[(0, x0 + y0), (.06, x0 + y0), (.06, x1 + y1), (0, x1 + y1)]], m)


def fan(B, w, c, z, hw=HW, d=0.0, key=True, high=False):
    """flat arch over a window: a keystone with a sunk panel, a wedge on each side"""
    e, f = hw + .03, hw + .46
    if high or not B.fine:
        with B.paint(ST, .05):
            poly(B, w, [(c - e, z), (c + e, z), (c + f, z + .72), (c - f, z + .72)], d - .02, d + .05, under=True)
    else:
        for s in (-1, 1):
            q = [(c + s * .20, z), (c + s * e, z), (c + s * f, z + .72), (c + s * .29, z + .72)]
            with B.paint(ST, .07):
                poly(B, w, q if s > 0 else q[::-1], d - .03, d + .055)
    if key:
        with B.paint(ST2, .05):
            poly(B, w, [(c - .18, z - .05), (c + .18, z - .05), (c + .27, z + .80), (c - .27, z + .80)], d, d + .11, under=high or not B.fine)
            if B.fine and not high:
                with B.paint(ST3):
                    poly(B, w, [(c - .10, z + .05), (c + .10, z + .05), (c + .17, z + .70), (c - .17, z + .70)], d + .11, d + .13)


def window(B, w, c, z, h=HH, hw=HW, d=0.0, high=False, top=True, sill=True, lit=None):
    """stone reveal, dark frame: one light above, two below, a curtain behind them"""
    with B.paint(ST3, .04):
        w.reveal(c - hw, c + hw, z, z + h, d, d - .34, A())
        if sill:
            w.slab(c - hw - .13, c + hw + .13, z - .17, z, d - .02, d + .11, A(), "F" if not B.fine else "FB" if high else "FLRTB")
    f = B.fine
    B.fine = f and not high
    B.window(w, c - hw, c + hw, z, z + h, d - .34, RM(lit, w=.92), TIN(), FRAME, ((.5, 0, .64),), (.64,), .075, .07, None, .05)
    B.fine = f
    if top:
        fan(B, w, c, z + h, hw, d, True, high)


def console(B, w, c, z, d=0.0, W=.46, H=.95):
    """a scrolled keystone"""
    with B.paint(ST2, .04):
        if B.fine:
            B.carve(w, "console", c, z, W, d, 1.25, height=H, mat=M.relief)
        else:
            w.slab(c - W / 2, c + W / 2, z, z + H, d, d + .2, A(), "FLRB")


# ------------------------------------------------------------------ the storeys above the base

def shaft(B, w, us, u0, u1, d=0.0, narrow=(), q0=True, q1=True, z0=B1, floor=None):
    """seven storeys of windows on the axes us, between two belts"""
    W = lambda c: .5 if c in narrow else HW
    inner = abs(w.a.y + 16.8) < .1 or abs(w.b.y + 16.8) < .1          # in the courts nobody comes near
    lo = z0 if floor is None else floor
    H = [(c - W(c), c + W(c), z, z + HH) for c in us for z in SILLS if z > lo]
    for a, b in ((max(z0, lo), 27.0), (27.0, B2 - .55)):
        courses(B, w, u0, u1, a, b, H, d=d, high=True)
    for c in us:
        for z in SILLS:
            if z > lo:
                window(B, w, c, z, hw=W(c), d=d, high=z > (12 if inner else 18))
    if q0:
        quoins(B, w, u0, 1, B1 + .1, B2 - .55, d)
    if q1:
        quoins(B, w, u1, -1, B1 + .1, B2 - .55, d)


def crown(B, w, us, u0, u1, kind, d=0.0, narrow=(), q0=True, q1=True):
    """the two storeys over the upper belt, the frieze and its windows. kind A: a balcony on brackets, the windows in tall sunk fields"""
    W = lambda c: .5 if c in narrow else HW
    z0, z1, zl = B2, B3 - .7, 47.15
    za, ha, hb = 43.95, 1.85, 1.9
    a = A()
    H = [(c - W(c), c + W(c), z, z + h) for c in us for z, h in ((za, ha), (zl, hb))]
    courses(B, w, u0, u1, z0 - .02, z1, H, h=C if kind != "A" else .88, d=d, high=True, fill=True)
    for c in us:
        window(B, w, c, za, ha, W(c), d, True, kind != "A", kind != "A")
        window(B, w, c, zl, hb, W(c), d, True, False)
        if kind == "A":
            with B.paint(ST2, .04):
                for s in (-1, 1):
                    u = c + s * (W(c) + .24)
                    w.slab(u - .14, u + .14, z0 + .1, z1 - .25, d, d + .09, a, "FLR")
                    w.slab(u - .19, u + .19, z1 - .25, z1, d, d + .14, a, "FLRB")
                rim(B, w, [(c - .55, za + ha + .3), (c + .55, za + ha + .3), (c + .55, zl - .3), (c - .55, zl - .3)], [(0, d), (.03, d + .05), (.10, d + .05), (.12, d)] if B.fine else [(0, d + .03), (.12, d + .03)], a, True)
        else:
            with B.paint(ST2, .04):
                w.slab(c - .21, c + .21, zl + hb - .02, z1 + .02, d, d + .26, a, "FLRB")
                if B.fine:
                    w.slab(c - .15, c + .15, zl + hb + .10, zl + hb + .42, d + .26, d + .34, a, "FLRTB")
    if q0:
        quoins(B, w, u0, 1, z0, z1, d)
    if q1:
        quoins(B, w, u1, -1, z0, z1, d)
    # frieze: windows between strips of leaves, wreaths in square panels
    zf, zt, hf = B3, TOP - .2, 1.72
    with B.paint(ST, .03):
        B.opening(w, (u0, u1), (zf - .05, TOP), [(c - W(c), c + W(c), zf + .08, zf + .08 + hf) for c in us], a, d, .32)
    e = [u0 + .1, *[(p + q) / 2 for p, q in zip(us, us[1:])], u1 - .1]
    for c in us:
        window(B, w, c, zf + .08, hf, W(c), d, True, False, False)
        with B.paint(ST2, .05):
            for s in (-1, 1):
                u = c + s * (W(c) + .22)
                w.slab(u - .16, u + .16, zf, zt, d, d + .05, a, "FLR" if B.fine else "F")
                if B.fine:
                    for i in range(7):          # a string of leaves
                        z = zf + .12 + i * .30
                        B.raw([w.P(u - .10, z, d + .05), w.P(u, z - .04, d + .13), w.P(u + .10, z, d + .05), w.P(u, z + .25, d + .06)], [[0, 1, 3], [1, 2, 3]], [[(0, 0), (.1, 0), (.1, .2)], [(.1, 0), (.2, 0), (.1, .2)]], a)
    mids = [(u0 + .12, us[0] - W(us[0]) - .42)] + [(p + W(p) + .42, q - W(q) - .42) for p, q in zip(us, us[1:])] + [(us[-1] + W(us[-1]) + .42, u1 - .12)]
    for p, q in mids:
        if q - p < .55:
            continue
        n = max(1, round((q - p) / 2.2))
        for i in range(n):
            s = (q - p) / n
            c, hw = p + s * (i + .5), min(.86, s / 2 - .05)
            with B.paint(ST2, .04):
                q_ = [(c - hw, zf + .12), (c + hw, zf + .12), (c + hw, zf + .12 + min(1.72, 2 * hw + .3)), (c - hw, zf + .12 + min(1.72, 2 * hw + .3))]
                rim(B, w, q_, [(0, d), (.02, d + .06), (.12, d + .06), (.15, d)] if B.fine else [(0, d + .04), (.13, d + .04)], a, True)
                if hw > .6:
                    zc = (q_[0][1] + q_[2][1]) / 2
                    rim(B, w, arc(c, zc, .30, 0, 360, 9 if B.fine else 6)[:-1], [(-.10, d + .02), (0, d + .13), (.10, d + .02)] if B.fine else [(-.09, d + .07), (.09, d + .07)], a, True)
                B.plate(w, "festoon", c, zt - .52, min(2.0, 2 * hw + .1), d + .07, .52, False, M.relief)
    if kind == "A":
        balcony(B, w, us[0] - 1.35, us[-1] + 1.35, us, d)


def balcony(B, w, u0, u1, us, d=0.0):
    a = A()
    z, D = B2 - .12, 1.02
    with B.paint(ST2, .03):
        w.slab(u0, u1, z - .22, z, d, d + D, a, "FLRTB")
        w.slab(u0 + .04, u1 - .04, z - .34, z - .22, d, d + D - .1, a, "FLRB")
        for c in [v for u in us for v in (u - 1.05, u, u + 1.05)]:
            f, B.fine = B.fine, False
            bracket(B, w, c, z - 1.45, z - .34, .34, a, .82)
            B.fine = f
    m = IRON()
    e = d + D - .08
    with B.paint(GOLD, .04):
        for zz, t in ((z + .10, .05), (z + 1.02, .06), (z + .86, .03)):
            w.slab(u0 + .06, u1 - .06, zz, zz + t, e - .05, e, m, "FTB" if B.fine else "F")
        for u, s in ((u0 + .06, -1), (u1 - .06, 1)):
            q = Wall(B, w.P(u, 0, d)[:2], w.P(u, 0, e)[:2]) if s < 0 else Wall(B, w.P(u, 0, e)[:2], w.P(u, 0, d)[:2])
            q.slab(0, q.L, z + 1.02, z + 1.08, -.05, 0, m, "FTB")
            for i in range(5):
                q.slab(q.L * (i + .5) / 5 - .015, q.L * (i + .5) / 5 + .015, z + .1, z + 1.02, -.02, 0, m, "F")
        n = round((u1 - u0) / (.16 if B.fine else .42))
        for i in range(n + 1):
            u = u0 + .06 + (u1 - u0 - .12) * i / n
            big = i % 10 == 0
            t = .035 if big else (.012 if B.fine else .03)
            w.slab(u - t, u + t, z, z + (1.16 if big else 1.02), e - .05 if big else e - .035, e, m, "FLR" if B.fine else "F")
            if B.fine and not big:
                w.rect(u - .035, u + .035, z + .42, z + .58, m, e + .004)


# ------------------------------------------------------------------ walls: a, b, axes, narrow axes, sections (kind, u0, u1), what they stand on

AX = [3.5, 7.55, 11.6]
PU = [(XL, 16.6), (XL, YF), (-26.4, YF), (-26.4, -16.8), (-15.4, -16.8), (-15.4, YF), (.2, YF), (.2, -16.8), (10, -16.8), (10, YF), (24.8, YF), (24.8, YR), (XR, YR), (XR, 8.2)]
SIDE = [3.0, 6.9, 10.8, 14.4]           # of the courts, from the front


def tower(B):
    P = PU
    W = [Wall(B, p, q) for p, q in zip(P, P[1:])]
    G, L, c1a, c1b, c1c, Mi, c2a, c2b, c2c, R1, J, R2, Po = W
    F = [
        (L, AX, 0, L.L, "A", (), 1, 1, None), (Mi, [3.75, 7.8, 11.85], 0, Mi.L, "A", (), 1, 1, None),
        (R1, [3.35, 7.2, 11.05], 0, R1.L, "A", (), 1, 1, None), (R2, [3.3, 6.6, 9.9, 13.2], 0, R2.L, "B", (), 0, 1, None),
        (G, [u for u in (3.5, 7.55, 11.6)], 0, 15.1, "A", (), 1, 1, None), (G, [17.6, 21.3, 25.0, 28.7, 32.4], 15.1, 34.9, "B", (), 0, 0, None), (G, [38.4, 42.45, 46.5], 34.9, 50, "A", (), 1, 1, None),
        (Po, [3.4, 6.9, 10.4], 0, 13.1, "B", (), 1, 0, None), (Po, [16.6, 20.65, 24.7], 13.1, 28.2, "A", (), 1, 1, None), (Po, [31.2, 34.7, 38.2], 28.2, Po.L, "B", (), 0, 1, None)]
    for w in (c1a, c1c, c2a, c2c):
        us = SIDE if w in (c1a, c2a) else [w.L - u for u in SIDE]
        F.append((w, sorted(us), 0, w.L, "B", (), w in (c1a, c2a), w in (c1c, c2c), 12))
    F += [(c1b, [1.35, 4.1, 6.9, 9.65], 0, c1b.L, "B", (1.35, 9.65), 0, 0, 12), (c2b, [1.2, 3.65, 6.15, 8.6], 0, c2b.L, "B", (1.2, 8.6), 0, 0, 12)]
    for w, us, a, b, k, nar, q0, q1, fl in F:
        shaft(B, w, us, a, b, 0, nar, q0, q1)
        crown(B, w, us, a, b, k, 0, nar, q0, q1)
        zone(B, w, us, a, b, nar, fl, q0, q1)
    for w in (J,):
        with B.paint(ST):
            w.rect(0, w.L, .5, 57.9, A())
    # belts
    m = A()
    with B.paint(ST2, .03):
        f = B.fine
        B.band(P, [(0, 15.2), (.05, 15.25), (.05, 15.42), (.14, 15.46), (.14, 15.64), (.30, 15.72), (.34, 15.88), (.30, 15.95), (0, 16.04)] if f else [(0, 15.25), (.14, 15.5), (.34, 15.88), (0, 16.04)], m, closed=False)
        B.band(P, [(0, 43.16), (.05, 43.2), (.08, 43.42), (.28, 43.52), (.32, 43.66), (0, 43.78)] if f else [(0, 43.16), (.32, 43.6), (0, 43.78)], m, closed=False)
        B.band(P, [(0, 50.15), (.06, 50.2), (.10, 50.42), (.46, 50.52), (.52, 50.72), (.46, 50.78), (0, 50.92)] if f else [(0, 50.15), (.12, 50.42), (.52, 50.72), (0, 50.92)], m, closed=False)
        if f:
            for w in (L, Mi, R1, R2, G, Po):
                n = round(w.L / .30)
                w.repeat(.05, w.L - .05, n, .16, 15.47, 15.63, .13, .22, m, "FLRB")
    cornice(B, P, W)
    # the wall behind the cornice
    with B.paint(PLAIN_, .02):
        B.band(P, [(-.25, 56.0), (-.25, 57.8), (-.17, 57.84), (-.17, 57.98), (-.6, 57.98), (-.6, 57.2)], M.stucco, closed=False)


def cornice(B, P, W):
    m = COPPER()
    f = B.fine
    with B.paint(CU2, .05):
        B.band(P, [(0, 53.35), (.12, 53.42), (.12, 53.62), (.24, 53.66), (.24, 53.98), (.36, 54.04), (.36, 54.62), (1.36, 54.70), (1.36, 55.0)] if f else [(0, 53.35), (.24, 53.7), (.36, 54.3), (1.36, 54.70), (1.36, 55.0)], m, closed=False)
    with B.paint(CU, .05):
        B.band(P, [(1.36, 55.0), (1.46, 55.06), (1.46, 55.18), (1.40, 55.22), (1.40, 55.98), (1.52, 56.06), (1.52, 56.18), (1.30, 56.2), (.2, 56.05), (-.25, 56.05)] if f else [(1.36, 55.0), (1.42, 55.2), (1.46, 56.14), (.2, 56.05), (-.25, 56.05)], m, closed=False)
    for k, w in enumerate(W):
        if w.L < 1:
            continue
        inner = k in (2, 3, 4, 6, 7, 8)
        # the band follows the corners: in a court it is shorter, at an outer corner longer
        o0 = -1.40 if k in (1, 5, 9, 11, 12) else 1.40 if k in (3, 7) else (1.4 if k in (4, 8) else -1.4 if k in (2, 6) else 0)
        o1 = 1.40 if k in (0, 1, 5, 11) else -1.40 if k in (3, 7, 2, 6) else 1.4 if k in (4, 8) else 0
        a, b = o0, w.L + o1
        if b - a < 2:
            continue
        n = max(1, round((b - a) / 2.05))
        s = (b - a) / n
        for i in range(n):
            with B.paint(tuple(v / .75 for v in (CU3 if B.rng.random() < .3 else CU)), .14):
                B.plate(w, "cs_frieze", a + s * (i + .5), 55.24, s, 1.405, .72, i % 2 == 1, M.relief)
            c = a + s * (i + .5)
            if f or i % 1 == 0:
                q = [(-.24, 0), (-.30, .22), (-.18, .40), (-.20, .56), (0, .74), (.20, .56), (.18, .40), (.30, .22), (.24, 0)] if f else [(-.27, 0), (-.20, .5), (0, .74), (.20, .5), (.27, 0)]
                with B.paint(CU, .1):
                    if f:
                        solid(B, w, Polygon([(c + x, 56.16 + y) for x, y in q]), 1.28, 1.42, m, m)
                        B.sphere(w.P(c, 56.44, 1.43), .13, m, 5, 3)
                    else:
                        poly_(B, w, [(c + x, 56.16 + y) for x, y in q], 1.36, m)
        n = max(1, round((w.L + (0 if not inner else -.8)) / .92))
        with B.paint(CU2, .08):
            for i in range(n):
                c = w.L * (i + .5) / n
                w.slab(c - .17, c + .17, 54.12, 54.68, .34, 1.22, m, "FLRB")
            if f:
                w.repeat(.1, w.L - .1, round(w.L / .46), .26, 53.68, 53.95, .24, .33, m, "FB")


def poly_(B, w, q, d, m):
    B.raw([w.P(x, z, d) for x, z in q], [list(range(len(q)))], [q], m)
    B.raw([w.P(x, z, d - .02) for x, z in q[::-1]], [list(range(len(q)))], [q[::-1]], m)


# ------------------------------------------------------------------ base

ZS, RA = 7.9, 1.35                      # springing and radius of the big arches
SIGNS = iter(())


def zone(B, w, us, u0, u1, narrow, floor, q0, q1):
    """the storey between base and belt; in the courts it stands on the terrace"""
    W = lambda c: .5 if c in narrow else HW
    z0 = floor - .1 if floor else B0 - .05
    H = [(c - W(c), c + W(c), 12.4, 14.6) for c in us]
    courses(B, w, u0, u1, z0, 15.25, H, fill=not floor)
    for c in us:
        window(B, w, c, 12.4, 2.2, W(c), 0, bool(floor), True)
        if not floor:
            console(B, w, c, 14.5, .10, .44, .92) if w.n.y < -.7 else None
            with B.paint(ST2, .04):
                for s in (-1, 1):
                    u = c + s * (W(c) + .20)
                    w.slab(u - .13, u + .13, 12.25, 14.62, 0, .07, A(), "FLR")
    if q0:
        quoins(B, w, u0, 1, z0 + .1, 15.2)
    if q1:
        quoins(B, w, u1, -1, z0 + .1, 15.2)


def dome(B, w, c, z, R, k=.80):
    """red awning over an arch, a quarter of a ball with its seams"""
    m = CLOTH()
    n, h = (12, 4) if B.fine else (8, 3)
    P = lambda i, j: w.P(c - R * math.cos(math.pi * i / n) * math.cos(math.pi / 2 * j / h), z + R * .98 * math.sin(math.pi / 2 * j / h), .04 + R * k * math.sin(math.pi * i / n) * math.cos(math.pi / 2 * j / h))
    for i in range(n):
        with B.paint(RED if i % 2 else tuple(v * .93 for v in RED), .03):
            for j in range(h):
                q = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                B.raw(q if j < h - 1 else q[:3], [[0, 1, 2, 3][: 4 if j < h - 1 else 3]], [[(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)][: 4 if j < h - 1 else 3]], m)
            a, b = P(i, 0), P(i + 1, 0)
            B.raw([(a[0], a[1], z - .30), (b[0], b[1], z - .30), b, a], [[0, 1, 2, 3]], [[(i, 0), (i + 1, 0), (i + 1, .3), (i, .3)]], m)
        if B.fine:
            with B.paint(CREAM, 0):
                g = lambda p: (p[0] + w.n.x * .004, p[1] + w.n.y * .004)
                B.raw([(*g(a), z - .28), (*g(b), z - .28), (*g(b), z - .255), (*g(a), z - .255)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, .1), (0, .1)]], m)
    if B.fine:
        with B.paint(RED2, 0):
            for i in range(0, n + 1, 2):
                q = [P(i, j) for j in range(h)] + [w.P(c, z + R * .98, .05)]
                k0 = Vector(w.P(c, z, .04))
                o = Vector((-w.n.y, w.n.x, 0)) * .010
                for a_, b_ in zip(q, q[1:]):
                    a_, b_ = (Vector(v) + (Vector(v) - k0).normalized() * .016 for v in (a_, b_))
                    B.raw([a_ - o, a_ + o, b_ + o, b_ - o], [[0, 1, 2, 3]], [[(0, 0), (.03, 0), (.03, .3), (0, .3)]], m)


def awning(B, w, u0, u1, z, sign=None, out=1.15, rise=.85):
    """straight red awning; a name on its valance"""
    m = CLOTH()
    P = w.P
    with B.paint(RED, .03):
        n = max(1, round((u1 - u0) / .9)) if B.fine else 1
        for i in range(n):
            a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
            with B.paint(RED if i % 2 else tuple(v * .94 for v in RED), .02):
                B.raw([P(a, z, out), P(b, z, out), P(b, z + rise, .04), P(a, z + rise, .04)], [[0, 1, 2, 3]], [[(a, 0), (b, 0), (b, 1.3), (a, 1.3)]], m)
        for u, s in ((u0, 1), (u1, -1)):
            B.raw([P(u, z, .04), P(u, z, out), P(u, z + rise, .04)][::s], [[0, 1, 2]], [[(0, 0), (1, 0), (0, 1)][::s]], m)
            w.reveal(u0, u1, z - .28, z, out, .04, m, "")
            B.raw([P(u, z - .28, .04), P(u, z - .28, out), P(u, z, out), P(u, z, .04)][::s], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, .3), (0, .3)][::s]], m)
        w.rect(u0, u1, z - .28, z, m, out)
    if sign and B.fine:
        t = min((u1 - u0) * .8, .20 * len(sign))
        with B.paint(CREAM, 0):
            letters(B, w, sign, (u0 + u1) / 2 - t / 2, z - .235, .17, out + .004, out + .008, m, m, width=t, back=False, serif=True)
    if B.fine:
        with B.paint(raw("#8a8a86"), 0):
            for u in (u0 + .05, u1 - .05):
                B.cyl(P(u, z - .1, .02), P(u, z - .02, out - .02), .014, .014, IRON(), 5)


def arch_bay(B, w, c, two, name):
    """a big round opening: voussoirs, a scrolled keystone, a red awning, the shop below; two: a second awning and a storey between"""
    a, z = A(), at(w, c)
    r = RA
    zb = z + .55
    n = 13 if B.fine else 7
    with B.paint(ST2, .06):
        B.wedges(w, c, r, ZS, .92, n, a, .0, .055, .055, 1.0, .07) if B.fine else rim(B, w, arc(c, ZS, r, 0, 180, 8), [(0, 0), (0, .05), (-.92, .05), (-.92, 0)], a)
    D = -.55
    with B.paint(ST3, .03):
        w.reveal(c - r, c + r, z - LOW, ZS, 0, D, a, "LR")
        q = arc(c, ZS, r, 0, 180, 10 if B.fine else 6)
        for (xa, ya), (xb, yb) in zip(q, q[1:]):
            B.raw([w.P(xb, yb, .055), w.P(xb, yb, D), w.P(xa, ya, D), w.P(xa, ya, .055)], [[0, 1, 2, 3]], [[(0, xb), (.6, xb), (.6, xa), (0, xa)]], a)
    console(B, w, c, ZS + r - .12, .05, .60, 1.30)
    if B.fine:
        w.glazing(q[::-1], c - r, c + r, ZS - .02, ZS, ZS + r, (rooms_mat(), RM(.7)), D)
    with B.paint(raw("#4a474299"[:7]), 0):
        w.slab(c - r, c + r, z - LOW, zb, D - .02, D + .2, M.granite, "FT")
    st = Store((w.L, c), c, z, name)
    if two:
        zt = z + 3.55
        shop(B, w, c, r - .02, zb, zt, D, st, 0, tint=FRAME)
        with B.paint(RED2, 0):
            w.slab(c - r, c + r, zt, zt + .55, D, D + .10, TIN(), "FTB")
        with B.paint(FRAME, 0):
            w.slab(c - r, c + r, ZS - .1, ZS + .02, D, D + .12, TIN(), "FTB")
        B.window(w, c - r + .02, c + r - .02, zt + .55, ZS - .1, D, Rooms(int(abs(c * 9)) + 1, .9, -2)(w=1.0, top=.0, bottom=.9), TIN(), FRAME, (.5,), (), .08, .08, None, .05)
        awning(B, w, c - r - .12, c + r + .12, zt + .05, name, .95, .62)
    else:
        zt = ZS - 1.15
        shop(B, w, c, r - .02, zb, zt, D, st, 0, tint=FRAME)
        with B.paint(RED2, .02):
            w.slab(c - r, c + r, zt, ZS + .02, D - .02, D + .06, TIN(), "FB")
            for i in range(3 if B.fine else 0):
                u = c - r + 2 * r * (i + .5) / 3
                rim(B, w, [(u - .36, zt + .16), (u + .36, zt + .16), (u + .36, ZS - .18), (u - .36, ZS - .18)], [(0, D + .06), (.02, D + .09), (.07, D + .09), (.09, D + .06)], TIN(), True)
    dome(B, w, c, ZS - .12, r + .13)


def bay_rect(B, w, u0, u1, name=None, door=False, top=8.35):
    """a wide opening with a straight lintel: a shop, or a door"""
    a, c = A(), (u0 + u1) / 2
    z = at(w, c)
    D = -.55
    with B.paint(ST3, .03):
        w.reveal(u0, u1, z - LOW, top, 0, D, a, "LRT")
        if B.fine:
            rim(B, w, [(u0, z + 1.0), (u0, top), (u1, top), (u1, z + 1.0)], [(0, 0), (0, .05), (-.10, .08), (-.22, .08), (-.26, 0)], a)
    zb = z + (.04 if door else .55)
    with B.paint(raw("#4a4742"), 0):
        w.slab(u0, u1, z - LOW, zb, D - .02, D + .2 if not door else D + .02, M.granite, "FT")
        if door:
            B.raw([w.P(u0, zb, .02), w.P(u1, zb, .02), w.P(u1, zb, D), w.P(u0, zb, D)], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, .5), (u0, .5)]], M.granite)
            w.rect(u0, u1, z - LOW, zb, M.granite, .02)
    zt = top - 1.0
    shop(B, w, c, (u1 - u0) / 2 - .02, zb, zt, D, Store((w.L, c, 1), c, z, name), 1 if door else 0, tint=FRAME)
    with B.paint(FRAME if door else RED2, 0):
        w.slab(u0, u1, zt, top, D, D + .1, TIN(), "FB")
    if not door:
        awning(B, w, u0 - .1, u1 + .1, zt - .05, name)


def ground(B, w, u0, u1, arches, rects, two, names):
    """the rustic wall of the ground floor between its openings; it follows the pavement"""
    zlo = min(at(w, 0), at(w, w.L)) - LOW     # the courses run through the whole front
    zt = 10.35
    r, ro = RA, RA + .55
    H = []
    n = round((zt - zlo) / .62)
    h = (zt - zlo) / n
    H += [(a, b, 0, t, True) for a, b, t in rects]
    for c in arches:
        H.append((c - r, c + r, 0, ZS - .02))
        z = zlo
        while z < zt:   # round the arch every course ends under the wedges
            y = z - ZS
            if 0 <= y < r:
                x = min(math.sqrt(ro * ro - y * y), math.sqrt(max(0, 4.84 - (y + h) ** 2)))
                H.append((c - x, c + x, z + .05, z + h - .05))
            elif y < 0 < y + h:
                H.append((c - r, c + r, z + .05, z + h - .05))
            z += h
    courses(B, w, u0, u1, zlo, zt, H, .62, gap=.085, deep=.07, long=1.9, high=False)
    for i, c in enumerate(arches):
        arch_bay(B, w, c, two, names[i % len(names)])
    # plinth of granite, level from opening to opening
    e = sorted([(c - r, c + r) for c in arches] + [(a, b) for a, b, _ in rects])
    e = [u0] + [v for q in e for v in q] + [u1]
    with B.paint(GRAN, .04):
        for a, b in zip(e[::2], e[1::2]):
            k = max(1, round((b - a) / 2.2)) if B.fine else 1
            for i in range(k):
                p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k
                z = at(w, (p + q) / 2)
                w.slab(p, q, zlo, z + .92, -.05, .10, M.granite, "FLRT")
                if B.fine:
                    w.slab(p, q, zlo, z + .30, .10, .16, M.granite, "FLRT")


def entablature(B):
    """the cornice of the base runs across the courts, too"""
    P = [(XL, 16.6), (XL, YF), (24.8, YF), (24.8, YR), (XR, YR), (XR, 8.2)]
    a = A()
    f = B.fine
    with B.paint(ST2, .03):
        B.band(P, [(0, 10.3), (.04, 10.3), (.04, 10.56), (.09, 10.58), (.09, 10.72), (.02, 10.75), (.02, 11.0), (.08, 11.03), (.16, 11.16), (.16, 11.44), (.92, 11.48), (.92, 11.68), (1.0, 11.74), (1.04, 11.88), (.98, 11.93), (0, 12.0)] if f
               else [(0, 10.3), (.07, 10.6), (.02, 11.0), (.16, 11.2), (.16, 11.44), (.92, 11.48), (1.04, 11.88), (0, 12.0)], a, closed=False)
    for w in (Wall(B, P[1], P[2]), Wall(B, P[3], P[4]), Wall(B, P[0], P[1]), Wall(B, P[4], P[5])):
        n = round(w.L / .74)
        front = w.n.y < -.7
        for i in range(n):
            c = w.L * (i + .5) / n
            with B.paint(ST2, .06):
                w.slab(c - .22, c + .22, 11.2, 11.46, .15, .82, a, "FLRB")
                if f and front:
                    w.slab(c - .16, c + .16, 11.12, 11.2, .22, .74, a, "FLRB")
                if f:
                    w.slab(c - .25, c + .25, 10.44, 10.57, .04, .085, a, "FLR")
                    if front:
                        for j in range(5):
                            u = c - .2 + .1 * j
                            w.slab(u - .028, u + .028, 10.36, 10.45, .04, .085, a, "FB")
            if f and i % 5 == 2:
                with B.paint(ST3):
                    B.cyl(w.P(c, 11.79, .95), w.P(c, 11.79, 1.07), .10, .07, a, 8, False, True)


# ------------------------------------------------------------------ the porticoes in the courts

def volute(B, o, s, R, w, m):
    """a scroll of an ionic capital: middle o, s = its outward direction, the band w wide"""
    s, up, N = Vector((*s, 0)), Vector((0, 0, 1)), Vector((-s[1], s[0], 0))
    o = Vector(o)
    n = 12 if B.fine else 6
    P = []
    for i in range(n + 1):
        t = i / n
        a, q = math.pi / 2 - 2 * math.pi * 1.6 * t, R * (1 - .84 * t)
        P.append((o + s * math.cos(a) * q + up * math.sin(a) * q, .16 * R * (1 - .5 * t)))

    def face(q, way):
        n = (q[1] - q[0]).cross(q[2] - q[1])
        q = q if n.dot(way) > 0 else q[::-1]
        B.raw(q, [list(range(len(q)))], [[((v - o).dot(s), v.z - o.z) for v in q]], m)
    for (p, a), (q, b) in zip(P, P[1:]):
        ip, iq = p + (o - p).normalized() * a, q + (o - q).normalized() * b
        face([p - N * w / 2, p + N * w / 2, q + N * w / 2, q - N * w / 2], (p + q) / 2 - o)
        for sg in (1, -1):
            face([p + N * sg * w / 2, q + N * sg * w / 2, iq + N * sg * w / 2, ip + N * sg * w / 2], N * sg)
            face([ip + N * sg * w / 2, iq + N * sg * w / 2, iq + N * sg * (w / 2 - .03), ip + N * sg * (w / 2 - .03)], o - (p + q) / 2)
    for sg in (1, -1):
        face([o + s * math.cos(q) * R * .95 + up * math.sin(q) * R * .95 + N * sg * (w / 2 - .03) for q in np.linspace(0, 2 * math.pi, 13)[:-1]], N * sg)


def column(B, x, y, z0, z1, r=.47, rich=True):
    """polished granite, unfluted, on a moulded base; scrolls on the diagonals"""
    a = A()
    s = 18 if B.fine and rich else 8
    h = .62
    with B.paint(ST2, .03):
        B.box((x, y, z0 + .11), (r * 2.9, r * 2.9, .22), M.granite, faces="xXyYZ")
        B.lathe([(r * 1.38, z0 + .22), (r * 1.42, z0 + .29), (r * 1.36, z0 + .36), (r * 1.16, z0 + .40), (r * 1.13, z0 + .46), (r * 1.22, z0 + .50), (r * 1.2, z0 + .56), (r * 1.04, z0 + .60)] if B.fine else [(r * 1.4, z0 + .22), (r * 1.04, z0 + .60)], a, s, (x, y, 0))
    with B.paint(PINK, .03):
        zc = z1 - h
        B.lathe([(r * 1.03, z0 + .60), (r, z0 + .70), (r * .99, z0 + (zc - z0) * .36), (r * .92, z0 + (zc - z0) * .72), (r * .86, zc - .02)], COLUMN(), s, (x, y, 0))
    with B.paint(ST2, .03):
        rt = r * .86
        B.lathe([(rt, zc - .10), (rt + .05, zc - .06), (rt, zc), (rt * 1.24, zc + .22), (rt * 1.1, zc + .36), (rt * 1.1, zc + .46)] if B.fine else [(rt, zc - .1), (rt * 1.25, zc + .3), (rt * 1.1, zc + .46)], a, s, (x, y, 0))
        k = rt * 1.44
        n = 3 if B.fine and rich else 1
        q = []
        for i in range(4):          # the slab has hollow sides and cut corners
            p0 = Vector((math.cos(math.radians(45 + 90 * i)), math.sin(math.radians(45 + 90 * i)))) * k * 1.25
            p1 = Vector((math.cos(math.radians(135 + 90 * i)), math.sin(math.radians(135 + 90 * i)))) * k * 1.25
            nn = -(p0 + p1).normalized()
            for j in range(n + 1):
                t = .06 + .88 * j / n
                p = p0.lerp(p1, t) + nn * .13 * math.sin(math.pi * t)
                q.append((x + p.x, y + p.y))
        B.band(q, [(-.03, z1 - .16), (0, z1 - .12), (0, z1 - .06), (.03, z1)], a)
        B.flat([q[::-1]], z1 - .16, a, up=False) if False else B.raw([(px, py, z1 - .16) for px, py in q[::-1]], [list(range(len(q)))], [[(px, py) for px, py in q[::-1]]], a)
        if rich:
            for i in range(4 if B.fine else 0):
                e = (math.cos(math.radians(45 + 90 * i)), math.sin(math.radians(45 + 90 * i)))
                volute(B, (x + e[0] * k * .98, y + e[1] * k * .98, zc + .24), e, .235, .19, a)
            if B.fine:
                for i in range(4):      # a shell and a garland between two scrolls
                    e = (math.cos(math.radians(90 * i)), math.sin(math.radians(90 * i)))
                    t = (-e[1], e[0])
                    B.sphere((x + e[0] * rt * 1.18, y + e[1] * rt * 1.18, zc + .42), .10, a, 6, 3)
                    B.tube([(x + e[0] * rt * (1.24 + .1 * math.cos(v * 1.2)) + t[0] * v * rt * .72, y + e[1] * rt * (1.24 + .1 * math.cos(v * 1.2)) + t[1] * v * rt * .72, zc + .18 + .17 * v * v) for v in (-1, -.6, -.2, .2, .6, 1)], .045, a, 5)


def lantern(B, x, y, z):
    """cast iron post on the balustrade, one large globe among four small ones"""
    f = B.fine
    m = IRON()
    with B.paint(IRONB, .05):
        B.box((x, y, z + .06), (.52, .52, .12), m, faces="xXyYZ")
        B.lathe([(.26, .12), (.20, .22), (.13, .30), (.17, .38), (.24, .48), (.25, .56), (.15, .66), (.11, .72), (.17, .80), (.18, .86), (.10, .94), (.085, 1.0), (.075, 1.66), (.12, 1.72), (.20, 1.80), (.22, 1.88), (.05, 1.92)] if f
                else [(.25, .12), (.13, .32), (.24, .52), (.11, .72), (.08, 1.0), (.08, 1.66), (.22, 1.88), (.05, 1.92)], m, 8 if f else 5, (x, y, z))
        if f:
            for i in range(4):
                a = math.radians(45 + 90 * i)
                B.cyl((x + .19 * math.cos(a), y + .19 * math.sin(a), z + 1.84), (x + .24 * math.cos(a), y + .24 * math.sin(a), z + 1.93), .03, .03, m, 5)
    with B.paint((1, 1, 1), 0):
        B.sphere((x, y, z + 2.13), .215, GLOBE(), 10 if f else 6, 6 if f else 4)
        for i in range(4):
            a = math.radians(45 + 90 * i)
            B.sphere((x + .25 * math.cos(a), y + .25 * math.sin(a), z + 2.01), .115, GLOBE(), 7 if f else 4, 4 if f else 3)


COURTS = ((-26.4, -15.4, 1.78, True), (.2, 10.0, 3.35, False))
YB_ = -27.8                             # the glass wall of the lobby


def portico(B, x0, x1, zf, canopy):
    a, f = A(), B.fine
    w = Wall(B, (x0, YF), (x1, YF))
    L = w.L
    zc = 10.45
    cs = [L * (i + .5) / 4 for i in range(4)] if L < 10.5 else [1.35, 4.12, 6.88, L - 1.35]
    for c in cs:
        for d, rich in ((-.66, True), (-3.4, False)) if f else ((-.66, True),):
            p = w.P(c, 0, d)
            column(B, p[0], p[1], zf, 10.3 if rich else zc, .47 if rich else .40, rich)
    with B.paint(ST2, .03):         # underside of the beam, its back, the ceiling with ribs
        q = lambda d0, d1, z: B.raw([w.P(0, z, d1), w.P(L, z, d1), w.P(L, z, d0), w.P(0, z, d0)], [[0, 1, 2, 3]], [[(0, d1), (L, d1), (L, d0), (0, d0)]], a)
        q(0, -1.25, 10.3)
        r = Wall(B, w.P(L, 0, -1.25)[:2], w.P(0, 0, -1.25)[:2])
        r.rect(0, L, 10.3, 10.95, a)
    with B.paint(raw("#b4a98f"), .0):
        B.raw([w.P(0, 10.95, YF - YB_ if False else -(YB_ - YF)), w.P(L, 10.95, -(YB_ - YF)), w.P(L, 10.95, -1.25), w.P(0, 10.95, -1.25)], [[3, 2, 1, 0][::-1]], [[(0, 0), (L, 0), (L, 4), (0, 4)]], M.stucco)
    if f:
        with B.paint(raw("#a39678"), .02):
            for c in cs:
                B.box((x0 + c, (YF - 1.25 + YB_) / 2 + .6, 10.80), (.5, YB_ - YF - 1.25, .30), M.stucco, faces="xXz")
            for y in (YF + 3.4, YB_ - .3):
                B.box((x0 + L / 2, y, 10.80), (L, .5, .30), M.stucco, faces="yYz")
    # floor, a step where the pavement lies lower
    z0, z1 = pave(x0, YF), pave(x1, YF)
    with B.paint(raw("#9a938a"), .02):
        n = 7 if f else 1
        for i in range(n):
            for j in range(4 if f else 1):
                m_ = 4 if f else 1
                xa, xb = x0 + L * i / n, x0 + L * (i + 1) / n
                ya, yb = YF + .02 + (YB_ - YF) * j / m_, YF + .02 + (YB_ - YF) * (j + 1) / m_
                with B.paint(raw("#9a938a") if (i + j) % 2 else raw("#7f776e"), .03):
                    B.raw([(xa, ya, zf), (xb, ya, zf), (xb, yb, zf), (xa, yb, zf)], [[0, 1, 2, 3]], [[(xa, ya), (xb, ya), (xb, yb), (xa, yb)]], M.granite)
        w.rect(0, L, z0 - .5, zf, M.granite, -.02)
        if zf - z0 > .22:
            n = max(1, math.ceil((zf - z0) / .17))
            B.steps(w, 0, L, z0 - .02, zf - .17, .0, .32, max(1, n - 1), M.granite) if zf - z0 > .3 else None
    # side walls and the glass
    for u, s in ((0, 1), (L, -1)):
        k = Wall(B, (x0, YB_), (x0, YF)) if s < 0 else Wall(B, (x1, YF), (x1, YB_))
        k = Wall(B, (x0 if s > 0 else x1, YF if s > 0 else YB_), (x0 if s > 0 else x1, YB_ if s > 0 else YF))
        k = Wall(B, k.b, k.a) if (k.n.x > 0) != (s > 0) else k
        courses(B, k, 0, k.L, zf - .05, 10.95, (), .62, gap=.07, deep=.05, high=False, long=2.0)
        with B.paint(ST2, .03):     # a pier against the wall
            e = k.L - .66 if abs(k.b.y - YF) < .1 else .66
            k.slab(e - .42, e + .42, zf, 10.3, 0, .16, a, "FLR")
            k.slab(e - .50, e + .50, 9.75, 10.3, 0, .26, a, "FLRB")
            k.slab(e - .50, e + .50, zf, zf + .55, 0, .26, a, "FLRT")
    g = Wall(B, (x0, YB_), (x1, YB_))
    glass_wall(B, g, HALL, 0, L, zf, 9.9, 7, BRASS(), raw("#6d5330"), doors=(1, 3, 5) if canopy else (3,), rails=(5.6 if canopy else 6.6, 7.9), key=x0, bar=.13, deep=.2, dh=2.9)
    with B.paint(ST2, .03):
        g.rect(0, L, 9.9, 10.95, a)
    # terrace and balustrade
    with B.paint(raw("#8a8478"), .02):
        B.flat([rect_ring(x0, YF + .1, x1, -16.8)], 11.98 - .1, M.roof)
    n = 4
    zt = 11.97
    for i in range(n + 1):
        c = L * i / n
        c = min(max(c, .46), L - .46)
        with B.paint(ST2, .04):
            w.slab(c - .46, c + .46, zt, zt + 1.0, -.62, .06, a, "FLR")
            w.slab(c - .52, c + .52, zt, zt + .16, -.68, .12, a, "FLRT")
            w.slab(c - .54, c + .54, zt + 1.0, zt + 1.18, -.70, .14, a, "FLRTB")
            Wall(B, w.P(c + .46, 0, -.62)[:2], w.P(c - .46, 0, -.62)[:2]).rect(0, .92, zt, zt + 1.18, a)
            if f:
                rim(B, w, [(c - .30, zt + .28), (c + .30, zt + .28), (c + .30, zt + .88), (c - .30, zt + .88)], [(0, .06), (.02, .09), (.07, .09), (.09, .06)], a, True)
        p = w.P(c, 0, -.28)
        lantern(B, p[0], p[1], zt + 1.18)
        if i < n:
            d = L * (i + 1) / n
            d = min(d, L - .46)
            with B.paint(ST2, .04):
                if f:
                    B.balustrade(w, c + .46, d - .46, zt, 1.08, a, 6, .11, -.28, (.02, .02), 6, .34, .16)
                else:
                    w.slab(c + .46, d - .46, zt, zt + .16, -.45, -.1, a, "FT")
                    w.slab(c + .46, d - .46, zt + .92, zt + 1.08, -.45, -.1, a, "FTB")
                    for j in range(6):
                        u = c + .46 + (d - c - .92) * (j + .5) / 6
                        w.slab(u - .08, u + .08, zt + .16, zt + .92, -.36, -.2, a, "FLR")
    # hanging lamps
    if f:
        with B.paint(raw("#7a5c2c"), 0):
            for c in (cs[0] + 1.38, (cs[1] + cs[2]) / 2, cs[3] - 1.38):
                p = w.P(c, 0, -3.4 + 1.4)
                B.cyl((p[0], p[1], 8.3), (p[0], p[1], 10.95), .018, .018, BRASS(), 5)
                B.lathe([(.05, 8.3), (.20, 8.22), (.24, 8.1)], BRASS(), 8, (p[0], p[1], 0))
    with B.paint((1, 1, 1), 0):
        for c in (cs[0] + 1.38, (cs[1] + cs[2]) / 2, cs[3] - 1.38):
            p = w.P(c, 0, -2.0)
            B.sphere((p[0], p[1], 7.92), .24, GLOBE(), 10 if f else 6, 6 if f else 3)
    if canopy:
        marquee(B, w, L / 2, 7.6, z0)


def marquee(B, w, c, W, z0):
    """red cloth over the way to the curb: a hollow slope on three sides, a band with the name"""
    m = CLOTH()
    zv, D = 4.85, 3.85
    n = 5 if B.fine else 2
    P = w.P
    e = [(0, 0), (.16, .16), (.34, .36), (.54, .66), (.76, 1.10), (1, 1.72)] if B.fine else [(0, 0), (.4, .45), (1, 1.72)]        # inwards, up
    ring = lambda t, y: [(c - W / 2 + 1.5 * t, .05), (c - W / 2 + 1.5 * t, D - 2.0 * t), (c + W / 2 - 1.5 * t, D - 2.0 * t), (c + W / 2 - 1.5 * t, .05)]
    for (t0, y0), (t1, y1) in zip(e, e[1:]):
        a, b = ring(t0, y0), ring(t1, y1)
        for k in range(3):
            g = max(1, round(math.dist(a[k], a[k + 1]) / .95)) if B.fine else 1
            for i in range(g):
                f = lambda q, s: (q[k][0] + (q[k + 1][0] - q[k][0]) * s, q[k][1] + (q[k + 1][1] - q[k][1]) * s)
                p = [f(a, i / g), f(a, (i + 1) / g), f(b, (i + 1) / g), f(b, i / g)]
                with B.paint(RED if i % 2 else tuple(v * .93 for v in RED), .02):
                    B.raw([P(p[0][0], zv + .42 + y0, p[0][1]), P(p[1][0], zv + .42 + y0, p[1][1]), P(p[2][0], zv + .42 + y1, p[2][1]), P(p[3][0], zv + .42 + y1, p[3][1])], [[0, 1, 2, 3]], [[(i, y0), (i + 1, y0), (i + 1, y1), (i, y1)]], m)
    a, b = ring(1, 0), 1.72
    with B.paint(RED2, .02):        # its top, and a raised edge
        zt = zv + .42 + b
        B.raw([P(u, zt, d) for u, d in a], [[0, 1, 2, 3]], [[(u, d) for u, d in a]], m)
        for k in range(3):
            (u0, d0), (u1, d1) = a[k], a[k + 1]
            B.raw([P(u0, zt - .1, d0), P(u1, zt - .1, d1), P(u1, zt + .22, d1), P(u0, zt + .22, d0)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, .3), (0, .3)]], m)
    q = ring(0, 0)
    names = ("ST. FRANCIS",) * 3
    for k in range(3):
        r = Wall(B, P(q[k][0], 0, q[k][1])[:2], P(q[k + 1][0], 0, q[k + 1][1])[:2])
        with B.paint(raw("#cfc4a2"), .0):
            r.rect(0, r.L, zv, zv + .42, m)
        with B.paint(RED2, 0):
            r.slab(0, r.L, zv - .05, zv + .03, -.02, .03, m, "FTB")
            r.slab(0, r.L, zv + .39, zv + .46, -.02, .03, m, "FTB")
        if B.fine:
            with B.paint(raw("#1d1a18"), 0):
                for u in ([r.L / 2] if k != 1 else [r.L * .27, r.L * .73]):
                    letters(B, r, names[k], u - .98, zv + .12, .21, .004, .008, m, m, width=1.96, back=False, serif=True)
    with B.paint(raw("#c9bfa6"), 0):  # the lining, with its lamps
        B.raw([P(u, zv + .30, d) for u, d in q[::-1]], [[0, 1, 2, 3]], [[(u, d) for u, d in q[::-1]]], m)
    with B.paint((1, 1, 1), 0):
        for i in range(3):
            for j in (1.2, 2.7):
                u = c - W / 2 + W * (i + .5) / 3
                w_ = [P(u - .16, zv + .29, j + .16), P(u - .16, zv + .29, j - .16), P(u + .16, zv + .29, j - .16), P(u + .16, zv + .29, j + .16)]
                B.raw(w_, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GLOBE())
    if B.fine:
        with B.paint(raw("#8d7a4a"), 0):
            for u in (c - W / 2 + .5, c - 1.2, c + 1.2, c + W / 2 - .5):
                B.cyl(P(u, 9.6, -.1), P(u, zv + 1.0, 2.5), .016, .016, IRON(), 5)


def base(B):
    f = Wall(B, (XL, YF), (24.8, YF))
    L, M_, R1 = Wall(B, (XL, YF), (-26.4, YF)), Wall(B, (-15.4, YF), (.2, YF)), Wall(B, (10, YF), (24.8, YF))
    R2 = Wall(B, (24.8, YR), (XR, YR))
    G, P = Wall(B, (XL, 16.6), (XL, YF)), Wall(B, (XR, YR), (XR, 8.2))
    ground(B, L, 0, L.L, AX, [], True, ("WATCHES", "PERFUMES", "HATTER"))
    ground(B, M_, 0, M_.L, [3.75, 7.8, 11.85], [], True, ("LUGGAGE", "STATIONERS", "OPTICIAN"))
    ground(B, R1, 0, R1.L, [3.35, 7.2, 11.05], [], False, ("CABLE CAR CANDIES", "TOY TRAINS", "PERFUMES"))
    T = 8.35
    r2 = [(1.7, 6.3, T, "LEATHER GOODS", False), (7.6, 9.6, T, None, True), (10.9, 15.5, T, "COURT FLORIST", False)]
    ground(B, R2, 0, R2.L, [], [q[:3] for q in r2], False, ())
    g1 = [(17.0, 21.4, 7.6, "UMBRELLAS", False), (22.8, 27.2, 7.6, "RECORDS", False), (28.6, 33.0, 7.6, "UNION PENS", False)]
    ground(B, G, 0, 15.1, AX, [], True, ("HATTER", "WATCHES", "STATIONERS"))
    ground(B, G, 15.1, 34.9, [], [q[:3] for q in g1], False, ())
    ground(B, G, 34.9, 50.0, [38.4, 42.45, 46.5], [], True, ("LUGGAGE", "OPTICIAN", "PERFUMES"))
    p1 = [(1.9, 6.4, 8.8, "HATTER", False), (7.8, 11.9, 8.8, "FLORIST", False)]
    p2 = [(29.6, 33.9, 8.8, "TEA ROOM", False), (35.3, 39.6, 8.8, "UNION PENS", False)]
    ground(B, P, 0, 13.1, [], [q[:3] for q in p1], False, ())
    ground(B, P, 13.1, 28.2, [16.6, 20.65, 24.7], [], False, ("LEATHER GOODS", "WATCHES", "CAMERAS"))
    ground(B, P, 28.2, P.L, [], [q[:3] for q in p2], False, ())
    for w, s in ((R2, r2), (G, g1), (P, p1), (P, p2)):
        for u0, u1, t, name, door in s:
            bay_rect(B, w, u0, u1, name, door, t)
    for w, s in ((L, 1), (L, -1), (M_, 1), (M_, -1), (R1, 1), (R1, -1), (R2, -1), (G, 1), (G, -1), (P, 1), (P, -1)):
        u = 0 if s > 0 else w.L
        z = at(w, u) + .95
        n = round((10.3 - z) / .62)
        h = (10.3 - z) / n
        for i in range(n):
            W = 1.5 if i % 2 else 1.1
            with B.paint(B.rng.choice(PAL), .05):
                w.slab(u - .08 if s > 0 else u - W, u + W if s > 0 else u + .08, z + h * i + .05, z + h * (i + 1) - .05, -.05, .08, A(), "FTB" + ("R" if s > 0 else "L"))
    entablature(B)
    for c in COURTS:
        portico(B, *c)


# ------------------------------------------------------------------ what lies behind: plain walls, light courts, roofs

def plainwall(B, a, b, z0, z1, F=None, lo=None, tint=PLAIN_, m0=1.7, step=3.7, zz=SILLS):
    w = Wall(B, a, b)
    if F:
        return w.rect(0, w.L, z0, z1, F)
    with B.paint(tint, .03):
        w.rect(0, w.L, z0, z1, M.stucco)
    n = max(1, round((w.L - 2 * m0) / step))
    for i in range(n):
        c = m0 + (w.L - 2 * m0) * (i + .5) / n if n > 1 else w.L / 2
        for z in zz:
            if z < (lo or z0) + .4 or z + 2.3 > z1:
                continue
            w.rect(c - .72, c + .72, z, z + 1.95, rooms_mat(), .012, RM(w=.9))
            if B.fine:
                with B.paint(ST2, 0):
                    w.slab(c - .82, c + .82, z - .13, z, 0, .08, A(), "FT")
                with B.paint(FRAME, 0):
                    w.rect(c - .03, c + .03, z, z + 1.95, TIN(), .03)
                    w.rect(c - .72, c + .72, z + 1.2, z + 1.26, TIN(), .03)


ALL = (*SILLS, 43.9, 47.2, 51.0)
R0, R1_ = 57.2, 61.2
UP = [(-26.0, -4.0), (-26.0, -16.3), (23.6, -16.3), (23.6, -26.8), (40.2, -26.8), (40.2, 7.8), (24.4, 7.8), (24.4, -7.5), (19.8, -7.5), (19.8, 8.0), (1.8, 8.0), (1.8, -4.0)]


def back(B, F=None):
    m = F or M.roof
    pw = lambda a, b, z0, z1, lo=None, **k: plainwall(B, a, b, z0, z1, F, lo, **k)
    for a, b, z0, t in (((-20, 16.6), (-20, -2.5), 15.9, R0), ((-20, -2.5), (-26.4, -2.5), 15.9, R0), ((-26.4, -2.5), (-26.4, 16.6), 15.9, R0), ((-26.4, 16.6), (XL, 16.6), 20.9, R0 + .8), ((-4, 16.6), (-20, 16.6), 20.9, R0 + .8),
                        ((1.8, -2.4), (-4, -2.4), 12, R0), ((-4, -2.4), (-4, 16.6), 12, R0), ((1.8, 8.2), (1.8, -2.4), 12, R1_), ((19.8, 8.2), (1.8, 8.2), 19.4, R1_), ((24.4, 8.2), (24.4, -7.5), 15.9, R1_), ((24.4, -7.5), (19.8, -7.5), 15.9, R1_),
                        ((19.8, -7.5), (19.8, 8.2), 15.9, R1_), ((XR, 8.2), (24.4, 8.2), 19.4, R1_)):
        pw(a, b, z0, t, zz=ALL)
    G_ = raw("#7d8274")          # the storeys on the roof: painted grey-green
    for a, b in zip(UP, UP[1:]):
        pw(a, b, R0, R1_ + .5, zz=(58.0,), tint=G_, step=4.4, m0=1.2)
    P = [(XL, 16.6), (XL, YF), (-26.4, YF), (-26.4, -16.8), (-15.4, -16.8), (-15.4, YF), (.2, YF), (.2, -16.8), (10, -16.8), (10, YF), (24.8, YF), (24.8, YR), (XR, YR), (XR, 8.2), (24.4, 8.2), (24.4, -7.5), (19.8, -7.5), (19.8, 8.2), (1.8, 8.2), (1.8, -2.4), (-4, -2.4), (-4, 16.6),
         (-20, 16.6), (-20, -2.5), (-26.4, -2.5), (-26.4, 16.6)]
    with B.paint(raw("#8b867c"), 0):
        B.flat([P], R0, m)
        B.flat([UP], R1_, m)
        for x0, y0, x1, y1, z in ((-26.4, -2.5, -20, 16.6, 15.9), (-4, -2.4, 1.8, 16.6, 12.2), (19.8, -7.5, 24.4, 8.2, 15.9)):
            B.flat([rect_ring(x0, y0, x1, y1)], z, m)
        B.flat([[(XL - .2, 38.4), (XL - .2, 16.6), (-3.8, 16.6), (-3.8, 38.4)]], 21.0, m)
        B.flat([[(1.3, 8.2), (XR - .4, 8.2), (XR - .4, 35.0), (1.3, 33.0)]], 19.5, m)
    g = F or M.stucco
    with B.paint(raw("#8f8b7d"), .03):
        for x0, y0, x1, y1, z, b in ((33.0, -10, 39.4, -3, 66.8, R1_), (-8.6, -9.5, -2.4, -4.2, 65.6, R1_), (-28, -7, -20.4, -3.4, 62.9, R0), (-38, -10, -33, -2, 59.8, R0), (3.0, 9.0, 12.4, 18.2, 28.3, 19.5), (24.6, -24, 29, -18, 62.6, R1_), (-36, 6, -30, 12, 59.6, R0)):
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, (z + b) / 2), (x1 - x0, y1 - y0, z - b), g, faces="xXyYZ")
    if F:
        return
    if B.fine:
        r = random.Random(5)
        with B.paint(raw("#8f9192"), .06):
            for x0, y0, x1, y1, z, n in ((-39, -30, -30, 14, R0, 9), (-13, -30, -3, -19, R0, 4), (-17, 0, -6, 15, R0, 5), (12, -31, 22, -18, R0, 5), (5, -14, 30, 4, R1_, 10), (-38, 19, -8, 35, 21, 10), (15, 12, 38, 31, 19.5, 9)):
                for _ in range(n):
                    s = r.uniform(.7, 1.9)
                    B.box((r.uniform(x0, x1), r.uniform(y0, y1), z + s * .4), (s, s * r.uniform(.7, 1.7), s * .8), M.metal, faces="xXyYZ")
    # edges of the roofs
    with B.paint(PLAIN_, .02):
        for p, z in ((UP[:2] + UP[2:6], R1_), ([(XL - .2, 38.4), (XL - .2, 16.6)], 21.0), ([(XR - .4, 8.2), (XR - .4, 35.0)], 19.5)):
            B.band(p, [(0, z - .1), (.10, z), (.10, z + .62), (-.3, z + .66), (-.3, z)], M.stucco, closed=False)
    poles(B)


def low(B):
    """the lower houses of the hotel behind the big one, on Geary and on Post Street: the same stone, plainer"""
    a = A()
    for p, q, top, us, sills, rects in (((XL - .2, 38.4), (XL - .2, 16.55), 21.0, [2.4, 5.8, 9.2, 12.6, 16.0, 19.4], (8.5, 12.4, 16.3), [(1.2, 6.4, 6.3, "RECORDS", False), (8.2, 13.4, 6.3, "TOY TRAINS", False), (15.2, 20.4, 6.3, "LUGGAGE", False)]),
                                        ((XR - .4, 8.2), (XR - .4, 35.0), 19.5, [2.6, 6.2, 9.8, 13.4, 17.0, 20.6, 24.2], (11.6, 15.2), [(1.4, 7.0, 9.4, "STATIONERS", False), (9.0, 10.9, 9.4, None, True), (12.6, 18.0, 9.4, "HATTER", False), (19.6, 25.0, 9.4, "CAMERAS", False)])):
        w = Wall(B, p, q)
        zg = rects[0][2] + .9
        H = [(c - HW, c + HW, z, z + HH) for c in us for z in sills]
        ground_ = [(r[0], r[1], 0, r[2], True) for r in rects]
        zlo = min(at(w, 0), at(w, w.L)) - .5
        courses(B, w, 0, w.L, zlo, zg, ground_, .62, gap=.07, deep=.05, high=False)
        courses(B, w, 0, w.L, zg, top - .6, H)
        for c in us:
            for z in sills:
                window(B, w, c, z, high=z > 14)
        with B.paint(ST2, .03):
            w.slab(0, w.L, zg - .16, zg + .14, 0, .22, a, "FLRTB")
            w.slab(0, w.L, top - .75, top - .35, 0, .18, a, "FLRB")
            w.slab(0, w.L, top - .35, top + .1, 0, .42, a, "FLRTB")
            w.rect(0, w.L, top - .6, top + .5, a)
        for u0, u1, t, name, door in rects:
            bay_rect(B, w, u0, u1, name, door, t)
    with B.paint(ST3, .03):
        Wall(B, (XL - .2, 16.55), (XL + .02, 16.55)).rect(0, .22, .5, 21.5, a)
        Wall(B, (XR, 8.2), (XR - .42, 8.2)).rect(0, .42, 4.5, 20.2, a)
    pw = lambda a, b, z0, z1, **k: plainwall(B, a, b, z0, z1, **k)
    pw((-3.8, 38.4), (XL - .2, 38.4), 1.5, 21.0)
    pw((-3.8, 16.6), (-3.8, 38.4), 1.5, 21.0)
    pw((XR - .4, 35.0), (1.3, 33.0), 5.5, 19.5)
    pw((1.3, 33.0), (1.3, 8.2), 5.5, 19.5)


def poles(B, F=None):
    for x, y, h in ((-34.0, -30.4, 11.0), (-7.6, -30.4, 9.5), (17.4, -30.4, 9.5)):
        with B.paint(raw("#d2cfc6"), 0):
            B.cyl((x, y, R0), (x, y, R0 + h), .075, .045, F or TIN(), 6)
            if not F:
                B.sphere((x, y, R0 + h + .08), .11, BRASS(), 6, 4)
    if not F:
        flag_(B, (-34.0, -30.4), R0 + 8.0, R0 + 10.4)


def foot_():
    return [(XL - .4, YF), (XR, YF), (XR, 35.2), (XL - .4, 38.6)]


def build(B):
    base(B)
    if B.fine:      # the old lot was larger: paving where the ground doesn't reach the walls, outside the ground's own feet of the hotel
        classic.pave_foot(B, S.name, foot_(), keep=classic.off_feet(S))
    log("base")
    tower(B)
    log("tower")
    low(B)
    back(B)
    log("back")


def far(B):
    F = far_mat()
    B.band(PU, [(0, 11.0), (.95, 11.5), (0, 12.0), (0, 53.4), (1.4, 54.7), (1.4, 56.2), (-.25, 56.2), (-.25, 57.9), (-.7, 57.9), (-.7, 57.2)], F, closed=False)
    B.band([(XL, 16.6), (XL, YF), (24.8, YF), (XR, YR), (XR, 8.2)], [(0, .3), (0, 11.2), (.95, 11.5), (.95, 11.9), (0, 12.9), (-.6, 12.9), (-.6, 11.9)], F, closed=False)
    for x0, x1, *_ in COURTS:
        B.flat([rect_ring(x0, YF, x1, -16.8)], 11.9, F)
    back(B, F)
    for a, b, z in (((XL - .2, 38.4), (XL - .2, 16.6), 21.4), ((XR - .4, 8.2), (XR - .4, 35.0), 19.9), ((-3.8, 38.4), (XL - .2, 38.4), 21.0), ((-3.8, 16.6), (-3.8, 38.4), 21.0), ((XR - .4, 35.0), (1.3, 33.0), 19.5), ((1.3, 33.0), (1.3, 8.2), 19.5)):
        Wall(B, a, b).rect(0, math.dist(a, b), .3, z, F)
    w = Wall(B, (-26.4, YF), (-15.4, YF))
    w.slab(1.7, 9.3, 4.85, 6.6, 0, 3.0, F, "FLRTB")


# ------------------------------------------------------------------ night

def night():
    """floods on the belt at the corners, warm light in the porticoes and under the awnings"""
    L = []
    W = lambda p, q: Wall(B_, p, q)
    front = [(W((XL, YF), (-26.4, YF)), AX), (W((-15.4, YF), (.2, YF)), [3.75, 7.8, 11.85]), (W((10, YF), (24.8, YF)), [3.35, 7.2, 11.05])]
    side = [(W((XL, 16.6), (XL, YF)), [3.5, 7.55, 11.6, 38.4, 42.45, 46.5]), (W((XR, YR), (XR, 8.2)), [16.6, 20.65, 24.7])]
    for w, us in front + side:
        for u in (1.2, w.L - 1.2):
            L.append(dict(at=w.P(u, 16.3, .62), to=w.P(u, 27, .1), cd=9000, cone=56, blend=1.0, size=.08, color="#ffd49a"))
        n = max(1, round((w.L - 6) / 4.05))
        for i in range(n + 1):      # softer between the windows
            u = 3 + (w.L - 6) * i / n
            L.append(dict(at=w.P(u, 16.3, .75), to=w.P(u, 24, .1), cd=1700, cone=84, blend=1.0, size=.1, color="#ffd9a8"))
        for c in us:
            z = at(w, c)
            L.append(dict(at=w.P(c, z + 3.4, -.2), to=w.P(c, z, 1.2), area=(2.2, .25), lm=2600, color="#ffdcae"))
            L.append(dict(at=w.P(c, ZS + .55, .45), to=w.P(c, ZS - 3, .6), lm=800, size=.2, color="#ffd49a"))
    for w, r in ((W((24.8, YR), (XR, YR)), ((1.7, 6.3), (10.9, 15.5))), (side[0][0], ((17, 21.4), (22.8, 27.2), (28.6, 33))), (side[1][0], ((1.9, 6.4), (7.8, 11.9), (29.6, 33.9), (35.3, 39.6)))):
        for a, b in r:
            c = (a + b) / 2
            L.append(dict(at=w.P(c, at(w, c) + 3.6, -.2), to=w.P(c, at(w, c), 1.3), area=(3.8, .25), lm=3400, color="#ffdcae"))
    for x0, x1, zf, can in COURTS:
        for i in range(5):
            x = min(max(x0 + (x1 - x0) * i / 4, x0 + .46), x1 - .46)
            L.append(dict(at=(x, YF + .28, 15.4), to=(x, YF - 1, 10), lm=2400, size=.25, color="#ffdcae"))
        for i in range(3):
            x = x0 + (x1 - x0) * (i + .5) / 3
            L.append(dict(at=(x, YF + 2.0, 7.6), to=(x, YF + 2.0, 1), lm=4200, size=.3, color="#ffd49a"))
            L.append(dict(at=(x, YB_ - .5, 5), to=(x, YF, 3), area=(3, 2.4), lm=2600, color="#ffd9a4"))
        if can:
            L.append(dict(at=((x0 + x1) / 2, YF - 1.9, 5.0), to=((x0 + x1) / 2, YF - 1.9, 1), area=(6, 2.4), lm=5200, color="#ffd9a4"))
        w = W((x0, -16.8), (x1, -16.8))
        L.append(dict(at=w.P(w.L / 2, 12.6, 6), to=w.P(w.L / 2, 26, 0), cd=6000, cone=74, blend=1.0, size=.1, color="#ffd49a"))
    return dict(lamps=L)


B_ = None


def heed(p):
    import weather as WE
    q = (p["lo"][1] * p["v"] + p["d"] * p["n"])
    street = p["n"][1] < -.7 or p["n"][0] < -.7 and q[0] < -30 or p["n"][0] > .7 and q[0] > 30
    return WE.street(p, 12, .30) * (1.0 if street else .30)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.85, repairs=.4, q=62))
V = [(-22, 12, 150, (0, 0, 26), 46), (-50, 6, 78, (-20, -30, 20), 60), (150, 38, 190, (0, 0, 26), 46)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-46.5, -2.5, 1.7), (-41.5, 1.0, 5.6), 80, 0), ((-4, -92, 1.7), (0, -33, 27), 72, 0), ((-31.5, -37.6, 1.7), (-34.6, -33.4, 4.9), 78, 0), ((-13.5, -40.5, 1.7), (-20.5, -31, 6.2), 80, 0), ((-24, -66, 30), (-12, -33, 34), 50, 0),
        ((-4, -92, 1.7), (0, -33, 27), 72, 1), ((-13.5, -40.5, 1.7), (-20.5, -31, 6.2), 80, 1), ((90, 90, 110), (0, 0, 28), 50, 0), ((20, -37.4, 1.7), (16, -33.4, 7.0), 80, 0), ((-76, -58, 1.7), (-34, -18, 24), 74, 0), ((8, -60, 46), (17, -33, 50), 40, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    B_ = CM("night")
    if flag("count"):
        seen = counted(["courses", "quoins", "fan", "window", "console", "crown", "balcony", "cornice", "dome", "awning", "arch_bay", "bay_rect", "ground", "entablature", "column", "volute", "lantern", "portico", "marquee", "plainwall", "back", "low"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") or flag("dry") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=foot_(), extrude=2.2, reach=4.5, far_size=2048, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
