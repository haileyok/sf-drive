"""Blender, CPU: the opaque skin behind the glass of the hand-made towers from their fifth floor up, and the lit floors on it.

From the street nobody looks into an office or a flat that high, so there the rooms give way to one closed skin 0.3 m behind the glass: painted as
a room looks through tinted glass, its depth dark and its ceiling pale over the head of the window. Far off (tools/lumps.ts drops frames and
panes first) the skin is what keeps the tower whole.

Its floors burn by the rule of BUILDINGS (houses.ts officeLight): on most floors from the morning till between half past five and half past seven,
on some (the cleaners, the whole floor round) or on one side (a late team) till ten or later, so that at nine some 15 to 35 % of a tower's floors
burn, in whole runs. Only these late floors are lit on the skin (as BUILDINGS' strips far off): what shines is kept by the engine's far shapes
apart from the rest and must stay few triangles. Neutral white (3700 or 4300 K as BUILDINGS' strips), one floor in ten warm; one late floor in seven
dim. Lit, the room's depth shines 38 cd/m2 and the band of the ceiling 80 (a room of 40 to 90). Each floor and side is one quad of each kind of
material per side of the skin, the hours in its word (flag timed). Flats (kind "home") lit late in the evening burn on the hours of whoever lives
behind each stretch of window, warm and dimmer; plant floors stay dark."""
import math

import landmarks_engine as LE
from lm_hours import home, late_home, office
from lm_hours import emit as glow

CD = {"office": (38, 80), "home": (14, 26)}               # a lit room: (its depth, the ceiling's band over the head of the window), cd/m2
DIM = .3
TINT = ((.065, .068, .072), (.30, .30, .29))               # by day: the depth of the room, the ceiling's band
FLAT = 11.0                                                # metres of window to a flat
GAP = .3                                                   # the skin behind the glass


def mats(kind, kelvin, dim):
    """the two materials of a lit floor (depth, ceiling's band); white, the tint makes the day's colour"""
    out = []
    for part, cd in zip(("depth", "head"), CD[kind]):
        out.append(LE.emat(f"lme_skin_{kind}_{part}_{kelvin}{'_dim' if dim else ''}", "#ffffff", .9, 0, flags=["timed"], emit=glow(cd * (DIM if dim else 1), kelvin)))
    return out


def dark():
    return LE.emat("lme_skin", "#ffffff", .9, 0)


def ccw(ring):
    a = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1] for i in range(len(ring)))
    return list(ring) if a > 0 else list(ring)[::-1]


def inset_edges(ring, ds):
    """`ring` (counter-clockwise) with each side i (from point i to i + 1) moved in by ds[i]; corners where the offset sides meet"""
    n = len(ring)
    lines = []
    for i in range(n):
        (x0, y0), (x1, y1) = ring[i], ring[(i + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0) or 1e-9
        nx, ny = -(y1 - y0) / L, (x1 - x0) / L                     # inward for a counter-clockwise ring
        lines.append(((x0 + nx * ds[i], y0 + ny * ds[i]), ((x1 - x0) / L, (y1 - y0) / L)))
    out = []
    for i in range(n):
        (p, u), (q, v) = lines[i - 1], lines[i]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-6:                                        # the two sides run on in one line
            out.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) if abs(ds[i - 1] - ds[i]) > 1e-6 else q)
            continue
        t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den
        out.append((p[0] + u[0] * t, p[1] + u[1] * t))
    return out


def _same(a, b):
    return len(a) == len(b) and all(abs(p[0] - q[0]) < .02 and abs(p[1] - q[1]) < .02 for p, q in zip(a, b))


def skin(B, key, floors, kind="office"):
    """floors from the lowest up: (z0, zh, z1, ring_at, kind or None, number or None) with z0 the bottom of the floor's skin, zh the head of
    its windows, z1 its top, ring_at(z) the skin's line at height z (any orientation, the same number of points over the floor), the number
    the floor's for its hours (two pieces of one floor share it; None: its place in the list). A cap closes the skin under the first floor and
    over the last, and wherever the line steps between two floors."""
    D = dark()
    count = 0
    for at, (z0, zh, z1, ring_at, k, *num) in enumerate(floors):
        k = k or kind
        fl = num[0] if num and num[0] is not None else at
        zm = min(max(z0 + .3, zh - .45), z1 - .05)
        R = [ccw(ring_at(z)) for z in (z0, zm, z1)]
        n = len(R[0])
        side_lit = {}
        for i in range(n):
            j = (i + 1) % n
            a, b = R[0][i], R[0][j]
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L < .02:
                continue
            # the side's facing in quarters: 0 south (-y), 1 east, 2 north, 3 west (as BUILDINGS counts them, any fixed count does)
            nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
            side = int(round(math.atan2(nx, -ny) / (math.pi / 2))) % 4
            parts = max(1, round(L / FLAT)) if k == "home" else 1
            for p in range(parts):
                t0, t1 = p / parts, (p + 1) / parts
                if k == "office":
                    kel, h, dim, late = side_lit.setdefault(side, office(key, fl, side))
                    M = mats("office", kel, dim) if late else (D, D)
                    h = h if late else None
                elif k == "home":
                    h = home(key, fl, (i, p))
                    h = h if late_home(h) else None
                    M = mats("home", 2700, False) if h else (D, D)
                else:
                    h, M = None, (D, D)
                B.word = LE.word(h) if h else 0
                for band, (lo, hi) in enumerate(((0, 1), (1, 2))):
                    za, zb = (z0, zm, z1)[lo], (z0, zm, z1)[hi]
                    A0, A1 = R[lo][i], R[lo][j]
                    C0, C1 = R[hi][i], R[hi][j]
                    lerp = lambda u, v, t: (u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t)
                    P = [(*lerp(A0, A1, t0), za), (*lerp(A0, A1, t1), za), (*lerp(C0, C1, t1), zb), (*lerp(C0, C1, t0), zb)]
                    with B.paint(TINT[band], .02 if band == 0 else 0):
                        LE.quad(B, P, M[band])
                    count += 2
                B.word = 0
        below = floors[at - 1] if at else None
        above = floors[at + 1] if at + 1 < len(floors) else None
        with B.paint(TINT[0], 0):
            if below is None or not _same(ccw(below[3](below[2])), R[0]) or below[2] < z0 - .02:
                B.flat([R[0]], z0, D, up=False)
            if above is None or not _same(ccw(above[3](above[0])), R[2]) or above[0] > z1 + .02:
                B.flat([R[2]], z1, D)
    return count
