"""The San Francisco-Oakland Bay Bridge outside the core: public/data/bridge.sfm.

  python ground_bridge.py

The western spans are measured from the 2023 lidar (deck, cables, towers and their bracing, hangers: within 0.2 m); what the points don't
show (chords, plates, the lower deck) follows the drawings' round figures: a double-deck truss 20.3 m wide and 9.1 m deep, panels of 9.144 m.
The eastern span beyond Yerba Buena Island is plain: nobody in the game gets nearer than 2.5 km.

Frame of the western spans: s metres along the axis from tower W2 towards the island, a across it (positive = south side), y up.

Meshes: `steel ...` and `concrete ...` (material `bridge`, vertex colours linear, darker where little light gets to), `fine ...` (material
`bridge_fine`: the same, only drawn up close), `rope` (material
`bridge_rope`: ribbons, `dir` along them, uv = side -1/1 and radius in m), `lamp` (material `bridge_lamp`: four corners each, uv = corner,
`lamp` = radius in m and kind: 0 on the cables, 1 over the roadway, 2 red on the towers).
"""
from __future__ import annotations

import numpy as np

import sfm
from common import OUT

W2 = np.array([2652.2, 1400.7])
ANG = np.radians(39.972)
D = np.array([np.sin(ANG), np.cos(ANG)])
R = np.array([D[1], -D[0]])
MID = 1.4                                    # the axis of the deck lies this far beside the middle of the towers' outlines
PANEL = 9.144
HALF = 10.15                                 # truss planes, cables and hangers
# height of the upper roadway every 80 m from s = -680
DECK = np.array([44.9, 47.25, 49.61, 51.92, 54.28, 56.75, 59.25, 61.58, 63.55, 65.70, 68.41, 70.79, 72.66, 74.29, 75.68, 76.75, 77.54, 78.22, 78.70, 79.07,
                 79.24, 79.35, 79.42, 79.40, 79.35, 79.15, 78.75, 78.25, 77.65, 76.87, 75.72, 74.27, 72.64, 70.80, 68.64, 66.30, 63.95, 61.60, 59.33, 56.83, 54.31, 51.8])
KNOTS = -680 + 80.0 * np.arange(len(DECK))
# tower: s, top of the steel, crossings of the bracing above the deck: lowest and highest corner; the same below the deck
TOWERS = {"W2": (0.9, 144.3, (74.0, 135.5), (20.0, 54.5)), "W3": (704.9, 157.3, (87.0, 149.0), (20.0, 69.5)),
          "W5": (1462.8, 157.3, (87.0, 149.0), (20.0, 69.5)), "W6": (2167.0, 144.3, (74.0, 135.5), (20.0, 54.5))}
# cables: from s, to s, height at both ends, sag (measured at the hand ropes, which run 1.45 m above)
SPANS = [(-356.0, 0.9, 57.91, 141.91, 19.80), (0.9, 704.9, 141.27, 155.14, 71.03), (704.9, 1055.0, 154.92, 82.73, 18.88),
         (1112.0, 1462.8, 82.76, 155.08, 18.92), (1462.8, 2167.0, 155.11, 141.28, 71.06), (2167.0, 2520.0, 141.68, 58.02, 19.51)]
CORE_END = -541.5                            # from here on the core has the upper deck itself (ground_decks.py)
WEST, EAST = -614.0, 2520.0

STEEL = np.array([0.335, 0.345, 0.350])      # aluminium paint, dulled by the salt
ROAD = np.array([0.130, 0.128, 0.124])
CONCRETE = np.array([0.36, 0.345, 0.315])
WHITE = np.array([0.60, 0.61, 0.60])


def deck(s):
    """Upper roadway at s: smooth through the measured heights."""
    from scipy.interpolate import CubicSpline
    global _spline
    _spline = globals().get("_spline") or CubicSpline(KNOTS, DECK)
    return _spline(s)


def cable(k, s):
    s0, s1, y0, y1, sag = SPANS[k]
    t = (s - s0) / (s1 - s0)
    return y0 + (y1 - y0) * t - 4 * sag * t * (1 - t) - 1.45


def world(s, a, y):
    s, a, y = np.broadcast_arrays(np.asarray(s, float), np.asarray(a, float) + MID, np.asarray(y, float))
    return np.stack([W2[0] + s * D[0] + a * R[0], y, W2[1] + s * D[1] + a * R[1]], -1)


class Bag:
    """Flat faces with one normal and one colour each."""

    def __init__(self):
        self.p, self.n, self.c = [], [], []

    def quads(self, q, col):
        """q (n, 4, 3) in the world, seen from outside in turning order given by the normal below; col (3,) or (n, 3)."""
        q = np.asarray(q, float).reshape(-1, 4, 3)
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        self.p.append(q)
        self.n.append(np.repeat(n[:, None], 4, 1))
        self.c.append(np.repeat(np.broadcast_to(col, (len(q), 3))[:, None], 4, 1))

    def prism(self, a, b, col, dark=(1, 1, 1, 1), caps=True):
        """Between two rings of the same number of corners (each (k, 3)); `dark` one factor per side."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        k = len(a)
        mid = (a.mean(0) + b.mean(0)) / 2
        for i in range(k):
            j = (i + 1) % k
            self.face([a[i], a[j], b[j], b[i]], mid, np.asarray(col) * dark[i % len(dark)])
        if caps:
            for ring in (a, b):
                for i in range(1, k - 1, 2):
                    self.face([ring[0], ring[i], ring[i + 1], ring[min(i + 2, k - 1)]], mid, col)

    def face(self, q, inside, col):
        """One quad, turned away from the point `inside`."""
        q = np.asarray(q, float)
        n = np.cross(q[2] - q[0], q[3] - q[1])
        if np.dot(n, q.mean(0) - inside) < 0:
            q = q[::-1]
        self.p.append(q[None])
        n = np.cross(q[2] - q[0], q[3] - q[1])
        n = n / max(np.linalg.norm(n), 1e-9)
        self.n.append(np.repeat(n[None, None], 4, 1))
        self.c.append(np.repeat(np.asarray(col, float)[None, None], 4, 1))

    def beam(self, p, q, side, w, h, col, dark=(1, 1, 1, 1), caps=False):
        """Box from p to q; `side` is the direction of its width w, h its size across both."""
        p, q, side = (np.asarray(v, float) for v in (p, q, side))
        d = (q - p) / np.linalg.norm(q - p)
        side = side - d * np.dot(side, d)
        side /= np.linalg.norm(side)
        up = np.cross(d, side)
        up = up if up[1] >= 0 else -up
        c = [side * w / 2 * i + up * h / 2 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]   # sides: under, +, top, -
        self.prism([p + v for v in c], [q + v for v in c], col, dark, caps)

    def mesh(self, name, material="bridge"):
        p, n, c = np.concatenate(self.p).reshape(-1, 3), np.concatenate(self.n).reshape(-1, 3), np.concatenate(self.c).reshape(-1, 3)
        i = np.arange(len(p)).reshape(-1, 4)
        # front faces turn clockwise, as in all tiles
        ix = np.concatenate([i[:, [0, 1, 2]], i[:, [0, 2, 3]]])
        a, b, d = p[ix[:, 0]], p[ix[:, 1]], p[ix[:, 2]]
        flip = np.einsum("ij,ij->i", np.cross(b - a, d - a), n[ix[:, 0]]) > 0
        ix[flip] = ix[flip][:, ::-1]
        return {"name": name, "material": material, "position": p, "normal": n, "color": np.clip(c, 0, 1), "index": ix}


UP = np.array([0.0, 1.0, 0.0])
ALONG = np.array([D[0], 0, D[1]])
ACROSS = np.array([R[0], 0, R[1]])


def truss(bag, fine, s0, s1, phase):
    """Both decks and their trusses from s0 to s1; panel points at phase + n * PANEL. `fine`: what nobody can tell from a kilometre away."""
    k0, k1 = int(np.ceil((s0 - phase) / PANEL - 1e-6)), int(np.floor((s1 - phase) / PANEL + 1e-6))
    pts = [s0] + [phase + k * PANEL for k in range(k0, k1 + 1) if s0 + 0.5 < phase + k * PANEL < s1 - 0.5] + [s1]
    odd = {round(phase + k * PANEL, 3): k & 1 for k in range(k0 - 1, k1 + 2)}
    top, low = lambda s: deck(s) - 0.35, lambda s: deck(s) - 9.75
    for s, e in zip(pts, pts[1:]):
        for sd in (-1, 1):
            a = sd * HALF
            bag.beam(world(s, a, top(s)), world(e, a, top(e)), ACROSS, 0.62, 0.95, STEEL, (0.6, 1, 1, 1))
            bag.beam(world(s, a, low(s)), world(e, a, low(e)), ACROSS, 0.62, 0.95, STEEL, (0.8, 1, 1, 1))
            # rails of both decks, and the edge of the lower one
            bag.beam(world(s, sd * 9.35, deck(s) + 0.55), world(e, sd * 9.35, deck(e) + 0.55), ACROSS, 0.25, 0.95, STEEL * 1.05)
            fine.beam(world(s, sd * 9.45, deck(s) - 7.9), world(e, sd * 9.45, deck(e) - 7.9), ACROSS, 0.3, 1.15, STEEL * 0.7)
            # the diagonals fall and rise in turn
            up = odd.get(round(s, 3), 1 - odd.get(round(e, 3), 0))
            if e - s > PANEL * 0.6:
                y = (low(s), top(e)) if up else (top(s), low(e))
                bag.beam(world(s, a, y[0]), world(e, a, y[1]), ACROSS, 0.46, 0.62, STEEL * 0.95, (0.75, 1, 1, 1))
        y, half = deck(np.array([s, e])), 9.25
        if s >= CORE_END - 1:
            bag.face([world(s, -half, y[0]), world(s, half, y[0]), world(e, half, y[1]), world(e, -half, y[1])], world(s, 0, y[0] - 5), ROAD)
            bag.face([world(s, -half, y[0] - 0.45), world(s, half, y[0] - 0.45), world(e, half, y[1] - 0.45), world(e, -half, y[1] - 0.45)], world(s, 0, y[0] + 5), STEEL * 0.42)
        bag.face([world(s, -half, y[0] - 8.1), world(s, half, y[0] - 8.1), world(e, half, y[1] - 8.1), world(e, -half, y[1] - 8.1)], world(s, 0, y[0] - 15), ROAD * 0.5)
        bag.face([world(s, -half, y[0] - 8.5), world(s, half, y[0] - 8.5), world(e, half, y[1] - 8.5), world(e, -half, y[1] - 8.5)], world(s, 0, y[0] + 5), STEEL * 0.55)
    for s in pts:
        y = float(deck(s))
        for sd in (-1, 1):
            bag.beam(world(s, sd * HALF, low(s)), world(s, sd * HALF, top(s)), ALONG, 0.42, 0.46, STEEL)
            for v, h in ((top(s) - 0.2, 1.5), (low(s) + 0.1, 1.7)):                      # plates at the joints
                fine.beam(world(s - 0.75, sd * HALF, v), world(s + 0.75, sd * HALF, v), ACROSS, 0.7, h, STEEL * 0.97, caps=True)
        bag.beam(world(s, -HALF, y - 1.0), world(s, HALF, y - 1.0), ALONG, 0.4, 1.1, STEEL * 0.5)
        bag.beam(world(s, -HALF, y - 9.2), world(s, HALF, y - 9.2), ALONG, 0.4, 1.35, STEEL * 0.72)
        for sd in (-1, 1):                                                                 # knee braces keep the frame square
            fine.beam(world(s, sd * HALF, y - 3.4), world(s, sd * 7.6, y - 1.4), ALONG, 0.3, 0.35, STEEL * 0.6)
    for s, e in zip(pts, pts[1:]):                                                          # bracing in the plane of the lower chords
        fine.beam(world(s, -HALF, low(s) - 0.3), world(e, HALF, low(e) - 0.3), ACROSS, 0.4, 0.3, STEEL * 0.7)
        fine.beam(world(s, HALF, low(s) - 0.3), world(e, -HALF, low(e) - 0.3), ACROSS, 0.4, 0.3, STEEL * 0.7)
        for a in (-6, -2, 2, 6):                                                            # stringers
            fine.beam(world(s, a, deck(s) - 8.8), world(e, a, deck(e) - 8.8), ACROSS, 0.25, 0.6, STEEL * 0.6)
            fine.beam(world(s, a, deck(s) - 0.75), world(e, a, deck(e) - 0.75), ACROSS, 0.25, 0.6, STEEL * 0.42)


# outer face of a leg from the axis, its width, and half its length along the bridge, by height above the pier
LEG = np.array([[12, 15.7, 5.9, 4.5], [30, 14.4, 5.1, 4.1], [60, 13.6, 4.5, 3.7], [90, 12.95, 4.0, 3.2], [120, 12.55, 3.65, 2.8], [158, 12.1, 3.3, 2.5]])


def leg(y, top):
    f = [np.interp(y, LEG[:, 0] * (top / 157.3) ** (LEG[:, 0] > 60), LEG[:, i]) for i in (1, 2, 3)]
    return f


def tower(steel, conc, s, top, upper, lower):
    levels = [12.0, 21, 30, 45, 60, 75, 90, 105, 120, 135, top]
    for sd in (-1, 1):
        for y0, y1 in zip(levels, levels[1:]):
            rings = []
            for y in (y0, y1):
                o, w, h = leg(y, top)
                c = o - w / 2
                # a cross in plan: a wide middle, a longer narrow core
                pl = [(-w / 2, -h * .46), (-w * .27, -h * .46), (-w * .27, -h), (w * .27, -h), (w * .27, -h * .46), (w / 2, -h * .46),
                      (w / 2, h * .46), (w * .27, h * .46), (w * .27, h), (-w * .27, h), (-w * .27, h * .46), (-w / 2, h * .46)]
                rings.append((c, pl, y))
            (c0, p0, _), (c1, p1, _) = rings
            m = (world(s, sd * c0, y0) + world(s, sd * c1, y1)) / 2
            for i in range(12):
                j = (i + 1) % 12
                q = [world(s + p0[i][1], sd * (c0 + p0[i][0]), y0), world(s + p0[j][1], sd * (c0 + p0[j][0]), y0), world(s + p1[j][1], sd * (c1 + p1[j][0]), y1),
                     world(s + p1[i][1], sd * (c1 + p1[i][0]), y1)]
                # outwards: the plan turns the same way for both legs but for the mirror image
                dx, dz = p0[j][0] - p0[i][0], p0[j][1] - p0[i][1]
                out = ALONG * (-dx) + ACROSS * sd * dz
                inner = 0.72 if (abs(p0[i][1]) > h * .4 and abs(p0[j][1]) != abs(p0[i][1])) else 1.0
                steel.face(q, np.mean(q, 0) - out * 0.01 if np.linalg.norm(out) > 0 else m, STEEL * inner)
        o, w, h = leg(top, top)
        steel.prism([world(s + i, sd * (o - w / 2 + j), top - .2) for i, j in ((-h, -w / 2), (h, -w / 2), (h, w / 2), (-h, w / 2))],
                    [world(s + i, sd * (o - w / 2 + j), top + .5) for i, j in ((-h, -w / 2), (h, -w / 2), (h, w / 2), (-h, w / 2))], STEEL)
        # the saddle that carries the cable
        steel.beam(world(s - 3.6, sd * HALF, top - 3.3), world(s + 3.6, sd * HALF, top - 3.3), ACROSS, 1.9, 2.4, STEEL * 0.9, caps=True)
    inner = lambda y: leg(y, top)[0] - leg(y, top)[1] + 0.3

    def crossing(y0, y1):
        for a, b in ((-1, 1), (1, -1)):
            for dz in (-1.1, 1.1):
                steel.beam(world(s + dz, a * inner(y0), y0), world(s + dz, b * inner(y1), y1), ALONG, 0.55, 1.75, STEEL * 0.97, (0.7, 1, 1, 1))
        steel.beam(world(s, -1.9, (y0 + y1) / 2), world(s, 1.9, (y0 + y1) / 2), ALONG, 2.9, 3.6, STEEL, caps=True)
    for (lo, hi), n in ((upper, 3), (lower, 2)):
        for i in range(n):
            crossing(lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n)
    y = float(deck(s))
    for v, h, w in ((top - 1.2, 2.3, 3.4), (top - 6.6, 2.3, 3.4), (y + 6.6, 2.4, 3.0), (y - 11.9, 2.6, 3.2), (17.4, 4.6, 4.2)):
        steel.beam(world(s, -inner(v), v), world(s, inner(v), v), ALONG, w, h, STEEL * 0.98, (0.65, 1, 1, 1))
    for a in np.linspace(-7.5, 7.5, 6):
        steel.beam(world(s, a, top - 5.5), world(s, a, top - 2.3), ALONG, 0.7, 0.8, STEEL * 0.8)
    steel.beam(world(s, 0, top), world(s, 0, top + 2.6), ALONG, 0.5, 0.5, STEEL)
    # pier: two plinths on one block, and the fender round it
    box = lambda a0, a1, l, y0, y1, t=0.0: ([world(s + i * l, j, y0) for i, j in ((-1, a0), (1, a0), (1, a1), (-1, a1))], [world(s + i * (l - t), j, y1) for i, j in ((-1, a0 + t), (1, a0 + t), (1, a1 - t), (-1, a1 - t))])
    conc.prism(*box(-18.6, 18.6, 8.3, -3, 10.1, 0.4), CONCRETE)
    for sd in (-1, 1):
        a0, a1 = sorted((sd * 7.2, sd * 18.0))
        conc.prism(*box(a0, a1, 7.6, 10.1, 12.1), CONCRETE * 1.05)
    ring = lambda ra, rl, v: [world(s + rl * np.sign(np.cos(t)) * abs(np.cos(t)) ** .6, ra * np.sign(np.sin(t)) * abs(np.sin(t)) ** .6, v) for t in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
    conc.prism(ring(25.5, 15.2, -3), ring(25.5, 15.2, 5.6), CONCRETE * 0.72, caps=False)
    a, b = ring(25.5, 15.2, 5.6), ring(18.6, 8.5, 7.6)
    for i in range(20):
        conc.face([a[i], a[(i + 1) % 20], b[(i + 1) % 20], b[i]], world(s, 0, -40), CONCRETE * 0.85)


def lifts(bag, s0, s1, a0, a1, y0, y1, taper, rng, cols=5, step=3.05):
    """A block of concrete as it was poured: lifts of ten feet, each a little different; `taper` metres that the faces lean in."""
    n = max(1, int(round((y1 - y0) / step)))
    for i in range(n):
        for f, (p, q) in enumerate((((s0, a0), (s1, a0)), ((s1, a0), (s1, a1)), ((s1, a1), (s0, a1)), ((s0, a1), (s0, a0)))):
            cs, ca = (s0 + s1) / 2, (a0 + a1) / 2
            m = cols if f % 2 == 0 else max(2, cols // 2)
            for c in range(m):
                q4 = []
                for t, v in ((c / m, i), ((c + 1) / m, i), ((c + 1) / m, i + 1), (c / m, i + 1)):
                    y = y0 + (y1 - y0) * v / n
                    k = taper * (y - y0) / (y1 - y0)
                    s, a = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
                    q4.append(world(s - np.sign(s - cs) * min(k, abs(s - cs)), a - np.sign(a - ca) * min(k, abs(a - ca)), y))
                wet = 0.62 if y0 + (y1 - y0) * (i + .5) / n < 2.0 else 1.0
                bag.face(q4, world(cs, ca, (y0 + y1) / 2), CONCRETE * rng.uniform(0.96, 1.03) * (1 - 0.03 * (i & 1)) * wet)


def anchorage(conc, rng):
    """W4, where the two suspension bridges meet: a block as tall as a house of twenty storeys."""
    lifts(conc, 1043.5, 1120.5, -21.5, 21.5, -3, 7.6, 0.6, rng, 6)
    conc.face([world(1044.1, -20.9, 7.6), world(1119.9, -20.9, 7.6), world(1119.9, 20.9, 7.6), world(1044.1, 20.9, 7.6)], world(1080, 0, 0), CONCRETE * 0.9)
    y = float(deck(1083))
    lifts(conc, 1054.0, 1113.6, -13.4, 13.4, 7.6, y - 9.6, 1.4, rng, 6)
    # buttresses along the sides
    for s in (1056.5, 1069.8, 1083.8, 1097.8, 1111.0):
        for sd in (-1, 1):
            conc.prism([world(s + i, sd * j, 7.6) for i, j in ((-1.7, 11), (1.7, 11), (1.7, 14.6), (-1.7, 14.6))],
                       [world(s + i, sd * j, y + 1.2) for i, j in ((-1.5, 11), (1.5, 11), (1.5, 13.0), (-1.5, 13.0))], CONCRETE * 0.97)
    for sd in (-1, 1):
        a0, a1 = sorted((sd * 10.6, sd * 12.2))
        lifts(conc, 1055.6, 1111.9, a0, a1, y - 9.6, y + 5.7, 0.1, rng, 6)
        conc.prism([world(i, j, y + 5.7) for i, j in ((1055.2, a0 - .3), (1112.3, a0 - .3), (1112.3, a1 + .3), (1055.2, a1 + .3))],
                   [world(i, j, y + 6.3) for i, j in ((1055.2, a0 - .3), (1112.3, a0 - .3), (1112.3, a1 + .3), (1055.2, a1 + .3))], CONCRETE)
    conc.face([world(1055, -10.6, deck(1055)), world(1112, -10.6, deck(1112)), world(1112, 10.6, deck(1112)), world(1055, 10.6, deck(1055))], world(1083, 0, 0), ROAD)
    conc.face([world(1055, -10.6, deck(1055) - 1), world(1112, -10.6, deck(1112) - 1), world(1112, 10.6, deck(1112) - 1), world(1055, 10.6, deck(1055) - 1)], world(1083, 0, 200), CONCRETE * 0.3)
    conc.face([world(1055, -10.6, y - 8.1), world(1112, -10.6, y - 8.1), world(1112, 10.6, y - 8.1), world(1055, 10.6, y - 8.1)], world(1083, 0, 0), ROAD * 0.4)


def west_end(steel, conc, rng):
    """Pier W1 beside the Embarcadero, and the steel bent halfway to the anchorage in the hill."""
    y = float(deck(-356))
    for sd in (-1, 1):
        a0, a1 = sorted((sd * 9.2, sd * 14.4))
        lifts(conc, -362.0, -350.2, a0, a1, 2.0, y - 1.5, 0.5, rng, 3)
    for v in (y - 13.2, 24.0):
        conc.prism([world(-356 + i, j, v - 1.8) for i, j in ((-3.2, -9.6), (3.2, -9.6), (3.2, 9.6), (-3.2, 9.6))],
                   [world(-356 + i, j, v + 1.8) for i, j in ((-3.2, -9.6), (3.2, -9.6), (3.2, 9.6), (-3.2, 9.6))], CONCRETE * 0.9)
    S0, S1, a = -503.0, -475.5, 11.7
    top0, top1, foot = float(deck(S0)) - 10.4, float(deck(S1)) - 10.4, 20.0
    for sd in (-1, 1):
        for s, t in ((S0, top0), (S1, top1)):
            conc.prism([world(s + i, sd * a + j, 3.0) for i, j in ((-2, -2), (2, -2), (2, 2), (-2, 2))], [world(s + i, sd * a + j, foot) for i, j in ((-1.7, -1.7), (1.7, -1.7), (1.7, 1.7), (-1.7, 1.7))], CONCRETE)
            steel.beam(world(s, sd * a, foot), world(s, sd * a, t), ALONG, 1.5, 1.5, STEEL)
        for y0, y1 in ((foot + .5, min(top0, top1) - .5),):
            steel.beam(world(S0, sd * a, y0), world(S1, sd * a, y1), ACROSS, 0.7, 1.0, STEEL * 0.95)
            steel.beam(world(S0, sd * a, y1), world(S1, sd * a, y0), ACROSS, 0.7, 1.0, STEEL * 0.95)
    for s, t in ((S0, top0), (S1, top1)):
        steel.beam(world(s, -a, foot + .5), world(s, a, t - .5), ALONG, 0.7, 1.0, STEEL * 0.9)
        steel.beam(world(s, a, foot + .5), world(s, -a, t - .5), ALONG, 0.7, 1.0, STEEL * 0.9)
        steel.beam(world(s, -a, t), world(s, a, t), ALONG, 1.1, 1.5, STEEL * 0.8)


def island_end(conc, rng):
    lifts(conc, 2519.5, 2562.0, -17.0, 17.0, 20.0, float(deck(2540)) - 10.0, 0.3, rng, 4)
    for sd in (-1, 1):
        a0, a1 = sorted((sd * 10.6, sd * 13.4))
        lifts(conc, 2519.5, 2560.0, a0, a1, float(deck(2540)) - 10.0, float(deck(2540)) + 1.6, 0.1, rng, 4)
    s = np.linspace(2519.5, 2660, 8)
    y = np.interp(s, [2520, 2600, 2660], [float(deck(2520)), 52.9, 52.6])
    for a, b, ya, yb in zip(s, s[1:], y, y[1:]):
        conc.face([world(a, -10.4, ya), world(b, -10.4, yb), world(b, 10.4, yb), world(a, 10.4, ya)], world(a, 0, 0), ROAD)
        for sd in (-1, 1):
            conc.beam(world(a, sd * 10.5, ya - 1.2), world(b, sd * 10.5, yb - 1.2), ACROSS, 0.5, 4.4, CONCRETE)


class Ropes:
    def __init__(self):
        self.p, self.d, self.u, self.i, self.k = [], [], [], [], 0

    def line(self, P, r):
        P = np.asarray(P, float)
        t = np.gradient(P, axis=0) if len(P) > 2 else np.repeat((P[1] - P[0])[None], 2, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = len(P)
        self.p.append(np.repeat(P, 2, 0))
        self.d.append(np.repeat(t, 2, 0))
        self.u.append(np.stack([np.tile([-1.0, 1.0], n), np.full(2 * n, r)], 1))
        a = self.k + 2 * np.arange(n - 1)
        self.i.append(np.stack([a, a + 1, a + 2, a + 2, a + 1, a + 3], 1).reshape(-1, 3))
        self.k += 2 * n

    def mesh(self, name="rope"):
        return {"name": name, "material": "bridge_rope", "position": np.concatenate(self.p), "dir": np.concatenate(self.d), "uv": np.concatenate(self.u), "index": np.concatenate(self.i)}


class Lamps:
    def __init__(self):
        self.p, self.l = [], []

    def add(self, p, r, kind):
        self.p.append(np.asarray(p, float))
        self.l.append((r, kind))

    def mesh(self, name="lamp"):
        n = len(self.p)
        c = np.tile([[-1.0, -1], [1, -1], [1, 1], [-1, 1]], (n, 1))
        a = 4 * np.arange(n)
        return {"name": name, "material": "bridge_lamp", "position": np.repeat(np.array(self.p), 4, 0), "uv": c, "lamp": np.repeat(np.array(self.l, float), 4, 0),
                "index": np.stack([a, a + 1, a + 2, a, a + 2, a + 3], 1).reshape(-1, 3)}


def hang(ropes, lamps, posts):
    for k, (s0, s1, *_x) in enumerate(SPANS):
        main = s1 - s0 > 600
        s = np.linspace(s0, s1, int((s1 - s0) / 9) + 1)
        for sd in (-1, 1):
            ropes.line(world(s, sd * HALF, cable(k, s)), 0.366)
            for da in (-0.42, 0.42):
                ropes.line(world(s, sd * HALF + da, cable(k, s) + 1.25), 0.022)
            # hangers: every panel, two pairs of ropes
            tower = s0 if k in (3, 5) or main else s1
            pts = (s0 + s1) / 2 + PANEL * np.arange(-37, 38) if main else np.array([])
            if not main:
                away = 1 if tower == s0 else -1
                if k in (0, 2):
                    tower, away = s1, -1
                elif k in (3,):
                    tower, away = s1, -1
                else:
                    tower, away = s0, 1
                pts = tower + away * (13.2 + PANEL * np.arange(0, 40))
                pts = pts[(pts > s0 + 6) & (pts < s1 - 6)]
            for p in pts:
                y0, y1 = float(deck(p)) - 0.3, float(cable(k, p))
                if y1 - y0 > 1.2:
                    for da in (-0.5, 0.5):
                        ropes.line(world([p, p], sd * HALF + da, [y0, y1]), 0.05)
                lamps.add(world(p, sd * HALF, max(y1, y0) + 0.95), 0.13, 0)
        # lamps over the roadway, on either side in turn
    for sd in (-1, 1):
        for s in np.arange(-530 if sd > 0 else -507, 2520, 45.72):
            if 1040 < s < 1130:
                continue
            y = float(deck(s))
            posts.beam(world(s, sd * 10.2, y), world(s, sd * 10.2, y + 11.8), ALONG, 0.16, 0.16, STEEL * 0.8)
            posts.beam(world(s, sd * 10.2, y + 11.8), world(s, sd * 7.7, y + 12.1), ALONG, 0.12, 0.12, STEEL * 0.8)
            lamps.add(world(s, sd * 7.7, y + 11.95), 0.22, 1)
    # the lower deck, seen through the truss: small ones under the beams of the upper one
    for i, s in enumerate(np.arange(CORE_END + 6, 2520, 2 * PANEL)):
        lamps.add(world(s, 7.6 * (1 if i % 2 else -1), float(deck(s)) - 2.2), 0.05, 1)
    for s, top, *_x in TOWERS.values():
        lamps.add(world(s, 0, top + 2.9), 0.3, 2)
        for sd in (-1, 1):
            lamps.add(world(s, sd * 10.4, top + 1.1), 0.22, 2)


def eastern(steel, ropes, lamps):
    """Beyond the island: one white tower, two decks on V-shaped piers down to Oakland."""
    # axis of the two decks (OpenStreetMap), height of the roadway
    ax = np.array([[4517, 3628, 56.0], [4600, 3745, 57.0], [4700, 3860, 57.8], [4810, 3960, 58.0], [4930, 4060, 57.6], [5039, 4136, 57.0], [5200, 4215, 56.0], [5423, 4300, 54.0],
                   [5800, 4400, 48.5], [6300, 4520, 38.5], [6900, 4664, 25.0], [7400, 4785, 13.5], [7745, 4868, 6.0]], float)
    cum = np.r_[0, np.cumsum(np.hypot(*np.diff(ax[:, :2], axis=0).T))]
    from scipy.interpolate import CubicSpline
    f = CubicSpline(cum, ax)
    at = lambda q, a, y: (lambda c, t: np.array([c[0] + t[1] * a, c[2] + y, c[1] - t[0] * a]))(f(q), f(q, 1)[:2] / np.linalg.norm(f(q, 1)[:2]))
    for q0, q1 in zip(np.arange(0, cum[-1], 60.0), np.r_[np.arange(60.0, cum[-1], 60.0), cum[-1]]):
        for sd in (-1, 1):
            m = sd * 18.6
            sec = [(-12.4, 0), (12.4, 0), (12.4, -1.2), (6.0, -5.4), (-6.0, -5.4), (-12.4, -1.2)]
            a, b = [at(q0, m + x, y) for x, y in sec], [at(q1, m + x, y) for x, y in sec]
            mid = (np.mean(a, 0) + np.mean(b, 0)) / 2
            for i in range(6):
                j = (i + 1) % 6
                steel.face([a[i], a[j], b[j], b[i]], mid, ROAD if i == 0 else WHITE * (0.7 if i == 3 else 0.95))
            if abs((q0 % 180) - 60) < 1 and q0 > 900 and f(q0)[2] > 9:
                for e in (-4.0, 4.0):
                    steel.beam(at(q0, m + e * .5, -5) * [1, 0, 1] + [0, -2, 0], at(q0, m + e, -5), ALONG, 5.0, 2.6, WHITE * 0.85)
    t = float(cum[5])
    for sd in (-1, 1):
        for e in (-1, 1):
            steel.beam(at(t + e * 3.6, sd * 3.6, 0) * [1, 0, 1], (at(t + e * 2.2, sd * 2.2, 0) * [1, 0, 1]) + [0, 160, 0], ALONG, 4.4, 4.4, WHITE)
    for y in range(20, 160, 9):
        steel.beam(at(t, -3.4, 0) * [1, 0, 1] + [0, y, 0], at(t, 3.4, 0) * [1, 0, 1] + [0, y, 0], ALONG, 2.2, 1.6, WHITE * 0.9)
    for sd in (-1, 1):
        for q, sag in ((t + 385, 34.0), (t - 180, 8.0)):
            v = np.linspace(0, 1, 28)
            P = np.array([at(t + (q - t) * w, sd * (2 + 28.6 * min(1, w * 1.6) ** .8), 0) for w in v])
            y = 158 + (P[-1][1] - 158) * v - 4 * sag * v * (1 - v)
            P[:, 1] = y
            ropes.line(P, 0.39)
            for w in np.arange(0.12, 0.97, 0.035 if q > t else 0.09):
                i = np.array([np.interp(w, v, P[:, c]) for c in range(3)])
                ropes.line([i, at(t + (q - t) * w, sd * 31.0, 0)], 0.06)
    lamps.add(at(t, 0, 0) * [1, 0, 1] + [0, 161, 0], 0.4, 2)
    for q in np.arange(20, cum[-1], 55.0):
        for sd in (-1, 1):
            lamps.add(at(q, sd * 7.0, 9.0), 0.22, 1)


def main():
    rng = np.random.default_rng(3)
    meshes = []

    def keep(name, make):
        b = Bag()
        make(b)
        meshes.append(b.mesh(name))

    def spans(a, b, phase):
        st, fi = Bag(), Bag()
        truss(st, fi, a, b, phase)
        meshes.extend([st.mesh(f"steel {int(a)}"), fi.mesh(f"fine {int(a)}", "bridge_fine")])
    phase = (SPANS[1][0] + SPANS[1][1]) / 2
    cuts = [WEST, -450, -290, -130, 0.9, 176, 353, 529, 704.9, 880, 1055]
    for a, b in zip(cuts, cuts[1:]):
        spans(a, b, phase)
    phase = (SPANS[4][0] + SPANS[4][1]) / 2
    cuts = [1112, 1287, 1462.8, 1639, 1815, 1991, 2167, 2343, EAST]
    for a, b in zip(cuts, cuts[1:]):
        spans(a, b, phase)
    for n, t in TOWERS.items():
        st, co = Bag(), Bag()
        tower(st, co, *t)
        meshes += [st.mesh(f"steel {n}"), co.mesh(f"concrete {n}")]
    keep("concrete W4", lambda g: anchorage(g, rng))
    st, co = Bag(), Bag()
    west_end(st, co, rng)
    meshes += [st.mesh("steel W1"), co.mesh("concrete W1")]
    keep("concrete island", lambda g: island_end(g, rng))
    ropes, lamps, posts = Ropes(), Lamps(), Bag()
    hang(ropes, lamps, posts)
    meshes.append(posts.mesh("steel posts"))
    st = Bag()
    eastern(st, ropes, lamps)
    meshes += [st.mesh("steel east"), ropes.mesh(), lamps.mesh()]
    for m in meshes:
        for k in ("position", "dir", "uv", "lamp"):
            if k in m:
                m[k] = np.asarray(m[k], np.float32)
    sfm.write(OUT / "bridge.sfm", meshes)
    print(sum(len(m["index"]) for m in meshes) // 1000, "k triangles,", len(meshes), "meshes,", round((OUT / "bridge.sfm").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
