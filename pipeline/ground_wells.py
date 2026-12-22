"""Sunken places: the stairwells of the stations and Hallidie Plaza, drawn as they are built instead of as the survey's 1 m grid smears them.

  python ground_wells.py       # after ground_surface.py, before ground_mesh.py

A WELL is a ring where the paving is cut open and a list of FACES inside it, each later one below the earlier ones (what an earlier face covers is
taken from it). Between two faces of different height, and between a face and the street, a wall comes by itself, with a parapet or a railing on the
higher side; a face with a `roof` lies below the street and gets walls and a ceiling instead of the sky.

  -> WORK/ground_wells.pkl   {"cut": [ring], "under": [ring with what is roofed], "portals": [line], "meshes": {(i, j): [mesh]}, "rails": {(i, j): [mesh]}}, and the floors in public/data/height.bin

ground_surface.py closes the holes in the survey (`shut`), ground_mesh.py cuts the rings out and adds the meshes, ground_extras.py adds the rails to
the markings, whose material is steel.
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict

import numpy as np
import shapely
import triangle as trilib
from shapely.geometry import LineString, Polygon, box

import ground_levels as gl
from common import OUT, TILE, WORK
from ground_profile import CURB_H
from ground_io import put

Q = np.sqrt(0.5)
RISE = 0.165
# the shader's walls (groundMaterial.ts, wallSurf): 16 * (1 + what + 8 * colour) + height, 8 more on level tops
GRANITE, TILES = 5, 6


def code(what, colour=0):
    return 16.0 * (1 + what + 8 * colour)


# ---- heights -----------------------------------------------------------------------------------------------------------------------------------

class Level:
    """A floor: level, or sloping from y0 at the point a to y1 at b."""

    def __init__(self, y0, a=None, b=None, y1=None):
        self.y0, self.y1, self.a = y0, y1, a
        if a is not None:
            d = np.subtract(b, a).astype(float)
            self.d = d / (d @ d)

    def __call__(self, p):
        p = np.atleast_2d(p)
        if self.a is None:
            return np.full(len(p), float(self.y0))
        return self.y0 + (self.y1 - self.y0) * np.clip((p - self.a) @ self.d, 0, 1)


class Stairs:
    """Steps down from the point a along the direction u. flights: numbers of risers and lengths of landings in turn, metres; run: depth of a tread."""

    def __init__(self, y0, a, u, flights, rise=RISE, run=0.30, y1=None):
        self.a, self.u = np.array(a, float), np.array(u, float) / np.hypot(*u)
        flights = [max(f, 1) if isinstance(f, int) else f for f in flights]
        n = sum(f for f in flights if isinstance(f, int))
        self.rise = rise = (y0 - y1) / n if y1 is not None else rise
        s, y, self.at, self.y = 0.0, y0, [], []
        for f in flights:
            if isinstance(f, int):
                for _ in range(f):
                    self.at.append(s)
                    self.y.append(y)
                    y -= rise
                    s += run
                self.end = s
            else:
                s += f - run * bool(self.at)
        self.y1 = y
        # the line over the noses, level on the landings
        S, Y = [-1e3], [y0]
        for k, (a_, y_) in enumerate(zip(self.at, self.y)):
            S.append(a_)
            Y.append(y_)
            if k + 1 == len(self.at) or self.at[k + 1] - a_ > run + 0.05:
                S.append(a_ + run)
                Y.append(y_ - rise)
        self.S, self.Y = np.array(S), np.array(Y)

    def along(self, p):
        return (np.atleast_2d(p) - self.a) @ self.u

    def __call__(self, p):
        return np.interp(self.along(p), self.S, self.Y)


class Escalator(Level):
    """Two level ends and 30 degrees between them, down from a to b."""

    def __init__(self, y0, a, b, y1):
        self.a, d = np.array(a, float), np.subtract(b, a).astype(float)
        L = np.hypot(*d)
        self.u, run = d / L, min((y0 - y1) / np.tan(np.radians(30)), L - 1.0)
        s0 = (L - run) * 0.45
        self.S, self.Y, self.length = [0, s0, s0 + run, L], [y0, y0, y1, y1], L

    def along(self, p):
        return (np.atleast_2d(p) - self.a) @ self.u

    def __call__(self, p):
        return np.interp(self.along(p), self.S, self.Y)


class Ground:
    """The finished paving outside."""

    def __init__(self, level="final"):
        from heightfield import X0, Z0

        self.o, self.h = (X0, Z0), np.load(WORK / f"ground_h_{level}.npy", mmap_mode="r")

    def __call__(self, p):
        p = np.atleast_2d(p)
        x, z = p[:, 0] - self.o[0], p[:, 1] - self.o[1]
        i, k = np.floor(x).astype(int), np.floor(z).astype(int)
        u, v = x - i, z - k
        h = self.h
        return (h[k, i] * (1 - u) + h[k, i + 1] * u) * (1 - v) + (h[k + 1, i] * (1 - u) + h[k + 1, i + 1] * u) * v + CURB_H


# ---- meshes ------------------------------------------------------------------------------------------------------------------------------------

class Bag:
    """Quads and triangles by name and tile."""

    def __init__(self):
        self.t = defaultdict(lambda: ([], [], [], []))

    def tri(self, name, P, n, uv):
        """Corners in any order; the side that n points to is the front."""
        P, uv = np.asarray(P, float), np.asarray(uv, float)
        n = np.broadcast_to(np.asarray(n, float), (3, 3))
        if np.cross(P[1] - P[0], P[2] - P[0]) @ n.mean(0) > 0:          # Babylon's left-handed frame: clockwise is the front
            P, uv, n = P[::-1], uv[::-1], n[::-1]
        c = P.mean(0)
        t = self.t[name, int(c[0] // TILE), int(c[2] // TILE)]
        t[0].append(P)
        t[1].append(n)
        t[2].append(uv)

    def quad(self, name, a, b, c, d, n, uv):
        self.tri(name, (a, b, c), n, (uv[0], uv[1], uv[2]))
        self.tri(name, (a, c, d), n, (uv[0], uv[2], uv[3]))

    def bar(self, name, A, B, w, h):
        """A box from A to B, w wide and h high around the line."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        d = B - A
        L = np.linalg.norm(d)
        if L < 1e-4:
            return
        d /= L
        s = np.cross(d, [0, 1, 0]) if abs(d[1]) < 0.99 else np.array([1.0, 0, 0])
        s /= np.linalg.norm(s)
        t = np.cross(s, d)
        for a, b, x, y in ((s, t, w, h), (t, -s, h, w), (-s, -t, w, h), (-t, s, h, w)):
            self.quad(name, *(A + a * x / 2 + b * y / 2, B + a * x / 2 + b * y / 2, B + a * x / 2 - b * y / 2, A + a * x / 2 - b * y / 2), a, [[0, 0]] * 4)
        for e, n in ((A, -d), (B, d)) if max(w, h) > 0.05 else ():
            self.quad(name, *(e + s * x * w / 2 + t * y * h / 2 for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))), n, [[0, 0]] * 4)

    def meshes(self, material):
        out = defaultdict(list)
        for (name, i, j), (P, N, U, _) in self.t.items():
            P, N, U = np.concatenate(P) - [i * TILE, 0, j * TILE], np.concatenate(N), np.concatenate(U)
            key, ix = np.unique(np.column_stack([np.round(P, 4), np.round(N, 2), np.round(U, 3)]), axis=0, return_inverse=True)
            out[i, j].append(dict(name=name, material=material(name), position=key[:, :3], normal=key[:, 3:6], uv=key[:, 6:], index=ix.reshape(-1, 3)))
        return dict(out)


def mesh2(poly, step=2.0):
    """Triangles of a polygon, with points along its edges every `step` metres; none but its corners without a step."""
    c = [np.asarray((r.segmentize(step) if step else r).coords)[:-1] for r in (poly.exterior, *poly.interiors)]
    V, E, k = np.concatenate(c), [], 0
    for r in c:
        E.append(np.column_stack([np.arange(len(r)), np.roll(np.arange(len(r)), -1)]) + k)
        k += len(r)
    o = V.mean(0)
    a = dict(vertices=V - o, segments=np.concatenate(E))
    if poly.interiors:
        a["holes"] = np.array([shapely.get_coordinates(Polygon(r).representative_point())[0] for r in poly.interiors]) - o
    t = trilib.triangulate(a, f"pq20a{step * step:.1f}" if step else "p")
    return t["vertices"] + o, t["triangles"]


def parts(g):
    return [p for p in shapely.get_parts(shapely.get_parts(g)) if p.geom_type == "Polygon" and p.area > 0.01]


def lines_of(g):
    return [q for q in shapely.get_parts(shapely.line_merge(g) if g.geom_type == "MultiLineString" else g) if q.geom_type == "LineString" and q.length > 0.02]


class Face:
    def __init__(self, poly, y, floor=(0, 0), roof=None, rails=()):
        """floor: the shader's sign for paths and its second number (0 concrete, 6.. plaza paving with its angle, 3 ivy); roof: height above the
        floor, or a floor of its own; rails: hand rails along the stairs, metres from its axis."""
        self.poly, self.y, self.floor, self.roof, self.rails = Polygon(poly) if not hasattr(poly, "area") else poly, y, floor, roof, rails

    def top(self, p):
        """The ceiling."""
        return self.roof(p) if callable(self.roof) else self.y(p) + self.roof


class Well:
    def __init__(self, name, ring, open_, faces, wall=(GRANITE, 0), parapet=(0.95, 0.30), inner=(0.9, 0.24), rail=None, mouths=()):
        """open_: pairs of points of the ring between which people walk in; parapet: height and thickness on the street, inner: of those inside;
        rail: height of a steel railing on top of the parapet; mouths: (a, b, floor, height, depth), ways through a wall into the station."""
        self.name, self.ring = name, Polygon(ring)
        self.open = shapely.unary_union([LineString(o).buffer(0.05, cap_style="flat") for o in open_])
        self.faces, self.wall, self.parapet, self.inner, self.rail, self.mouths = faces, wall, parapet, inner, rail, mouths

    def doors(self):
        """The ways into the station, their ends on the ring."""
        on = lambda p: shapely.get_coordinates(self.ring.boundary.interpolate(self.ring.boundary.project(shapely.Point(p))))[0]
        return [(on(a), on(b), *q) for a, b, *q in self.mouths]

    @property
    def under(self):
        """All that lies below the street."""
        return shapely.unary_union([self.ring] + [f.poly for f in self.faces if f.roof])


def floor_mesh(bag, f, p):
    """The top of a face."""
    k, w = f.floor
    dark = f.roof is not None
    name, uv = ("retaining", lambda V, c: np.column_stack([deep(f, V), np.full(len(V), code(TILES) + 8.0)])) if dark else ("path", lambda V, c: np.tile([k, w], (len(V), 1)))
    up = np.array([0, 1.0, 0])
    if isinstance(f.y, Escalator):
        e = f.y
        w = max(abs((np.asarray(p.exterior.coords) - e.a) @ [-e.u[1], e.u[0]]))
        for s0, s1 in zip(np.r_[0, np.arange(0.4, e.length, 0.4)], np.r_[np.arange(0.4, e.length, 0.4), e.length]):
            q = [e.a + e.u * s + np.array([-e.u[1], e.u[0]]) * o for s, o in ((s0, -w), (s1, -w), (s1, w), (s0, w))]
            y = [float(e(e.a + e.u * s)[0]) for s in (s0, s1, s1, s0)]
            n = np.cross([e.u[0] * (s1 - s0), y[1] - y[0], e.u[1] * (s1 - s0)], [-e.u[1], 0, e.u[0]])
            bag.quad("rail", *[(a[0], h, a[1]) for a, h in zip(q, y)], n / np.linalg.norm(n) * np.sign(n[1]), [[0, 0]] * 4)
        for o in (-w + 0.08, 0.0, w - 0.08) if w > 1.4 else (-w + 0.08, w - 0.08):
            q = np.array([[*(e.a + e.u * s + np.array([-e.u[1], e.u[0]]) * o), h] for s, h in zip(e.S, e.Y)])
            for a, b in zip(q[:-1], q[1:]):
                A, B = np.array([a[0], a[2], a[1]]), np.array([b[0], b[2], b[1]])
                bag.bar("rail", A + up * 0.45, B + up * 0.45, 0.10, 0.92)
                bag.bar("rail", A + up * 0.95, B + up * 0.95, 0.16, 0.08)
        return
    if not isinstance(f.y, Stairs):
        V, T = mesh2(p)
        U = uv(V, None)
        y = f.y(V)
        for t in T:
            a, b, c = ([V[i, 0], y[i], V[i, 1]] for i in t)
            n = np.cross(np.subtract(b, a), np.subtract(c, a))
            bag.tri(name, (a, b, c), n / np.linalg.norm(n) * np.sign(n[1]), U[t])
        return
    e, across = f.y, np.array([-f.y.u[1], f.y.u[0]])
    s = np.r_[-50.0, e.at, 400.0]
    y = np.r_[e.y, e.y1]
    for k_ in range(len(s) - 1):
        strip = Polygon([e.a + e.u * a + across * o for a, o in ((s[k_], -90), (s[k_ + 1], -90), (s[k_ + 1], 90), (s[k_], 90))])
        for q in parts(p.intersection(strip)):
            V, T = mesh2(q, 0)
            U = uv(V, None)
            for t in T:
                bag.tri(name, [[V[i, 0], y[k_], V[i, 1]] for i in t], up, U[t])
        if k_ + 1 < len(s) - 1:
            for l in lines_of(p.intersection(LineString([e.a + e.u * s[k_ + 1] + across * o for o in (-90, 90)]))):
                (a, b) = np.asarray(l.coords)[[0, -1]]
                c = code(TILES) if dark else 16.0
                u0, u1 = (deep(f, np.array([a, b])) if dark else (0.0, l.length))
                bag.quad("retaining", *((a[0], y[k_ + 1], a[1]), (b[0], y[k_ + 1], b[1]), (b[0], y[k_], b[1]), (a[0], y[k_], a[1])), [e.u[0], 0, e.u[1]],
                         [[u0, c + 0.3], [u1, c + 0.3], [u1, c + 0.3 + e.rise], [u0, c + 0.3 + e.rise]])
    for o in f.rails:
        l = LineString([e.a + e.u * a + across * o for a in (-0.3, e.end + 0.3)]).intersection(p)
        for q in lines_of(l):
            handrail(bag, np.asarray(q.coords)[[0, -1]], e, 0.90, 1.8)


def deep(f, p):
    """How far under the street."""
    return shapely.distance(shapely.points(np.atleast_2d(p)), f.mouth)


def handrail(bag, line, y, high, step):
    """A pipe over the line of the noses, and posts."""
    a, b = line
    L = np.hypot(*(b - a))
    s = np.unique(np.r_[0, L, (y.S[1:] - y.along(a)[0]) if hasattr(y, "S") and not isinstance(y.S, list) else []])
    s = s[(s >= 0) & (s <= L)]
    p = a + (b - a) * (s / L)[:, None]
    h = y(p)
    for (p0, h0), (p1, h1) in zip(zip(p[:-1], h[:-1]), zip(p[1:], h[1:])):
        bag.bar("rail", (p0[0], h0 + high, p0[1]), (p1[0], h1 + high, p1[1]), 0.045, 0.045)
    for q in np.linspace(0, L, max(int(L / step), 1) + 1):
        c = a + (b - a) * q / L
        g = float(y(c)[0])
        bag.bar("rail", (c[0], g - 0.2, c[1]), (c[0], g + high, c[1]), 0.04, 0.04)


def railing(bag, line, y, high):
    """Posts, two rails and balusters along a line of points (n, 2) with the heights y(p) at its foot."""
    for a, b in zip(line[:-1], line[1:]):
        L = np.hypot(*(b - a))
        if L < 0.05:
            continue
        n = max(int(np.ceil(L / 1.5)), 1)
        k = np.linspace(0, 1, n + 1)
        p = a + (b - a) * k[:, None]
        h = y(p)
        for (p0, h0), (p1, h1) in zip(zip(p[:-1], h[:-1]), zip(p[1:], h[1:])):
            for dy, t in ((high, 0.055), (0.10, 0.035)):
                bag.bar("rail", (p0[0], h0 + dy, p0[1]), (p1[0], h1 + dy, p1[1]), 0.045, t)
            m = max(int(round(np.hypot(*(p1 - p0)) / 0.125)), 1)
            for q in np.arange(1, m) / m:
                c, g = p0 + (p1 - p0) * q, h0 + (h1 - h0) * q
                bag.bar("rail", (c[0], g + 0.10, c[1]), (c[0], g + high, c[1]), 0.016, 0.016)
        for c, g in zip(p, h):
            bag.bar("rail", (c[0], g - 0.05, c[1]), (c[0], g + high + 0.02, c[1]), 0.055, 0.055)


def upright(bag, a, b, lo, hi, n, look, s=0.0, foot=None):
    """A wall from the point a to b; lo, hi: heights at both; n: the side it is seen from. s: metres along so far."""
    if max(hi[0] - lo[0], hi[1] - lo[1]) < 0.01:
        return
    L = np.hypot(*np.subtract(b, a))
    c = code(*look)
    f = np.minimum(lo, hi) if foot is None else foot
    v = lambda y, k: c + float(np.clip(y - f[k], 0.0, 7.3))
    bag.quad("retaining", (a[0], lo[0], a[1]), (b[0], lo[1], b[1]), (b[0], hi[1], b[1]), (a[0], hi[0], a[1]), [n[0], 0, n[1]],
             [[s, v(lo[0], 0)], [s + L, v(lo[1], 1)], [s + L, v(hi[1], 1)], [s, v(hi[0], 0)]])


def cheek(bag, a, b, lo, hi, n, look, w=0.05):
    """The thin wall between two flights."""
    for s in (1, -1):
        upright(bag, a + n * s * w, b + n * s * w, lo, hi, n * s, look)
    c = code(*look) + 8
    L = np.hypot(*(b - a))
    p = [a + n * w, b + n * w, b - n * w, a - n * w]
    bag.quad("retaining", *((q[0], hi[i], q[1]) for q, i in zip(p, (0, 1, 1, 0))), [0, 1, 0], [[0, c], [L, c], [L, c + 2 * w], [0, c + 2 * w]])


def parapet(bag, line, y, high, thick, look, rail=None, side=-1):
    """A low wall with a cap on the right of a line of points (side -1) or on its left."""
    l = LineString(line)
    c = code(*look)
    b = l.buffer(side * thick, single_sided=True, join_style="mitre", mitre_limit=3)
    for p in parts(b):
        for r, down, hi in ((p, -0.3, high), (p.buffer(0.03, join_style="mitre"), high, high + 0.07)):
            q = np.asarray(shapely.geometry.polygon.orient(r).exterior.segmentize(2.0).coords)
            s = 0.0
            for a, e in zip(q[:-1], q[1:]):
                L = np.hypot(*(e - a))
                if L < 1e-3:
                    continue
                n = np.array([e[1] - a[1], a[0] - e[0]]) / L
                h, lo = y(np.array([a, e])), down
                if lo < 0 and l.distance(shapely.Point((a + e) / 2)) < 0.01:      # the wall below ends here
                    lo = 0.02
                upright(bag, a, e, h + lo, h + hi, n, look, s, foot=h)
                s += L
        V, T = mesh2(p.buffer(0.03, join_style="mitre"))
        h = y(V) + high + 0.07
        at = shapely.line_locate_point(l, shapely.points(V))
        o = shapely.distance(l, shapely.points(V))
        U = np.column_stack([at, c + 8 + o])
        for t in T:
            bag.tri("retaining", [[V[i, 0], h[i], V[i, 1]] for i in t], [0, 1, 0], U[t])
            bag.tri("retaining", [[V[i, 0], h[i] - 0.07, V[i, 1]] for i in t], [0, -1, 0], U[t] - [0, 8])
    if rail:
        m = l.parallel_offset(thick / 2, "right" if side < 0 else "left", join_style="mitre")
        for q in lines_of(m):
            railing(bag, np.asarray(q.coords), lambda p: y(p) + high + 0.07, rail)


def crossed(c, tree, got):
    """More points on a line between two faces: where the higher one becomes the lower one."""
    out = [c[0]]
    for a, b in zip(c[:-1], c[1:]):
        L = np.hypot(*(b - a))
        if L > 0.02:
            n = np.array([b[1] - a[1], a[0] - b[0]]) / L
            F = [next((got[i][0] for i in tree.query(shapely.Point(p)) if got[i][1].contains(shapely.Point(p))), None) for p in ((a + b) / 2 + n * 0.015, (a + b) / 2 - n * 0.015)]
            if None not in F:
                t = np.linspace(0, 1, 26)
                p = a + (b - a) * t[:, None]
                d = F[0].y(p + n * 0.01) - F[1].y(p - n * 0.01)
                for k in np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]:
                    out.append(a + (b - a) * (t[k] + (t[k + 1] - t[k]) * d[k] / (d[k] - d[k + 1])))
        out.append(b)
    return np.array(out)


def border(w, f, p, got, wide=0.46):
    """Brick at the foot of a wall: a band of dark ones laid across, segment by segment. -> [(face, polygon)] of the band and of what is left"""
    if f.floor[0] != 7 or f.roof is not None or isinstance(f.y, (Stairs, Escalator)):
        return [(f, p)]
    same = shapely.unary_union([q for g, q in got if q is not p and not isinstance(g.y, (Stairs, Escalator)) and abs(g.y(np.array([g.poly.centroid.coords[0]]))[0] - f.y(np.array([p.centroid.coords[0]]))[0]) < 0.3]
                               + [q for g, q in got if isinstance(g.y, (Stairs, Escalator))] + [w.open] + [LineString(m[:2]) for m in w.doors()]).buffer(0.03)
    out, left = [], p
    for ring in (p.exterior, *p.interiors):
        c = np.asarray(ring.simplify(0.04).coords)
        for a, b in zip(c[:-1], c[1:]):
            for l in lines_of(LineString([a, b]).difference(same)):
                if l.length < 0.3:
                    continue
                turn = np.arctan2(b[1] - a[1], b[0] - a[0]) + np.pi / 2
                for q in parts(l.buffer(wide, cap_style="square", join_style="mitre").intersection(left)):
                    if q.area > 0.05:
                        out.append((Face(q, f.y, floor=(7, float(np.round(turn % np.pi, 3)) + 8.0)), q))
                        left = left.difference(q)
    return out + [(f, q) for q in parts(shapely.set_precision(left, 0.001))]


def build_well(bag, w, ground):
    # faces: the first ones keep their place, the later ones get what is left; what has a roof may lie outside of the ring
    got, taken = [], Polygon()
    for f in w.faces:
        p = f.poly.difference(taken)
        if not f.roof:
            p = p.intersection(w.ring)
        for q in parts(shapely.set_precision(p, 0.001)):
            got.append((f, q))
        taken = taken.union(f.poly)
    rest = w.ring.difference(taken)
    if rest.area > 0.5:
        print(f"  {w.name}: {rest.area:.1f} m2 of the ring have no floor")
    for f in w.faces:
        f.mouth = w.ring
    for f, p in [b for g in got for b in border(w, *g, got)]:
        floor_mesh(bag, f, p)
    # every edge between two faces, once
    edges = shapely.unary_union([p.boundary for _, p in got] + [w.ring.boundary])
    tree = shapely.STRtree([p for _, p in got])
    holes = shapely.unary_union([LineString(m[:2]).buffer(0.06, cap_style="flat") for m in w.doors()])
    high_outer, inner = [], []
    doors = w.doors()
    if doors:
        edges = shapely.unary_union([edges.difference(holes), edges.intersection(holes)])
    for l in [l for l in shapely.get_parts(edges) if l.geom_type == "LineString"]:
        c = crossed(np.asarray(l.segmentize(2.5).coords), tree, got)
        for a, b in zip(c[:-1], c[1:]):
            L = np.hypot(*(b - a))
            if L < 0.005:
                continue
            n = np.array([b[1] - a[1], a[0] - b[0]]) / L                      # to the right
            mid = (a + b) / 2
            side = []
            for sg in (1, -1):
                k = [i for i in tree.query(shapely.Point(mid + n * sg * 0.015)) if got[i][1].contains(shapely.Point(mid + n * sg * 0.015))]
                side.append(got[k[0]][0] if k else None)
            q = np.array([a, b]) * 0.998 + mid * 0.002
            if side[0] is None and side[1] is None:
                continue
            ends = np.array([a, b])
            if side[0] is not None and side[1] is not None:
                y = [np.minimum(f.y(q + n * sg * 0.01), 1e9) for f, sg in zip(side, (1, -1))]
                k = 0 if y[0].mean() < y[1].mean() else 1                    # the lower one
                sg = 1 if k == 0 else -1
                low, up = side[k], side[1 - k]
                roofs = [f.roof is not None for f in side]
                look = (TILES, 0) if all(roofs) else w.wall
                lo = y[k] - (0.35 if isinstance(low.y, (Stairs, Escalator)) else 0.02)
                beside = any(isinstance(f.y, Stairs) and abs(f.y.u @ n) < 0.5 for f in side)       # along the steps, not across them
                if (y[1 - k] - y[k]).max() > 0.03 or beside and low.y is not up.y:
                    if isinstance(up.y, (Stairs, Escalator)):
                        cheek(bag, a, b, lo, y[1 - k] + 0.05, n, look)
                    else:
                        upright(bag, a, b, lo, y[1 - k], n * sg, look, foot=y[k])
                if (y[1 - k] - y[k]).min() > 0.5 and not any(roofs) and not isinstance(up.y, (Stairs, Escalator)):
                    inner.append((up, a, b, -sg))
                if roofs[0] != roofs[1]:                                       # the lintel over the way under the street
                    r = 0 if roofs[0] else 1
                    s2 = -1 if r == 0 else 1
                    upright(bag, a, b, side[r].top(q), ground(ends) + 0.02, n * s2, w.wall)
                    if not LineString([a, b]).within(w.open):
                        high_outer.append((a, b) if s2 < 0 else (b, a))
                continue
            k = 0 if side[0] is not None else 1
            f, sg = side[k], 1 if k == 0 else -1
            y = f.y(q + n * sg * 0.01)
            lo = y - (0.35 if isinstance(f.y, (Stairs, Escalator)) else 0.02)
            if f.roof is not None:
                d = deep(f, ends)
                hi = f.top(q)
                c0 = code(TILES)
                bag.quad("retaining", (a[0], lo[0], a[1]), (b[0], lo[1], b[1]), (b[0], hi[1], b[1]), (a[0], hi[0], a[1]), [n[0] * sg, 0, n[1] * sg],
                         [[d[0], c0], [d[1], c0], [d[1], c0 + min(hi[1] - lo[1], 7.3)], [d[0], c0 + min(hi[0] - lo[0], 7.3)]])
                continue
            g = ground(ends)
            if LineString([a, b]).within(w.open):
                for q_ in (1, -1):
                    upright(bag, a, b, np.minimum(y, g) - 0.05, np.maximum(y, g), n * q_, w.wall)
                continue
            m = LineString([a, b]).intersection(holes).length > 0.5 * L
            if m:
                q_ = next(m for m in doors if LineString(m[:2]).buffer(0.06, cap_style="flat").intersection(LineString([a, b])).length > 0.5 * L)
                lo = np.full(2, q_[2] + q_[3])
            upright(bag, a, b, lo, g + 0.02, n * sg, w.wall, foot=y)
            high_outer.append((a, b) if sg < 0 else (b, a))
    # roofs
    for f, p in got:
        if f.roof is None:
            continue
        V, T = mesh2(p, 1.5)
        y, d = f.top(V), deep(f, V)
        for t in T:
            a, b, c = ([V[i, 0], y[i], V[i, 1]] for i in t)
            n = np.cross(np.subtract(b, a), np.subtract(c, a))
            bag.tri("retaining", (a, b, c), -n / np.linalg.norm(n) * np.sign(n[1]), np.column_stack([d[t], np.full(3, code(TILES) + 8)]))
    # parapets. The street lies on the right of the pieces of its own edge, whichever way they run
    H, T = w.parapet
    for l in lines_of(shapely.unary_union([LineString(e) for e in high_outer])) if high_outer else []:
        c = np.asarray(l.simplify(0.01).coords)
        d = c[1] - c[0]
        m = (c[0] + c[1]) / 2 + np.array([d[1], -d[0]]) / np.hypot(*d) * 0.1
        parapet(bag, c, ground, H, T, w.wall, w.rail, 1 if w.ring.contains(shapely.Point(m)) else -1)
    by = defaultdict(list)
    for f, a, b, sg in inner:
        by[id(f)].append((f, a, b, sg))
    H, T = w.inner
    for lst in by.values():
        f = lst[0][0]
        for l in lines_of(shapely.unary_union([LineString([a, b]) for _, a, b, _ in lst])):
            c = np.asarray(l.simplify(0.01).coords)
            d = c[1] - c[0]
            m = (c[0] + c[1]) / 2 + np.array([d[1], -d[0]]) / np.hypot(*d) * 0.05
            own = shapely.unary_union([p for g, p in got if g is f])
            parapet(bag, c, f.y, H, T, w.wall, None, -1 if own.buffer(0.01).contains(shapely.Point(m)) else 1)
    # ways into the station
    for a, b, y0, high, depth in doors:
        d = b - a
        n = np.array([d[1], -d[0]]) / np.hypot(*d)
        if w.ring.contains(shapely.Point((a + b) / 2 + n * 0.1)):
            n = -n
        A, B, c0 = a + n * depth, b + n * depth, code(TILES)
        y1 = y0 + high
        t = d / np.hypot(*d)
        for p, q, m, u0, u1 in ((a, A, t, 0, depth), (b, B, -t, 0, depth), (A, B, -n, depth, depth)):
            bag.quad("retaining", (p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1]), [m[0], 0, m[1]], [[u0, c0], [u1, c0], [u1, c0 + high], [u0, c0 + high]])
        for y, s in ((y0, 1), (y1, -1)):
            bag.quad("retaining", (a[0], y, a[1]), (b[0], y, b[1]), (B[0], y, B[1]), (A[0], y, A[1]), [0, s, 0], [[0, c0 + 8], [0, c0 + 8], [depth, c0 + 8], [depth, c0 + 8]])


# ---- tunnels ----------------------------------------------------------------------------------------------------------------------------------

def tunnel(bag, line, low, up, bores=1, deep_=45.0, over=None):
    """The wall over a street that goes under a hill, with the openings, and the first metres behind them. line: the wall, the street on its left.
    over: the wall's height where a house stands on the tunnel; behind the openings there is only the picture of a tunnel, for its front would show."""
    a, b = np.asarray(line.coords)[[0, -1]]
    L = np.hypot(*(b - a))
    d = (b - a) / L
    n = np.array([d[1], -d[0]])                                                 # into the hill
    y0 = float(np.median(low(a + d * L * np.linspace(0.2, 0.8, 7)[:, None] - n * 1.5))) - CURB_H
    slope = float(np.clip((y0 + CURB_H - np.median(low(a + d * L * np.linspace(0.2, 0.8, 7)[:, None] - n * 11.5))) / 10, -0.07, 0.07))
    foot = lambda s: np.minimum(low(a + d * np.atleast_1d(s)[:, None] - n * 0.6), y0 + CURB_H) - 0.4
    s = np.linspace(0, L, 13)
    hill = up(a + d * s[:, None] + n * 0.3)
    top = float(np.percentile(hill, 85)) + 0.02 if over is None else y0 + over
    dark = 0.0
    if over is not None:
        deep_, dark, hill = 0.25, 9.0, np.full(len(s), top)
    tall = min(5.3, top - y0 - 0.9)
    if tall < 3.2:
        print(f"  tunnel at {a.round()}: only {tall:.1f} m high, left out")
        return False
    k, pier, side = bores, 1.1, max(0.9, (L - 15.0) / 2)
    w = (L - 2 * side - (k - 1) * pier) / k
    holes = []
    for i in range(k):
        x0 = side + i * (w + pier)
        t = np.linspace(0, np.pi, 17)
        holes.append(np.vstack([[x0, y0 - 0.4], np.column_stack([x0 + w / 2 - w / 2 * np.cos(t), y0 + tall * (0.60 + 0.40 * np.sin(t))]), [x0 + w, y0 - 0.4]]))
    wall = Polygon(np.vstack([np.column_stack([s, foot(s)]), [[L, top], [0, top]]]))
    at = lambda q, off=0.0: [a[0] + d[0] * q[0] + n[0] * off, q[1], a[1] + d[1] * q[0] + n[1] * off]
    c = code(GRANITE, 1)
    trims = [Polygon(h).buffer(0.55, join_style="mitre").difference(Polygon(h)).intersection(shapely.box(-1, y0 - 0.3, L + 1, 99)).intersection(wall) for h in holes]
    for g, off in [(wall.difference(shapely.union_all([Polygon(h) for h in holes])), 0.0)] + [(t, -0.14) for t in trims]:
        for p in parts(g):
            V, T = mesh2(p, 0)
            for t in T:
                bag.tri("retaining", [at(V[i], off) for i in t], [-n[0], 0, -n[1]], [[V[i, 0], c + float(np.clip(V[i, 1] - y0, 0, 7.3))] for i in t])
            if off:
                o = shapely.geometry.polygon.orient(p).exterior.coords
                for q, e in zip(np.asarray(o)[:-1], np.asarray(o)[1:]):
                    m = np.array([e[1] - q[1], q[0] - e[0]]) / max(np.hypot(*(e - q)), 1e-6)
                    bag.quad("retaining", at(q, off), at(e, off), at(e, 0), at(q, 0), [d[0] * m[0], m[1], d[1] * m[0]], [[0, c + 1], [0.1, c + 1], [0.1, c + 1.1], [0, c + 1.1]])
    c = code(TILES)
    for h in holes:
        h = np.vstack([h[1:-1], ])
        floor = np.array([[h[0, 0], y0], [h[-1, 0], y0]])
        ring = np.vstack([floor[:1], h, floor[1:]])
        z = np.r_[0, np.geomspace(min(1.5, deep_), deep_, 12 if deep_ > 2 else 1)]
        mid = np.array([ring[:, 0].mean(), y0 + tall / 2])
        for z0, z1 in zip(z[:-1], z[1:]):
            for q, e in zip(ring, np.roll(ring, -1, 0)):
                m = np.array([e[1] - q[1], q[0] - e[0]]) / max(np.hypot(*(e - q)), 1e-6)
                m *= np.sign(m @ (mid - (q + e) / 2)) or 1
                y = [q[1] + slope * z0, e[1] + slope * z0, e[1] + slope * z1, q[1] + slope * z1]
                P = [at((x, v), o) for x, v, o in zip((q[0], e[0], e[0], q[0]), y, (z0, z0, z1, z1))]
                v = c + (8 if abs(m[1]) > 0.5 else 0)
                bag.quad("retaining", *P, [d[0] * m[0], m[1], d[1] * m[0]], [[z0 + dark, v], [z0 + dark, v], [z1 + dark, v], [z1 + dark, v]])
        V, T = mesh2(Polygon(ring), 0)
        for t in T:
            # the shader draws how it goes on in there: 100 x ten times the width + 10 + height above the road, metres from the middle + 7
            bag.tri("retaining", [at(V[i] + [0, slope * deep_], deep_) for i in t], [-n[0], 0, -n[1]],
                    [[100.0 * round(10 * w) + 10 + V[i, 1] - y0, c + 7 + V[i, 0] - mid[0]] for i in t])
    parapet(bag, np.array([a, b]), lambda p: np.full(len(np.atleast_2d(p)), top - 0.02), 0.95, 0.35, (GRANITE, 1), None, -1)
    for s0, s1, h0, h1 in zip(s[:-1], s[1:], hill[:-1], hill[1:]):
        if min(h0, h1) < top - 0.1:
            upright(bag, a + d * s0 + n * 0.35, a + d * s1 + n * 0.35, np.array([h0, h1]) - 0.2, np.full(2, top), n, (GRANITE, 1), s0)
    return True


# ---- the places -------------------------------------------------------------------------------------------------------------------------------

def frame(o, u):
    """(along, across) -> the map; across to the left of u."""
    u = np.array(u, float) / np.hypot(*u)
    return lambda s, v: tuple(np.array(o, float) + u * s + np.array([-u[1], u[0]]) * v), u


def quad(f, s0, s1, v0, v1):
    return Polygon([f(s0, v0), f(s1, v0), f(s1, v1), f(s0, v1)])


def mission_16th(ground):
    """The two plazas at 16th and Mission: steps and an escalator that go on under the paving."""
    out = []
    for name, ring, open_, o, u, wide, end, esc in (
            ("16th Street, south-west", [(-346.7, -1501.7), (-340.2, -1507.3), (-330.7, -1496.4), (-331.7, -1494.3), (-332.6, -1493.1), (-334.2, -1491.8), (-335.3, -1491.3),
                                         (-337.5, -1491.2)], ((-346.7, -1501.7), (-340.2, -1507.3)), (-340.2, -1507.3), (0.659, 0.752), 8.58, 15.6, (6.55, 8.45)),
            ("16th Street, north-east", [(-280.5, -1440.7), (-293.0, -1441.6), (-292.3, -1450.2), (-279.9, -1449.3)], ((-280.5, -1440.7), (-279.9, -1449.3)), (-280.5, -1440.7),
             (-0.9974, -0.0718), 8.62, 12.5, (0.15, 2.05))):
        f, u = frame(o, u)
        y0 = float(np.mean(ground(np.array(open_))))
        st = Stairs(y0, f(0.5, 0), u, [18, 2.4, 18, 2.4, 18])
        e = Escalator(y0, f(-0.1, sum(esc) / 2), f(21.8, sum(esc) / 2), st.y1)
        top = Level(y0 + 3.0, f(0.5, 0), f(21.5, 0), st.y1 + 3.0)
        mid = (esc[1] + wide) / 2 if esc[0] < 1 else esc[0] / 2
        rails = [mid, esc[1] + 0.12, wide - 0.12] if esc[0] < 1 else [mid, 0.12, esc[0] - 0.12]
        whole, R = quad(f, -0.1, 28, 0, wide), Polygon(ring)
        cut = R.union(quad(f, -1, end * 0.6, -0.5, wide + 0.5))
        faces = []
        for roof in (None, top):
            for poly, y, r in ((quad(f, -0.1, 21.8, *esc), e, ()), (quad(f, -0.1, 28, -0.05, wide + 0.05), st, rails)):
                p = poly.intersection(R) if roof is None else poly.intersection(whole).difference(cut)
                faces.append(Face(p, y, roof=roof, rails=r))
        out.append(Well(name, ring, [open_], faces, wall=(GRANITE, 1), parapet=(0.32, 0.30), rail=0.80))
    return out


def civic(ground):
    """United Nations Plaza: escalators, steps and a broad flight of granite steps to sit on, down to the doors of the station."""
    ring = [(157.0, 167.7), (158.0, 161.6), (165.8, 153.9), (183.0, 163.2), (182.5, 165.6), (181.5, 171.7)]
    f, u = frame((158.0, 161.9), (0.987, 0.160))
    y0 = float(ground((157.4, 165.0))[0])
    low = y0 - 8.4
    st = Stairs(y0, f(0.5, 0), u, [18, 1.8, 17, 1.8, 17], y1=low)
    e = Escalator(y0, f(-0.5, 4.6), f(19.8, 4.6), low)
    seat = Stairs(y0, f(0.6, 0), u, [19], run=1.0, y1=low)
    faces = [Face(quad(f, -0.5, 19.8, 3.65, 5.5), e), Face(quad(f, -0.5, 40, 0.6, 9), st, rails=[0.72, 3.5]), Face(Polygon(ring).buffer(1), seat)]
    # the floor in front of the doors
    floor = Face(quad(f, 19.8, 40, -30, 30), Level(low))
    return [Well("United Nations Plaza", ring, [((157.0, 167.7), (158.0, 161.6))], [floor] + faces, wall=(GRANITE, 0), parapet=(0.95, 0.35),
                 mouths=[((181.62, 171.0), (182.42, 166.1), low, 2.9, 9.0)])]


def post_plaza(ground):
    """The round court at Post and Montgomery with its way into the station."""
    ring = [(1194.7, 1178.3), (1198.1, 1176.0), (1208.8, 1177.9), (1211.4, 1181.4), (1210.9, 1186.3), (1214.9, 1187.0), (1214.4, 1190.0), (1209.8, 1189.4), (1209.4, 1191.9),
            (1206.1, 1194.3), (1194.3, 1192.3), (1192.0, 1189.6), (1192.5, 1185.8), (1197.5, 1182.2)]
    y0 = float(ground((1215.5, 1188.6))[0])
    f, u = frame((1214.75, 1188.45), (-0.986, -0.166))
    st = Stairs(y0, f(0.4, 0), u, [9, 1.2, 9], y1=7.9)
    faces = [Face(quad(f, -1, 7.8, -2.4, 2.4), st, rails=[-1.3, 1.3]), Face(Polygon(ring).buffer(1), Level(7.9), floor=(7, 0.166))]
    return [Well("Post and Montgomery", ring, [((1214.9, 1187.0), (1214.4, 1190.0))], faces, wall=(GRANITE, 0), parapet=(1.0, 0.35),
                 mouths=[((1199.2, 1176.2), (1204.6, 1177.15), 7.9, 2.8, 8.0)])]


def hallidie(ground):
    """Hallidie Plaza at the cable cars' turntable: two brick courts under the street's level, joined by a passage under Cyril Magnin Street, with a
    gallery half way up, two pairs of escalators and the way into the station."""
    P = lambda u, v: ((u - v) * Q, (u + v) * Q)                                 # u to the north-east along Market Street, v to the north-west
    R = lambda u0, u1, v0, v1: Polygon([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)])
    east, west, mid = 5.7, 6.6, 9.95
    ring_e = [(685.8, 666.4), (691.9, 660.5), (699.3, 667.9), (717.4, 686.2), (724.0, 693.0), (723.5, 698.9), (725.5, 700.9), (717.0, 705.9), (712.9, 701.6),
              (682.3, 696.5), (673.4, 687.3), (672.7, 691.0), (668.6, 690.3), (669.9, 683.0), (679.2, 673.9)]
    ring_w = [(656.5, 625.0), (666.6, 635.3), (674.5, 643.3), (668.6, 649.1), (661.5, 656.0), (652.2, 665.1), (649.4, 667.8), (646.5, 664.8), (649.2, 662.2),
              (653.9, 635.3), (651.9, 633.3)]
    brick, NE, SW = (7, 0.785), np.array([Q, Q]), np.array([-Q, -Q])
    ye, yn = float(ground((721.5, 703.5))[0]), float(ground((670.6, 690.9))[0])
    a = P(1006.6, -10.4)
    e1 = Stairs(ye, a, SW, [int(round((ye - mid) / 0.16))], y1=mid, run=0.31)
    e2 = Stairs(mid, P(1002.0, -11.5), SW, [12, 1.6, 13], y1=east)
    n1 = Stairs(yn, (670.65, 690.7), (0.17, -0.985), [int(round((yn - mid) / 0.16))], y1=mid)
    n2 = Stairs(mid, (671.3, 684.45), (0.715, -0.699), [13, 1.5, 13], y1=east)
    faces = [
        Face(R(991.5, 1008.0, -16.6, -14.8), Escalator(ye, P(1008.0, -15.7), P(991.5, -15.7), east)),
        Face(R(991.5, 1008.0, -14.8, -13.0), Escalator(ye, P(1008.0, -13.9), P(991.5, -13.9), east)),
        Face(R(1003.2, 1010.0, -13.0, -6.0), e1, rails=[-1.2, 2.4]),
        Face(R(1002.0, 1003.2, -13.0, -6.0), Level(mid), floor=brick),
        Face(R(991.0, 1002.0, -13.0, -9.98), e2, rails=[-1.35, 1.35]),
        Face(R(996.0, 1012.0, -22.5, -16.6), Level(8.6), floor=(3, 0)),               # a bed beside the escalators
        Face([(668.0, 692.0), (669.35, 686.4), (673.5, 687.1), (672.6, 692.0)], n1, rails=[-1.7, 1.7]),
        Face([(669.9, 683.0), (680.7, 672.4), (683.5, 675.3), (672.7, 685.9)], n2, rails=[-1.75, 1.75]),
        Face([(668.0, 687.0), (669.9, 683.0), (672.7, 685.9), (675.5, 683.1), (685.0, 692.7), (711.7, 697.4), (715.5, 701.3), P(1003.2, -10.0), P(1003.2, -6.0),
              (712.0, 703.0), (680.0, 698.0)], Level(mid), floor=brick),
        # down to the doors of the station along Market Street
        Face(Polygon([P(966.8, -22.6), P(992.6, -22.6), P(992.6, -19.6), P(966.8, -19.6)]), Level(4.6), floor=(0, 0)),
        Face(Polygon([P(966.8, -19.6), P(992.6, -19.6), P(992.6, -17.3), P(966.8, -17.3)]), Stairs(east, P(980, -17.35), (Q, -Q), [7], y1=4.6, run=0.33)),
        Face(Polygon(ring_e), Level(east), floor=brick),
    ]
    # the passage
    way = Polygon([(679.2, 673.9), (685.8, 666.4), (668.6, 649.1), (661.5, 656.0)])
    faces += [Face(way, Stairs(west, (668.2, 655.6), (0.72, 0.70), [6], y1=east, run=0.33), roof=3.3)]
    ys, yw = float(ground((654.0, 629.0))[0]), float(ground((647.9, 666.4))[0])
    s1 = Stairs(ys, P(907.6, -16.5), NE, [int(round((ys - mid) / 0.16))], y1=mid, run=0.29)
    s2 = Stairs(mid, P(912.5, -16.5), NE, [10, 1.4, 10], y1=west)
    w1 = Stairs(yw, (648.35, 665.9), (Q, -Q), [int(round((yw - mid) / 0.16))], y1=mid)
    w2 = Stairs(mid, P(929.3, 4.74), (Q, -Q), [10, 1.6, 10], y1=west)
    faces += [
        Face(R(905.5, 921.0, -22.4, -20.0), Escalator(ys, P(905.5, -21.15), P(921.0, -21.15), west)),
        Face(R(905.5, 921.0, -20.0, -18.1), Escalator(ys, P(905.5, -19.05), P(921.0, -19.05), west)),
        Face(R(904.0, 910.9, -18.1, -12.0), s1, rails=[1.7, -1.5]),
        Face(R(910.9, 912.5, -18.1, -12.0), Level(mid), floor=brick),
        Face(R(912.5, 920.6, -18.1, -14.6), s2, rails=[1.65, -1.6]),
        Face(R(927.2, 932.0, 8.9, 14.0), w1, rails=[1.8, -1.9]),
        Face(R(927.2, 932.0, 4.74, 8.9), Level(mid), floor=brick),
        Face(R(927.2, 932.0, -4.2, 4.74), w2, rails=[1.85, -1.9]),
        Face([(656.9, 636.2), (653.7, 656.1), (654.6, 657.0), P(927.2, 4.74), (640.0, 662.0), (648.0, 634.0), P(912.4, -12.0), P(912.4, -14.6)], Level(mid), floor=brick),
        Face(Polygon(ring_w), Level(west), floor=brick),
    ]
    ring = shapely.unary_union([Polygon(ring_e), Polygon(ring_w)])
    w = Well("Hallidie Plaza", ring_e, [((725.5, 700.9), (717.0, 705.9)), ((672.7, 691.0), (668.6, 690.3)), ((649.4, 667.8), (646.5, 664.8)), ((651.9, 633.3), (656.5, 625.0))], faces,
             wall=(GRANITE, 0), parapet=(0.98, 0.34), inner=(0.85, 0.28),
             mouths=[(P(970.0, -22.0), P(975.0, -22.0), 4.6, 2.9, 8.0), (P(984.4, -22.05), P(989.4, -22.05), 4.6, 2.9, 8.0)])
    w.ring = ring
    return [w]


MAKERS = (mission_16th, civic, post_plaza, hallidie)


def wells():
    g = Ground()
    return [w for m in MAKERS for w in m(g)], g


class Flat:
    """Stands in for the ground where only the outlines are wanted."""

    def __call__(self, p):
        return np.full(len(np.atleast_2d(p)), 12.0)


def outlines():
    """[(name, ring, everything below the street)] without any heights."""
    return [(w.name, w.ring, w.under) for m in MAKERS for w in m(Flat())]


def shut(h):
    """The survey looks into the wells: the street goes on above them as if they weren't there."""
    from scipy.ndimage import binary_dilation, gaussian_filter, label

    from heightfield import X0, Z0

    def fill(c, m, ring):
        c = c.copy()
        c[m] = np.median(c[ring & ~m])
        for s in (6.0, 3.0, 1.5, 1.0):
            for _ in range(160):
                c[m] = gaussian_filter(c, s, mode="nearest")[m]
        return c

    for name, _, u in outlines():
        i0, k0, i1, k1 = (int(np.floor(v - o)) for v, o in zip(u.buffer(14).bounds, (X0, Z0, X0, Z0)))
        i0, k0 = i0 - 14, k0 - 14
        if i0 < 0 or k0 < 0 or i1 + 15 > h.shape[1] or k1 + 15 > h.shape[0]:
            continue                                         # not in this core (SF_CORE)
        zz, xx = np.mgrid[k0:k1 + 15, i0:i1 + 15]
        near = lambda r: shapely.contains_xy(u.buffer(r), xx.ravel() + X0, zz.ravel() + Z0).reshape(zz.shape)
        c = np.array(h[k0:k1 + 15, i0:i1 + 15], float)
        # the hole of the survey may be wider than the plan: what is far lower than the ground 12 m away and hangs together with it
        low = near(12) & (fill(c, near(12), near(17)) - c > 0.7) | near(3)
        lab, _ = label(low)
        m = binary_dilation(np.isin(lab, np.unique(lab[near(3)])) & low) | near(3)
        o = fill(c, m, near(17))
        print(f"  closed: {name}, {m.sum()} m2, {m.sum() - near(3).sum()} of them outside the plan, up to {(o - c)[m].max():.1f} m")
        h[k0:k1 + 15, i0:i1 + 15][m] = o[m]
    return h


def floors(w):
    """What the grid of heights says inside, for whoever walks there."""
    out, taken = [], Polygon()
    for f in w.faces:
        p = f.poly.difference(taken)
        taken = taken.union(f.poly)
        if f.roof is None:
            out.append((p.intersection(w.ring), f.y))
    return out


def main():
    W, g = wells()
    bag = Bag()
    for w in W:
        build_well(bag, w, g)
    portals = []
    low, up = Ground("lower"), Ground("upper")
    for z in gl.ZONES:
        portals += [l for l in gl.walls(z, "p") if tunnel(bag, l, low, up, 2 if z in ("broadway", "geary_w", "geary_e") else 1)]
    tunnel(bag, LineString([(406.49, 2114.58), (409.9, 2094.38)]), g, g, 2, over=6.6)      # Broadway's other end, in front of the house on top of it
    M = bag.meshes(lambda n: "path" if n == "path" else "structure")
    rails = {ij: [m for m in l if m["name"] == "rail"] for ij, l in M.items()}
    M = {ij: [m for m in l if m["name"] != "rail"] for ij, l in M.items()}
    for l in rails.values():
        for m in l:
            m.update(name="well_rail", material="rail")
            del m["uv"]
    put(WORK / "ground_wells.pkl", dict(cut=[w.ring for w in W], under=[w.under for w in W], portals=portals, meshes=M, rails=rails))
    # the game's grid, whose cells next to a wall keep the street
    H = json.loads((OUT / "height.json").read_text())
    a = np.fromfile(OUT / "height.bin", "<u2").reshape(H["nz"], H["nx"])
    for w in W:
        for p, y in floors(w):
            p = p.intersection(w.ring.buffer(-1.0))
            if p.is_empty:
                continue
            i0, k0, i1, k1 = (int(v) for v in ((p.bounds[0] - H["x0"]) / 2, (p.bounds[1] - H["z0"]) / 2, (p.bounds[2] - H["x0"]) / 2 + 2, (p.bounds[3] - H["z0"]) / 2 + 2))
            kk, ii = np.mgrid[k0:k1, i0:i1]
            q = np.column_stack([ii.ravel() * 2 + H["x0"], kk.ravel() * 2 + H["z0"]]).astype(float)
            m = shapely.contains_xy(p, *q.T)
            if m.any():
                a[kk.ravel()[m], ii.ravel()[m]] = np.clip(np.rint((y(q[m]) - CURB_H - H["base"]) / H["scale"]), 0, 65535).astype(np.uint16)
    put(OUT / "height.bin", a.tobytes())
    t = lambda d: sum(len(m["index"]) for l in d.values() for m in l)
    print(f"{len(W)} sunken places, {len(portals)} tunnels: {t(M)} triangles of walls and floors, {t(rails)} of rails", file=sys.stderr)


if __name__ == "__main__":
    main()
