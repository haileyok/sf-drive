"""The cross-section of a street: crowned road, gutter, rounded kerb, kerb ramps. Everything here is a function of the plan.

Heights are built on the base surface B = ground_h_street.npy: the road's edge, and the sidewalk's plane less CURB_H.

  road       B + D + A * crown(d / W) + gutter(d)      d = distance to the kerb line, D, A, W = rasters of ground_crown.py
  paving     P + kerb(d) * ramps / CURB_H               P = B, but a clean plane from the kerb line up to 1.2 m behind it

The kerb leans back 1 : 6, so it too is a function of the plan: its face takes up the first 2 cm behind the kerb line,
its rounded edge the next 3 cm. `OFFSETS` are the lines the mesh needs to show that.
"""
from __future__ import annotations

import pickle

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from common import WORK
from heightfield import NX, NZ, X0, Z0

CURB_H = 0.15
CURB_W = 0.17                  # kerb line to the joint with the sidewalk; the flat top and its rounding are 15 cm
BATTER, EDGE_R = 6.0, 0.03
GUTTER_W, GUTTER_H = 0.5, 0.02
CROWN = (0.015, 0.020, 0.055)  # least, usual and largest rise from gutter to crown as a share of the half width; Hayes has 0.045
CROWN_MAX = 0.32
LIP = 0.006                    # kerb left standing at the foot of a ramp
CROSS = 0.02                   # cross slope of a sidewalk

# ---- kerb ----------------------------------------------------------------------------------------------------------
_ph = np.arctan(1 / BATTER)
_cy = CURB_H - EDGE_R
_cx = _cy / BATTER + EDGE_R / np.cos(_ph)
_ang = np.linspace(np.pi - _ph, np.pi / 2, 4)
ARC = np.column_stack([_cx + EDGE_R * np.cos(_ang), _cy + EDGE_R * np.sin(_ang)])         # from the face to the top
OFFSETS = [*(float(v) for v in ARC[:, 0]), CURB_W]
_BO = np.concatenate([[0.0], ARC[:, 0]])
_BY = np.concatenate([[0.0], ARC[:, 1]])
_BS = np.concatenate([[BATTER], np.maximum(-np.cos(_ang) / np.sin(_ang), 0)])                       # slope
_BL = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(_BO), np.diff(_BY)))])              # developed length


def snap(o):
    """Distances from the kerb line, put on the profile's break points when a millimetre grid moved them off."""
    k = np.abs(np.asarray(o)[..., None] - _BO).argmin(-1)
    return np.where(np.abs(o - _BO[k]) < 0.0014, _BO[k], o)


def kerb(o):
    """(height above the kerb's foot, slope, developed length) at distance o behind the kerb line."""
    o = snap(np.maximum(o, 0))
    y = np.where(o <= _BO[1], o * BATTER, np.where(o >= _BO[-1], CURB_H, np.interp(o, _BO, _BY)))
    s = np.where(o >= _BO[-1], 0.0, np.interp(o, _BO, _BS))
    return y, s, np.where(o >= _BO[-1], _BL[-1] + o - _BO[-1], np.interp(o, _BO, _BL))


def gutter(d):
    t = 1 - np.minimum(np.maximum(d, 0) / GUTTER_W, 1)
    return GUTTER_H * (1 - t * t), 2 * GUTTER_H * t / GUTTER_W


def crown(q):
    t = 1 - np.clip(q, 0, 1)
    return 1 - t * t, 2 * t


# ---- ramps ---------------------------------------------------------------------------------------------------------

class Ramps:
    """Kerb ramps as planes: p foot on the kerb line, n into the block, w width, L length, F flare."""

    def __init__(self, items):
        self.items = items
        if items:
            self.p = np.array([r["p"] for r in items], float)
            self.n = np.array([r["n"] for r in items], float)
            self.t = np.column_stack([self.n[:, 1], -self.n[:, 0]])
            self.w, self.L, self.F = (np.array([r[k] for r in items], float) for k in ("w", "L", "F"))
            self.tree = shapely.STRtree([self.outline(k) for k in range(len(items))])

    def frame(self, k, p):
        q = np.asarray(p) - self.p[k]
        return (q * self.t[k]).sum(-1), (q * self.n[k]).sum(-1)

    def at(self, k, u, v):
        q = self.p[k] + self.t[k] * np.asarray(u)[..., None] + self.n[k] * np.asarray(v)[..., None]
        return q

    def outline(self, k, front=-0.9):
        h, L, F = self.w[k] / 2, self.L[k], self.F[k]
        x = F * (1 - front / L)
        return Polygon(self.at(k, np.array([-h - x, -h, h, h + x]), np.array([front, L, L, front])))

    def lines(self, k):
        """Creases, a little beyond the kerb line."""
        h, L, F, f = self.w[k] / 2, self.L[k], self.F[k], -0.9
        x = F * (1 - f / L)
        out = [((-h, f), (-h, L)), ((h, f), (h, L)), ((-h, L), (h, L)), ((-h - x, f), (-h, L)), ((h, L), (h + x, f))]
        return [LineString(self.at(k, np.array([a[0], b[0]]), np.array([a[1], b[1]]))) for a, b in out]

    def valleys(self):
        """Creases where the flares of two ramps cross: [(ramp, line)]."""
        out = []
        for a, b in np.unique(np.sort(self.tree.query(self.tree.geometries, predicate="intersects").T, axis=1), axis=0) if self.items else []:
            if a == b:
                continue
            area = self.outline(a, 0.0).intersection(self.outline(b, 0.0))
            if area.area < 1e-4:
                continue
            # both flares are planes c . p + d; they are equal on a line
            c, d = np.zeros(2), 0.0
            for k, o, sg in ((a, b, 1), (b, a, -1)):
                side = np.sign(self.frame(k, self.p[o])[0]) or 1.0
                g = self.n[k] / self.L[k] + self.t[k] * side / self.F[k]
                c += sg * g
                d += sg * (-g @ self.p[k] - self.w[k] / 2 / self.F[k])
            m = c @ c
            if m < 1e-6:
                continue
            q, r = -c * d / m, np.array([-c[1], c[0]]) / np.sqrt(m)
            q = q + r * ((self.p[a] - q) @ r)
            l = LineString([q - r * 6, q + r * 6]).intersection(area)
            if l.geom_type == "LineString" and l.length > 0.02:
                out.append((int(a), l))
        return out

    def plate(self, k):
        h = self.w[k] / 2
        return Polygon(self.at(k, np.array([-h, -h, h, h]), np.array([CURB_W, CURB_W + 0.61, CURB_W + 0.61, CURB_W]) + self.items[k].get("sag", 0.0)))

    def height(self, p):
        """(height above the kerb's foot, gradient x and z, code): CURB_H and code -1 away from ramps; code 4 k + part."""
        p = np.asarray(p, float)
        y, g, c = np.full(len(p), CURB_H), np.zeros((len(p), 2)), np.full(len(p), -1)
        if not self.items or not len(p):
            return y, g, c
        a, b = self.tree.query(shapely.points(p), predicate="intersects")
        for k in np.unique(b):
            i = a[b == k]
            u, v = self.frame(k, p[i])
            e = np.maximum(np.abs(u) - self.w[k] / 2, 0)
            r = np.maximum(v, 0) / self.L[k] + e / self.F[k]
            yy = LIP + (CURB_H - LIP) * np.minimum(r, 1)
            m = yy < y[i] - 1e-9
            j = i[m]
            y[j] = yy[m]
            side = np.where(e[m] > 1e-6, np.sign(u[m]), 0)
            g[j] = (CURB_H - LIP) * (self.n[k] / self.L[k] * (v[m] > 0)[:, None] + self.t[k] * (side / self.F[k])[:, None])
            c[j] = 4 * k + (side + 1).astype(int)
        return y, g, c

    def grad(self, code):
        """Gradient of the planes with these codes; 0 for -1."""
        g = np.zeros((len(code), 2))
        m = code >= 0
        if m.any():
            k, side = code[m] // 4, code[m] % 4 - 1
            g[m] = (CURB_H - LIP) * (self.n[k] / self.L[k][:, None] + self.t[k] * (side / self.F[k])[:, None])
        return g


def load_ramps():
    f = WORK / "ground_ramps.pkl"
    return Ramps(pickle.load(open(f, "rb"))["ramps"] if f.exists() else [])


def paving(o, p, ramps):
    """Raised ground at p, o behind the kerb line: (height above the kerb's foot, d/do, share of the ramp's gradient, ramp code).
    Beside a ramp the whole kerb gets lower, keeping its shape."""
    y, s, _ = kerb(o)
    r, _, c = ramps.height(p)
    k = r / CURB_H
    return y * k, s * k, y / CURB_H, c


# ---- road ----------------------------------------------------------------------------------------------------------

def slope(H, p, e=1.0):
    ex, ez, s = np.array([e, 0.0]), np.array([0.0, e]), side(H, p)
    return np.column_stack([(bil(H, p + ex, s) - bil(H, p - ex, s)) / (2 * e), (bil(H, p + ez, s) - bil(H, p - ez, s)) / (2 * e)])


def road(p, d, g, B, crown_):
    """(height, gradient x and z) of the road at p. d, g: Kerbs.near; B: height field; crown_: ground_crown.npy or None."""
    c, dc = gutter(d)
    y, s = bil(B, p) + c, slope(B, p) + g * dc[:, None]
    if crown_ is None:
        return y, s
    A, W = bil(crown_[1], p), np.maximum(bil(crown_[2], p), 1.0)
    c, dc = crown(d / W)
    return y + bil(crown_[0], p) + A * c, s + slope(crown_[0], p) + g * (A * dc / W)[:, None]


def cross(p, o, g, cls):
    """Cross slope of the paving at p: sidewalks have one, islands not. cls: ground_class0.npy."""
    q = p - g * o[:, None] + g * 0.8
    k, i = np.clip(np.rint(q[:, 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(q[:, 0] - X0).astype(int), 0, NX - 1)
    return np.where(cls[k, i] == 3, 0.0, CROSS)


def plane(p, o, g, B, cs):
    """(height, gradient) of the paving's foot level: near the kerb the grid B still has the road's slope in it, so there it
    is the height of the kerb line itself plus the cross slope cs."""
    y, s = bil(B, p), slope(B, p)
    m = o < 2.5
    if m.any():
        o, g, cs = o[m], g[m], np.broadcast_to(cs, len(p))[m]
        x = np.clip((o - 1.2) / 1.3, 0, 1)
        t = 1 - x * x * (3 - 2 * x)
        f = p[m] - g * o[:, None]
        q = slope(B, f)
        q = q - g * ((q * g).sum(1) - cs)[:, None]
        y[m] = y[m] * (1 - t) + (bil(B, f) + cs * o) * t
        s[m] = s[m] * (1 - t)[:, None] + q * t[:, None]
    return y, s


# ---- distance to the kerb ------------------------------------------------------------------------------------------

class Kerbs:
    """Nearest kerb line. seg: (n, 4) x0, z0, x1, z1 with the block on the left."""

    def __init__(self, seg):
        self.seg = np.asarray(seg, float).reshape(-1, 4)
        self.tree = shapely.STRtree(shapely.linestrings(self.seg.reshape(-1, 2, 2))) if len(self.seg) else None
        if self.tree is None:
            return
        d = self.seg[:, 2:] - self.seg[:, :2]
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.n = n
        # normals at both ends, shared with the next segment where the line turns gently: a curve, not a row of chords
        key = {(round(x * 1000), round(z * 1000)): i for i, (x, z) in enumerate(self.seg[:, :2])}
        nxt = np.array([key.get((round(x * 1000), round(z * 1000)), -1) for x, z in self.seg[:, 2:]])
        self.na, self.nb, self.sa, self.sb = n.copy(), n.copy(), np.ones(len(n), bool), np.ones(len(n), bool)      # s: sharp
        i = np.nonzero(nxt >= 0)[0]
        j = nxt[i]
        soft = (n[i] * n[j]).sum(1) > 0.8
        i, j = i[soft], j[soft]
        m = n[i] + n[j]
        m /= np.hypot(*m.T)[:, None]
        self.nb[i], self.na[j], self.sb[i], self.sa[j] = m, m, False, False

    def near(self, p, reach=40.0, block=None):
        """(distance, unit vector away from the kerb line). block: True or False says on which side points on the line itself lie."""
        p = np.asarray(p, float)
        d, g = np.full(len(p), reach), np.zeros((len(p), 2))
        if self.tree is None or not len(p):
            return d, g
        i, j = self.tree.query_nearest(shapely.points(p), max_distance=reach, all_matches=False)
        a, b = self.seg[j, :2], self.seg[j, 2:]
        ab = b - a
        t = np.clip(((p[i] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        v = p[i] - (a + ab * t[:, None])
        r = np.hypot(*v.T)
        d[i] = r
        side = np.where((v * self.n[j]).sum(1) >= 0, 1.0, -1.0)
        if block is not None:
            side = np.where(r < 0.004, 1.0 if block else -1.0, side)
        nn = self.na[j] * (1 - t)[:, None] + self.nb[j] * t[:, None]
        nn /= np.maximum(np.hypot(*nn.T), 1e-9)[:, None]
        # round a sharp corner the direction turns with the point
        fan = ((t <= 0) & self.sa[j] | (t >= 1) & self.sb[j]) & (r > 0.004)
        g[i] = np.where(fan[:, None], v / np.maximum(r, 1e-9)[:, None], nn * side[:, None])
        return d, g


class Two(np.ndarray):
    """A height field in which two streets may run side by side on different levels, closer than its grid can tell. two: `own`, which level a cell's
    value is on (1 the upper, 2 the lower one, 0 no matter), and `alt`, the other level's height there (ground_surface.level_rim)."""


def two(H, own=None, alt=None):
    H = H.view(Two)
    H.two = (np.load(WORK / "ground_two_own.npy", mmap_mode="r"), np.load(WORK / "ground_two_alt.npy", mmap_mode="r")) if own is None else (own, alt)
    return H


def corners(p):
    fx, fz = np.clip(p[..., 0] - X0, 0, NX - 1.001), np.clip(p[..., 1] - Z0, 0, NZ - 1.001)
    i, k = fx.astype(int), fz.astype(int)
    return i, k, fx - i, fz - k


def side(H, p):
    """Which level each point is on where there are two, 0 elsewhere. The cells that are really paved (own < 3) say it."""
    if getattr(H, "two", None) is None:
        return None
    own = H.two[0]
    i, k, u, v = corners(p)
    W = np.zeros((2,) + u.shape)
    for a, b, w in ((0, 0, (1 - u) * (1 - v)), (0, 1, u * (1 - v)), (1, 0, (1 - u) * v), (1, 1, u * v)):
        o = own[k + a, i + b]
        for s in (1, 2):
            W[s - 1] += w * ((o == s) + 0.02 * (o == s + 2))
    return np.where(W.sum(0) == 0, 0, np.where(W[0] >= W[1], 1, 2))


def bil(H, p, s=None):
    i, k, u, v = corners(p)
    if getattr(H, "two", None) is None:
        return (H[k, i] * (1 - u) + H[k, i + 1] * u) * (1 - v) + (H[k + 1, i] * (1 - u) + H[k + 1, i + 1] * u) * v
    own, alt = H.two
    s = side(H, p) if s is None else s
    out = 0.0
    for a, b, w in ((0, 0, (1 - u) * (1 - v)), (0, 1, u * (1 - v)), (1, 0, (1 - u) * v), (1, 1, u * v)):
        y, o = np.asarray(H[k + a, i + b], float), own[k + a, i + b]
        m = (o > 0) & (s > 0) & ((o - 1) % 2 != s - 1)
        if m.any():
            other = alt[k + a, i + b]
            y = np.where(m & np.isfinite(other), other, y)
        out = out + w * y
    return out


# ---- rounding a kerb line in plan ----------------------------------------------------------------------------------

def smooth_ring(c, keep=None, step=0.25, fillet=0.9):
    """A closed ring (no repeated end) whose corner returns are curves again: the map's chords of a metre become arcs with
    chords of `step`; sharp corners between long sides get a small radius. keep: points that must not move or be rounded."""
    c = np.asarray(c, float)
    n = len(c)
    keep = np.zeros(n, bool) if keep is None else keep
    d = np.roll(c, -1, 0) - c
    ln = np.hypot(*d.T)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = (ang - np.roll(ang, 1) + np.pi) % (2 * np.pi) - np.pi                  # at each point
    before = np.roll(ln, 1)
    # points on an arc: moderate turns with a short side next to them
    arc = ~keep & (np.abs(turn) > 0.03) & (np.abs(turn) < 0.95) & (np.minimum(before, ln) < 3.2)
    # a turn that goes back and forth is not a curve
    out = []
    tan = np.zeros((n, 2))
    u = d / np.maximum(ln, 1e-9)[:, None]
    up = np.roll(u, 1, 0)
    for i in range(n):
        if not arc[i]:
            continue
        a, b = before[i], ln[i]
        if a > 3.2 and b <= 3.2:
            t = up[i]                                                                # leaves the straight along the straight
        elif b > 3.2 and a <= 3.2:
            t = u[i]
        else:
            t = up[i] * b + u[i] * a                                                 # the circle through three points
        tan[i] = t / max(np.hypot(*t), 1e-9)
    cut = {}
    for i in range(n):
        if not arc[i] and not keep[i] and 0.35 < abs(turn[i]) < 2.6 and before[i] > 0.8 and ln[i] > 0.8:
            r = min(fillet, 0.4 * min(before[i], ln[i]) / max(np.tan(abs(turn[i]) / 2), 0.3))
            cut[i] = r * np.tan(abs(turn[i]) / 2)
    for i in range(n):
        j = (i + 1) % n
        p, q = c[i], c[j]
        if i in cut:
            # an arc in place of the corner
            t0, t1, l = up[i], u[i], cut[i]
            r = l / np.tan(abs(turn[i]) / 2)
            m = max(int(np.ceil(abs(turn[i]) * r / step)), 3)
            sg = np.sign(turn[i])
            cen = p - t0 * l + sg * r * np.array([-t0[1], t0[0]])
            a0 = np.arctan2(*(p - t0 * l - cen)[::-1])
            th = a0 + turn[i] * np.arange(m + 1) / m
            out += list(cen + r * np.column_stack([np.cos(th), np.sin(th)]))
        else:
            out.append(p)
        if (arc[i] or arc[j]) and ln[i] < 3.2 and ln[i] > 1.3 * step:
            t0 = tan[i] if arc[i] else u[i]
            t1 = tan[j] if arc[j] else u[i]
            if t0 @ u[i] > 0.6 and t1 @ u[i] > 0.6:
                m = int(np.ceil(ln[i] / step))
                s = (np.arange(1, m) / m)[:, None]
                h = ln[i]
                out += list((2 * s ** 3 - 3 * s ** 2 + 1) * p + (s ** 3 - 2 * s ** 2 + s) * h * t0 + (3 * s ** 2 - 2 * s ** 3) * q + (s ** 3 - s ** 2) * h * t1)
    return np.array(out)


def jogs(c, keep=None, most=2.4):
    """A closed ring (no repeated end) without the hooks where two pieces of the kerb survey, one a little further out than the other, were joined: the
    kerb goes over from one to the other at 40 degrees, as it is built. The square mouths of alleys and garages stay. (ring, how many)"""
    c = np.asarray(c, float)
    n = len(c)
    keep = np.zeros(n, bool) if keep is None else keep
    d = np.roll(c, -1, 0) - c
    ln = np.hypot(*d.T)
    L = ln.sum()
    if n < 6 or L < 40:
        return c, 0
    s = np.r_[0, np.cumsum(ln)]
    d = d / np.maximum(ln, 1e-9)[:, None]

    def at(v):
        v = np.mod(np.asarray(v, float), L)
        i = np.clip(np.searchsorted(s, v, side="right") - 1, 0, n - 1)
        return c[i] + d[i] * (v - s[i])[..., None]

    turn = np.arccos(np.clip((np.roll(d, 1, 0) * d).sum(1), -1, 1))
    got = []
    t = np.arange(0.4, 5.0, 0.1)
    for i in np.flatnonzero(turn > 0.9):
        for way in (1, -1):
            u = c[i] - at(s[i] - way * 3.5)
            lu = np.hypot(*u)
            if lu < 3.35:                                                      # it comes along a straight line
                continue
            u /= lu
            p, q, m = at(s[i] + way * t), at(s[i] + way * (t + 3.5)), at(s[i] + way * (t + 1.75))
            w = q - p
            lw = np.hypot(*w.T)
            w = w / np.maximum(lw, 1e-9)[:, None]
            bend = np.abs((m - p)[:, 0] * w[:, 1] - (m - p)[:, 1] * w[:, 0])
            ok = (lw > 3.25) & (w @ u > 0.82) & (bend < 0.25)
            if not ok.any():
                continue
            k = int(ok.argmax())
            v = p[k] - c[i]
            off, on = float(v[1] * u[0] - v[0] * u[1]), float(v @ u)
            if not 0.25 < abs(off) < most or on < -2.5 or on > 3.0:
                continue
            r = 0.8 * abs(off) + max(-on, 0.0) / 2
            a, b = s[i] - way * r, s[i] + way * (t[k] + r)
            got.append((min(a, b), max(a, b), off * way, turn[i] > 1.75))
            break
    # an alley's mouth goes in and comes out again
    lone = [g for g in got if g[3] or not any(h is not g and h[2] * g[2] < 0 and min((h[0] - g[1]) % L, (g[0] - h[1]) % L) < 10 for h in got)]
    lone.sort()
    out = []
    for g in lone:
        if not any((g[0] - h[0]) % L < h[1] - h[0] + 0.5 or (h[0] - g[0]) % L < g[1] - g[0] + 0.5 for h in out):
            out.append(g)
    if not out:
        return c, 0
    gone, new = np.zeros(n, bool), []
    for a, b, *_ in out:
        inside = np.mod(s[:-1] - a, L) < b - a
        if (inside & keep).any():
            continue
        gone |= inside
        new += [(a % L, at(a)), (b % L, at(b))]
    rows = [(s[i], c[i]) for i in np.flatnonzero(~gone)] + new
    rows.sort(key=lambda r: r[0])
    return np.array([r[1] for r in rows]), len(new) // 2


def crossing(r):
    """Where a ring crosses itself, or None."""
    import re

    p = Polygon(r)
    if p.is_valid:
        return None
    m = re.search(r"\[(\S+) (\S+)\]", shapely.is_valid_reason(p))
    return np.array([float(m[1]), float(m[2])]) if m else np.array(r[0])


def smooth_polygon(g, fixed=None):
    """smooth_ring for every ring; fixed: geometry whose points stay. Where two arcs would cross each other the points about stay as well."""
    def one(r):
        c = np.asarray(r.coords)[:-1]
        near = lambda c: shapely.dwithin(shapely.points(c), fixed, 0.35) if fixed is not None and not fixed.is_empty else np.zeros(len(c), bool)
        c, _ = jogs(c, near(c))
        k = near(c)
        for _ in range(12):
            out = smooth_ring(c, k)
            x = crossing(out)
            if x is None:
                return out
            q = np.hypot(*(c - x).T) < 6
            if not (q & ~k).any():
                break
            k = k | q
        return c

    p = Polygon(one(g.exterior), [one(r) for r in g.interiors if len(r.coords) > 3])
    return p if p.is_valid else g
