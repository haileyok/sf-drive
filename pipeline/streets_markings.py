"""Paint on the road as thin meshes: lane lines, stop lines, crosswalks, arrows, legends, transit and bike lanes, rails.

Triangles are counter-clockwise seen from above (x right, z up). Everything is cut into pieces of about 1 m and laid on the road
surface, 1 to 3 cm above it. Red and green areas are painted only where the aerial image shows the colour.
"""
from __future__ import annotations

import re
from collections import defaultdict

import mapbox_earcut as earcut
import numpy as np

from common import OUT, TILE, tile_id, tiles
from heightfield import H
from sfm import write as write_sfm
from streets_base import base, in_core, layer, log, masks, on_sidewalk, rnd, tree_of, xz
from streets_cross import Aerial
from streets_data import Line, norm_name, osm, right_of, unit

LIFT = {"paint_red": .012, "paint_green": .012, "paint_white": .020, "paint_yellow": .020, "rail": .026}
STEP = 1.0


class Paint:
    def __init__(self):
        self.tri = defaultdict(list)          # material -> arrays (n, 3, 2) of corner positions
        self.m = masks()
        self.len = defaultdict(float)

    def strip(self, mat, left, right, keep_road=True):
        """Quads between two polylines with the same number of points."""
        left, right = np.asarray(left, float), np.asarray(right, float)
        if len(left) < 2:
            return
        a, b, c, d = left[:-1], left[1:], right[1:], right[:-1]
        if keep_road:
            mid = (a + b + c + d) / 4
            ok = (self.m.curb(mid[:, 0], mid[:, 1]) > 0.03) & (self.m.curb(a[:, 0], a[:, 1]) > -0.25) & (self.m.curb(d[:, 0], d[:, 1]) > -0.25)
            a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        self.tri[mat].append(np.stack([a, b, c], 1))
        self.tri[mat].append(np.stack([a, c, d], 1))

    def line(self, mat, e, s0, s1, off, w, dash=None, keep_road=True):
        """A painted line along an edge at `off` metres right of its axis, optionally dashed (on, off lengths)."""
        if s1 - s0 < 0.3:
            return
        if dash is None:
            n = max(2, int(np.ceil((s1 - s0) / STEP)) + 1)
            s = np.linspace(s0, s1, n)
            self.strip(mat, e.at(s, off - w / 2), e.at(s, off + w / 2), keep_road)
            self.len[mat] += s1 - s0
        else:
            on, gap = dash
            k = s0
            while k < s1 - 0.4:
                t = min(k + on, s1)
                s = np.linspace(k, t, max(2, int(np.ceil((t - k) / STEP)) + 1))
                self.strip(mat, e.at(s, off - w / 2), e.at(s, off + w / 2), keep_road)
                self.len[mat] += t - k
                k += on + gap

    def quad(self, mat, c, u, t, lu, lt, keep_road=True):
        """Rectangle centred at c, lu long along u and lt along t."""
        c, u, t = (np.asarray(v, float) for v in (c, u, t))
        if lt >= lu:
            n = max(2, int(np.ceil(lt / STEP)) + 1)
            k = np.linspace(-lt / 2, lt / 2, n)[:, None]
            self.strip(mat, c - u * lu / 2 + t * k, c + u * lu / 2 + t * k, keep_road)
        else:
            n = max(2, int(np.ceil(lu / STEP)) + 1)
            k = np.linspace(-lu / 2, lu / 2, n)[:, None]
            self.strip(mat, c - t * lt / 2 + u * k, c + t * lt / 2 + u * k, keep_road)

    def glyph(self, mat, polys, c, fwd, scale=(1.0, 1.0)):
        """Polygons in (right, forward) metres, placed at c with `fwd` as the reading direction."""
        r = right_of(fwd)
        for ring in polys:
            p = np.asarray(ring, float) * scale
            q = np.asarray(c) + p[:, :1] * r + p[:, 1:] * np.asarray(fwd)
            if (self.m.curb(q[:, 0], q[:, 1]) < 0.05).any():
                return
            i = earcut.triangulate_float64(q, np.array([len(q)], np.uint32)).reshape(-1, 3)
            self.tri[mat].append(q[i])

    def write(self):
        d = OUT / "markings"
        d.mkdir(parents=True, exist_ok=True)
        per = defaultdict(dict)
        for mat, parts in self.tri.items():
            T = np.concatenate(parts)
            area = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
            T = T[np.abs(area) > 1e-6]
            area = area[np.abs(area) > 1e-6]
            T[area < 0] = T[area < 0][:, ::-1]                        # counter-clockwise from above
            c = T.mean(1)
            ij = np.floor(c / TILE).astype(int)
            key = ij[:, 0] * 1000 + ij[:, 1]
            o = np.argsort(key, kind="stable")
            T, key = T[o], key[o]
            for k, a, b in _groups(key):
                per[k][mat] = T[a:b]
        n = size = tris = 0
        for i, j in tiles():
            ms = []
            for mat, T in sorted(per.get(i * 1000 + j, {}).items()):
                v, idx = np.unique(np.round(T.reshape(-1, 2), 3), axis=0, return_inverse=True)
                x, z = v[:, 0], v[:, 1]
                y = H.sample(x, z) + LIFT[mat]
                gx = (H.sample(x + .7, z) - H.sample(x - .7, z)) / 1.4
                gz = (H.sample(x, z + .7) - H.sample(x, z - .7)) / 1.4
                nrm = unit(np.c_[-gx, np.ones(len(x)), -gz])
                ms.append({"name": mat, "material": mat, "position": np.c_[x - i * TILE, y, z - j * TILE], "normal": nrm,
                           "index": idx.reshape(-1, 3)})
                tris += len(T)
            f = d / f"{tile_id(i, j)}.sfm"
            write_sfm(f, ms)
            size += f.stat().st_size
            n += bool(ms)
        log(f"markings: {n} tiles, {tris} triangles, {size / 1e6:.1f} MB", {k: round(v / 1000, 1) for k, v in self.len.items()}, "km of lines")


def _groups(key):
    if not len(key):
        return
    cut = np.r_[0, np.where(np.diff(key))[0] + 1, len(key)]
    for a, b in zip(cut[:-1], cut[1:]):
        yield int(key[a]), a, b


# ------------------------------------------------------------------ letters and symbols, in a box 1 wide and 1 high

def _bar(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _slant(x0, y0, x1, y1, w):
    return [(x0, y0), (x0 + w, y0), (x1 + w, y1), (x1, y1)]


W = 0.24        # stroke width over the letter's width
V = 0.11        # stroke height over the letter's height, as the letters are stretched along the road
FONT = {
    "S": [_bar(0, 1 - V, 1, 1), _bar(0, .5, W, 1 - V), _bar(0, .5 - V / 2, 1, .5 + V / 2), _bar(1 - W, V, 1, .5), _bar(0, 0, 1, V)],
    "T": [_bar(0, 1 - V, 1, 1), _bar(.5 - W / 2, 0, .5 + W / 2, 1 - V)],
    "O": [_bar(0, 0, W, 1), _bar(1 - W, 0, 1, 1), _bar(W, 0, 1 - W, V), _bar(W, 1 - V, 1 - W, 1)],
    "P": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, .45, 1, .45 + V), _bar(1 - W, .45 + V, 1, 1 - V)],
    "B": [_bar(0, 0, W, 1), _bar(W, 1 - V, .92, 1), _bar(W, .47, .92, .47 + V), _bar(W, 0, .92, V), _bar(.92 - W, V, 1, .47), _bar(.92 - W, .47 + V, 1, 1 - V)],
    "U": [_bar(0, 0, W, 1), _bar(1 - W, 0, 1, 1), _bar(W, 0, 1 - W, V)],
    "N": [_bar(0, 0, W, 1), _bar(1 - W, 0, 1, 1), [(W, 1), (W, .72), (1 - W, 0), (1 - W, .28)]],
    "L": [_bar(0, 0, W, 1), _bar(W, 0, 1, V)],
    "Y": [_bar(.5 - W / 2, 0, .5 + W / 2, .48), [(0, 1), (.5 - W / 2, .48), (.5 + W / 2, .48), (W, 1)], [(1 - W, 1), (.5 - W / 2, .48), (.5 + W / 2, .48), (1, 1)]],
    "A": [[(0, 0), (W, 0), (.5 + W / 2, 1), (.5 - W / 2, 1)], [(1 - W, 0), (1, 0), (.5 + W / 2, 1), (.5 - W / 2, 1)], _bar(.24, .28, .76, .28 + V)],
    "X": [_slant(0, 0, 1 - W, 1, W), _slant(1 - W, 0, 0, 1, W)],
    "I": [_bar(.5 - W / 2, 0, .5 + W / 2, 1)],
    "K": [_bar(0, 0, W, 1), [(W, .42), (W, .62), (1 - W, 1), (1, 1), (W + .16, .5)], [(W + .05, .53), (W + .25, .62), (1, 0), (1 - W, 0)]],
    "E": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, .5 - V / 2, .85, .5 + V / 2), _bar(W, 0, 1, V)],
    "C": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, 0, 1, V)],
    "R": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, .45, 1, .45 + V), _bar(1 - W, .45 + V, 1, 1 - V), [(.4, .45), (.65, .45), (1, 0), (1 - W, 0)]],
    "H": [_bar(0, 0, W, 1), _bar(1 - W, 0, 1, 1), _bar(W, .5 - V / 2, 1 - W, .5 + V / 2)],
    "W": [_bar(0, 0, W * .8, 1), _bar(1 - W * .8, 0, 1, 1), _bar(.5 - W * .4, 0, .5 + W * .4, .7), _bar(W * .8, 0, 1 - W * .8, V)],
    "D": [_bar(0, 0, W, 1), _bar(W, 0, .85, V), _bar(W, 1 - V, .85, 1), _bar(1 - W, V, 1, 1 - V)],
    "G": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, 0, 1, V), _bar(1 - W, V, 1, .5), _bar(.55, .42, 1 - W, .5)],
    "F": [_bar(0, 0, W, 1), _bar(W, 1 - V, 1, 1), _bar(W, .5 - V / 2, .85, .5 + V / 2)],
    "M": [_bar(0, 0, W * .8, 1), _bar(1 - W * .8, 0, 1, 1), [(W * .8, 1), (W * .8, .7), (.5, .3), (.5, .6)], [(.5, .6), (.5, .3), (1 - W * .8, .7), (1 - W * .8, 1)]],
}


def word(text, w, h, gap=.32):
    """Polygons of a word, centred, letters w wide and h long."""
    n = len(text)
    tot = n * w + (n - 1) * w * gap
    out = []
    for i, ch in enumerate(text):
        x0 = -tot / 2 + i * w * (1 + gap)
        for p in FONT.get(ch, ()):
            out.append([(x0 + a * w, b * h) for a, b in p])
    return out


def _curve(pts, w):
    """Ribbon along points, as a list of quads."""
    p = np.asarray(pts, float)
    t = unit(np.gradient(p, axis=0))
    n = np.c_[t[:, 1], -t[:, 0]] * w / 2
    a, b = p - n, p + n
    return [[tuple(b[i]), tuple(b[i + 1]), tuple(a[i + 1]), tuple(a[i])] for i in range(len(p) - 1)]


def arrow(turn: str):
    """Lane-use arrow about 3 m long; origin at its tail."""
    out = []
    if "through" in turn or turn == "":
        out += [_bar(-.08, 0, .08, 2.1), [(-.28, 1.9), (.28, 1.9), (0, 3.0)]]
    for name, k in (("left", -1), ("right", 1)):
        if name in turn:
            y0 = .55 if "through" in turn else 0
            a = np.linspace(0, np.pi / 2, 5)
            bend = [(k * (.55 - .55 * np.cos(x)), y0 + .75 + .55 * np.sin(x)) for x in a]
            out += _curve([(0, y0), (0, y0 + .4), *bend, (k * .75, y0 + 1.3)], .16)
            y = y0 + 1.3
            out.append([(k * .70, y - .30), (k * 1.32, y), (k * .70, y + .30)])
    return out


def bicycle():
    out = []
    a = np.linspace(0, 2 * np.pi, 13)
    for cx in (-.38, .38):          # wheels, stretched along the road
        out += _curve([(cx + .25 * np.cos(t), .42 + .42 * np.sin(t)) for t in a], .075)
    out += _curve([(-.38, .42), (-.12, 1.0), (.26, 1.0)], .07) + _curve([(-.12, 1.0), (.02, .42), (-.38, .42)], .06)
    out += _curve([(.02, .42), (.26, 1.0)], .06) + _curve([(.38, .42), (.24, 1.2), (.36, 1.24)], .07) + _curve([(-.12, 1.0), (-.17, 1.18)], .07)
    out.append(_bar(-.28, 1.14, -.06, 1.22))
    return out


CHEVRON = [_slant(-.5, 0, -.08, .42, .16), [(.5, 0), (.34, 0), (-.08, .42), (.08, .42)], _slant(-.5, .32, -.08, .74, .16), [(.5, .32), (.34, .32), (-.08, .74), (.08, .74)]]


# ------------------------------------------------------------------ colour of the lanes in the aerial image

def tint(im, e, lo, hi, s):
    """(red, green) paint strength of the strip lo..hi right of the axis at arc lengths s, against the whole road there."""
    k = np.linspace(lo + .4, hi - .4, 4)
    c = np.stack([im.rgb(*e.at(s, o).T) for o in k], 1)                   # n, 4, 3
    c = np.nanmedian(c, 1)
    sm = c.sum(1)
    return c[:, 0] / np.maximum((c[:, 1] + c[:, 2]) / 2, 1), c[:, 1] / np.maximum((c[:, 0] + c[:, 2]) / 2, 1), sm


def _smooth(ok, fill=3, drop=2):
    """Close short holes and drop short runs in a row of booleans."""
    from scipy.ndimage import binary_closing, binary_opening
    ok = binary_closing(np.pad(ok, fill), np.ones(fill)).astype(bool)[fill:-fill]
    return binary_opening(np.pad(ok, drop), np.ones(drop)).astype(bool)[drop:-drop]


def lanes(P: Paint, g, im, ctl, stat):
    m = masks()
    city_red = _city_transit()
    meters = xz([r for r in layer("meters") if r["on_offstreet_type"] == "ON" and r["active_meter_flag"] in ("M", "P", "T")])
    mt = tree_of(meters)
    for e in g.edges:
        L = e.line.len
        if e.level or not e.onroad or not in_core(e.p, 10).any() or getattr(e, "internal", False):
            continue
        a, b = e.trim[0], L - e.trim[1]
        if b - a < 2:
            continue
        ends = [ctl.get((e.id, 0), "none"), ctl.get((e.id, 1), "none")]
        # ---- coloured lanes
        s = np.arange(a + 1, b - .5, 2.0)
        for ln in e.lanes:
            lo, hi = ln.offset - ln.width / 2, ln.offset + ln.width / 2
            if ln.kind == "bus" and len(s) > 2:
                r, gr, sm = tint(im, e, lo, hi, s)
                dark = sm < 190
                red = r > 1.09
                share = red[~dark].mean() if (~dark).sum() > 3 else np.nan
                paint = share > .4 if np.isfinite(share) else (red.mean() > .3 or (e.id in city_red or e.cls == "busway"))
                ln.red = bool(paint)
                stat["transit lane edges red"] += bool(paint)
                stat["transit lane edges not red"] += not paint
                if paint:
                    P.line("paint_red", e, a, b, ln.offset, ln.width - .22)
            elif ln.kind == "drive" and e.id in city_red and len(s) > 3 and e.rank <= 4:
                # the city lists a transit lane that OSM's tags miss
                r, gr, sm = tint(im, e, lo, hi, s)
                if (r > 1.12).mean() > .6:
                    ln.kind, ln.red = "bus", True
                    P.line("paint_red", e, a, b, ln.offset, ln.width - .22)
                    stat["transit lanes found in the aerial"] += 1
            elif ln.kind == "bike" and len(s) > 2:
                r, gr, sm = tint(im, e, lo - .2, hi + .2, s)
                ok = _smooth(gr > 1.055)
                for i, j in _runs(ok):
                    P.line("paint_green", e, s[i] - 1, min(s[j - 1] + 1, b), ln.offset, ln.width - .15)
                    stat["m of green bike lane"] += int(s[j - 1] - s[i] + 2)
        if e.marked:
            _lines(P, e, a, b, ends, stat)
        # ---- meters: a T where two stalls meet
        for ln in e.lanes:
            if ln.kind != "parking":
                continue
            side = 1 if ln.offset > e.shift else -1
            pk = e.parking.get(side)
            if pk and pk["type"] == "parallel":
                outer = e.at(np.array([L / 2]), np.array([ln.offset + side * (ln.width / 2 + .3)]))[0]
                ids = mt.query_ball_point(outer, L / 2 + 4)
                if len(ids) < 3:
                    continue
                sm, off, _ = e.line.project(meters[ids])
                sm = np.sort(sm[np.abs(off - (ln.offset + side * ln.width / 2)) < 1.8])
                edge = ln.offset - side * ln.width / 2
                for k in sm:
                    if a + 1 < k < b - 1:
                        q, t = e.at(np.array([k]), np.array([edge + side * .55]))[0], e.line.tan(k)
                        P.quad("paint_white", q, right_of(t), t, 1.1, .1)
                        P.quad("paint_white", e.at(np.array([k]), np.array([edge]))[0], right_of(t), t, .1, .7)
                        stat["parking stall marks"] += 1
            elif pk and pk["type"] in ("perp", "diag") and e.marked:
                w = pk["depth"]
                for k in np.arange(a + 3, b - 3, 2.75):
                    t = e.line.tan(k)
                    r = right_of(t) * side
                    go = t * (1 if side == 1 or e.oneway else -1)
                    ang = np.pi / 2 if pk["type"] == "perp" else np.radians(52)
                    d = go * np.cos(ang) + r * np.sin(ang)
                    c = e.at(np.array([k]), np.array([ln.offset]))[0]
                    P.quad("paint_white", c, right_of(d), d, .1, w * .9 / np.sin(ang))


def _runs(ok):
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _lines(P, e, a, b, ends, stat):
    """Lines between neighbouring lanes."""
    ls = e.lanes
    for l, r in zip(ls, ls[1:]):
        off = l.offset + l.width / 2
        k = {l.kind, r.kind}
        road = {"drive", "bus", "both"}
        if l.kind in road and r.kind in road:
            if "both" in k:
                inner = -1 if l.kind == "both" else 1
                P.line("paint_yellow", e, a, b, off - inner * .1 * -1, .10)
                P.line("paint_yellow", e, a, b, off + inner * .1, .10, (2.1, 5.2))
            elif l.dir != r.dir:
                P.line("paint_yellow", e, a, b, off - .11, .10)
                P.line("paint_yellow", e, a, b, off + .11, .10)
                stat["m of double yellow"] += int(b - a)
            elif l.kind != r.kind:
                P.line("paint_white", e, a, b, off, .15, None if rnd("bl", e.id) < .75 else (2.1, 5.2))
            else:
                # solid for the last stretch before a signal or a stop, dashed before
                sa = a + (14 if l.dir == -1 and ends[0] == "signal" else 0)
                sb = b - (14 if l.dir == 1 and ends[1] == "signal" else 0)
                if sb - sa < 10:
                    P.line("paint_white", e, a, b, off, .10)
                else:
                    P.line("paint_white", e, a, sa, off, .10)
                    P.line("paint_white", e, sb, b, off, .10)
                    P.line("paint_white", e, sa + 2.6, sb - .5, off, .10, (2.13, 5.18))
                stat["m of lane lines"] += int(b - a)
        elif "bike" in k and (k & road):
            side = l if l.kind == "bike" else r
            arr = b if side.dir == 1 else a
            ctrl = ends[1 if side.dir == 1 else 0]
            if ctrl != "none" and b - a > 34:           # broken where turning cars merge
                lo, hi = (a, b - 15) if side.dir == 1 else (a + 15, b)
                P.line("paint_white", e, lo, hi, off, .15)
                P.line("paint_white", e, b - 15 if side.dir == 1 else a, b if side.dir == 1 else a + 15, off, .15, (1.2, 1.2))
            else:
                P.line("paint_white", e, a, b, off, .15)
        elif k == {"bike", "parking"}:
            P.line("paint_white", e, a, b, off, .10)
            if e.bike.get(1 if off > e.shift else -1) == "track":      # buffer with cross-hatching beside separated bikeways
                bk = l if l.kind == "bike" else r
                sgn = 1 if l.kind == "bike" else -1
                in_off = bk.offset + sgn * (bk.width / 2 - .75)
                P.line("paint_white", e, a, b, in_off, .10)
                for s in np.arange(a + 2, b - 2, 3.0):
                    q, t = e.at(np.array([s]), np.array([(off + in_off) / 2]))[0], e.line.tan(s)
                    d = unit(t + right_of(t))
                    P.quad("paint_white", q, right_of(d), d, .12, .95)
        elif "parking" in k and (k & road) and e.rank <= 3:
            pass


def _city_transit():
    """Edges beside which the city's layer has a permanent transit lane."""
    import shapely
    g, _ = base()
    pts, ang = [], []
    for r in layer("transit_lanes"):
        if r["g"] is None or r.get("status") != "Existing permanent transit lanes":
            continue
        for part in shapely.get_parts(r["g"]):
            ln = Line(shapely.get_coordinates(part))
            if ln.len > 1:
                s = np.arange(0, ln.len, 6.0)
                pts.append(ln.at(s))
                ang.append(ln.tan(s, 3))
    tr, ang = tree_of(np.concatenate(pts)), np.concatenate(ang)
    out = set()
    for e in g.edges:
        s = np.linspace(e.line.len * .2, e.line.len * .8, 5)
        d, k = tr.query(e.line.at(s))
        if ((d < 14) & (np.abs((ang[k] * e.line.tan(s)).sum(1)) > .9)).mean() > .6:
            out.add(e.id)
    return out


# ------------------------------------------------------------------ junctions

def junctions(P: Paint, g, bands, ctl, stat):
    for b in bands:
        if not b["style"] or not in_core([b["c"]], 15)[0]:
            continue
        mat = "paint_yellow" if b["color"] == "yellow" else "paint_white"
        u, t, w = b["u"], b["t"], b["w"]
        lo, hi = b["a"], b["b"]
        stat[f"crosswalks {b['style']} {b['color']}"] += 1
        cosang = abs(u @ np.array([t[1], -t[0]]))              # skewed crossings keep their bars parallel to the traffic
        if b["style"] in ("bars", "ladder"):
            pitch = 1.22
            n = max(2, int((hi - lo - .5) / pitch))
            for k in range(n + 1):
                c = b["c"] + u * (lo + .3 + (hi - lo - .6) * k / n)
                P.quad(mat, c, right_of(t), t, .6 * cosang, w)
        if b["style"] in ("lines", "ladder"):
            for sgn in (-1, 1):
                c = b["c"] + u * (lo + hi) / 2 + t * sgn * (w / 2 - .15)
                n = right_of(u)
                P.quad(mat, c, u, n, hi - lo, .3)
    arrows = [r for r in g.approaches if r.inbound and r.edge.level == 0 and r.edge.onroad and in_core([r.pos(0)], 10)[0]]
    for a in arrows:
        e = a.edge
        c = ctl.get((e.id, a.end), "none")
        sg = 1 if a.end == 1 else -1
        if c in ("signal", "stop"):
            own = [ln for ln in e.lanes if ln.kind in ("drive", "bus", "bike") and (ln.dir == sg or getattr(e, "single", False))]
            if own:
                lo = min(ln.offset - ln.width / 2 for ln in own)
                hi = max(ln.offset + ln.width / 2 for ln in own)
                if getattr(e, "single", False) and not e.oneway:       # two-way in one lane: the bar covers the right half
                    lo, hi = (e.shift, hi) if sg == 1 else (lo, e.shift)
                painted = c == "signal" or (a.band is not None and a.band["style"]) or e.rank <= 5 or rnd("bar", e.id, a.end) < .8
                if painted and e.cls != "service":
                    q = e.at(np.array([a.stop]), np.array([(lo + hi) / 2]))[0]
                    P.quad("paint_white", q, a.right, a.dir, hi - lo - .15, .30)
                    stat["stop lines"] += 1
        # STOP on the road, where a stop sign is all there is
        if c == "stop" and e.line.len > 30 and e.cls != "service" and (e.rank <= 5 or a.band is None or not a.band["style"]) and rnd("STOP", e.id, a.end) < .75:
            ln = max(a.lanes, key=lambda ln: ln.offset * sg)
            q = a.pos(4.2, ln.offset * sg if not getattr(e, "single", False) else e.shift * sg + min(e.width / 4, 1.6))
            P.glyph("paint_white", word("STOP", .40, 2.4), q, a.dir)
            stat["STOP legends"] += 1
        for ln in a.lanes:
            q0 = ln.offset * sg
            if ln.turn and ln.turn not in ("through",) or ln.turn == "through" and any("left" in x.turn or "right" in x.turn for x in a.lanes):
                t = ln.turn.replace("slight_", "").replace("merge_to_left", "").replace("merge_to_right", "").replace("sharp_", "")
                if not t:
                    continue
                for back in (5.5, 24.0):
                    if e.line.len - e.trim[0] - e.trim[1] > back + 6 and e.marked:
                        P.glyph("paint_white", arrow(t), a.pos(back + 3.0, q0), a.dir, (1.05, 1.05))
                        stat["turn arrows"] += 1


def legends(P: Paint, g, stat):
    """BUS TAXI ONLY on transit lanes, bicycles on bike lanes, sharrows, KEEP CLEAR at fire stations."""
    shar = [r for r in layer("bike_network") if r["g"] is not None and str(r.get("sharrow")) == "1"]
    import shapely
    pts = np.concatenate([Line(shapely.get_coordinates(r["g"])).at(np.arange(0, max(Line(shapely.get_coordinates(r["g"])).len, .1), 5.0)) for r in shar])
    st = tree_of(pts)
    for e in g.edges:
        if e.level or not e.onroad or getattr(e, "internal", False) or not in_core(e.p, 5).any():
            continue
        a, b = e.trim[0], e.line.len - e.trim[1]
        if b - a < 14:
            continue
        for ln in e.lanes:
            d = 1 if ln.dir >= 0 else -1
            def at(s):
                t = e.line.tan(s) * d
                return e.at(np.array([s]), np.array([ln.offset]))[0], t
            if ln.kind == "bus" and e.cls != "busway":
                n = max(1, int((b - a) / 55))
                for k in range(n):
                    s = a + (b - a) * (k + .5) / n
                    words = ["BUS", "TAXI", "ONLY"] if ln.width > 2.6 else ["BUS", "ONLY"]
                    for i, wd in enumerate(words):                   # read from near to far
                        q, t = at(np.clip(s + d * (i * 3.6 - 3.6), a, b))
                        P.glyph("paint_white", word(wd, .42, 2.3), q, t)
                    stat["BUS TAXI ONLY"] += 1
            elif ln.kind == "bike":
                n = max(1, int((b - a) / 45))
                for k in range(n):
                    s = a + 5 + (b - a - 10) * ((k + .15) / n) if d == 1 else b - 5 - (b - a - 10) * ((k + .15) / n)
                    q, t = at(s)
                    P.glyph("paint_white", bicycle(), q, t, (.95, 1.25))
                    q, t = at(np.clip(s + d * 2.4, a, b))
                    P.glyph("paint_white", arrow("through"), q, t, (.8, .6))
                    stat["bike symbols"] += 1
        if not any(ln.kind == "bike" for ln in e.lanes) and e.cls != "service":
            mid = e.line.at((a + b) / 2)
            if st.query(mid)[0] < 9 and b - a > 25:
                own = {}
                for ln in e.lanes:
                    if ln.kind == "drive":
                        k = ln.dir
                        if k not in own or ln.offset * k > own[k].offset * k:
                            own[k] = ln
                for ln in own.values():
                    n = max(1, int((b - a) / 50))
                    for k in range(n):
                        s = a + (b - a) * (k + .35) / n if ln.dir == 1 else b - (b - a) * (k + .35) / n
                        q, t = e.at(np.array([s]), np.array([ln.offset]))[0], e.line.tan(s) * ln.dir
                        P.glyph("paint_white", bicycle(), q, t, (.95, 1.25))
                        P.glyph("paint_white", CHEVRON, q + t * 1.9, t, (1.0, 1.2))
                        stat["sharrows"] += 1


def rails(P: Paint, stat):
    m = masks()
    for w in osm()["rail"]:
        t = w["t"]
        if t.get("tunnel") not in (None, "no") or t.get("bridge") == "yes" or str(t.get("layer", "0")).startswith("-") or t["railway"] == "rail":
            continue
        ln = Line(w["p"])
        if ln.len < 2:
            continue
        cable = "able" in str(t.get("name", "")) + str(t.get("operator", "")) + str(t.get("network", "")) or t.get("gauge") == "1067"
        half = .533 if cable else .7175
        s = np.linspace(0, ln.len, max(2, int(ln.len / STEP) + 1))
        q, r = ln.at(s), right_of(ln.tan(s, 2.5))
        if not in_core(q, 5).any():
            continue
        for off, wd in ((-half, .07), (half, .07), *(((0, .035),) if cable else ())):
            P.strip("rail", q + r * (off - wd / 2), q + r * (off + wd / 2), keep_road=False)
        stat["m of cable car track" if cable else "m of tram track"] += int(ln.len)


def controls():
    """(edge id, end) -> 'signal' | 'stop'."""
    from streets_signals import plans
    from streets_signs import stops
    ctl = {}
    for s in stops():
        if s["a"] is not None:
            ctl[s["a"].edge.id, s["a"].end] = "stop"
    for s in plans():
        for a in s["aps"]:
            if a.inbound:
                ctl[a.edge.id, a.end] = "signal"
    return ctl


def run():
    g, bands = base()
    stat = defaultdict(int)
    P, im, ctl = Paint(), Aerial(), controls()
    lanes(P, g, im, ctl, stat)
    junctions(P, g, bands, ctl, stat)
    legends(P, g, stat)
    rails(P, stat)
    P.write()
    log("paint", dict(stat))


if __name__ == "__main__":
    run()
