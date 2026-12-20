"""What the aerial image says about the paint on each block: where the lane lines run, and which lanes are red or green.

The lane layout from OSM's tags is right in number and order but its boundaries are only estimates. The lines themselves are
visible as faint ridges in the image once they are averaged along the block, so every boundary moves (up to 1.6 m) to its ridge.
Colours are measured against what plain asphalt looks like at the same brightness, because shadows are blue.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely

from common import WORK
from streets_data import ROAD_SRC, Line, cached, layer, log, tree_of

DS, DO = 1.2, 0.15          # sampling along and across the street


def _ratios(c):
    """(luminance, redness, greenness, yellowness) of colours."""
    r, g, b = np.moveaxis(c, -1, 0)
    lum = (r + g + b) / 3
    return lum, r / np.maximum((g + b) / 2, 1), g / np.maximum((r + b) / 2, 1), ((r + g) / 2 - b) / np.maximum(lum, 1)


class Neutral:
    """Median redness, greenness and yellowness of plain road as a function of brightness."""

    def __init__(self, samples):
        lum, *ch = _ratios(np.concatenate(samples))
        self.x = np.arange(30, 240, 10.0)
        self.y = []
        for v in ch:
            med = [np.median(v[(lum > x - 8) & (lum < x + 8)]) if ((lum > x - 8) & (lum < x + 8)).sum() > 200 else np.nan for x in self.x]
            med = np.array(med)
            ok = ~np.isnan(med)
            self.y.append(np.interp(self.x, self.x[ok], med[ok]))

    def __call__(self, c):
        lum, r, g, y = _ratios(c)
        n = [np.interp(lum, self.x, v) for v in self.y]
        return lum, r / n[0], g / n[1], y - n[2]


def _grid(im, e):
    a, b = e.trim[0] + 1.0, e.line.len - e.trim[1] - 1.0
    if b - a < 12 or e.width < 4:
        return None
    s = np.arange(a, b, DS)
    o = np.arange(e.shift - e.width / 2 + .2, e.shift + e.width / 2 - .2, DO)
    t = e.line.tan(s)
    p = e.line.at(s)
    r = np.c_[t[:, 1], -t[:, 0]]
    X = p[:, None] + r[:, None] * o[None, :, None]
    return s, o, im.rgb(X[..., 0], X[..., 1])


def fit(g, im) -> dict:
    """edge id -> {offsets: new lane boundaries, red: {lane index: [(s0, s1)]}, green: same, yellow: strength of the centre line}"""
    def make():
        es = [e for e in g.edges if e.level == 0 and e.onroad and e.lanes and not getattr(e, "internal", False) and e.cls != "service"]
        rng = np.random.default_rng(1)
        samp = []
        for k in rng.choice(len(es), min(1500, len(es)), replace=False):
            e = es[k]
            if any(ln.kind in ("bus", "bike") for ln in e.lanes):
                continue
            q = _grid(im, e)
            if q is None or np.isnan(q[2]).any():
                continue
            samp.append(q[2][::3, ::4].reshape(-1, 3))
        ne = Neutral(samp)
        out = {}
        for e in es:
            q = _grid(im, e)
            if q is None or np.isnan(q[2]).any():
                continue
            s, o, c = q
            lum, red, green, yel = ne(c)
            out[e.id] = _edge(e, s, o, lum, red, green, yel)
        return out
    here = Path(__file__)
    return cached("paint", make, [here, here.with_name("streets_graph.py"), here.with_name("streets_cross.py"), here.with_name("streets_base.py"),
                                  WORK / "aerial_core.npy", *ROAD_SRC])


def _ridge(v, k):
    """How much each column stands out from the columns k steps to both sides, averaged along the street without the outliers."""
    pad = np.pad(v, ((0, 0), (k, k)), mode="edge")
    d = v - (pad[:, :-2 * k] + pad[:, 2 * k:]) / 2
    d = np.sort(d, axis=0)
    n = len(d)
    return d[n // 8: n - n // 8].mean(0) if n >= 8 else d.mean(0)


def _edge(e, s, o, lum, red, green, yel):
    ls = e.lanes
    b0 = np.array([ls[0].offset - ls[0].width / 2] + [ln.offset + ln.width / 2 for ln in ls])
    white = _ridge(np.clip(lum, 0, np.median(lum, axis=1, keepdims=True) + 40), 5) / 3.0       # about 1 for a clear dashed line
    yellow = _ridge(np.clip(yel, -.1, .25), 5) / .02
    # colour edges: the jump in redness or greenness over 0.9 m
    rm, gm = np.median(red, axis=0), np.median(green, axis=0)
    jump = lambda v: np.interp(o, o, (np.interp(o + .45, o, v) - np.interp(o - .45, o, v)))         # noqa: E731
    jr, jg = jump(rm) / .05, jump(gm) / .04
    dl = np.arange(-1.65, 1.651, DO)
    gain, inner = [], []
    for i, (l, r) in enumerate(zip(ls, ls[1:])):
        kinds = {l.kind, r.kind}
        x = b0[i + 1] + dl
        f = lambda v: np.interp(x, o, v, left=0, right=0)           # noqa: E731
        if kinds <= {"drive", "bus", "both"} and (l.dir != r.dir):
            v = 1.2 * f(yellow) + .3 * f(white)
        else:
            v = f(white)
        if l.kind == "bus" and r.kind != "bus":
            v = v - f(jr)
        elif r.kind == "bus" and l.kind != "bus":
            v = v + f(jr)
        if l.kind == "bike":
            v = v - f(jg)
        elif r.kind == "bike":
            v = v + f(jg)
        if kinds == {"parking", "drive"}:
            v = v * .5                          # rarely painted
        gain.append(np.clip(v, -1, 3))
        inner.append(i + 1)
    res = {"offsets": b0.copy(), "yellow": 0.0, "white": 0.0, "red": {}, "green": {}}
    if gain:
        w0 = np.diff(b0)
        lo = [1.35 if ln.kind == "bike" else 1.9 if ln.kind == "parking" else 2.45 for ln in ls]
        lo = [min(a, w) for a, w in zip(lo, w0)]
        cost = gain[0] - .35 * dl ** 2
        cost = np.where(w0[0] + dl >= lo[0], cost, -1e9)
        back = []
        for i in range(1, len(gain)):
            dw = dl[None, :] - dl[:, None]                    # change of the width of lane i
            m = cost[:, None] - .5 * dw ** 2 + np.where(w0[i] + dw >= lo[i], 0, -1e9)
            back.append(m.argmax(0))
            cost = m.max(0) + gain[i] - .12 * dl ** 2
        cost = cost - .15 * dl ** 2 + np.where(w0[-1] - dl >= lo[-1], 0, -1e9)
        k = int(cost.argmax())
        pick = [k]
        for m in back[::-1]:
            k = int(m[k])
            pick.append(k)
        pick = pick[::-1]
        if cost.max() > -1e8:
            for i, k in zip(inner, pick):
                res["offsets"][i] = b0[i] + dl[k]
    b = res["offsets"]
    for i, (l, r) in enumerate(zip(ls, ls[1:])):
        if {l.kind, r.kind} <= {"drive", "bus", "both"}:
            if l.dir != r.dir:
                res["yellow"] = max(res["yellow"], float(np.interp(b[i + 1], o, yellow)))
            else:
                res["white"] = max(res["white"], float(np.interp(b[i + 1], o, white)))
    if len(ls) == 1 or not any(l.dir != r.dir and {l.kind, r.kind} <= {"drive", "bus", "both"} for l, r in zip(ls, ls[1:])):
        mid = np.abs(o - e.shift) < 1.5
        res["yellow"] = float(yellow[mid].max()) if mid.any() else 0.0
    for i, ln in enumerate(ls):
        sel = (o > b[i] + .45) & (o < b[i + 1] - .45)
        if not sel.any():
            continue
        if ln.kind in ("drive", "bus"):
            ok = _smooth(np.median(red[:, sel], axis=1) > 1.075, 9, 7)
            res["red"][i] = [(float(s[p]) - 1, float(s[q - 1]) + 1) for p, q in _runs(ok)]
        elif ln.kind == "bike":
            ok = _smooth(np.median(green[:, sel], axis=1) > 1.045, 5, 3)
            res["green"][i] = [(float(s[p]) - .6, float(s[q - 1]) + .6) for p, q in _runs(ok)]
    return res


def _runs(ok):
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _smooth(ok, fill, drop):
    """Close short holes and drop short runs in a row of booleans."""
    from scipy.ndimage import binary_closing, binary_opening
    ok = binary_closing(np.pad(ok, fill), np.ones(fill)).astype(bool)[fill:-fill]
    return binary_opening(np.pad(ok, drop), np.ones(drop)).astype(bool)[drop:-drop]


def city_transit(g) -> set:
    """Edges beside which the city's layer has a permanent transit lane."""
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


def apply(g, im) -> dict:
    """Move the lanes of the graph onto the paint and note the colours on each lane (`red`, `green`: stretches along the edge)."""
    F = fit(g, im)
    moved, n = [], {"red lanes": 0, "green lanes": 0, "drive lanes that turned out to be transit lanes": 0, "blocks with a centre line that no tag had": 0}
    listed = city_transit(g)
    known = {e.name for e in g.edges if e.name and any(ln.kind == "bus" for ln in e.lanes)}
    for e in g.edges:
        r = F.get(e.id)
        e.seen = r
        for ln in e.lanes:
            ln.red, ln.green = [], []
        if r is None:
            continue
        b = r["offsets"]
        L = e.line.len - e.trim[0] - e.trim[1]
        for i, ln in enumerate(e.lanes):
            moved.append(abs((b[i] + b[i + 1]) / 2 - ln.offset))
            ln.offset, ln.width = float((b[i] + b[i + 1]) / 2), float(b[i + 1] - b[i])
            ln.red, ln.green = r["red"].get(i, []), r["green"].get(i, [])
            share = sum(q - p for p, q in ln.red) / max(L, 1)
            if ln.kind == "drive" and share < .5:
                ln.red = []                             # a red truck, a brick crossing
            elif ln.kind == "drive" and (e.id in listed or e.name in known and share > .75) and 2 <= e.rank <= 5 and share > .6:
                ln.kind = "bus"
                n["drive lanes that turned out to be transit lanes"] += 1
            elif ln.kind == "drive":
                ln.red = []                             # brick, or a rusty patch between cable car rails
            n["red lanes"] += bool(ln.red)
            n["green lanes"] += bool(ln.green)
        if not e.marked and not e.oneway and not getattr(e, "single", False) and r["yellow"] > .85 and e.width > 7:
            e.marked = True
            n["blocks with a centre line that no tag had"] += 1
    n["blocks whose centre line now meets the next one"] = _chain(g)
    log("lanes moved onto the paint, metres at 50/75/90/98%:", np.percentile(moved, [50, 75, 90, 98]).round(2), n)
    return F


def _centre(e):
    """Index and offset of the boundary between the two directions, or None."""
    ls = e.lanes
    k = [i for i in range(1, len(ls)) if ls[i - 1].dir != ls[i].dir and {ls[i - 1].kind, ls[i].kind} <= {"drive", "bus"}]
    return (k[0], ls[k[0]].offset - ls[k[0]].width / 2) if len(k) == 1 else None


def _chain(g):
    """Where a block is split in the middle, the piece whose centre line is hard to see takes the offset of its neighbour."""
    n = 0
    for _ in range(3):
        for node, es in g.inc.items():
            es = [(e, k) for e, k in es if e.cls != "service"]
            if len(es) != 2 or es[0][0] is es[1][0] or es[0][0].name != es[1][0].name:
                continue
            (e, ke), (f, kf) = es
            if e.oneway or f.oneway or not (e.marked and f.marked and e.seen and f.seen):
                continue
            a, b = e.seen["yellow"], f.seen["yellow"]
            if min(a, b) > .45 or max(a, b) < .2:
                continue
            if a > b:
                (e, ke), (f, kf) = (f, kf), (e, ke)           # e is the one to move
            ce, cf = _centre(e), _centre(f)
            if ce is None or cf is None:
                continue
            want = cf[1] if ke != kf else -cf[1]               # pieces drawn towards each other have opposite sides
            if not .12 < abs(want - ce[1]) < 2.6:
                continue
            i, ls = ce[0], e.lanes
            x = np.array([ls[0].offset - ls[0].width / 2] + [ln.offset + ln.width / 2 for ln in ls])
            y = np.interp(x, [x[0], x[i], x[-1]], [x[0], want, x[-1]])
            w = np.diff(y)
            if any(v < (2.3 if ln.kind in ("drive", "bus") else 1.3) for v, ln in zip(w, ls)):
                continue
            for j, ln in enumerate(ls):
                ln.offset, ln.width = float((y[j] + y[j + 1]) / 2), float(w[j])
            n += 1
    return n


if __name__ == "__main__":
    from streets_base import base
    g, _ = base()
    for nm, sel in (("marked two-way", lambda e: e.marked and not e.oneway), ("unmarked two-way", lambda e: not e.marked and not e.oneway)):
        v = [e.seen["yellow"] for e in g.edges if e.seen and sel(e)]
        log(nm, len(v), "yellow", np.percentile(v, [10, 25, 50, 75, 90]).round(2))
    v = [e.seen["white"] for e in g.edges if e.seen and e.marked and e.nf + e.nb > 2]
    log("multi-lane, white", len(v), np.percentile(v, [10, 25, 50, 75, 90]).round(2))
