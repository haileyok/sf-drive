"""Crosswalks: where they are, how they are painted, and in which colour.

OSM has a line for almost every crossing, drawn a few metres off at times. The bars themselves are visible in the 0.6 m
aerial image, so every painted crossing slides along the street (up to 4 m) to where the image shows the paint, and the image
also says whether it is white or the yellow used next to schools.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import CORE, WORK
from streets_data import ROAD_SRC, cached, layer, log, masks, tree_of, unit, xz
from streets_graph import build as graph

BARS = {"zebra", "ladder", "zebra:bicolour", "ladder:skewed", "laddes", "longitudinal_barss", "zebra:paired"}


class Aerial:
    def __init__(self):
        self.a = np.load(WORK / "aerial_core.npy", mmap_mode="r")
        self.r = (CORE[2] - CORE[0]) / self.a.shape[1]

    def rgb(self, x, z):
        """Colours 0..255, bilinear, NaN outside the core."""
        fx = (np.asarray(x) - CORE[0]) / self.r - 0.5
        fz = (np.asarray(z) - CORE[1]) / self.r - 0.5
        ok = (fx > 0) & (fz > 0) & (fx < self.a.shape[1] - 2) & (fz < self.a.shape[0] - 2)
        i, j = np.where(ok, fx, 0).astype(int), np.where(ok, fz, 0).astype(int)
        u, v = (np.where(ok, fx, 0) - i)[..., None], (np.where(ok, fz, 0) - j)[..., None]
        a = self.a
        c = ((a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v)
        return np.where(ok[..., None], c, np.nan)


def _runs(ok):
    """[start, end) of the runs of True."""
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _span(m, c, u, lo, hi):
    """The stretch of the line c + u*k that is on the road and contains, or is nearest to, k = 0."""
    k = np.arange(lo, hi, 0.1)
    on = m.curb(c[0] + u[0] * k, c[1] + u[1] * k) > 0
    best = None
    for a, b in _runs(on):
        d = 0 if k[a] <= 0 <= k[b - 1] else min(abs(k[a]), abs(k[b - 1]))
        if b - a > 15 and (best is None or d < best[0]):
            best = (d, k[a], k[b - 1])
    return None if best is None or best[0] > 1.5 else best[1:]


def build() -> list[dict]:
    """Crosswalk bands: {c: centre, u: unit vector across the street, t: unit vector along the traffic, a, b: extent along u,
    w: size along t, style: 'bars'|'ladder'|'lines'|None, color: 'white'|'yellow', edge, s, way, signal}."""
    def make():
        g, m, im = graph(), masks(), Aerial()
        flags = [r for r in layer("crosswalks") if r["g"] is not None]
        cont = tree_of(xz(flags))
        out, shifts, seen = [], [], set()
        for c in g.crosswalks:
            for e, s, q in c["hits"]:
                if e.level or not e.onroad:
                    continue
                q = np.array(q)
                t = e.line.tan(s, 3)
                ways = np.asarray(c["p"])
                k = np.argmin(np.hypot(*(ways - q).T))
                ln = ways[-1] - ways[0]
                # direction of the crossing near the street
                i = np.clip(np.searchsorted(np.r_[0, np.cumsum(np.hypot(*np.diff(ways, axis=0).T))],
                                            _along(ways, q)) - 1, 0, len(ways) - 2)
                seg = ways[i + 1] - ways[i]
                u = unit(seg if np.hypot(*seg) > 2 else ln)
                if abs(u @ t) > 0.8:
                    continue
                if u @ np.array([t[1], -t[0]]) < 0:
                    u = -u
                w = 4.6 if e.rank <= 3 else 4.0 if e.rank == 4 else 3.5
                sp = _span(m, q, u, -26, 26)
                if sp is None:
                    continue
                key = (round((q[0] + u[0] * sum(sp) / 2) / 1.5), round((q[1] + u[1] * sum(sp) / 2) / 1.5))
                if key in seen:           # two carriageways over the same asphalt give the same band
                    continue
                seen.add(key)
                mk = c["mark"]
                style = "bars" if mk in BARS else "lines" if mk == "lines" else None if mk == "no" or c["type"] in ("unmarked", "no") else "?"
                if mk in ("ladder", "ladder:skewed", "laddes"):
                    style = "ladder"
                if style == "?" and mk is None and c["type"] not in ("traffic_signals", "marked", "zebra", "uncontrolled"):
                    style = None
                col, shift, score, hw = "white", 0.0, 0.0, w
                r = _find(im, q, u, t, sp, w, style) if style else None
                if r is not None:
                    shift, hw, score, yellow, stripes = r
                    # keep the aerial's word only where the paint stands out
                    if score > 9:
                        q = q + t * shift
                        w = float(np.clip(hw, 2.8, 6.0))
                        shifts.append(shift)
                        col = "yellow" if yellow else "white"
                        sp = _span(m, q, u, -26, 26) or sp
                        if style == "?":
                            style = "bars" if stripes > 2.5 else "lines"
                guess = style == "?"
                if guess:
                    d, j = cont.query(q)
                    style = "bars" if d < 25 and flags[j].get("continental") == "YES" else "lines"
                if "yellow" in c["colour"]:
                    col = "yellow"
                out.append({"c": q, "u": u, "t": t, "a": float(sp[0]), "b": float(sp[1]), "w": w, "style": style, "color": col,
                            "edge": e.id, "s": float(s + shift), "way": c["id"], "signal": c["type"] == "traffic_signals", "score": score, "guess": guess, "stripes": r[4] if r else 0.0})
        # neighbours share a colour: a school's crossings are yellow at the whole intersection
        tr = tree_of([c["c"] for c in out])
        for c in out:
            near = [out[j] for j in tr.query_ball_point(c["c"], 26) if out[j]["score"] > 9]
            if len(near) >= 3:
                c["color2"] = "yellow" if sum(n["color"] == "yellow" for n in near) * 2 > len(near) else "white"
        for c in out:
            c["color"] = c.pop("color2", c["color"])
            if c.pop("guess"):               # nothing to see and no tag: like the other crossings of the junction
                near = [out[j]["style"] for j in tr.query_ball_point(c["c"], 26) if out[j]["score"] > 9 and out[j]["style"]]
                if near:
                    c["style"] = max(sorted(set(near)), key=near.count)
        log("crosswalk bands", len(out), "placed by the aerial", len(shifts), "shift percentiles",
            np.percentile(shifts, [5, 25, 50, 75, 95]).round(1))
        return out
    return cached("crosswalks", make, [Path(__file__), Path(__file__).with_name("streets_graph.py"), WORK / "aerial_core.npy", *ROAD_SRC])


def _along(p, q):
    d = np.diff(p, axis=0)
    L = np.hypot(*d.T)
    t = np.clip(((q - p[:-1]) * d).sum(1) / np.maximum(L ** 2, 1e-9), 0, 1)
    k = np.hypot(*(p[:-1] + d * t[:, None] - q).T).argmin()
    return np.r_[0, np.cumsum(L)][k] + t[k] * L[k] + 1e-6


def _find(im, q, u, t, sp, w, style):
    """Slide a band along the street and return (shift, width, contrast, is yellow, stripe strength)."""
    k = np.arange(sp[0] + 0.6, sp[1] - 0.6, 0.3)
    v = np.arange(-8.0, 8.01, 0.3)
    if len(k) < 8:
        return None
    X = q[0] + u[0] * k[None] + t[0] * v[:, None]
    Z = q[1] + u[1] * k[None] + t[1] * v[:, None]
    c = im.rgb(X, Z)
    if np.isnan(c).any():
        return None
    lum = c.mean(-1)
    base = np.median(lum)
    # vehicles are brighter than paint at this resolution, so limit what one pixel can say
    row = np.clip(lum - base, -25, 45)
    d2 = np.abs(np.diff(row, axis=1))            # bars alternate along the row
    sc = row.mean(1) + 0.8 * np.minimum(d2, 30).mean(1)
    cs = np.r_[0, np.cumsum(sc)]
    n = len(v)
    best = (-1e9,)
    for wd in np.arange(3.0, 5.8, 0.3):
        h = int(round(wd / 0.3))
        for i in range(0, n - h + 1):
            mid = v[i] + wd / 2 - 0.15
            if abs(mid) > 4.0:
                continue
            ins = (cs[i + h] - cs[i]) / h
            o = np.r_[sc[max(0, i - 5):max(0, i - 1)], sc[i + h + 1:i + h + 5]]
            val = ins - (o.mean() if len(o) else 0) - 0.6 * abs(mid) - 1.5 * abs(wd - w)
            if val > best[0]:
                best = (val, mid, wd, i, h, ins - (o.mean() if len(o) else 0))
    if len(best) == 1:
        return None
    _, mid, wd, i, h, con = best
    band = c[i:i + h].reshape(-1, 3)
    lb = band.mean(1)
    top = band[lb > np.percentile(lb, 70)]
    ref = np.median(c.reshape(-1, 3), axis=0)
    dy = np.median((top[:, 0] + top[:, 1]) / 2 - top[:, 2]) - ((ref[0] + ref[1]) / 2 - ref[2])
    return mid, wd, con, dy > 17, float(d2[i:i + h].mean() - np.median(d2))


if __name__ == "__main__":
    import collections

    from streets_view import DISTRICTS, View
    B = build()
    log(collections.Counter((b["style"], b["color"]) for b in B))
    f = WORK / "streets/view"
    for n in ("castro", "hayes", "union", "soma2", "mission", "chinatown"):
        v = View(*DISTRICTS[n])
        for b in B:
            if v.has(*b["c"]):
                p = [b["c"] + b["u"] * a + b["t"] * w for a, w in ((b["a"], -b["w"] / 2), (b["b"], -b["w"] / 2), (b["b"], b["w"] / 2), (b["a"], b["w"] / 2))]
                v.line([*p, p[0]], (255, 230, 0) if b["color"] == "yellow" else (0, 255, 255) if b["style"] else (255, 0, 0), 2)
                v.text(*b["c"], f"{b['style']} {b['score']:.0f}", (255, 0, 255))
        v.im.save(f / f"cross_{n}.png")
