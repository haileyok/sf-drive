"""The graph with its crosswalk bands and stop lines settled, plus helpers to put things on the sidewalk."""
from __future__ import annotations

import re
import zlib
from collections import defaultdict
from functools import cache

import numpy as np

import ground_ramps
import streets_paint
from common import CORE, TILE, tile_id
from ground_height import ground_y, road_y
from heightfield import H
from streets_cross import Aerial
from streets_cross import build as crosswalks
from streets_data import layer, log, masks, norm_name, tree_of, xz
from streets_graph import build as graph

CURB_H = 0.15
LIVE = {"IS", "PI", "In Service", "Pending Installation"}


@cache
def base():
    """(graph, bands). Every approach gets `band` (its painted or unpainted crosswalk) and a stop line that fits it."""
    g, bands = graph(), crosswalks()
    g.edges_by_id = {e.id: e for e in g.edges}
    by = defaultdict(list)
    for i, b in enumerate(bands):
        b["id"] = i
        b["ap"] = None
        by[b["edge"]].append(b)
    for a in g.approaches:
        e, L = a.edge, a.edge.line.len
        a.band = None
        d = lambda s: s if a.end == 0 else L - s          # noqa: E731
        near = sorted((b for b in by[e.id] if d(b["s"]) < min(38, L * 0.75 + 4)), key=lambda b: d(b["s"]))
        if near and not (d(near[0]["s"]) > a.mouth + 14 and d(near[0]["s"]) > 22):
            b = near[0]
            # a skewed crosswalk reaches further back on one side
            skew = abs(b["u"] @ b["t"]) * (b["b"] - b["a"]) / 2
            stop = d(b["s"]) + b["w"] / 2 + 1.2 + min(skew, 3.0)
            a.band, b["ap"] = b, a
        else:
            stop = max(a.mouth + 0.6, 3.0)
        stop = min(stop, L * 0.8)
        a.stop = float(stop if a.end == 0 else L - stop)
        e.trim[a.end] = float(stop)
        t = e.line.tan(a.stop, 2.5) * (1 if a.end else -1)
        a.heading = float(np.arctan2(t[0], t[1]))
    streets_paint.apply(g, Aerial())
    return g, bands


def compass(h) -> str:
    """The city's name for a direction of travel: SoMa's streets run at 45 degrees and '3rd St' counts as north-south."""
    return ["NB", "EB", "SB", "WB"][int(round((np.degrees(h) % 360 + 22) / 90)) % 4]


def rnd(*key) -> float:
    """Stable random number 0..1 from any key."""
    return zlib.crc32(repr(key).encode()) / 4294967296


def on_sidewalk(p, d=0.6, reach=6.0):
    """Move points to `d` metres behind the nearest curb. Returns (points, ok)."""
    m = masks()
    p = np.array(p, float).reshape(-1, 2)
    start = p.copy()
    for _ in range(14):
        s = m.curb(p[:, 0], p[:, 1])
        gx, gz = m.grad(p[:, 0], p[:, 1])
        step = np.clip(s + d, -2.5, 2.5)
        p -= np.c_[gx, gz] * (step * 0.9)[:, None]
    s = m.curb(p[:, 0], p[:, 1])
    ok = (np.abs(s + d) < 0.45) & (np.hypot(*(p - start).T) < reach) & ~m.in_building(p[:, 0], p[:, 1])
    return p, ok


def off_ramps(p, taken=(), r=0.25):
    """Places for poles and posts: from a kerb ramp to its nearer side, as far behind the curb as before, and not onto what stands there (taken)."""
    m = masks()
    p = np.array(p, float).reshape(-1, 2)
    taken = np.array([t[:2] for t in taken], float).reshape(-1, 2)

    def free(c):
        return m.curb(*c) < -0.25 and m.bdist(*c) > 0.35 and (not len(taken) or np.hypot(*(taken - c).T).min() > 0.6)
    q = ground_ramps.clear(p, r, free)
    for i in np.flatnonzero(np.hypot(*(q - p).T) > 0):
        w, ok = on_sidewalk([q[i]], float(np.clip(-m.curb(*p[i]), 0.45, 1.5)), 1.2)
        if ok[0] and free(w[0]) and np.allclose(ground_ramps.clear(w, r), w):
            q[i] = w[0]
    return q


def nearest_walk(want, reach):
    """Nearest point about 0.8 m behind a curb and outside buildings."""
    m = masks()
    r, a = np.meshgrid(np.arange(0.5, reach, 0.5), np.linspace(0, 2 * np.pi, 32, endpoint=False))
    q = np.asarray(want) + np.c_[(r * np.sin(a)).ravel(), (r * np.cos(a)).ravel()]
    sd = m.curb(q[:, 0], q[:, 1])
    ok = (sd < -0.55) & (sd > -1.3) & (m.bdist(q[:, 0], q[:, 1]) > 0.35)
    if not ok.any():
        return None
    q = q[ok]
    return q[np.hypot(*(q - want).T).argmin()]


def to_road(p):
    """Heading from points towards the nearest road (0 = north, clockwise)."""
    m = masks()
    p = np.asarray(p, float).reshape(-1, 2)
    gx, gz = m.grad(p[:, 0], p[:, 1], 1.0)
    return np.arctan2(gx, gz)


def ground(p, walk=True):
    """Height of the surface: on the sidewalk or the road."""
    p = np.asarray(p, float).reshape(-1, 2)
    h = H.sample(p[:, 0], p[:, 1])
    y = (ground_y if walk else road_y)(p[:, 0], p[:, 1])         # the meshes the game draws
    ok = np.isfinite(y) & (np.abs(y - h) < 1.5)                  # not the deck of a bridge above or below
    return np.where(ok, y, h + np.where(masks().curb(p[:, 0], p[:, 1]) < 0, CURB_H, 0.0) if walk else h)


def in_core(p, pad=0.0):
    p = np.asarray(p, float).reshape(-1, 2)
    return (p[:, 0] >= CORE[0] - pad) & (p[:, 0] < CORE[2] + pad) & (p[:, 1] >= CORE[1] - pad) & (p[:, 1] < CORE[3] + pad)


@cache
def signs() -> list[dict]:
    """Live rows of the sign inventory with position `p`, distance to the curb `sd`, direction of traffic `dir`, side `side`."""
    rows = [r for r in layer("street_signs") if r["g"] is not None and r.get("status_code") in LIVE and r.get("sign_code")]
    q = xz(rows)
    sd = masks().curb(q[:, 0], q[:, 1])
    for r, p, s in zip(rows, q, sd):
        c = r.get("corner_side_facing") or ""
        r["p"], r["sd"] = p, float(s)
        t = re.search(r"(NORTH|SOUTH|EAST|WEST)BOUND", c)
        r["dir"] = t.group(1)[0] + "B" if t else ""
        t = re.match(r"(NORTH|SOUTH) (EAST|WEST) CORNER", c)
        r["corner"] = t.group(1)[0] + t.group(2)[0] if t else ""
        t = re.match(r"(NORTH|SOUTH|EAST|WEST) SIDE", c)
        r["side"] = t.group(1)[0] if t else ""
        r["code"] = r["sign_code"].split(".")[0]
    return rows


@cache
def real_poles() -> dict:
    """Poles that the inventory names as the support of a sign: kind -> (n,2) positions, snapped to the sidewalk."""
    out = {}
    for k in ("LIGHT POLE", "SIGNAL POLE", "MUNI POLE", "UTILITY POLE"):
        q = np.array([r["p"] for r in signs() if r.get("sign_support") == k and -4 < r["sd"] < 2.6])
        q, ok = on_sidewalk(q, 0.55 if k != "SIGNAL POLE" else 0.7, 4.0)
        q = q[ok]
        out[k] = off_ramps(cluster(q, 2.2))
    return out


def cluster(q, r):
    """Mean positions of groups of points linked by steps below r."""
    if not len(q):
        return q
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = tree_of(q).query_pairs(r, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(q), len(q))), directed=False)
    c = np.bincount(lab, minlength=n)
    return np.c_[np.bincount(lab, q[:, 0], n) / c, np.bincount(lab, q[:, 1], n) / c]


@cache
def cnn_xz() -> dict:
    return {str(r["cnntext"]): np.array([r["g"].x, r["g"].y]) for r in layer("intersections") if r["g"] is not None and r.get("cnntext")}


class Props:
    """Collects rows per kind in world coordinates and writes the tile files."""

    def __init__(self):
        self.rows = defaultdict(list)

    def add(self, kind, x, y, z, heading, scale=1.0, variant=0, *extra):
        self.rows[kind].append([float(x), float(y), float(z), float(heading), float(scale), int(variant), *extra])

    def merge(self, other):
        for k, v in other.rows.items():
            self.rows[k] += v

    def tiles(self):
        out = defaultdict(lambda: defaultdict(list))
        for k, rows in self.rows.items():
            for r in rows:
                if not in_core([[r[0], r[2]]])[0]:
                    continue
                i, j = int(np.floor(r[0] / TILE)), int(np.floor(r[2] / TILE))
                h = (r[3] + np.pi) % (2 * np.pi) - np.pi
                out[tile_id(i, j)][k].append([round(r[0] - i * TILE, 2), round(r[1], 2), round(r[2] - j * TILE, 2), round(h, 3), round(r[4], 3), r[5],
                                              *[round(e, 4) if isinstance(e, float) else e for e in r[6:]]])
        return out


if __name__ == "__main__":
    g, b = base()
    log("approaches with a crosswalk", sum(a.band is not None for a in g.approaches), "of", len(g.approaches))
    log("real poles", {k: len(v) for k, v in real_poles().items()})
    assert norm_name("18TH ST") == norm_name("18th Street")
