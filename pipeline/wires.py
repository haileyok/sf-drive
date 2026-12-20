"""Overhead wires: trolleybus contact wires with their cross-spans, power and telephone lines, service drops to the houses.

  python wires.py      # after streets.py: it hangs wires on the poles that streets.py placed

Writes public/data/wires/{tile}.sfm, material `wire`: a ribbon that the shader turns to the camera. Attributes: position (on the wire),
`dir` (unit vector along it), `uv` = (side -1 or 1, radius in metres). A wire belongs to the tile of its middle.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import sfm
from common import OUT, TILE, tile_id, tiles
from streets_base import base, ground, log, masks, rnd, tree_of
from streets_data import osm, right_of, unit

CONTACT = 5.65                                                # height of a contact wire above the road
POLES = {"muni_pole": 6.9, "lamp_cobra": 7.2, "lamp_cobra_tall": 7.2, "lamp_path_of_gold": 6.6, "signal_mast": 6.4, "signal_mast_lamp": 7.0}


class Wires:
    def __init__(self):
        self.out, self.km = defaultdict(list), defaultdict(float)

    def path(self, p, r, what):
        """A wire through points (n, 3); r is one radius or one per point."""
        p = np.asarray(p, float)
        d = unit(np.gradient(p, axis=0))
        n = len(p)
        self.km[what] += float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) / 1000
        i, j = np.floor(p[n // 2, [0, 2]] / TILE).astype(int)
        a = np.arange(n - 1) * 2
        self.out[int(i), int(j)].append((np.repeat(p, 2, 0) - [i * TILE, 0, j * TILE], np.repeat(d, 2, 0),
                                         np.c_[np.tile([-1., 1.], n), np.repeat(np.broadcast_to(r, n), 2)], np.concatenate([np.c_[a, a + 1, a + 3], np.c_[a, a + 3, a + 2]])))

    def hang(self, a, b, r, sag, what, knots=True):
        """Between two points, sagging by `sag` metres in the middle, with a clamp or insulator at both ends."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        if L < .5:
            return
        t = np.linspace(0, 1, max(4, int(L / 2.5) + 2))
        k = [0, .12 / L, .28 / L, .30 / L]
        t = np.unique(np.r_[t, k, 1 - np.array(k)]) if knots and L > 2 else t
        p = a + (b - a) * t[:, None]
        p[:, 1] -= 4 * sag * t * (1 - t)
        near = np.minimum(t, 1 - t) * L
        self.path(p, np.where((near > .11) & (near < .29), max(r * 3.5, .022), r) if knots else r, what)


def poles():
    """(x, z, base height, clamp height) of what a span wire can hold on to."""
    out = []
    for i, j in tiles():
        f = OUT / "props" / f"{tile_id(i, j)}.json"
        for kind, q in (json.loads(f.read_text()) if f.exists() else {}).items():
            if kind in POLES:
                out += [(r[0] + i * TILE, r[2] + j * TILE, r[1], POLES[kind]) for r in q]
    return np.array(out)


def facade(p, d, m, reach=9.0):
    """How far it is from p in direction d to a building, or None."""
    k = np.arange(1.0, reach, .25)
    q = p + d * k[:, None]
    hit = np.where(m.in_building(q[:, 0], q[:, 1]))[0]
    return None if not len(hit) else float(k[hit[0]])


def trolley(W, g):
    m, P = masks(), poles()
    tree = tree_of(P[:, :2])
    es = [e for e in g.edges if e.t.get("trolley_wire") == "yes" and e.level == 0 and e.line.len > 4]
    # each direction runs over its outermost driving lane
    lane = {}
    for e in es:
        for d in (1, -1):
            o = [ln.offset for ln in e.lanes if ln.dir == d and ln.kind in ("drive", "bus")]
            if o:
                lane[e.id, d] = max(o) if d > 0 else min(o)
    ends = defaultdict(list)
    for e in es:
        for d in (1, -1):
            if (e.id, d) in lane:
                for n, s, sign in ((e.a, 0, 1), (e.b, e.line.len, -1)):
                    t = e.line.tan(s)
                    ends[n].append((e.id, d, s > 0, e.line.at(s) + right_of(t) * lane[e.id, d], t * d))
    meet = {}
    for n, q in ends.items():                                 # wires of blocks that follow each other end in the same point
        for a in q:
            best = [b for b in q if b[0] != a[0] and a[4] @ b[4] > .8 and np.hypot(*(a[3] - b[3])) < 3.5]
            if best:
                b = min(best, key=lambda b: np.hypot(*(a[3] - b[3])))
                meet[a[:3]] = (a[3] + b[3]) / 2
    stat = defaultdict(int)
    for e in es:
        L = e.line.len
        # ---- spans: a pole on one side, and a pole or a house on the other
        s0 = []
        near = np.unique(np.concatenate([tree.query_ball_point(e.line.at(s), e.width / 2 + 5) for s in np.arange(0, L + 8, 8.0).clip(0, L)] + [[]])).astype(int)
        if len(near):
            s, o, _ = e.line.project(P[near, :2])
            for a in np.argsort(s):
                if not 1 < s[a] < L - 1 or abs(o[a] - e.shift) < e.width / 2 - .5 or (s0 and s[a] - s0[-1][0] < 14):
                    continue
                across = [b for b in range(len(s)) if (o[b] - e.shift) * (o[a] - e.shift) < 0 and abs(s[b] - s[a]) < 9]
                p = P[near[a]]
                A = np.array([p[0], p[2] + p[3], p[1]])
                if across:
                    q = P[near[min(across, key=lambda b: abs(s[b] - s[a]))]]
                    B = np.array([q[0], q[2] + q[3], q[1]])
                else:                                         # an eyebolt in the wall over there
                    c = e.at(s[a], np.asarray(e.shift - np.sign(o[a] - e.shift) * e.width / 2))
                    d = unit(c - p[:2])
                    f = facade(c, d, m)
                    if f is None:
                        stat["poles without a partner"] += 1
                        continue
                    c = c + d * f
                    B = np.array([c[0], float(ground([c])[0]) + 7.4, c[1]])
                s0.append((float(s[a]), A, B))
        for s_, A, B in s0:
            W.hang(A, B, .006, .42, "spans")
        stat["spans"] += len(s0)
        # ---- two wires per direction, held at every span
        hold = np.unique(np.r_[0, [q[0] for q in s0], L])
        hold = hold[np.r_[True, np.diff(hold) > 3]]
        for d in (1, -1):
            if (e.id, d) not in lane:
                continue
            s = np.unique(np.concatenate([np.linspace(a, b, max(3, int((b - a) / 4) + 2)) for a, b in zip(hold[:-1], hold[1:])] or [np.array([0, L])]))
            k = np.searchsorted(hold, s, "right").clip(1, len(hold) - 1)
            u = (s - hold[k - 1]) / np.maximum(hold[k] - hold[k - 1], .1)
            c = e.at(s, np.full(len(s), lane[e.id, d]))
            for end, s_e in ((False, 0), (True, L)):
                if (e.id, d, end) in meet:
                    c += (meet[e.id, d, end] - e.at(s_e, np.asarray(lane[e.id, d]))) * np.clip(1 - np.abs(s - s_e) / 14, 0, 1)[:, None]
            r = right_of(unit(np.gradient(c, axis=0)))
            y = ground(c, False) + CONTACT - .1 * 4 * u * (1 - u)
            for side in (-.3, .3):
                q = c + r * side
                W.path(np.c_[q[:, 0], y, q[:, 1]], .0075, "contact wire")
            for a in hold[1:-1]:                              # the bar that keeps the pair apart
                i = int(np.abs(s - a).argmin())
                q0, q1 = c[i] - r[i] * .42, c[i] + r[i] * .42
                W.hang([q0[0], y[i] + .06, q0[1]], [q1[0], y[i] + .06, q1[1]], .018, 0, "fittings", False)
    log("trolley", len(es), "blocks", dict(stat))


def power(W):
    """Conductors on the crossarm, a neutral below, telephone and cable bundles lower down, and drops to the houses."""
    m, n = masks(), 0
    seen = set()
    for w in osm()["power"]:
        p = np.asarray(w["p"], float)
        y = ground(p) if len(p) else []
        high = w["t"].get("power") == "line"
        for a, b, ya, yb in zip(p[:-1], p[1:], y[:-1], y[1:]):
            L = np.hypot(*(b - a))
            if not 8 < L < (400 if high else 90):
                continue
            r = right_of(unit(b - a))
            h = 24.0 if high else 11.35
            for o in (-1.05, .3, 1.05):
                W.hang([*(a + r * o)[:1], ya + h, (a + r * o)[1]], [(b + r * o)[0], yb + h, (b + r * o)[1]], .0065, .012 * L, "power")
            if high:
                continue
            W.hang([a[0], ya + 9.4, a[1]], [b[0], yb + 9.4, b[1]], .016, .018 * L, "power")
            for k in range(2 + int(rnd("tel", *np.round(a, 1)) * 3)):
                o, z = (.16, 7.4 - .28 * k)
                W.hang([a[0] + r[0] * o, ya + z, a[1] + r[1] * o], [b[0] + r[0] * o, yb + z, b[1] + r[1] * o], .012 + .012 * rnd("fat", k, *np.round(a, 1)), (.012 + .008 * rnd("sag", k, *np.round(b, 1))) * L, "telephone")
        if high:
            continue
        for a, ya in zip(p, y):
            key = tuple(np.round(a, 1))
            if key in seen:
                continue
            seen.add(key)
            for h in np.arange(0, 2 * np.pi, np.pi / 7) + rnd("drop", *key):
                d = np.array([np.sin(h), np.cos(h)])
                f = facade(a, d, m, 24)
                if f is None or f < 3 or rnd("has", h, *key) < .45:
                    continue
                q = a + d * (f + .1)
                W.hang([a[0], ya + 8.9, a[1]], [q[0], float(ground([q])[0]) + 5.6 + 2.2 * rnd("up", h, *key), q[1]], .009, .03 * f, "drops")
                n += 1
    log("service drops", n)


def run():
    g, _ = base()
    W = Wires()
    trolley(W, g)
    power(W)
    d = OUT / "wires"
    d.mkdir(exist_ok=True)
    size = tris = 0
    for i, j in tiles():
        q, ms = W.out.get((i, j), []), []
        if q:
            at = np.cumsum([0] + [len(a[0]) for a in q])
            idx = np.concatenate([a[3] + k for a, k in zip(q, at)])
            ms = [{"name": "wire", "material": "wire", "position": np.concatenate([a[0] for a in q]), "dir": np.concatenate([a[1] for a in q]), "uv": np.concatenate([a[2] for a in q]), "index": idx}]
            tris += len(idx)
        f = d / f"{tile_id(i, j)}.sfm"
        sfm.write(f.with_suffix(".tmp"), ms)
        f.with_suffix(".tmp").replace(f)
        size += f.stat().st_size
    log("wires", {k: round(v, 1) for k, v in W.km.items()}, "km,", tris, "triangles,", round(size / 1e6, 1), "MB")


if __name__ == "__main__":
    run()
