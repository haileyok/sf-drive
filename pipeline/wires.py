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


BEND = 11.0                                                   # so far before the middle of a junction a wire leaves the straight line


def junctions(es, lane):
    """How the wires of a block go on beyond its ends. A key is (block, direction, at its far end).
    meet: the point where two that follow each other are joined; turns: (arriving, leaving) pairs that a bend joins; loose: ends where nothing goes on."""
    ends = defaultdict(list)
    for e in es:
        for d in (1, -1):
            if (e.id, d) in lane:
                for n, s, far in ((e.a, 0, False), (e.b, e.line.len, True)):
                    t = e.line.tan(s)
                    ends[n].append(((e.id, d, far), e.line.at(s) + right_of(t) * lane[e.id, d], t * d, far == (d > 0)))
    meet, turns, loose, open_ = {}, {}, set(), []
    for q in ends.values():
        come, go = [a for a in q if a[3]], [b for b in q if not b[3]]
        pairs = sorted(((np.hypot(*(a[1] - b[1])) + 8 * (1 - a[2] @ b[2]), i, k) for i, a in enumerate(come) for k, b in enumerate(go)
                        if a[0][0] != b[0][0] and a[2] @ b[2] > .75 and np.hypot(*(a[1] - b[1])) < 7), key=lambda p: p[0])
        i_, k_ = set(), set()
        for _, i, k in pairs:
            if i not in i_ and k not in k_:
                i_.add(i); k_.add(k)
                meet[come[i][0]] = meet[go[k][0]] = (come[i][1] + go[k][1]) / 2
        for mine, others, done in ((come, go, i_), (go, come, k_)):
            for i, a in enumerate(mine):
                if i in done:
                    continue
                w = [b for b in others if b[0][0] != a[0][0] and a[2] @ b[2] > -.35 and np.hypot(*(a[1] - b[1])) < 22]
                if w:
                    b = max(w, key=lambda b: a[2] @ b[2])
                    turns[a[0]] = (a[0], b[0]) if a[3] else (b[0], a[0])
                else:
                    loose.add(a[0]); open_.append(a)
    # a short piece that nobody mapped as having wires: two loose ends that look at each other are one wire
    pairs = []
    for i, a in enumerate(open_):
        for k, b in enumerate(open_):
            v = b[1] - a[1]; far = np.hypot(*v)
            if a[3] and not b[3] and a[0][0] != b[0][0] and a[2] @ b[2] > .8 and far < 60 and (far < 5 or min(a[2] @ v, b[2] @ v) > .9 * far):
                pairs.append((far, i, k))
    used = set()
    for _, i, k in sorted(pairs):
        if i not in used and k not in used:
            used |= {i, k}; loose -= {open_[i][0], open_[k][0]}
            meet[open_[i][0]] = meet[open_[k][0]] = (open_[i][1] + open_[k][1]) / 2
    return meet, turns, loose


def pull_straight(es, lane, meet, holds):
    """A wire is taut: where two blocks join, it lies on the way from the last place that holds it to the next one, not in the middle between two lanes."""
    blocks = {e.id: e for e in es}
    joint = defaultdict(list)
    for k, p in meet.items():
        joint[tuple(p)].append(k)
    at, lead = {k: tuple(p) for k, p in meet.items()}, {}
    now = {j: np.array(j) for j in joint}
    for (i, d, far), j in at.items():
        e, L = blocks[i], blocks[i].line.len
        q = holds[i][1:-1]
        if len(q):
            s = q[-1] if far else q[0]
            lead[i, d, far] = e.at(s, np.asarray(lane[i, d])), abs((L if far else 0) - s)
        elif (i, d, not far) in at:
            lead[i, d, far] = at[i, d, not far], L
        else:
            lead[i, d, far] = e.at(0 if far else L, np.asarray(lane[i, d])), L
    for _ in range(40):
        for j, ks in joint.items():
            (p, a), (q, b) = [(now[x] if isinstance(x, tuple) else x, l) for x, l in (lead[k] for k in ks)]
            v = (p * b + q * a) / (a + b) - np.array(j)
            now[j] = np.array(j) + v * min(1, 2.6 / max(np.hypot(*v), 1e-6))
    return {k: now[j] for k, j in at.items()}


def run_of(e, d, lane, meet, hold, s):
    """The middle of a pair at the places s of its block, (n, 2), and its height. It is straight between the places where it is held, unless the street bends there, and sags a little."""
    L, o = e.line.len, lane[e.id, d]
    k = np.searchsorted(hold, s, "right").clip(1, len(hold) - 1)
    u = ((s - hold[k - 1]) / np.maximum(hold[k] - hold[k - 1], .1)).clip(0, 1)
    raw = e.at(hold, np.full(len(hold), o)); pin = raw.copy()
    for i, far in ((0, False), (-1, True)):
        pin[i] = meet.get((e.id, d, far), pin[i])
    c = e.at(s, np.full(len(s), o)) + (pin[k - 1] - raw[k - 1]) * (1 - u)[:, None] + (pin[k] - raw[k]) * u[:, None]
    line = pin[k - 1] * (1 - u)[:, None] + pin[k] * u[:, None]
    for i in range(1, len(hold)):
        t = np.linspace(hold[i - 1], hold[i], 7); w = ((t - t[0]) / max(t[-1] - t[0], .1))[:, None]
        if np.hypot(*(e.at(t, np.full(7, o)) - raw[i - 1] * (1 - w) - raw[i] * w).T).max() < 1.3:
            c[k == i] = line[k == i]
    return c, ground(c, False) + CONTACT - .1 * 4 * u * (1 - u)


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
    meet, turns, loose = junctions(es, lane)
    stat, way, blocks, spans, holds = defaultdict(int), {}, {e.id: e for e in es}, {}, {}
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
                across = [b for b in range(len(s)) if (o[b] - e.shift) * (o[a] - e.shift) < 0 and abs(s[b] - s[a]) < 14]
                p = P[near[a]]
                A = np.array([p[0], p[2] + p[3], p[1]])
                if across:
                    q = P[near[min(across, key=lambda b: abs(s[b] - s[a]))]]
                    B = np.array([q[0], q[2] + q[3], q[1]])
                else:                                         # an eyebolt in the wall over there
                    c = e.at(s[a], np.asarray(e.shift - np.sign(o[a] - e.shift) * e.width / 2))
                    d = unit(c - p[:2])
                    f = facade(c, d, m, 12)
                    if f is None:
                        stat["poles without a partner"] += 1
                        continue
                    c = c + d * f
                    B = np.array([c[0], float(ground([c])[0]) + 7.4, c[1]])
                s0.append((float(s[a]), A, B))
        for s_, A, B in s0:
            W.hang(A, B, .006, .42, "spans")
        stat["spans"] += len(s0)
        hold = np.array([q[0] for q in s0 if 4 < q[0] < L - 4])
        spans[e.id], holds[e.id] = s0, np.r_[0, hold[np.r_[True, np.diff(hold) > 3]] if len(hold) else hold, L]
    meet = pull_straight(es, lane, meet, holds)
    # ---- two wires per direction, held at every span
    for e in es:
        L, s0, hold = e.line.len, spans[e.id], holds[e.id]
        for d in (1, -1):
            if (e.id, d) not in lane:
                continue
            lo, hi = 0., L
            for end in (False, True):
                k = e.id, d, end
                cut = min(BEND, L * .45) if k in turns else None  # it leaves the block in a bend that begins before the junction
                if k in loose:                                # nothing goes on here: from the last span both wires run up to a pole
                    cut = min((abs(q[0] - (L if end else 0)) for q in s0), default=0.)
                if cut is not None:
                    lo, hi = (lo, L - cut) if end else (cut, hi)
            if hi - lo < 2:
                continue
            s = np.unique(np.concatenate([np.linspace(a, b, max(3, int((b - a) / 4) + 2)) for a, b in zip(hold[:-1], hold[1:])] or [np.array([0, L])]))
            s = np.unique(np.r_[lo, s[(s > lo + .5) & (s < hi - .5)], hi])
            c, y = run_of(e, d, lane, meet, hold, s)
            r = right_of(unit(np.gradient(c, axis=0)))
            for side in (-.3, .3):
                q = c + r * side
                W.path(np.c_[q[:, 0], y, q[:, 1]], .0075, "contact wire")
            for a in hold[1:-1]:                              # the bar that keeps the pair apart
                if lo - .1 <= a <= hi + .1:
                    i = int(np.abs(s - a).argmin())
                    q0, q1 = c[i] - r[i] * .42, c[i] + r[i] * .42
                    W.hang([q0[0], y[i] + .06, q0[1]], [q1[0], y[i] + .06, q1[1]], .018, 0, "fittings", False)
            for end, i in ((False, 0), (True, -1)):
                way[e.id, d, end] = c[i], y[i], unit(c[i] - c[i + (1 if i == 0 else -1)])
                if (e.id, d, end) in loose:
                    stat["ends"] += 1
                    out = way[e.id, d, end][2]
                    w = [k for k in tree.query_ball_point(c[i], 60) if (v := P[k, :2] - c[i]) @ out > max(4, (.8 if np.hypot(*v) < 40 else .92) * np.hypot(*v))] or \
                        [k for k in tree.query_ball_point(c[i], 30) if (v := P[k, :2] - c[i]) @ out > .35 * np.hypot(*v)]
                    if w:
                        k = min(w, key=lambda k: np.hypot(*(P[k, :2] - c[i])))
                        to = [P[k, 0], P[k, 2] + P[k, 3], P[k, 1]]
                    else:                                     # a house beyond the end
                        f = [(f, v) for h in np.radians([0, -20, 20, -45, 45]) if (f := facade(c[i], (v := out @ np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])), m, 45)) and f > 3]
                        if not f:
                            stat["ends in the air"] += not s0
                            continue
                        f, v = min(f, key=lambda q: q[0]); q = c[i] + v * f
                        to = [q[0], float(ground([q])[0]) + 7.4, q[1]]
                    for side in (-.3, .3):
                        q = c[i] + r[i] * side
                        W.hang([q[0], y[i], q[1]], to, .0075, .12, "contact wire")
    # ---- the bends in the junctions, and what pulls them outwards
    for a, b in sorted(set(turns.values())):
        ends = []
        for k in (a, b):
            e, d, end = blocks[k[0]], k[1], k[2]
            if k in turns and k in way:
                ends.append(way[k])
            elif k not in turns:                              # a branch from a wire that runs on
                L = e.line.len; cut = min(BEND, L * .45); s_ = np.array([L - cut, L - cut + .5] if end else [cut, cut - .5])
                c, y = run_of(e, k[1], lane, meet, holds[e.id], np.sort(s_))
                c, y = (c, y) if end else (c[::-1], y[::-1])
                ends.append((c[0], y[0], unit(c[1] - c[0])))
        if len(ends) < 2:
            stat["bends without a block"] += 1
            continue
        (p, y0, u), (q, y1, v) = ends
        L = np.hypot(*(q - p)); t = np.linspace(0, 1, max(5, int(L / 1.5)))[:, None]; f = .45 * L
        c = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * (p + u * f) + 3 * t ** 2 * (1 - t) * (q + v * f) + t ** 3 * q
        r = right_of(unit(np.gradient(c, axis=0))); y = y0 + (y1 - y0) * t[:, 0]
        for side in (-.3, .3):
            w = c + r * side
            W.path(np.c_[w[:, 0], y, w[:, 1]], .0075, "contact wire")
        stat["bends"] += 1
        i = len(c) // 2; out = unit(2 * c[i] - p - q) if L > 1 and np.hypot(*(2 * c[i] - p - q)) > .5 else None
        w = [k for k in tree.query_ball_point(c[i], 26) if out is not None and (P[k, :2] - c[i]) @ out > .55 * np.hypot(*(P[k, :2] - c[i]))]
        if w:
            k = min(w, key=lambda k: np.hypot(*(P[k, :2] - c[i])))
            W.hang([c[i, 0], y[i] + .05, c[i, 1]], [P[k, 0], P[k, 2] + P[k, 3], P[k, 1]], .006, .15, "spans")
            stat["bends held"] += 1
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
