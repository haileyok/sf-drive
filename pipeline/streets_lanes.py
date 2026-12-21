"""What stands on the road leaves its lanes free, and people on bicycles learn how far from the kerb it reaches.

  free(rows, edges)                               rows of all kinds in world metres, edges as in roadgraph.json; says how many of what
  SF_OUT=<public/data> python streets_lanes.py    the same for finished tiles (data/props) and roadgraph.json; writes only what changes

  1. bicycle docks that stand in a painted bicycle lane or a lane for cars move onto the sidewalk beside it, whole stations at a time, where
     people can still pass behind the bicycles; a station that finds no such place goes
  2. parklets there move into the parking lane
  3. parked cars that reach into a lane go
  4. edges get `clear: [right, left]`, metres from their line to what stands along that side, where it is nearer than the edge of the outer lane and 0.75 m
     (src/world/traffic/riders.ts keeps its riders 0.6 m away from it)"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from streets_base import ground, masks
from streets_cars import BODY

HALF = {"bike": .38, "drive": .92, "bus": 1.25, "both": .92}   # half as wide as who comes along there
MAY = {"bike": .18, "drive": .25, "bus": .25, "both": .25}     # so far a mirror or a bumper may reach in
PASS = 1.1                                                     # room between a bicycle in its dock and the wall behind it
EDGE = np.array([[a, b] for a in (0, .25, .5, .75, 1) for b in (0, 1)])


def box(kind, r):
    """corners and points along the long sides of what stands there"""
    if kind == "parked_car":
        l, w, _ = BODY[r[5] % len(BODY)]
        x0, x1, z0, z1 = -w / 2, w / 2, -l / 2, l / 2
    else:
        x0, x1, z0, z1 = {"bikeshare": (-.38, .38, -.32, 1.67 if r[5] == 0 else .28), "parklet": (-3.23, 3.23, -1.1, 1.1), "scooter": (-.45, .25, -1., 1.)}[kind]
    x, z, s, c = x0 + (x1 - x0) * EDGE[:, 1], z0 + (z1 - z0) * EDGE[:, 0], np.sin(r[3]), np.cos(r[3])
    if kind == "parklet":
        x, z = x0 + (x1 - x0) * EDGE[:, 0], z0 + (z1 - z0) * EDGE[:, 1]
    return np.stack([r[0] + x * c + z * s, r[2] - x * s + z * c], 1)


class Streets:
    def __init__(self, edges):
        self.e = [e for e in edges if e["level"] == 0]
        a, d, L, own, run = [], [], [], [], []
        for n, e in enumerate(self.e):
            p = np.array(e["points"], float); v = np.diff(p, axis=0); l = np.hypot(*v.T); s = 0.
            for i in range(len(v)):
                if l[i] > .05:
                    a.append(p[i]); d.append(v[i] / l[i]); L.append(l[i]); own.append(n); run.append(s)
                s += l[i]
            e["_len"] = s
        self.a, self.d, self.L, self.own, self.run = map(np.array, (a, d, L, own, run))
        self.r = np.stack([self.d[:, 1], -self.d[:, 0]], 1)
        t = np.concatenate([[(i, s) for s in np.arange(0, l + 4, 4.)] for i, l in enumerate(self.L)]); self.seg = t[:, 0].astype(int)
        self.tree = cKDTree(self.a[self.seg] + self.d[self.seg] * np.minimum(t[:, 1], self.L[self.seg])[:, None])

    def beside(self, q):
        """(edge, nearest and farthest offset, first and last metre along the edge) for each street that the points q lie along"""
        c = q.mean(0); out = {}
        for i in set(self.seg[self.tree.query_ball_point(c, 17)]):
            v = q - self.a[i]; s, o = v @ self.d[i], v @ self.r[i]
            mid = float((c - self.a[i]) @ self.d[i])
            n = self.own[i]
            if -.5 <= mid <= self.L[i] + .5 and (n not in out or abs(o.mean()) < abs(out[n][2])):
                out[n] = float(o.min()), float(o.max()), float(o.mean()), float(self.run[i] + s.min()), float(self.run[i] + s.max())
        return out

    def into(self, q):
        """how far, beyond what may be, it reaches into a lane"""
        worst = 0.
        for n, (lo, hi, _, s0, s1) in self.beside(q).items():
            e = self.e[n]
            if s1 < min(3, e["_len"] / 4) or s0 > e["_len"] - min(3, e["_len"] / 4):
                continue
            for l in e["lanes"]:
                h = HALF.get(l["kind"])
                if h:
                    worst = max(worst, min(l["offset"] + h, hi) - max(l["offset"] - h, lo) - MAY[l["kind"]])
        return worst


def free(rows, edges):
    said, S, m = Counter(), Streets(edges), masks()
    # ---- bicycle docks, a station at a time
    docks = rows.get("bikeshare", [])
    if docks:
        xz = np.array([(r[0], r[2]) for r in docks]); own = np.arange(len(docks))
        for i, j in sorted(cKDTree(xz).query_pairs(1.7)):
            own[own == own[j]] = own[i]
        others = np.array([(r[0], r[2]) for k, l in rows.items() if k not in ("bikeshare", "sign", "street_blade", "parked_car") for r in l]); near = cKDTree(others)
        gone = set()
        for o in np.unique(own):
            g = np.flatnonzero(own == o)
            if max(S.into(box("bikeshare", docks[i])) for i in g) <= 0:
                continue
            c = xz[g].mean(0); s, gx, gz = float(m.curb(*c)), *(float(np.squeeze(v)) for v in m.grad(*c))
            if s < -.5:
                continue                                       # on the sidewalk already: a lane that is drawn over it
            # as near to the kerb as most of it finds room; a bicycle is 1.7 m long behind its dock, and people have to pass between it and the house
            best = []
            for t in (.55, .8, 1.1, 1.5, 1.9, 2.3):
                q = xz[g] - np.array([gx, gz]) * (s + t); ok = []
                for i, p in zip(g, q):
                    h = docks[i][3]; f = np.array([np.sin(h), np.cos(h)]); back = f @ [-gx, -gz] > 0; c = float(m.curb(*p))
                    end = p + f * 1.67; wall = float(m.bdist(*(end if back else p - f * .3)))
                    v = near.data[near.query_ball_point(p + f * .68, 1.35)] - p
                    clear = not ((np.abs(v @ [f[1], -f[0]]) < .62) & (v @ f > -.55) & (v @ f < 1.95)).any()
                    ok.append(clear and wall > PASS and -t - .5 < c < -t + .5 and float(m.curb(*end)) < -.25)
                if sum(ok) > sum(b for *_, b in best):
                    best = [(i, p, b) for i, p, b in zip(g, q, ok)]
            if sum(b for *_, b in best) < max(4, .4 * len(g)):
                gone |= set(g); said["stations without room on the sidewalk"] += 1; said["docks that went with them"] += len(g)
                continue
            said["stations moved out of a lane"] += 1
            for i, q, ok in best:
                if not ok:
                    gone.add(i); said["docks without room there"] += 1
                    continue
                docks[i][0], docks[i][2] = float(q[0]), float(q[1]); docks[i][1] = float(ground([q])[0]); said["docks moved"] += 1
        rows["bikeshare"] = [r for i, r in enumerate(docks) if i not in gone]
    # ---- parklets
    keep, stand = [], []
    for r in rows.get("parklet", []):
        if S.into(box("parklet", r)) > 0:
            f = np.array([np.sin(r[3]), np.cos(r[3])]); at = np.array([r[0], r[2]])
            f = f if float(m.curb(*(at + f))) > float(m.curb(*at)) else -f
            t = next((t for t in np.arange(.1, 4.2, .1) if S.into(box("parklet", [at[0] + f[0] * t, 0, at[1] + f[1] * t, *r[3:]])) <= 0), None)
            if t is None:
                said["parklets without a place"] += 1
                continue
            r[0], r[2] = (float(v) for v in at + f * t); r[1] = float(ground([[r[0], r[2]]])[0]); said["parklets moved into the parking lane"] += 1
            stand.append(r)
        keep.append(r)
    if "parklet" in rows:
        rows["parklet"] = keep
    for r in stand:                                             # and who stood there makes room
        s, c = np.sin(r[3]), np.cos(r[3])
        for k, pad in (("parked_car", .5), ("delineator", .1), ("scooter", .2)):
            def clash(o):
                q = np.r_[box(k, o), [[o[0], o[2]]]] if k != "delineator" else np.array([[o[0], o[2]]])
                x, z = (q - [r[0], r[2]]) @ [c, -s], (q - [r[0], r[2]]) @ [s, c]
                return bool(((np.abs(x) < 3.23 + pad) & (np.abs(z) < 1.1 + pad)).any())
            l = rows.get(k, []); n = [o for o in l if abs(o[0] - r[0]) + abs(o[2] - r[2]) > 14 or not clash(o)]
            said["made room for a parklet", k] += len(l) - len(n); rows[k] = n
    # ---- parked cars
    l = rows.get("parked_car", [])
    rows["parked_car"] = [r for r in l if S.into(box("parked_car", r)) <= 0]
    said["cars that stood in a lane"] += len(l) - len(rows["parked_car"])
    # ---- how much room is left
    room = defaultdict(lambda: [99., 99.])
    for k in ("parked_car", "bikeshare", "parklet", "scooter"):
        for r in rows.get(k, []):
            for n, (lo, hi, c, s0, s1) in S.beside(box(k, r)).items():
                d = [[q["offset"] for q in S.e[n]["lanes"] if q["dir"] == w and q["kind"] == "drive"] for w in (1, -1)]
                if d[0] and c > max(d[0]):
                    room[n][0] = min(room[n][0], lo)
                if d[1] and c < min(d[1]):
                    room[n][1] = min(room[n][1], -hi)
    for n, e in enumerate(S.e):
        e.pop("_len"); e.pop("clear", None)
        v = []
        for w, k in ((1, 0), (-1, 1)):
            o = [q["offset"] * w + q["width"] / 2 for q in e["lanes"] if q["dir"] == w and q["kind"] == "drive"]
            v.append(round(max(room[n][k], max(o) - 3), 2) if o and n in room and room[n][k] < max(o) + .75 else None)
        if v != [None, None]:
            e["clear"] = v; said["streets that say how much room there is"] += 1
    return said


def put(f, d):
    t = f.with_suffix(f".{os.getpid()}.tmp")
    t.write_text(json.dumps(d, separators=(",", ":"))); os.replace(t, f)


if __name__ == "__main__":
    from common import OUT
    from streets_tidy import load, save
    rows, keep = load(OUT)
    g = json.loads((OUT / "roadgraph.json").read_text()); was = json.dumps(g)
    for what, n in sorted(free(rows, g["edges"]).items(), key=lambda t: str(t[0])):
        print(n, what)
    if json.dumps(g) != was:
        put(OUT / "roadgraph.json", g)
    print(save(OUT, rows, keep), "tiles written")
