"""Stand the buildings on the ground as it is drawn: how deep the walls go, the pavement along the street fronts, and the foot of every flight of steps.

Used by buildings.py after the walls are classified, so it needs the finished ground tiles (ground_mesh.py).
"""
from __future__ import annotations

import json

import numpy as np

from common import OUT, TILE
from ground_height import ground_y
from heightfield import H

RUN = 1.52     # metres out per metre up, as in facade.ts
KERB = 2.7     # what the steps leave free in front of the kerb
PORCH = 1.05   # depth of a porch, as in facade.ts
DEEP = 0.45    # how far sides and foot of the steps go below the lowest ground around them
NEAR = (0.08, 0.3, 0.6, 1.0, 1.6)


def _runs(n):
    """Index of the owner for n[k] items each, and the running number inside each."""
    own = np.repeat(np.arange(len(n)), n)
    return own, np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)


def _front(x, z, nx, nz):
    """Ground right in front of a wall: the first of a few distances where there is any."""
    y = np.full(len(x), np.nan)
    for w in NEAR:
        m = np.isnan(y)
        if not m.any():
            break
        y[m] = ground_y(x[m] + nx[m] * w, z[m] + nz[m] * w)
    m = np.isnan(y)
    y[m] = H.sample(x[m] + nx[m] * 0.3, z[m] + nz[m] * 0.3)
    return y, m.sum()


def _simplify(u, h, tol):
    """Douglas-Peucker on a profile: indices of the inner points that are needed."""
    keep, todo = [], [(0, len(u) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = np.abs(h[a + 1:b] - (h[a] + (h[b] - h[a]) * (u[a + 1:b] - u[a]) / (u[b] - u[a])))
        k = int(d.argmax())
        if d[k] > tol:
            keep.append(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def settle(recs, log=print):
    """Overwrites `ground` of the buildings and w, wa, wb of the walls; adds `gp`, the pavement between the ends where it is not straight."""
    A, B, E, own, street = [], [], [], [], []
    for k, r in enumerate(recs):
        for R, es, holes in r["edges"]:
            for q, e2 in ((R, es), *holes):
                A.append(q)
                B.append(np.roll(q, -1, 0))
                E += e2
                own += [k] * len(e2)
    A, B, own = np.concatenate(A), np.concatenate(B), np.array(own)
    L = np.maximum(np.hypot(*(B - A).T), 1e-6)
    T = (B - A) / L[:, None]
    N = np.column_stack([T[:, 1], -T[:, 0]])
    street = np.array([e["k"] == "street" for e in E])
    low = np.array(["lo" not in e for e in E])
    # ---- the lowest ground along every wall that reaches it
    f = np.flatnonzero(low)
    n = np.ceil(L[f] / 0.4).astype(int) + 1
    o, i = _runs(n)
    e, u = f[o], L[f][o] * i / (n[o] - 1)
    lowest = np.full(len(E), np.inf)
    for w in (0.08, 0.4, 1.0):
        m = np.ones(len(e), bool) if w < 0.9 else street[e]
        y = ground_y(A[e[m], 0] + T[e[m], 0] * u[m] + N[e[m], 0] * w, A[e[m], 1] + T[e[m], 1] * u[m] + N[e[m], 1] * w)
        g = np.isfinite(y)
        np.minimum.at(lowest, e[m][g], y[g])
    base = np.full(len(recs), np.inf)
    np.minimum.at(base, own, lowest)
    d = []
    for k, r in enumerate(recs):
        if np.isfinite(base[k]):
            d.append(base[k] - r["ground"])
            r["ground"] = float(min(base[k], min(p["ridge"] or p["y1"] for p in r["parts"]) - 1.0, min(p["y1"] for p in r["parts"]) - 0.6))   # a shed below a bank
    d = np.array(d)
    log(f"lowest ground at the walls against the height field: median {np.median(d):+.2f} m, 1..99 % {np.percentile(d, [1, 99]).round(2)}, {(np.abs(d) > 1).sum()} buildings by more than 1 m")
    # ---- ground in the middle of the walls
    f = np.flatnonzero(low | street)
    M = (A + B) / 2
    y, miss = _front(M[f, 0], M[f, 1], N[f, 0], N[f, 1])
    for k, v in zip(f, y):
        E[k]["w"] = float(v)
    log(f"walls that reach the ground: {low.sum()}, without drawn ground in front: {miss}")
    # ---- profile along the street fronts
    f = np.flatnonzero(street & low)
    pad = np.minimum(0.12, L[f] / 4)
    n = np.maximum(np.ceil((L[f] - 2 * pad) / 0.35).astype(int), 1) + 1
    o, i = _runs(n)
    e, u = f[o], pad[o] + (L[f] - 2 * pad)[o] * i / (n[o] - 1)
    y, _ = _front(A[e, 0] + T[e, 0] * u, A[e, 1] + T[e, 1] * u, N[e, 0], N[e, 1])
    at = np.r_[0, np.cumsum(n)]
    bent = 0
    for k, a, b in zip(f, at[:-1], at[1:]):
        U, h = u[a:b], y[a:b]
        E[k]["wa"], E[k]["wb"] = float(h[0]), float(h[-1])
        q = _simplify(U, h, 0.02)
        if q:
            E[k]["gp"] = [(float(U[j]), float(h[j])) for j in q]
            bent += 1
    log(f"street fronts: {len(f)}, with a pavement that is not straight: {bent}")


def solve_steps(o):
    """Where the steps in front of each opening end. o: columns of buildings_doors.openings(). Returns out, foot, bottom, porch."""
    st = np.flatnonzero(o["steps"] == 1)
    out, foot, bottom, porch = o["out"].astype(float).copy(), o["foot"].astype(float).copy(), o["bottom"].astype(float).copy(), o["porch"].copy()
    W = np.arange(0.05, 12.0, 0.05)
    for part in np.array_split(st, max(1, len(st) // 1500)):
        nx, nz, hw = o["nx"][part], o["nz"][part], o["w"][part] / 2
        s = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        U = np.column_stack([-hw - 0.08, s[1:4] * hw[:, None] * 1.9, hw + 0.08])
        # along the wall: (nz, -nx) turned; both signs are sampled, so the direction does not matter
        X = o["x"][part][:, None, None] + (-nz)[:, None, None] * U[:, :, None] + nx[:, None, None] * W
        Z = o["z"][part][:, None, None] + nx[:, None, None] * U[:, :, None] + nz[:, None, None] * W
        y = ground_y(X, Z)
        y = np.where(np.isnan(y), H.sample(X, Z), y)
        inner, low = y[:, 1:4].min(1), y.min(1)
        for a, k in enumerate(part):
            lim = max(0.0, o["kerb"][k] - KERB)
            for p in ((PORCH, 0.0) if porch[k] else (0.0,)):
                m = np.flatnonzero((W >= p) & (W <= p + lim + 1e-6))
                if not len(m):                                    # no room outside: the flight is behind the wall
                    m = np.array([0])
                    lim2 = 0.0
                else:
                    lim2 = W[m[-1]] - p
                need = (o["y"][k] - inner[a, m]) * RUN
                ok = np.flatnonzero(need <= W[m] - p + 1e-6)
                if len(ok):
                    j = m[ok[0]]
                    out[k], foot[k], porch[k] = W[j] - p, inner[a, j], p > 0
                    break
                if p == 0:
                    j = m[-1]
                    out[k], foot[k], porch[k] = lim2, inner[a, j], 0
            bottom[k] = low[a, :min(j + 3, len(W))].min() - DEEP
    return out, foot, bottom, porch


def write_steps(o, out, foot, bottom, porch, tiles=OUT / "buildings"):
    """Add the solved steps to the building tiles: `steps`: [x, z, out, foot, bottom, porch] per flight, x and z on the wall, tile-local."""
    by = {}
    for k in np.flatnonzero(o["steps"] == 1):
        by.setdefault(str(o["tile"][k]), {}).setdefault(str(o["id"][k]), []).append(k)
    r = lambda v: round(float(v), 2) + 0.0  # noqa: E731
    for f in sorted(tiles.glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        mine, d = by.get(f.stem, {}), json.loads(f.read_text())
        for b in d["buildings"]:
            b.pop("steps", None)
            ks = mine.get(b["id"])
            if ks:
                b["steps"] = [[r(o["x"][k] - i * TILE), r(o["z"][k] - j * TILE), r(out[k]), r(foot[k]), r(bottom[k]), int(porch[k])] for k in ks]
        t = f.with_suffix(".json.tmp")
        t.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        t.rename(f)
