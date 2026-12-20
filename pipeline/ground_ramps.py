"""Kerb ramps: where, which way, how wide. Called by ground_classes.py, which knows the final kerb lines.

Position: the ends of STREETS' crosswalk bands (WORK/streets/crosswalks.pkl; they were fitted to the paint in the aerial).
Existence and dome plates: the city's survey (sfgov/curb_ramps.geojson), which knows the corner but only the
intersection's centre as a position. Corners with a surveyed ramp but no crosswalk band get one in the middle of the return.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from common import RAW, WORK, ll_to_xz
from ground_io import put
from ground_profile import CURB_H

QUAD = {k: np.radians(a) for k, a in dict(N=0, NE=45, E=90, SE=135, S=180, SW=225, W=270, NW=315).items()}


def survey():
    """{node index: {quadrant: [exists, plate]}} and the nodes' positions."""
    F = [f["properties"] for f in json.load(open(RAW / "sfgov/curb_ramps.geojson"))["features"]]
    F = [p for p in F if p["longitude"] and p["positiononreturn"] != "MB"]
    x, z = ll_to_xz(np.array([float(p["longitude"]) for p in F]), np.array([float(p["latitude"]) for p in F]))
    key = {}
    nodes, got = [], []
    for p, a, b in zip(F, x, z):
        k = (round(float(a), 1), round(float(b), 1))
        if k not in key:
            key[k] = len(nodes)
            nodes.append(k)
            got.append({})
        if p["curbreturnloc"] in QUAD:
            g = got[key[k]].setdefault(p["curbreturnloc"], [0, False])
            if p["crexist"] == "1":
                g[0] += 1
                g[1] |= p["detectablesurf"] == "1"
    return np.array(nodes), got


def place(blocks):
    """blocks: [(polygon, kind, kerb line or None)]. Returns [ramp], each with the index of its block."""
    f = WORK / "streets/crosswalks.pkl"
    bands = pickle.load(open(f, "rb")) if f.exists() else []
    lines, who = [], []
    for k, (_, _, kerb) in enumerate(blocks):
        if kerb is not None:
            for q in shapely.get_parts(shapely.line_merge(kerb) if kerb.geom_type != "LineString" else kerb):
                if q.geom_type == "LineString":
                    lines.append(q)
                    who.append(k)
    st = shapely.STRtree(lines)
    nodes, got = survey()
    nt = cKDTree(nodes)
    ramps, seen, corners = [], [], {}

    def add(p, u, k, line, n_ex):
        """p on the kerb, u the walking direction into the block."""
        s = line.project(shapely.Point(p))
        close = min(seen, key=lambda q: np.hypot(*(p - q)), default=None)
        if close is not None and np.hypot(*(p - close)) < 1.7:
            # two crosswalks that end at the same point: the second ramp moves on along the kerb
            t0 = line.project(shapely.Point(close))
            way = 1 if s >= t0 else -1
            for d in np.arange(1.8, 4.2, 0.2):
                q = np.array(line.interpolate(np.clip(t0 + way * d, 0, line.length)).coords[0])
                if np.hypot(*(q - close)) > 2.6:
                    p, s = q, t0 + way * d
                    break
        a, b = (np.array(line.interpolate(np.clip(s + d, 0, line.length)).coords[0]) for d in (-0.5, 0.5))
        t = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        kn = np.array([-t[1], t[0]])
        poly = blocks[k][0]
        if not poly.contains(shapely.Point(p + kn * 0.2)):
            kn = -kn
        c = kn @ u
        if c < 0.5:
            return False
        n = kn if c > 0.92 else (kn + u) / np.hypot(*(kn + u))
        if not poly.contains(shapely.Point(p + n * 2.6)):
            return False                                          # a narrow island: people walk through a cut, not over a ramp
        if any(np.hypot(*(p - q)) < 1.7 for q in seen):
            return False
        seen.append(p)
        ramps.append(dict(p=p, n=n, w=1.22, L=1.83, F=1.5, block=k, plate=n_ex))
        return True

    n_band = 0
    for b in bands:
        c, u = np.asarray(b["c"], float), np.asarray(b["u"], float)
        for sgn, ext in ((-1, -b["a"]), (1, b["b"])):
            d = u * sgn
            ray = LineString([c, c + d * (ext + 3.5)])
            best = None
            for i in st.query(ray, predicate="intersects"):
                x = shapely.get_coordinates(ray.intersection(lines[i]))
                for q in x:
                    e = abs(np.hypot(*(q - c)) - ext)
                    if best is None or e < best[0]:
                        best = (e, q, i)
            if best is None or best[0] > 3.5:
                continue
            _, p, i = best
            dist, j = nt.query(p)
            if dist > 32:
                continue
            v = p - nodes[j]
            ang = np.arctan2(v[0], v[1])
            q = sorted((abs((QUAD[r] - ang + np.pi) % (2 * np.pi) - np.pi), r) for r in got[j])
            if not q or q[0][0] > np.radians(48) or got[j][q[0][1]][0] == 0:
                continue
            r = q[0][1]
            if corners.get((j, r), 0) >= max(got[j][r][0], 2):
                continue
            if add(p, d, who[i], lines[i], got[j][r][1]):
                corners[j, r] = corners.get((j, r), 0) + 1
                n_band += 1
    # surveyed corners that no crosswalk reaches: one ramp in the middle of the return
    n_rest = miss = 0
    for j, g in enumerate(got):
        for r, (n, plate) in g.items():
            if n == 0 or corners.get((j, r)):
                continue
            d = np.array([np.sin(QUAD[r]), np.cos(QUAD[r])])
            ray = LineString([nodes[j], nodes[j] + d * 24])
            best = None
            for i in st.query(ray, predicate="intersects"):
                for q in shapely.get_coordinates(ray.intersection(lines[i])):
                    e = np.hypot(*(q - nodes[j]))
                    if best is None or e < best[0]:
                        best = (e, q, i)
            if best is None or not add(best[1], d, who[best[2]], lines[best[2]], plate):
                miss += 1
                continue
            n_rest += 1
    # neighbours at one corner share the space between them
    if ramps:
        P = np.array([r["p"] for r in ramps])
        d, i = cKDTree(P).query(P, k=2)
        for r, e in zip(ramps, d[:, 1]):
            r["F"] = float(np.clip((e - r["w"]) / 2 - 0.05, 0.35, 1.5))
    print(f"kerb ramps: {n_band} at crosswalks, {n_rest} at other surveyed corners, {miss} corners without a place; {sum(r['plate'] for r in ramps)} with domes")
    put(WORK / "ground_ramps.pkl", dict(ramps=ramps))
    return ramps
