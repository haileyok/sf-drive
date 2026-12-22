"""Kerb ramps and the lowered kerbs in front of garages: where, which way, how wide. Called by ground_classes.py, which knows the final kerb lines.

Position: the ends of STREETS' crosswalk bands (WORK/streets/crosswalks.pkl; they were fitted to the paint in the aerial).
Existence and dome plates: the city's survey (sfgov/curb_ramps.geojson), which knows the corner but only the
intersection's centre as a position. Corners with a surveyed ramp but no crosswalk band get one in the middle of the return.
Garages: WORK/driveways.json (BUILDINGS); doors side by side share one cut. A drive has `drive` = True, no domes and a short apron.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from common import RAW, WORK, ll_to_xz
import ground_sites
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


def drives(lines, who, blocks, ramps):
    """Kerb cuts in front of the garage doors, where the kerb is straight and no corner ramp is near."""
    f = WORK / "driveways.json"
    if not f.exists():
        print("no driveways.json: no kerb cuts")
        return []
    D = np.array(json.loads(f.read_text()) + [list(c) for c in ground_sites.CUTS], float)
    st = shapely.STRtree(lines)
    dirs = np.column_stack([np.sin(D[:, 3]), np.cos(D[:, 3])])
    got = {}
    for (x, z, w, _), d in zip(D, dirs):
        ray = LineString([(x, z), (x + d[0] * 14, z + d[1] * 14)])
        best = None
        for i in st.query(ray, predicate="intersects"):
            for q in shapely.get_coordinates(ray.intersection(lines[i])):
                e = np.hypot(*(q - [x, z]))
                if best is None or e < best[0]:
                    best = (e, q, i)
        if best is not None:
            s = lines[best[2]].project(shapely.Point(best[1]))
            got.setdefault(best[2], []).append([s - w / 2 - 0.15, s + w / 2 + 0.15])
    corner = cKDTree(np.array([r["p"] for r in ramps])) if ramps else None
    out, lost = [], 0
    for i, iv in sorted(got.items()):
        line, k = lines[i], who[i]
        iv.sort()
        cuts = [iv[0]]
        for a, b in iv[1:]:
            if a - cuts[-1][1] < 1.1:                              # no stub of kerb between two doors
                cuts[-1][1] = max(cuts[-1][1], b)
            else:
                cuts.append([a, b])
        # a wide one is cut into planes of its own where the kerb bends
        for q, (a, b) in enumerate(cuts):
            room = min(a - cuts[q - 1][1] if q else 9.0, cuts[q + 1][0] - b if q + 1 < len(cuts) else 9.0)
            F = float(np.clip(room / 2 - 0.05, 0.35, 0.55))
            if a - F < 0 or b + F > line.length:
                lost += 1
                continue
            c = np.array([line.interpolate(v).coords[0] for v in np.linspace(a - F, b + F, 9)])
            t = (c[-1] - c[0]) / np.hypot(*(c[-1] - c[0]))
            n = np.array([-t[1], t[0]])
            m = np.array(line.interpolate((a + b) / 2).coords[0])
            if not blocks[k][0].contains(shapely.Point(m + n * 0.2)):
                n = -n
            if np.abs((c - c[0]) @ n).max() > 0.05 or not blocks[k][0].contains(LineString([m + n * 0.05, m + n * 2.2])):
                lost += 1
                continue
            if corner is not None and corner.query(m)[0] < (b - a) / 2 + F + 2.2:
                lost += 1
                continue
            L = 0.95 + 0.35 * (np.abs(m @ [12.9898, 78.233]) % 1)
            out.append(dict(p=m, n=n, w=float(b - a), L=float(L), F=F, block=k, plate=False, drive=True))
    print(f"garages: {len(D)} doors, {len(out)} kerb cuts, {lost} without room")
    return out


def out_of_notch(poly, line, s):
    """Where the kerb jumps back (a bay beside a bulb, an inner corner), a ramp's plane would be cut in pieces: it moves along the kerb to the nearest 2.2 m that are straight or bend outward."""
    at = lambda v: shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(v, 0, line.length)))
    q, e = at(np.array([s, s + 0.2]))
    side = 1 if poly.contains(shapely.Point((q + e) / 2 + np.array([-(e - q)[1], (e - q)[0]]))) else -1      # which hand the block lies on

    def hollow(s):
        """How far the kerb lies behind a rule of 1 m laid along it, at the worst place."""
        v = np.linspace(s - 1.1, s + 1.1, 12)
        a, m, b = at(v - 0.5), at(v), at(v + 0.5)
        t = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
        return (side * ((m - a)[:, 1] * t[:, 0] - (m - a)[:, 0] * t[:, 1])).max()
    if hollow(s) < 0.05:
        return s
    for a in np.arange(0.2, 4.1, 0.2):
        for v in (s + a, s - a):
            if 1.6 < v < line.length - 1.6 and hollow(v) < 0.02:
                return v
    return s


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
    ramps, seen, corners = [], {}, {}

    def around(p):
        """The ramps' places in the 3 x 3 squares of 2 m about p."""
        i, k = int(p[0] // 2), int(p[1] // 2)
        return [q for a in (-1, 0, 1) for b in (-1, 0, 1) for q in seen.get((i + a, k + b), ())]

    def add(p, u, k, line, n_ex):
        """p on the kerb, u the walking direction into the block."""
        s = line.project(shapely.Point(p))
        close = min(around(p), key=lambda q: np.hypot(*(p - q)), default=None)
        if close is not None and np.hypot(*(p - close)) < 1.7:
            # two crosswalks that end at the same point: the second ramp moves on along the kerb
            t0 = line.project(shapely.Point(close))
            way = 1 if s >= t0 else -1
            for d in np.arange(1.8, 4.2, 0.2):
                q = np.array(line.interpolate(np.clip(t0 + way * d, 0, line.length)).coords[0])
                if np.hypot(*(q - close)) > 2.6:
                    p, s = q, t0 + way * d
                    break
        v = out_of_notch(blocks[k][0], line, s)
        if v != s:
            s, p = v, np.array(line.interpolate(v).coords[0])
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
        if any(np.hypot(*(p - q)) < 1.7 for q in around(p)):
            return False
        seen.setdefault((int(p[0] // 2), int(p[1] // 2)), []).append(p)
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
    ramps += drives(lines, who, blocks, ramps)
    put(WORK / "ground_ramps.pkl", dict(ramps=ramps))
    return ramps


_ramps = None


def _corners():
    """(tree over the ramps' feet, the ramps) of the last run, without the garages'."""
    global _ramps
    if _ramps is None:
        f = WORK / "ground_ramps.pkl"
        R = [q for q in pickle.load(open(f, "rb"))["ramps"] if not q.get("drive")] if f.exists() else []
        _ramps = (cKDTree([q["p"] for q in R]) if R else None, R)
    return _ramps


def taken():
    """The ramps as occupied places: (x, z, radius)."""
    return [(float(c[0]), float(c[1]), q["w"] / 2) for q in _corners()[1] for c in (q["p"] + q["n"] * a for a in (0.45, 1.35))]


def clear(P, r=0.25, free=None):
    """Places for poles, boxes and signs: what would stand on a kerb ramp moves along the kerb to its nearer side. r = half the foot's width.
    Garages' lowered kerbs don't count. Needs WORK/ground_ramps.pkl, so the ground comes before what is placed; without it nothing moves. free(place) -> may something stand there?"""
    P = np.atleast_2d(np.asarray(P, float)).copy()
    tree, R = _corners()
    if tree is None or not len(P):
        return P
    for i, near in enumerate(tree.query_ball_point(P, 3.2)):
        if not near:
            continue
        def on(c, R=R, near=near):
            for k in near:
                q = R[k]
                d, t = c - q["p"], np.array([-q["n"][1], q["n"][0]])
                if -0.3 < d @ q["n"] < q["L"] + r and abs(d @ t) < q["w"] / 2 + r:
                    return q, t, float(d @ t)
        hit = on(P[i])
        if not hit:
            continue
        q, t, b = hit
        best = None
        for sg in (1, -1):                                                 # to either side, over the next ramp as well if there is one
            c = P[i] + t * (sg * (q["w"] / 2 + r + 0.02) - b)
            h = on(c)
            if h and h[0] is not q:
                m, u, a = h
                s2 = np.sign(u @ t) * sg
                c = c + u * (s2 * (m["w"] / 2 + r + 0.02) - a)
                h = on(c)
            far = np.hypot(*(c - P[i]))
            if not h and far < 3.0:
                far += 9.0 * (free is not None and not free(c))              # the other side first, rather there than on the ramp
                if best is None or far < best[0]:
                    best = (far, c)
        if best:
            P[i] = best[1]
    return P
