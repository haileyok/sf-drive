"""Walks of brick and of stone where the city has them, instead of concrete slabs: Jackson Square's brick (the 400 block of Jackson Street,
Montgomery to Sansome: red pavers in running bond, a soldier course along the kerb, corners left in concrete for their ramps) and the stone of
Hotaling Place (granite flags in courses of random length).

Every unit is its own piece: a top a little proud of its neighbours or sunk, tipped by a few mm, with a chamfered edge down to the joint; the
joints are a floor of sand a few mm down. Each unit its own tint, as fired bricks and cut stones are.

  zones(walk, box) -> [(polygon, pattern, axis)]       where these walks lie (axis: a line their courses follow when there is no kerb)
  lay(zone, pattern, kerbs, axis, holes, trees, surface, rng) -> ({name: (V, N, F[, C])}, units): paver / flag, and their joints
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from geo import polys, triangulate
from tiles import R7

KERB_W = 0.17           # the kerb's own top, from the line of its foot (as slabs.py)
LIFT = 1.8              # m from a tree inside which roots lift the units (for a trunk of 30 cm: slabs.reach() scales it by the trunk)

# unit: length along the course, width across it (pitch, joint included); joint: its width; depth: the sand under the top; bevel: the
# chamfer's width; settle and tip: how far a unit sinks (sd, m) and how steeply it may lie (largest slope); wave: the bed's own undulation (m)
PATTERNS = {
    "brick": dict(unit=(0.2032, 0.1016), joint=0.004, depth=0.005, bevel=0.003, settle=0.0012, tip=0.006, wave=0.005, soldier=True),
    "stone": dict(unit=(None, 0.30), length=(0.45, 0.9), joint=0.006, depth=0.006, bevel=0.004, settle=0.001, tip=0.004, wave=0.004, soldier=False),
}

NAMES = {"brick": "paver", "stone": "flag"}          # the meshes' names (and materials): a unit of brick, a flag of stone

# (pattern, street, its ends at these cross streets or None for all of it, half width that holds its walks, cross streets' walks kept clear)
WALKS = [
    ("brick", "Jackson Street", ("Montgomery Street", "Sansome Street"), 9.5, 9.0),
    ("stone", "Hotaling Place", None, 4.0, 9.5),
]


def _graph():
    d = json.loads((R7 / "data/roadgraph.json").read_text())
    nodes = {n["id"]: (n["x"], n["z"]) for n in d["nodes"]}
    return nodes, d["edges"]


def _path(nodes, edges, street, ends):
    """The street's middle line, between the crossings with two others (or all of it), as a LineString."""
    mine = [e for e in edges if e["name"] == street]
    if not mine:
        return None
    adj = {}
    for e in mine:
        adj.setdefault(e["a"], []).append(e["b"])
        adj.setdefault(e["b"], []).append(e["a"])
    if ends is None:
        return shapely.line_merge(shapely.MultiLineString([[nodes[e["a"]], nodes[e["b"]]] for e in mine]))
    at = []
    for x in ends:
        theirs = {n for e in edges if e["name"] == x for n in (e["a"], e["b"])}
        k = [n for n in adj if n in theirs]
        if not k:
            return None
        at.append(k[0])
    prev, q = {at[0]: None}, [at[0]]
    while q:
        n = q.pop(0)
        if n == at[1]:
            break
        for m in adj[n]:
            if m not in prev:
                prev[m] = n
                q.append(m)
    if at[1] not in prev:
        return None
    line, n = [], at[1]
    while n is not None:
        line.append(nodes[n])
        n = prev[n]
    return shapely.LineString(line[::-1])


def zones(walk, box):
    """[(polygon, pattern, axis LineString)] of the walks above that lie in the box."""
    nodes, edges = _graph()
    area = shapely.box(*box).buffer(30)
    out = []
    for pattern, street, ends, half, clear in WALKS:
        line = _path(nodes, edges, street, ends)
        if line is None or not line.intersects(area):
            continue
        z = shapely.intersection(walk, line.buffer(half, cap_style="flat"))
        names = set(ends or ()) | {e["name"] for e in edges if e["name"] and e["name"] != street and e["cls"] != "service"}
        others = [shapely.LineString([nodes[e["a"]], nodes[e["b"]]]) for e in edges if e["name"] in names and e["name"] != street]
        others = [o for o in others if o.distance(line) < half + clear + 5]
        if others:
            z = shapely.difference(z, shapely.union_all([o.buffer(clear) for o in others]))
        for p in polys(z, 1.0):
            out.append((p, pattern, line))
    return out


def _frame(p, kerbs, axis):
    """Where a zone's courses start and which way they run: the nearest kerb run (a, b, into the walk), else the axis line."""
    best = None
    for a, b in kerbs:
        L = shapely.LineString([a, b])
        d = p.distance(L)
        if d < 0.6 and L.length > 2:
            share = shapely.intersection(L, p.buffer(0.6)).length            # the run along most of the zone's edge
            if best is None or share > best[3]:
                best = (d, np.asarray(a, float), np.asarray(b, float), share)
    if best is not None:
        a, b = best[1], best[2]
        off = KERB_W
    else:
        q = nearest_points(axis, p.centroid)[0] if axis is not None else p.centroid
        s = axis.project(q) if axis is not None else 0
        a = np.asarray(axis.interpolate(max(s - 1, 0)).coords[0]); b = np.asarray(axis.interpolate(s + 1).coords[0])
        off = None
    u = (b - a) / np.hypot(*(b - a))
    n = np.array([-u[1], u[0]])
    c = np.asarray(p.representative_point().coords[0])
    if off is not None and (c - a) @ n < 0:
        n = -n
    if off is None:                                       # no kerb: the courses run along the axis, from the zone's one side
        q = np.concatenate([np.asarray(r.coords) for r in (p.exterior, *p.interiors)])
        a = a + n * ((q - a) @ n).min()
        off = 0.0
    return a, u, n, off


def cells(p, pattern, frame, rng):
    """The units' outlines over a zone, before their joints are cut."""
    P = PATTERNS[pattern]
    a, u, n, off = frame
    q = np.concatenate([np.asarray(r.coords) for r in (p.exterior, *p.interiors)])
    uu, vv = (q - a) @ u, (q - a) @ n
    u0, u1, v1 = uu.min() - 1, uu.max() + 1, vv.max() + 0.5
    rects = []
    w = P["unit"][1]
    v = off
    if P["soldier"]:                                       # a course of bricks across, along the kerb
        L = P["unit"][0]
        k = np.arange(np.floor(u0 / w), np.ceil(u1 / w))
        rects += [(k * w, (k + 1) * w, np.full(len(k), v), np.full(len(k), v + L))]
        v += L
    row = 0
    while v < v1:
        if P["unit"][0] is not None:
            L = P["unit"][0]
            sh = (row % 2) * L / 2
            k = np.arange(np.floor((u0 - sh) / L), np.ceil((u1 - sh) / L))
            rects += [(k * L + sh, (k + 1) * L + sh, np.full(len(k), v), np.full(len(k), v + w))]
        else:
            lo, hi = P["length"]
            e = [u0 - rng.uniform(0, hi)]
            while e[-1] < u1:
                e.append(e[-1] + rng.uniform(lo, hi))
            e = np.array(e)
            rects += [(e[:-1], e[1:], np.full(len(e) - 1, v), np.full(len(e) - 1, v + w))]
        v += w
        row += 1
    U0 = np.concatenate([r[0] for r in rects]); U1 = np.concatenate([r[1] for r in rects])
    V0 = np.concatenate([r[2] for r in rects]); V1 = np.concatenate([r[3] for r in rects])
    corners = np.stack([np.column_stack([U0, V0]), np.column_stack([U1, V0]), np.column_stack([U1, V1]), np.column_stack([U0, V1]), np.column_stack([U0, V0])], 1)
    world = a + corners[..., :1] * u + corners[..., 1:] * n
    R = shapely.polygons(world)
    keep = shapely.intersects(R, p)
    return shapely.intersection(R[keep], p)


def _wave(xz, seed, amp, length=1.6):
    """The bed's own undulation: a few long waves at random angles, the same at the same place."""
    r = np.random.default_rng(seed)
    y = np.zeros(len(xz))
    for _ in range(5):
        t = r.uniform(0, np.pi)
        k = 2 * np.pi / (length * r.uniform(0.6, 1.8))
        y += np.sin(xz @ np.array([np.cos(t), np.sin(t)]) * k + r.uniform(0, 2 * np.pi))
    return amp * y / np.sqrt(5 / 2) / 2


def tone(pattern, rng):
    """A unit's tint (sRGB bytes, a = 255)."""
    if pattern == "brick":
        g = rng.random()
        k = rng.normal(1.0, 0.07)
        if g < 0.06:
            t = np.array([0.62, 0.58, 0.58])           # fired too hard: almost brown-black
        elif g < 0.2:
            t = np.array([1.06, 1.10, 1.02])           # paler, more orange
        elif g < 0.35:
            t = np.array([0.86, 0.80, 0.80])           # darker, browner
        else:
            t = np.array([1.0, 1.0, 1.0])
        rgb = np.clip(t * k, 0, 1.25) / 1.25
    else:
        k = rng.normal(1.0, 0.05)
        t = np.array([1.0, 1.0, 1.0]) + rng.normal(0, 0.015, 3)
        rgb = np.clip(t * k, 0, 1.25) / 1.25
    return np.array([*np.clip(rgb ** (1 / 2.2) * 255, 0, 255), 255]).round().astype(np.uint8)


def _unit(p, bevel, depth):
    """A unit's top (the polygon less the chamfer) and the chamfer's ring down to the joint's floor: (V2, drop per vertex, F, outward normal
    share per vertex), or None for a sliver."""
    p = orient(shapely.remove_repeated_points(p, 1e-6))
    if p.interiors or p.area < 2e-4:
        return None
    o = np.asarray(p.exterior.coords)[:-1]
    if len(o) < 3:
        return None
    inner = p.buffer(-bevel, join_style="mitre", mitre_limit=3.0)
    if inner.geom_type != "Polygon" or inner.is_empty or inner.area < 0.3 * p.area:
        V2, F = triangulate(p)
        return V2, np.full(len(V2), depth * 0.3), F, np.zeros(len(V2))
    ii = np.asarray(orient(inner).exterior.coords)[:-1]
    if len(ii) != len(o):
        V2, F = triangulate(p)
        return V2, np.zeros(len(V2)), F, np.zeros(len(V2))
    # match the rings' starts: each outer corner with its nearest inner one
    s = int(np.argmin(np.hypot(*(ii - o[0]).T)))
    ii = np.roll(ii, -s, 0)
    m = len(o)
    if len(o) == 4:
        Ft = np.array([[0, 1, 2], [0, 2, 3]])
    else:
        Vt, Ft = triangulate(shapely.Polygon(ii))
        if len(Vt) != m:
            return None
        kd = cKDTree(ii)
        Ft = kd.query(Vt)[1][Ft]
    k = np.arange(m)
    k1 = (k + 1) % m
    # anticlockwise rings (x, z): the ring's quads join top corner k, k1 to outer k, k1
    ring = np.concatenate([np.column_stack([k, m + k, m + k1]), np.column_stack([k, m + k1, k1])])
    V2 = np.concatenate([ii, o])
    F = np.concatenate([Ft, ring])
    drop = np.concatenate([np.zeros(m), np.full(m, depth)])
    out = np.concatenate([np.zeros(m), np.ones(m)])
    return V2, drop, F, out


def lay(zone, pattern, kerbs, axis, holes, trees, surface, rng):
    """The units of one zone, their joints' floor: {name: (V, N, F[, C])}."""
    P = PATTERNS[pattern]
    hole = shapely.union_all([h for h in holes if h.intersects(zone)]) if holes else shapely.Polygon()
    frame = _frame(zone, kerbs, axis)
    C = shapely.difference(cells(zone, pattern, frame, rng), hole)
    C = shapely.buffer(C, -P["joint"] / 2, join_style="mitre")
    from slabs import reach
    trees, lift, most = reach(trees)                      # (x, z), how far and how much each tree's roots lift, by its trunk
    tk = cKDTree(trees) if len(trees) else None
    seed = int(rng.integers(1 << 30))
    Vs, Ns, Fs, Cs, nv, count = [], [], [], [], 0, 0
    for c in C:
        for p in polys(c, 2e-4):
            u = _unit(p, P["bevel"], P["depth"])
            if u is None:
                continue
            V2, drop, F, out = u
            base = surface(V2)
            c0 = V2.mean(0)
            t = rng.uniform(0, 2 * np.pi)
            g = rng.uniform(0, P["tip"]) * (1 if rng.random() > 0.08 else 2.5)
            y = base + _wave(V2, seed, P["wave"]) + np.clip(rng.normal(-0.0005, P["settle"]), -0.004, 0.002) + g * ((V2 - c0) @ np.array([np.cos(t), np.sin(t)]))
            if tk is not None:
                d, k = tk.query(c0)
                if d < lift[k]:
                    y = y + rng.uniform(0.0, most[k] - 0.005) * (1 - d / lift[k]) ** 1.5 * (1 + 0.3 * ((V2 - c0) @ (c0 - trees[k])) / max(d, 0.3))
            y = np.maximum(y, base - P["depth"] + 0.001) - drop
            y = np.where(out == 1, np.minimum(y, base - P["depth"]), y)         # the chamfer's foot on the sand, however the unit lies
            V = np.column_stack([V2[:, 0], y, V2[:, 1]])
            # normals: up on the top, half way out on the chamfer's foot, so that the edge reads round
            N = np.zeros_like(V); N[:, 1] = 1.0
            if out.any():
                ctr = V2[out == 0].mean(0)
                d2 = V2 - ctr
                d2 /= np.maximum(np.hypot(*d2.T), 1e-9)[:, None]
                N[out == 1, 0] = d2[out == 1, 0] * 0.9; N[out == 1, 2] = d2[out == 1, 1] * 0.9
            N /= np.linalg.norm(N, axis=1, keepdims=True)
            A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            up = np.cross(Cc - A, B - A)[:, 1]
            F = np.where((up < 0)[:, None], F[:, [0, 2, 1]], F)
            Vs.append(V); Ns.append(N); Fs.append(F + nv); Cs.append(np.tile(tone(pattern, rng), (len(V), 1))); nv += len(V)
            count += 1
    out = {}
    name = NAMES[pattern]
    if Vs:
        out[name] = (np.concatenate(Vs), np.concatenate(Ns).astype(np.float32), np.concatenate(Fs), np.concatenate(Cs))
    # the joints' floor: the zone, the sand's depth down, under all of it
    Vs, Fs, nv = [], [], 0
    for g in polys(shapely.difference(zone, hole), 1e-4):
        V2, F = triangulate(g)
        if len(F):
            Vs.append(np.column_stack([V2[:, 0], surface(V2) - P["depth"], V2[:, 1]])); Fs.append(F + nv); nv += len(V2)
    if Vs:
        V = np.concatenate(Vs)
        out[f"{name} joint"] = (V, np.tile([0, 1.0, 0], (len(V), 1)), np.concatenate(Fs))
    return out, count
