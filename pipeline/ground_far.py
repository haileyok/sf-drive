"""Coarse ground for tiles far away: public/data/ground/{id}_far.sfm

  python ground_far.py [i_j ...]        # after ground_mesh.py's inputs: classes, surface

The same mesh names and materials as {id}.sfm. The kerb is a plain step (`curb`), there are no gutters, ramps, plates or caps on
walls; a retaining wall is a step as well. Every mesh hangs a skirt of SKIRT m from the tile's border, so that it closes
against the neighbour, coarse or fine.
"""
from __future__ import annotations

import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import shapely
import triangle as trilib

import ground_levels as gl
import ground_mesh as gm
import ground_profile as gp
import sfm
from common import TILE, WORK, tile_id
from ground_io import tile_file
from ground_mesh import CURB_H, LOT, MAT, PAVE, ROAD, SEA, _g

PROCS = int(os.environ.get("SF_PROCS", 18))
SKIRT = 1.0
SAME = dict(curbtop="sidewalk", tactile="sidewalk", ramp="sidewalk", median="sidewalk")
KIND = {c: ROAD if c in ("road", "water") else PAVE if c in ("sidewalk", "brick") else LOT for c in MAT}
SMALL = dict(road=25.0, water=25.0, lot=12.0)       # square metres; smaller pieces join what surrounds them
SMALL_ = 5.0
AREA = 0.45                     # coverage_simplify's tolerance: the square root of the area a dropped corner cuts off
TOL = dict(road=0.07, sidewalk=0.12, brick=0.12, lot=0.35, grass=0.25, dirt=0.25, rock=0.35, path=0.2, pitch=0.2, parking=0.2, meadow=0.25, ivy=0.25, weeds=0.25, mulch=0.25, water=9.0)
WELD = 0.18


def coverage(F, lv):
    """The tile's faces of level lv, one polygon per connected area of a class, simplified without gaps."""
    by = {}
    for f in F:
        if f[4] == lv:
            by.setdefault(SAME.get(f[1], f[1]), []).append(f[0])
    if not by:
        return [], []
    names, geo = [], []
    for c, ps in by.items():
        u = shapely.union_all(np.array(ps, dtype=object), grid_size=0.001)
        for p in shapely.get_parts(u):
            if p.geom_type == "Polygon" and p.area > 0:
                names.append(c)
                geo.append(p)
    # one set of nodes for all
    net = shapely.union_all(np.array([p.boundary for p in geo], dtype=object), grid_size=0.001)
    cells = [p for p in shapely.get_parts(shapely.polygonize(shapely.get_parts(net))) if p.area > 1e-5]
    rep = shapely.point_on_surface(np.array(cells, dtype=object))
    st = shapely.STRtree(geo)
    a, b = st.query(rep, predicate="intersects")
    own = np.full(len(cells), -1)
    own[a] = b
    keep = own >= 0
    cells, lab = np.array(cells, dtype=object)[keep], np.array(names, dtype=object)[own[keep]]
    # small pieces take their longest neighbour's class
    for _ in range(3):
        area = shapely.area(cells)
        lim = np.array([SMALL.get(c, SMALL_) for c in lab])
        thin = shapely.is_empty(shapely.buffer(cells, -0.35))
        tiny = np.nonzero((area < lim) | (thin & (lab != "road")))[0]
        if not len(tiny):
            break
        st = shapely.STRtree(cells)
        a, b = st.query(cells[tiny])
        m = tiny[a] != b
        a, b = a[m], b[m]
        L = shapely.length(shapely.intersection(shapely.boundary(cells[tiny[a]]), shapely.boundary(cells[b])))
        L = L + 1e-6 * np.minimum(area[b], 1e4)
        L[lab[b] == "water"] *= 0.2
        best = {}
        for q in np.argsort(L):
            if L[q] > 0.01:
                best[tiny[a[q]]] = b[q]
        new = lab.copy()
        for k in sorted(best, key=lambda k: area[k]):
            new[k] = new[best[k]] if area[best[k]] > area[k] else lab[best[k]]
        lab = new
        cells, lab = dissolve(cells, lab)
    ok = shapely.coverage_is_valid(cells)
    s = shapely.coverage_simplify(cells, AREA, simplify_boundary=False) if ok else cells
    polys, out = [], []
    for p, c in zip(s, lab):
        for q in shapely.get_parts(p):
            if q.area > 1e-4:
                polys.append(q)
                out.append(c)
    return polys, out


def dissolve(cells, lab):
    g, l = [], []
    for c in dict.fromkeys(lab):
        u = shapely.coverage_union_all(cells[lab == c])
        for p in shapely.get_parts(u):
            g.append(p)
            l.append(c)
    # a union drops no nodes, so the coverage stays one
    return np.array(g, dtype=object), np.array(l, dtype=object)


def tile(ij):
    i, j = ij
    F = _g["tiles"].get((i, j))
    if not F:
        return None
    two = any(w.intersects(shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)) for w in _g["windows"])
    street = "upper" if two else "street"
    parts = [layer(i, j, F, 0, street, "lot", "road")]
    if two:
        parts.append(layer(i, j, F, 1, "lower", "lower", "lower"))
    D = _g["decks"].get((i, j))
    if D:
        parts.append(layer(i, j, [(*f[:4], 0) for f in D], 0, "deck", "deck", "deck"))
    by = {}
    for ms in parts + [_g["extra_far"].get((i, j), [])]:
        for m in ms:
            by.setdefault(m["name"], []).append(m)
    meshes = []
    for name, ms in by.items():
        k, o = 0, dict(name=name, material=ms[0]["material"])
        ix = []
        for m in ms:
            ix.append(np.asarray(m["index"]) + k)
            k += len(m["position"])
        o["index"] = np.concatenate(ix)
        for a in ("position", "normal", "uv"):
            if a in ms[0]:
                o[a] = np.concatenate([m[a] for m in ms])
        meshes.append(o)
    path = tile_file(f"{tile_id(i, j)}_far.sfm")
    tmp = path.with_suffix(".tmp")
    sfm.write(tmp, meshes)
    tmp.replace(path)
    return tile_id(i, j), sum(len(m["index"]) for m in meshes), path.stat().st_size, {m["name"]: len(m["index"]) for m in meshes}


def layer(i, j, F, lv, street, lot, quad):
    org = np.array([i * TILE, j * TILE])
    polys, names = coverage(F, lv)
    if not polys:
        return []
    segs, own = [], []
    for k, f in enumerate(polys):
        for r in [f.exterior] + list(f.interiors):
            c = np.round(np.asarray(r.coords) * 1000).astype(np.int64)
            segs.append(np.concatenate([c[:-1], c[1:]], 1))
            own.append(np.full(len(c) - 1, k))
    segs, own = np.concatenate(segs), np.concatenate(own)
    flip = (segs[:, 0] > segs[:, 2]) | ((segs[:, 0] == segs[:, 2]) & (segs[:, 1] > segs[:, 3]))
    segs[flip] = segs[flip][:, [2, 3, 0, 1]]
    ok = (segs[:, :2] != segs[:, 2:]).any(1)
    segs, own = segs[ok], own[ok]
    ue, inv = np.unique(segs, axis=0, return_inverse=True)
    tol = np.full(len(ue), 9.0)
    np.minimum.at(tol, inv.ravel(), np.array([TOL[c] for c in names])[own])
    a, b = ue[:, :2] / 1000.0, ue[:, 2:] / 1000.0
    border = ((a == b) & ((a == org) | (a == org + TILE))).any(1)
    tol[border] = 0.08
    _, A, B = gm.split_edges(a, b, tol, np.full(len(ue), 3.0), np.zeros(len(ue), int), [street, lot] if lot != street else [street], None, maxlen=64.0)
    key, vinv = np.unique(np.round(np.concatenate([A, B]) * 10000).astype(np.int64), axis=0, return_inverse=True)
    vinv = vinv.ravel()
    V = key / 10000.0
    E = np.column_stack([vinv[:len(A)], vinv[len(A):]])
    q, qs = gm.interior(i, j, names, polys, quad, TOL, {}, 4)
    if len(q):
        st = shapely.STRtree(shapely.linestrings(np.stack([V[E[:, 0]], V[E[:, 1]]], 1)))
        ix, d = st.query_nearest(shapely.points(q), return_distance=True, all_matches=False)
        dist = np.zeros(len(q))
        dist[ix[0]] = d
        q = q[dist > np.clip(0.3 * qs, 1.0, 3.0)]
    rep = shapely.get_coordinates(shapely.point_on_surface(np.array(polys, dtype=object))) - org
    reg = np.column_stack([rep, np.arange(len(polys)) + 1.0, np.zeros(len(polys))])
    t = trilib.triangulate(dict(vertices=np.concatenate([V, q]) - org, segments=E, regions=reg), "pA")
    T, W = t["triangles"].astype(np.int64), t["vertices"] + org
    fid = t["triangle_attributes"].ravel().astype(int) - 1
    T, fid = T[fid >= 0], fid[fid >= 0]
    cls = np.array(names, dtype=object)[fid]
    p0, p1, p2 = W[T[:, 0]], W[T[:, 1]], W[T[:, 2]]
    ar = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    T[ar < 0] = T[ar < 0][:, [0, 2, 1]]
    grp = np.array([KIND[c] for c in names])[fid]
    nw = len(W)
    H, G, used = np.zeros((3, nw)), np.zeros((3, nw, 2)), np.zeros((3, nw), bool)
    for g, lev, dy in ((ROAD, quad, 0.0), (PAVE, street, CURB_H), (LOT, lot, CURB_H)):
        u = np.unique(T[grp == g])
        used[g, u] = True
        H[g, u] = gm.height(W[u], lev) + dy
        G[g, u] = gp.slope(_g["H"][lev], W[u])
    m = used[ROAD] & (used[PAVE] | used[LOT])                # the crown ends at the kerb
    H[ROAD, m] = gm.height(W[m], street)
    for hi, lo, dy in ((LOT, PAVE, 0.0), (LOT, ROAD, CURB_H)):
        m = used[hi] & used[lo] & (np.abs(H[hi] - H[lo] - dy) < WELD)
        H[hi, m], G[hi, m] = H[lo, m] + dy, G[lo, m]

    def normals(g):
        n = np.column_stack([-g[:, 0], np.ones(len(g)), -g[:, 1]])
        return n / np.linalg.norm(n, axis=1)[:, None]

    # edges of the tile that nobody shares
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    tid = np.tile(np.arange(len(T)), 3)
    code, rev = e[:, 0] * nw + e[:, 1], e[:, 1] * nw + e[:, 0]
    pa, pb = W[e[:, 0]] - org, W[e[:, 1]] - org
    out = ((np.abs(pa - pb) < 1e-6) & ((np.abs(pa) < 1e-6) | (np.abs(pa - TILE) < 1e-6))).any(1) & ~np.isin(code, rev)
    steps = []
    gm.steps(steps, W, T, grp, cls, H, org)
    meshes = []
    for c in dict.fromkeys(names):
        s = cls == c
        if c == "water":
            u, ix = np.unique(T[s], return_inverse=True)
            meshes.append(dict(name="water", material="water", index=ix.reshape(-1, 3), normal=np.tile([0.0, 1, 0], (len(u), 1)),
                               position=np.column_stack([W[u, 0] - org[0], np.full(len(u), SEA), W[u, 1] - org[1]])))
            continue
        k = KIND[c]
        u, ix = np.unique(T[s], return_inverse=True)
        P, N, I = np.column_stack([W[u, 0] - org[0], H[k, u], W[u, 1] - org[1]]), normals(G[k, u]), ix.reshape(-1, 3)
        q = out & s[tid]
        if q.any():
            a, b = np.searchsorted(u, e[q, 0]), np.searchsorted(u, e[q, 1])
            n0, m = len(P), len(a)
            low = np.array([0, SKIRT, 0])
            P = np.concatenate([P, P[a] - low, P[b] - low])
            N = np.concatenate([N, N[a], N[b]])
            la, lb = n0 + np.arange(m), n0 + m + np.arange(m)
            # the ground is on the left of a -> b, the skirt looks to the right
            I = np.concatenate([I, np.column_stack([la, lb, b]), np.column_stack([la, b, a])])
        o = dict(name=c, material=MAT[c], index=I, position=P, normal=N)
        if c in ("sidewalk", "brick"):
            o["uv"] = P[:, [0, 2]]
        if c in gm.SIGN:
            o["uv"] = np.tile([float(gm.SIGN[c]), 0.0], (len(P), 1))
        elif c == "parking":                       # the shader's sign for asphalt, as in ground_mesh.py
            o["uv"] = np.tile([1.0, 0.0], (len(P), 1))
        elif c == "path":                          # one kind for a whole triangle
            kind = np.repeat(gm.paving(P[I].mean(1)[:, [0, 2]] + org), 3)
            kind[(kind >= 1000) & (kind < gm.SQUARE)] = 0                 # joints are too thin from here
            k_, ix = np.unique(np.column_stack([I.ravel(), kind]), axis=0, return_inverse=True)
            o.update(index=ix.reshape(-1, 3), position=P[k_[:, 0]], normal=N[k_[:, 0]], uv=gm.numbers(k_[:, 1]))
        meshes.append(o)
    for m in steps:
        if m["name"] == "kerb":
            m["name"] = "curb"
        meshes.append(m)
    return meshes


def _init():
    gm._init(far=True)
    r = WORK / "ground_structures_far.pkl"
    _g["extra_far"] = pickle.load(open(r, "rb")) if r.exists() else {}


def main(only=None):
    from common import tiles

    jobs = [t for t in tiles() if not only or tile_id(*t) in only]
    with Pool(min(PROCS, len(jobs)), _init) as pool:
        res = [r for r in pool.imap_unordered(tile, jobs, chunksize=2) if r]
    n = np.array([r[1] for r in res])
    print(f"{len(res)} far tiles, {n.sum() / 1e6:.2f} M triangles, per tile median {np.median(n):.0f}, p90 {np.percentile(n, 90):.0f}, max {n.max()}"
          f" ({res[int(n.argmax())][0]}); {sum(r[2] for r in res) / 1e6:.0f} MB")
    tot = {}
    for r in res:
        for k, v in r[3].items():
            tot[k] = tot.get(k, 0) + v
    print(dict(sorted(tot.items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main(set(sys.argv[1:]))
