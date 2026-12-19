"""Ground meshes per tile: public/data/ground/{id}.sfm

  python ground_mesh.py [i_j ...]

Every tile is one constrained Delaunay triangulation of the partition's edges plus interior points from a
quadtree on the surface's curvature. Edges are subdivided by a rule that depends only on the edge and the
height grid, so both sides of an edge (and both tiles at a border) get the same vertices.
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
import sfm
from common import OUT, TILE, WORK, tile_id
from ground_surface import CURB_H
from heightfield import NX, NZ, X0, Z0

PROCS = int(os.environ.get("SF_PROCS", 18))
MAT = dict(road="asphalt", curbtop="curb", sidewalk="sidewalk", brick="sidewalk_brick", median="sidewalk", lot="lot", grass="grass",
           dirt="dirt", rock="rock", path="path", pitch="path", water="water")
LOTS = {"lot", "grass", "dirt", "rock", "path", "pitch"}
RAISED = {"curbtop", "sidewalk", "brick", "median", "lot", "grass", "dirt", "rock", "path", "pitch"}
# largest vertical error of the mesh against the height grid, metres
TOL = dict(road=0.010, curbtop=0.012, sidewalk=0.014, brick=0.012, median=0.014, lot=0.07, grass=0.045, dirt=0.05, rock=0.07,
           path=0.03, pitch=0.03, water=9.0)
MINSTEP = dict(rock=1, dirt=2, grass=2)
SEA = 0.0
_g = {}


def _init():
    _g["H"] = {k: np.load(WORK / f"ground_h_{k}.npy", mmap_mode="r") for k in ("street", "lot", "lower", "upper", "deck")}
    _g["windows"] = [shapely.box(*b).buffer(4) for b, _ in gl.windows()]
    _g["bld"] = np.load(WORK / "surface_class.npy", mmap_mode="r")
    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    _g["sides"], _g["blocks"] = S["sides"], S["blocks"]
    t, d = {}, {}
    for f, lv in zip(S["faces"], S["level"]):
        t.setdefault(f[:2], []).append((*f[2:], int(lv)))
    for f in S["decks"]:
        d.setdefault(f[:2], []).append((*f[2:], 0))
    _g["tiles"], _g["decks"] = t, d
    import ground_walls
    _g["walls"] = ground_walls.tiles(pickle.load(open(WORK / "ground_walls.pkl", "rb")))
    r = WORK / "ground_structures.pkl"
    _g["extra"] = pickle.load(open(r, "rb")) if r.exists() else {}
    r = WORK / "ground_ramps.pkl"
    _g["ramps"] = pickle.load(open(r, "rb")) if r.exists() else None


def height(p, lev="street"):
    """Bilinear road level at world points (n, 2)."""
    H = _g["H"][lev]
    fx, fz = np.clip(p[:, 0] - X0, 0, NX - 1.001), np.clip(p[:, 1] - Z0, 0, NZ - 1.001)
    i, k = fx.astype(int), fz.astype(int)
    u, v = fx - i, fz - k
    return ((H[k, i] * (1 - u) + H[k, i + 1] * u) * (1 - v) + (H[k + 1, i] * (1 - u) + H[k + 1, i + 1] * u) * v)


def normal(p, lev="street", e=1.0):
    gx = (height(p + [e, 0], lev) - height(p - [e, 0], lev)) / (2 * e)
    gz = (height(p + [0, e], lev) - height(p - [0, e], lev)) / (2 * e)
    n = np.column_stack([-gx, np.ones(len(p)), -gz])
    return n / np.linalg.norm(n, axis=1)[:, None]


def split_edges(a, b, tol, minlen, levs, maxlen=24.0):
    """Bisect edges until linear interpolation meets tol. Returns the pieces in order per edge."""
    owner = np.arange(len(a))
    t = np.linspace(0, 1, 11)[1:-1]
    done = []
    par = np.column_stack([np.zeros(len(a)), np.ones(len(a))])
    while len(a):
        L = np.hypot(*(b - a).T)
        err = np.zeros(len(a))
        for lev in levs:
            ha, hb = height(a, lev), height(b, lev)
            for s in t:
                err = np.maximum(err, np.abs(height(a + (b - a) * s, lev) - (ha + (hb - ha) * s)))
        sp = ((err > tol[owner]) & (L > 2 * minlen[owner])) | (L > maxlen)
        done.append((owner[~sp], par[~sp], a[~sp], b[~sp]))
        m = np.round((a[sp] + b[sp]) / 2, 4)
        pm = par[sp].mean(1)
        a, b = np.concatenate([a[sp], m]), np.concatenate([m, b[sp]])
        par = np.concatenate([np.column_stack([par[sp][:, 0], pm]), np.column_stack([pm, par[sp][:, 1]])])
        owner = np.concatenate([owner[sp], owner[sp]])
    own = np.concatenate([d[0] for d in done])
    pr = np.concatenate([d[1] for d in done])
    A, B = np.concatenate([d[2] for d in done]), np.concatenate([d[3] for d in done])
    o = np.lexsort((pr[:, 0], own))
    return own[o], A[o], B[o]


def interior(i, j, names, faces, lev):
    """Quadtree corners where the surface bends, as world points with their cell size."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    n = int(TILE)
    x0, z0 = int(i * TILE - X0), int(j * TILE - Z0)
    h = np.array(_g["H"][lev][z0:z0 + n + 1, x0:x0 + n + 1], float)
    T = Affine(1, 0, i * TILE - 0.5, 0, 1, j * TILE - 0.5)
    tolv = np.array([TOL[c] for c in names])
    mins = np.array([MINSTEP.get(c, 2) for c in names])
    ids = rasterize([(f, k + 1) for k, f in enumerate(faces)], (n + 1, n + 1), transform=T, dtype=np.int32)
    tol = np.concatenate([[9.0], tolv])[ids]
    mn = np.concatenate([[64], mins])[ids]
    if lev != "deck":
        tol[np.array(_g["bld"][z0:z0 + n + 1, x0:x0 + n + 1]) == 8] = 9.0
    pts = {}
    active = np.ones((8, 8), bool)      # cells of 32 m
    s = 32
    while s >= 1 and active.any():
        m = n // s
        c = h[::s, ::s]
        # bilinear upsample of the corners
        w = np.arange(s) / s
        rows = (c[:-1, None, :] * (1 - w)[None, :, None] + c[1:, None, :] * w[None, :, None]).reshape(n, m + 1)
        up = (rows[:, :-1, None] * (1 - w)[None, None, :] + rows[:, 1:, None] * w[None, None, :]).reshape(n, n)
        if s > 1:
            bad = (np.abs(up - h[:-1, :-1]) > tol[:-1, :-1]) & (mn[:-1, :-1] <= s // 2)
            bad = bad.reshape(m, s, m, s).any((1, 3))
        else:
            bad = np.zeros((m, m), bool)
        for k, q in zip(*np.nonzero(active & ~bad)):
            for dk in (0, 1):
                for dq in (0, 1):
                    key = ((q + dq) * s, (k + dk) * s)
                    pts[key] = min(pts.get(key, 99), s)
        active = np.repeat(np.repeat(active & bad, 2, 0), 2, 1)
        s //= 2
    keys = [(k, v) for k, v in pts.items() if 0 < k[0] < n and 0 < k[1] < n]
    if not keys:
        return np.zeros((0, 2)), np.zeros(0)
    return np.array([k for k, _ in keys], float) + [i * TILE, j * TILE], np.array([v for _, v in keys], float)


def ramp_drop(p):
    """How far the kerb is lowered at world points: 0 none .. 1 flush with the road."""
    R = _g["ramps"]
    if not R:
        return np.zeros(len(p))
    from ground_ramps import drop
    return drop(R, p)


def tile(ij):
    i, j = ij
    F = _g["tiles"].get((i, j))
    if not F:
        return None
    two = any(w.intersects(shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)) for w in _g["windows"])
    # streets, lots behind their walls, and the lower level where there is one
    meshes, lost, extra = layer(i, j, F, ("upper", "lot", "lower") if two else ("street", "lot"), "street")
    D = _g["decks"].get((i, j))
    if D:
        more, *_ = layer(i, j, D, ("deck",), "deck")
        meshes += more
    if (i, j) in _g["walls"]:
        meshes.append(_g["walls"][i, j])
    meshes += _g["extra"].get((i, j), [])
    path = OUT / "ground" / f"{tile_id(i, j)}.sfm"
    tmp = path.with_suffix(".tmp")
    sfm.write(tmp, meshes)
    tmp.replace(path)
    cnt = {}
    for q in meshes:
        cnt[q["name"]] = cnt.get(q["name"], 0) + len(q["index"])
    return tile_id(i, j), sum(len(q["index"]) for q in meshes), path.stat().st_size, lost, extra, cnt


def layer(i, j, F, levs, quad):
    """Meshes of the faces F. levs: the height fields of streets, lots (and level 1); quad: the one the interior points come from."""
    org = np.array([i * TILE, j * TILE])
    polys, names = [f[0] for f in F], [f[1] for f in F]
    side, block, level = np.array([f[2] for f in F]), np.array([f[3] for f in F]), np.array([f[4] for f in F])
    # unique edges in canonical order, on the 1 cm grid
    segs, own = [], []
    for k, f in enumerate(polys):
        for r in [f.exterior] + list(f.interiors):
            c = np.round(np.asarray(r.coords) * 100).astype(np.int64)
            segs.append(np.concatenate([c[:-1], c[1:]], 1))
            own.append(np.full(len(c) - 1, k))
    segs, own = np.concatenate(segs), np.concatenate(own)
    flip = (segs[:, 0] > segs[:, 2]) | ((segs[:, 0] == segs[:, 2]) & (segs[:, 1] > segs[:, 3]))
    segs[flip] = segs[flip][:, [2, 3, 0, 1]]
    ok = (segs[:, :2] != segs[:, 2:]).any(1)
    segs, own = segs[ok], own[ok]
    ue, inv = np.unique(segs, axis=0, return_inverse=True)
    inv = inv.ravel()
    tol = np.full(len(ue), 9.0)
    np.minimum.at(tol, inv, np.array([TOL[c] for c in names])[own])
    ml = np.full(len(ue), 9.0)
    np.minimum.at(ml, inv, np.array([0.6 if c == "rock" else 1.0 for c in names])[own])
    a, b = ue[:, :2] / 100.0, ue[:, 2:] / 100.0
    border = ((a == b) & ((a == org) | (a == org + TILE))).any(1)
    tol[border] = 0.010                       # a rule the neighbour can repeat without knowing our classes
    ml[border] = 1.0
    _, A, B = split_edges(a, b, tol, ml, levs)
    key, vinv = np.unique(np.round(np.concatenate([A, B]) * 10000).astype(np.int64), axis=0, return_inverse=True)
    vinv = vinv.ravel()
    V = key / 10000.0
    E = np.column_stack([vinv[:len(A)], vinv[len(A):]])
    # interior points, not too close to an edge
    q, qs = interior(i, j, names, polys, quad)
    # each face's height field
    ff = np.where(level > 0, 2, np.where([c in LOTS for c in names], 1, 0)) if len(levs) > 1 else np.zeros(len(polys), int)
    if len(q):
        st = shapely.STRtree(shapely.linestrings(np.stack([V[E[:, 0]], V[E[:, 1]]], 1)))
        idx, d = st.query_nearest(shapely.points(q), return_distance=True, all_matches=False)
        dist = np.zeros(len(q))
        dist[idx[0]] = d
        q = q[dist > np.clip(0.3 * qs, 0.35, 1.6)]
    pts = np.concatenate([V, q]) - org
    rep = shapely.get_coordinates(shapely.point_on_surface(np.array(polys, dtype=object))) - org
    reg = np.column_stack([rep, np.arange(len(polys)) + 1.0, np.zeros(len(polys))])
    t = trilib.triangulate(dict(vertices=pts, segments=E, regions=reg), "pA")
    T, W = t["triangles"].astype(np.int64), t["vertices"] + org
    fid = t["triangle_attributes"].ravel().astype(int) - 1
    extra = len(W) - len(pts)
    lost = int((fid < 0).sum())
    T, fid = T[fid >= 0], fid[fid >= 0]
    cls = np.array(names, dtype=object)[fid]
    # counter-clockwise from above is Babylon's front face
    p0, p1, p2 = W[T[:, 0]], W[T[:, 1]], W[T[:, 2]]
    ar = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    T[ar < 0] = T[ar < 0][:, [0, 2, 1]]
    hv, nv = height(W, levs[0]), normal(W, levs[0])
    meshes, nw = [], len(W)
    lt = ff[fid]
    if lt.any():
        # every field gets vertices of its own; where two agree they are welded, elsewhere a wall joins them
        hs, ns = [hv], [nv]
        used = np.zeros((len(levs), nw), bool)
        for q in range(len(levs)):
            used[q, T[lt == q].ravel()] = True
        for q in range(1, len(levs)):
            h1, n1 = height(W, levs[q]), normal(W, levs[q])
            for o in range(q):
                weld = used[q] & used[o] & (np.abs(h1 - hs[o]) < (0.10 if levs[q] == "lot" else 0.12))
                h1[weld], n1[weld] = hs[o][weld], ns[o][weld]     # the sidewalk stays plane, the other gives way
            hs.append(h1)
            ns.append(n1)
        T = T + (nw * lt)[:, None]
        W, hv, nv = np.concatenate([W] * len(levs)), np.concatenate(hs), np.concatenate(ns)
    ytop = hv + CURB_H * (1 - ramp_drop(W))
    if lt.any():
        yt = np.where(np.isin(cls, list(RAISED))[:, None], ytop[T], hv[T])
        for lo, hi in ((1, 0), (2, 0), (2, 1)):
            if (lt == lo).any() and (lt == hi).any():
                walls(meshes, W, T, lt, nw, yt, org, lo, hi)

    def emit(mat, name, tris, y, nrm):
        used, ix = np.unique(tris, return_inverse=True)
        meshes.append(dict(name=name, material=mat, index=ix.reshape(-1, 3), normal=nrm[used],
                           position=np.column_stack([W[used, 0] - org[0], y[used], W[used, 1] - org[1]])))

    for c in dict.fromkeys(names):
        s = cls == c
        if not s.any() or c in ("curbtop", "sidewalk", "brick", "median"):
            continue
        if c == "water":
            emit("water", c, T[s], np.full(len(W), SEA), np.tile([0.0, 1, 0], (len(W), 1)))
        else:
            emit(MAT[c], c, T[s], ytop if c in RAISED else hv, nv)
    # scored concrete and brick: one kerb frame per block side
    for c in ("sidewalk", "brick", "median"):
        s = cls == c
        if s.any():
            tr = T[s]
            k, ix = np.unique(np.column_stack([tr.ravel(), np.repeat(side[fid[s]], 3)]), axis=0, return_inverse=True)
            v, sdv = k[:, 0], k[:, 1]
            S = _g["sides"][np.maximum(sdv, 0)]
            rel = W[v] - S[:, :2]
            uv = np.column_stack([(rel * S[:, 2:]).sum(1), rel[:, 1] * S[:, 2] - rel[:, 0] * S[:, 3]])
            uv[sdv < 0] = (W[v] - org)[sdv < 0]
            meshes.append(dict(name=c, material=MAT[c], index=ix.reshape(-1, 3), normal=nv[v], uv=uv,
                               position=np.column_stack([W[v, 0] - org[0], ytop[v], W[v, 1] - org[1]])))
    curb(meshes, W, T, fid, cls, block, hv, nv, ytop, org)
    return meshes, lost, extra


def walls(meshes, W, T, lt, nw, y, org, low, high):
    """Vertical faces between two fields. y: heights of the triangles' corners."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    ye = np.concatenate([y[:, [0, 1]], y[:, [1, 2]], y[:, [2, 0]]])
    lv = np.tile(lt, 3)
    code = (e[:, 0] % nw) * nw + e[:, 1] % nw
    up = np.nonzero(lv == high)[0]
    o = up[np.argsort(code[up])]
    lo = np.nonzero(lv == low)[0]
    rev = (e[lo, 1] % nw) * nw + e[lo, 0] % nw
    k = np.clip(np.searchsorted(code[o], rev), 0, len(o) - 1)
    m = code[o][k] == rev
    lo, hi = lo[m], o[k[m]]
    # b -> a on the upper side: the upper ground lies to the left, the face looks to the right, at the lower street
    a, b = e[hi, 0] % nw, e[hi, 1] % nw
    ya, yb, za, zb = ye[hi, 0], ye[hi, 1], ye[lo, 1], ye[lo, 0]
    for sign in (1, -1):
        s = (np.maximum(sign * (ya - za), sign * (yb - zb)) > 0.02) & (sign * (ya - za + yb - zb) > 0)
        if not s.any():
            continue
        p, q = (a[s], b[s]) if sign > 0 else (b[s], a[s])
        t0, t1, b0, b1 = (ya[s], yb[s], za[s], zb[s]) if sign > 0 else (zb[s], za[s], yb[s], ya[s])
        t0, t1 = np.maximum(t0, b0), np.maximum(t1, b1)
        d = W[q] - W[p]
        ln = np.maximum(np.hypot(*d.T), 1e-6)
        nn = np.column_stack([d[:, 1] / ln, np.zeros(len(p)), -d[:, 0] / ln])
        P, Q = W[p] - org, W[q] - org
        quad = np.stack([np.column_stack(c) for c in ((P[:, 0], b0, P[:, 1]), (Q[:, 0], b1, Q[:, 1]), (Q[:, 0], t1, Q[:, 1]), (P[:, 0], t0, P[:, 1]))], 1)
        ix = (np.arange(len(p))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        z0 = np.zeros(len(p))
        uv = np.stack([np.column_stack(c) for c in ((z0, z0), (ln, z0), (ln, t1 - b1), (z0, t0 - b0))], 1)
        meshes.append(dict(name="retaining", material="structure", position=quad.reshape(-1, 3), normal=np.repeat(nn, 4, 0),
                           uv=uv.reshape(-1, 2), index=ix))


def curb(meshes, W, T, fid, cls, block, hv, nv, ytop, org):
    """Kerb tops with u along the ring, and vertical faces wherever raised ground meets road or water."""
    pos, nrm, uv, idx, n = [], [], [], [], 0
    s = cls == "curbtop"
    if s.any():
        tr, bk = T[s], block[fid[s]]
        for b in np.unique(bk):
            v, ix = np.unique(tr[bk == b], return_inverse=True)
            ix = ix.reshape(-1, 3)
            u, d, L = ring_uv(b, W[v])
            U = u[ix]
            wrap = (U.max(1) - U.min(1)) > L / 2
            ui = U + np.where(wrap[:, None] & (U < L / 2), L, 0)
            k, jx = np.unique(np.column_stack([v[ix].ravel(), np.round(ui.ravel() * 1000)]), axis=0, return_inverse=True)
            vv = k[:, 0].astype(int)
            dd = np.zeros(len(W))
            dd[v] = d
            pos.append(np.column_stack([W[vv, 0] - org[0], ytop[vv], W[vv, 1] - org[1]]))
            nrm.append(nv[vv])
            uv.append(np.column_stack([k[:, 1] / 1000, dd[vv]]))
            idx.append(jx.reshape(-1, 3) + n)
            n += len(vv)
    # directed edges -> the triangle on the other side
    nw = len(W)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    tid = np.tile(np.arange(len(T)), 3)
    code, rev = e[:, 0] * nw + e[:, 1], e[:, 1] * nw + e[:, 0]
    o = np.argsort(code)
    k = np.clip(np.searchsorted(code[o], rev), 0, len(o) - 1)
    other = np.where(code[o][k] == rev, tid[o][k], -1)
    raised = np.array([c in RAISED for c in cls])
    low = np.array([c in ("road", "water") for c in cls])
    m = raised[tid] & (other >= 0) & low[other]
    wet = cls[other] == "water"
    walls = []
    for water in (False, True):
        q = m & (wet == water)
        if not q.any():
            continue
        # a -> b runs with the raised ground on its left, so the face looks to the right
        a, b, bk = e[q, 0], e[q, 1], block[fid[tid[q]]]
        d = W[b] - W[a]
        ln = np.maximum(np.hypot(*d.T), 1e-6)
        nn = np.column_stack([d[:, 1] / ln, np.zeros(len(a)), -d[:, 0] / ln])
        la, lb = (np.full(len(a), -3.0), np.full(len(a), -3.0)) if water else (hv[a], hv[b])
        ua, ub = np.zeros(len(a)), ln.copy()
        for bb in np.unique(bk[bk >= 0]):
            z = bk == bb
            u0, _, L = ring_uv(bb, W[a[z]])
            u1, _, _ = ring_uv(bb, W[b[z]])
            ua[z], ub[z] = u0, np.where(u1 - u0 > L / 2, u1 - L, np.where(u0 - u1 > L / 2, u1 + L, u1))
        ta, tb = ytop[a], ytop[b]
        xa, za, xb, zb = W[a, 0] - org[0], W[a, 1] - org[1], W[b, 0] - org[0], W[b, 1] - org[1]
        quad = np.stack([np.column_stack(c) for c in ((xa, la, za), (xb, lb, zb), (xb, tb, zb), (xa, ta, za))], 1).reshape(-1, 3)
        zero = np.zeros(len(a))
        quv = np.stack([np.column_stack(c) for c in ((ua, zero), (ub, zero), (ub, tb - lb), (ua, ta - la))], 1).reshape(-1, 2)
        qi = (np.arange(len(a))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        # no face where the kerb is flush (ramps)
        hgt = np.repeat(np.maximum(ta - la, tb - lb) > 0.004, 2)
        if water:
            walls.append(dict(name="seawall", material="structure", position=quad, normal=np.repeat(nn, 4, 0), uv=quv, index=qi[hgt]))
        else:
            pos.append(quad)
            nrm.append(np.repeat(nn, 4, 0))
            uv.append(quv)
            idx.append(qi[hgt] + n)
            n += len(quad)
    if n:
        used, jx = np.unique(np.concatenate(idx), return_inverse=True)
        meshes.append(dict(name="curb", material="curb", position=np.concatenate(pos)[used], normal=np.concatenate(nrm)[used],
                           uv=np.concatenate(uv)[used], index=jx.reshape(-1, 3)))
    meshes += walls


_rings = {}


def ring_uv(b, p):
    """Arc length along block b's nearest ring and distance from it."""
    if b not in _rings:
        g = _g["blocks"][b]
        _rings[b] = [shapely.LineString(r.coords) for r in [g.exterior] + list(g.interiors)]
        for r in _rings[b]:
            shapely.prepare(r)
    rs, pt = _rings[b], shapely.points(p)
    if len(rs) == 1:
        return shapely.line_locate_point(rs[0], pt), shapely.distance(rs[0], pt), rs[0].length
    D = np.stack([shapely.distance(r, pt) for r in rs])
    u = np.stack([shapely.line_locate_point(r, pt) for r in rs])[D.argmin(0), np.arange(len(p))]
    return u, D.min(0), max(r.length for r in rs)


def main(only=None):
    from common import tiles

    jobs = [t for t in tiles() if not only or tile_id(*t) in only]
    (OUT / "ground").mkdir(parents=True, exist_ok=True)
    with Pool(min(PROCS, len(jobs)), _init) as pool:
        res = [r for r in pool.imap_unordered(tile, jobs, chunksize=2) if r]
    n = np.array([r[1] for r in res])
    print(f"{len(res)} tiles, {n.sum() / 1e6:.2f} M triangles, per tile median {np.median(n):.0f}, p90 {np.percentile(n, 90):.0f}, max {n.max()}"
          f" ({res[int(n.argmax())][0]}); {sum(r[2] for r in res) / 1e6:.0f} MB; unowned {sum(r[3] for r in res)}, added vertices {sum(r[4] for r in res)}")
    tot = {}
    for r in res:
        for k, v in r[5].items():
            tot[k] = tot.get(k, 0) + v
    print(dict(sorted(tot.items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main(set(sys.argv[1:]))
