"""Cuts what build.py made for a region into the city's tiles and what lies outside them.

The city's tiles are squares of 256 m round world (830 + 256 i, 2135 + 256 j). Every triangle is cut along the lines of that grid,
wherever it lies, by the same sums on both sides of a line: first along x, then along z, each edge from its lesser end, the point put on the
line exactly. So both sides of a border have the same corners, bit for bit, and so does what lies outside the region (it is cut along the
same lines). Positions are written in the scene's frame (world less the origin) for the same reason: one rounding for everyone.

  python split.py <region dir> i0,i1,j0,j1
writes <region dir>/tile/<i>_<j>.sfm for i0..i1, j0..j1, and rest/<i>_<j>.sfm for the city's cells beyond them (everything else build.py
wrote: the round's tiles less what was rebuilt, and the rebuilt things beyond the region, by the cell they lie in), rest/tiles.json (which of
the round's tiles that covers, and the cells).
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import json
import sys
import time
from pathlib import Path

import numpy as np

from tiles import TILE, sfm
import decks
import squares
import lots
import markers

ORIGIN = np.array([830.0, 0.0, 2135.0])
GRID = 256.0
G0 = (ORIGIN[0] - GRID / 2, ORIGIN[2] - GRID / 2)      # the corner of tile 0, 0
SKIRT = 0.4                                            # m: how deep the ground closes at a tile's border (engine/CONTRACT.md)
# surfaces that close with a skirt there (not what lies on others: paint, tar, patches, seams; not structures, whose undersides may be seen;
# not water, which meets its neighbour at one level); the round's names and fine/build.py's
SKIRTED = {"road", "parking", "sidewalk", "median", "ramp", "curb", "kerb", "tactile", "path", "yard", "lot", "grass", "meadow", "dirt", "mulch",
           "rock", "pitch", "brick", "ivy", "weeds", "terrain", "bed", "stairs", "slab", "gutter", "paver", "flag", "bed soil", "step", "pothole"} | squares.SKIRTED


def cell_of(x, z):
    return np.floor((x - G0[0]) / GRID).astype(np.int64), np.floor((z - G0[1]) / GRID).astype(np.int64)


def _cut(poly, attrs, axis, value, keep_low):
    """Sutherland-Hodgman against the plane (axis 0: x, 2: z) = value. poly: list of positions (3,), attrs: list of arrays."""
    out_p, out_a = [], []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        ap, aq = attrs[k], attrs[(k + 1) % n]
        pin = p[axis] <= value if keep_low else p[axis] >= value
        qin = q[axis] <= value if keep_low else q[axis] >= value
        if pin:
            out_p.append(p); out_a.append(ap)
        if pin != qin and p[axis] != q[axis]:
            # the edge from its lesser end, so that the same edge gives the same point on both sides
            if tuple(p) <= tuple(q):
                a, b, aa, ab = p, q, ap, aq
            else:
                a, b, aa, ab = q, p, aq, ap
            t = (value - a[axis]) / (b[axis] - a[axis])
            c = a + t * (b - a)
            c[axis] = value
            out_p.append(c); out_a.append(aa + t * (ab - aa))
    return out_p, out_a


def clip(tri, att, i, j):
    """A triangle's piece in cell (i, j): polygon positions and attributes, or None."""
    x0, z0 = G0[0] + GRID * i, G0[1] + GRID * j
    poly, attrs = list(tri), list(att)
    for axis, v, low in ((0, x0, False), (0, x0 + GRID, True), (2, z0, False), (2, z0 + GRID, True)):
        poly, attrs = _cut(poly, attrs, axis, v, low)
        if len(poly) < 3:
            return None
    return poly, attrs


def split_mesh(m, off, cells_in):
    """{cell: mesh dict} of one mesh. m: an sfm mesh, off: what to add to its positions to make them world."""
    V = np.asarray(m["position"], np.float64) + off
    F = np.asarray(m["index"], np.int64).reshape(-1, 3)
    if not len(F):
        return {}
    nv = len(V)
    A = {}
    for k in ("normal", "uv", "color", "word"):
        if k in m:
            a = np.asarray(m[k])
            if k == "normal":
                a = a[:, :3].astype(np.float64) / (127.0 if a.dtype.kind == "i" else 1.0)
                a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
            A[k] = a.reshape(nv, -1).astype(np.float64)
    keys = list(A)
    width = [A[k].shape[1] for k in keys]
    AA = np.concatenate([A[k] for k in keys], 1) if keys else np.zeros((nv, 0))
    ci, cj = cell_of(V[:, 0], V[:, 2])
    ti, tj = ci[F], cj[F]
    whole = (ti == ti[:, :1]).all(1) & (tj == tj[:, :1]).all(1)
    out = {}
    # triangles wholly in one cell keep their vertices
    cw = np.stack([ti[whole, 0], tj[whole, 0]], 1)
    Fw = F[whole]
    if len(Fw):
        u, inv = np.unique(cw, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for k, c in enumerate(u):
            Fk = Fw[inv == k]
            used = np.unique(Fk)
            remap = np.full(nv, -1, np.int64)
            remap[used] = np.arange(len(used))
            out[(int(c[0]), int(c[1]))] = [(V[used], AA[used], remap[Fk])]
    # the others, cut along the grid's lines (each gets its own corners; the word of a kerb is its first corner's)
    wi = keys.index("word") if "word" in keys else -1
    wcol = sum(width[:wi]) if wi >= 0 else -1
    for f in np.flatnonzero(~whole):
        tri = [V[F[f, q]].copy() for q in range(3)]
        att = [AA[F[f, q]].copy() for q in range(3)]
        for i in range(int(ti[f].min()), int(ti[f].max()) + 1):
            for j in range(int(tj[f].min()), int(tj[f].max()) + 1):
                r = clip(tri, att, i, j)
                if r is None:
                    continue
                P, Q = np.array(r[0]), np.array(r[1])
                # no piece without area (a face that lies in the line itself goes to the side its middle lies on)
                fan = np.column_stack([np.zeros(len(P) - 2, np.int64), np.arange(1, len(P) - 1), np.arange(2, len(P))])
                ar = np.linalg.norm(np.cross(P[fan[:, 1]] - P[fan[:, 0]], P[fan[:, 2]] - P[fan[:, 0]]), axis=1)
                fan = fan[ar > 1e-12]
                if not len(fan):
                    continue
                if wcol >= 0:
                    Q[:, wcol] = AA[F[f, 0], wcol]
                out.setdefault((i, j), []).append((P, Q, fan))
    res = {}
    for c, items in out.items():
        base, Vs, As, Fs = 0, [], [], []
        for P, Q, Fi in items:
            Vs.append(P); As.append(Q); Fs.append(Fi + base); base += len(P)
        Vc, Ac = np.concatenate(Vs), np.concatenate(As)
        d = dict(name=m["name"], material=m["material"], position=(Vc - ORIGIN).astype(np.float32), index=np.concatenate(Fs).astype(np.uint32))
        at = 0
        for k, w in zip(keys, width):
            a = Ac[:, at:at + w]; at += w
            if k == "normal":
                a = fix_normals(Vc, np.concatenate(Fs), a)
            elif k == "color":
                a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
            elif k == "word":
                a = np.rint(a[:, 0]).astype(np.float32)
            else:
                a = a.astype(np.float32)
            d[k] = a
        res[c] = d
    return res


def main(region, cells):
    t0 = time.time()
    region = Path(region)
    i0, i1, j0, j1 = cells
    inside = {(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)}
    files = sorted(region.glob("*_*.sfm"))
    rtiles = []
    tiles_out, rest = {c: [] for c in inside}, {}
    for f in files + [region / "fine.sfm"]:
        if f.stem == "fine":
            off = np.zeros(3)
        else:
            a, b = map(int, f.stem.split("_"))
            off = np.array([a * TILE, 0.0, b * TILE])
            rtiles.append([a, b])
        for m in sfm.read(f):
            for c, d in split_mesh(m, off, inside).items():
                (tiles_out[c] if c in inside else rest.setdefault(c, [])).append(d)
        print(f"{f.name}; {time.time() - t0:.1f} s", flush=True)
    (region / "tile").mkdir(exist_ok=True)
    (region / "rest").mkdir(exist_ok=True)
    for c, ms in tiles_out.items():
        ms = merge_names(squares.dress(merge_names(ms), ORIGIN))      # squares, paths, beds, lots by what they are made of; lawns' edges (squares.py)
        wb = (G0[0] + GRID * c[0], G0[1] + GRID * c[1], G0[0] + GRID * (c[0] + 1), G0[1] + GRID * (c[1] + 1))
        ms = lots.dress(ms, ORIGIN, wb)                               # car parks: bays' paint, arrows, wheel stops; forecourts (lots.py)
        ms += markers.street(ms, ORIGIN, box=wb)                      # raised markers: yellow between double yellow lines, blue at hydrants
        # the landmarks' share (fine/decks.py): their own ground a hole, the decks a slab of ours, the rest of them theirs
        ms, _ = decks.landmarks_ground(ms, (G0[0] + GRID * c[0], G0[1] + GRID * c[1], G0[0] + GRID * (c[0] + 1), G0[1] + GRID * (c[1] + 1)))
        # the ground closes at the tile's border with a skirt (in the scene's frame, where the cuts lie exactly on the border too)
        box = tuple(np.float32(v) for v in (G0[0] + GRID * c[0] - ORIGIN[0], G0[1] + GRID * c[1] - ORIGIN[2], G0[0] + GRID * (c[0] + 1) - ORIGIN[0], G0[1] + GRID * (c[1] + 1) - ORIGIN[2]))
        ms = [skirt(m, box)[0] if m["name"] in SKIRTED else m for m in ms]
        sfm.write(region / "tile" / f"{c[0]}_{c[1]}.sfm", ms)
        print(f"tile {c}: {sum(np.asarray(m['index']).size // 3 for m in ms) / 1e6:.2f} M triangles", flush=True)
    for c, ms in rest.items():
        sfm.write(region / "rest" / f"{c[0]}_{c[1]}.sfm", merge_names(ms))
    (region / "rest" / "tiles.json").write_text(json.dumps({"tiles": rtiles, "cells": [i0, i1, j0, j1], "rest": sorted(map(list, rest)), "frame": "scene"}))
    n = sum(np.asarray(m['index']).size // 3 for ms in rest.values() for m in ms)
    print(f"rest: {n / 1e6:.2f} M triangles in {len(rest)} cells; {time.time() - t0:.1f} s", flush=True)


def skirt(d, box):
    """d with quads SKIRT m down from every edge of its upward triangles that lies on the border of box (x0, z0, x1, z1, in d's frame; an
    edge only one triangle has), facing out; their corners copy the attributes of the ones above. The border's corners must lie on it
    exactly, as the cuts put them. Returns (mesh, quads)."""
    P, F = np.asarray(d["position"]), np.asarray(d["index"], np.int64).reshape(-1, 3)
    x0, z0, x1, z1 = box
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Pd = P.astype(np.float64)
    n = np.cross(Pd[F[:, 1]] - Pd[F[:, 0]], Pd[F[:, 2]] - Pd[F[:, 0]])
    upw = np.abs(n[:, 1]) > 0.3 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    a, b = P[E[:, 0]], P[E[:, 1]]
    out = np.zeros((len(E), 2))
    side = np.zeros(len(E), bool)
    for axis, v, o in ((0, x0, (-1, 0)), (0, x1, (1, 0)), (2, z0, (0, -1)), (2, z1, (0, 1))):
        on = (a[:, axis] == v) & (b[:, axis] == v)
        side |= on
        out[on] = o
    ok = side & np.concatenate([upw, upw, upw]) & (np.hypot(*(Pd[E[:, 1]] - Pd[E[:, 0]])[:, [0, 2]].T) > 1e-3)
    if not ok.any():
        return d, 0
    _, inv, cnt = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
    ok &= cnt[inv.reshape(-1)] == 1
    E, out = E[ok], out[ok]
    k = len(E)
    if not k:
        return d, 0
    nv = len(P)
    top = np.concatenate([E[:, 0], E[:, 1]])
    down = P[top].copy()
    down[:, 1] = down[:, 1] - np.asarray(SKIRT, P.dtype)
    K = np.arange(k)
    # corners: a, b on top (nv + K, nv + k + K), a', b' below (nv + 2k + K, nv + 3k + K)
    tri = np.concatenate([np.column_stack([nv + K, nv + 2 * k + K, nv + k + K]), np.column_stack([nv + k + K, nv + 2 * k + K, nv + 3 * k + K])])
    r = dict(d)
    r["position"] = np.concatenate([P, P[top], down])
    r["index"] = np.concatenate([F, tri]).astype(np.asarray(d["index"]).dtype)
    for name, v in d.items():
        if name in ("name", "material", "position", "index"):
            continue
        v = np.asarray(v)
        if name == "normal":
            o3 = np.column_stack([out[:, 0], np.zeros(k), out[:, 1]]).astype(v.dtype)
            r[name] = np.concatenate([v[:, :3], o3, o3, o3, o3])
        elif len(v) == nv:
            r[name] = np.concatenate([v, v[top], v[top]])
    return r, k


def fix_normals(V, F, N):
    """Unit normals; where one has no length (a corner whose faces point all ways, or a cut between opposite ones) that of its faces."""
    l = np.linalg.norm(N, axis=1)
    bad = l < 1e-3
    N = N / np.maximum(l, 1e-12)[:, None]
    if bad.any():
        fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]])      # the ground's faces are wound so that this one looks out
        acc = np.zeros_like(V)
        for q in range(3):
            np.add.at(acc, F[:, q], fn)
        la = np.linalg.norm(acc, axis=1)
        N[bad] = np.where(la[bad, None] > 1e-12, acc[bad] / np.maximum(la[bad, None], 1e-12), [0.0, 1.0, 0.0])
    return N.astype(np.float32)


def merge_names(ms):
    """One mesh per name and material: the pieces of a tile's meshes joined."""
    by = {}
    for m in ms:
        by.setdefault((m["name"], m["material"]), []).append(m)
    out = []
    for (nm, mat), group in by.items():
        keys = [k for k in group[0] if k not in ("name", "material", "index", "position") and all(k in g for g in group)]
        base, Fs = 0, []
        for g in group:
            Fs.append(np.asarray(g["index"], np.uint32).reshape(-1) + base); base += len(g["position"])
        d = dict(name=nm, material=mat, position=np.concatenate([g["position"] for g in group]), index=np.concatenate(Fs))
        for k in keys:
            d[k] = np.concatenate([g[k] for g in group])
        out.append(d)
    return out


if __name__ == "__main__":
    main(sys.argv[1], tuple(map(int, sys.argv[2].split(","))))
