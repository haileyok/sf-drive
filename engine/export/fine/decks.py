"""The roadway on the decks: freeways, their ramps, bridges of streets and footbridges (engine/export/landmarks_plan.json `decks_list`).

GROUND makes each deck's slab, 25 cm thick, flush with its outline: the top (asphalt on freeways, concrete on the others, as the round drew
them), the edge round it and the underside; LANDMARKS makes the girders below the slab, the columns, the bents and the parapets. Whoever
walks or drives finds the lower street in ground.pak and the deck in deck.pak (the same packing, 255 wherever there is no deck).

The height of a deck's top is the round's (pipeline/ground_decks.py fits each piece from the survey; its `deck` meshes carry it). Not
ground_h_deck.npy: that is the street level under the decks (it agrees with ground_h_road.npy to a few cm there). Where two decks overlap
(a ramp running on below a freeway), each takes the round's triangles that continue its own height.

  python decks.py            # the tops of all decks into CACHE (some 30 s; ground_plain.py makes them when they are missing)

CACHE (npz): n, and per deck k: h<k> heights (float32, rows to the north, 1 m apart, NaN far from the deck), o<k> the scene position of
h<k>[0, 0] (world less (830, 0, 2135)); a deck's top at scene (x, z) is h<k> read bilinearly there, its underside 25 cm lower.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage

from tiles import R7, TILE, sfm

PLAN = Path(__file__).resolve().parents[1] / "landmarks_plan.json"
CACHE = Path(os.environ.get("SF_DECKS", Path.home() / "scratch-ref/sf-drive/work/ground/deck_tops.npz"))
ORIGIN = np.array([830.0, 0.0, 2135.0])
THICK = 0.25                  # m: the slab
SEG = 4.0                     # m: longest edge of the top's outline, and some 16 m2 at most a triangle, to follow the deck's curve
PAD = 3                       # m of heights kept round each outline


def plan():
    """[dict(k, poly (world xz), freeway, y0)] of the decks in LANDMARKS' plan."""
    out = []
    for k, q in enumerate(json.loads(PLAN.read_text())["decks_list"]):
        p = shapely.Polygon(np.asarray(q["outline"]) + ORIGIN[[0, 2]], [np.asarray(h) + ORIGIN[[0, 2]] for h in q["holes"]])
        out.append(dict(k=k, poly=shapely.make_valid(p) if not p.is_valid else p, freeway=bool(q["freeway"]), y0=float(q["y0"])))
    return out


SITE_IN = 0.3                 # m: the plan's sites are drawn to 0.3 m; the hole stays that much inside them, so that no slot opens at their edge


LANDMARKS = {"deck", "girder", "parapet", "column"}     # the round's deck structure: LANDMARKS' in the map's tiles (here the slab instead)


def landmarks_ground(ms, box):
    """A tile's meshes as fine/split.py has them (scene frame, float32) for the tile's box (world): without the round's deck structure, with
    holes where the landmarks lay their own ground, with the decks' slabs. Returns (meshes, the slabs' tops as slabs() gives them)."""
    import cutout
    ms = [m for m in ms if m["name"] not in LANDMARKS]
    holes = site_holes(box)
    if holes is not None:
        ms, _ = cutout.cut(ms, holes, (ORIGIN[0], ORIGIN[2]))
    more, tops_ = slabs(box)
    for m in more:
        ms.append(dict(name=m["name"], material=m["material"], position=(m["position"] - ORIGIN).astype(np.float32),
                       normal=m["normal"].astype(np.float32), index=np.asarray(m["index"], np.uint32).reshape(-1)))
    return ms, tops_


def site_holes(box):
    """Where a landmark lays its own ground (the plan's `sites`: the Pyramid's park, City Hall's steps) in the box (x0, z0, x1, z1, world), less
    SITE_IN round the edge: a shapely geometry in world xz, or None."""
    B = shapely.box(*box).buffer(1.0)
    ps = []
    for l in json.loads(PLAN.read_text())["landmarks"]:
        for r in l.get("sites", []):
            p = shapely.Polygon(np.asarray(r) + ORIGIN[[0, 2]])
            p = shapely.make_valid(p) if not p.is_valid else p
            if p.intersects(B):
                ps.append(p.buffer(-SITE_IN, join_style="mitre"))
    H = shapely.union_all(ps) if ps else None
    return None if H is None or H.is_empty else H


def _round_tops(tiles):
    """The round's deck tops in the round's tiles: (m, 3, 3) world triangles that look up."""
    T = []
    for a, b in sorted(tiles):
        f = R7 / "data/ground" / f"{a}_{b}.sfm"
        if not f.exists():
            continue
        for m in sfm.read(f):
            if m["name"] != "deck":
                continue
            V = np.asarray(m["position"], np.float64) + [a * TILE, 0, b * TILE]
            t = V[np.asarray(m["index"], np.int64).reshape(-1, 3)]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            T.append(t[np.abs(n[:, 1]) > 0.9 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)])
    return np.concatenate(T) if T else np.zeros((0, 3, 3))


def _grid(poly):
    x0, z0, x1, z1 = poly.bounds
    gx0, gz0 = int(np.floor(x0)) - PAD, int(np.floor(z0)) - PAD
    return gx0, gz0, int(np.ceil(x1)) + PAD - gx0 + 1, int(np.ceil(z1)) + PAD - gz0 + 1


def _raster(T, g):
    """Heights of triangles T at the 1 m nodes of grid g (x0, z0, nx, nz), the nearest node's where none lies on one; None without T."""
    import map as gm
    gx0, gz0, nx, nz = g
    if not len(T):
        return None
    n = max(nx, nz)
    img = np.zeros((n, n, 1), np.float32)
    cov = np.zeros((n, n), np.bool_)
    gm._raster(np.ascontiguousarray(T[:, :, [0, 2]], np.float64), np.ascontiguousarray(T[:, :, 1:2], np.float64), img, cov, n, gx0 - 0.5, gz0 - 0.5, 1.0, 1)
    h, c = img[:nz, :nx, 0], cov[:nz, :nx]
    if not c.any():
        return None
    _, idx = ndimage.distance_transform_edt(~c, return_indices=True)
    return h[tuple(idx)]


def _at(h, g, x, z):
    return ndimage.map_coordinates(h, [np.asarray(z) - g[1], np.asarray(x) - g[0]], order=1, mode="nearest")


def build_tops(out=CACHE):
    """All decks' tops from the round's deck meshes into `out` (written whole, then moved into place)."""
    t0 = time.time()
    D = plan()
    tiles = set()
    for d in D:
        x0, z0, x1, z1 = d["poly"].bounds
        tiles |= {(a, b) for a in range(int(x0 // TILE), int(x1 // TILE) + 1) for b in range(int(z0 // TILE), int(z1 // TILE) + 1)}
    T = _round_tops(tiles)
    c = T.mean(1)
    near = [shapely.make_valid(d["poly"].buffer(0.6)) for d in D]
    inside = np.stack([shapely.contains_xy(p, c[:, 0], c[:, 2]) for p in near], 1)
    count = inside.sum(1)
    # each deck from the triangles only it holds; the shared ones go to the deck whose height they continue
    grids = [_grid(d["poly"]) for d in D]
    own = [_raster(T[inside[:, k] & (count == 1)], grids[k]) for k in range(len(D))]
    owner = np.where(count == 1, inside.argmax(1), -1)
    for t in np.nonzero(count > 1)[0]:
        ks = [k for k in np.nonzero(inside[t])[0] if own[k] is not None]
        if ks:
            owner[t] = min(ks, key=lambda k: abs(_at(own[k], grids[k], [c[t, 0]], [c[t, 2]])[0] - c[t, 1]))
    res, rep = {"n": np.array(len(D))}, []
    for k in range(len(D)):
        h = _raster(T[owner == k], grids[k])
        g = grids[k]
        if h is None:                                   # nothing of the round's: level at y0
            h = np.full((g[3], g[2]), D[k]["y0"], np.float32)
        zz, xx = np.mgrid[g[1]:g[1] + g[3], g[0]:g[0] + g[2]]
        far = ~shapely.contains_xy(shapely.make_valid(D[k]["poly"].buffer(PAD)), xx.ravel(), zz.ravel()).reshape(h.shape)
        res[f"h{k}"] = np.where(far, np.nan, h).astype(np.float32)
        res[f"o{k}"] = np.array([g[0] - ORIGIN[0], g[1] - ORIGIN[2]], np.float64)
        rep.append((k, int((owner == k).sum()), int(((owner == k) & (count > 1)).sum())))
    tmp = out.with_name(out.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **res)
    tmp.replace(out)
    print(f"deck tops: {len(D)} decks from {len(T)} of the round's triangles ({int((count > 1).sum())} shared, {int((count == 0).sum())} "
          f"outside every outline) into {out}, {out.stat().st_size / 1e6:.1f} MB; {time.time() - t0:.1f} s", flush=True)
    return rep


_tops = None


def tops():
    """The cache, made when missing."""
    global _tops
    if _tops is None:
        if not CACHE.exists():
            build_tops()
        z = np.load(CACHE)
        _tops = {k: (z[f"h{k}"], z[f"o{k}"]) for k in range(int(z["n"]))}
    return _tops


def height(k, x, z):
    """Top of deck k at world (x, z)."""
    h, o = tops()[k]
    return ndimage.map_coordinates(np.nan_to_num(h, nan=float(np.nanmean(h))), [np.asarray(z) - o[1] - ORIGIN[2], np.asarray(x) - o[0] - ORIGIN[0]],
                                   order=1, mode="nearest")


def _triangulate(p):
    """A polygon's plan triangles: (V (n, 2), F (m, 3)) with no point added on its outline beyond SEG's, F wound as the ground's are
    from above (the cross product of the edges points down)."""
    import triangle as trilib
    p = shapely.segmentize(shapely.orient_polygons(p), SEG) if hasattr(shapely, "orient_polygons") else shapely.segmentize(shapely.geometry.polygon.orient(p), SEG)
    V, S, holes, b = [], [], [], 0
    for r in [p.exterior] + list(p.interiors):
        c = np.asarray(r.coords)[:-1]
        V.append(c)
        S.append(np.column_stack([np.arange(len(c)), np.roll(np.arange(len(c)), -1)]) + b)
        b += len(c)
    for r in p.interiors:
        holes.append(np.asarray(shapely.Polygon(r).representative_point().coords)[0])
    A = dict(vertices=np.concatenate(V), segments=np.concatenate(S))
    if holes:
        A["holes"] = np.array(holes)
    o = A["vertices"].mean(0)
    A["vertices"] = A["vertices"] - o                   # the sums in metres round the middle
    r = trilib.triangulate(A, f"pYq25a{SEG * SEG:.0f}")
    W, F = r["vertices"] + o, r["triangles"].astype(np.int64)
    a, b, c = W[F[:, 0]], W[F[:, 1]], W[F[:, 2]]
    # plan cross (x, z): with y up the 3-d cross's y is -(that); the ground's tops have it pointing down, so the plan cross is positive
    cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    F = np.where((cr < 0)[:, None], F[:, [0, 2, 1]], F)
    return W, F


def slabs(box):
    """The decks' slabs in the box (x0, z0, x1, z1, world): [mesh dict] in world coordinates (float64), and [(k, top triangles (m, 3, 3),
    freeway)] for the heights. The top and underside are cut at the box; edges only where the outline runs, not along the box."""
    B = shapely.box(*box)
    meshes, tops_ = {}, []
    for d in plan():
        if not d["poly"].intersects(B):
            continue
        q = d["poly"].intersection(B)
        for p in [g for g in shapely.get_parts(q) if g.geom_type == "Polygon" and g.area > 1e-4]:
            W, F = _triangulate(p)
            y = height(d["k"], W[:, 0], W[:, 1])
            top = np.column_stack([W[:, 0], y, W[:, 1]])
            T = top[F]
            n = -np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            N = np.zeros_like(top)
            for c in range(3):
                np.add.at(N, F[:, c], n)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            name, mat = ("deck road", "asphalt") if d["freeway"] else ("deck top", "structure")
            meshes.setdefault((name, mat), []).append((top, N, F))
            meshes.setdefault(("deck under", "structure"), []).append((top - [0, THICK, 0], np.tile([0.0, -1.0, 0.0], (len(top), 1)), F[:, [0, 2, 1]]))
            tops_.append((d["k"], T, d["freeway"]))
            # the edge: every piece of the outline that is not the box's border, a quad from the top down THICK, looking out
            for r in [p.exterior] + list(p.interiors):
                c = np.asarray(shapely.segmentize(r, SEG).coords)
                a, b = c[:-1], c[1:]
                on = np.zeros(len(a), bool)
                for ax, v in ((0, box[0]), (0, box[2]), (1, box[1]), (1, box[3])):
                    on |= (np.abs(a[:, ax] - v) < 1e-7) & (np.abs(b[:, ax] - v) < 1e-7)
                a, b = a[~on], b[~on]
                if not len(a):
                    continue
                e = b - a
                ln = np.hypot(*e.T)
                k = ln > 1e-4
                a, b, e, ln = a[k], b[k], e[k], ln[k]
                mid = (a + b) / 2
                o = np.column_stack([e[:, 1], -e[:, 0]]) / ln[:, None]
                o = np.where(shapely.contains_xy(p, *(mid + o * 0.01).T)[:, None], -o, o)          # out of the deck
                ya, yb = height(d["k"], a[:, 0], a[:, 1]), height(d["k"], b[:, 0], b[:, 1])
                m = len(a)
                P = np.concatenate([np.column_stack([a[:, 0], ya, a[:, 1]]), np.column_stack([b[:, 0], yb, b[:, 1]]),
                                    np.column_stack([a[:, 0], ya - THICK, a[:, 1]]), np.column_stack([b[:, 0], yb - THICK, b[:, 1]])])
                N3 = np.tile(np.column_stack([o[:, 0], np.zeros(m), o[:, 1]]), (4, 1))
                K = np.arange(m)
                Fq = np.concatenate([np.column_stack([K, K + m, K + 2 * m]), np.column_stack([K + m, K + 3 * m, K + 2 * m])])
                t = P[Fq]
                flip = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * N3[Fq[:, 0]]).sum(1) > 0
                Fq[flip] = Fq[flip][:, [0, 2, 1]]
                meshes.setdefault(("deck edge", "structure"), []).append((P, N3, Fq))
    out = []
    for (name, mat), parts in sorted(meshes.items()):
        base, Fs = 0, []
        for P, N, F in parts:
            Fs.append(F + base); base += len(P)
        out.append(dict(name=name, material=mat, position=np.concatenate([q[0] for q in parts]), normal=np.concatenate([q[1] for q in parts]),
                        index=np.concatenate(Fs)))
    return out, tops_


if __name__ == "__main__":
    for k, n, shared in build_tops(Path(sys.argv[1]) if len(sys.argv) > 1 else CACHE):
        print(f"  deck {k}: {n} triangles of the round's, {shared} of them shared")
