"""The landmarks' walls and floors for somebody on foot (src/player/walls.ts), from landmark_mask.npz: assets/landmarks/walls.bin.

  SF_OUT=<public/data> python landmark_walls.py <public/assets/landmarks> [landmark_mask.npz]      after landmark_mask.py

The file: a u32 with the length of a JSON head, the head (padded with spaces to 4 bytes), then segments, runs and heights.
  head      {"cell": 0.25, "segments_at": byte, "runs_at": byte, "heights_at": byte,
             "rows": [{"name", "first", "count", "box": [x0, z0, x1, z1] | null, "floor": {"x0", "z0", "first", "runs", "at"} | null}]}
  segments  Float32 x0, z0, x1, z1 in world metres: the edges between where the walker of landmark_mask.py can go and where not,
            joined and simplified to 13 cm (half a cell). Openings wider than the walker stay open; what hangs 1.9 m or more above the floor is left out.
            `first` and `count` count segments.
  floor     where the model has paving, steps or plinths of its own (elsewhere the ground is right), on cells of 0.25 m from x0, z0:
            runs  Int16 row, column, n: n cells from column on in that row; row 0 is the southmost (at z0), column 0 the westmost (at x0).
                  Sorted by row, then column. `first` is the index of the landmark's first run, `runs` how many.
            heights  Int16 city centimetres, one for each cell of each run in that order; `at` is the index of its first.

Two things are mended on the way, for a walker held 0.33 m off the walls (with the city's ground: SF_OUT=<public/data>):
  - floor cells within 0.48 m of a wall take the height of the nearest open cell further out, or none if that one has none: a ledge in a
    niche of a facade is not a floor somebody steps on.
  - where neighbouring cells, or a floor cell and the open ground beside it, differ by more than 0.45 m, the edge between them is a wall.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

NEAR, REACH, RISE = 0.48, 1.0, 0.45      # metres: what counts as at a wall, how far one looks further out, a step too high
CELL, TOL, NONE = 0.25, 0.13, -32768   # TOL: half a cell, what the cells themselves are good for; less keeps the staircase of a slanted wall


def _walls(solid: np.ndarray, x0: float, z0: float) -> list[tuple[float, float, float, float]]:
    """edges of the solid cells as lines: contours through the middles of the cell edges, then Douglas-Peucker"""
    from shapely.geometry import LineString
    from skimage.measure import find_contours
    s = np.pad(solid.astype(np.float32), 1)
    out = []
    for c in find_contours(s, 0.5):
        p = np.stack([x0 + (c[:, 1] - 1 + .5) * CELL, z0 + (c[:, 0] - 1 + .5) * CELL], 1)
        if len(p) < 2:
            continue
        q = np.asarray(LineString(p).simplify(TOL, preserve_topology=False).coords)
        out += [(float(a[0]), float(a[1]), float(b[0]), float(b[1])) for a, b in zip(q[:-1], q[1:]) if np.hypot(*(b - a)) > 1e-3]
    return out


def _off_walls(F: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """floor heights (NaN: none) where cells close to a wall take what the nearest open cell further out has"""
    from scipy.ndimage import distance_transform_edt
    if not solid.any():
        return F
    dist = distance_transform_edt(~solid) * CELL
    far = ~solid & (dist > NEAR)
    near = ~np.isnan(F) & ~far
    if not near.any() or not far.any():
        return F
    d2, (ri, ci) = distance_transform_edt(~far, return_indices=True)
    out = F.copy()
    k = near & (d2 * CELL <= REACH)
    out[k] = F[ri[k], ci[k]]
    return out


def _steps(F: np.ndarray, solid: np.ndarray, g: np.ndarray, x0: float, z0: float) -> list[tuple[float, float, float, float]]:
    """walls on the cell edges where the floor (or the ground, where there is no floor) jumps by more than RISE: the edges chained,
    cut through the middles of their pieces as the walls' contours are, and simplified alike"""
    from collections import defaultdict
    from shapely.geometry import LineString
    h = np.where(np.isnan(F), g, F)                          # what one stands on in each open cell
    h = np.where(solid, np.nan, h)
    nb = defaultdict(list)                                    # corner (column, row) -> corners it is joined to
    for ax in (0, 1):                                         # edges between rows, then between columns
        a, b = (h[:-1], h[1:]) if ax == 0 else (h[:, :-1], h[:, 1:])
        fa, fb = (F[:-1], F[1:]) if ax == 0 else (F[:, :-1], F[:, 1:])
        jump = (np.abs(a - b) > RISE) & ~(np.isnan(fa) & np.isnan(fb)) & ~np.isnan(a) & ~np.isnan(b)   # one side at least the model's floor
        for r, c in zip(*np.nonzero(jump)):
            u, v = ((c, r + 1), (c + 1, r + 1)) if ax == 0 else ((c + 1, r), (c + 1, r + 1))
            nb[u].append(v); nb[v].append(u)
    out, seen = [], set()
    def walk(u, v):
        line = [u]
        while True:
            seen.add(frozenset((u, v))); line.append(v)
            nxt = [w for w in nb[v] if frozenset((v, w)) not in seen]
            if len(nb[v]) != 2 or not nxt:
                return line
            u, v = v, nxt[0]
    for start in sorted(nb, key=lambda k: len(nb[k]) == 2):   # ends and crossings first, then what is left are rings
        for v in nb[start]:
            if frozenset((start, v)) in seen:
                continue
            q = np.array(walk(start, v), float)
            closed = len(q) > 2 and (q[0] == q[-1]).all()
            m = (q[1:] + q[:-1]) / 2                          # through the middles of the pieces: a slanted edge becomes a line
            q = np.vstack([m, m[:1]]) if closed else np.vstack([q[:1], m, q[-1:]])
            q = np.stack([x0 + q[:, 0] * CELL, z0 + q[:, 1] * CELL], 1)
            q = np.asarray(LineString(q).simplify(TOL, preserve_topology=False).coords)
            out += [(float(a[0]), float(a[1]), float(b[0]), float(b[1])) for a, b in zip(q[:-1], q[1:]) if np.hypot(*(b - a)) > 1e-3]
    return out


def _runs(own: np.ndarray) -> np.ndarray:
    """row, column, n of each run of own cells along the rows"""
    p = np.pad(own, ((0, 0), (1, 1)))
    r, c = np.nonzero(p[:, 1:] & ~p[:, :-1])
    r1, c1 = np.nonzero(p[:, :-1] & ~p[:, 1:])
    assert (r == r1).all()
    return np.stack([r, c, c1 - c], 1)


ground_y = None


def main(folder: str, mask: str | None = None) -> None:
    d = np.load(mask or Path(__file__).with_name("landmark_mask.npz"))
    global ground_y
    try:
        from ground_height import ground_y
    except Exception as e:                                    # without the city's ground only the floors' own steps are looked at
        print("no ground:", e)
        ground_y = None
    rows, segs, runs, heights, nh = [], [], [], [], 0
    for name, x0, z0, y0, nx, nz in zip(d["name"], d["x0"], d["z0"], d["y0"], d["nx"], d["nz"]):
        n, nx, nz, x0, z0 = str(name), int(nx), int(nz), float(x0), float(z0)
        solid = np.unpackbits(d[n + ".solid"], count=nx * nz).reshape(nz, nx).astype(bool)
        w = _walls(solid, x0, z0)
        fl = d[n + ".floor"].astype(np.int32)
        F = np.where(fl > 0, float(y0) + fl / 100.0, np.nan)
        F = _off_walls(F, solid)
        X, Z = np.meshgrid(x0 + (np.arange(nx) + .5) * CELL, z0 + (np.arange(nz) + .5) * CELL)
        g = ground_y(X.ravel(), Z.ravel()).reshape(nz, nx) if ground_y else np.full((nz, nx), np.nan)
        if np.isnan(g).any() and not np.isnan(g).all():         # where the city has no ground of its own (under old houses): that of the nearest spot within 2 m
            from scipy.ndimage import distance_transform_edt
            dd, (ri, ci) = distance_transform_edt(np.isnan(g), return_indices=True)
            g = np.where(np.isnan(g) & (dd * CELL <= 2.0), g[ri, ci], g)
        st = _steps(F, solid, g, x0, z0)
        w += st
        a = np.array(w, np.float32).reshape(-1, 4)
        box = [float(min(a[:, 0].min(), a[:, 2].min())), float(min(a[:, 1].min(), a[:, 3].min())),
               float(max(a[:, 0].max(), a[:, 2].max())), float(max(a[:, 1].max(), a[:, 3].max()))] if len(a) else None
        own = ~np.isnan(F)
        floor = None
        if own.any():
            q = _runs(own)
            h = np.round(F[own] * 100).astype(np.int64)                 # row-major order is the order of the runs
            assert h.max() < 32767 and h.min() > -32768 and len(h) == q[:, 2].sum(), n
            floor = dict(x0=round(x0, 3), z0=round(z0, 3), first=sum(len(v) for v in runs), runs=len(q), at=nh)
            runs.append(q.astype("<i2")); heights.append(h.astype("<i2")); nh += len(h)
        rows.append(dict(name=n, first=len(segs), count=len(w), box=[round(v, 3) for v in box] if box else None, floor=floor))
        segs += w
        print(f"{n}: {len(w)} lines ({len(st)} of them at steps too high), {floor['runs'] if floor else 0} runs of floor, {int(own.sum())} cells "
              f"({int(own.sum()) - int((fl > 0).sum()):+d} by the walls)")
    nr = sum(len(v) for v in runs)
    def pack(off: int) -> bytes:
        h = json.dumps(dict(cell=CELL, segments_at=off, runs_at=off + 16 * len(segs), heights_at=off + 16 * len(segs) + 6 * nr, rows=rows),
                       separators=(",", ":")).encode()
        return h + b" " * (-len(h) % 4)
    h = pack(0)
    while json.loads(h)["segments_at"] != 4 + len(h):       # the offsets are part of the head itself
        h = pack(4 + len(h))
    body = np.array(segs, "<f4").tobytes() + b"".join(v.tobytes() for v in runs) + b"".join(v.tobytes() for v in heights)
    out = Path(folder) / "walls.bin" if Path(folder).is_dir() else Path(folder)
    tmp = out.with_suffix(".bin.tmp")
    tmp.write_bytes(struct.pack("<I", len(h)) + h + body)
    tmp.replace(out)
    print(f"{out}: {len(segs)} lines, {nr} runs, {nh} floor cells, {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
