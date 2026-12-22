"""The landmarks' walls and floors for somebody on foot (src/player/walls.ts), from landmark_mask.npz: assets/landmarks/walls.bin.

  python landmark_walls.py <public/assets/landmarks> [landmark_mask.npz]      after landmark_mask.py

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
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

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


def _runs(own: np.ndarray) -> np.ndarray:
    """row, column, n of each run of own cells along the rows"""
    p = np.pad(own, ((0, 0), (1, 1)))
    r, c = np.nonzero(p[:, 1:] & ~p[:, :-1])
    r1, c1 = np.nonzero(p[:, :-1] & ~p[:, 1:])
    assert (r == r1).all()
    return np.stack([r, c, c1 - c], 1)


def main(folder: str, mask: str | None = None) -> None:
    d = np.load(mask or Path(__file__).with_name("landmark_mask.npz"))
    rows, segs, runs, heights, nh = [], [], [], [], 0
    for name, x0, z0, y0, nx, nz in zip(d["name"], d["x0"], d["z0"], d["y0"], d["nx"], d["nz"]):
        n, nx, nz, x0, z0 = str(name), int(nx), int(nz), float(x0), float(z0)
        solid = np.unpackbits(d[n + ".solid"], count=nx * nz).reshape(nz, nx).astype(bool)
        w = _walls(solid, x0, z0)
        a = np.array(w, np.float32).reshape(-1, 4)
        box = [float(min(a[:, 0].min(), a[:, 2].min())), float(min(a[:, 1].min(), a[:, 3].min())),
               float(max(a[:, 0].max(), a[:, 2].max())), float(max(a[:, 1].max(), a[:, 3].max()))] if len(a) else None
        fl = d[n + ".floor"].astype(np.int32)
        own = fl > 0
        floor = None
        if own.any():
            q = _runs(own)
            h = int(round(float(y0) * 100)) + fl[own]                  # row-major order is the order of the runs
            assert h.max() < 32767 and h.min() > -32768 and len(h) == q[:, 2].sum(), n
            floor = dict(x0=round(x0, 3), z0=round(z0, 3), first=sum(len(v) for v in runs), runs=len(q), at=nh)
            runs.append(q.astype("<i2")); heights.append(h.astype("<i2")); nh += len(h)
        rows.append(dict(name=n, first=len(segs), count=len(w), box=[round(v, 3) for v in box] if box else None, floor=floor))
        segs += w
        print(f"{n}: {len(w)} lines, {floor['runs'] if floor else 0} runs of floor, {int(own.sum())} cells")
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
