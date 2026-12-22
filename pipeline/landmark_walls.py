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

Mended on the way, for a walker held 0.33 m off the walls who stands on the game's ground where there is no floor (height.bin and the
kerb, as src/core/heights.ts walkAt; from SF_OUT=<public/data>), so that nothing is steeper than 0.45 m and floors end at the walls:
  - floor cells within 0.48 m of a solid cell take the height of the nearest open cell further out, or none if that one has none: a ledge
    in a niche of a facade is not a floor somebody steps on.
  - where neighbouring cells, or a floor cell and the ground beside it, differ by more than 0.45 m, the edge between them is a wall.
  - a floor cell within 0.48 m of any line that differs by more than 0.45 m from the cell straight further out takes that one's height,
    or none. These two are repeated till they agree.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

NEAR, REACH, RISE = 0.48, 1.0, 0.45      # metres: what counts as at a wall, how far one looks further out, a step too high
CELL, TOL, NONE = 0.25, 0.13, -32768   # TOL: half a cell, what the cells themselves are good for; less keeps the staircase of a slanted wall


class Walk:
    """what the game's walker stands on where there is no floor of a model (src/core/heights.ts walkAt): height.bin, bilinear, and the kerb
    where surface.png says the ground is raised"""
    RAISED = (True, False, True, True, True, True, False, True, True)
    X0, Z1 = -14 * 256, 10 * 256                               # src/core/extent.ts

    def __init__(self, data: Path):
        from PIL import Image
        self.m = json.loads((data / "height.json").read_text())
        self.v = np.fromfile(data / "height.bin", "<u2").astype(np.float32).reshape(self.m["nz"], self.m["nx"])
        self.k = np.asarray(Image.open(data / "surface.png"))
        self.up = np.array([self.RAISED[i] if i < len(self.RAISED) else False for i in range(256)])

    def __call__(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        m = self.m
        fx = np.clip((x - m["x0"]) / m["step"], 0, m["nx"] - 1.001); fz = np.clip((z - m["z0"]) / m["step"], 0, m["nz"] - 1.001)
        i, k = fx.astype(int), fz.astype(int); u, v = fx - i, fz - k; d = self.v
        y = m["base"] + m["scale"] * ((d[k, i] * (1 - u) + d[k, i + 1] * u) * (1 - v) + (d[k + 1, i] * (1 - u) + d[k + 1, i + 1] * u) * v)
        a, b = np.floor(x - self.X0).astype(int), np.floor(self.Z1 - z).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < self.k.shape[1]) & (b < self.k.shape[0])
        s = np.zeros(x.shape, np.uint8); s[ok] = self.k[b[ok], a[ok]]
        return y + np.where(ok & self.up[s], .15, 0.0)


def _near_lines(F: np.ndarray, solid: np.ndarray, g: tuple[np.ndarray, np.ndarray], lines: list, x0: float, z0: float, k: int = 4) -> np.ndarray:
    """floors end at the walls, by the lines themselves: a floor cell within NEAR of a line that differs by more than RISE from what lies
    further out (floor or ground) takes that, or none"""
    from scipy.ndimage import distance_transform_edt
    own = ~np.isnan(F)
    if not own.any() or not lines:
        return F
    nz, nx = F.shape
    r, c = np.nonzero(own)
    r0, r1, c0, c1 = max(r.min() - 4, 0), min(r.max() + 5, nz), max(c.min() - 4, 0), min(c.max() + 5, nx)
    bx, bz, f = x0 + c0 * CELL, z0 + r0 * CELL, CELL / k            # a finer grid over the floors, k pixels to a cell
    W, H = (c1 - c0) * k, (r1 - r0) * k
    hit = np.zeros((H, W), bool)
    for a0, b0, a1, b1 in lines:
        n = max(2, int(np.hypot(a1 - a0, b1 - b0) / (f / 3)) + 2); t = np.linspace(0, 1, n)
        px, pz = ((a0 + (a1 - a0) * t - bx) / f).astype(int), ((b0 + (b1 - b0) * t - bz) / f).astype(int)
        ok = (px >= 0) & (px < W) & (pz >= 0) & (pz < H)
        hit[pz[ok], px[ok]] = True
    if not hit.any():
        return F
    dist, (qi, qj) = distance_transform_edt(~hit, return_indices=True)
    out = F.copy()
    lo, hi = np.where(own, F, g[0]), np.where(own, F, g[1])
    for rr, cc in zip(r, c):
        if not (r0 <= rr < r1 and c0 <= cc < c1):
            continue
        i, j = (rr - r0) * k + k // 2, (cc - c0) * k + k // 2
        d = dist[i, j] * f
        if d > NEAR or d == 0:
            continue
        ui, uj = (i - qi[i, j]) / dist[i, j], (j - qj[i, j]) / dist[i, j]
        s = (NEAR - d) + CELL * .6                                  # to the first cell beyond NEAR, straight away from the line
        ro, co = int(round(rr + ui * s / CELL)), int(round(cc + uj * s / CELL))
        if not (0 <= ro < nz and 0 <= co < nx) or solid[ro, co] or np.isnan(lo[ro, co]):
            continue
        if max(F[rr, cc] - lo[ro, co], hi[ro, co] - F[rr, cc]) > RISE:
            out[rr, cc] = F[ro, co]                                   # NaN where further out is the ground
    return out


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


def _steps(F: np.ndarray, solid: np.ndarray, g: tuple[np.ndarray, np.ndarray], x0: float, z0: float) -> list[tuple[float, float, float, float]]:
    """walls on the cell edges where the floor (or the ground, where there is no floor) jumps by more than RISE: the edges chained,
    cut through the middles of their pieces as the walls' contours are, and simplified alike"""
    from collections import defaultdict
    from shapely.geometry import LineString
    lo = np.where(solid, np.nan, np.where(np.isnan(F), g[0], F))   # what one stands on in each open cell, lowest and highest
    hi = np.where(solid, np.nan, np.where(np.isnan(F), g[1], F))
    nb = defaultdict(list)                                    # corner (column, row) -> corners it is joined to
    for ax in (0, 1):                                         # edges between rows, then between columns
        la, ha = (lo[:-1], hi[:-1]) if ax == 0 else (lo[:, :-1], hi[:, :-1])
        lb, hb = (lo[1:], hi[1:]) if ax == 0 else (lo[:, 1:], hi[:, 1:])
        fa, fb = (F[:-1], F[1:]) if ax == 0 else (F[:, :-1], F[:, 1:])
        jump = (np.fmax(ha - lb, hb - la) > RISE) & ~(np.isnan(fa) & np.isnan(fb)) & ~np.isnan(la) & ~np.isnan(lb)   # one side at least the model's floor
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



def main(folder: str, mask: str | None = None) -> None:
    d = np.load(mask or Path(__file__).with_name("landmark_mask.npz"))
    import os
    walk = Walk(Path(os.environ["SF_OUT"])) if os.environ.get("SF_OUT") else None
    if walk is None:
        print("no SF_OUT: only the floors' own steps are looked at")
    rows, segs, runs, heights, nh = [], [], [], [], 0
    for name, x0, z0, y0, nx, nz in zip(d["name"], d["x0"], d["z0"], d["y0"], d["nx"], d["nz"]):
        n, nx, nz, x0, z0 = str(name), int(nx), int(nz), float(x0), float(z0)
        solid = np.unpackbits(d[n + ".solid"], count=nx * nz).reshape(nz, nx).astype(bool)
        w = _walls(solid, x0, z0)
        fl = d[n + ".floor"].astype(np.int32)
        F = np.where(fl > 0, float(y0) + fl / 100.0, np.nan)
        F = _off_walls(F, solid)
        X, Z = np.meshgrid(x0 + (np.arange(nx) + .5) * CELL, z0 + (np.arange(nz) + .5) * CELL)
        if walk:                                                 # the ground in each cell, lowest and highest, for the kerbs cross cells
            e = (-.45 * CELL, 0, .45 * CELL)
            G = np.stack([walk((X + a).ravel(), (Z + b).ravel()).reshape(nz, nx) for a in e for b in e])
            g = (G.min(0), G.max(0))
        else:
            g = (np.full((nz, nx), np.nan),) * 2
        for _ in range(4):                                       # walls where the floor jumps, and floors that end at the walls, till they agree
            st = _steps(F, solid, g, x0, z0)
            F2 = _near_lines(F, solid, g, w + st, x0, z0)
            if np.array_equal(F2, F, equal_nan=True):
                break
            F = F2
        else:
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
