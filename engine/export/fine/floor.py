"""Heights for whoever walks where a landmark's part has the floor and the ground was cut out for it (cutout.py): the triangles of its floor
materials that face up, laid into the tiles' map bins (map.py --bin) in the cells that lie inside the rings and have no height yet. Where two
lie over one cell the highest counts. A material may be told to count only up to so far above the paving round it (the Pyramid's pebbles are
also on its tower's ring beams).

  python floor.py <region dir> <part dir> <rings.json>          after map.py, before the export; writes <region>/map/<i>_<j>.bin in place
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage

ORIGIN = (830.0, 2135.0)        # the scene's frame (x, z): parts lie in it
N, STEP = 1024, 0.25            # a tile's bin: 1024 x 1024 cells of 25 cm, row 0 at the south edge
PAVING = "lm_granite"
FLOOR = {"lm_granite": 3, "lm_pebble": 3, "lm_duff": 0}     # material: the kind its cells get (3 walk, 0 other ground)
OVER = {"lm_pebble": 1.0}                                   # counts only up to this far above the paving round it


def faces(part):
    """Up-facing triangles of the floor materials: (corners (n, 3, 3) in the scene's frame, material names (n,))."""
    j = json.loads((part / "part.json").read_text())
    b = np.memmap(part / j["bin"], dtype=np.uint8, mode="r")
    names = [m["name"] for m in j["materials"]]
    T, M = [], []
    for inst in j["instances"]:
        m = j["meshes"][inst["mesh"]]
        P = np.frombuffer(b, "<f4", m["verts"] * 3, m["pos"]).reshape(-1, 3).astype(np.float64)
        A = np.asarray(inst["m"], float).reshape(3, 4)
        P = P @ A[:, :3].T + A[:, 3]
        I = np.frombuffer(b, "<u4", m["tris"] * 3, m["idx"]).reshape(-1, 3)
        mat = np.frombuffer(b, "<u2", m["tris"], m["mats"]) if "mats" in m else np.full(m["tris"], m.get("mat", 0))
        mn = np.array(names, object)[mat]
        keep = np.isin(mn, list(FLOOR))
        t = P[I[keep]]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        up = np.abs(n[:, 1]) > 0.9 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        T.append(t[up]); M.append(mn[keep][up])
    return np.concatenate(T), np.concatenate(M)


def lay(T, x0, z0):
    """The highest height of the triangles T (scene frame) at each cell's middle of the bin whose south-west corner is (x0, z0): (N, N), NaN
    where none."""
    H = np.full((N, N), -np.inf)
    for t in T:
        lo, hi = t[:, [0, 2]].min(0), t[:, [0, 2]].max(0)
        c0, r0 = np.floor((lo - [x0, z0]) / STEP - 0.5).astype(int) + 1
        c1, r1 = np.floor((hi - [x0, z0]) / STEP - 0.5).astype(int)
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, N - 1), min(r1, N - 1)
        if c1 < c0 or r1 < r0:
            continue
        cx = x0 + (np.arange(c0, c1 + 1) + 0.5) * STEP
        cz = z0 + (np.arange(r0, r1 + 1) + 0.5) * STEP
        X, Z = np.meshgrid(cx, cz)
        (ax, ay, az), (bx, by, bz), (qx, qy, qz) = t
        d = (bz - qz) * (ax - qx) + (qx - bx) * (az - qz)
        if abs(d) < 1e-12:
            continue
        l0 = ((bz - qz) * (X - qx) + (qx - bx) * (Z - qz)) / d
        l1 = ((qz - az) * (X - qx) + (ax - qx) * (Z - qz)) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        y = l0 * ay + l1 * by + l2 * qy
        sub = H[r0:r1 + 1, c0:c1 + 1]
        np.maximum(sub, np.where(inside, y, -np.inf), out=sub)
    H[~np.isfinite(H)] = np.nan
    return H


def main(region, part, rings):
    region, part = Path(region), Path(part)
    J = json.loads(Path(rings).read_text())
    ring = shapely.union_all([shapely.Polygon(r) for r in J["rings"]])           # world x, z
    T, M = faces(part)
    print(f"{part.name}: {len(T)} triangles of its floor face up (" + ", ".join(f"{k} {int((M == k).sum())}" for k in FLOOR) + ")", flush=True)
    for f in sorted((region / "map").glob("*.bin")):
        i, j = map(int, f.stem.split("_"))
        wx0, wz0 = 702.0 + 256 * i, 2007.0 + 256 * j                            # the tile in the world
        if not ring.intersects(shapely.box(wx0, wz0, wx0 + 256, wz0 + 256)):
            continue
        x0, z0 = wx0 - ORIGIN[0], wz0 - ORIGIN[1]
        raw = bytearray(f.read_bytes())
        H = np.frombuffer(raw, "<f4", N * N).reshape(N, N).copy()
        K = np.frombuffer(raw, "u1", N * N, N * N * 4).reshape(N, N).copy()
        cx = wx0 + (np.arange(N) + 0.5) * STEP
        cz = wz0 + (np.arange(N) + 0.5) * STEP
        X, Z = np.meshgrid(cx, cz)
        open_ = np.isnan(H) & shapely.contains_xy(ring, X, Z)
        lay_ = {k: lay(T[M == k], x0, z0) for k in FLOOR}
        pave = lay_[PAVING]
        if np.isfinite(pave).any():                                              # the paving's height round every cell: the nearest paved one's
            idx = ndimage.distance_transform_edt(~np.isfinite(pave), return_distances=False, return_indices=True)
            near = pave[idx[0], idx[1]]
        else:
            near = np.full((N, N), np.inf)
        best = np.full((N, N), np.nan)
        kind = np.zeros((N, N), np.uint8)
        for k, h in lay_.items():
            if k in OVER:
                h = np.where(h <= near + OVER[k], h, np.nan)
            take = np.isfinite(h) & ~(h <= best)
            best[take], kind[take] = h[take], FLOOR[k]
        fill = open_ & np.isfinite(best)
        H[fill] = best[fill]
        K[fill] = kind[fill]
        raw[:N * N * 4] = H.astype("<f4").tobytes()
        raw[N * N * 4:N * N * 5] = K.tobytes()
        tmp = f.with_suffix(".bin.new")
        tmp.write_bytes(bytes(raw))
        tmp.replace(f)
        print(f"{f.name}: {int(open_.sum())} cells inside the rings without a height, {int(fill.sum())} given the floor's "
              f"({int((fill & (K == 3)).sum())} walk, {int((fill & (K == 0)).sum())} other), heights {np.nanmin(H[fill]) if fill.any() else 0:.2f}.."
              f"{np.nanmax(H[fill]) if fill.any() else 0:.2f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
