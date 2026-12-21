"""Where the landmarks of blender/landmarks stand: for everything that puts things into the city.

  from landmark_mask import inside, floor, over
  inside(x, z)          name of the landmark whose walls, steps' cheeks, fences or rooms are there, else None. Steps, plinths, passages and the yard of the Old Mint are not inside.
  inside(x, z, 2.5)     the same with 2.5 m of room round it, for the crown of a tree
  floor(x, z)           height (city metres) of the paving, step or plinth that belongs to the model there, else None: the city's own ground is right
  over(x, z)            height of the lowest thing of a model above that spot (marquee, arch, cornice) up to 24 m above the building's foot, else None: open sky

x and z are world metres, one number each. The answers come from landmark_mask.npz (cells of 0.25 m), which is made from the published models and the finished ground:

  SF_OUT=<public/data> python landmark_mask.py <public/assets/landmarks>      after a landmark or the ground round it changed

A walker 1.9 m tall and 0.75 m wide sets out from the open ground round each model and goes wherever no step is higher than 0.45 m. What they can't reach is inside.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_suffix(".npz")
CELL, PAD = 0.25, 16            # metres; cells of open ground round each model
BIN, UP = 0.1, 24.0             # metres of one step of height, and how far up is looked
STEP, TALL = 0.45, 1.9
YARD = {"old_mint"}             # their fenced ground counts as outside


@lru_cache(maxsize=1)
def _load():
    d = np.load(FILE)
    out = []
    for name, x0, z0, y0, nx, nz in zip(d["name"], d["x0"], d["z0"], d["y0"], d["nx"], d["nz"]):
        n = str(name)
        shape = (int(nz), int(nx))
        solid = np.unpackbits(d[n + ".solid"], count=shape[0] * shape[1]).reshape(shape).astype(bool)
        out.append((n, float(x0), float(z0), float(y0), solid, d[n + ".floor"], d[n + ".over"]))
    return out


@lru_cache(maxsize=None)
def _far(k):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~_load()[k][4]) * CELL


def _cell(m, x, z):
    i, j = int((x - m[1]) // CELL), int((z - m[2]) // CELL)
    return (j, i) if 0 <= j < m[4].shape[0] and 0 <= i < m[4].shape[1] else None


def inside(x, z, margin=0.0):
    """with a margin of up to 4 m"""
    if margin > PAD * CELL:
        raise ValueError(f"the masks reach {PAD * CELL} m beyond the walls")
    for k, m in enumerate(_load()):
        c = _cell(m, x, z)
        if c and (m[4][c] or margin and _far(k)[c] <= margin):
            return m[0]
    return None


def _height(x, z, which):
    for m in _load():
        c = _cell(m, x, z)
        if c and m[which][c]:
            return round(m[3] + float(m[which][c]) / 100, 2)
    return None


def floor(x, z):
    return _height(x, z, 5)


def over(x, z):
    return _height(x, z, 6)


# ---- making the file ----

def _triangles(path, e):
    """triangles of a form in the world"""
    import glbpack as G
    J, B = G.split(path.read_bytes())
    out, c, s = [], np.cos(e["heading"]), np.sin(e["heading"])
    for n in J["nodes"]:
        if "mesh" not in n:
            continue
        if "rotation" in n or "matrix" in n:
            raise ValueError(f"{path}: turned node")
        for p in J["meshes"][n["mesh"]]["primitives"]:
            P = G.unpack(J, B, p["attributes"]["POSITION"]).astype(float) * np.array(n.get("scale", [1, 1, 1])) + np.array(n.get("translation", [0, 0, 0]))
            P = np.stack([e["x"] - P[:, 0] * c + P[:, 2] * s, e["base_y"] + P[:, 1], e["z"] + P[:, 0] * s + P[:, 2] * c], 1)
            out.append(P[G.unpack(J, B, p["indices"]).ravel().astype(int)].reshape(-1, 3, 3))
    return np.concatenate(out)


def _points(T, step=0.1):
    """points on all triangles, no two neighbours farther apart than `step`, with the triangle of each"""
    e = np.stack([np.linalg.norm(T[:, (k + 1) % 3] - T[:, k], axis=1) for k in range(3)], 1)
    n = np.maximum(1, np.ceil(e.max(1) / step).astype(int))
    for m in np.unique(n):
        t = np.nonzero(n == m)[0]
        a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        k = a + b <= m
        a, b = a[k] / m, b[k] / m
        per = max(1, 4_000_000 // len(a))
        for q in range(0, len(t), per):
            w = T[t[q:q + per]]
            yield (w[:, None, 0] + a[None, :, None] * (w[:, None, 1] - w[:, None, 0]) + b[None, :, None] * (w[:, None, 2] - w[:, None, 0])).reshape(-1, 3), np.repeat(t[q:q + per], len(a))


def _split(T, most=6.0):
    """long triangles in four until no edge is longer than `most`: the points of a thin long one would be a square of them"""
    done = []
    while len(T):
        long = np.stack([np.linalg.norm(T[:, (k + 1) % 3] - T[:, k], axis=1) for k in range(3)], 1).argmax(1)
        T = np.take_along_axis(T, ((long[:, None] + np.arange(3)) % 3)[:, :, None], 1)
        big = np.linalg.norm(T[:, 1] - T[:, 0], axis=1) > most
        done.append(T[~big])
        a, b, c = T[big, 0], T[big, 1], T[big, 2]
        m = (a + b) / 2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.concatenate(done)


def _make(name, e, folder):
    from scipy.ndimage import label
    from ground_height import ground_y
    T = _triangles(folder / e["forms"][0]["glb"] if e.get("forms") else folder / e["lods"][0]["glb"], e)
    lo, hi = T.min((0, 1)), T.max((0, 1))
    x0, z0 = (np.floor(v / CELL) * CELL - PAD * CELL for v in (lo[0], lo[2]))
    nx, nz = int(np.ceil((hi[0] - x0) / CELL)) + PAD, int(np.ceil((hi[2] - z0) / CELL)) + PAD
    X, Z = np.meshgrid(x0 + (np.arange(nx) + .5) * CELL, z0 + (np.arange(nz) + .5) * CELL)
    g = ground_y(X.ravel(), Z.ravel())
    y0 = np.floor(min(np.nanmin(g) if np.isfinite(g).any() else lo[1], lo[1]) - 1)
    H = int((min(hi[1], e["base_y"] + UP) - y0) / BIN) + 22
    T = _split(T[T[:, :, 1].min(1) < y0 + H * BIN])
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flat = np.abs(n[:, 1]) > .8 * np.maximum(1e-12, np.linalg.norm(n, axis=1))
    occ, top = np.zeros(nx * nz * H, bool), np.zeros(nx * nz * H, bool)
    for p, t in _points(T):
        h = ((p[:, 1] - y0) / BIN).astype(int)
        k = (h >= 0) & (h < H)
        c = (((p[k, 2] - z0) / CELL).astype(int) * nx + ((p[k, 0] - x0) / CELL).astype(int)) * H + h[k]
        occ[c] = True
        top[c[flat[t[k]]]] = True
    occ, top = occ.reshape(-1, H), top.reshape(-1, H)
    k = np.clip(np.array([-.5, 1.5]) / BIN + (e["base_y"] - y0) / BIN, 0, H).astype(int)
    foot = np.nonzero(occ[:, k[0]:k[1]].any(1) & ~top[:, k[0]:k[1]].any(1))[0]        # walls go on down into the ground
    low = np.where(occ[foot], np.arange(H), H).min(1)
    occ[foot] |= np.arange(H) < low[:, None]
    # the ground under the old house may be a pit: a wall whose foot is above its bottom, but not above the ground round it, goes on down too
    from scipy.ndimage import maximum_filter
    near = maximum_filter(np.nan_to_num(g, nan=-999).reshape(nz, nx), 13).ravel()
    low = np.where(occ.any(1), occ.argmax(1), H)
    q = np.nonzero(low < H - 14)[0]
    q = q[low[q] <= (np.maximum(near[q], e["base_y"]) - y0) / BIN + 6]
    q = q[occ[q[:, None], low[q][:, None] + np.arange(2, 14)].sum(1) > 7]
    occ[q] |= np.arange(H) < low[q][:, None]
    under = np.concatenate([np.zeros((nx * nz, 1), int), np.cumsum(occ, 1)], 1)      # things below a height
    bare = ~occ.any(1).reshape(nz, nx)
    lab, _ = label(bare)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    if name in YARD:                                                                  # the largest closed piece of open ground
        c = np.bincount(lab.ravel())
        c[edge], c[0] = 0, 0
        edge = np.append(edge, c.argmax())
    start = np.nonzero((np.isin(lab, edge) & bare).ravel())[0]
    gb = np.where(np.isfinite(g), np.round((np.nan_to_num(g) - y0) / BIN), -999).astype(int)
    at = np.full(nx * nz, -1)
    at[start] = np.where(gb[start] >= 0, gb[start], 0)
    own = np.zeros(nx * nz, bool)
    S, A, C = int(STEP / BIN), 4, int(TALL / BIN)                                     # a step, what feet step over, a head
    go = start[gb[start] >= 0]
    while len(go):
        new = []
        for d, ok in ((1, go % nx < nx - 1), (-1, go % nx > 0), (nx, go < nx * (nz - 1)), (-nx, go >= nx)):
            a = go[ok]
            b, h = a + d, at[a]
            k = at[b] < 0
            b, h = b[k], h[k]
            best, mine = np.full(len(b), -1), np.zeros(len(b), bool)
            for q in range(-S, S + 1):
                y = np.clip(h + q, 0, H - 1)
                free = under[b, np.minimum(H, y + C)] == under[b, np.minimum(H, y + A)]
                for hit, m in ((top[b, y], True), (gb[b] == y, False)):
                    w = hit & free
                    best[w], mine[w] = y[w], m
            w = best >= 0
            b, u = np.unique(b[w], return_index=True)
            at[b], own[b] = best[w][u], mine[w][u]
            new.append(b)
        go = np.concatenate(new)
    # nobody goes through a crack: what hangs together with the open ground only by one narrower than 0.75 m is inside too
    from scipy.ndimage import binary_dilation, binary_erosion
    way = (at >= 0).reshape(nz, nx)
    lab, _ = label(binary_erosion(way, np.ones((3, 3)), border_value=1))
    k = np.unique(lab.ravel()[start])
    wide = np.isin(lab, k[k > 0])
    at[~(binary_dilation(wide, np.ones((3, 3))) & way).ravel()] = -1
    solid = at < 0
    base = np.where(solid, 0, at)
    # the floor to the centimetre comes from the ground where that lies on top
    fl = np.where(own & ~solid & (at > gb + 1), np.round((at + .5) * BIN * 100), 0)
    r = np.arange(H)[None, :]
    first = np.zeros(nx * nz, int)
    for q in range(0, nx * nz, 100000):
        s = slice(q, q + 100000)
        o = occ[s] & (r >= base[s][:, None] + A) & ~solid[s][:, None]
        first[s] = np.where(o.any(1), o.argmax(1), 0)
    ov = np.where(first > 0, np.round(first * BIN * 100), 0)
    shape = (nz, nx)
    return dict(x0=x0, z0=z0, y0=y0, nx=nx, nz=nz), solid.reshape(shape), fl.reshape(shape).astype(np.uint16), ov.reshape(shape).astype(np.uint16)


def main(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender/props"))
    kinds = json.loads((folder / "manifest.json").read_text())["kinds"]
    rows, out = [], {}
    for name, e in kinds.items():
        at, solid, fl, ov = _make(name, e, folder)
        rows.append(dict(name=name, **at))
        out |= {name + ".solid": np.packbits(solid.ravel()), name + ".floor": fl, name + ".over": ov}
        print(f"{name}: {solid.sum() * CELL ** 2:.0f} m2 inside, {(fl > 0).sum() * CELL ** 2:.0f} m2 of own floor, {(ov > 0).sum() * CELL ** 2:.0f} m2 under something", flush=True)
    np.savez_compressed(FILE, **{k: np.array([r[k] for r in rows]) for k in rows[0]}, **out)
    print(FILE, FILE.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
