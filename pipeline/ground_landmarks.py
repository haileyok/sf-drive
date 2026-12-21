"""The landmarks' own steps, plinths and podiums in the grid one walks on.

  python ground_landmarks.py [--list]    after ground.py and landmark_mask.py, and once more when a landmark changes; before tools/first_maps.py
  -> public/data/height.bin alone. The drawn ground stays as it is, it lies under the models. WORK/height_landmarks.npz says what was there before.
     --list: everything placed that stood right before and doesn't now

The grid has one height every 2 m and the game goes straight from one to the next, so a plinth's edge or a tread can't be in it as such. The heights near a model
are chosen together, so that what lies between them comes closest to the model's floor where that is walked on and to the ground beside it.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr

import landmark_mask
from common import OUT, TILE, WORK
from ground_drops import PODIUM
from ground_height import ground_y

RAISED = np.array([1, 0, 1, 1, 1, 1, 0, 1, 1], bool)         # heights.ts: kinds of ground a kerb above the grid
ROAD = 1
CURB = 0.15
EDGE = 0.4                                                   # metres from one quarter metre to the next: a wall, not a stair


class Grid:
    def __init__(self, q):
        self.J = J = json.loads((OUT / "height.json").read_text())
        self.y = J["base"] + q.reshape(J["nz"], J["nx"]) * J["scale"]
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        self.kind = np.asarray(Image.open(OUT / "surface.png"))
        from common import CORE
        self.x0, self.z1 = CORE[0], CORE[3]

    def what(self, x, z):
        """Kind of ground (surface.png, docs/ARCHITECTURE.md)."""
        i, k = np.floor(x - self.x0).astype(int), np.floor(self.z1 - z).astype(int)
        ok = (i >= 0) & (k >= 0) & (i < self.kind.shape[1]) & (k < self.kind.shape[0])
        return np.where(ok, self.kind[np.clip(k, 0, self.kind.shape[0] - 1), np.clip(i, 0, self.kind.shape[1] - 1)], 0)

    def raised(self, x, z):
        """The kerb that the game adds there."""
        return np.where(RAISED[np.minimum(self.what(x, z), 8)], CURB, 0)

    def weights(self, x, z):
        """Four knots of each point as places in the flat grid, and what each of them counts there."""
        J = self.J
        fx, fz = np.clip((x - J["x0"]) / J["step"], 0, J["nx"] - 1.001), np.clip((z - J["z0"]) / J["step"], 0, J["nz"] - 1.001)
        i, k = np.floor(fx).astype(int), np.floor(fz).astype(int)
        u, v, o = fx - i, fz - k, k * J["nx"] + i
        return np.stack([o, o + 1, o + J["nx"], o + J["nx"] + 1], 1), np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)

    def walk(self, x, z, y=None):
        n, w = self.weights(x, z)
        return ((self.y if y is None else y).ravel()[n] * w).sum(1) + self.raised(x, z)


def podium(x, z):
    """Where ground_drops.py has put the height of St. Mary's slabs into the grid, by the outline alone."""
    import shapely
    return shapely.contains_xy(shapely.union_all([shapely.Polygon(r).buffer(2) for _, r in PODIUM]), x, z)


def cells(m):
    """Middle of every cell of one landmark's mask, whether it is walls, and the height of the model's floor (NaN: the city's ground)."""
    name, x0, z0, y0, solid, floor, _ = m
    k, i = np.indices(solid.shape)
    return x0 + (i.ravel() + .5) * landmark_mask.CELL, z0 + (k.ravel() + .5) * landmark_mask.CELL, solid.ravel(), np.where(floor > 0, y0 + floor / 100.0, np.nan).ravel()


def drawn(G, m):
    """The masks' cells and what one should stand on in each: the model's floor, or beside it the ground that is drawn."""
    x, z, solid, floor = cells(m)
    y = np.full(len(x), np.nan)
    o = ~solid & np.isnan(floor)
    y[o] = ground_y(x[o], z[o])
    return x, z, solid, floor, np.where(np.isfinite(floor), floor, np.where(np.isfinite(y), y, G.walk(x, z)))


def fit(G, m):
    """New heights for the knots round one landmark: places in the flat grid and heights."""
    x, z, solid, floor, stand = drawn(G, m)
    own = np.isfinite(floor)
    n, w = G.weights(x, z)
    free = np.unique(n[own | podium(x, z)])                                        # all others stay, and those that wheels go by
    J = G.J
    kx, kz = J["x0"] + free % J["nx"] * J["step"], J["z0"] + free // J["nx"] * J["step"]
    t = np.arange(-J["step"], J["step"] + .1, .5)
    free = free[~(G.what(kx[:, None, None] + t, kz[:, None, None] + t[:, None]) == ROAD).any((1, 2))]
    if not len(free):
        return free, np.zeros(0)
    at = np.full(G.y.size, -1, np.int32)
    at[free] = np.arange(len(free))
    use = (own | ~solid) & (at[n] >= 0).any(1)
    # a square of the grid with an edge in it can only be a ramp: it counts little, or the knots round it would swing to make up for it
    Y, e = np.where(solid, np.nan, stand).reshape(m[4].shape), np.zeros(m[4].shape, bool)
    a, b = np.abs(np.diff(Y, axis=0)) > EDGE, np.abs(np.diff(Y, axis=1)) > EDGE
    e[1:] |= a; e[:-1] |= a; e[:, 1:] |= b; e[:, :-1] |= b  # noqa: E702
    ramp = np.isin(n[:, 0], np.unique(n[e.ravel(), 0]))
    want = stand[use] - G.raised(x[use], z[use])
    n, w, a = n[use], w[use], at[n[use]]
    want = want - np.where(a < 0, G.y.ravel()[n] * w, 0).sum(1)
    s = np.sqrt(np.where(ramp[use], np.where(own[use], .02, .003), 1.0))           # and there rather a step into the air beside a stair than up to the knees in it
    r, c = np.nonzero(a >= 0)
    A = coo_matrix((w[r, c] * s[r], (r, a[r, c])), (use.sum(), len(free)))
    # a knot inside a wall has nothing to go by but the nearest floor
    from scipy.spatial import cKDTree
    kx, kz = J["x0"] + free % J["nx"] * J["step"], J["z0"] + free // J["nx"] * J["step"]
    near = cKDTree(np.c_[x[own], z[own]]).query(np.c_[kx, kz])[1]
    guess = floor[own][near] - G.raised(kx, kz)
    lam = .1
    B = coo_matrix((np.full(len(free), lam), (np.arange(len(free)),) * 2))
    return free, lsqr(vstack([A, B]).tocsr(), np.r_[want * s, guess * lam], atol=1e-9, btol=1e-9, iter_lim=2000)[0]


def flights(G, m, y, log=print):
    """The stairs of one model: how steep they are and how steep it is to walk there, and whether the grid follows them."""
    from scipy.ndimage import label, uniform_filter
    x, z, solid, floor = cells(m)
    sh = m[4].shape
    f = floor.reshape(sh)
    own = np.isfinite(f)
    n = uniform_filter(own.astype(float), 5)
    mean = uniform_filter(np.where(own, f, 0), 5) / np.maximum(n, 1e-9)                 # over 1.25 m: treads and risers become a slope
    w = G.walk(x, z, y).reshape(sh) - G.raised(x, z).reshape(sh)
    steep = [np.degrees(np.arctan(np.hypot(*np.gradient(v, landmark_mask.CELL)))) for v in (mean, w)]
    stair = own & (n > .99) & (steep[0] > 12) & (steep[0] < 50)
    lab, k = label(stair, np.ones((3, 3)))
    for q in range(1, k + 1):
        c = lab == q
        if c.sum() * landmark_mask.CELL ** 2 < 3:
            continue
        i = np.nonzero(c.ravel())[0]
        d = (G.walk(x[i], z[i], y) - mean.ravel()[i])
        log(f"   flight at {x[i].mean():.0f},{z[i].mean():.0f}: {len(i) * landmark_mask.CELL ** 2:.0f} m2, {np.ptp(f[c]):.1f} m up, {np.median(steep[0][c]):.0f} degrees, walked at {np.median(steep[1][c]):.0f} (99 of 100 under {np.percentile(steep[1][c], 99):.0f}); "
            f"off the steps by {np.percentile(np.abs(d), 50) * 100:.0f} cm in the middle, {np.percentile(np.abs(d), 98) * 100:.0f} cm at 98 of 100")


def placed():
    """(kind, x, y, z) of everything that has been put into the city."""
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            yield from ((k, r[0] + i * TILE, r[1], r[2] + j * TILE) for r in rows)
    for f in (OUT / "items").glob("*_*.json"):
        i, j = map(int, f.stem.split("_"))
        d = json.loads(f.read_text())
        yield from ((d["kinds"][r[0]], r[2] + i * TILE, r[3], r[4] + j * TILE) for r in d["rows"])


def stands(G, y, log=print):
    """What stood on the grid where that has moved, and doesn't stand on the model or on the drawn ground now."""
    P = list(placed())
    kind, p = np.array([q[0] for q in P]), np.array([q[1:] for q in P])
    a, b = G.walk(p[:, 0], p[:, 2]), G.walk(p[:, 0], p[:, 2], y)
    moved = np.abs(b - a) > .05
    log(f"{len(p)} things placed, {moved.sum()} where the grid has moved by more than 5 cm")
    for i in np.nonzero(moved)[0]:
        x, h, z = p[i]
        f = landmark_mask.floor(x, z)
        real = f if f is not None else float(ground_y(np.array([x]), np.array([z]))[0])
        if min(abs(h - a[i]), abs(h - real)) < .35:                                   # it stands on something, it doesn't hang on a wall
            log(f"   {kind[i]:22s} {x:9.1f} {z:9.1f}  y {h:6.2f}, over what is drawn {h - real:+.2f}, over the grid before {h - a[i]:+.2f}, now {h - b[i]:+.2f} {'BURIED' if h - real < -.12 else 'IN THE AIR' if h - real > .12 else ''}")


def main(log=print):
    mark, out = WORK / "height_landmarks.npz", OUT / "height.bin"
    now = q = np.fromfile(out, "<u2")
    if mark.exists():                                                               # take out what the last run put in, if nobody has written there since
        d = np.load(mark)
        q = now.copy()
        k = d["at"][now[d["at"]] == d["new"]]
        q[k] = d["was"][now[d["at"]] == d["new"]]
    G = Grid(q)
    new = G.y.copy().ravel()
    for m in landmark_mask._load():
        k, y = fit(G, m)
        new[k] = y
        x, z, solid, floor, stand = drawn(G, m)
        own = np.isfinite(floor)
        if not own.any():
            continue
        y = new.reshape(G.y.shape)
        a, b = G.walk(x[own], z[own]) - floor[own], G.walk(x[own], z[own], y) - floor[own]
        o = ~own & ~solid
        c, d = G.walk(x[o], z[o]) - stand[o], G.walk(x[o], z[o], y) - stand[o]
        A = landmark_mask.CELL ** 2
        far = lambda d, t: f"{(np.abs(d) > t).sum() * A:.0f}"  # noqa: E731
        log(f"{m[0]:22s} own floor {own.sum() * A:6.0f} m2 | off it by more than 0.25 m: {far(a, .25):>5s} -> {far(b, .25):>4s} m2, 0.5 m: {far(a, .5):>5s} -> {far(b, .5):>4s}, in the middle {np.median(np.abs(b)) * 100:.0f} cm, "
            f"95 of 100 {np.percentile(np.abs(b), 95) * 100:.0f} cm | ground beside it {o.sum() * A:.0f} m2, off by more than 0.25 m: {far(c, .25)} -> {far(d, .25)} m2, 0.5 m: {far(c, .5)} -> {far(d, .5)}")
        flights(G, m, y, log)
    if "--list" in sys.argv:
        stands(G, new.reshape(G.y.shape), log)
    p = np.clip(np.rint((new - G.J["base"]) / G.J["scale"]), 0, 65535).astype("<u2")
    p = np.where(np.abs(new - G.y.ravel()) > 1e-4, p, q)
    k = np.nonzero(p != q)[0]
    np.savez_compressed(mark.with_name("height_landmarks_new.npz"), at=k, was=q[k], new=p[k])
    mark.with_name("height_landmarks_new.npz").replace(mark)
    f = out.with_name("height.new")
    f.write_bytes(p.tobytes())
    f.replace(out)
    log(f"height.bin: {(p != q).sum()} knots differ from the ground's own, {(p != now).sum()} from the file that was there")
    return G, p


if __name__ == "__main__":
    main()
