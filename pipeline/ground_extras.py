"""What goes on top of the finished ground: public stairs with treads, risers, cheeks and a handrail on the sloping paths that ground_mesh.py
leaves where the map has steps, and the water of pools and reservoirs above the sea.

  python ground_extras.py      # after ground_mesh.py and streets.py markings: adds meshes `stairs` and `pond` to public/data/ground/{id}.sfm and
                               # `stairs_rail` to public/data/markings/{id}.sfm; run again, it replaces its own

The treads follow the ground they lie on: each is level, at most one rise above it, and where the hill is flatter they get longer, up to a landing.
They begin and end where the ground climbs, not on the level pavement before it, and never lie in a roadway; where they run along an edge, the side
goes down to the ground below as a wall.
"""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np
import shapely
from scipy.ndimage import minimum_filter1d
from shapely.ops import substring

import ground_sunk
import sfm
from common import CORE, OUT, TILE, WORK
from ground_curbs import buildings
from ground_height import ground_y
from ground_io import tile_file
from ground_osm import load
from heightfield import X0, Z0

RISE, CHEEK, STEP = 0.165, 0.16, 0.05
FOOT, LEAN = 7.4, 0.14                 # the tallest side in metres; ground flatter than this at either end of a line is a path, not stairs
DRIVE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"}
MODELS = [(-374.1, 39.1)]                 # stairs that are part of a landmark's model already (docs/LANDMARKS.md): the front steps of the Opera House
MADE = {"dirt", "ground", "wood", "gravel", "earth", "unpaved", "woodchips"}


class Bag:
    def __init__(self):
        self.p, self.n, self.u, self.i, self.k = [], [], [], [], 0

    def quad(self, a, b, c, d, n, uv):
        """Corners counter-clockwise seen from the side n points to."""
        a, b, c, d = (np.asarray(v, float) for v in (a, b, c, d))
        if np.dot(np.cross(b - a, c - a) + np.cross(c - a, d - a), n) < 0:
            a, b, c, d, uv = a, d, c, b, [uv[0], uv[3], uv[2], uv[1]]
        self.p += [a, b, c, d]
        self.n += [n] * 4
        self.u += uv
        k = self.k
        # Babylon's left-handed frame: clockwise is the front
        self.i += [[k, k + 2, k + 1], [k, k + 3, k + 2]]
        self.k += 4

    def mesh(self, name, material, org):
        P = np.array(self.p) - [org[0], 0, org[1]]
        return dict(name=name, material=material, position=P, normal=np.array(self.n, float), uv=np.array(self.u, float), index=np.array(self.i))


def width(t):
    try:
        return float(np.clip(float(str(t.get("width", "")).split()[0]), 1.0, 6.0))
    except (ValueError, IndexError):
        return 1.5 if t.get("surface") in MADE else 1.9


def profile(line, w, ground_y=ground_y):
    """Distance along the line, places, unit vectors to the left, and the ground's highest point across the stairs; uphill."""
    n = max(int(np.ceil(line.length / STEP)), 2)
    s = np.linspace(0, line.length, n + 1)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    d = np.gradient(p, axis=0)
    k = np.ones(9) / 9
    d = np.column_stack([np.convolve(np.pad(d[:, a], 4, "edge"), k, "valid") for a in (0, 1)])
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    left = np.column_stack([-d[:, 1], d[:, 0]])
    y = np.array([ground_y(*(p + left * o).T) for o in (-w / 2, -w / 4, 0, w / 4, w / 2)])
    if np.isfinite(y).mean() < 0.9:
        return None
    with np.errstate(all="ignore"):
        y = np.nanmax(y, 0)
    ok = np.isfinite(y)
    y = np.interp(s, s[ok], y[ok])
    if y[-1] < y[0]:
        s, p, left, y = s[-1] - s[::-1], p[::-1], -left[::-1], y[::-1]
    return s, p, left, np.maximum.accumulate(y)


def steep(line, w, ground_y=ground_y):
    """The part of a line that gets steps, as profile() gives it, or None."""
    f = profile(line, w, ground_y)
    if f is None:
        return None
    s, p, left, y = f
    m = min(int(1.0 / STEP), len(s) - 1)
    up = np.flatnonzero(y[m:] - y[:-m] > LEAN * m * STEP)
    if not len(up):
        return None
    a, b = up[0], up[-1] + m + 1
    s, p, left, y = s[a:b] - s[a], p[a:b], left[a:b], y[a:b]
    H = y[-1] - y[0]
    if s[-1] < 0.3 or H < 0.35 or H / s[-1] < 0.1 or H / s[-1] > 1.2:
        return None
    return s, p, left, y


def footprints(final):
    """[area]: where the public stairs stand, cheeks and all. final: the ground's heights before there is a mesh (ground_h_final.npy)."""
    from ground_yards import bil

    under = shapely.union_all(pickle.load(open(WORK / "ground_wells.pkl", "rb"))["under"])
    out = []
    for g, t in lines():
        if t.get("surface") in MADE or under.contains(g.interpolate(0.5, normalized=True)):
            continue
        w = width(t)
        f = steep(g, w, lambda x, z: bil(final, np.column_stack([x, z])))
        if f is not None:
            _, p, left, _ = f
            o = w / 2 + CHEEK
            k = np.unique(np.r_[0:len(p):10, len(p) - 1])
            q = shapely.make_valid(shapely.Polygon(np.concatenate([p[k] + left[k] * o, (p[k] - left[k] * o)[::-1]])).simplify(0.02))
            out += [a for a in shapely.get_parts(q) if a.geom_type == "Polygon" and a.area > 0.2]
    return out


def flight(L, lo, hi, treads, tread, wall):
    """Broad steps: a riser on each of the lines L (n, 2), foot first, from the ground `lo` below them to that above, `hi`, and level treads between them at the heights `treads`."""
    n = len(L)
    Y = [lo - 0.12] + [np.full(len(lo), y) for y in treads] + [hi]                  # the lowest goes on into the ground
    code, V = 16.0, lambda p, y: (p[0], y, p[1])  # noqa: E731
    for k in range(n):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(L[k], axis=0).T))]
        for q in range(len(lo) - 1):
            a, b = L[k][q], L[k][q + 1]
            d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
            wall.quad(V(a, Y[k][q]), V(b, Y[k][q + 1]), V(b, Y[k + 1][q + 1]), V(a, Y[k + 1][q]), np.array([d[1], 0, -d[0]]),
                      [[s[q], code + 0.4], [s[q + 1], code + 0.4], [s[q + 1], code + 0.4 + Y[k + 1][q + 1] - Y[k][q + 1]], [s[q], code + 0.4 + Y[k + 1][q] - Y[k][q]]])
            if k < n - 1:
                tread.quad(V(a, Y[k + 1][q]), V(b, Y[k + 1][q + 1]), V(L[k + 1][q + 1], Y[k + 1][q + 1]), V(L[k + 1][q], Y[k + 1][q]), np.array([0, 1.0, 0]), [[0, 0]] * 4)
    return n


def stairs(line, t, tread, wall, rail, slope=None):
    """slope: the ground that the steps follow, where it isn't the one they stand on"""
    w = width(t)
    f = steep(line, w, slope or ground_y)
    if f is None:
        return 0
    s, p, left, y = f
    H = y[-1] - y[0]
    n = max(int(round(H / RISE)), 1)
    r = H / n
    at = np.array([0] + [int(np.argmax(y > y[0] + r * k + 1e-4)) for k in range(1, n)] + [len(s) - 1])       # sample where each riser stands
    colour = int(abs(p[0, 0] * 7 + p[0, 1] * 3)) % 3
    code = 16 * (1 + (1 if t.get("surface") in MADE else 0) + 8 * colour)
    P = lambda i, o, h: (p[i, 0] + left[i, 0] * o, h, p[i, 1] + left[i, 1] * o)  # noqa: E731
    bend = [i for i in range(1, len(s) - 1) if abs(left[i] @ left[i - 1]) < 1 - 1e-6]
    for k in range(n):
        a, b, h = at[k], at[k + 1], y[0] + r * (k + 1)
        fwd = np.array([left[a, 1], -left[a, 0]])
        l = m = h - r - 0.03
        if k == 0:                               # the lowest step reaches down to the ground in front of it, also where that falls to one side or ends at a wall
            o = np.linspace(-w / 2, w / 2, 7)
            low = np.array([ground_y(*(p[a] + left[a] * v - fwd * np.array([[-0.02], [0.02], [0.1], [0.25]])).T) for v in o])
            low = np.minimum(np.where(np.isfinite(low), low, np.inf).min(1) - 0.05, h - r - 0.03)
            line = low[0] + (low[-1] - low[0]) * np.linspace(0, 1, 7)
            l, m = np.maximum(line[[0, -1]] - max(float((line - low).max()), 0.0), h - r - 3.0)
        wall.quad(P(a, -w / 2, l), P(a, w / 2, m), P(a, w / 2, h), P(a, -w / 2, h), np.array([-fwd[0], 0, -fwd[1]]),
                  [[0, code + 0.4], [w, code + 0.4], [w, code + 0.4 + h - m], [0, code + 0.4 + h - l]])
        if b <= a:                               # the ground makes a jump here: one riser on the other
            continue
        cut = [a] + [i for i in bend[::3] if a < i < b] + [b]
        for i, j in zip(cut[:-1], cut[1:]):
            tread.quad(P(i, -w / 2, h), P(j, -w / 2, h), P(j, w / 2, h), P(i, w / 2, h), np.array([0, 1.0, 0]), [[0, 0]] * 4)
    # cheeks: a kerb on both sides that follows the noses of the steps
    nose = np.interp(s, s[at], np.r_[y[0] + r * np.arange(1, n + 1), y[0] + r * n]) + 0.10
    cut = sorted({*range(0, len(s) - 1, max(1, int(0.6 / STEP))), len(s) - 1})
    for side in (-1, 1):
        i0, i1 = side * w / 2, side * (w / 2 + CHEEK)
        low = np.min([ground_y(*(p + left * side * (w / 2 + CHEEK + o)).T) for o in (0.05, 0.35)], 0)
        low = minimum_filter1d(np.where(np.isfinite(low), low, np.inf), 2 * int(0.6 / STEP) + 1, mode="nearest") - 0.25      # a drop between two corners
        foot = np.maximum(np.minimum(nose - 0.9, low), nose - FOOT)
        for i, j in zip(cut[:-1], cut[1:]):
            out = np.array([left[i, 0], 0, left[i, 1]]) * side
            up = np.array([-(nose[j] - nose[i]) * (p[j, 0] - p[i, 0]), (s[j] - s[i]) ** 2, -(nose[j] - nose[i]) * (p[j, 1] - p[i, 1])])
            up /= np.linalg.norm(up)
            u0, u1 = s[i], s[j]
            wall.quad(P(i, i0, nose[i]), P(j, i0, nose[j]), P(j, i1, nose[j]), P(i, i1, nose[i]), up, [[u0, code + 8], [u1, code + 8], [u1, code + 8 + CHEEK], [u0, code + 8 + CHEEK]])
            wall.quad(P(i, i1, foot[i]), P(j, i1, foot[j]), P(j, i1, nose[j]), P(i, i1, nose[i]), out, [[u0, code], [u1, code], [u1, code + nose[j] - foot[j]], [u0, code + nose[i] - foot[i]]])
            wall.quad(P(i, i0, nose[i] - 0.35), P(j, i0, nose[j] - 0.35), P(j, i0, nose[j]), P(i, i0, nose[i]), -out, [[u0, code + 0.5], [u1, code + 0.5], [u1, code + 0.85], [u0, code + 0.85]])
        for i, sg in ((0, -1), (len(s) - 1, 1)):
            f2 = np.array([left[i, 1], 0, -left[i, 0]]) * sg
            wall.quad(P(i, i0, foot[i]), P(i, i1, foot[i]), P(i, i1, nose[i]), P(i, i0, nose[i]), f2, [[0, code], [CHEEK, code], [CHEEK, code + nose[i] - foot[i]], [0, code + nose[i] - foot[i]]])
    if t.get("surface") in MADE or H < 0.7:
        return n
    # a pipe rail on one side, on wide stairs in the middle, on the widest on both sides
    for o in ((-w / 2 - CHEEK / 2, w / 2 + CHEEK / 2) if w > 3 else (0.0,) if w > 2.4 else ((w / 2 + CHEEK / 2) * (1 if colour else -1),)):
        q, R = 0.022, 0.92
        for i, j in zip(cut[:-1], cut[1:]):
            A, B = np.array(P(i, o, nose[i] + R)), np.array(P(j, o, nose[j] + R))
            L, up = np.array([left[i, 0], 0, left[i, 1]]), np.array([0, 1.0, 0])
            for a, b in ((up, L), (L, -up), (-up, -L), (-L, up)):
                rail.quad(A + a * q + b * q, B + a * q + b * q, B + a * q - b * q, A + a * q - b * q, a, [[0, 0]] * 4)
        for i in range(0, len(s), max(1, int(1.6 / STEP))):
            A = np.array(P(i, o, nose[i] - 0.05 if abs(o) > 0.1 else y[i]))
            F, L = np.array([left[i, 1], 0, -left[i, 0]]), np.array([left[i, 0], 0, left[i, 1]])
            top = np.array([0, nose[i] + R - A[1], 0])
            for a, b in ((F, L), (L, F), (-F, L), (-L, F)):
                rail.quad(A + a * q - b * q, A + a * q + b * q, A + a * q + b * q + top, A + a * q - b * q + top, a, [[0, 0]] * 4)
    return n


def off_road(g, kind, drive):
    """The pieces of a line that aren't in a roadway. Streets that are stairs from end to end count as road on the map, but nobody drives there."""
    if not drive.query(g, predicate="intersects").size:
        return [g]
    n = max(int(g.length / 0.25), 2)
    s = np.linspace(0, g.length, n + 1)
    q = shapely.line_interpolate_point(g, s)
    x, z = shapely.get_coordinates(q).T
    k, i = np.floor(z - Z0).astype(int), np.floor(x - X0).astype(int)
    on = (kind[np.clip(k, 0, kind.shape[0] - 1), np.clip(i, 0, kind.shape[1] - 1)] == 1)
    near = np.zeros(len(s), bool)
    near[drive.query(q, predicate="intersects")[0]] = True
    free = np.r_[False, ~(on & near), False].astype(int)
    a, b = np.flatnonzero(np.diff(free) > 0), np.flatnonzero(np.diff(free) < 0) - 1
    return [substring(g, s[u], s[v]) for u, v in zip(a, b) if s[v] - s[u] > 1.2]


def lines():
    """[(line, tags)]: outdoors, on the ground, clear of houses and of the roadway."""
    kind = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    drive = shapely.STRtree([g.buffer(5.5) for g, t in load()[0] if t.get("highway", "").removesuffix("_link") in DRIVE and t.get("tunnel", "no") == "no"])
    core = shapely.box(*CORE)
    bl = [g for g, _ in buildings()]
    st = shapely.STRtree(bl)
    out = []
    for g, t in load()[0]:
        if t.get("highway") != "steps" or t.get("closed") or t.get("indoor") or t.get("layer", "0") != "0" or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" \
                or t.get("covered", "no") != "no" or g.length < 1.2 or not core.contains(g):
            continue
        if any(g.distance(shapely.Point(p)) < 3 for p in MODELS):
            continue
        near = [bl[i] for i in st.query(g.buffer(1.1), predicate="intersects")]
        if near and g.buffer(0.8).intersection(shapely.unary_union(near)).area > 0.12 * g.length * 1.6:
            continue
        out += [(q, t) for q in off_road(g.simplify(0.1), kind, drive)]
    return out


def ponds():
    """{tile: mesh}: a sheet of water in every pool, cut at the tiles' borders."""
    import triangle as trilib

    from ground_classes import pond

    out = {}
    core = shapely.box(*CORE)
    for g, t in load()[1]:
        if t.get("natural") != "water" or t.get("layer", "0") != "0" or t.get("level", "0") != "0" or g.area < 20 or not core.contains(g):
            continue
        y = pond(g)
        if y is None:
            continue
        x0, z0, x1, z1 = (int(v // TILE) for v in g.bounds)
        for i in range(x0, x1 + 1):
            for j in range(z0, z1 + 1):
                for p in shapely.get_parts(g.intersection(shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE))):
                    if p.geom_type != "Polygon" or p.area < 1:
                        continue
                    r = np.asarray(p.simplify(0.1).exterior.coords)[:-1] - [i * TILE, j * TILE]
                    n = len(r)
                    T = trilib.triangulate(dict(vertices=r, segments=np.column_stack([np.arange(n), (np.arange(n) + 1) % n])), "pa60")
                    v, f = T["vertices"], T["triangles"]
                    a = v[f]
                    u, w = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
                    turn = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0] < 0
                    f = np.where(turn[:, None], f[:, [0, 2, 1]], f)            # counter-clockwise in x, z faces up in this frame
                    out.setdefault((i, j), []).append(dict(name="pond", material="water", position=np.column_stack([v[:, 0], np.full(len(v), y + 0.12), v[:, 1]]),
                                                           normal=np.tile([0.0, 1, 0], (len(v), 1)), index=f))
    return out


def add(path, meshes, mine):
    if not path.exists():
        return
    old = [m | ({"normal": m["normal"][:, :3] / 127.0} if "normal" in m else {}) for m in sfm.read(path) if m["name"] not in mine]
    tmp = path.with_name("." + path.name + ".part")
    sfm.write(tmp, old + meshes)
    tmp.replace(path)


def main():
    tiles = defaultdict(lambda: (Bag(), Bag(), Bag(), Bag()))
    n, count, pools = 0, 0, ponds()
    W = pickle.load(open(WORK / "ground_wells.pkl", "rb"))
    wells, under = W["rails"], shapely.union_all(W["under"])
    for L, lo, hi in ground_sunk.flights():      # cut into pieces at the tiles' borders by the middle of each
        up = lo.mean() + (hi.mean() - lo.mean()) * np.arange(1, len(L)) / len(L)
        for q in range(len(lo) - 1):
            c = (L[0][q] + L[-1][q + 1]) / 2
            treads, _, wall, _ = tiles[int(c[0] // TILE), int(c[1] // TILE)]
            k = flight([v[q:q + 2] for v in L], lo[q:q + 2], hi[q:q + 2], up, treads, wall)
        n, count = n + 1, count + k
    for g, t in lines():
        c = g.interpolate(0.5, normalized=True)
        if under.contains(c) or ground_sunk.replaced(g):                    # they have their steps already (ground_wells.py, ground_sunk.py)
            continue
        own, slope = ground_sunk.stair(t.get("osm")), None
        if own is not None:
            g, (y0, y1) = own
            slope = lambda x, z, g=g, y0=y0, y1=y1: y0 + (y1 - y0) * shapely.line_locate_point(g, shapely.points(x, z), normalized=True)  # noqa: E731
        treads, dirt, wall, rail = tiles[int(c.x // TILE), int(c.y // TILE)]
        k = stairs(g, t, dirt if t.get("surface") in MADE else treads, wall, rail, slope)
        n, count = n + (k > 0), count + k
    for f in tile_file("").glob("*.sfm"):
        if f.name.endswith("_far.sfm") or f.name.startswith("."):
            continue
        i, j = (int(v) for v in f.stem.split("_"))
        org = (i * TILE, j * TILE)
        b = tiles.get((i, j))
        add(f, ([q.mesh("stairs", m, org) for q, m in zip(b[:3], ("path", "dirt", "structure")) if q.k] if b else []) + pools.get((i, j), []), {"stairs", "pond"})
        add(OUT / "markings" / f.name, ([b[3].mesh("stairs_rail", "rail", org)] if b and b[3].k else []) + wells.get((i, j), []), {"stairs_rail", "well_rail"})
    print(f"{n} public stairs with {count} steps; {sum(len(v) for v in pools.values())} sheets of water")


if __name__ == "__main__":
    main()
