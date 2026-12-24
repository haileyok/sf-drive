"""Car parks and the forecourts of filling stations.

The round laid every car park, and every yard that is mostly car park, as asphalt (pipeline/ground_mesh.py: a path of uv (1, direction + 4));
fine/squares.py names those triangles `lot asphalt`. On them, from the bays pipeline/lots_layout.py laid (round7 work/lots.json, where
STREETS' parked cars stand), each lot by its own draws:
  - the lines between the bays, 4 in wide, white or (a fifth of the lots) yellow: single, a hairpin (two lines 45 cm apart, joined round at
    the aisle's end) or with a tick across the head; on some lots a line along the heads as well
  - a number at the aisle's end of every bay on some lots (those let by the bay, most of them private)
  - arrows in the aisles on some lots: one way round (the aisles by turns), or two ways, one at each end of an aisle on its right side;
    and one at the way in
  - places for wheelchairs (one in 25, at least one) in the row nearest the way in: their lines blue, the wheelchair white on a blue
    square at the aisle's end, and an empty bay beside one the access aisle: blue lines across it at 45 degrees, NO PARKING at its end
  - wheel stops at the bays' heads on some lots: precast concrete 6 ft long, 12 cm high, chamfered, 50 cm off the head (the cars stop at
    them or a little before), on some lots painted yellow
The paint is thin (1.2 mm) on the lot's own triangles, its edges walls (fine/paint.py drape); col rg the way cars go over it, a its age.
A filling station's forecourt (OpenStreetMap's amenity=fuel, under the roof on posts that the round's houses put there, `shed`) is
concrete in slabs of 16 ft the roof's way, under the roof and 3 m round it; where no roof is found, the station's own outline if small.

  dress(meshes, origin, box) -> meshes     a tile's ground (positions + origin = world; box: the tile, world x0, z0, x1, z1): the forecourts
                                           cut out of the lots' asphalt, and the paint and the wheel stops added (same frame)
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import json
import pickle
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import shapely
import shapely.affinity

from tiles import R7, TILE
import paint

LOTS = R7 / "work/lots.json"
OSM = R7 / "work/ground_osm.pkl"
LINE = 0.05                 # m: half a line's width (4 in)
THIN = 0.0012               # m: a lot's paint over its asphalt
PIN = 0.225                 # m: half the gap of a hairpin
AISLE = 6.2                 # m: lots_layout.py's aisle
STOP_L, STOP_IN = 1.83, 0.5  # m: a wheel stop's length, its middle off the bay's head
# a wheel stop's profile across (m, from its middle) and up: a flat foot, chamfered shoulders, a narrow top
PROFILE = np.array([[-0.1, 0.0], [0.1, 0.0], [0.096, 0.065], [0.075, 0.105], [0.045, 0.12], [-0.045, 0.12], [-0.075, 0.105], [-0.096, 0.065]])
SINK = 0.012                # m: how far a wheel stop sits in the ground (where the ground falls away under it)
YELLOW = (214, 178, 62)     # fine/kerbs.py's yellow kerb
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"
SYMBOLS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
ON = ("lot asphalt", "lot", "forecourt")      # what the paint lies on, and paths ("path ...") inside the lots
SLABS = 4                   # the forecourt's size in the program's fields (ground_fields: 4 sixteen feet)


def _rnd(*key):
    return np.random.default_rng([int(k) % (2 ** 32) for k in key])


@lru_cache(None)
def _lots():
    """[(lot, bays (n, 7), plan box x0, z0, x1, z1)]"""
    out = []
    for lot in json.loads(LOTS.read_text()) if LOTS.exists() else []:
        B = np.array(lot["bays"], float)
        if len(B):
            out.append((lot, B, (*(B[:, :2].min(0) - 9), *(B[:, :2].max(0) + 9))))
    return out


@lru_cache(None)
def _glyphs(text, font=FONT):
    """The outline of `text` (shapely, metres for a font size of 1), its middle at x 0, its foot at y 0."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    g = shapely.Polygon()
    for ring in TextPath((0, 0), text, size=1.0, prop=FontProperties(fname=font)).to_polygons():
        if len(ring) >= 3:
            g = g.symmetric_difference(shapely.make_valid(shapely.Polygon(ring)))
    x0, y0, x1, _ = g.bounds
    return shapely.affinity.translate(g, -(x0 + x1) / 2, -y0)


def _place(g, o, x, y, high):
    """Outline g (from _glyphs, its height 1 at size 1 is the font's) scaled to `high` m and laid at plan point o, its x along x, its up y."""
    b = g.bounds
    s = high / max(b[3] - b[1], 1e-6)
    return shapely.affinity.affine_transform(g, [s * x[0], s * y[0], s * x[1], s * y[1], o[0], o[1]])


def _seg(a, b, half=LINE):
    return shapely.LineString([a, b]).buffer(half, cap_style="flat")


def _arrow(o, u, n, long=2.4):
    """A straight arrow at plan point o (its tail), pointing along u, n across."""
    q = [(-0.075, 0), (0.075, 0), (0.075, long * 0.62), (0.3, long * 0.62), (0.0, long), (-0.3, long * 0.62), (-0.075, long * 0.62)]
    return shapely.Polygon([o + n * a + u * b for a, b in q])


def bays(lot, B, rng, at):
    """The paint of one lot: ({material: [polygon]}, {material: way (radians) of each}, [(middle, f, r)] of its wheel stops, painted yellow).
    `at(points)`: the ground's height under plan points, nan off the lot."""
    c, h, w, ln, row, taken = B[:, :2], B[:, 2], B[:, 3], B[:, 4], B[:, 5].astype(int), B[:, 6]
    f = np.c_[np.sin(h), np.cos(h)]                  # towards the head (the nose of a car parked forwards)
    r = np.c_[np.cos(h), -np.sin(h)]                 # to the right of one who drives in
    way = np.arctan2(f[:, 1], f[:, 0])
    full = lot["full"]
    access = lot.get("access") or ""
    of = rng.random(12)
    ink = "paint_white" if of[0] < 0.8 else "paint_yellow"
    style = "single" if of[1] < 0.55 else "hairpin" if of[1] < 0.82 else "tee"
    heads = of[2] < 0.35
    numbered = len(B) > 9 and of[3] < {"private": 0.6, "": 0.35, "customers": 0.12}.get(access, 0.2)
    arrows = len(B) >= 16 and len(set(row)) >= 2 and of[4] < 0.45
    oneway = of[5] < 0.5
    stops = of[6] < 0.55
    yellow = of[7] < 0.3
    out, ways = {}, {}

    def put(mat, g, th):
        for p in shapely.get_parts(g):
            if p.geom_type == "Polygon" and p.area > 1e-4:
                out.setdefault(mat, []).append(p)
                ways.setdefault(mat, []).append(th)

    # places for wheelchairs: the row nearest the way in, the bays nearest it, each with an empty bay beside it for the access aisle
    gate = np.array(lot["gate"][:2]) if lot.get("gate") else c.mean(0)
    wheel, aisle = set(), set()
    if len(B) >= 8 and access != "private" and of[8] < 0.85:
        want = min(1 + len(B) // 25, 4)
        d = np.hypot(*(c - gate).T)
        best = row[int(np.argmin(d))]
        cand = [i for i in np.argsort(d) if row[i] == best] + [i for i in np.argsort(d) if row[i] != best]
        for i in cand:
            if len(wheel) >= want:
                break
            if i in aisle or i in wheel:
                continue
            nb = [k for k in np.flatnonzero((row == row[i]) & (np.hypot(*(c - c[i]).T) < w[i] * 1.2) & (np.arange(len(B)) != i))
                  if k not in wheel and k not in aisle and taken[k] >= full]
            wheel.add(int(i))
            if nb and len(aisle) < (want + 1) // 2 + 1:
                aisle.add(int(nb[0]))
    blue = wheel | aisle

    # the lines between the bays: each bay's two sides, neighbours sharing one
    seen = {}
    for i in range(len(B)):
        for s in (-1, 1):
            a = c[i] + r[i] * (s * w[i] / 2) - f[i] * (ln[i] / 2)
            b = c[i] + r[i] * (s * w[i] / 2) + f[i] * (ln[i] / 2)
            k = tuple(np.round((a + b) / 2 / 0.35).astype(int))
            if k in seen:
                seen[k][2].add(i)
            else:
                seen[k] = [a, b, {i}]
    for a, b, who in seen.values():
        i = min(who)
        mat = "paint_blue" if who & blue else ink
        u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        n = np.array([u[1], -u[0]])
        if style == "hairpin" and not (who & blue):
            arc = [a + PIN * (np.cos(t) * n - np.sin(t) * u) for t in np.linspace(0, np.pi, 9)]
            g = shapely.LineString([b + n * PIN, *arc, b - n * PIN]).buffer(LINE, cap_style="flat", join_style="round")
        else:
            g = _seg(a, b)
            if style == "tee":
                g = g.union(_seg(b - n * 0.3, b + n * 0.3))
        put(mat, g, way[i])
    if heads:
        g = shapely.union_all([_seg(c[i] + f[i] * ln[i] / 2 - r[i] * w[i] / 2, c[i] + f[i] * ln[i] / 2 + r[i] * w[i] / 2) for i in range(len(B))])
        put(ink, g, float(np.median(way)))

    for i in range(len(B)):
        tail = c[i] - f[i] * (ln[i] / 2)
        if i in wheel:
            # the wheelchair, white on a blue square, at the aisle's end
            o = tail + f[i] * 0.85
            sq = shapely.Polygon([o + r[i] * x + f[i] * y for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])
            man = _place(_glyphs("\u267f", SYMBOLS), o - f[i] * 0.38, r[i], f[i], 0.76)
            put("paint_blue", sq.difference(man.buffer(0.04)), way[i])
            put("paint_white", man.intersection(sq), way[i])
        elif i in aisle:
            # the access aisle: its outline and lines across it at 45 degrees, NO PARKING at the aisle's end
            box = shapely.Polygon([c[i] + r[i] * x + f[i] * y for x, y in ((-w[i] / 2, -ln[i] / 2), (w[i] / 2, -ln[i] / 2), (w[i] / 2, ln[i] / 2), (-w[i] / 2, ln[i] / 2))])
            inner = box.buffer(-0.12, join_style="mitre")
            st = [_seg(c[i] + (r[i] + f[i]) * (t - 4) + (r[i] - f[i]) * 4, c[i] + (r[i] + f[i]) * (t - 4) - (r[i] - f[i]) * 4) for t in np.arange(0.0, 8.0, 0.55)]
            words = shapely.union_all([_place(_glyphs("NO"), tail + f[i] * 1.1, r[i], f[i], 0.3), _place(_glyphs("PARKING"), tail + f[i] * 0.45, r[i], f[i], 0.3)])
            hatch = shapely.union_all(st).intersection(inner.buffer(-0.02)).difference(words.envelope.buffer(0.12))
            put("paint_blue", hatch, way[i])
            put("paint_blue", words.intersection(inner), way[i])
    if numbered:
        # numbered along each row from the way in, rows one after the other
        order = np.lexsort(((c * r).sum(1).round(1), row))
        first = 1 + 100 * int(of[9] * 3)
        for q, i in enumerate(order):
            if i in blue:
                continue
            o = c[i] - f[i] * (ln[i] / 2 - 0.38)
            put(ink, _place(_glyphs(str(first + q)), o, r[i], f[i], 0.4), way[i])

    if arrows:
        # the aisles: along each row, behind the bays; two rows that face each other share theirs
        runs = []
        for k in sorted(set(row)):
            m = np.flatnonzero(row == k)
            fk, rk = f[m[0]], r[m[0]]
            s = (c[m] * rk).sum(1)
            mid = c[m].mean(0) - fk * (np.median(ln[m]) / 2 + AISLE / 2)
            a = mid + rk * (s.min() - (c[m].mean(0) * rk).sum())
            b = mid + rk * (s.max() - (c[m].mean(0) * rk).sum())
            if np.hypot(*(b - a)) < 12:
                continue
            if any(np.hypot(*((a + b) / 2 - (p + q) / 2)) < 2.5 and abs(np.dot(rk, (q - p) / np.hypot(*(q - p)))) > 0.95 for p, q in runs):
                continue
            runs.append((a, b))
        for n_, (a, b) in enumerate(runs):
            u = (b - a) / np.hypot(*(b - a))
            if oneway:
                u = u if n_ % 2 == 0 else -u
                lo, hi = (a, b) if n_ % 2 == 0 else (b, a)
                L = np.hypot(*(hi - lo))
                for t in np.arange(4.0, L - 4.0, 20.0):
                    o = lo + u * t
                    put(ink, _arrow(o, u, np.array([u[1], -u[0]])), float(np.arctan2(u[1], u[0])))
            else:
                for e, v in ((a, u), (b, -u)):
                    n = np.array([v[1], -v[0]])
                    put(ink, _arrow(e + v * 3.0 + n * 1.5, v, n), float(np.arctan2(v[1], v[0])))
    if lot.get("gate") and len(B) > 11 and of[10] < 0.6:
        g = np.array(lot["gate"], float)
        v = g[2:] / max(np.hypot(*g[2:]), 1e-9)
        put(ink, _arrow(g[:2] + v * 2.2, v, np.array([v[1], -v[0]])), float(np.arctan2(v[1], v[0])))

    # keep only what lies wholly on the lot: no arrow half in a bed
    for mat in list(out):
        keep = []
        for p, th in zip(out[mat], ways[mat]):
            q = np.asarray(p.exterior.coords)[::max(1, len(p.exterior.coords) // 12)]
            if np.isfinite(at(q)).all():
                keep.append((p, th))
        out[mat], ways[mat] = [p for p, _ in keep], [t for _, t in keep]
    st = [(c[i] + f[i] * (ln[i] / 2 - STOP_IN), f[i], r[i]) for i in range(len(B)) if stops and i not in aisle]
    return out, ways, st, yellow


def solids(S, at):
    """Wheel stops [(middle, f, r)] on the ground at(points) -> (V, N, F), flat faces, wound as the ground is; the ones the ground doesn't
    carry from end to end are left out."""
    Vs, Ns, Fs, n = [], [], [], 0
    m = len(PROFILE)
    for o, f, r in S:
        ends = np.array([o + r * s * STOP_L / 2 + f * t for s in (-1, 1) for t in (-0.1, 0.1)])
        y = at(ends)
        if not np.isfinite(y).all():
            continue
        y0, y1 = y[:2].min() - SINK, y[2:].min() - SINK
        A, B = (np.array([[q[0], yy + p[1], q[1]] for p in PROFILE for q in [o + r * s * STOP_L / 2 + f * p[0]]]) for s, yy in ((-1, y0), (1, y1)))
        quads = [np.array([A[k], A[(k + 1) % m], B[(k + 1) % m], B[k]]) for k in range(1, m)]     # not the foot (k = 0)
        V, F = [], []
        for q in quads:
            F += [[len(V), len(V) + 1, len(V) + 2], [len(V), len(V) + 2, len(V) + 3]]
            V += list(q)
        for cap in (A, B):
            k0 = len(V)
            V += list(cap)
            F += [[k0, k0 + k, k0 + k + 1] for k in range(1, m - 1)]
        V, F = np.array(V), np.array(F)
        mid = np.array([o[0], (y0 + y1) / 2 + 0.05, o[1]])
        nf = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-12)
        out_ = np.einsum("ij,ij->i", nf, V[F].mean(1) - mid) > 0
        nf[~out_] *= -1
        # wound as the ground is (clockwise from above, decks.py): the cross product against the outward normal
        F = np.where((np.einsum("ij,ij->i", np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), nf) > 0)[:, None], F[:, ::-1], F)
        # flat faces: every triangle its own corners
        Vs.append(V[F].reshape(-1, 3)); Ns.append(np.repeat(nf, 3, axis=0)); Fs.append(np.arange(len(F) * 3).reshape(-1, 3) + n)
        n += len(F) * 3
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs)


@lru_cache(None)
def _stations():
    """[(forecourt polygon, its slabs' direction)] of the filling stations (world)."""
    _, areas = pickle.load(open(OSM, "rb"))
    out = []
    for g, t in areas:
        if t.get("amenity") != "fuel" or g.area < 40:
            continue
        g = shapely.make_valid(g)
        x0, z0, x1, z1 = g.bounds
        roofs = []
        for a in range(int(x0 // TILE) - 1, int(x1 // TILE) + 2):
            for b in range(int(z0 // TILE) - 1, int(z1 // TILE) + 2):
                f = R7 / "data/buildings" / f"{a}_{b}.json"
                if not f.exists():
                    continue
                for h in json.loads(f.read_text())["buildings"]:
                    if h["use"] != "shed":
                        continue
                    for p in h["parts"]:
                        q = shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + [a * TILE, b * TILE]).buffer(0)
                        if q.intersection(g).area >= 30:
                            roofs.append(q)
        if roofs:
            roof = shapely.union_all(roofs)
            pad = roof.buffer(3.0, join_style="mitre").intersection(g.buffer(4.0, join_style="mitre"))
        elif g.area < 1500:
            roof, pad = g, g
        else:
            continue
        e = np.diff(np.asarray(roof.minimum_rotated_rectangle.exterior.coords)[:3], axis=0)
        a = float(np.mod(np.arctan2(*e[int(np.argmax(np.hypot(*e.T)))][::-1]), np.pi / 2))
        out.append((pad, a))
    return out


def dress(ms, origin=(0.0, 0.0, 0.0), box=None):
    origin = np.asarray(origin, float)
    off = (origin[0], origin[2])
    if box is None:
        P = np.concatenate([np.asarray(m["position"], float) for m in ms]) + origin
        box = (P[:, 0].min(), P[:, 2].min(), P[:, 0].max(), P[:, 2].max())
    bx = shapely.box(*box)
    # the forecourts: cut out of the lots' asphalt, concrete in fields
    pads = [(p.intersection(bx), a) for p, a in _stations() if p.intersects(bx)]
    if pads:
        import cutout
        lots = [m for m in ms if m["name"] == "lot asphalt"]
        rest = [m for m in ms if m["name"] != "lot asphalt"]
        court = []
        for pad, a in pads:
            if pad.is_empty or not lots:
                continue
            inside, _ = cutout.cut(lots, bx.buffer(1.0).difference(pad), off)
            lots, _ = cutout.cut(lots, pad, off)
            for m in inside:
                if len(m["index"]):
                    court.append(dict(m, name="forecourt", material="forecourt", uv=np.tile(np.float32([0.0, a + 4.0 * SLABS]), (len(m["position"]), 1))))
        ms = rest + [m for m in lots if len(m["index"])] + court
    on = [m for m in ms if (m["name"] in ON or m["name"].startswith("path ")) and len(m["index"])]
    if not on:
        return ms
    ground = paint.Road([SimpleNamespace(V=np.asarray(m["position"], float) + origin, F=np.asarray(m["index"], np.int64).reshape(-1, 3)) for m in on])

    def at(Q):
        Q = np.asarray(Q, float).reshape(-1, 2)
        y = np.full(len(Q), np.nan)
        pi, ti = ground.tree.query(shapely.points(Q), predicate="intersects")
        for i, t in zip(pi, ti):
            v = ground.y(t, Q[i:i + 1])[0]
            y[i] = v if np.isnan(y[i]) else max(y[i], v)
        return y

    shapes, S = {}, {False: [], True: []}
    for lot, B, lb in _lots():
        if lb[2] < box[0] or lb[0] > box[2] or lb[3] < box[1] or lb[1] > box[3]:
            continue
        rng = _rnd(int(lot["osm"]), int(lot["part"]), 77)
        age = 0.03 + 0.27 * rng.random() ** 0.7
        out, ways, st, yellow = bays(lot, B, rng, at)
        for mat, P in out.items():
            for p, th in zip(P, ways[mat]):
                if p.intersects(bx):
                    shapes.setdefault(mat, []).append((p, th, age))
        S[yellow] += [s for s in st if box[0] <= s[0][0] < box[2] and box[1] <= s[0][1] < box[3]]
    new = []
    for mat, P in shapes.items():
        Vs, Ns, Fs, Cs, n = [], [], [], [], 0
        for p, th, age in P:
            v, nn, fc = paint.drape(ground, p, THIN)
            col = np.round([127.5 + 127 * np.cos(2 * th), 127.5 + 127 * np.sin(2 * th), 255, 255 * age]).astype(np.uint8)
            Vs += v; Ns += nn; Fs += [q + n for q in fc]; Cs += [np.tile(col, (len(q), 1)) for q in v]
            n += sum(len(q) for q in v)
        if Vs:
            new.append(dict(name="lot lines", material=mat, position=np.concatenate(Vs) - origin, normal=np.concatenate(Ns),
                            index=np.concatenate(Fs), color=np.concatenate(Cs)))
    for yellow, st in S.items():
        d = solids(st, at)
        if d is not None:
            V, N, F = d
            col = np.tile(np.array([*YELLOW, 255] if yellow else [255, 255, 255, 0], np.uint8), (len(V), 1))
            new.append(dict(name="wheel stop", material="kerb", position=V - origin, normal=N, index=F, color=col))
    return ms + new
