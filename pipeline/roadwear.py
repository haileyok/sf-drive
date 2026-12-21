"""How streets wear: age of the asphalt, tar seams and open cracks, utility patches, tracks and oil per lane, soil beds round trees.

  python roadwear.py [--near x,z,r]      # needs the streets' data and GROUND's tiles; run again when the roads change
  python roadwear.py --streets           # tracks, cracks and patches of the streets alone, into the files that are there
  python roadwear.py --bays --beds --map # any of these alone, into the files that are there: the lines and the oil of the car parks (WORK/lots.json,
                                         # lots_layout.py); the soil round the trees (props/); roadmap.png (kerb colours by props/, distance to houses)

Writes public/data/wear/{tile}.sfm with the materials
  patch  uv = metres along and across, + 64 * tone (0..7) on v
  tar    uv = metres along, -1..1 across; + 4 on v for an open crack, + 8 for a patch where the road has gone to pieces, + 12 + 4 * tone for the
         joint of a patch (which lies on the side of positive v), + 44 + 4 * tone for a sealed crack that runs over a patch. The strips are wider than
         what is drawn on them (tarSurf in groundMaterial.ts): the ragged line is the shader's, the strip only gives the way it takes
  bed    uv = -1..1 inside the bed, up to 1.18 for its edge; + 4 * (edge + 5 * fill) on v; edge: none, concrete, brick, timber, steel;
         fill: soil, mulch, gravel, a grate of iron over it
  wear   multiplies what is under it: uv = metres from the middle of the lane (+ 16 for parking), metres along;
         color = age, how close to a stop line, seed, fade at the ends
  paint_white, paint_yellow   lines and numbers of the bays; uv.x = 1: on the asphalt of a car park, not of a street
and public/data/roadmap.png (2 m grid over the core, row 0 = south, RGBA):
  R  distance to the kerb, positive on the road: (R - 128) * 5 cm;  G  distance to the nearest building, 5 cm steps
  B  age of the asphalt, 0 fresh .. 1 worn out;                     A  255 - 8 n, n = colour of the kerb (KERB) + 8 where the gutter is concrete
     more than 1.5 m off the road: 0 paving and lawns, DRY grass nobody waters, 1 bare soil; lawn.ts mixes grass and soil by it
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.spatial import cKDTree

import ground_plazas
import sfm
from common import CORE, OUT, TILE, WORK, tile_id, tiles
from drape import drape
from heightfield import H
from streets_base import base, layer, log, masks, rnd, xz
from streets_cross import Aerial
from streets_data import right_of, unit

LIFT = {"patch": .008, "tar": .012, "wear": .014, "bed": .004}      # paint lies at 3 to 5 mm, rails at 6: a trench has cut the paint away
DRY = .25
NEAR = None


# ---------------------------------------------------------------- exact heights of GROUND's meshes

@lru_cache(maxsize=400)
def _faces(i, j):
    """Triangles of the road and of the sidewalk in one tile: (tree, corners (n, 3, 3), is sidewalk)."""
    T, W = [], []
    f = OUT / "ground" / f"{tile_id(i, j)}.sfm"
    for m in (sfm.read(f) if f.exists() else []):
        if m["material"] in ("asphalt", "sidewalk", "sidewalk_brick") or m["name"] == "path" and (m["uv"][:, 0] > 5.5).any():
            ix = np.asarray(m["index"]).reshape(-1, 3)
            if m["name"] == "path":                                  # squares (ground_plazas.py)
                ix = ix[m["uv"][ix[:, 0], 0] > 5.5]
            t = np.asarray(m["position"], float)[ix]
            T.append(t + [i * TILE, 0, j * TILE])
            W.append(np.full(len(t), m["material"] != "asphalt"))
    if not T:
        return None
    T, W = np.concatenate(T), np.concatenate(W)
    return shapely.STRtree(shapely.polygons(T[:, [0, 1, 2, 0]][:, :, [0, 2]])), T, W


def surface(p, walk: bool):
    """Heights and normals of the road (or sidewalk) mesh at points; NaN where there is none. Where one lies above another it is the one that the
    streets of the map run on, as in drape.py: everything here belongs to them, nothing to a bridge."""
    p = np.asarray(p, float).reshape(-1, 2)
    y, n, off = np.full(len(p), np.nan), np.zeros((len(p), 3)), np.full(len(p), np.inf)
    level = H.sample(p[:, 0], p[:, 1])
    ij = np.floor(p / TILE).astype(int)
    for i, j in np.unique(ij, axis=0):
        q = _faces(int(i), int(j))
        if q is None:
            continue
        tree, T, W = q
        at = np.where((ij == (i, j)).all(1))[0]
        a, b = tree.query(shapely.points(p[at]), predicate="intersects")
        ok = W[b] == walk
        a, b = at[a[ok]], b[ok]
        t = T[b]
        nn = np.cross(t[:, 2] - t[:, 0], t[:, 1] - t[:, 0])
        nn *= np.where(nn[:, 1] < 0, -1, 1)[:, None]
        good = nn[:, 1] > 1e-7
        a, t, nn = a[good], t[good], nn[good]
        # inside its corners' heights: the plane of a sliver on edge says anything
        h = np.clip(t[:, 0, 1] - ((p[a, 0] - t[:, 0, 0]) * nn[:, 0] + (p[a, 1] - t[:, 0, 2]) * nn[:, 2]) / nn[:, 1], t[:, :, 1].min(1), t[:, :, 1].max(1))
        d = np.abs(h - level[a])
        o = np.argsort(-d, kind="stable")                            # the nearest one is written last
        a, h, nn, d = a[o], h[o], nn[o], d[o]
        y[a], n[a], off[a] = h, unit(nn), d
    y[off > 4] = np.nan
    return y, n


def even(q):
    """Which triangles (n, 3, 3) lie like a street: none climbs by half of its length. The others hang between two levels."""
    d = q[:, [1, 2, 0]] - q
    return np.ptp(q[:, :, 1], axis=1) < .06 + .5 * np.hypot(d[:, :, 0], d[:, :, 2]).max(1)


# ---------------------------------------------------------------- age

def ages(g) -> dict:
    """edge id -> 0 (just paved) .. 1 (worn out), from how pale the asphalt is in the aerial photo, shadows left out."""
    im, raw = Aerial(), {}
    for e in g.edges:
        L = e.line.len
        if e.level != 0 or not e.onroad or L < 12 or e.width < 4:
            continue
        a, b = (e.trim[0], L - e.trim[1]) if L - sum(e.trim) > 8 else (L * .2, L * .8)
        s, o = np.arange(a, b, .8), np.linspace(-.32, .32, 9) * e.width + e.shift
        S, O = np.meshgrid(s, o)
        c = im.rgb(*e.at(S.ravel(), O.ravel()).T)
        c = c[~np.isnan(c[:, 0])]
        if len(c) < 40:
            continue
        lin = (c / 255) ** 2.2
        lum, blue = lin @ [.3, .6, .1], c[:, 2] / np.maximum(c[:, 0], 1)
        lit = (lum > .035) & (blue < 1.12)
        if lit.mean() > .2:
            raw[e.id] = float(np.median(lum[lit]))
    lo, hi = np.percentile(list(raw.values()), [6, 94])
    log("asphalt: linear brightness from the air, 6th and 94th percentile", round(lo, 3), round(hi, 3), "blocks", len(raw), "of", len(g.edges))
    return {e.id: float(np.clip((raw[e.id] - lo) / (hi - lo), 0, 1)) if e.id in raw else .25 + .6 * rnd("age", e.id) for e in g.edges}


KERB = dict(bare=0, red=1, yellow=2, white=3, green=4, blue=5)


def kerb_paint(c):
    """Number in KERB for the points c, all along the kerbs: red at hydrants, bus stops, some corners and beside drives; the meters' colours; white
    in front of hotels, schools and churches."""
    rows, spots = defaultdict(list), []                              # spots: x, z, reach, colour; the last one wins
    for i, j in tiles():
        f = OUT / "props" / f"{tile_id(i, j)}.json"
        for kind, q in (json.loads(f.read_text()).items() if f.exists() else ()):
            if kind in ("hydrant", "hydrant_awss", "bus_stop_pole"):
                rows[kind] += [(r[0] + i * TILE, r[2] + j * TILE) for r in q]
        f = OUT / "buildings" / f"{tile_id(i, j)}.json"
        for b in json.loads(f.read_text())["buildings"] if f.exists() else ():
            if b["use"] in ("hotel", "school", "church", "hospital") and rnd("load", b["id"]) < .6:
                r = np.array(b["parts"][0]["ring"]).reshape(-1, 2)
                e = [k for k, q in enumerate(b["parts"][0]["edges"]) if q["k"] == "street"]
                if e:
                    k = max(e, key=lambda k: np.hypot(*(r[(k + 1) % len(r)] - r[k])))
                    m = (r[k] + r[(k + 1) % len(r)]) / 2 + [i * TILE, j * TILE]
                    n = right_of(unit((r[(k + 1) % len(r)] - r[k])[None]))[0]
                    d = b["parts"][0]["edges"][k].get("d")
                    if d is not None and d < 12:
                        spots.append((*(m + n * d), 5.0, "white"))
    cap = dict(Yellow="yellow", Red="yellow", Green="green", Blue="blue", White="white")
    for r, p in zip(layer("meters"), xz(layer("meters"))):
        if r["cap_color"] in cap and r["on_offstreet_type"] == "ON" and r["active_meter_flag"] in ("M", "P", "T"):
            spots.append((*p, 3.2, cap[r["cap_color"]]))
    R = pickle.load(open(WORK / "ground_ramps.pkl", "rb"))["ramps"]
    for r in R:
        h = rnd("red", *np.round(r["p"], 1))
        t = np.array([r["n"][1], -r["n"][0]])
        if r.get("drive"):
            if h < .3:
                spots += [(*(r["p"] + t * s * (r["w"] / 2 + r["F"] + .7)), 1.1, "red") for s in (-1, 1)]
        elif h < .38:
            spots.append((*r["p"], 4.5, "red"))
    spots += [(*p, 2.3, "red") for k in ("hydrant", "hydrant_awss") for p in rows[k]]
    spots += [(*p, 11.0, "red") for p in rows["bus_stop_pole"] if rnd("bus", *np.round(p, 1)) < .7]
    out, tree = np.zeros(len(c), int), cKDTree(c)
    for x, z, r, col in spots:
        # reach is measured from the point of the kerb that is nearest, along one side of the street only
        d, k = tree.query([x, z])
        if d < 4:
            q = c[k]
            out[[i for i in tree.query_ball_point(q, r)]] = KERB[col]
    log("kerbs painted:", {k: round(float((out == v).mean()), 3) for k, v in KERB.items()})
    return out


def open_ground():
    """How bare the ground is on the 2 m grid, soft over some 3 m."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from scipy.ndimage import gaussian_filter, maximum_filter

    x0, z0, x1, z1 = CORE
    S, n = pickle.load(open(WORK / "surfaces.pkl", "rb")), (int(z1 - z0) * 2, int(x1 - x0) * 2)
    rows = [(f[2], c) for f in S["faces"] for c in [dict(grass=1, meadow=2, ivy=2, weeds=2, dirt=3, rock=3).get(f[3])] if c]
    k = rasterize(rows, n, transform=Affine(.5, 0, x0, 0, .5, z0), dtype=np.uint8)
    soil = gaussian_filter((k == 3).astype(np.float32), 3.2)
    soil = soil / np.maximum(maximum_filter(soil, 9), .4)              # a narrow trail is as bare in its middle as a wide place
    wild = gaussian_filter((k == 2).astype(np.float32), 4.0)
    b = np.maximum(DRY + (1 - DRY) * soil, 0) * np.clip((soil + wild) / .3, 0, 1)
    half = lambda a: a.reshape(n[0] // 4, 4, n[1] // 4, 4).mean((1, 3))  # noqa: E731
    return half(b)


def roadmap(g, age):
    x0, z0, x1, z1 = CORE
    n = [int((x1 - x0) / 2), int((z1 - z0) / 2)]
    X, Z = np.meshgrid(x0 + (np.arange(n[0]) + .5) * 2, z0 + (np.arange(n[1]) + .5) * 2)
    x, z, m = X.ravel(), Z.ravel(), masks()
    P, A, C = [], [], []
    for e in g.edges:
        if e.level == 0:
            p = e.at(np.arange(.5, max(e.line.len, 1), 2.0), e.shift)
            P.append(p)
            A.append(np.full(len(p), age[e.id]))
            C.append(np.full(len(p), rnd("gutter", e.name, round(e.line.p[0][0] / 400), round(e.line.p[0][1] / 400)) < .6))
    c = np.c_[x, z]
    near = cKDTree(np.concatenate(P)).query(c, workers=8)[1]
    # paint: from points along the kerbs to the cells around them
    seg = np.asarray(pickle.load(open(WORK / "surfaces.pkl", "rb"))["kerbs"][0], float)
    n_ = np.maximum(np.ceil(np.hypot(*(seg[:, 2:] - seg[:, :2]).T)).astype(int), 1)
    t = (np.arange(n_.sum()) - np.repeat(np.cumsum(n_) - n_, n_) + .5) / np.repeat(n_, n_)
    k = np.repeat(seg[:, :2], n_, 0) + np.repeat(seg[:, 2:] - seg[:, :2], n_, 0) * t[:, None]
    col = kerb_paint(k)
    dk, ik = cKDTree(k).query(c, distance_upper_bound=3.0, workers=8)
    code = np.where(np.isfinite(dk), col[np.minimum(ik, len(k) - 1)], 0) + 8 * np.concatenate(C)[near]
    out = np.stack([128 + m.curb(x, z) / .05, m.bd[m.ij(x, z)] / .05, np.concatenate(A)[near] * 255, 255 - 8 * code], -1)
    out[:, 2] = np.where(out[:, 0] < 128 - 1.5 / .05, open_ground().ravel() * 255, out[:, 2])
    f = OUT / "roadmap.tmp.png"
    Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(n[1], n[0], 4), "RGBA").save(f)
    f.replace(OUT / "roadmap.png")


# ---------------------------------------------------------------- shapes

def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Sheet:
    """Collects strips of quads; heights come from the road at the end, for all at once."""

    def __init__(self):
        self.parts = defaultdict(list)

    def strip(self, mat, left, right, uv_l, uv_r, col=None):
        n = len(left)
        if n < 2:
            return
        p = np.empty((2 * n, 2))
        p[0::2], p[1::2] = left, right
        uv = np.empty((2 * n, 2))
        uv[0::2], uv[1::2] = uv_l, uv_r
        a = np.arange(n - 1) * 2
        idx = np.concatenate([np.c_[a, a + 2, a + 3], np.c_[a, a + 3, a + 1]])
        self.parts[mat].append((p, uv, None if col is None else np.repeat(col, 2, 0), idx))

    def tiles(self):
        out = defaultdict(list)
        m = masks()
        for mat, parts in self.parts.items():
            at = np.cumsum([0] + [len(q[0]) for q in parts])
            p, uv = (np.concatenate([q[k] for q in parts]) for k in (0, 1))
            col = np.concatenate([q[2] for q in parts]) if parts[0][2] is not None else None
            idx = np.concatenate([q[3] + a for q, a in zip(parts, at)])
            y, nrm = surface(p, False)
            ok = ~np.isnan(y) & (m.curb(p[:, 0], p[:, 1]) > (.02 if mat != "wear" else -.2))
            idx = idx[ok[idx].all(1)]
            on = even(np.c_[p[:, 0], y, p[:, 1]][idx])
            if not on.all():
                log(mat, int((~on).sum()), "triangles between two levels left out")
            idx = idx[on]
            t = p[idx]
            flip = cross2(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) < 0
            idx[flip] = idx[flip][:, ::-1]                           # counter-clockwise from above
            key = np.floor(p[idx].mean(1) / TILE).astype(int)
            o = np.lexsort((key[:, 1], key[:, 0]))
            idx, key = idx[o], key[o]
            cut = np.r_[0, np.where((np.diff(key, axis=0) != 0).any(1))[0] + 1, len(idx)]
            for a, b in zip(cut[:-1], cut[1:]):
                if a == b:
                    continue
                i, j = key[a]
                v, inv = np.unique(idx[a:b], return_inverse=True)
                q = {"name": mat, "material": mat, "position": np.c_[p[v, 0] - i * TILE, y[v] + LIFT[mat], p[v, 1] - j * TILE],
                     "normal": nrm[v], "uv": uv[v], "index": inv.reshape(-1, 3)}
                if col is not None:
                    q["color"] = col[v]
                out[int(i), int(j)].append(q)
            log(mat, len(idx), "triangles")
        return out


SEALED, OPEN, CRAZED, JOINT, OVER = 0.0, 4.0, 8.0, 12.0, 44.0


class Cuts:
    """The patches of one street, as rectangles (from, to along it, from, to across it): whoever digs later cuts away what was there."""

    def __init__(self, skew, rail=None):
        self.skew, self.all = skew, []                               # cut with a saw, so straight, but never quite square to the street
        self.rail = rail                                             # the slab under tram and cable tracks: nobody digs there and no crack crosses it

    def free(self, e, s0, s1, o0, o1):
        if self.rail is None:
            return True
        s, o = np.array([s0, s1, s1, s0]), np.array([o0, o0, o1, o1])
        return not self.rail.intersects(shapely.Polygon(e.at(s + self.skew * o, o)))

    def add(self, s0, s1, o0, o1, tone, glued, cracked):
        self.all.append((s0, s1, o0, o1, tone, glued, cracked))

    def rest(self, k):
        """What the later ones have left of number k."""
        out = [self.all[k][:4]]
        for a, b, c, d, *_ in self.all[k + 1:]:
            new = []
            for s0, s1, o0, o1 in out:
                if a >= s1 or b <= s0 or c >= o1 or d <= o0:
                    new.append((s0, s1, o0, o1))
                    continue
                new += [q for q in ((s0, min(a, s1), o0, o1), (max(b, s0), s1, o0, o1), (max(a, s0), min(b, s1), o0, min(c, o1)),
                                    (max(a, s0), min(b, s1), max(d, o0), o1)) if q[1] - q[0] > .02 and q[3] - q[2] > .02]
            out = new
        return out

    def top(self, q, start=0):
        """Which patch lies uppermost at these points, both (along, across); -1: none."""
        out = np.full(len(q), -1)
        s = q[:, 0] - self.skew * q[:, 1]
        for k in range(start, len(self.all)):
            a, b, c, d = self.all[k][:4]
            out[(s > a) & (s < b) & (q[:, 1] > c) & (q[:, 1] < d)] = k
        return out


NONE = Cuts(0.0)


@lru_cache(1)
def tracks():
    from streets_data import osm

    out = [shapely.LineString(w["p"]).buffer(1.05, cap_style="flat") for w in osm()["rail"] if len(w["p"]) > 1 and w["t"]["railway"] != "rail" and
           w["t"].get("tunnel") in (None, "no") and w["t"].get("bridge") != "yes" and not str(w["t"].get("layer", "0")).startswith("-")]
    return shapely.STRtree(out)


def tracks_on(e):
    """The slabs of the tracks that lie in this street, None if there are none."""
    way = shapely.LineString(e.at(np.linspace(0, e.line.len, max(2, int(e.line.len / 3) + 1)), 0 * np.linspace(0, 1, max(2, int(e.line.len / 3) + 1)) + e.shift))
    q = tracks().query(way.buffer(e.width / 2 + 1), predicate="intersects")
    if not len(q):
        return None
    g = shapely.union_all(tracks().geometries[q])
    shapely.prepare(g)
    return g


def bend(rng, a, b, wander, every):
    """A way from a to b, both (along, across) an edge: every few metres it leaves the straight line, with round bends between. Points 5 cm apart."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    n = max(3, int(round(L / every)) + 1)
    t = np.linspace(0, 1, n)
    t[1:-1] += rng.uniform(-.32, .32, n - 2) / (n - 1)
    off = rng.normal(0, wander, n)
    off[[0, -1]] = 0
    d = (b - a) / max(L, 1e-6)
    u = np.linspace(0, 1, max(3, int(L / .05) + 1))
    o = make_interp_spline(t, off, k=min(3, n - 1))(u)
    return a + (b - a) * u[:, None] + np.array([-d[1], d[0]]) * o[:, None]


def stray(rng, a, head, L, curl):
    """A way that starts at a with this heading and turns softly, now left, now right."""
    n = max(3, int(L / .05) + 1)
    k = max(2, int(L / .7) + 2)
    turn = make_interp_spline(np.linspace(0, 1, k), np.cumsum(rng.normal(0, curl, k)), k=min(3, k - 1))(np.linspace(0, 1, n))
    h = head + turn - turn[0]
    return np.asarray(a, float) + np.r_[[[0.0, 0.0]], np.cumsum(np.c_[np.cos(h), np.sin(h)][:-1] * L / (n - 1), axis=0)]


def lay(S, rng, e, way, half, kind, ends=(.5, .5), cuts=NONE, own=None):
    """A strip along a way, half as wide as `half` says in metres (at 0 .. 1 of its length); it thins out towards its ends over `ends` metres (0: cut off).
    New patches cut it away. `own`: the number of the patch whose joint it is."""
    way = way[(way[:, 0] > 0) & (way[:, 0] < e.line.len)]
    if len(way) < 3:
        return
    c = e.at(way[:, 0], way[:, 1])
    a = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    if a[-1] < .15:
        return
    # as few points as the bends allow, though never more than 80 cm apart: the road isn't flat either
    keep = np.isin(shapely.points(c), shapely.points(shapely.get_coordinates(shapely.simplify(shapely.linestrings(c), .004))))
    keep |= np.r_[True, np.floor(a[1:] / .8) != np.floor(a[:-1] / .8)]
    keep[-1] = True
    for i, z in enumerate(ends):                                        # the thin end needs a point where it begins
        if z:
            keep[int(np.argmin(np.abs(a - (z if i == 0 else a[-1] - z))))] = True
    r = right_of(unit(np.gradient(c, axis=0)))
    w = half(a / a[-1])
    for d, z in ((a, ends[0]), (a[-1] - a, ends[1])):
        if z:
            q = np.clip(d / min(z, a[-1] * .5), 0, 1)
            w = w * (.04 + .96 * q * (2 - q))
    at = float(rng.uniform(0, 900)) + a                                 # no two alike
    code, f = np.full(len(a), kind), np.ones((2, len(a)))
    if own is not None:
        code[:] = JOINT + 4 * cuts.all[own][4]
        code[cuts.top(way, own + 1) > own] = -1
    elif cuts.all:
        t = cuts.top(way)
        for k in np.unique(t[t >= 0]):
            code[t == k] = OVER + 4 * cuts.all[k][4] if kind == SEALED and cuts.all[k][6] else -1
        if kind == CRAZED:                                              # it ends at the patch's edge
            d = unit(np.gradient(way, axis=0))
            for i, z in enumerate((-1, 1)):
                on = np.stack([cuts.top(way + z * v * np.c_[-d[:, 1], d[:, 0]] * w[:, None]) >= 0 for v in np.arange(.1, 1.01, .1)])
                f[i] = np.where(on.any(0), .1 * on.argmax(0), 1)
            if e.at(way[:1, 0] - .1 * d[0, 1], way[:1, 1] + .1 * d[0, 0])[0] @ r[0] < c[0] @ r[0]:      # which of them is the right one
                f = f[::-1]
            f = np.minimum.reduce([f, np.roll(f, 1, 1), np.roll(f, -1, 1)])
            keep |= np.r_[False, np.floor(a[1:] / .3) != np.floor(a[:-1] / .3)]
    if cuts.rail is not None:
        code[shapely.contains_xy(cuts.rail, c)] = -1
    change = np.flatnonzero(np.diff(code)) + 1
    for i, j in zip(np.r_[0, change], np.r_[change, len(a)]):
        if code[i] < 0 or j - i < 6:                                    # 5 cm each: no crumbs
            continue
        q = np.arange(i, min(j + 1, len(a)))
        q = q[keep[q] | (q == q[0]) | (q == q[-1])]
        u, v, x = w[q, None], at[q], code[i]
        S.strip("tar", c[q] - r[q] * u * f[0, q, None], c[q] + r[q] * u * f[1, q, None], np.c_[v, x - f[0, q]], np.c_[v, x + f[1, q]])


def swell(rng, L, lo, hi):
    """Half width along a strip, between lo and hi, changing over a metre or so."""
    k = max(3, int(L / .9) + 2)
    return PchipInterpolator(np.linspace(0, 1, k), lo + (hi - lo) * rng.beta(1.6, 2.2, k))


def sealed(S, rng, e, way, depth=0, cuts=NONE):
    """What the city has filled: a band of rubber and bitumen, 1 to 6 cm wide. It forks, now and then two bands part and meet again; the crack goes on
    where they stopped pouring."""
    L = float(np.hypot(*np.diff(way, axis=0).T).sum())
    if L < .5:
        return
    fat = rng.uniform(.85, 1.15) * .8 ** depth
    lay(S, rng, e, way, swell(rng, L, .017 * fat, .046 * fat), SEALED, ends=(rng.uniform(.12, .7) if depth == 0 else 0, rng.uniform(.15, .9)), cuts=cuts)
    d = unit(np.gradient(way, axis=0))
    head = np.arctan2(d[:, 1], d[:, 0])
    n = len(way)
    if depth == 0 and L > 3 and rng.random() < .30:                     # beside itself for a while
        b = min(int(rng.uniform(1.5, 5) / .05), n - 2)
        i = int(rng.integers(0, n - b))
        u = np.linspace(0, 1, b)
        o = rng.choice([-1, 1]) * rng.uniform(.10, .45) * np.sin(np.pi * u) ** .8
        lay(S, rng, e, way[i:i + b] + np.c_[-d[i:i + b, 1], d[i:i + b, 0]] * o[:, None], swell(rng, b * .05, .016, .034), SEALED, ends=(0, 0), cuts=cuts)
    if depth < 2:
        for _ in range(rng.poisson(L / 6.5)):
            i = int(rng.integers(1, n - 1))
            sealed(S, rng, e, stray(rng, way[i], head[i] + rng.choice([-1, 1]) * rng.uniform(.25, 1.35), rng.uniform(.5, 1.0 + .3 * min(L, 7)), .22), depth + 1, cuts)
    if rng.random() < .6 - .2 * depth:
        torn(S, rng, e, stray(rng, way[-1] - d[-1] * .15, head[-1], rng.uniform(.6, 3.5), .16), 1, cuts)


def torn(S, rng, e, way, depth=0, cuts=NONE):
    """An open crack, a few millimetres wide."""
    L = float(np.hypot(*np.diff(way, axis=0).T).sum())
    if L < .4:
        return
    lay(S, rng, e, way, swell(rng, L, .030, .048), OPEN, ends=(.5 if depth == 0 else .1, 1.0), cuts=cuts)
    if depth < 2:
        d = unit(np.gradient(way, axis=0))
        for _ in range(rng.poisson(L / 4.5)):
            i = int(rng.integers(1, len(way) - 1))
            h = np.arctan2(d[i, 1], d[i, 0]) + rng.choice([-1, 1]) * rng.uniform(.35, 1.4)
            torn(S, rng, e, stray(rng, way[i], h, rng.uniform(.4, .8 + .2 * min(L, 7)), .28), depth + 1, cuts)


def crazed(S, rng, e, a, b, half, cuts=NONE):
    """Where the road has broken into pieces a hand wide: a strip along the wheels' way or beside a trench."""
    way = bend(rng, a, b, half * .12, 1.6)
    L = float(np.hypot(*np.diff(way, axis=0).T).sum())
    lay(S, rng, e, way, swell(rng, L, half * .7, half * 1.25), CRAZED, ends=(min(1.2, L / 3),) * 2, cuts=cuts)


def reach(e, s0, s1, a, b):
    """How far across the street, from a towards b, both corners of a trench stay on the asphalt."""
    o = np.append(np.arange(a, b, .1 if b > a else -.1), b)
    ok = np.ones(len(o), bool)
    for s in (s0, s1):
        p = e.at(np.full(len(o), s), o)
        ok &= masks().curb(p[:, 0], p[:, 1]) > .06
    return o[max(int(np.argmin(ok)) - 1, 0) if not ok.all() else -1]


def patches(S, rng, e, cuts):
    at = lambda s, o: e.at(s + cuts.skew * o, np.full(len(s), o))
    for k, (s0, s1, o0, o1, tone, glued, _) in enumerate(cuts.all):
        for a, b, c, d in cuts.rest(k):
            s = np.linspace(a, b, max(2, int(b - a) + 2))
            oo = np.linspace(c, d, max(2, int(d - c) + 2))
            for u, v in zip(oo[:-1], oo[1:]):
                S.strip("patch", at(s, u), at(s, v), np.c_[s, np.full(len(s), u - o0 + 64 * tone + 1)], np.c_[s, np.full(len(s), v - o0 + 64 * tone + 1)])
        if glued:                                                       # the joint is sealed too; the patch lies on its right
            for a, b, c, d in ((s1, o0, s0, o0), (s0, o1, s1, o1), (s0, o0, s0, o1), (s1, o1, s1, o0)):
                L = np.hypot(c - a, d - b)
                way = bend(rng, (a + cuts.skew * b, b), (c + cuts.skew * d, d), .004, 1.2)
                m = len(way) // 2
                g = e.at(way[m - 1:m + 2, 0], way[m - 1:m + 2, 1])
                x = e.at(np.array([(s0 + s1) / 2 + cuts.skew * (o0 + o1) / 2]), np.array([(o0 + o1) / 2]))[0]
                if (x - g[1]) @ right_of(unit(g[2:] - g[:1]))[0] < 0:
                    way = way[::-1]
                lay(S, rng, e, way, swell(rng, L, .026, .042), SEALED, ends=(0, 0), cuts=cuts, own=k)


def streets(g, age):
    S = Sheet()
    for e in g.edges:
        L = e.line.len
        if e.level != 0 or not e.onroad or L < 6 or not e.lanes or e.width < 3:
            continue
        if NEAR is not None and np.hypot(*(e.at(L / 2) - NEAR[:2])) > NEAR[2] + L / 2:
            continue
        rng = np.random.default_rng([abs(int(e.id)) % 2 ** 32, 7])
        a, lo, hi = age[e.id], e.shift - e.width / 2, e.shift + e.width / 2
        s0, s1 = min(e.trim[0], L * .3), L - min(e.trim[1], L * .3)

        # ---- tracks and oil, lane by lane
        for k, ln in enumerate(e.lanes):
            if ln.kind not in ("drive", "bus", "parking", "turn", "left", "right") or s1 - s0 < 4:
                continue
            park = ln.kind == "parking"
            s = np.linspace(s0 - 3, s1 + 3, max(2, int((s1 - s0 + 6) / 2) + 1)).clip(0, L)
            half = ln.width / 2
            fade = np.clip(np.minimum(s - s[0], s[-1] - s) / 5, 0, 1)
            end = s1 if ln.dir > 0 else s0
            stop = np.clip(1 - np.abs(s - end) / 16, 0, 1) * (0 if park else 1)
            col = np.c_[np.full(len(s), a), stop, np.full(len(s), rnd("lane", e.id, k)), fade]
            u = 16.0 if park else 0.0
            S.strip("wear", e.at(s, np.full(len(s), ln.offset - half)), e.at(s, np.full(len(s), ln.offset + half)),
                    np.c_[np.full(len(s), u - half), s], np.c_[np.full(len(s), u + half), s], col)

        # ---- where gas, water and cables were dug up
        cuts, give = Cuts(rng.normal(0, .012), tracks_on(e)), []
        if s1 - s0 > 10 and e.cls != "service":
            span = s1 - s0
            for _ in range(rng.poisson(span / 100 * (.35 + .9 * a))):
                w, b = rng.uniform(.6, 1.1), min(span, rng.uniform(8, 50))
                if e.width < w + 2.4:                               # an alley: no room for a trench along it
                    continue
                p, q = rng.uniform(s0, max(s0, s1 - b)), rng.uniform(lo + 1, hi - 1 - w)
                if not cuts.free(e, p, p + b, q, q + w):
                    continue
                tone = int(rng.integers(0, 8))
                cuts.add(p, p + b, q, q + w, tone, rng.random() < .5, rng.random() < .4)
                if rng.random() < .8 * a:                           # the ground beside a trench gives way
                    k, o = rng.uniform(1.5, min(6, b * .7)), (q - .16 if rng.random() < .5 else q + w + .16)
                    x = p + rng.uniform(0, b - k)
                    give.append(((x, o), (x + k, o), rng.uniform(.20, .34)))
                for _ in range(rng.poisson(b / 14)):                # house connections off the trench
                    c = p + rng.uniform(0, b - .8)
                    side = rng.random() < .5
                    d, glued = c + rng.uniform(.5, .9), rng.random() < .4
                    o = reach(e, c, d, q if side else q + w, lo + .1 if side else hi - .1)
                    if abs(o - (q if side else q + w)) > .3 and cuts.free(e, c, d, *sorted((o, q if side else q + w))):
                        cuts.add(c, d, o if side else q + w, q if side else o, tone, glued, False)
            for _ in range(rng.poisson(span / 100 * (.8 + 1.6 * a))):
                b, w = rng.uniform(.8, 3.2), rng.uniform(.8, 2.4)
                p, q = rng.uniform(s0, max(s0 + .1, s1 - b)), rng.uniform(lo + .3, max(lo + .4, hi - w - .3))
                if p + b > s1 or q + w > hi or not cuts.free(e, p, p + b, q, q + w):
                    continue
                cuts.add(p, p + b, q, q + w, int(rng.integers(0, 8)), rng.random() < .5, rng.random() < .3)
        patches(S, rng, e, cuts)
        for p, q, w in give:
            crazed(S, rng, e, p, q, w, cuts)

        # ---- cracks: filled where the city has been, open where it hasn't yet
        if a > .12 and s1 - s0 > 5:
            sealer = rng.random() < .5
            bad = np.clip((a - .12) / .7, 0, 1.2)
            fill = sealed if sealer else torn
            seams = sorted({round(ln.offset + ln.width / 2, 2) for ln in e.lanes[:-1]} | ({round(e.shift, 2)} if len(e.lanes) < 3 else set()))
            for o in seams:                                         # where two passes of the paver met
                if lo + .8 < o < hi - .8 and rng.random() < .15 + .40 * bad:
                    x = s0 + rng.uniform(-4, 14)
                    while x < s1:
                        run = rng.uniform(4, 24)
                        p, q = (max(x, 0), o + rng.normal(0, .06)), (min(x + run, L), o + rng.normal(0, .06))
                        if q[0] - p[0] > 1:
                            fill(S, rng, e, bend(rng, p, q, .035, 2.6), cuts=cuts)
                        x += run + rng.exponential(9 + 22 * (1.2 - min(bad, 1)))
            x = s0 + rng.uniform(0, 26)
            while x < s1:                                           # across the street, from the sun and the cold
                o0, o1 = (lo, rng.uniform(e.shift - 1, hi)) if rng.random() < .5 else (hi, rng.uniform(lo, e.shift + 1))
                (fill if rng.random() < .75 else torn)(S, rng, e, bend(rng, (x, o0), (x + rng.normal(0, 1.1), o1), .15, 1.7), cuts=cuts)
                x += rng.exponential(13 + 42 * (1.1 - min(bad, 1.05)))
            for ln in e.lanes:                                      # wheels bend the road until it breaks
                if ln.kind in ("drive", "bus", "turn", "left", "right"):
                    for _ in range(rng.poisson((s1 - s0) / 100 * .9 * bad ** 1.6 * (1.6 if ln.kind == "bus" else 1))):
                        p, b = rng.uniform(s0, s1), rng.uniform(1.6, 7)
                        o = ln.offset + rng.choice([-1, 1]) * .8 + rng.normal(0, .12)
                        crazed(S, rng, e, (max(p, 0), o), (min(p + b, L), o + rng.normal(0, .1)), rng.uniform(.28, .55), cuts)
    return S.tiles()


# ---------------------------------------------------------------- beds

RING = np.array([-1.18, -1.15, -1.0, -.97, -.5, 0, .5, .97, 1.0, 1.15, 1.18])


def roots(kind, scale):
    """The game puts a model's bed with broken slabs over ours where the flare of the roots is wider than 42 cm (Props.foot in src/world/props.ts). Which look of a tree it
    takes hangs on the trees around, so: 0 surely not, 1 maybe, 2 surely. As Props.tree sizes them."""
    global LOOKS
    if LOOKS is None:
        LOOKS, f = defaultdict(list), sorted((OUT.parent / "assets/props").glob("trees.*.json"), key=lambda q: q.stat().st_mtime)
        for k, v in (json.loads(f[-1].read_text())["kinds"] if f else {}).items():
            if v.get("foot") and v.get("height"):
                LOOKS[k.rsplit(".", 1)[0]].append((v["height"], v["foot"], v.get("ref") or 0))
        if not f:
            log("no assets/props beside the data: the beds don't know which of them lie under a model's")
    if kind not in LOOKS:
        return 0
    own, foot, ref = np.array(LOOKS[kind], float).T
    want, high = scale * ref[0], 14 if any(q in kind for q in ("eucal", "cypress", "pine", "redwood")) else 12
    want = want if want <= high else high + (want - high) * .25
    want = max(want, 4.8) if kind.startswith("tree_") and kind != "tree_young" else want
    off = np.abs(np.log(want / own))
    r = (foot * np.clip(want / own, .8, 1.25))[off <= max(.223, off.min() + .02)]
    return int(r.max() >= .42) + int(r.min() >= .42)


LOOKS = None


def beds():
    """A hole in the pavement with soil for every tree that stands on a sidewalk."""
    m, rows = masks(), []
    for i, j in tiles():
        f = OUT / "props" / f"{tile_id(i, j)}.json"
        if not f.exists() or (NEAR is not None and np.hypot((i + .5) * TILE - NEAR[0], (j + .5) * TILE - NEAR[1]) > NEAR[2] + 180):
            continue
        for kind, q in json.loads(f.read_text()).items():
            if kind.startswith(("tree_", "palm_")):
                rows += [(r[0] + i * TILE, r[2] + j * TILE, roots(kind, r[4])) for r in q]
    c, under = np.array(rows)[:, :2], np.array(rows)[:, 2].astype(int)
    on = ~np.isnan(surface(c, True)[0])
    c, under = c[on], under[on]
    gx, gz = m.grad(c[:, 0], c[:, 1], 1.0)
    u = np.c_[gx, gz]                                                # across the sidewalk, towards the road
    t = np.c_[gz, -gx]
    room = -m.curb(c[:, 0], c[:, 1])                                 # to the kerb line
    P = ground_plazas.load()                                         # on a square: with its paving, and mostly under a grate
    a, b = shapely.STRtree([p for p, *_ in P]).query(shapely.points(c), predicate="intersects")
    square = np.zeros(len(c), bool)
    square[a] = True
    turn = np.array([v % 4 for *_, v in P])[b]
    u[a], t[a] = np.c_[-np.sin(turn), np.cos(turn)], np.c_[np.cos(turn), np.sin(turn)]
    r = np.array([rnd("bed", *np.round(p, 1)) for p in c])
    r2 = np.array([rnd("bed2", *np.round(p, 1)) for p in c])
    half = np.minimum(np.array([.48, .55, .61, .61, .68, .76])[(r * 5.99).astype(int)] / 1.18 * 1.12, (room - .17) / 1.18)
    half[square] = .62
    under[square] = 0
    half = np.where(under > 0, np.minimum(half, np.where(under == 2, .5, .56)), half)      # nothing of it looks out beside the model's
    good = half > .3
    c, u, t, half, r, r2, square, under = (v[good] for v in (c, u, t, half, r, r2, square, under))
    along = half * (1 + .5 * (r2 > .8) * ~square * (under == 0))     # some are longer than wide
    edge = np.searchsorted([.46, .62, .76, .86], r2 * .999)          # none, concrete, brick, timber, steel
    edge[under > 0] = 0                                              # the model's soil lies 2 cm over the pavement: no edging and no mound comes through it
    fill = np.searchsorted([.55, .88], np.array([rnd("fill", *np.round(p, 1)) for p in c]))
    edge[square], fill[square] = 4, 3
    K = len(RING)
    A, B = np.meshgrid(RING, RING, indexing="ij")
    A, B = A.ravel(), B.ravel()
    lim = np.where(edge == 0, 1.0, 1.18)[:, None]                    # without an edging the pavement is simply cut
    p, y, keep = np.zeros((len(c), K * K, 2)), np.zeros((len(c), K * K)), np.zeros(len(c), bool)
    for shrink in (1, .8, .64, .5):                                  # the whole bed must lie on the sidewalk
        at = np.where(~keep & (half * shrink > .24))[0]
        a_, b_ = A[None].clip(-lim[at], lim[at]) * along[at, None] * shrink, B[None].clip(-lim[at], lim[at]) * half[at, None] * shrink
        q = c[at, None] + u[at, None] * b_[..., None] + t[at, None] * a_[..., None]
        yy = surface(q.reshape(-1, 2), True)[0].reshape(len(at), -1)
        ok = ~np.isnan(yy).any(1)
        ok[ok] = np.ptp(yy[ok], axis=1) < .06 + .5 * 2 * along[at[ok]] * shrink       # nor over a wall or steps
        p[at[ok]], y[at[ok]] = q[ok], yy[ok]
        keep[at[ok]] = True
    log("trees", len(rows), "on sidewalks", int(on.sum()), "with room", len(keep), "beds", int(keep.sum()))
    log("under a model's bed", int((under[keep] == 2).sum()), "maybe", int((under[keep] == 1).sum()))
    p, y, edge, fill, r, c, under = (v[keep] for v in (p, y, edge, fill, r, c, under))
    r = np.where(fill == 3, 0, r)
    q = np.maximum(np.abs(A), np.abs(B))
    rng = np.random.default_rng(5)
    rim = np.where(fill == 3, .003, np.array([.0, .045, .03, .06, .035])[edge])[:, None]
    mound = ((.02 + .07 * r) * (fill < 3))[:, None] * (1 - np.minimum(q, 1) ** 2)[None] + rng.normal(0, .008, y.shape) * (q < .95) * (fill < 3)[:, None]
    mound = np.where(under[:, None] > 0, np.clip(mound, 0, .008), mound)
    h = np.where((q > 1.16) & (edge[:, None] > 0), .0, np.where(q > .98, rim, mound))
    y = y + h + LIFT["bed"]
    k = np.arange((K - 1) * K).reshape(K - 1, K)[:, :-1].ravel()
    idx = np.concatenate([np.c_[k, k + K, k + K + 1], np.c_[k, k + K + 1, k + 1]])
    v0 = np.stack([p[0, :, 0], p[0, :, 1]], -1)[idx]
    if (cross2(v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]) < 0).mean() > .5:
        idx = idx[:, ::-1]
    # smooth normals of the bed itself, per tile below, from its own triangles
    out = defaultdict(list)
    ij = np.floor(c / TILE).astype(int)
    for i, j in np.unique(ij, axis=0):
        at = np.where((ij == (i, j)).all(1))[0]
        P = np.stack([p[at][..., 0] - i * TILE, y[at], p[at][..., 1] - j * TILE], -1)
        tri = P[:, idx]
        fn = np.cross(tri[:, :, 2] - tri[:, :, 0], tri[:, :, 1] - tri[:, :, 0])
        N = np.zeros_like(P)
        for a in range(3):
            np.add.at(N, (slice(None), idx[:, a]), fn)
        N *= np.where(N[..., 1:2] < 0, -1, 1)
        uv = np.stack([np.broadcast_to(A, (len(at), K * K)), B[None] + 4 * (edge[at] + 5 * fill[at])[:, None]], -1)
        out[int(i), int(j)].append({"name": "bed", "material": "bed", "position": P.reshape(-1, 3), "normal": unit(N.reshape(-1, 3)), "uv": uv.reshape(-1, 2),
                                    "index": (idx[None] + (np.arange(len(at)) * K * K)[:, None, None]).reshape(-1, 3)})
    return out


# ---------------------------------------------------------------- car parks

def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


_S, _V = .24, .13                                                    # stencilled numbers: strokes over the width and the height of a digit
_SEG = dict(a=_box(0, 1 - _V, 1, 1), b=_box(1 - _S, .5, 1, 1 - _V), c=_box(1 - _S, _V, 1, .5), d=_box(0, 0, 1, _V), e=_box(0, _V, _S, .5), f=_box(0, .5, _S, 1 - _V),
            g=_box(_S, .5 - _V / 2, 1 - _S, .5 + _V / 2), i=_box(.38, 0, .62, 1), j=[(1 - _S, 1 - _V), (1, 1 - _V), (.55, 0), (.28, 0)])
_DIGIT = ["abcdef", "i", "abged", "abgcd", "fgbc", "afgcd", "afgecd", "aj", "abcdefg", "abcdfg"]


def bays():
    """Lines between the bays, on some lots with a number in each, an arrow at the way in, and what the engines have left. Per tile."""
    lots = json.loads((WORK / "lots.json").read_text())
    T, wear, own, seen = defaultdict(list), [], [], []

    def quad(mat, p):
        T[mat] += [p[[0, 1, 2]], p[[0, 2, 3]]]

    count = defaultdict(int)
    for lot in lots:
        B = np.array(lot["bays"], float)
        c, w, l = B[:, :2], B[:, 3], B[:, 4]
        f, r = np.c_[np.sin(B[:, 2]), np.cos(B[:, 2])], np.c_[np.cos(B[:, 2]), -np.sin(B[:, 2])]
        of = np.random.default_rng([lot["osm"], lot["part"]]).random(6)               # what this lot is like
        mat = "paint_white" if of[0] < .8 else "paint_yellow"
        half, spine = .05 if of[1] < .75 else .04, of[2] < .35
        L = [np.stack([c + r * (s * w / 2)[:, None] + f * (e * l / 2 * q)[:, None] for e, q in ((-1, .97), (1, 1))], 1) for s in (-1, 1)]
        if spine:
            L.append(np.stack([c + f * (l / 2)[:, None] + r * (s * w / 2)[:, None] for s in (-1, 1)], 1))
        L = np.concatenate(L)
        L = L[np.unique(np.round(L.mean(1) / .35), axis=0, return_index=True)[1]]     # neighbours share a line
        tree = cKDTree(L.mean(1))
        L = L[[i for i, g in enumerate(tree.query_ball_point(L.mean(1), .3)) if min(g) == i]]
        u = unit(L[:, 1] - L[:, 0])
        n = np.c_[u[:, 1], -u[:, 0]] * half
        for a, b, m in zip(L[:, 0], L[:, 1], n):
            quad(mat, np.array([a - m, b - m, b + m, a + m]))
        count["lines"] += len(L)
        if not lot["access"] and len(B) > 9 and of[3] < .55:                # where one pays by the number of the bay
            order = np.lexsort(((c * r).sum(1).round(1), B[:, 5]))
            for q, i in enumerate(order, 1 + 100 * int(of[4] * 3)):
                s = str(q)
                for m, ch in enumerate(s):
                    o = c[i] - f[i] * (l[i] / 2 - .22) + r[i] * ((m - (len(s) - 1) / 2) * .27 - .1)
                    for g in _DIGIT[int(ch)]:
                        quad(mat, o + np.array([[x * .2] for x, _ in _SEG[g]]) * r[i] + np.array([[y * .34] for _, y in _SEG[g]]) * f[i])
            count["numbers"] += len(B)
        if lot["gate"] and len(B) > 11 and of[5] < .6:
            g = np.array(lot["gate"])
            f0, o = unit(g[None, 2:])[0], g[:2] + unit(g[None, 2:])[0] * 2.2
            r0 = np.array([f0[1], -f0[0]])
            to = lambda q: o + np.array([[x] for x, _ in q]) * r0 + np.array([[y] for _, y in q]) * f0  # noqa: E731, B023
            quad(mat, to([(-.07, 0), (.07, 0), (.07, 1.1), (-.07, 1.1)]))
            T[mat].append(to([(-.26, 1.0), (.26, 1.0), (0, 1.75)]))
            count["arrows"] += 1
        seen.append(c), own.append(np.c_[c, f, r, np.full(len(c), lot["full"])])
        for i in range(len(c)):
            a, b = f[i] * (l[i] / 2 - .1), r[i] * 1.05
            p = np.array([c[i] - a - b, c[i] + a - b, c[i] + a + b, c[i] - a + b])
            wear += [p[[0, 1, 2]], p[[0, 2, 3]]]
    out = defaultdict(list)
    for mat, t in T.items():
        for ij, (pos, nrm, idx) in drape(np.array(t), .005, lots=True):
            idx = idx[even(pos[idx])]
            out[ij].append({"name": "bays", "material": mat, "position": pos, "normal": nrm, "uv": np.tile([1.0, 0.0], (len(pos), 1)), "index": idx})
    tree, own = cKDTree(np.concatenate(seen)), np.concatenate(own)
    for (i, j), (pos, nrm, idx) in drape(np.array(wear), LIFT["wear"], lots=True):
        idx = idx[even(pos[idx])]
        p = pos[:, [0, 2]] + [i * TILE, j * TILE]
        k = tree.query(pos[idx].mean(1)[:, [0, 2]] + [i * TILE, j * TILE])[1]         # each triangle belongs to one bay
        at = np.zeros(len(pos), int)
        at[idx.ravel()] = np.repeat(k, 3)
        o, d = own[at], p - own[at, :2]
        # the engine stands near the nose; the shader wants metres across (+ 16) and along, one car per 5.7 m
        uv = np.c_[16 + (d * o[:, 4:6]).sum(1), 5.7 * (at % 64) + 2.85 + np.clip((d * o[:, 2:4]).sum(1) * .55, -2.7, 2.7)]
        seed = np.modf(at * .61803)[0]
        col = np.c_[np.full(len(p), .6), np.zeros(len(p)), seed, .55 + .45 * o[:, 6]]
        out[i, j].append({"name": "bays", "material": "wear", "position": pos, "normal": nrm, "uv": uv, "color": col, "index": idx})
    log("car parks", len(lots), "bays", len(own), dict(count), "triangles", sum(len(m["index"]) for v in out.values() for m in v))
    return out


def only(names, *made):
    """Puts the meshes of these names into the files that the last full run has written."""
    n = 0
    for i, j in tiles():
        f = OUT / "wear" / f"{tile_id(i, j)}.sfm"
        old, new = sfm.read(f) if f.exists() else [], [m for q in made for m in q.get((i, j), [])]
        if not new and not any(m["name"] in names for m in old):
            continue
        for m in old:
            if "normal" in m:
                m["normal"] = m["normal"][:, :3] / 127
        sfm.write(f.with_suffix(".tmp"), [m for m in old if m["name"] not in names] + new)
        f.with_suffix(".tmp").replace(f)
        n += 1
    log("wear:", *names, "in", n, "tiles")


def only_streets(g, age):
    """The same for what lies on the streets; beds and car parks stay as they are."""
    new, size = streets(g, age), 0
    for i, j in tiles():
        f = OUT / "wear" / f"{tile_id(i, j)}.sfm"
        old = [m for m in (sfm.read(f) if f.exists() else []) if m["name"] in ("bays", "bed")]
        if NEAR is not None and (i, j) not in new:
            continue
        for m in old:
            if "normal" in m:
                m["normal"] = m["normal"][:, :3] / 127
        sfm.write(f.with_suffix(".tmp"), new.get((i, j), []) + old)
        f.with_suffix(".tmp").replace(f)
        size += f.stat().st_size
    log("wear of the streets:", round(size / 1e6, 1), "MB")


def run():
    global NEAR
    if "--near" in sys.argv:
        NEAR = np.array([float(v) for v in sys.argv[sys.argv.index("--near") + 1].split(",")])
    if parts := {"--bays", "--beds", "--map"} & set(sys.argv):
        if parts != {"--map"}:
            only([{"--bays": "bays", "--beds": "bed"}[q] for q in sorted(parts - {"--map"})], *({"--bays": bays, "--beds": beds}[q]() for q in sorted(parts - {"--map"})))
        if "--map" in parts:
            g, _ = base()
            roadmap(g, ages(g))
        return
    g, _ = base()
    age = ages(g)
    if "--streets" in sys.argv:
        return only_streets(g, age)
    for name in ("Hayes Street", "Steiner Street", "Grove Street", "Fulton Street"):
        q = [round(age[e.id], 2) for e in g.edges if e.name == name and np.hypot(*(e.at(e.line.len / 2) - [-1540, -290])) < 200]
        log("age", name, q)
    roadmap(g, age)
    a, b, c = streets(g, age), beds(), bays()
    d = OUT / "wear"
    d.mkdir(exist_ok=True)
    size = 0
    for i, j in tiles():
        ms = a.get((i, j), []) + b.get((i, j), []) + c.get((i, j), [])
        if NEAR is not None and not ms:
            continue
        f = d / f"{tile_id(i, j)}.sfm"
        sfm.write(f.with_suffix(".tmp"), ms)
        f.with_suffix(".tmp").replace(f)
        size += f.stat().st_size
    log("wear", round(size / 1e6, 1), "MB")


if __name__ == "__main__":
    run()
