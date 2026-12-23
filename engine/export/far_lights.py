"""The lights across the bay at dusk, as small emitters that face the block: street lamps of Oakland, Emeryville, Berkeley, Alameda and
Piedmont along their streets, and of Sausalito, Mill Valley, Tiburon and Belvedere across the Golden Gate, windows of the houses beside
them, the high masts of the port and its cranes, Treasure Island's and Yerba Buena's lamps, and the towers of downtown Oakland as plain blocks with lit windows on the faces that look west.

  ~/scratch-ref/sf-drive/venv/bin/python -I far_lights.py <eastbay.json> <port.json> <out.npz> [marin.json]

The streets and towers come from OpenStreetMap (East Bay and southern Marin: Overpass extracts, Marin's of its streets only; the islands:
raw/osm/SanFrancisco.osm.pbf), the ground under them from round7's far_land.sfm (the far land as the game draws it, the earth's fall included), so that each lamp stands on what is drawn.
Every lamp has an intensity towards the block (cd); landmarks_prep.py gives each group (kind of lamp, band of distance) one luminance and makes
each emitter's square as large as its intensity asks, so that far away a lamp is about a pixel wide and the light that reaches the eye is right."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import osmium
import shapely
from shapely.geometry.polygon import orient
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator

H = Path.home()
sys.path.insert(0, str(H / "worktrees/sf-drive/landmarks/pipeline"))
import sfm  # noqa: E402

E0, N0 = 551424.0, 4181376.0
EYE = np.array([830.0, 40.0, 2135.0])                  # the block's upper views
R7 = H / "scratch-ref/sf-drive/round7"
rng = np.random.default_rng(1936)
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True)


def xz(lon, lat):
    e, n = to_utm.transform(np.asarray(lon), np.asarray(lat))
    return np.column_stack([e - E0, n - N0])


# the ground as drawn, and the sea
land = sfm.read(R7 / "data/far_land.sfm")
box = lambda p: (((p[:, 0] > 1500) & (p[:, 0] < 17000) & (p[:, 2] > -8000) & (p[:, 2] < 13000))           # the East Bay
                 | ((p[:, 0] > -12000) & (p[:, 0] < 2500) & (p[:, 2] > 4300) & (p[:, 2] < 17000)))           # southern Marin
T = np.concatenate([np.asarray(m["position"], float) for m in land if m["name"].startswith("terrain")])
S = np.concatenate([np.asarray(m["position"], float) for m in land if m["name"].startswith("sea")])
T, S = T[box(T)], S[box(S)]
ground = LinearNDInterpolator(T[:, [0, 2]], T[:, 1])
sea_y = LinearNDInterpolator(S[:, [0, 2]], S[:, 1]) if len(S) > 3 else None

# (spacing m, intensity towards the block cd, lift m, share LED 4000 K / warm 3000 K / sodium 2100 K)
ROADS = {"motorway": (55, 900, 12, (.5, 0, .5)), "motorway_link": (45, 800, 10, (.5, 0, .5)), "trunk": (40, 700, 9, (.7, .1, .2)),
         "primary": (36, 700, 9, (.75, .1, .15)), "secondary": (38, 600, 8, (.75, .1, .15)), "tertiary": (40, 550, 8, (.75, .1, .15)),
         "residential": (45, 420, 7, (.75, .12, .13)), "unclassified": (50, 420, 7, (.7, .1, .2)), "living_street": (40, 300, 6, (.6, .3, .1))}
for k in ("primary", "secondary", "tertiary", "trunk"):
    ROADS[k + "_link"] = ROADS[k]
KINDS = ("led", "warm", "sodium")
out = {k: [] for k in ("led", "warm", "sodium", "home", "mast", "red", "window")}     # rows of x, y, z, cd


def put(kind, p, cd):
    out[kind].append(np.column_stack([p, np.broadcast_to(cd, (len(p),))]))


def lift(p2, h, wet_ok=False):
    """(x, z) -> (x, y, z) on the drawn ground, h above it; None where the ground is not drawn or is sea"""
    g = ground(p2)
    ok = np.isfinite(g)
    if sea_y is not None:
        s = sea_y(p2)
        wet = np.isfinite(s) & (g < s + .3)
        g = np.where(wet, s, g)
        ok &= ~wet | wet_ok
    return np.column_stack([p2[:, 0], g + h, p2[:, 1]]), ok


def along(line, step):
    """points every `step` m along a polyline (n, 2), the first at a random phase; and the direction there"""
    d = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] < 1:
        return np.zeros((0, 2)), np.zeros((0, 2))
    t = np.arange(rng.random() * step, s[-1], step)
    i = np.clip(np.searchsorted(s, t, "right") - 1, 0, len(d) - 1)
    f = ((t - s[i]) / np.maximum(d[i], 1e-9))[:, None]
    tang = (line[i + 1] - line[i]) / np.maximum(d[i], 1e-9)[:, None]
    return line[i] + (line[i + 1] - line[i]) * f, tang


def streets(ways):
    n = 0
    for w in ways:
        k = w["tags"].get("highway")
        if k not in ROADS or len(w["line"]) < 2:
            continue
        step, cd, h, mix = ROADS[k]
        p, tang = along(w["line"], step)
        if not len(p):
            continue
        side = np.where(np.arange(len(p)) % 2, 1, -1)[:, None] * (5 if not k.startswith("motorway") else 0)
        q = p + np.column_stack([-tang[:, 1], tang[:, 0]]) * side
        P, ok = lift(q, h)                                   # none over the water: the bridges have their own lamps
        P = P[ok]
        pick = rng.choice(3, len(P), p=np.array(mix) / sum(mix))
        for j, kind in enumerate(KINDS):
            sel = pick == j
            put(kind, P[sel], cd * rng.uniform(.7, 1.3, sel.sum()))
        n += len(P)
        if k in ("residential", "living_street", "unclassified", "tertiary"):          # the houses along it: a window or two that burn
            p, tang = along(w["line"], 26)
            side = np.where(rng.random(len(p)) < .5, 1, -1)[:, None] * rng.uniform(12, 24, (len(p), 1))
            q = p + np.column_stack([-tang[:, 1], tang[:, 0]]) * side + rng.normal(0, 3, p.shape)
            P, ok = lift(q, rng.uniform(2.5, 7, len(q)))
            P = P[ok & (rng.random(len(q)) < .6)]
            put("home", P, rng.uniform(50, 160, len(P)))
    return n


def towers(bs):
    """blocks with lit windows: outlines (x, z) CCW, foot, top"""
    res = []
    for b in bs:
        t = b["tags"]
        try:
            h = float(str(t.get("height", "")).split()[0])
        except (ValueError, IndexError):
            try:
                h = float(t.get("building:levels", 0)) * 3.7
            except ValueError:
                continue
        if len(b["line"]) < 4 or h < 25:
            continue
        poly = shapely.Polygon(b["line"]).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda q: q.area)
        if poly.is_empty:
            continue
        ring = np.asarray(orient(poly).exterior.coords)[:-1]
        g = ground(ring)
        if not np.isfinite(g).all():
            continue
        foot = float(g.min()) - .5
        res.append((ring, foot, foot + .5 + h))
        # the windows on the faces that look towards the block
        for a, c in zip(ring, np.roll(ring, -1, 0)):
            e = c - a
            L = np.linalg.norm(e)
            if L < 4:
                continue
            nrm = np.array([e[1], -e[0]]) / L                    # outward for a CCW ring (x east, z north seen from above)
            mid = (a + c) / 2
            to = EYE[[0, 2]] - mid
            if nrm @ to / np.linalg.norm(to) < .05:
                continue
            us = np.arange(1.6, L - 1.6, 3.1)
            zs = np.arange(foot + 7, foot + h - 3, 3.8)
            U, Z = np.meshgrid(us, zs)
            lit = rng.random(U.shape) < .38
            pts = a[None] + (e / L)[None] * U[lit][:, None] + nrm[None] * .25
            put("window", np.column_stack([pts[:, 0], Z[lit], pts[:, 1]]), 0.0)
            out.setdefault("window_n", []).append(np.repeat(nrm[None], lit.sum(), 0))
    return res


def port(ind, cranes):
    n = 0
    for w in ind:
        if len(w["line"]) < 4:
            continue
        poly = shapely.Polygon(w["line"]).buffer(0)
        if poly.area < 4e4:
            continue
        x0, z0, x1, z1 = poly.bounds
        gx, gz = np.meshgrid(np.arange(x0 + 45, x1, 95), np.arange(z0 + 45, z1, 95))
        p = np.column_stack([gx.ravel(), gz.ravel()]) + rng.normal(0, 12, (gx.size, 2))
        p = p[shapely.contains_xy(poly, p[:, 0], p[:, 1])]
        P, ok = lift(p, 24)
        P = P[ok & (rng.random(len(p)) < .8)]
        put("mast", P, rng.uniform(1800, 3200, len(P)))
        n += len(P)
    if len(cranes):
        P, ok = lift(cranes, 0)
        P = P[ok]
        for hgt, kind, cd in ((38, "led", 2500), (52, "mast", 1500), (72, "red", 500)):
            put(kind, P + [0, hgt, 0], np.full(len(P), cd))
        n += 3 * len(P)
    return n


# --- the East Bay from Overpass
d = json.load(open(sys.argv[1]))
ways, bs = [], []
for e in d["elements"]:
    if e["type"] != "way" or "geometry" not in e:
        continue
    g = e["geometry"]
    line = xz([q["lon"] for q in g], [q["lat"] for q in g])
    (bs if "building" in e["tags"] else ways).append(dict(tags=e["tags"], line=line))
if len(sys.argv) > 4:                                                       # southern Marin: Sausalito, Marin City, Mill Valley, Tiburon, Belvedere
    for e in json.load(open(sys.argv[4]))["elements"]:
        if e["type"] == "way" and "geometry" in e and "highway" in e["tags"]:
            g = e["geometry"]
            ways.append(dict(tags=e["tags"], line=xz([q["lon"] for q in g], [q["lat"] for q in g])))
pd = json.load(open(sys.argv[2]))
ind = [dict(tags=e["tags"], line=xz([q["lon"] for q in e["geometry"]], [q["lat"] for q in e["geometry"]])) for e in pd["elements"] if e["type"] == "way" and "geometry" in e]
cranes = xz([e["lon"] for e in pd["elements"] if e["type"] == "node"], [e["lat"] for e in pd["elements"] if e["type"] == "node"])


# --- Treasure Island and Yerba Buena from the city's extract
class Isle(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.ways, self.bs = [], []

    def way(self, w):
        t = dict(w.tags)
        if "highway" not in t and "building" not in t:
            return
        try:
            ll = [(n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        if not ll or not all(-122.385 < x < -122.355 and 37.802 < y < 37.835 for x, y in ll):
            return
        line = xz([x for x, _ in ll], [y for _, y in ll])
        if "highway" in t:
            self.ways.append(dict(tags=t, line=line))
        elif len(ll) >= 4:
            self.bs.append(dict(tags=t, line=line))


isle = Isle()
isle.apply_file(str(H / "scratch-ref/sf-drive/raw/osm/SanFrancisco.osm.pbf"), locations=True)
n_st = streets(ways + isle.ways)
for b in isle.bs:                                                           # the islands' houses and halls: a lit window or two each
    c = b["line"].mean(0)
    P, ok = lift(c[None], 3)
    if ok[0] and rng.random() < .7:
        put("home", P, np.array([rng.uniform(80, 220)]))
blocks = towers(bs)
n_port = port(ind, cranes)
res = {k: (np.concatenate(v) if v else np.zeros((0, 4))) for k, v in out.items() if k != "window_n"}
res["window_n"] = np.concatenate(out["window_n"]) if out.get("window_n") else np.zeros((0, 2))
rings = [b[0] for b in blocks]
np.savez_compressed(sys.argv[3], **res, tower_ring=np.concatenate(rings), tower_len=np.array([len(r) for r in rings]),
                    tower_h=np.array([[b[1], b[2]] for b in blocks]))
print("> street lamps", n_st, "| islands' roads", len(isle.ways), "houses", len(isle.bs), "| port", n_port, "| towers", len(blocks),
      "windows", len(res["window"]), "|", {k: len(v) for k, v in res.items() if k not in ("window_n",)})
