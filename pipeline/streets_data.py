"""Shared inputs of the STREETS track: city layers, OpenStreetMap features, the road surface and fast masks.

Everything is in world metres (common.py). Slow results are cached in WORK/streets/*.pkl; delete them to refresh.
"""
from __future__ import annotations

import json
import pickle
import re
import time
from functools import cache

import numpy as np
import shapely
from rasterio import features as rfeat
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from common import CORE, RAW, WORK, coords_to_xz, core_ll_bbox, ll_to_xz

SW = WORK / "streets"
MARG = 300.0
BOX = (CORE[0] - MARG, CORE[1] - MARG, CORE[2] + MARG, CORE[3] + MARG)
RES = 0.5  # metres per mask cell
MW, MH = int((BOX[2] - BOX[0]) / RES), int((BOX[3] - BOX[1]) / RES)
_t0 = time.time()


def log(*a):
    print(f"[{time.time() - _t0:6.1f}s]", *a, flush=True)


def cached(name, fn, deps=()):
    f = SW / f"{name}.pkl"
    if f.exists() and all(f.stat().st_mtime > d.stat().st_mtime for d in deps if d.exists()):
        return pickle.loads(f.read_bytes())
    v = fn()
    SW.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(v, protocol=5))
    return v


@cache
def layer(name) -> list[dict]:
    """Features of a city layer: dicts of properties plus `g`, the geometry in world metres (or None)."""
    def load():
        d = json.loads((RAW / "sfgov" / f"{name}.geojson").read_text())
        out = []
        if isinstance(d, list):
            for p in d:
                lon, lat = float(p["longitude"]), float(p["latitude"])
                x, z = ll_to_xz(lon, lat)
                out.append({**p, "g": shapely.Point(float(x), float(z))})
            return out
        for f in d["features"]:
            g = f.get("geometry")
            if g is not None and g.get("coordinates"):
                g = shapely.transform(shapely.from_geojson(json.dumps(g)), coords_to_xz)
            else:
                g = None
            out.append({**(f["properties"] or {}), "g": g})
        return out
    return cached(f"layer_{name}", load, [RAW / "sfgov" / f"{name}.geojson"])


def xz(rows) -> np.ndarray:
    return np.array([[r["g"].x, r["g"].y] for r in rows]).reshape(-1, 2)


# ---------------------------------------------------------------- OpenStreetMap

DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "busway"}


@cache
def osm() -> dict:
    """{'drive': ways, 'cross': crossing ways, 'rail': tram and cable tracks, 'area': ..., 'node': tagged points}.
    A way is {id, t: tags, n: node ids, p: (n,2) points}; a node is {id, t, x, z}."""
    def load():
        import osmium
        w, s, e, n = core_ll_bbox(MARG)
        res = {"drive": [], "cross": [], "rail": [], "power": [], "other": [], "node": []}

        class Handler(osmium.SimpleHandler):
            def node(self, o):
                if len(o.tags) and w < o.location.lon < e and s < o.location.lat < n:
                    res["node"].append({"id": o.id, "t": dict(o.tags), "ll": (o.location.lon, o.location.lat)})

            def way(self, o):
                t = dict(o.tags)
                hw = t.get("highway")
                key = None
                if hw in DRIVE or (hw == "service" and t.get("service") == "alley") or (hw == "service" and "name" in t):
                    key = "drive"
                elif hw in ("footway", "path", "cycleway") and "crossing" in (t.get("footway"), t.get("path"), t.get("cycleway")):
                    key = "cross"
                elif t.get("railway") in ("tram", "light_rail", "cable_car", "rail"):
                    key = "rail"
                elif t.get("power") in ("minor_line", "line"):
                    key = "power"
                elif (t.get("amenity") in ("bicycle_rental", "bench", "shelter", "toilets", "parking") or t.get("leisure") in
                      ("park", "garden", "parklet", "outdoor_seating") or "tree_row" in t.get("natural", "")
                      or t.get("public_transport") == "platform" or t.get("railway") == "platform"
                      or hw in ("pedestrian", "platform", "cycleway", "steps") or t.get("amenity") == "school"
                      or t.get("landuse") in ("education", "grass", "construction") or hw == "service"
                      or t.get("natural") in ("wood", "water", "scrub", "grassland")):
                    key = "other"
                if key is None:
                    return
                try:
                    ll = [(a.lon, a.lat) for a in o.nodes]
                except osmium.InvalidLocationError:
                    return
                if not any(w < a < e and s < b < n for a, b in ll):
                    return
                res[key].append({"id": o.id, "t": t, "n": [a.ref for a in o.nodes], "ll": ll})

        Handler().apply_file(str(RAW / "osm/SanFrancisco.osm.pbf"), locations=True, idx="flex_mem")
        for k, v in res.items():
            if k == "node":
                a = coords_to_xz([r["ll"] for r in v])
                for r, (x, z) in zip(v, a):
                    r["x"], r["z"] = float(x), float(z)
                    del r["ll"]
            else:
                for r in v:
                    r["p"] = coords_to_xz(r.pop("ll"))
        return res
    return cached("osm", load, [RAW / "osm/SanFrancisco.osm.pbf"])


def osm_nodes(**kv) -> list[dict]:
    return [n for n in osm()["node"] if all((n["t"].get(k.replace("__", ":")) == v if v is not True else k.replace("__", ":") in n["t"])
                                            for k, v in kv.items())]


# ---------------------------------------------------------------- the road surface

def _own_road():
    """Road polygons from the city's curb lines: the faces between the blocks, near a street."""
    lines = [r["g"] for r in layer("curbs")]
    outer = shapely.box(*BOX)
    faces = list(shapely.get_parts(shapely.polygonize([shapely.union_all([*lines, outer.exterior])])))
    pts = [shapely.get_coordinates(shapely.line_interpolate_point(w["g"], np.arange(3, max(w["g"].length - 3, 3.1), 4)))
           for w in layer("centerlines") if w["layer"] == "STREETS"]
    pts = np.concatenate(pts)
    _, k = shapely.STRtree(faces).query(shapely.points(pts), predicate="within")
    hits = np.bincount(k, minlength=len(faces))
    dens = hits * 4 * 10 / np.array([f.area for f in faces])
    road = [f for f, h, d in zip(faces, hits, dens) if h > 20000 or (h >= 2 and d > 0.75)]
    # open curb lines let the big face spill into rail yards and piers, so keep it near streets
    drive = [shapely.LineString(w["p"]) for w in osm()["drive"] if w["t"].get("tunnel") != "yes" and w["t"].get("bridge") != "yes"]
    near = shapely.union_all(shapely.buffer(drive, 17, quad_segs=3))
    road = [f.intersection(near) for f in road]
    # alleys that run through a block without a break in the curb
    alley = []
    big = shapely.union_all(road)
    shapely.prepare(big)
    for w in osm()["drive"]:
        t = w["t"]
        if t.get("tunnel") == "yes" or t.get("bridge") == "yes" or t["highway"] not in ("residential", "living_street", "service", "unclassified"):
            continue
        g = shapely.LineString(w["p"])
        q = shapely.line_interpolate_point(g, np.arange(1, g.length, 2.0))
        if len(q) and (~shapely.contains(big, q)).mean() > 0.3:
            alley.append(g.buffer(2.6, cap_style="flat"))
    out = shapely.union_all([big, *alley])
    return [p for p in shapely.get_parts(out) if p.area > 15]


ROAD_SRC = [WORK / "road_polygons.pkl", WORK / "ground_faces.pkl"]


@cache
def road_polys() -> list:
    theirs = WORK / "road_polygons.pkl"
    if theirs.exists():
        v = pickle.loads(theirs.read_bytes())
        g = _as_polys(v)
        if g:
            return g
    faces = WORK / "ground_faces.pkl"
    if faces.exists():
        v = pickle.loads(faces.read_bytes())
        return _as_polys([f for f, lab in zip(v["faces"], v["label"]) if lab == "road"])
    return cached("own_road", _own_road)


def _as_polys(v) -> list:
    if isinstance(v, dict):
        v = v.get("road", v.get("asphalt", list(v.values())))
    if not isinstance(v, (list, tuple, np.ndarray)):
        v = [v]
    out = []
    for g in v:
        g = g[-1] if isinstance(g, tuple) else g
        out += [p for p in shapely.get_parts(g) if p.geom_type == "Polygon"]
    return out


def raster(geoms, res=RES, all_touched=False) -> np.ndarray:
    """uint8 mask over BOX; row 0 is the southern edge (row = (z - BOX[1]) / res)."""
    h, w = int((BOX[3] - BOX[1]) / res), int((BOX[2] - BOX[0]) / res)
    if not len(geoms):
        return np.zeros((h, w), np.uint8)
    m = rfeat.rasterize([(g, 1) for g in geoms], (h, w), transform=from_origin(BOX[0], BOX[3], res, res),
                        dtype=np.uint8, all_touched=all_touched)
    return m[::-1]


class Masks:
    """road: 1 on asphalt; sd: signed distance to the curb (m, positive on the road); bld: buildings;
    bd: distance to the nearest building (0 inside)."""

    def __init__(self):
        dep = ROAD_SRC
        def build():
            road = raster(road_polys())
            sd = (distance_transform_edt(road) - distance_transform_edt(road == 0)).astype(np.float32) * RES
            sd -= np.sign(sd) * RES / 2
            bl = raster([r["g"] for r in layer("buildings") if r["g"] is not None and shapely.intersects(r["g"], shapely.box(*BOX))])
            return road, sd.astype(np.float16), bl, (distance_transform_edt(bl == 0) * RES).astype(np.float16)
        self.road, self.sd, self.bld, self.bd = cached("masks", build, dep)

    @staticmethod
    def ij(x, z):
        i = np.clip(((np.asarray(x) - BOX[0]) / RES).astype(int), 0, MW - 1)
        j = np.clip(((np.asarray(z) - BOX[1]) / RES).astype(int), 0, MH - 1)
        return j, i

    def on_road(self, x, z):
        return self.road[self.ij(x, z)] > 0

    def curb(self, x, z):
        """Signed distance to the curb, bilinear."""
        fx = np.clip((np.asarray(x, float) - BOX[0]) / RES - 0.5, 0, MW - 1.01)
        fz = np.clip((np.asarray(z, float) - BOX[1]) / RES - 0.5, 0, MH - 1.01)
        i, j = fx.astype(int), fz.astype(int)
        u, v = fx - i, fz - j
        a = self.sd
        return ((a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v).astype(float)

    def grad(self, x, z, e=0.6):
        """Unit vector that points away from the curb into the road."""
        gx = self.curb(np.asarray(x) + e, z) - self.curb(np.asarray(x) - e, z)
        gz = self.curb(x, np.asarray(z) + e) - self.curb(x, np.asarray(z) - e)
        n = np.maximum(np.hypot(gx, gz), 1e-6)
        return gx / n, gz / n

    def in_building(self, x, z):
        return self.bld[self.ij(x, z)] > 0

    def bdist(self, x, z):
        return self.bd[self.ij(x, z)].astype(float)

    def ray(self, x, z, dx, dz, far=30.0):
        """Distance from road points along unit directions to the curb. 0 where the start is off the road."""
        x, z, dx, dz = (np.array(np.broadcast_to(a, np.shape(x)), float) for a in (x, z, dx, dz))
        t = np.zeros_like(x)
        live = self.curb(x, z) > 0
        for _ in range(60):
            if not live.any():
                break
            d = self.curb(x + dx * t, z + dz * t)
            live &= (d > 0.05) & (t < far)
            t = np.where(live, t + np.maximum(d * 0.9, 0.08), t)
        return np.minimum(t, far)


@cache
def masks() -> Masks:
    return Masks()


# ---------------------------------------------------------------- small geometry

def heading(dx, dz):
    return np.arctan2(dx, dz)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Line:
    """Polyline with arc length."""

    def __init__(self, p):
        p = np.asarray(p, float)
        keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-3]
        self.p = p[keep]
        self.seg = np.hypot(*np.diff(self.p, axis=0).T) if len(self.p) > 1 else np.zeros(0)
        self.s = np.r_[0, np.cumsum(self.seg)]
        self.len = float(self.s[-1])

    def at(self, s):
        s = np.asarray(s, float)
        return np.stack([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])], -1)

    def tan(self, s, e=1.5):
        s = np.asarray(s, float)
        return unit(self.at(np.minimum(s + e, self.len)) - self.at(np.maximum(s - e, 0)))

    def project(self, q):
        """(arc length, signed offset: positive on the right, distance) of points."""
        q = np.atleast_2d(np.asarray(q, float))
        a, d = self.p[:-1], np.diff(self.p, axis=0)
        L2 = np.maximum((d ** 2).sum(1), 1e-9)
        w = q[:, None] - a[None]
        t = np.clip((w * d[None]).sum(2) / L2, 0, 1)
        c = a[None] + t[..., None] * d[None]
        dist = np.hypot(*(q[:, None] - c).transpose(2, 0, 1))
        k = dist.argmin(1)
        r = np.arange(len(q))
        o = q - c[r, k]
        dd = d[k] / np.sqrt(L2[k])[:, None]
        right = o[:, 0] * dd[:, 1] - o[:, 1] * dd[:, 0]
        return self.s[k] + t[r, k] * self.seg[k], np.where(right >= 0, 1, -1) * dist[r, k], dist[r, k]


def right_of(t):
    """The unit vector to the right of a direction of travel (x east, z north, seen from above)."""
    t = np.asarray(t, float)
    return np.stack([t[..., 1], -t[..., 0]], -1)


def norm_name(s: str | None) -> str:
    """'18TH ST' / '18th Street' / 'Mc Allister St' -> comparable key."""
    s = re.sub(r"[^A-Z0-9 ]", "", (s or "").upper())
    s = re.sub(r"\b(STREET|ST|AVENUE|AVE|AV|BOULEVARD|BLVD|DRIVE|DR|PLACE|PL|COURT|CT|LANE|LN|WAY|TERRACE|TER|TERR|ALLEY|ALY|ROAD|RD|"
               r"SQUARE|SQ|CIRCLE|CIR|HIGHWAY|HWY|PLAZA|PLZ|NORTHBOUND|SOUTHBOUND|EASTBOUND|WESTBOUND|THE)\b", "", s)
    s = re.sub(r"\b0+(\d)", r"\1", s)
    return re.sub(r"\s+", "", s)


def tree_of(pts):
    return cKDTree(np.asarray(pts, float).reshape(-1, 2))


if __name__ == "__main__":
    o = osm()
    log({k: len(v) for k, v in o.items()})
    log("road polygons", len(road_polys()), round(sum(p.area for p in road_polys())))
    m = masks()
    log("masks", m.road.shape, float(m.road.mean()), float(m.bld.mean()))
