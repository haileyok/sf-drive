"""Raw sources for the buildings, reprojected to world x/z and cached in WORK/bld_*.pkl.

Every loader returns plain dicts and shapely geometries so that the later steps never touch the raw files.
"""
from __future__ import annotations

import json
import pickle
import re

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from common import CORE, RAW, WORK, coords_to_xz, geom_to_xz

FAR_MARGIN = 2600.0


def cached(name):
    """Cache the result of a loader; delete the file to rebuild."""
    def deco(fn):
        def run(rebuild=False):
            f = WORK / f"bld_{name}.pkl"
            if f.exists() and not rebuild:
                with open(f, "rb") as h:
                    return pickle.load(h)
            r = fn()
            WORK.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as h:
                pickle.dump(r, h, 5)
            return r
        run.__name__ = fn.__name__
        return run
    return deco


def _features(name):
    return json.loads((RAW / "sfgov" / f"{name}.geojson").read_text())["features"]


def _geoms(feats):
    """All geometries at once: one big coordinate transform is far quicker than one per feature."""
    g = shapely.from_geojson([json.dumps(f["geometry"]) if f["geometry"] else None for f in feats])
    return shapely.transform(g, coords_to_xz)


def _f(v, d=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


@cached("footprints")
def footprints():
    """City footprints (2010 lidar): [{id, mbl, poly, h, hmax, hmaj, gnd, gmax}] in metres."""
    feats = _features("buildings")
    geoms = _geoms(feats)
    out = []
    for f, g in zip(feats, geoms):
        p = f["properties"]
        g = shapely.make_valid(g)
        polys = [q for q in shapely.get_parts(g) if q.geom_type == "Polygon"]
        for k, q in enumerate(polys):
            if q.area < 4:
                continue
            out.append({
                "id": f"{int(p['area_id'])}" + (f".{k}" if k else ""), "mbl": p["mblr"][2:9] if p["mblr"] else None,
                "poly": q, "h": _f(p["hgt_mediancm"], 0) / 100, "hmax": _f(p["hgt_maxcm"], 0) / 100,
                "hmaj": _f(p["hgt_majoritycm"], 0) / 100, "hstd": _f(p["hgt_stdcm"], 0) / 100,
                "gnd": _f(p["gnd_mincm"], 0) / 100, "gmax": _f(p["gnd_maxcm"], 0) / 100,
                "name": p.get("p2010_name")})
    return out


@cached("parcels")
def parcels():
    """One record per mapblklot (condominium lots share the polygon of the map lot)."""
    feats = _features("parcels")
    keep = {}
    for f in feats:
        p = f["properties"]
        m = p["mapblklot"]
        if m not in keep or p["blklot"] == m:
            keep[m] = f
    fs = list(keep.values())
    geoms = _geoms(fs)
    lots = {}
    for f in feats:
        lots.setdefault(f["properties"]["mapblklot"], []).append(f["properties"]["blklot"])
    out = {}
    for f, g in zip(fs, geoms):
        p = f["properties"]
        out[p["mapblklot"]] = {
            "poly": g, "zoning": p["zoning_code"] or "", "hood": p["analysis_neighborhood"] or "",
            "addr": " ".join(str(p[k]) for k in ("from_address_num", "street_name", "street_type") if p.get(k)),
            "to": p.get("to_address_num"), "lots": lots[p["mapblklot"]]}
    return out


@cached("assessor")
def assessor():
    """lot -> {year, stories, units, use, cls, con, area}"""
    out = {}
    for r in json.loads((RAW / "sfgov" / "assessor.json").read_text()):
        y = _f(r.get("year_property_built"), 0)
        out[r["parcel_number"]] = {
            "year": int(y) if 1845 < y < 2027 else None, "stories": _f(r.get("number_of_stories"), 0),
            "units": int(_f(r.get("number_of_units"), 0)), "use": r.get("use_code"), "cls": r.get("property_class_code"),
            "con": r.get("construction_type"), "area": _f(r.get("property_area"), 0),
            "addr": re.sub(r"\s+", " ", r.get("property_location") or "")}
    return out


@cached("landuse")
def landuse():
    """mapblklot -> square feet by use and the number of homes."""
    out = {}
    for f in _features("land_use"):
        p = f["properties"]
        for m in re.split(r"[,; ]+", p["mapblklot"] or ""):
            if m:
                out[m] = {k: _f(p[k], 0) for k in ("cie", "mips", "visitor", "total_comm", "resunits", "pdr", "retail", "med")}
                out[m] |= {"res": p["residentia"], "garage": p["garage"], "open": p["open_space"]}
    return out


@cached("curbs")
def curbs():
    """Closed curb rings (blocks and islands) and the other curb lines, in world x/z."""
    lines = _geoms(_features("curbs"))
    parts = [g for ln in lines for g in shapely.get_parts(ln)]
    rings = [Polygon(g.coords) for g in parts if g.is_ring and len(g.coords) > 3]
    return {"lines": parts, "blocks": [shapely.make_valid(r) for r in rings if r.area > 5]}


@cached("tall")
def tall():
    feats = _features("tall_buildings")
    out = []
    for f, g in zip(feats, _geoms(feats)):
        p = f["properties"]
        out.append({"name": p["name"], "addr": p["address"], "h": _f(p["height_ft"], 0) * 0.3048, "poly": g,
                    "stories": int(_f(p["stories_above_grade"], 0)), "year": int(_f(p["date"], 0)) or None,
                    "facade": p["facade_material"], "mbl": p["mapblocklot"], "desc": p["description"]})
    return out


@cached("centerlines")
def centerlines():
    feats = _features("centerlines")
    return [{"line": g, **{k: f["properties"].get(k) for k in ("streetname", "classcode", "layer")}}
            for f, g in zip(feats, _geoms(feats)) if g is not None]


@cached("osm")
def osm():
    """Building outlines, building:part shapes and shop/amenity points from OpenStreetMap."""
    import osmium
    from osmium.geom import WKBFactory

    w = CORE[0] - FAR_MARGIN, CORE[1] - FAR_MARGIN, CORE[2] + FAR_MARGIN, CORE[3] + FAR_MARGIN
    fab = WKBFactory()
    areas, pois = [], []

    class Handler(osmium.SimpleHandler):
        def area(self, a):
            t = a.tags
            if "building" in t or "building:part" in t:
                try:
                    areas.append((("w" if a.from_way() else "r") + str(a.orig_id()), dict(t), fab.create_multipolygon(a)))
                except RuntimeError:
                    pass
            elif "shop" in t or "amenity" in t or "tourism" in t or "leisure" in t:
                try:
                    pois.append((dict(t), fab.create_multipolygon(a), True))
                except RuntimeError:
                    pass

        def node(self, n):
            t = n.tags
            if ("shop" in t or "amenity" in t or "office" in t or "craft" in t or "tourism" in t or "entrance" in t
                    or "healthcare" in t):
                pois.append((dict(t), fab.create_point(n), False))

    Handler().apply_file(str(RAW / "osm" / "SanFrancisco.osm.pbf"), locations=True)
    out = {"buildings": [], "parts": [], "pois": []}
    geoms = shapely.transform(shapely.from_wkb([a[2] for a in areas]), coords_to_xz)
    for (oid, tags, _), g in zip(areas, geoms):
        b = g.bounds
        if b[2] < w[0] or b[0] > w[2] or b[3] < w[1] or b[1] > w[3]:
            continue
        g = shapely.make_valid(g)
        polys = [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 2]
        for k, q in enumerate(polys):
            rec = {"id": oid + (f".{k}" if k else ""), "tags": tags, "poly": q}
            if tags.get("building:part", "no") != "no":
                out["parts"].append(rec)
            if tags.get("building", "no") != "no":
                out["buildings"].append(rec)
    geoms = shapely.transform(shapely.from_wkb([p[1] for p in pois]), coords_to_xz)
    for (tags, _, is_area), g in zip(pois, geoms):
        out["pois"].append({"tags": tags, "geom": g, "area": is_area})
    return out


def road_pieces():
    """Road surface of ground_classes.py (repaired curbs) in pieces of up to 128 m; empty when not built yet.

    Private lots are taken out: alleys that were closed and built over are still in the curb data, and a curb ring that fails to
    close would turn a whole block into road."""
    f = WORK / "road_polygons.pkl"
    if not f.exists():
        return np.array([], object)
    out = []
    lots = np.array([p["poly"] for p in parcels().values()])
    tree = shapely.STRtree(lots)
    for g in pickle.loads(f.read_bytes()):
        x0, z0, x1, z1 = g.bounds
        for x in np.arange(np.floor(x0 / 128) * 128, x1, 128):
            for z in np.arange(np.floor(z0 / 128) * 128, z1, 128):
                c = shapely.make_valid(shapely.clip_by_rect(g, x, z, x + 128, z + 128))
                if c.is_empty:
                    continue
                c = c.difference(shapely.union_all(shapely.make_valid(lots[tree.query(c, predicate="intersects")])))
                out += [q for q in shapely.get_parts(c) if q.geom_type == "Polygon" and q.area > 0]
    return np.array(out, object)


def curb_lines():
    """Lines between road and block: the city's curb layer, and the edges of the road surface, which has the gaps repaired."""
    f = WORK / "road_polygons.pkl"
    out = list(curbs()["lines"])
    if not f.exists():
        return out
    core = shapely.box(*CORE).buffer(-0.5)
    for g in pickle.loads(f.read_bytes()):
        for r in (g.exterior, *g.interiors):
            out += [q for q in shapely.get_parts(shapely.LineString(r.coords).intersection(core)) if q.geom_type == "LineString"]
    return out


if __name__ == "__main__":
    for fn in (footprints, parcels, assessor, landuse, curbs, tall, centerlines, osm):
        r = fn(rebuild=True)
        print(fn.__name__, {k: len(v) for k, v in r.items()} if fn in (osm, curbs) else len(r), flush=True)
