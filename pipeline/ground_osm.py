"""OpenStreetMap ways and areas near the core, in world x/z, cached in WORK/ground_osm.pkl.

  from ground_osm import load
  ways, areas = load()      # lists of (shapely geometry, tags dict)
"""
from __future__ import annotations

import pickle

import shapely

from ground_io import put
from common import RAW, WORK, core_ll_bbox, geom_to_xz

KEYS = ("highway railway leisure landuse natural water waterway bridge tunnel layer man_made surface amenity sport "
        "lanes width name area footway barrier place playground oneway covered level indoor service location "
        "incline step_count access foot parking cutting embankment").split()
F = WORK / "ground_osm.pkl"


def build():
    import osmium

    w, s, e, n = core_ll_bbox(500)
    fab = osmium.geom.WKBFactory()
    ways, areas = [], []

    def outside(g):
        x0, y0, x1, y1 = g.bounds
        return x1 < w or x0 > e or y1 < s or y0 > n

    class H(osmium.SimpleHandler):
        def way(self, o):
            t = {k: o.tags[k] for k in KEYS if k in o.tags}
            if not t:
                return
            try:
                g = shapely.from_wkb(fab.create_linestring(o))
            except Exception:  # noqa: BLE001 - ways with missing nodes
                return
            # a carriageway that is closed to cars, for now or for good, looks like any other
            if t.get("highway") in ("pedestrian", "construction") and t.get("surface") == "asphalt" and t.get("name") and not o.is_closed() \
                    and ("lanes" in t or t["highway"] == "construction"):
                t.update(highway="unclassified", closed_to_cars="yes")
            if not outside(g):
                t["osm"] = o.id
                t["closed"] = o.is_closed()
                ways.append((geom_to_xz(g), t))

        def area(self, o):
            t = {k: o.tags[k] for k in KEYS if k in o.tags}
            if not t:
                return
            if "building" in o.tags:
                t["building"] = o.tags["building"]
            try:
                g = shapely.from_wkb(fab.create_multipolygon(o))
            except Exception:  # noqa: BLE001
                return
            if not outside(g):
                t["osm"] = o.orig_id()
                areas.append((shapely.make_valid(geom_to_xz(g)), t))

    H().apply_file(str(RAW / "osm/SanFrancisco.osm.pbf"), locations=True)
    WORK.mkdir(parents=True, exist_ok=True)
    put(F, (ways, areas))
    print(f"osm: {len(ways)} ways, {len(areas)} areas")


def load():
    if not F.exists():
        build()
    return pickle.load(open(F, "rb"))


if __name__ == "__main__":
    build()
