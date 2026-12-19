"""Download the San Francisco open data layers that cover the map. Needs no key."""
import json
import sys
import time
import urllib.parse
import urllib.request

from common import RAW, core_ll_bbox

# name: (dataset id, geometry column, extra $where, margin in metres)
LAYERS = {
    "curbs": ("emxt-b6yg", "the_geom", None, 400),
    "buildings": ("ynuv-fyni", "shape", None, 2600),
    "stop_signs": ("4542-gpa3", "shape", None, 300),
    "signals": ("ybh5-27n2", "shape", None, 300),
    "street_signs": ("m48z-6ji4", "shape", None, 100),
    "trees": ("tkzw-k3nq", None, None, 300),
    "land_use": ("c5ge-t6pj", "the_geom", None, 300),
    "parcels": ("acdm-wktn", "shape", "active='True'", 300),
    "curb_ramps": ("ch9w-7kih", "location", None, 300),
    "crosswalks": ("g9zy-srvv", "shape", None, 300),
    "centerlines": ("3psu-pn9h", "line", "active='True'", 400),
    "sidewalk_widths": ("4g86-grxu", "shape", None, 300),
    "meters": ("8vzz-qzz9", "shape", None, 300),
    "transit_lanes": ("tzh6-6j82", "shape", None, 300),
    "bike_network": ("ygmz-vaxd", "shape", None, 300),
    "muni_stops": ("i28k-bkz6", "shape", None, 300),
    "muni_routes": ("9exe-acju", "shape", None, 300),
    "speed_limits": ("3t7b-gebn", "shape", None, 300),
    "intersections": ("gmfx-8h6i", "the_geom", None, 300),
    "tall_buildings": ("5kya-mfst", "polygon", None, 600),
}
PAGE = 20000


def fetch(name, dsid, geom, where, margin):
    out = RAW / "sfgov" / f"{name}.geojson"
    if out.exists():
        print(name, "exists")
        return
    w, s, e, n = core_ll_bbox(margin)
    conds = [where] if where else []
    if geom:
        # intersects() keeps shapes that only partly overlap; within_box() would drop them
        ring = f"{w} {s},{e} {s},{e} {n},{w} {n},{w} {s}"
        conds.append(f"intersects({geom}, 'POLYGON(({ring}))')")
    elif name == "trees":
        # the numeric columns hold a few blanks, so compare as numbers
        conds.append(f"latitude::number between {s} and {n} AND longitude::number between {w} and {e}")
    ext = "json" if not geom else "geojson"
    rows, off = [], 0
    while True:
        q = {"$limit": PAGE, "$offset": off, "$order": ":id", "$where": " AND ".join(conds)}
        url = f"https://data.sf.gov/resource/{dsid}.{ext}?" + urllib.parse.urlencode(q)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    d = json.load(r)
                break
            except Exception as err:  # noqa: BLE001 - retried, and reported on the last attempt
                body = err.read()[:200] if hasattr(err, "read") else ""
                if attempt == 4:
                    raise SystemExit(f"{name}: {err} {body}")
                time.sleep(3 * (attempt + 1))
        page = d["features"] if geom else d
        rows += page
        off += PAGE
        if len(page) < PAGE:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    if geom:
        out.write_text(json.dumps({"type": "FeatureCollection", "features": rows}))
    else:
        out.write_text(json.dumps(rows))
    print(f"{name}: {len(rows)} rows, {out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for name, spec in LAYERS.items():
        if not only or name in only:
            fetch(name, *spec)
